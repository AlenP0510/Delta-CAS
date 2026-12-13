"""
delta_cas.core
==============
Snapshot, Delta, and Store — the CAS read/write/compact engine.

V_curr = V_base + sum(Delta_i  for i in base+1 … current)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from typing import Any

from .backends.base import Backend, CorruptDeltaError, Head
from .backends.file import FileBackend
from .storage import (
    atomic_write_json, read_json, delta_path, local_delta_path, ensure_dirs,
)

logger = logging.getLogger(__name__)



# ════════════════════════════════════════════════════════════════
# Data structures
# ════════════════════════════════════════════════════════════════

class Snapshot:
    """Full compacted state at a specific version (S_0, S_1, …)."""

    def __init__(self, version: int, state: dict,
                 timestamp: str | None = None) -> None:
        self.version   = version
        self.state     = state
        self.timestamp = timestamp or _now()

    def to_dict(self) -> dict:
        return {"type": "snapshot", "version": self.version,
                "state": self.state, "timestamp": self.timestamp}

    @staticmethod
    def from_dict(d: dict) -> "Snapshot":
        return Snapshot(version=d["version"], state=d["state"],
                        timestamp=d.get("timestamp"))


class Delta:
    """
    Incremental change on top of base_version.

    Fields
    ------
    version      : int   — version this delta produces
    base_version : int   — version this delta was computed from
    changes      : dict  — {key: new_value}, dot-notation for nesting
    agent_id     : str
    trigger      : str   — short human-readable description
    intent       : str   — semantic intent string (from Intent layer)
    checksum     : str   — sha256[:16] of (agent_id, base_version, changes)
    """

    def __init__(self, version: int, base_version: int,
                 changes: dict, agent_id: str,
                 trigger: str = "", intent: str = "") -> None:
        self.version      = version
        self.base_version = base_version
        self.changes      = changes
        self.agent_id     = agent_id
        self.trigger      = trigger
        self.intent       = intent
        self.timestamp    = _now()
        self.checksum     = self._compute_checksum()

    def _compute_checksum(self) -> str:
        payload = json.dumps(
            {"agent_id": self.agent_id,
             "base_version": self.base_version,
             "changes": self.changes},
            sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def verify_checksum(self) -> bool:
        return self.checksum == self._compute_checksum()

    def to_dict(self) -> dict:
        return {
            "type":         "delta",
            "version":      self.version,
            "base_version": self.base_version,
            "changes":      self.changes,
            "agent_id":     self.agent_id,
            "trigger":      self.trigger,
            "intent":       self.intent,
            "timestamp":    self.timestamp,
            "checksum":     self.checksum,
        }

    @staticmethod
    def from_dict(d: dict) -> "Delta":
        delta = Delta(
            version=d["version"], base_version=d["base_version"],
            changes=d["changes"], agent_id=d["agent_id"],
            trigger=d.get("trigger", ""), intent=d.get("intent", ""),
        )
        delta.timestamp = d.get("timestamp", "")
        delta.checksum  = d.get("checksum", "")
        return delta


# ════════════════════════════════════════════════════════════════
# Store
# ════════════════════════════════════════════════════════════════

class Store:
    """
    Delta-CAS state store: protocol logic on top of a pluggable Backend.

    Parameters
    ----------
    state_dir             : shared directory for the default FileBackend.
                            Ignored when `backend` is given.
    archive_dir           : per-agent local archives and WAL (always local files)
    snapshot_interval     : hard-cap compact every N deltas
    circuit_breaker_ratio : compact when cumulative delta bytes since the last
                            snapshot / snapshot bytes >= ratio.
                            Set to None to disable. Default 0.8 (80%).
    backend               : a delta_cas.backends.Backend. Defaults to
                            FileBackend(state_dir).

    Examples
    --------
    Store("./state")                                    # files, one machine
    Store(backend=SQLiteBackend("./state.db"))          # SQLite, one machine
    """

    def __init__(self, state_dir: str | None = None,
                 archive_dir: str = "local_archive",
                 snapshot_interval: int = 20,
                 circuit_breaker_ratio: float | None = 0.8,
                 backend: Backend | None = None) -> None:
        if backend is None:
            if state_dir is None:
                raise ValueError("Store needs either state_dir or backend")
            backend = FileBackend(state_dir)
        self.backend               = backend
        self.state_dir             = getattr(backend, "state_dir", None)
        self.archive_dir           = archive_dir
        self.snapshot_interval     = snapshot_interval
        self.circuit_breaker_ratio = circuit_breaker_ratio
        ensure_dirs(archive_dir)

    def __repr__(self) -> str:
        return f"Store({self.backend.describe()})"

    # ── head ──────────────────────────────────────────────────

    def head(self) -> Head:
        """Current version and latest-snapshot pointer."""
        return self.backend.head()

    def now(self):
        """The store's clock (see Backend.now)."""
        return self.backend.now()

    def _load_meta(self) -> dict:
        """Head as a plain dict (kept for 0.3.x compatibility)."""
        return self.backend.head().as_dict()

    # ── local archive (per-agent, always on local disk) ───────

    def _local_delta(self, agent_id: str, version: int) -> str:
        return local_delta_path(self.archive_dir, agent_id, version)

    def _delta_path(self, version: int) -> str:
        """File path of a shared delta. FileBackend only."""
        if self.state_dir is None:
            raise AttributeError("_delta_path is only available with FileBackend")
        return delta_path(self.state_dir, version)

    # ── circuit breaker ───────────────────────────────────────

    def _delta_ratio(self, head: Head) -> float | None:
        """
        Cumulative delta bytes since the last snapshot / snapshot bytes.
        None if unavailable or disabled.
        """
        if self.circuit_breaker_ratio is None:
            return None
        snap_bytes = self.backend.snapshot_size(head.latest_snapshot_index)
        if not snap_bytes:
            return None
        return head.delta_bytes_since_snapshot / snap_bytes

    # ── replay ────────────────────────────────────────────────

    def _replay(self, state: dict, after: int, upto: int) -> None:
        """Apply deltas after < v <= upto onto state, skipping bad ones."""
        for v, rec in self.backend.iter_deltas(after, upto):
            if rec is None:
                logger.warning(f"Missing delta v{v} — run store.recover()")
                continue
            if isinstance(rec, CorruptDeltaError):
                logger.error(f"Unreadable delta v{v} ({rec}) — skipping")
                continue
            try:
                delta = Delta.from_dict(rec)
            except (KeyError, TypeError) as exc:
                logger.error(f"Malformed delta v{v} ({exc}) — skipping")
                continue
            if not delta.verify_checksum():
                logger.error(f"Checksum mismatch on delta v{v} — skipping")
                continue
            _apply_delta(state, delta.changes)

    # ── public API ────────────────────────────────────────────

    def init(self, initial_state: dict) -> None:
        """
        Create S_0. No-op if the store already exists — safe to call on every startup.
        """
        if self.backend.initialize(Snapshot(version=0, state=initial_state).to_dict()):
            logger.info(f"Store initialized: S_0 at v0 [{self.backend.describe()}]")

    def read(self) -> tuple[dict, int]:
        """
        Reconstruct current state.
        V_curr = V_base + sum(deltas from base+1 to current).
        Verifies checksums; skips corrupted deltas with an error log.

        Returns (state, current_version).
        """
        head = self.backend.head()
        snap = self.backend.load_snapshot(head.latest_snapshot_index)
        if snap is None:
            return {}, 0
        state = json.loads(json.dumps(snap["state"]))
        self._replay(state, head.latest_snapshot_version, head.current_version)
        return state, head.current_version

    def read_at(self, target_version: int) -> dict:
        """Reconstruct state at any historical version."""
        best_index, best_version = None, -1
        for index, version in self.backend.snapshot_versions():
            if best_version <= version <= target_version:
                best_index, best_version = index, version
        if best_index is None:
            return {}
        snap = self.backend.load_snapshot(best_index)
        if snap is None:
            return {}
        state = json.loads(json.dumps(snap["state"]))
        self._replay(state, best_version, target_version)
        return state

    def write(self, agent_id: str, base_version: int,
              changes: dict, trigger: str = "",
              intent: str = "") -> tuple[bool, int]:
        """
        Atomic CAS write.

        1. Backend appends the delta only if base_version is still current.
        2. On success, keep a copy in the agent's local archive.
        3. Compact if the hard cap or the circuit breaker is reached.

        Returns (success, new_version).
        On conflict: success=False, new_version=current_version (for rebase).
        """
        delta = Delta(version=base_version + 1, base_version=base_version,
                      changes=changes, agent_id=agent_id,
                      trigger=trigger, intent=intent)
        data   = delta.to_dict()
        nbytes = len(json.dumps(changes, separators=(",", ":")))

        head = self.backend.append(data, nbytes)
        if head is None:
            current = self.backend.head().current_version
            logger.warning(
                f"[{agent_id}] CAS conflict: "
                f"expected v{base_version}, current v{current}"
            )
            return False, current

        new_version = head.current_version
        atomic_write_json(self._local_delta(agent_id, new_version), data)
        logger.info(
            f"[{agent_id}] v{base_version} → v{new_version} "
            f"changes={list(changes.keys())}"
        )

        if head.total_deltas_since_snapshot >= self.snapshot_interval:
            logger.info(
                f"[{agent_id}] Hard-cap compaction "
                f"(count={head.total_deltas_since_snapshot})"
            )
            self._compact_at(new_version)
        else:
            ratio = self._delta_ratio(head)
            if ratio is not None and ratio >= self.circuit_breaker_ratio:
                logger.info(
                    f"[{agent_id}] Circuit breaker: "
                    f"delta/snapshot={ratio:.1%} >= "
                    f"{self.circuit_breaker_ratio:.0%} — compacting"
                )
                self._compact_at(new_version)

        return True, new_version

    def history(self, from_version: int = 0) -> list[dict]:
        """Return all readable delta dicts from from_version+1 onwards, in order."""
        current = self.backend.head().current_version
        return [rec for _, rec in self.backend.iter_deltas(from_version, current)
                if isinstance(rec, dict)]

    def recover(self) -> list[int]:
        """
        Scan all agent local archives for deltas missing from the backend.
        Only versions that were actually committed (<= current version) are
        restored; anything newer was never committed and is ignored.
        Checksums are verified before restoring.
        Returns list of recovered version numbers.
        """
        recovered = []
        if not os.path.exists(self.archive_dir):
            return recovered
        current = self.backend.head().current_version

        for agent_id in os.listdir(self.archive_dir):
            agent_dir = os.path.join(self.archive_dir, agent_id)
            if not os.path.isdir(agent_dir):
                continue
            for fname in sorted(os.listdir(agent_dir)):
                if not (fname.startswith("delta_") and fname.endswith(".json")):
                    continue
                local = os.path.join(agent_dir, fname)
                try:
                    data = read_json(local)
                    d    = Delta.from_dict(data)
                except Exception as e:
                    logger.error(f"Unreadable local {fname} [{agent_id}]: {e}")
                    continue
                if not d.verify_checksum():
                    logger.error(
                        f"Bad checksum on local {fname} [{agent_id}] — skipped"
                    )
                    continue
                if fname != f"delta_{d.version:04d}.json":
                    logger.error(
                        f"Local {fname} [{agent_id}] claims v{d.version} — skipped"
                    )
                    continue
                if d.version > current:
                    logger.info(
                        f"Local {fname} [{agent_id}] is beyond v{current} "
                        f"(never committed) — skipped"
                    )
                    continue
                if self.backend.put_delta(data):
                    logger.warning(f"Recovered v{d.version} from [{agent_id}]")
                    recovered.append(d.version)
        return recovered

    def compact_now(self) -> int | None:
        """Snapshot the current version now. Returns the new snapshot index,
        or None if the latest snapshot is already at the current version."""
        return self._compact_at(self.backend.head().current_version)

    # ── internal ──────────────────────────────────────────────

    def _compact_at(self, at_version: int) -> int | None:
        """
        Write a snapshot of the state at `at_version`. Safe without a lock:
        committed deltas are immutable, and the backend ignores a snapshot
        that is not newer than its latest one.
        """
        state = self.read_at(at_version)
        index = self.backend.save_snapshot(
            Snapshot(version=at_version, state=state).to_dict()
        )
        if index is not None:
            logger.info(f"Compacted → S_{index} at v{at_version}")
        return index

    def _compact(self, meta: dict, at_version: int) -> None:
        """0.3.x compatibility wrapper."""
        self._compact_at(at_version)


# ── helpers ───────────────────────────────────────────────────

def _apply_delta(state: dict, changes: dict) -> None:
    """Apply changes dict in-place. Supports arbitrary-depth dot notation."""
    for key, value in changes.items():
        if "." in key:
            head, tail = key.split(".", 1)
            if head not in state or not isinstance(state[head], dict):
                state[head] = {}
            _apply_delta(state[head], {tail: value})
        else:
            state[key] = value


def _now() -> str:
    """Local time with its UTC offset, e.g. 2026-04-02T10:00:00-07:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")
