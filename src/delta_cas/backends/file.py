"""
delta_cas.backends.file
=======================
JSON files in a shared directory, guarded by an OS file lock.

Layout (unchanged from 0.3.0, so existing state directories keep working):

    state/
        meta.json          current version, snapshot pointer, counters, epoch
        meta.json.lock     lock file
        S_0.json, S_1.json ...
        delta_0001.json ...

Scope: one machine. fcntl / msvcrt locks are not reliable on network file
systems, so do not share this directory between machines.
"""
from __future__ import annotations

import json
import os

from ..storage import (
    FileLock, atomic_write_json, read_json,
    snapshot_path, delta_path, meta_path, lock_path, ensure_dirs,
)
from .base import Backend, CorruptDeltaError, Head

_EMPTY_META: dict = {
    "current_version":             0,
    "latest_snapshot_version":     0,
    "latest_snapshot_index":       0,
    "total_deltas_since_snapshot": 0,
    "delta_bytes_since_snapshot":  0,
    "epoch":                       0,
}


class FileBackend(Backend):
    def __init__(self, state_dir: str) -> None:
        self.state_dir = state_dir
        ensure_dirs(state_dir)

    def describe(self) -> str:
        return f"FileBackend({self.state_dir!r})"

    # ── paths / meta ──────────────────────────────────────────

    def _snap(self, i: int) -> str:
        return snapshot_path(self.state_dir, i)

    def _delta(self, v: int) -> str:
        return delta_path(self.state_dir, v)

    def _lock(self) -> FileLock:
        return FileLock(lock_path(self.state_dir))

    def _load_meta(self) -> dict:
        p = meta_path(self.state_dir)
        meta = dict(_EMPTY_META)
        if os.path.exists(p):
            meta.update(read_json(p))
        return meta

    def _save_meta(self, meta: dict) -> None:
        atomic_write_json(meta_path(self.state_dir), meta)

    @staticmethod
    def _head(meta: dict) -> Head:
        return Head(**{k: int(meta.get(k, 0)) for k in _EMPTY_META})

    # ── lifecycle ─────────────────────────────────────────────

    def is_initialized(self) -> bool:
        return os.path.exists(self._snap(0))

    def initialize(self, snapshot: dict) -> bool:
        with self._lock():
            if self.is_initialized():
                return False
            atomic_write_json(self._snap(0), snapshot)
            self._save_meta(dict(_EMPTY_META))
            return True

    # ── head ──────────────────────────────────────────────────

    def head(self) -> Head:
        return self._head(self._load_meta())

    def bump_epoch(self, at_version: int) -> int | None:
        with self._lock():
            meta = self._load_meta()
            if meta["current_version"] != at_version:
                return None
            meta["epoch"] = meta.get("epoch", 0) + 1
            self._save_meta(meta)
            return meta["epoch"]

    # ── deltas ────────────────────────────────────────────────

    def append(self, delta: dict, nbytes: int) -> Head | None:
        with self._lock():
            meta    = self._load_meta()
            current = meta["current_version"]
            if delta["base_version"] != current or delta["version"] != current + 1:
                return None
            atomic_write_json(self._delta(delta["version"]), delta)
            meta["current_version"]              = delta["version"]
            meta["total_deltas_since_snapshot"] += 1
            meta["delta_bytes_since_snapshot"]  += nbytes
            self._save_meta(meta)
            return self._head(meta)

    def get_delta(self, version: int) -> dict | None:
        p = self._delta(version)
        if not os.path.exists(p):
            return None
        try:
            return read_json(p)
        except ValueError as exc:
            raise CorruptDeltaError(f"delta v{version}: {exc}") from exc

    def put_delta(self, delta: dict) -> bool:
        with self._lock():
            if delta["version"] > self._load_meta()["current_version"]:
                return False
            try:
                if self.get_delta(delta["version"]) is not None:
                    return False
            except CorruptDeltaError:
                pass   # unreadable — replace with the good copy
            atomic_write_json(self._delta(delta["version"]), delta)
            return True

    # ── snapshots ─────────────────────────────────────────────

    def save_snapshot(self, snapshot: dict) -> int | None:
        with self._lock():
            meta = self._load_meta()
            if snapshot["version"] <= meta["latest_snapshot_version"]:
                return None
            index = meta["latest_snapshot_index"] + 1
            atomic_write_json(self._snap(index), snapshot)
            meta["latest_snapshot_version"]     = snapshot["version"]
            meta["latest_snapshot_index"]       = index
            # Deltas committed after the snapshot point still count.
            after = range(snapshot["version"] + 1, meta["current_version"] + 1)
            meta["total_deltas_since_snapshot"] = len(after)
            meta["delta_bytes_since_snapshot"]  = sum(self._changes_bytes(v) for v in after)
            self._save_meta(meta)
            return index

    def _changes_bytes(self, version: int) -> int:
        try:
            d = self.get_delta(version)
        except CorruptDeltaError:
            return 0
        if d is None:
            return 0
        return len(json.dumps(d.get("changes", {}), separators=(",", ":")))

    def load_snapshot(self, index: int) -> dict | None:
        p = self._snap(index)
        return read_json(p) if os.path.exists(p) else None

    def snapshot_versions(self) -> list[tuple[int, int]]:
        result = []
        for i in range(self._load_meta()["latest_snapshot_index"] + 1):
            snap = self.load_snapshot(i)
            if snap is not None:
                result.append((i, snap["version"]))
        return result

    def snapshot_size(self, index: int) -> int | None:
        try:
            return os.path.getsize(self._snap(index))
        except OSError:
            return None
