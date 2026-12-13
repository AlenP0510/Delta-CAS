"""
delta_cas.backends.base
=======================
The storage contract every backend implements.

The Store (protocol logic: replay, compaction policy, recovery) talks only to
this interface, so the same agents, executors and action layer run unchanged
on files, SQLite, or a networked database.

Invariants a backend must uphold
--------------------------------
1. append() is a compare-and-swap: it succeeds only if the delta's
   base_version equals the current version, and the delta then becomes
   version current+1. Exactly one of two concurrent appends on the same
   base can succeed — across threads, processes and (for networked
   backends) machines.
2. Committed deltas are immutable. put_delta() only fills in a committed
   version whose record went missing; it never overwrites.
3. save_snapshot() never moves the latest snapshot backwards: a snapshot at
   or below the latest snapshot's version is ignored.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Iterator


class CorruptDeltaError(Exception):
    """A stored delta record exists but cannot be parsed."""


@dataclass(frozen=True)
class Head:
    """Where the store currently stands."""
    current_version:             int = 0
    latest_snapshot_version:     int = 0
    latest_snapshot_index:       int = 0
    total_deltas_since_snapshot: int = 0
    delta_bytes_since_snapshot:  int = 0
    epoch:                       int = 0

    def as_dict(self) -> dict:
        return asdict(self)


class Backend(ABC):
    """Abstract storage backend for a Delta-CAS store."""

    # ── lifecycle ─────────────────────────────────────────────

    @abstractmethod
    def initialize(self, snapshot: dict) -> bool:
        """
        Store `snapshot` (a Snapshot.to_dict() at version 0) as S_0 if the
        store is empty. Returns True if it was created, False if the store
        already existed.
        """

    @abstractmethod
    def is_initialized(self) -> bool:
        """True once S_0 exists."""

    # ── head ──────────────────────────────────────────────────

    @abstractmethod
    def head(self) -> Head:
        """Current version and latest-snapshot pointer."""

    @abstractmethod
    def bump_epoch(self, at_version: int) -> int | None:
        """
        Increment the epoch counter if the current version is still
        `at_version`. Returns the new epoch, or None if the store moved on.
        """

    # ── deltas ────────────────────────────────────────────────

    @abstractmethod
    def append(self, delta: dict, nbytes: int) -> Head | None:
        """
        CAS append. `delta` is Delta.to_dict(); delta["version"] must be
        delta["base_version"] + 1. `nbytes` is the size of its changes, used
        for the circuit breaker.

        Returns the new Head on success, None if base_version is stale.
        """

    @abstractmethod
    def get_delta(self, version: int) -> dict | None:
        """
        The stored record for `version`, or None if absent.
        Raises CorruptDeltaError if present but unreadable.
        """

    def iter_deltas(self, after: int, upto: int) -> Iterator[tuple[int, dict | None | CorruptDeltaError]]:
        """
        Yield (version, record) for after < version <= upto, in order.
        record is None when missing, or a CorruptDeltaError instance when
        unreadable. Backends may override this to batch reads.
        """
        for v in range(after + 1, upto + 1):
            try:
                yield v, self.get_delta(v)
            except CorruptDeltaError as exc:
                yield v, exc

    @abstractmethod
    def put_delta(self, delta: dict) -> bool:
        """
        Repair: store a committed delta whose record is missing.
        Must refuse (return False) if the version is beyond the current
        version or a readable record is already there.
        """

    # ── snapshots ─────────────────────────────────────────────

    @abstractmethod
    def save_snapshot(self, snapshot: dict) -> int | None:
        """
        Store `snapshot` (Snapshot.to_dict()) as the new latest snapshot and
        reset the since-snapshot counters. Returns its index, or None if a
        snapshot at the same or a later version already exists.
        """

    @abstractmethod
    def load_snapshot(self, index: int) -> dict | None:
        """Snapshot.to_dict() for `index`, or None if absent."""

    @abstractmethod
    def snapshot_versions(self) -> list[tuple[int, int]]:
        """All (index, version) pairs, ordered by index."""

    @abstractmethod
    def snapshot_size(self, index: int) -> int | None:
        """Serialized size in bytes of snapshot `index`, or None if absent."""

    # ── clock ─────────────────────────────────────────────────

    def now(self) -> datetime:
        """
        The clock that action timestamps, timeouts and claim TTLs use
        (timezone-aware). This machine's clock by default; a networked
        backend should return its server's time so machines with different
        clocks agree.
        """
        return datetime.now().astimezone()

    # ── misc ──────────────────────────────────────────────────

    def describe(self) -> str:
        return type(self).__name__

    def close(self) -> None:
        """Release resources. Optional."""
