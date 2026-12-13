"""
delta_cas.epoch
===============
Epoch-based alignment: every EPOCH_INTERVAL versions all agents pause,
a new snapshot is compacted, and agents resume from the new base.

Prevents slow agents from lagging arbitrarily behind fast ones.

Scope: the pause uses threading.Event, so it coordinates threads that share
one EpochCoordinator inside a single process. Agents in other processes are
not paused (their writes stay correct thanks to CAS; they just are not
realigned).
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)


class EpochCoordinator:
    """
    Thread-safe epoch coordinator.

    Agents call wait() before writing.
    After every successful write the writer calls check(store, version).
    When version % interval == 0, all writes are paused while a new
    snapshot is compacted, then all agents are unblocked.

    Parameters
    ----------
    interval : int — versions between epoch boundaries. Default 5.
    """

    def __init__(self, interval: int = 5) -> None:
        self.interval = interval
        self._event   = threading.Event()
        self._event.set()   # starts open

    def wait(self) -> None:
        """Block if an epoch compaction is in progress."""
        self._event.wait()

    def check(self, store: "Store", current_version: int) -> None:  # noqa: F821
        """
        Called after every successful CAS write.
        Compacts and realigns all agents at epoch boundaries.
        """
        if current_version % self.interval != 0 or current_version == 0:
            return

        logger.info(
            f"Epoch boundary at v{current_version} — compacting and realigning"
        )
        self._event.clear()
        try:
            if store.head().current_version == current_version:
                store._compact_at(current_version)
                epoch = store.backend.bump_epoch(current_version)
                if epoch is not None:
                    logger.info(f"Epoch {epoch} complete — new base at v{current_version}")
        finally:
            self._event.set()
