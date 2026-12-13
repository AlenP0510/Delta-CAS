"""
delta_cas.backends.sqlite
=========================
A single SQLite database file. Standard library only.

Compare-and-swap is an IMMEDIATE transaction that checks the current version
before inserting; `deltas.version` is also the primary key, so two appends on
the same base can never both land.

Concurrency: safe across threads and processes on one machine (WAL journal
mode, busy timeout). Like any SQLite file, do not put it on a network file
system shared between machines — use a networked backend for that.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

from .base import Backend, CorruptDeltaError, Head

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deltas (
    version      INTEGER PRIMARY KEY,
    base_version INTEGER NOT NULL,
    nbytes       INTEGER NOT NULL,
    data         TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    idx     INTEGER PRIMARY KEY,
    version INTEGER NOT NULL UNIQUE,
    nbytes  INTEGER NOT NULL,
    data    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


def _dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"))


class SQLiteBackend(Backend):
    """
    Parameters
    ----------
    path    : database file (created if missing)
    timeout : seconds to wait for another writer before giving up
    """

    def __init__(self, path: str, timeout: float = 30.0) -> None:
        self.path    = path
        self.timeout = timeout
        self._local  = threading.local()
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        conn = self._conn()
        conn.executescript(_SCHEMA)

    def describe(self) -> str:
        return f"SQLiteBackend({self.path!r})"

    # ── connection / transactions ─────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        # One connection per thread and per process (connections must not
        # cross a fork).
        conn = getattr(self._local, "conn", None)
        if conn is None or getattr(self._local, "pid", None) != os.getpid():
            conn = sqlite3.connect(self.path, timeout=self.timeout,
                                   isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(f"PRAGMA busy_timeout={int(self.timeout * 1000)}")
            self._local.conn = conn
            self._local.pid  = os.getpid()
        return conn

    @contextmanager
    def _tx(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ── helpers (call inside a transaction) ───────────────────

    @staticmethod
    def _kv(conn: sqlite3.Connection, key: str) -> int:
        row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row[0] if row else 0

    @staticmethod
    def _set_kv(conn: sqlite3.Connection, key: str, value: int) -> None:
        conn.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _head(self, conn: sqlite3.Connection) -> Head:
        snap = conn.execute(
            "SELECT idx, version FROM snapshots ORDER BY idx DESC LIMIT 1"
        ).fetchone()
        if snap is None:
            return Head()
        snap_index, snap_version = snap
        current = self._kv(conn, "current_version")
        count, nbytes = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(nbytes), 0) FROM deltas "
            "WHERE version > ? AND version <= ?",
            (snap_version, current),
        ).fetchone()
        return Head(
            current_version=current,
            latest_snapshot_version=snap_version,
            latest_snapshot_index=snap_index,
            total_deltas_since_snapshot=count,
            delta_bytes_since_snapshot=nbytes,
            epoch=self._kv(conn, "epoch"),
        )

    # ── lifecycle ─────────────────────────────────────────────

    def is_initialized(self) -> bool:
        row = self._conn().execute(
            "SELECT 1 FROM snapshots WHERE idx=0"
        ).fetchone()
        return row is not None

    def initialize(self, snapshot: dict) -> bool:
        with self._tx(write=True) as conn:
            if conn.execute("SELECT 1 FROM snapshots WHERE idx=0").fetchone():
                return False
            data = _dumps(snapshot)
            conn.execute(
                "INSERT INTO snapshots(idx, version, nbytes, data) VALUES(0, ?, ?, ?)",
                (snapshot["version"], len(data), data),
            )
            self._set_kv(conn, "current_version", 0)
            self._set_kv(conn, "epoch", 0)
            return True

    # ── head ──────────────────────────────────────────────────

    def head(self) -> Head:
        with self._tx() as conn:
            return self._head(conn)

    def bump_epoch(self, at_version: int) -> int | None:
        with self._tx(write=True) as conn:
            if self._kv(conn, "current_version") != at_version:
                return None
            epoch = self._kv(conn, "epoch") + 1
            self._set_kv(conn, "epoch", epoch)
            return epoch

    # ── deltas ────────────────────────────────────────────────

    def append(self, delta: dict, nbytes: int) -> Head | None:
        with self._tx(write=True) as conn:
            current = self._kv(conn, "current_version")
            if delta["base_version"] != current or delta["version"] != current + 1:
                return None
            try:
                conn.execute(
                    "INSERT INTO deltas(version, base_version, nbytes, data) "
                    "VALUES(?, ?, ?, ?)",
                    (delta["version"], delta["base_version"], nbytes, _dumps(delta)),
                )
            except sqlite3.IntegrityError:
                return None
            self._set_kv(conn, "current_version", delta["version"])
            return self._head(conn)

    @staticmethod
    def _parse(version: int, data: str) -> dict:
        try:
            return json.loads(data)
        except ValueError as exc:
            raise CorruptDeltaError(f"delta v{version}: {exc}") from exc

    def get_delta(self, version: int) -> dict | None:
        row = self._conn().execute(
            "SELECT data FROM deltas WHERE version=?", (version,)
        ).fetchone()
        return None if row is None else self._parse(version, row[0])

    def iter_deltas(self, after: int, upto: int):
        rows = dict(self._conn().execute(
            "SELECT version, data FROM deltas WHERE version > ? AND version <= ? "
            "ORDER BY version",
            (after, upto),
        ).fetchall())
        for v in range(after + 1, upto + 1):
            if v not in rows:
                yield v, None
                continue
            try:
                yield v, self._parse(v, rows[v])
            except CorruptDeltaError as exc:
                yield v, exc

    def put_delta(self, delta: dict) -> bool:
        v = delta["version"]
        with self._tx(write=True) as conn:
            if v > self._kv(conn, "current_version"):
                return False
            row = conn.execute("SELECT data FROM deltas WHERE version=?", (v,)).fetchone()
            if row is not None:
                try:
                    json.loads(row[0])
                    return False                       # readable — never overwrite
                except ValueError:
                    conn.execute("DELETE FROM deltas WHERE version=?", (v,))
            nbytes = len(_dumps(delta.get("changes", {})))
            conn.execute(
                "INSERT INTO deltas(version, base_version, nbytes, data) VALUES(?, ?, ?, ?)",
                (v, delta["base_version"], nbytes, _dumps(delta)),
            )
            return True

    # ── snapshots ─────────────────────────────────────────────

    def save_snapshot(self, snapshot: dict) -> int | None:
        with self._tx(write=True) as conn:
            latest = conn.execute(
                "SELECT idx, version FROM snapshots ORDER BY idx DESC LIMIT 1"
            ).fetchone()
            if latest is not None and snapshot["version"] <= latest[1]:
                return None
            index = 0 if latest is None else latest[0] + 1
            data  = _dumps(snapshot)
            conn.execute(
                "INSERT INTO snapshots(idx, version, nbytes, data) VALUES(?, ?, ?, ?)",
                (index, snapshot["version"], len(data), data),
            )
            return index

    def load_snapshot(self, index: int) -> dict | None:
        row = self._conn().execute(
            "SELECT data FROM snapshots WHERE idx=?", (index,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def snapshot_versions(self) -> list[tuple[int, int]]:
        return [tuple(r) for r in self._conn().execute(
            "SELECT idx, version FROM snapshots ORDER BY idx"
        ).fetchall()]

    def snapshot_size(self, index: int) -> int | None:
        row = self._conn().execute(
            "SELECT nbytes FROM snapshots WHERE idx=?", (index,)
        ).fetchone()
        return None if row is None else row[0]
