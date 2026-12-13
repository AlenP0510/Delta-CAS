"""
delta_cas.backends.postgres
===========================
PostgreSQL backend: the multi-machine option.

    pip install "delta-cas[postgres]"

    from delta_cas import Store
    from delta_cas.backends.postgres import PostgresBackend

    store = Store(backend=PostgresBackend("postgresql://user:pw@db-host/agents"))

Any number of agents and executors, on any number of machines, can share one
store. Each write takes a row lock on the version counter, checks the base
version, inserts the delta (primary key = version) and bumps the counter, all
in one transaction.

Several independent stores can live in one database: give each its own
`table_prefix`.

Time: `now()` returns the database server's clock (UTC), so action timeouts
and claim TTLs are judged by one clock even when the machines' clocks
disagree.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .base import Backend, CorruptDeltaError, Head

try:
    import psycopg
except ImportError as exc:          # pragma: no cover - exercised without psycopg
    raise ImportError(
        "PostgresBackend needs psycopg 3. Install: pip install \"delta-cas[postgres]\""
    ) from exc


_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _dumps(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"))


class PostgresBackend(Backend):
    """
    Parameters
    ----------
    dsn            : libpq connection string or URL
    table_prefix   : prefix for this store's tables (lowercase letters, digits, _)
    clock_refresh  : seconds between re-reading the server clock offset
    connect_kwargs : extra keyword arguments for psycopg.connect
    """

    def __init__(self, dsn: str, table_prefix: str = "delta_cas",
                 clock_refresh: float = 30.0, **connect_kwargs) -> None:
        if not _IDENT.match(table_prefix):
            raise ValueError(
                f"table_prefix must match {_IDENT.pattern}, got {table_prefix!r}"
            )
        self.dsn            = dsn
        self.prefix         = table_prefix
        self.clock_refresh  = clock_refresh
        self.connect_kwargs = connect_kwargs
        self._local         = threading.local()
        self._clock_lock    = threading.Lock()
        self._clock_offset: timedelta | None = None
        self._clock_read_at = 0.0

        p = self.prefix
        self.t_deltas, self.t_snaps, self.t_kv = f"{p}_deltas", f"{p}_snapshots", f"{p}_kv"
        self._lock_key = zlib.crc32(p.encode())      # advisory lock id for DDL
        self._create_schema()

    def describe(self) -> str:
        return f"PostgresBackend(prefix={self.prefix!r})"

    # ── connection / transactions ─────────────────────────────

    def _conn(self) -> "psycopg.Connection":
        conn = getattr(self._local, "conn", None)
        if (conn is None or conn.closed
                or getattr(self._local, "pid", None) != os.getpid()):
            conn = psycopg.connect(self.dsn, autocommit=True, **self.connect_kwargs)
            self._local.conn = conn
            self._local.pid  = os.getpid()
        return conn

    @contextmanager
    def _tx(self, write: bool = False) -> Iterator["psycopg.Connection"]:
        conn = self._conn()
        with conn.transaction():
            if not write:
                # One consistent view for multi-statement reads.
                conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            yield conn

    def _lock_head(self, conn) -> int:
        """Lock the version counter row for this transaction; return its value."""
        row = conn.execute(
            f"SELECT value FROM {self.t_kv} WHERE key='current_version' FOR UPDATE"
        ).fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def _create_schema(self) -> None:
        with self._conn().transaction():
            conn = self._conn()
            # Serialize DDL so several machines can start at once.
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (self._lock_key,))
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.t_deltas} (
                    version      BIGINT PRIMARY KEY,
                    base_version BIGINT NOT NULL,
                    nbytes       BIGINT NOT NULL,
                    data         TEXT   NOT NULL
                )""")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.t_snaps} (
                    idx     BIGINT PRIMARY KEY,
                    version BIGINT NOT NULL UNIQUE,
                    nbytes  BIGINT NOT NULL,
                    data    TEXT   NOT NULL
                )""")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.t_kv} (
                    key   TEXT PRIMARY KEY,
                    value BIGINT NOT NULL
                )""")

    def drop_tables(self) -> None:
        """Delete this store's tables. Irreversible; meant for tests."""
        with self._conn().transaction():
            for t in (self.t_deltas, self.t_snaps, self.t_kv):
                self._conn().execute(f"DROP TABLE IF EXISTS {t}")

    # ── clock ─────────────────────────────────────────────────

    def now(self) -> datetime:
        """Database server time (timezone-aware, UTC), via a cached offset."""
        with self._clock_lock:
            if (self._clock_offset is None
                    or time.monotonic() - self._clock_read_at > self.clock_refresh):
                before = _utcnow()
                server = self._conn().execute(
                    "SELECT clock_timestamp()"
                ).fetchone()[0]                      # timestamptz → aware datetime
                after  = _utcnow()
                self._clock_offset  = server - (before + (after - before) / 2)
                self._clock_read_at = time.monotonic()
            offset = self._clock_offset
        return _utcnow() + offset

    # ── helpers ───────────────────────────────────────────────

    def _kv(self, conn, key: str) -> int:
        row = conn.execute(f"SELECT value FROM {self.t_kv} WHERE key=%s", (key,)).fetchone()
        return row[0] if row else 0

    def _head(self, conn) -> Head:
        snap = conn.execute(
            f"SELECT idx, version FROM {self.t_snaps} ORDER BY idx DESC LIMIT 1"
        ).fetchone()
        if snap is None:
            return Head()
        snap_index, snap_version = snap
        current = self._kv(conn, "current_version")
        count, nbytes = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(nbytes), 0) FROM {self.t_deltas} "
            "WHERE version > %s AND version <= %s",
            (snap_version, current),
        ).fetchone()
        return Head(
            current_version=current,
            latest_snapshot_version=snap_version,
            latest_snapshot_index=snap_index,
            total_deltas_since_snapshot=count,
            delta_bytes_since_snapshot=int(nbytes),
            epoch=self._kv(conn, "epoch"),
        )

    @staticmethod
    def _parse(version: int, data: str) -> dict:
        try:
            return json.loads(data)
        except ValueError as exc:
            raise CorruptDeltaError(f"delta v{version}: {exc}") from exc

    # ── lifecycle ─────────────────────────────────────────────

    def is_initialized(self) -> bool:
        return self._conn().execute(
            f"SELECT 1 FROM {self.t_snaps} WHERE idx=0"
        ).fetchone() is not None

    def initialize(self, snapshot: dict) -> bool:
        with self._tx(write=True) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (self._lock_key,))
            if conn.execute(f"SELECT 1 FROM {self.t_snaps} WHERE idx=0").fetchone():
                return False
            data = _dumps(snapshot)
            conn.execute(
                f"INSERT INTO {self.t_snaps}(idx, version, nbytes, data) VALUES(0, %s, %s, %s)",
                (snapshot["version"], len(data), data),
            )
            conn.execute(
                f"INSERT INTO {self.t_kv}(key, value) VALUES "
                "('current_version', 0), ('epoch', 0) ON CONFLICT (key) DO NOTHING"
            )
            return True

    # ── head ──────────────────────────────────────────────────

    def head(self) -> Head:
        with self._tx() as conn:
            return self._head(conn)

    def bump_epoch(self, at_version: int) -> int | None:
        with self._tx(write=True) as conn:
            if self._lock_head(conn) != at_version:
                return None
            row = conn.execute(
                f"UPDATE {self.t_kv} SET value = value + 1 WHERE key='epoch' RETURNING value"
            ).fetchone()
            return row[0] if row else None

    # ── deltas ────────────────────────────────────────────────

    def append(self, delta: dict, nbytes: int) -> Head | None:
        with self._tx(write=True) as conn:
            current = self._lock_head(conn)
            if delta["base_version"] != current or delta["version"] != current + 1:
                return None
            conn.execute(
                f"INSERT INTO {self.t_deltas}(version, base_version, nbytes, data) "
                "VALUES(%s, %s, %s, %s)",
                (delta["version"], delta["base_version"], nbytes, _dumps(delta)),
            )
            conn.execute(
                f"UPDATE {self.t_kv} SET value=%s WHERE key='current_version'",
                (delta["version"],),
            )
            return self._head(conn)

    def get_delta(self, version: int) -> dict | None:
        row = self._conn().execute(
            f"SELECT data FROM {self.t_deltas} WHERE version=%s", (version,)
        ).fetchone()
        return None if row is None else self._parse(version, row[0])

    def iter_deltas(self, after: int, upto: int):
        rows = dict(self._conn().execute(
            f"SELECT version, data FROM {self.t_deltas} "
            "WHERE version > %s AND version <= %s ORDER BY version",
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
            if v > self._lock_head(conn):
                return False
            row = conn.execute(
                f"SELECT data FROM {self.t_deltas} WHERE version=%s", (v,)
            ).fetchone()
            if row is not None:
                try:
                    json.loads(row[0])
                    return False                       # readable — never overwrite
                except ValueError:
                    conn.execute(f"DELETE FROM {self.t_deltas} WHERE version=%s", (v,))
            conn.execute(
                f"INSERT INTO {self.t_deltas}(version, base_version, nbytes, data) "
                "VALUES(%s, %s, %s, %s)",
                (v, delta["base_version"], len(_dumps(delta.get("changes", {}))),
                 _dumps(delta)),
            )
            return True

    # ── snapshots ─────────────────────────────────────────────

    def save_snapshot(self, snapshot: dict) -> int | None:
        with self._tx(write=True) as conn:
            self._lock_head(conn)                      # serialize with writers
            latest = conn.execute(
                f"SELECT idx, version FROM {self.t_snaps} ORDER BY idx DESC LIMIT 1"
            ).fetchone()
            if latest is not None and snapshot["version"] <= latest[1]:
                return None
            index = 0 if latest is None else latest[0] + 1
            data  = _dumps(snapshot)
            conn.execute(
                f"INSERT INTO {self.t_snaps}(idx, version, nbytes, data) "
                "VALUES(%s, %s, %s, %s)",
                (index, snapshot["version"], len(data), data),
            )
            return index

    def load_snapshot(self, index: int) -> dict | None:
        row = self._conn().execute(
            f"SELECT data FROM {self.t_snaps} WHERE idx=%s", (index,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def snapshot_versions(self) -> list[tuple[int, int]]:
        return [tuple(r) for r in self._conn().execute(
            f"SELECT idx, version FROM {self.t_snaps} ORDER BY idx"
        ).fetchall()]

    def snapshot_size(self, index: int) -> int | None:
        row = self._conn().execute(
            f"SELECT nbytes FROM {self.t_snaps} WHERE idx=%s", (index,)
        ).fetchone()
        return None if row is None else row[0]
