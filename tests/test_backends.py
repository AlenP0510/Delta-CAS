"""
Backend contract tests: every backend must pass the same suite.

To add a backend, add a factory to BACKENDS.

Postgres runs when DELTA_CAS_PG_DSN is set, e.g.
    DELTA_CAS_PG_DSN="postgresql://user@localhost/dcas_test" pytest
Each test gets its own table prefix, dropped afterwards.
"""
import hashlib
import json
import multiprocessing as mp
import os
import threading

import pytest

from delta_cas import (
    Store, Agent, Executor, ActionAwareMixin, EpochCoordinator,
    action_changes, list_actions, SUCCESS, PENDING,
    FileBackend, SQLiteBackend,
)
from delta_cas.backends import CorruptDeltaError
from delta_cas.core import Delta, Snapshot


def _file(tmp):   return FileBackend(os.path.join(tmp, "state"))
def _sqlite(tmp): return SQLiteBackend(os.path.join(tmp, "state.db"))

BACKENDS = {"file": _file, "sqlite": _sqlite}

PG_DSN = os.environ.get("DELTA_CAS_PG_DSN")
if PG_DSN:
    def _postgres(tmp):
        from delta_cas.backends.postgres import PostgresBackend
        prefix = "t_" + hashlib.sha1(tmp.encode()).hexdigest()[:12]
        return PostgresBackend(PG_DSN, table_prefix=prefix)
    BACKENDS["postgres"] = _postgres


@pytest.fixture(params=sorted(BACKENDS))
def make_store(request, tmp_path):
    factory = BACKENDS[request.param]
    if request.param == "postgres":
        request.addfinalizer(lambda: factory(str(tmp_path)).drop_tables())

    def make(**kw):
        kw.setdefault("snapshot_interval", 1000)
        kw.setdefault("circuit_breaker_ratio", None)
        return Store(backend=factory(str(tmp_path)),
                     archive_dir=str(tmp_path / "archive"), **kw)
    make.kind = request.param
    make.tmp = str(tmp_path)
    return make


@pytest.fixture
def store(make_store):
    s = make_store()
    s.init({"n": 0})
    return s


def _corrupt(store, version, kind):
    """Make the stored record for `version` unreadable."""
    if kind == "file":
        with open(store._delta_path(version), "w") as f:
            f.write('{"half": ')
    elif kind == "sqlite":
        conn = store.backend._conn()
        conn.execute("UPDATE deltas SET data='{\"half\": ' WHERE version=?", (version,))
    else:
        store.backend._conn().execute(
            f"UPDATE {store.backend.t_deltas} SET data='{{\"half\": ' WHERE version=%s",
            (version,))


def _delete(store, version, kind):
    if kind == "file":
        os.remove(store._delta_path(version))
    elif kind == "sqlite":
        store.backend._conn().execute("DELETE FROM deltas WHERE version=?", (version,))
    else:
        store.backend._conn().execute(
            f"DELETE FROM {store.backend.t_deltas} WHERE version=%s", (version,))


# ── Basic CAS ────────────────────────────────────────────────

class TestCAS:
    def test_init_is_idempotent(self, make_store):
        s = make_store()
        s.init({"n": 1})
        s.init({"n": 999})
        assert s.read() == ({"n": 1}, 0)

    def test_empty_store_reads_empty(self, make_store):
        assert make_store().read() == ({}, 0)

    def test_write_and_read(self, store):
        assert store.write("a", 0, {"n": 1, "x.y.z": 2}) == (True, 1)
        assert store.read() == ({"n": 1, "x": {"y": {"z": 2}}}, 1)

    def test_stale_base_is_rejected(self, store):
        store.write("a", 0, {"n": 1})
        assert store.write("b", 0, {"n": 2}) == (False, 1)
        assert store.read()[0]["n"] == 1

    def test_future_base_is_rejected(self, store):
        assert store.write("a", 5, {"n": 1}) == (False, 0)

    def test_persists_across_reopen(self, make_store):
        s = make_store(); s.init({"n": 0})
        s.write("a", 0, {"n": 7})
        s.backend.close()
        s2 = make_store()
        assert s2.read() == ({"n": 7}, 1)

    def test_history_and_read_at(self, store):
        for i in range(1, 4):
            store.write("a", i - 1, {"n": i * 10})
        assert [h["version"] for h in store.history()] == [1, 2, 3]
        assert [h["version"] for h in store.history(from_version=2)] == [3]
        assert store.read_at(2)["n"] == 20
        assert store.read_at(0)["n"] == 0

    def test_head(self, store):
        store.write("a", 0, {"n": 1})
        h = store.head()
        assert h.current_version == 1 and h.total_deltas_since_snapshot == 1
        assert h.delta_bytes_since_snapshot == len('{"n":1}')
        assert store._load_meta()["current_version"] == 1


# ── Backend-level invariants ─────────────────────────────────

class TestInvariants:
    def test_append_requires_version_base_plus_one(self, store):
        d = Delta(version=3, base_version=0, changes={"n": 1}, agent_id="a").to_dict()
        assert store.backend.append(d, 1) is None

    def test_put_delta_refuses_uncommitted_version(self, store):
        d = Delta(version=1, base_version=0, changes={"n": 1}, agent_id="a").to_dict()
        assert store.backend.put_delta(d) is False
        assert store.read() == ({"n": 0}, 0)

    def test_put_delta_never_overwrites_readable(self, store):
        store.write("a", 0, {"n": 1})
        other = Delta(version=1, base_version=0, changes={"n": 99}, agent_id="b").to_dict()
        assert store.backend.put_delta(other) is False
        assert store.read()[0]["n"] == 1

    def test_snapshot_never_moves_backwards(self, store):
        for i in range(1, 4):
            store.write("a", i - 1, {"n": i})
        assert store.compact_now() is not None
        old = Snapshot(version=1, state={"n": -1}).to_dict()
        assert store.backend.save_snapshot(old) is None
        assert store.compact_now() is None           # already at current version
        assert store.read() == ({"n": 3}, 3)

    def test_corrupt_record_raises_and_is_skipped(self, make_store, store):
        store.write("a", 0, {"n": 1})
        store.write("a", 1, {"m": 2})
        _corrupt(store, 1, make_store.kind)
        with pytest.raises(CorruptDeltaError):
            store.backend.get_delta(1)
        assert store.read() == ({"n": 0, "m": 2}, 2)

    def test_recover_repairs_corrupt_and_missing(self, make_store, store):
        store.write("a", 0, {"n": 1})
        store.write("a", 1, {"m": 2})
        _corrupt(store, 1, make_store.kind)
        _delete(store, 2, make_store.kind)
        assert sorted(store.recover()) == [1, 2]
        assert store.read() == ({"n": 1, "m": 2}, 2)


# ── Compaction ───────────────────────────────────────────────

class TestCompaction:
    def test_hard_cap(self, make_store):
        s = make_store(snapshot_interval=3); s.init({"n": 0})
        for i in range(1, 8):
            s.write("a", i - 1, {"n": i})
        assert s.head().latest_snapshot_version == 6
        assert s.read() == ({"n": 7}, 7)
        assert s.read_at(4)["n"] == 4

    def test_cumulative_circuit_breaker(self, make_store):
        s = make_store(circuit_breaker_ratio=0.5); s.init({"data": "x" * 1000})
        v = 0
        while s.head().latest_snapshot_index == 0:
            ok, v = s.write("a", v, {"k": v})
            assert ok and v < 300
        assert v > 1
        assert s.head().delta_bytes_since_snapshot == 0
        assert s.read()[0]["k"] == v - 1


# ── Concurrency ──────────────────────────────────────────────

class Counter(Agent):
    MAX_RETRIES = 200
    RETRY_DELAY = 0.001

    def compute_changes(self, state, version):
        return {"n": state.get("n", 0) + 1}


class TestConcurrency:
    def test_threads(self, make_store):
        s = make_store(snapshot_interval=7); s.init({"n": 0})
        results = []
        def run(i):
            results.append(Counter(f"t{i}", s).run()[0])
        ts = [threading.Thread(target=run, args=(i,)) for i in range(12)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert all(results)
        assert s.read() == ({"n": 12}, 12)

    def test_processes(self, make_store):
        s = make_store(); s.init({"n": 0})
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_proc_worker,
                             args=(make_store.kind, make_store.tmp, f"p{i}", 5))
                 for i in range(4)]
        for p in procs: p.start()
        for p in procs: p.join(60)
        assert all(p.exitcode == 0 for p in procs)
        assert s.read() == ({"n": 20}, 20)


def _proc_worker(kind, tmp, agent_id, n):
    s = Store(backend=BACKENDS[kind](tmp), archive_dir=os.path.join(tmp, "archive"),
              snapshot_interval=6, circuit_breaker_ratio=None)
    for _ in range(n):
        ok, _ = Counter(agent_id, s).run()
        if not ok:
            raise SystemExit(1)


# ── Agents, WAL and actions on every backend ─────────────────

class Declarer(ActionAwareMixin, Agent):
    def compute_changes(self, state, version):
        if self.check_action_conflict(state, "send", "KEY") in ("pivot", "abort"):
            return {}
        return action_changes("send", {}, self.agent_id, idempotency_key="KEY")


class Exec(Executor):
    def __init__(self, *a, fail=False, **k):
        super().__init__(*a, **k); self.fail = fail; self.calls = 0
    def execute(self, action):
        self.calls += 1
        return not self.fail


class TestProtocolOnBackend:
    def test_action_executes_once(self, store):
        Declarer("a", store).run(); Exec("e", store, fail=True).run_pending()
        Declarer("a", store).run(); ok = Exec("e", store); ok.run_pending()
        Declarer("a", store).run(); again = Exec("e", store); again.run_pending()
        assert (ok.calls, again.calls) == (1, 0)
        state, _ = store.read()
        assert len(list_actions(state, status=SUCCESS)) == 1
        assert list_actions(state, status=PENDING) == []

    def test_two_executors_race(self, store):
        Declarer("a", store).run()
        e1, e2 = Exec("e1", store), Exec("e2", store)
        ts = [threading.Thread(target=e.run_pending) for e in (e1, e2)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert e1.calls + e2.calls == 1

    def test_wal_restores_lost_committed_delta(self, make_store, store):
        agent = Counter("a", store)
        _, ver = agent.run()
        os.remove(agent._committed_marker(ver))
        _delete(store, ver, make_store.kind)
        agent.run()
        assert store.backend.get_delta(ver) is not None
        assert store.read() == ({"n": 2}, 2)

    def test_wal_discards_uncommitted(self, store):
        agent = Counter("a", store)
        agent._write_wal(Delta(version=1, base_version=0, changes={"n": 99}, agent_id="a"))
        agent.run()
        assert store.read() == ({"n": 1}, 1)
        assert agent.uncommitted_wal() == []

    def test_epoch(self, make_store):
        s = make_store(); s.init({"n": 0})
        epoch = EpochCoordinator(interval=3)
        for _ in range(3):
            Counter("a", s, epoch=epoch).run()
        assert s.head().epoch == 1
        assert s.head().latest_snapshot_version == 3


# ── Clock, fencing and sweep races ───────────────────────────

from datetime import timedelta
from delta_cas import CLAIMED, FAILED


class SkewedBackend:
    """Wraps a backend whose clock is far from this machine's."""
    def __init__(self, inner, skew):
        self._inner, self._skew = inner, skew
    def __getattr__(self, name):
        return getattr(self._inner, name)
    def now(self):
        return self._inner.now() + self._skew


class TestClockAndFencing:
    def test_executor_uses_store_clock(self, make_store):
        base = make_store()
        s = Store(backend=SkewedBackend(base.backend, timedelta(hours=-2)),
                  archive_dir=base.archive_dir, circuit_breaker_ratio=None)
        s.init({})

        class D(ActionAwareMixin, Agent):
            def compute_changes(self, state, version):
                return self.declare_action("send", {}, "K", expires_seconds=300)
        D("a", s).run()
        e = Exec("e", s)
        assert e.run_pending()["succeeded"] == 1   # not judged by the local clock
        assert e.calls == 1

    def test_claim_token_grows(self, store):
        Declarer("a", store).run()
        e = Exec("e", store)
        state, _ = store.read()
        action = list_actions(state, status=PENDING)[0]
        c1 = e._claim(action)
        assert c1["claim_token"] == store.head().current_version
        store.write("x", store.head().current_version,
                    {f"actions.{action['id']}.status": PENDING})
        c2 = Exec("e2", store)._claim(action)
        assert c2["claim_token"] > c1["claim_token"]

    def test_stale_executor_cannot_overwrite_new_claimers_result(self, store):
        Declarer("a", store).run()
        state, _ = store.read()
        action = list_actions(state, status=PENDING)[0]
        aid = action["id"]

        slow = Exec("slow", store, claim_ttl=1)
        mine = slow._claim(action)                     # slow claims, then stalls
        store.write("x", store.head().current_version,
                    {f"actions.{aid}.claimed_at": "2000-01-01T00:00:00"})
        fast = Exec("fast", store, claim_ttl=1)
        assert fast.run_pending()["succeeded"] == 1    # sweeps, re-claims, succeeds

        # The slow executor wakes up and reports failure with its old token.
        assert slow._write_result(aid, FAILED, "late", 1, mine["claim_token"]) is False
        state, _ = store.read()
        assert state["actions"][aid]["status"] == SUCCESS
        assert state["actions"][aid]["claimed_by"] == "fast"

    def test_result_after_release_but_before_reclaim_is_kept(self, store):
        Declarer("a", store).run()
        state, _ = store.read()
        action = list_actions(state, status=PENDING)[0]
        aid = action["id"]
        e = Exec("e", store, claim_ttl=1)
        mine = e._claim(action)
        store.write("x", store.head().current_version,
                    {f"actions.{aid}.claimed_at": "2000-01-01T00:00:00"})
        assert e.sweep_expired_claims() == 1          # back to pending
        assert e._write_result(aid, SUCCESS, None, 0, mine["claim_token"]) is True
        state, _ = store.read()
        assert state["actions"][aid]["status"] == SUCCESS

    def test_sweep_does_not_revert_a_result_that_landed_meanwhile(self, store):
        Declarer("a", store).run()
        state, _ = store.read()
        aid = list_actions(state, status=PENDING)[0]["id"]
        worker = Exec("w", store, claim_ttl=1)
        mine = worker._claim(state["actions"][aid])
        store.write("x", store.head().current_version,
                    {f"actions.{aid}.claimed_at": "2000-01-01T00:00:00"})
        stale_view = store.read()                      # sweeper sees "claimed, expired"
        worker._write_result(aid, SUCCESS, None, 0, mine["claim_token"])

        class StaleOnce:
            def __init__(self, real): self.real, self.used = real, False
            def __getattr__(self, n): return getattr(self.real, n)
            def read(self):
                if not self.used:
                    self.used = True
                    return stale_view
                return self.real.read()

        sweeper = Exec("sweeper", StaleOnce(store), claim_ttl=1)
        assert sweeper.sweep_expired_claims() == 0
        state, _ = store.read()
        assert state["actions"][aid]["status"] == SUCCESS


# ── Many "machines": separate processes, separate local dirs ─

KEYS = [f"job-{i}" for i in range(8)]


def _machine(kind, tmp, name, effects_path):
    s = Store(backend=BACKENDS[kind](tmp),
              archive_dir=os.path.join(tmp, f"archive-{name}"),   # own local disk
              snapshot_interval=15, circuit_breaker_ratio=None)

    class Planner(ActionAwareMixin, Agent):
        MAX_RETRIES, RETRY_DELAY = 200, 0.001
        def __init__(self, *a, key, **k):
            super().__init__(*a, **k); self.key = key
        def compute_changes(self, state, version):
            if self.check_action_conflict(state, "job", self.key) in ("pivot", "abort"):
                return {}
            return self.declare_action("job", {"key": self.key}, self.key)

    class Worker(Executor):
        def execute(self, action):
            with open(effects_path, "a") as f:          # the external side effect
                f.write(f"{action['payload']['key']} {name}\n")
            return True

    for key in KEYS:                                     # every machine plans every job
        if not Planner(name, s, key=key).run()[0]:
            raise SystemExit(1)
    w = Worker(name, s)
    for _ in range(50):
        w.run_pending()
        state, _ = s.read()
        if all(a["status"] == SUCCESS for a in state.get("actions", {}).values()) \
                and len(state.get("actions", {})) >= len(KEYS):
            break


class TestManyMachines:
    def test_each_job_runs_exactly_once(self, make_store):
        s = make_store(); s.init({})
        effects = os.path.join(make_store.tmp, "effects.log")
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_machine,
                             args=(make_store.kind, make_store.tmp, f"m{i}", effects))
                 for i in range(4)]
        for p in procs: p.start()
        for p in procs: p.join(120)
        assert all(p.exitcode == 0 for p in procs)

        lines = open(effects).read().split()
        done = sorted(lines[0::2])
        assert done == sorted(KEYS)                      # each exactly once
        state, _ = s.read()
        assert len(state["actions"]) == len(KEYS)
        assert all(a["status"] == SUCCESS for a in state["actions"].values())


class TestTimestamps:
    def test_mixed_time_zones_compare_by_instant(self):
        from datetime import datetime, timezone, timedelta as td
        from delta_cas import is_action_timed_out, is_claim_expired
        tokyo = timezone(td(hours=9))
        now_utc = datetime.now(timezone.utc)
        expires_in_tokyo = (now_utc + td(minutes=5)).astimezone(tokyo).isoformat(timespec="seconds")
        assert not is_action_timed_out({"expires_at": expires_in_tokyo}, now=now_utc)
        assert is_action_timed_out({"expires_at": expires_in_tokyo}, now=now_utc + td(minutes=6))
        claimed_in_tokyo = now_utc.astimezone(tokyo).isoformat(timespec="seconds")
        assert not is_claim_expired({"claimed_at": claimed_in_tokyo}, 60, now=now_utc)

    def test_legacy_naive_timestamps_read_as_local(self):
        from datetime import datetime, timedelta as td
        from delta_cas import is_action_timed_out
        past = (datetime.now() - td(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S")
        future = (datetime.now() + td(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S")
        assert is_action_timed_out({"expires_at": past})
        assert not is_action_timed_out({"expires_at": future})

    def test_declared_timestamps_carry_offset(self, store):
        Declarer("a", store).run()
        state, _ = store.read()
        a = list_actions(state)[0]
        from datetime import datetime
        assert datetime.fromisoformat(a["expires_at"]).tzinfo is not None
