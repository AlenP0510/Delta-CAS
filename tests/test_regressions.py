"""Regression tests for the bugs fixed in 0.3.1."""
import json
import os
import time

import pytest

from delta_cas import (
    Store, Agent, Executor, ActionAwareMixin,
    action_changes, find_duplicate_action, list_actions,
    SUCCESS, FAILED, PENDING,
)
from delta_cas.intent import _on_error_result, intent_is_valid
from delta_cas.storage import delta_path, snapshot_path


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "state"), str(tmp_path / "archive"),
              snapshot_interval=50, circuit_breaker_ratio=None)
    s.init({})
    return s


class Declarer(ActionAwareMixin, Agent):
    max_attempts = None

    def compute_changes(self, state, version):
        c = self.check_action_conflict(state, "send", "KEY", self.max_attempts)
        if c in ("pivot", "abort", "exhausted"):
            return {}
        return action_changes("send", {}, self.agent_id, idempotency_key="KEY")


class CountingExec(Executor):
    def __init__(self, *a, fail=False, **k):
        super().__init__(*a, **k)
        self.fail = fail
        self.calls = 0

    def execute(self, action):
        self.calls += 1
        return not self.fail


# ── Idempotency across several records with the same key ─────

class TestIdempotencyAcrossRetries:
    def test_no_second_execution_after_fail_then_success(self, store):
        Declarer("a", store).run()
        CountingExec("e", store, fail=True).run_pending()
        Declarer("a", store).run()
        ok = CountingExec("e", store)
        ok.run_pending()
        assert ok.calls == 1

        # Third round must be a no-op: the key already succeeded.
        Declarer("a", store).run()
        again = CountingExec("e", store)
        again.run_pending()
        assert again.calls == 0

        state, _ = store.read()
        assert len(list_actions(state, status=SUCCESS)) == 1
        assert list_actions(state, status=PENDING) == []

    def test_find_duplicate_prefers_success_over_older_failure(self, store):
        Declarer("a", store).run()
        CountingExec("e", store, fail=True).run_pending()
        Declarer("a", store).run()
        CountingExec("e", store).run_pending()
        state, _ = store.read()
        assert find_duplicate_action(state, "send", "KEY")["status"] == SUCCESS

    def test_pivot_when_retry_in_flight_after_failure(self, store):
        Declarer("a", store).run()
        CountingExec("e", store, fail=True).run_pending()
        Declarer("a", store).run()          # new pending attempt
        state, _ = store.read()
        assert Declarer("a", store).check_action_conflict(state, "send", "KEY") == "pivot"

    def test_exhausted_after_max_attempts(self, store):
        class Limited(Declarer):
            max_attempts = 2
        for _ in range(2):
            Limited("a", store).run()
            CountingExec("e", store, fail=True).run_pending()
        state, _ = store.read()
        a = Limited("a", store)
        assert a.check_action_conflict(state, "send", "KEY", max_attempts=2) == "exhausted"
        a.run()
        state, _ = store.read()
        assert list_actions(state, status=PENDING) == []

    def test_without_max_attempts_failures_still_retry(self, store):
        for _ in range(3):
            Declarer("a", store).run()
            CountingExec("e", store, fail=True).run_pending()
        state, _ = store.read()
        assert Declarer("a", store).check_action_conflict(state, "send", "KEY") == "retry"


class TestFailureReason:
    def test_false_return_records_error(self, store):
        Declarer("a", store).run()
        CountingExec("e", store, fail=True).run_pending()
        state, _ = store.read()
        failed = list_actions(state, status=FAILED)
        assert failed and failed[0]["error"] == "execute() returned False"


# ── WAL recovery only restores committed versions ────────────

class Inc(Agent):
    def compute_changes(self, state, version):
        return {"n": state.get("n", 0) + 1}


class TestWalRecovery:
    def test_uncommitted_wal_beyond_current_is_not_restored(self, store):
        agent = Inc("a", store)
        # Simulate a crash after the WAL write but before the CAS.
        from delta_cas.core import Delta
        ghost = Delta(version=1, base_version=0, changes={"n": 99}, agent_id="a")
        agent._write_wal(ghost)

        agent.run()                          # pre-flight must discard the ghost
        state, ver = store.read()
        assert state["n"] == 1 and ver == 1
        assert os.path.exists(agent._aborted_marker(1)) or os.path.exists(
            agent._committed_marker(1))
        assert agent.uncommitted_wal() == []

    def test_wal_that_lost_cas_race_is_marked_aborted(self, store):
        a, b = Inc("a", store), Inc("b", store)
        from delta_cas.core import Delta
        # a wrote its WAL for v1, then b won v1.
        a._write_wal(Delta(version=1, base_version=0, changes={"n": 1}, agent_id="a"))
        b.run()
        a.run()
        assert os.path.exists(a._aborted_marker(1))
        state, ver = store.read()
        assert state["n"] == 2 and ver == 2

    def test_recover_ignores_versions_beyond_current(self, store):
        store.write("a", 0, {"n": 1})
        from delta_cas.core import Delta
        from delta_cas.storage import atomic_write_json
        orphan = Delta(version=2, base_version=1, changes={"n": 5}, agent_id="a")
        atomic_write_json(store._local_delta("a", 2), orphan.to_dict())
        assert store.recover() == []
        assert not os.path.exists(delta_path(store.state_dir, 2))

    def test_wal_versions_above_9999(self, store):
        agent = Inc("a", store)
        from delta_cas.core import Delta
        agent._write_wal(Delta(version=12345, base_version=12344,
                               changes={"n": 1}, agent_id="a"))
        assert [d.version for d in agent.uncommitted_wal()] == [12345]


# ── Storage robustness ───────────────────────────────────────

class TestStorage:
    def test_corrupt_delta_json_is_skipped_not_fatal(self, store):
        store.write("a", 0, {"n": 1})
        store.write("a", 1, {"m": 2})
        with open(delta_path(store.state_dir, 1), "w") as f:
            f.write('{"type": "delta", "vers')     # half-written file
        state, ver = store.read()
        assert ver == 2 and state == {"m": 2}

    def test_delta_write_leaves_no_temp_files(self, store):
        store.write("a", 0, {"n": 1})
        assert not [f for f in os.listdir(store.state_dir) if f.endswith(".tmp")]


class TestCumulativeCircuitBreaker:
    def test_many_small_deltas_eventually_compact(self, tmp_path):
        s = Store(str(tmp_path / "s"), str(tmp_path / "a"),
                  snapshot_interval=1000, circuit_breaker_ratio=0.5)
        s.init({"data": "x" * 1000})
        snap_size = os.path.getsize(snapshot_path(s.state_dir, 0))
        v = 0
        # Each delta is tiny on its own; only the running total can trip it.
        while not os.path.exists(snapshot_path(s.state_dir, 1)):
            ok, v = s.write("a", v, {"k": v})
            assert ok and v < 200
        meta = json.load(open(os.path.join(s.state_dir, "meta.json")))
        assert meta["delta_bytes_since_snapshot"] == 0
        assert v > 1        # not on the first write
        state, _ = s.read()
        assert state["k"] == v - 1 and len(state["data"]) == 1000
        assert snap_size > 0

    def test_single_small_delta_on_tiny_snapshot_no_longer_always_compacts(self, tmp_path):
        s = Store(str(tmp_path / "s"), str(tmp_path / "a"),
                  snapshot_interval=1000, circuit_breaker_ratio=0.8)
        s.init({"data": "x" * 200})
        s.write("a", 0, {"k": 1})
        assert not os.path.exists(snapshot_path(s.state_dir, 1))


# ── Intent on_error ──────────────────────────────────────────

class TestIntentOnError:
    def test_allow(self):
        assert intent_is_valid(_on_error_result("allow", "a", "g", RuntimeError()))

    def test_deny(self):
        assert not intent_is_valid(_on_error_result("deny", "a", "g", RuntimeError()))


# ── Executor crashing inside execute() ───────────────────────

class ProcessDied(BaseException):
    """Simulates the process dying: not caught by `except Exception`."""


class CrashingExec(Executor):
    calls = 0

    def execute(self, action):
        type(self).calls += 1
        raise ProcessDied()


def _run_crashing(store, rounds, **kw):
    for _ in range(rounds):
        try:
            CrashingExec("e", store, claim_ttl=0, **kw).run_pending()
        except ProcessDied:
            pass
        time.sleep(1.05)            # timestamps have 1 s resolution


class TestCrashLoop:
    def test_crash_in_execute_is_bounded_by_max_retries(self, store):
        CrashingExec.calls = 0
        store.write("a", 0, action_changes("send", {}, "a", "K"))
        _run_crashing(store, rounds=5, max_retries=3)
        state, _ = store.read()
        action = next(iter(state["actions"].values()))
        assert CrashingExec.calls == 3
        assert action["status"] == FAILED
        assert action["retry_count"] == 3
        assert "claim expired 3 times" in action["error"]

    def test_released_claim_past_deadline_is_not_executed_again(self, store):
        CrashingExec.calls = 0
        store.write("a", 0, action_changes("send", {}, "a", "K", expires_seconds=1))
        _run_crashing(store, rounds=3, max_retries=10)
        state, _ = store.read()
        action = next(iter(state["actions"].values()))
        assert CrashingExec.calls == 1
        assert action["status"] == FAILED
        assert action["error"].startswith("timeout")

    def test_timed_out_pending_action_is_never_claimed(self, store):
        from datetime import datetime, timedelta
        store.write("a", 0, action_changes(
            "send", {}, "a", "K", now=datetime.now().astimezone() - timedelta(hours=1)))
        e = CountingExec("e", store)
        state, _ = store.read()
        assert e._process_one(next(iter(state["actions"].values()))) == "failed"
        assert e.calls == 0


class TestActionOrdering:
    def test_sorted_by_instant_not_by_string(self):
        from delta_cas import find_actions_by_key, list_actions
        state = {"actions": {
            # 10:30 in Tokyo (= 01:30 UTC) is *earlier* than 09:00 in London
            # (= 09:00 UTC), although "10:30" sorts after "09:00" as a string.
            "later":   {"id": "later", "type": "t", "idempotency_key": "k",
                        "status": "failed", "declared_at": "2026-04-02T09:00:00+00:00"},
            "earlier": {"id": "earlier", "type": "t", "idempotency_key": "k",
                        "status": "failed", "declared_at": "2026-04-02T10:30:00+09:00"},
        }}
        assert [a["id"] for a in find_actions_by_key(state, "t", "k")] == ["earlier", "later"]
        assert [a["id"] for a in list_actions(state)] == ["earlier", "later"]

    def test_same_second_ties_broken_by_id_and_bad_timestamps_tolerated(self):
        from delta_cas import list_actions
        state = {"actions": {
            "b": {"id": "b", "declared_at": "2026-04-02T09:00:00+00:00"},
            "a": {"id": "a", "declared_at": "2026-04-02T09:00:00+00:00"},
            "x": {"id": "x", "declared_at": "not a time"},
            "n": {"id": "n", "declared_at": "2026-04-02T01:00:00"},      # legacy naive
        }}
        ids = [a["id"] for a in list_actions(state)]
        assert ids[0] == "x" and ids.index("a") < ids.index("b")


class TestTimestampFormat:
    def test_delta_and_action_timestamps_share_one_format(self, store):
        from datetime import datetime
        Declarer("a", store).run()
        delta = store.history()[0]
        action = next(iter(store.read()[0]["actions"].values()))
        for ts in (delta["timestamp"], action["declared_at"]):
            assert datetime.fromisoformat(ts).tzinfo is not None
