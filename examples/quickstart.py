"""
delta-cas quickstart
====================
Shows the three main layers: CAS writes, Agent, and Action.
Run from the repo root: python examples/quickstart.py
"""
import shutil
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from delta_cas import (
    Store, Agent, EpochCoordinator,
    PENDING, SUCCESS,
    action_changes, list_actions,
    Executor, ActionAwareMixin,
)


def main():
    # ── Setup ──────────────────────────────────────────────────
    for d in ["./tmp_state", "./tmp_archive"]:
        if os.path.exists(d):
            shutil.rmtree(d)

    store = Store("./tmp_state", "./tmp_archive",
                  snapshot_interval=10, circuit_breaker_ratio=0.8)
    store.init({"score": 0, "tasks": [], "actions": {}})
    epoch = EpochCoordinator(interval=5)
    print("Store initialized.\n")

    # ── Layer 1: raw CAS writes ───────────────────────────────
    print("── Layer 1: raw CAS writes ──")
    ok, ver = store.write("manual", 0, {"score": 10, "tasks": ["GRE prep"]})
    print(f"  Write: {'✓' if ok else '✗'} → v{ver}")

    # CAS conflict — stale base
    ok2, ver2 = store.write("stale", 0, {"score": 99})
    print(f"  Stale write: {'✓ (unexpected)' if ok2 else '✗ correctly rejected'}")

    state, ver = store.read()
    print(f"  State: score={state['score']}  v{ver}\n")

    # ── Layer 2: Agent ────────────────────────────────────────
    print("── Layer 2: Agent ──")

    class ScoreAgent(Agent):
        def __init__(self, agent_id, inc):
            super().__init__(agent_id, store, epoch=epoch)
            self.inc = inc
        def describe_goal(self):
            return f"Increment score by {self.inc}"
        def compute_changes(self, state, version):
            return {"score": state.get("score", 0) + self.inc}

    for i, inc in enumerate([1, 2, 3], start=1):
        ok, ver = ScoreAgent(f"agent_{i}", inc).run()
        print(f"  agent_{i} (+{inc}): {'✓' if ok else '✗'} → v{ver}")

    state, ver = store.read()
    print(f"  Score after agents: {state['score']}  v{ver}")
    meta = store._load_meta()
    print(f"  Epochs completed: {meta['epoch']}\n")

    # ── Layer 3: Action (Outbox Pattern) ──────────────────────
    print("── Layer 3: Action ──")

    class ReportAgent(ActionAwareMixin, Agent):
        def describe_goal(self):
            return "Send weekly report email"
        def compute_changes(self, state, version):
            conflict = self.check_action_conflict(
                state, "send_email", "weekly-report-2026"
            )
            if conflict == "abort":
                print("  ReportAgent: action already succeeded — aborting")
                return {}
            if conflict == "pivot":
                print("  ReportAgent: action pending — pivoting")
                return {}
            changes = {}
            changes.update(action_changes(
                action_type="send_email",
                payload={"to": "user@example.com", "subject": "Weekly report"},
                agent_id=self.agent_id,
                idempotency_key="weekly-report-2026",
                expires_seconds=300,
            ))
            return changes

    state, ver = store.read()
    ReportAgent("report_agent", store).run()
    state, ver = store.read()
    pending = list_actions(state, status=PENDING, action_type="send_email")
    print(f"  Pending email actions: {len(pending)}")

    class EmailExecutor(Executor):
        def execute(self, action):
            print(f"  Executing: send_email to {action['payload'].get('to')}")
            return True   # simulate success

    counts = EmailExecutor("email_exec", store).run_pending()
    print(f"  Executor: {counts}")

    state, _ = store.read()
    succeeded = list_actions(state, status=SUCCESS)
    print(f"  Succeeded actions: {len(succeeded)}")

    # Second run — should abort (action already succeeded)
    ReportAgent("report_agent", store).run()

    # ── Cleanup ───────────────────────────────────────────────
    for d in ["./tmp_state", "./tmp_archive"]:
        shutil.rmtree(d)
    print("\nDone.")


if __name__ == "__main__":
    main()
