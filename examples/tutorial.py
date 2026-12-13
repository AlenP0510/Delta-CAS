"""
delta-cas tutorial: homework reminders
=====================================

Two agents share one Store:

  * Planner   — records new homework in the shared state
  * Reminder  — declares one "send_email" action per homework

Two executors (e.g. two machines) run concurrently and execute pending
actions. Everything is then run a second time, as a cron job or a restart
would, to show that no reminder is sent twice.

Run from the repo root:   python examples/tutorial.py
"""
import logging
import os
import shutil
import sys
import tempfile
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from delta_cas import Store, Agent, ActionAwareMixin, Executor, list_actions

logging.getLogger("delta_cas").setLevel(logging.ERROR)   # keep the demo output clean

SENT = []                                   # stand-in for a mail server


def send_email(to, text):
    SENT.append(text)
    print(f"    send_email(to={to!r}, text={text!r})")


# ── Agents: read state, return changes ──────────────────────────

class Planner(Agent):
    def __init__(self, agent_id, store, homework):
        super().__init__(agent_id, store)
        self.homework = homework            # e.g. fetched from Google Classroom

    def compute_changes(self, state, version):
        changes = {}
        for hw_id, title in self.homework.items():
            if hw_id not in state["homework"]:
                changes[f"homework.{hw_id}"] = {"title": title, "done": False}
        return changes                      # {} = no write


class Reminder(ActionAwareMixin, Agent):
    def compute_changes(self, state, version):
        changes = {}
        for hw_id, hw in state["homework"].items():
            key = f"remind-{hw_id}"         # idempotency key: one reminder per homework
            if self.check_action_conflict(state, "send_email", key) != "none":
                continue                    # already pending, claimed or succeeded
            changes.update(self.declare_action(
                "send_email",
                {"to": "me", "text": f"Don't forget: {hw['title']}"},
                idempotency_key=key,
            ))
        return changes


# ── Executor: performs the side effect ──────────────────────────

class Mailer(Executor):
    def execute(self, action):
        send_email(action["payload"]["to"], action["payload"]["text"])
        return True                         # False or an exception = failed


def describe(trigger):
    """Turn a delta's trigger into a short human-readable line."""
    if trigger.startswith("claim_"):
        return f"claimed  {trigger[len('claim_'):]}"
    if trigger.startswith("result_"):
        aid, _, status = trigger[len("result_"):].rpartition("_")
        return f"finished {aid} → {status}"
    return trigger


def main():
    workdir = tempfile.mkdtemp(prefix="delta_cas_tutorial_")
    try:
        store = Store(os.path.join(workdir, "state"),
                      archive_dir=os.path.join(workdir, "archive"))
        store.init({"homework": {}})

        homework = {"hw1": "Math worksheet 3", "hw2": "History essay draft"}

        print("Run 1: agents write, two executors run concurrently")
        Planner("planner", store, homework).run(trigger="record homework")
        Reminder("reminder", store).run(trigger="declare reminders")
        results = {}
        racers = [threading.Thread(
                      target=lambda n=n: results.__setitem__(n, Mailer(n, store).run_pending()))
                  for n in ("laptop", "server")]
        for t in racers: t.start()
        for t in racers: t.join()
        for name, counts in sorted(results.items()):
            print(f"    {name}: sent {counts['succeeded']}")

        print("\nRun 2: same agents and executors again (retry / restart)")
        Planner("planner", store, homework).run(trigger="record homework")
        Reminder("reminder", store).run(trigger="declare reminders")
        print(f"    laptop: sent {Mailer('laptop', store).run_pending()['succeeded']}")

        state, version = store.read()
        done = list_actions(state, status="success")
        print(f"\nEmails sent: {len(SENT)} (expected 2)")
        print(f"Actions succeeded: {len(done)}, store version: v{version}")

        print("\nstore.history():")
        for d in store.history():
            print(f"    v{d['version']:<2} {d['agent_id']:<9} {describe(d['trigger'])}")

        assert len(SENT) == 2
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
