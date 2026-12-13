# Delta-CAS

Shared, versioned state for multi-agent systems, with deduplicated execution of external side effects.

![python](https://img.shields.io/badge/python-3.11%2B-blue)
![dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)
![backends](https://img.shields.io/badge/backends-files%20%7C%20SQLite%20%7C%20PostgreSQL-informational)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

delta-cas is a Python library for agents that read and write common state and trigger side effects such as emails, API calls or tool calls. It provides:

- **Optimistic concurrency control.** Every write is a compare-and-swap against a single global version. A conflicting write is rejected; the agent re-reads, recomputes and retries.
- **An outbox for side effects.** Agents declare actions in the same atomic write as their state changes. Executors claim actions with a fencing token, execute them and record the result. Actions are deduplicated by idempotency key.
- **An append-only delta log with snapshots.** Full change history, point-in-time reads, and crash recovery through a per-agent write-ahead log.
- **Pluggable storage.** JSON files or SQLite on one machine, PostgreSQL across machines. The agent code is the same for all three.

No required dependencies.

## Motivation

Agents that share state and act on external systems typically run into three problems:

1. **Lost updates.** Two agents read the same state and both write back; one change is silently overwritten.
2. **Duplicate side effects.** Retries, restarts and overlapping scheduled runs execute the same external action more than once.
3. **No audit trail.** When the state is wrong, there is no record of which agent changed what, and when.

delta-cas addresses each of these with CAS writes, idempotent actions and an append-only log respectively.

## Install

```bash
pip install delta-cas                 # file and SQLite backends, no dependencies
pip install "delta-cas[postgres]"     # PostgreSQL backend (psycopg 3)
pip install "delta-cas[anthropic]"    # intent validation with Claude
pip install "delta-cas[openai]"       # intent validation with OpenAI-compatible APIs
pip install "delta-cas[all]"
```

## Quick start

One agent records homework, a second declares one reminder email per homework, and an executor sends the emails.

```python
from delta_cas import Store, Agent, ActionAwareMixin, Executor

store = Store("./state")
store.init({"homework": {}})

class Planner(Agent):
    def compute_changes(self, state, version):
        if "hw1" in state["homework"]:
            return {}                                  # no write
        return {"homework.hw1": {"title": "Math worksheet 3"}}

class Reminder(ActionAwareMixin, Agent):
    def compute_changes(self, state, version):
        changes = {}
        for hw_id, hw in state["homework"].items():
            key = f"remind-{hw_id}"                    # idempotency key
            if self.check_action_conflict(state, "send_email", key) == "none":
                changes.update(self.declare_action(
                    "send_email", {"text": f"Don't forget: {hw['title']}"}, key))
        return changes

class Mailer(Executor):
    def execute(self, action):
        send_email(action["payload"]["text"])
        return True                                    # False or raise = failed

Planner("planner", store).run()
Reminder("reminder", store).run()
Mailer("laptop", store).run_pending()                  # executes the action
Mailer("server", store).run_pending()                  # nothing pending
Reminder("reminder", store).run()                      # key already succeeded: no new action
```

[`examples/tutorial.py`](examples/tutorial.py) extends this with two homework items, two executors running concurrently in threads, and a second full run. Output of `python examples/tutorial.py` (action IDs and which executor wins vary between runs):

```text
Run 1: agents write, two executors run concurrently
    send_email(to='me', text="Don't forget: Math worksheet 3")
    send_email(to='me', text="Don't forget: History essay draft")
    laptop: sent 1
    server: sent 1

Run 2: same agents and executors again (retry / restart)
    laptop: sent 0

Emails sent: 2 (expected 2)
Actions succeeded: 2, store version: v6

store.history():
    v1  planner   record homework
    v2  reminder  declare reminders
    v3  server    claimed  act_3415c269dee1
    v4  server    finished act_3415c269dee1 → success
    v5  laptop    claimed  act_683855f65d45
    v6  laptop    finished act_683855f65d45 → success
```

## Architecture

```mermaid
flowchart LR
    subgraph agents["Agents"]
        P["Planner"]
        R["Reminder"]
    end
    S[("Store<br/>delta log<br/>snapshots<br/>actions")]
    subgraph executors["Executors"]
        E1["laptop"]
        E2["server"]
    end
    X(["external system"])

    P -- "CAS write" --> S
    R -- "CAS write + declare action" --> S
    S -- "claim (CAS) ✓" --> E1
    S -. "claim (CAS) ✗" .-> E2
    E1 -- "execute" --> X
    E1 -- "record result" --> S
```

Agents only write to the store. An action is declared as part of an agent's CAS write, so the state change and the action are committed together or not at all. Executors claim pending actions with a CAS write; exactly one claim per action succeeds. Each claim carries a monotonically increasing `claim_token`, and a result is recorded only if the executor's token is still the latest.

## Concepts

| Component | Role | You implement |
|---|---|---|
| `Store` | Versioned state: snapshots plus an append-only log of deltas. All writes are CAS on the current version. | — |
| `Agent` | Reads state and returns the changes to write. Handles conflicts, retries and WAL recovery. | `compute_changes(state, version)` |
| Action | A record in the state describing a side effect: `pending → claimed → success \| failed`. | `declare_action(type, payload, key)` |
| Idempotency key | Identifies an action across retries. `check_action_conflict` reports whether an action with the key is pending, succeeded or failed. | a string |
| `Executor` | Claims pending actions, performs them, records the result. Releases expired claims and times out unclaimed actions. | `execute(action) -> bool` |
| `Backend` | Storage for the delta log and snapshots. | — (`FileBackend`, `SQLiteBackend`, `PostgresBackend`) |

Other features:

- `store.history()` returns every delta with its agent, trigger and intent; `store.read_at(v)` reconstructs the state at version `v`.
- An optional intent function can reject a write that is inconsistent with the current state, e.g. using an LLM ([Intent layer](#intent-layer)).
- Automatic compaction by delta count or by cumulative delta size relative to the snapshot.

## Backends

```python
from delta_cas import Store, SQLiteBackend
from delta_cas.backends.postgres import PostgresBackend   # requires delta-cas[postgres]

store = Store("./state")                                           # FileBackend
store = Store(backend=SQLiteBackend("./state.db"))
store = Store(backend=PostgresBackend("postgresql://host/agents"))
```

| Backend | Deployment | Concurrency control |
|---|---|---|
| `FileBackend` | single machine | `fcntl` / `msvcrt` file lock |
| `SQLiteBackend` | single machine | `BEGIN IMMEDIATE` transaction, WAL journal |
| `PostgresBackend` | multiple machines | row lock on the version counter, primary key on `version` |

With `PostgresBackend`, action timestamps and timeouts use the database server's clock, and all timestamps include their UTC offset.

## When to use it

Suitable for:

- Small to medium numbers of agents (roughly up to a few dozen) sharing state and triggering side effects.
- Workloads driven by schedulers or retry loops, where duplicate execution must be avoided.
- Systems that need a complete record of state changes.

Not suitable for:

- High write throughput. All writes are serialized on one version counter; measured throughput is a few hundred committed writes per second.
- Low-latency messaging between agents. Agents communicate only through shared state.

## Guarantees and limits

- **Where it runs.** `FileBackend` and `SQLiteBackend` are for one machine (neither is safe on a network file system). `PostgresBackend` is for many machines.
- **One global version.** Every write goes through one compare-and-swap on a single version counter. That caps throughput — a few hundred committed writes per second in our tests (each including a full read), on a small machine — in exchange for a total order and full replay. A good trade for agents, whose LLM calls take seconds.
- **Clocks.** Timeouts and claim TTLs use `store.now()`: the database server's clock with Postgres, the local clock otherwise. Declare actions with `declare_action()` so declarations use the same clock. Plain `action_changes()` stamps with the local clock, which is fine as long as machine clocks are synchronized (NTP).
- **At-least-once execution, de-duplicated.** If an executor performs the side effect and then crashes before recording `success`, the claim expires after `claim_ttl` and another executor may run it again, up to `max_retries` times in total. Nothing on the client side can prevent this; if the external service accepts an idempotency key (e.g. Stripe), pass `idempotency_key` through to it to get effectively-once behaviour.
- **Reads replay history.** `read()` applies every delta since the last snapshot, and `actions` records are never removed, so state and history grow over time.
- **Skipped corrupt deltas.** A delta that fails its checksum or cannot be parsed is skipped on read with an error log; run `store.recover()` to restore it from an agent archive.

---

## Reference

### Backends in detail

`Store` holds the protocol (replay, compaction, recovery); a `Backend` holds the bytes.

```python
from delta_cas import Store, SQLiteBackend

store = Store("./state")                                # FileBackend (default)
store = Store(backend=SQLiteBackend("./state.db"))      # SQLite, standard library

from delta_cas.backends.postgres import PostgresBackend
store = Store(backend=PostgresBackend("postgresql://user:pw@db-host/agents"))
```

| Backend | Scope | Notes |
|---|---|---|
| `FileBackend(state_dir)` | one machine | JSON files + OS file lock. Same layout as 0.3.x. |
| `SQLiteBackend(path)` | one machine | One file, WAL journal mode, safe across threads and processes. |
| `PostgresBackend(dsn, table_prefix=...)` | many machines | Row lock on the version counter + primary key on `version`. Uses the database server's clock. Several stores can share a database via `table_prefix`. |

Every backend implements `delta_cas.backends.Backend` and must pass `tests/test_backends.py`. The key operation is `append(delta)`: a compare-and-swap that succeeds only if `delta.base_version` is still the current version. To add a backend, implement the interface and add a factory to `BACKENDS` in that test file.

With Postgres, each machine still keeps its own `archive_dir` (local WAL and archive); shared state lives only in the database.

```bash
# run the suite against a real Postgres too
DELTA_CAS_PG_DSN="postgresql://user@localhost/dcas_test" pytest
```

### Core concepts

#### Delta

A delta is the smallest unit of change — only the fields that actually changed, not the full state. Dot notation addresses nested keys.

```python
{"orders.o42.status": "paid"}           # sets state["orders"]["o42"]["status"]
{"tasks": ["review PR", "deploy"]}      # replaces a top-level value
```

Every `.` in a key is treated as a path separator, and there is no escape syntax. A key that itself contains a dot, such as an email address, cannot be addressed directly: `{"users.a@b.com": ...}` writes `state["users"]["a@b"]["com"]`. Either avoid dots in keys (e.g. use an ID) or write the whole parent object:

```python
users = dict(state["users"]); users["a@b.com"] = {...}
return {"users": users}
```

Every delta carries a sha256 checksum. Corrupted deltas are detected and skipped on read.

#### Compare-And-Swap

Every write is atomic:

1. Agent reads current state at version N
2. Agent computes changes
3. Agent calls `store.write(base_version=N, changes={...})`
4. If another agent wrote between step 1 and 3, the write is rejected

```python
ok, new_version = store.write(
    agent_id="my_agent",
    base_version=current_version,
    changes={"score": 10},
)
if not ok:
    # CAS conflict — new_version is the current version, use it to rebase
```

#### WAL (Write-Ahead Log)

Every agent writes its delta locally **before** attempting CAS. If the process crashes mid-write, the WAL entry is restored automatically on the next startup.

```
local_archive/
    my_agent/
        wal_0003.json       ← written before CAS
        wal_0003.committed  ← written after CAS success
        stash_0002.json     ← stashed delta from a CAS conflict
```

#### Circuit breaker

When the total size of all deltas written since the last snapshot reaches `circuit_breaker_ratio` × the snapshot size, the store compacts regardless of delta count. Prevents path-addressing overhead from exceeding raw snapshot cost.

```python
store = Store("./state",
              snapshot_interval=20,       # hard cap
              circuit_breaker_ratio=0.8)  # 80% threshold
```

#### Intent layer

Before writing, an agent generates an intent string via an LLM function. If the current state makes the action impossible (`INVALID: ...`), the agent aborts or rebases rather than writing invalid state.

```python
from delta_cas.intent import anthropic_intent_fn

class CancelOrder(Agent):
    def describe_goal(self):
        return "Cancel order o42 at the customer's request"
    def compute_changes(self, state, version):
        return {"orders.o42.status": "cancelled"}

class ShipOrder(Agent):
    def describe_goal(self):
        return "Mark order o42 as shipped. Only valid if the order is not cancelled."
    def compute_changes(self, state, version):
        return {"orders.o42.status": "shipped"}

intent_fn = anthropic_intent_fn()
CancelOrder("support", store, intent_fn=intent_fn).run()
ShipOrder("warehouse", store, intent_fn=intent_fn).run()
# ShipOrder's intent check sees status "cancelled" and returns INVALID,
# so the agent aborts instead of writing a contradictory state.
```

If the LLM call itself fails, the default (`on_error="allow"`) lets the write through. Pass `on_error="deny"` to block writes when validation is unavailable:

```python
intent_fn = anthropic_intent_fn(on_error="deny")
```

Note that the intent function receives the full state (minus `raw` / `_internal` keys), so anything stored in state is sent to the LLM provider.

Built-in intent functions:

| Function | Requires |
|---|---|
| `noop_intent_fn` | nothing — always valid (testing / no LLM) |
| `anthropic_intent_fn()` | `pip install anthropic` |
| `openai_intent_fn()` | `pip install openai` |
| `openai_intent_fn(base_url=...)` | any OpenAI-compatible API (DeepSeek, etc.) |

Any callable `(agent_id, state, goal) -> str` works as an intent function.

#### Epoch alignment

Every N versions, agents sharing the coordinator pause, a new snapshot is compacted, and they resume from the new base. Prevents slow agents from lagging arbitrarily far behind fast ones.

The pause is in-process (`threading.Event`): it coordinates threads that share one `EpochCoordinator`. Agents in other processes are not paused; their writes stay correct because of CAS.

```python
epoch = EpochCoordinator(interval=5)
agent = MyAgent("a", store, epoch=epoch)
```


### Action layer — irreversible external effects

The action layer solves the "did this already happen?" problem for irreversible external actions (API calls, emails, MCP tool calls, etc.).

**Core principle: Commit first. Execute only if commit succeeds.**

```
V_n = V_(n-1) + S_(n-1) + {A_i} + A_status(pending → claimed → success | failed)
```

#### Action lifecycle

```
pending  →  claimed  →  success
                     →  failed
claimed  →  pending      (claim expired; retry_count + 1)
claimed  →  failed       (claim expired and retry_count reached max_retries)
pending  →  failed       (timeout: expires_at passed before execution started)
```

An expired claim counts as a failed attempt. If an executor crashes inside `execute()` every time (for example, on a payload that kills the process), the action is executed at most `max_retries` times and then marked failed. Executions that may already have happened before a crash are not rolled back, so a side effect can occur up to `max_retries` times in that case; see [Guarantees and limits](#guarantees-and-limits).

#### Declaring an action

```python
from delta_cas import action_changes, ActionAwareMixin, Agent

class ReportAgent(ActionAwareMixin, Agent):
    def describe_goal(self):
        return "Send weekly report email"

    def compute_changes(self, state, version):
        # Check if this action already happened
        conflict = self.check_action_conflict(
            state, "send_email", "weekly-report-2026", max_attempts=3
        )
        if conflict == "abort":     return {}   # already succeeded
        if conflict == "pivot":     return {}   # in-flight — skip
        if conflict == "exhausted": return {}   # failed max_attempts times
        if conflict == "retry":     pass        # failed — re-declare

        changes = {}
        changes.update(self.declare_action(        # stamped with the store's clock
            action_type="send_email",
            payload={"to": "user@example.com"},
            idempotency_key="weekly-report-2026",
            expires_seconds=300,
        ))
        return changes
```

`check_action_conflict` looks at every record that shares the idempotency key. Any success means `abort`; otherwise any pending or claimed attempt means `pivot`; otherwise all attempts failed and the answer is `retry`, or `exhausted` once `max_attempts` failures have piled up (only when you pass `max_attempts`).

#### Executing actions

```python
from delta_cas import Executor

class EmailExecutor(Executor):
    def execute(self, action) -> bool:
        send_email(action["payload"])   # your actual side effect
        return True   # success; return False or raise for failure
```

`action["claim_token"]` is a fencing token: it grows with every claim. If an executor stalls past its claim TTL and another one takes over, the stalled executor's result is not recorded, and a service that accepts a fencing or idempotency token can reject its late call too.

```python

executor = EmailExecutor("email_exec", store)
counts = executor.run_pending()
# {"succeeded": 1, "failed": 0, "skipped": 0}
```

`run_pending()` automatically:
1. Marks pending actions past `expires_at` as failed.
2. Handles expired claims (executor crashed or stalled): back to pending with `retry_count + 1`, or failed once `max_retries` is reached.
3. Claims and executes the remaining pending actions, skipping any that pass `expires_at` in the meantime.

#### Timeout and takeover

```python
# If an executor dies after claiming but before writing the result,
# the claim expires after claim_ttl seconds. sweep_expired_claims() then
# returns the action to pending (retry_count + 1) for another executor,
# or marks it failed once retry_count reaches max_retries.

executor = EmailExecutor("exec_B", store, claim_ttl=60, max_retries=3)
executor.run_pending()   # takes over stale claims from exec_A
```

#### Action record schema

```python
{
  "id":               "act_<12hex>",
  "type":             "send_email",
  "status":           "pending" | "claimed" | "success" | "failed",
  "payload":          {...},
  "idempotency_key":  "weekly-report-2026",
  "agent_id":         "report_agent",
  "declared_at":      "2026-04-02T10:00:00-07:00",
  "expires_at":       "2026-04-02T10:05:00-07:00",
  "claimed_by":       "email_exec",
  "claimed_at":       "2026-04-02T10:00:01-07:00",
  "executed_at":      "2026-04-02T10:00:02-07:00",
  "error":            null,
  "retry_count":      0,
  "claim_token":      7
}
```

Timestamps carry their UTC offset (`2026-04-02T10:00:00-07:00`), so machines in different time zones compare them correctly. Timestamps without an offset, written by 0.3.x, are read as local time.


### File layout (FileBackend)

```
state/
    meta.json               ← current version, epoch, snapshot index
    S_0.json                ← initial snapshot
    S_1.json                ← compacted snapshot
    delta_0001.json
    delta_0002.json
    ...

local_archive/
    <agent_id>/
        delta_0001.json     ← local copy of every delta written
        wal_0001.json       ← WAL entry (written before CAS)
        wal_0001.committed  ← commit marker (written after success)
        stash_0001.json     ← stashed delta from a CAS conflict
```


### Concurrent agents

```python
import threading

store = Store("./state")
store.init({"count": 0})
epoch = EpochCoordinator(interval=10)

class Counter(Agent):
    def describe_goal(self): return "Increment count"
    def compute_changes(self, state, version):
        return {"count": state.get("count", 0) + 1}

def run(agent_id):
    Counter(agent_id, store, epoch=epoch).run()

threads = [threading.Thread(target=run, args=(f"a{i}",)) for i in range(10)]
for t in threads: t.start()
for t in threads: t.join()

state, _ = store.read()
print(state["count"])   # 10
```


### Recovery

On every `run()`, an agent first resolves its own uncommitted WAL entries: a version that was committed but whose shared file is missing is restored; a version that was never committed (the crash happened before the CAS, or another agent won that version) is marked `.aborted` and is not replayed — the run recomputes from fresh state instead.

```python
# Restore committed deltas missing from the shared store, using agent archives
recovered = store.recover()
print(f"Recovered {len(recovered)} deltas")

# Reconstruct state at any past version
state_v3 = store.read_at(3)
```

---

## Changelog

**0.4.0**
- Docs: README rewritten around a worked example; runnable `examples/tutorial.py`.
- New: pluggable storage. `Backend` interface, `FileBackend` (default, same on-disk layout as before) and `SQLiteBackend`. `Store(backend=...)`.
- New: `Store.head()` returns a `Head`; `compact_now()` returns the new snapshot index.
- Compaction no longer runs inside the write lock: committed deltas are immutable and backends refuse snapshots that would move backwards.
- `EpochCoordinator` no longer touches files directly.
- New: `PostgresBackend` for multi-machine deployments (`pip install "delta-cas[postgres]"`).
- New: `store.now()` / `Backend.now()`; executors judge timeouts and claim TTLs by the store's clock; `ActionAwareMixin.declare_action()` stamps declarations with it.
- New: `claim_token` fencing token on every claim. A stalled executor whose claim was taken over can no longer overwrite the new claimer's result.
- Fix: an executor that crashed inside `execute()` (a process exit, not an exception) caused the action to be re-executed every `claim_ttl` seconds without limit. An expired claim now increments `retry_count` and marks the action failed at `max_retries`; an action past `expires_at` is never claimed.
- Fix: actions are ordered by the `declared_at` instant, not its string, with the action ID as tie-breaker.
- Delta and WAL timestamps now carry their UTC offset, like action timestamps.
- Docs: dotted keys are always paths; the intent example uses orders.
- Fix: the stale-claim and timeout sweeps re-check the action at write time, so a result that lands between the sweep's read and its write is never reverted (which could cause a second execution).
- Action timestamps carry their UTC offset; legacy naive timestamps are read as local time.
- New backend contract test suite (`tests/test_backends.py`) run against every backend, including multi-process "many machines" tests where each job must run exactly once.

**0.3.1**
- Fix: `check_action_conflict` / `find_duplicate_action` considered only the first record with a key, so after a failure followed by a success the action could be declared and executed again. All records are now considered.
- New: `max_attempts` for `check_action_conflict` (returns `"exhausted"`), and `find_actions_by_key`.
- Fix: WAL pre-flight and `store.recover()` no longer copy never-committed deltas into the shared store.
- Fix: delta files are written atomically; an unreadable delta is skipped on read instead of raising.
- Fix: the circuit breaker uses the cumulative size of deltas since the last snapshot, as documented.
- Executor records `"execute() returned False"` as the error when `execute` returns False.
- New: `on_error="allow" | "deny"` for the built-in intent functions.

---

## Running tests

```bash
python examples/tutorial.py      # the walkthrough from the top of this README
```

```bash
pip install "delta-cas[dev]"
pytest tests/ -v
```

---

## License

MIT — see [LICENSE](LICENSE).
