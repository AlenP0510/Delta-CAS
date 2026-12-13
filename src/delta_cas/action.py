"""
delta_cas.action
================
Action layer — Outbox Pattern for idempotent external side effects.

Solves the "did this already happen?" problem for irreversible external
actions (API calls, emails, MCP tool calls, database writes, etc.)

Core principle
--------------
  Commit first. Execute only if commit succeeds.

  V_n = V_(n-1) + S_(n-1) + {A_i} + A_status(pending → success | failed)

Lifecycle
---------
  1. Agent writes state change + action declaration atomically via CAS.
     Status = "pending". expires_at is set. claimed_by = None.

  2. Executor claims the action by writing claimed_by = its agent_id.
     This is a lightweight CAS write — prevents two executors racing.

  3. Executor calls execute(action). On return it writes status = success/failed.

  4. If the executor dies before writing the result, the action stays claimed
     but claimed_at + ttl makes it eligible for takeover by another executor.

  5. On CAS conflict / rebase, agents call check_action_conflict() before
     redeclaring. A pending/claimed/succeeded action with the same
     idempotency_key triggers pivot or abort, preventing double-execution.

Action record (stored in world state under "actions.<action_id>")
-----------------------------------------------------------------
{
  "id":               "act_<12hex>",
  "type":             "send_email" | "mcp_call" | ...,
  "status":           "pending" | "claimed" | "success" | "failed",
  "payload":          {...},
  "idempotency_key":  "<uuid>",
  "agent_id":         "agent_A",         # declarer
  "declared_at":      "2026-...",
  "expires_at":       "2026-...",        # timeout deadline
  "claimed_by":       null | "exec_B",  # executor that claimed it
  "claimed_at":       null | "2026-...",
  "executed_at":      null | "2026-...",
  "error":            null | "...",
  "retry_count":      0
}

Status transitions
------------------
  pending  → claimed   (Executor.claim)
  claimed  → success   (Executor — execution succeeded)
  claimed  → failed    (Executor — execution failed or exception)
  claimed  → pending   (Executor.sweep_expired_claims — claimed too long ago)
  pending  → failed    (Executor.sweep_timed_out — past expires_at, not claimed)
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

# ── Status constants ──────────────────────────────────────────

PENDING = "pending"
CLAIMED = "claimed"
SUCCESS = "success"
FAILED  = "failed"

# Default TTLs (seconds)
DEFAULT_EXPIRES_SECONDS = 300   # action must be picked up within 5 min
DEFAULT_CLAIM_TTL       = 60    # executor must finish within 1 min of claiming


# ════════════════════════════════════════════════════════════════
# Helpers for agents — building action declarations
# ════════════════════════════════════════════════════════════════

def make_action_id() -> str:
    return f"act_{uuid.uuid4().hex[:12]}"


def action_changes(
    action_type: str,
    payload: dict,
    agent_id: str,
    idempotency_key: str | None = None,
    action_id: str | None = None,
    expires_seconds: int = DEFAULT_EXPIRES_SECONDS,
    now: datetime | None = None,
) -> dict:
    """
    Build the delta changes dict for declaring a new action.
    Merge the returned dict into compute_changes() to atomically bind
    the action declaration to your state change.

    Parameters
    ----------
    action_type     : e.g. "send_email", "mcp_call", "api_request"
    payload         : parameters the executor needs to run the action
    agent_id        : the declaring agent's ID
    idempotency_key : dedup key — same key = same action. Auto-generated if omitted.
    action_id       : override action ID. Auto-generated if omitted.
    expires_seconds : seconds from now until the action is considered timed out.
    now             : the clock to stamp with. Pass store.now() so declarations
                      use the same clock as executors (ActionAwareMixin.declare_action
                      does this for you). Defaults to local time.

    Returns
    -------
    dict

    Example
    -------
    changes = {"score": 10}
    changes.update(action_changes(
        action_type="send_email",
        payload={"to": "user@example.com"},
        agent_id=self.agent_id,
        idempotency_key="email-2026-04-01",
        expires_seconds=120,
    ))
    return changes
    """
    aid        = action_id or make_action_id()
    ikey       = idempotency_key or uuid.uuid4().hex
    now        = now or _local_now()
    expires_at = _fmt(now + timedelta(seconds=expires_seconds))
    prefix     = f"actions.{aid}"

    return {
        f"{prefix}.id":               aid,
        f"{prefix}.type":             action_type,
        f"{prefix}.status":           PENDING,
        f"{prefix}.payload":          payload,
        f"{prefix}.idempotency_key":  ikey,
        f"{prefix}.agent_id":         agent_id,
        f"{prefix}.declared_at":      _fmt(now),
        f"{prefix}.expires_at":       expires_at,
        f"{prefix}.claimed_by":       None,
        f"{prefix}.claimed_at":       None,
        f"{prefix}.executed_at":      None,
        f"{prefix}.error":            None,
        f"{prefix}.retry_count":      0,
        f"{prefix}.claim_token":      None,
    }


def find_actions_by_key(
    state: dict,
    action_type: str,
    idempotency_key: str,
) -> list[dict]:
    """
    All actions with this type + idempotency_key, oldest first.

    Ordered by the declared_at instant (time-zone aware; legacy naive
    timestamps are read as local time), then by action id. Two records
    declared within the same second therefore have a fixed but arbitrary
    order. That never changes what check_action_conflict decides: the
    decision depends only on which statuses exist and how many failed.
    """
    matches = [
        a for a in state.get("actions", {}).values()
        if a.get("type") == action_type
        and a.get("idempotency_key") == idempotency_key
    ]
    return sorted(matches, key=_declared_order)


# Which record decides the fate of an idempotency key, most decisive first.
_STATUS_PRIORITY = {SUCCESS: 0, CLAIMED: 1, PENDING: 2, FAILED: 3}


def find_duplicate_action(
    state: dict,
    action_type: str,
    idempotency_key: str,
) -> dict | None:
    """
    Return the existing action that decides this type + idempotency_key,
    or None if there is none.

    Several records can share a key (a failed attempt followed by a retry).
    The deciding one is any success, else any in-flight (claimed / pending)
    record, else the most recent failure.
    """
    matches = find_actions_by_key(state, action_type, idempotency_key)
    if not matches:
        return None
    # Stable sort keeps oldest-first order within a status; for failures we
    # want the most recent, so reverse first.
    matches = list(reversed(matches))
    return min(matches, key=lambda a: _STATUS_PRIORITY.get(a.get("status"), 9))


def list_actions(
    state: dict,
    status: str | None = None,
    action_type: str | None = None,
) -> list[dict]:
    """List actions, optionally filtered by status and/or type."""
    result = []
    for action in state.get("actions", {}).values():
        if status and action.get("status") != status:
            continue
        if action_type and action.get("type") != action_type:
            continue
        result.append(action)
    return sorted(result, key=_declared_order)


def is_action_timed_out(action: dict, now: datetime | None = None) -> bool:
    """True if the action is past its expires_at deadline."""
    expires_at = action.get("expires_at")
    if not expires_at:
        return False
    try:
        return _parse_ts(expires_at) < _aware(now or _local_now())
    except ValueError:
        return False


def is_claim_expired(action: dict, claim_ttl: int = DEFAULT_CLAIM_TTL,
                     now: datetime | None = None) -> bool:
    """True if the executor claimed the action more than claim_ttl seconds ago."""
    claimed_at = action.get("claimed_at")
    if not claimed_at:
        return False
    try:
        deadline = _parse_ts(claimed_at) + timedelta(seconds=claim_ttl)
        return deadline < _aware(now or _local_now())
    except ValueError:
        return False


# ════════════════════════════════════════════════════════════════
# Executor
# ════════════════════════════════════════════════════════════════

class Executor:
    """
    Base executor. Subclass and implement execute(action) -> bool.

    The executor:
      1. Scans for pending actions it can handle.
      2. Claims each action via a CAS write (claimed_by = self.agent_id).
      3. Executes the action.
      4. Writes the result (success / failed) via CAS.

    Timeout / takeover:
      sweep_timed_out()       — marks past-deadline pending actions as failed.
      sweep_expired_claims()  — releases stale claims so another executor can retry.

    Parameters
    ----------
    agent_id    : unique executor ID
    store       : the shared Delta-CAS store
    handles     : list of action_type strings to process (None = all types)
    max_retries : retry limit per action before giving up
    claim_ttl   : seconds before a claim is considered stale (default 60)
    """

    def __init__(
        self,
        agent_id: str,
        store: "Store",                  # noqa: F821
        handles: list[str] | None = None,
        max_retries: int = 3,
        claim_ttl: int = DEFAULT_CLAIM_TTL,
    ) -> None:
        self.agent_id    = agent_id
        self.store       = store
        self.handles     = handles
        self.max_retries = max_retries
        self.claim_ttl   = claim_ttl

    def execute(self, action: dict) -> bool:
        """
        Override this. Perform the actual external side effect.
        Return True = success, False = failed.
        Raise any exception = treated as False (failed).
        """
        raise NotImplementedError

    # ── Main entry point ──────────────────────────────────────

    def run_pending(self) -> dict[str, int]:
        """
        Full sweep: sweep timeouts → sweep stale claims → pick up pending.

        Returns {"succeeded": N, "failed": N, "skipped": N}
        """
        self.sweep_timed_out()
        self.sweep_expired_claims()

        state, _ = self.store.read()
        pending  = [a for a in list_actions(state, status=PENDING) if self._handles(a)]

        counts = {"succeeded": 0, "failed": 0, "skipped": 0}
        for action in pending:
            counts[self._process_one(action)] += 1
        return counts

    # ── Timeout + claim sweep ─────────────────────────────────

    def sweep_timed_out(self) -> int:
        """
        Mark pending actions past their expires_at deadline as failed.
        Returns count of actions timed out.
        """
        state, _ = self.store.read()
        now = self._now()
        candidates = [
            a for a in list_actions(state, status=PENDING)
            if self._handles(a) and is_action_timed_out(a, now)
        ]
        return sum(1 for a in candidates if self._fail_timed_out(a["id"]))

    def _fail_timed_out(self, aid: str) -> bool:
        """Mark a pending action past its expires_at as failed. CAS-guarded."""
        ok, cur = self._cas_update(
            aid,
            guard=lambda cur: (cur.get("status") == PENDING
                               and is_action_timed_out(cur, self._now())),
            make_changes=lambda cur, ver: {
                f"actions.{aid}.status":      FAILED,
                f"actions.{aid}.executed_at": self._stamp(),
                f"actions.{aid}.error":
                    "timeout: expires_at exceeded without execution",
            },
            trigger=f"timeout_{aid}",
            intent=f"Mark action {aid} as failed (timeout)",
        )
        if ok:
            logger.warning(
                f"[{self.agent_id}] Action {aid} timed out "
                f"(expires_at={cur.get('expires_at')}) — marked failed"
            )
        return ok

    def sweep_expired_claims(self) -> int:
        """
        Handle stale claims (claimed, but the executor crashed or stalled).

        An expired claim counts as a failed attempt: retry_count is
        incremented. Below max_retries the action goes back to pending for
        another executor; at max_retries it is marked failed, so an action
        that crashes its executor every time is not retried forever.

        The claim is re-checked at write time, so a result that lands in the
        meantime is never reverted.
        Returns the number of claims released or failed.
        """
        state, _ = self.store.read()
        now = self._now()
        candidates = [
            a for a in list_actions(state, status=CLAIMED)
            if self._handles(a) and is_claim_expired(a, self.claim_ttl, now)
        ]
        count = 0
        for action in candidates:
            aid   = action["id"]
            token = action.get("claim_token")
            outcome = {}

            def changes(cur, ver, aid=aid):
                retries = cur.get("retry_count", 0) + 1
                exhausted = retries >= self.max_retries
                outcome["status"] = FAILED if exhausted else PENDING
                c = {
                    f"actions.{aid}.status":      outcome["status"],
                    f"actions.{aid}.retry_count": retries,
                }
                if exhausted:
                    c[f"actions.{aid}.executed_at"] = self._stamp()
                    c[f"actions.{aid}.error"] = (
                        f"claim expired {retries} times (executor crashed or "
                        f"stalled); max_retries={self.max_retries} reached"
                    )
                else:
                    c[f"actions.{aid}.claimed_by"] = None
                    c[f"actions.{aid}.claimed_at"] = None
                return c

            ok, _ = self._cas_update(
                aid,
                guard=lambda cur, token=token: (
                    cur.get("status") == CLAIMED
                    and cur.get("claim_token") == token
                    and is_claim_expired(cur, self.claim_ttl, self._now())
                ),
                make_changes=changes,
                trigger=f"release_claim_{aid}",
                intent=f"Release stale claim on {aid}",
            )
            if ok:
                logger.warning(
                    f"[{self.agent_id}] Stale claim on {aid} "
                    f"(claimed_by={action.get('claimed_by')}, "
                    f"claimed_at={action.get('claimed_at')}) → {outcome['status']}"
                )
                count += 1
        return count

    # ── Internal ──────────────────────────────────────────────

    def _handles(self, action: dict) -> bool:
        return not self.handles or action.get("type") in self.handles

    def _now(self) -> datetime:
        clock = getattr(self.store, "now", None)
        return clock() if callable(clock) else _local_now()

    def _stamp(self) -> str:
        return _fmt(self._now())

    def _cas_update(self, aid: str, guard, make_changes, trigger: str,
                    intent: str, attempts: int = 10) -> tuple[bool, dict | None]:
        """
        Read the action, check `guard(current)`, write `make_changes(current,
        base_version)` with CAS. Repeats on CAS conflict, so the guard is
        always checked against the state the write is based on.

        Returns (written, current_action_as_last_seen).
        """
        current = None
        for _ in range(attempts):
            state, ver = self.store.read()
            current = state.get("actions", {}).get(aid)
            if current is None or not guard(current):
                return False, current
            ok, _ = self.store.write(
                agent_id=self.agent_id, base_version=ver,
                changes=make_changes(current, ver),
                trigger=trigger, intent=intent,
            )
            if ok:
                return True, current
        logger.error(f"[{self.agent_id}] Gave up updating {aid} after {attempts} conflicts")
        return False, current

    def _process_one(self, action: dict) -> str:
        """Claim → execute → write result. Returns 'succeeded'/'failed'/'skipped'."""
        aid = action["id"]

        if action.get("retry_count", 0) >= self.max_retries:
            logger.warning(
                f"[{self.agent_id}] Action {aid} exceeded "
                f"max_retries={self.max_retries} — skipping"
            )
            return "skipped"

        # An action can pass its deadline while waiting (e.g. after a stale
        # claim was released). Never start one that has timed out.
        if is_action_timed_out(action, self._now()):
            return "failed" if self._fail_timed_out(aid) else "skipped"

        # Step 1: claim
        claimed = self._claim(action)
        if claimed is None:
            logger.info(f"[{self.agent_id}] Could not claim {aid} (another executor got it)")
            return "skipped"

        # Step 2: execute — `claimed` carries claim_token, a fencing token
        # that grows with every claim; pass it on to services that accept one.
        logger.info(
            f"[{self.agent_id}] Executing {aid} type={claimed['type']} "
            f"token={claimed['claim_token']}"
        )
        try:
            success   = bool(self.execute(claimed))
            error_msg = None if success else "execute() returned False"
        except Exception as exc:
            logger.error(f"[{self.agent_id}] Action {aid} raised: {exc}")
            success, error_msg = False, str(exc)

        # Step 3: record the result, but only while our claim is still ours
        written = self._write_result(
            action_id=aid,
            new_status=SUCCESS if success else FAILED,
            error=error_msg,
            retry_delta=0 if success else 1,
            claim_token=claimed["claim_token"],
        )
        if not written:
            return "skipped"
        return "succeeded" if success else "failed"

    def _claim(self, action: dict) -> dict | None:
        """
        Atomically move pending → claimed with a fresh claim_token.
        Returns the claimed action (with its token), or None if another
        executor got there first.
        """
        aid    = action["id"]
        stamp  = self._stamp()
        tokens = {}

        def changes(cur, ver):
            tokens["t"] = ver + 1      # the version this write will create
            return {
                f"actions.{aid}.status":      CLAIMED,
                f"actions.{aid}.claimed_by":  self.agent_id,
                f"actions.{aid}.claimed_at":  stamp,
                f"actions.{aid}.claim_token": ver + 1,
            }

        ok, current = self._cas_update(
            aid,
            guard=lambda cur: (cur.get("status") == PENDING
                               and not is_action_timed_out(cur, self._now())),
            make_changes=changes,
            trigger=f"claim_{aid}", intent=f"Claim action {aid}",
            attempts=5,
        )
        if not ok:
            return None
        return {**current, "status": CLAIMED, "claimed_by": self.agent_id,
                "claimed_at": stamp, "claim_token": tokens["t"]}

    def _write_result(
        self,
        action_id: str,
        new_status: str,
        error: str | None = None,
        retry_delta: int = 0,
        claim_token: int | None = None,
    ) -> bool:
        """
        Record an execution result via CAS.

        Written only while the claim identified by claim_token is still the
        latest one: status claimed (or released back to pending but not yet
        re-claimed). If another executor has claimed it since, our result is
        not recorded — theirs will be.
        """
        def guard(cur):
            return (cur.get("claim_token") == claim_token
                    and cur.get("status") in (CLAIMED, PENDING))

        def changes(cur, ver):
            c = {
                f"actions.{action_id}.status":      new_status,
                f"actions.{action_id}.executed_at": self._stamp(),
                f"actions.{action_id}.error":       error,
            }
            if retry_delta:
                c[f"actions.{action_id}.retry_count"] = cur.get("retry_count", 0) + retry_delta
            return c

        ok, current = self._cas_update(
            action_id, guard, changes,
            trigger=f"result_{action_id}_{new_status}",
            intent=f"Mark action {action_id} as {new_status}",
        )
        if ok:
            logger.info(f"[{self.agent_id}] Action {action_id} → {new_status}")
        elif current is not None:
            logger.warning(
                f"[{self.agent_id}] Result for {action_id} not recorded: claim "
                f"{claim_token} superseded (now status={current.get('status')}, "
                f"token={current.get('claim_token')}, by={current.get('claimed_by')})"
            )
        return ok


# ════════════════════════════════════════════════════════════════
# ActionAwareMixin for Agent subclasses
# ════════════════════════════════════════════════════════════════

class ActionAwareMixin:
    """
    Mixin for Agent subclasses that declare external actions.
    Adds check_action_conflict() for semantic rebase guard.

    Example
    -------
    class MyAgent(ActionAwareMixin, Agent):
        def compute_changes(self, state, version):
            conflict = self.check_action_conflict(
                state, "send_email", self._ikey
            )
            if conflict == "abort":   return {}
            if conflict == "pivot":   return self._fallback_changes(state)
            if conflict == "retry":   pass   # re-declare same action
            # no conflict — proceed
            changes = {"score": 1}
            changes.update(action_changes("send_email", {...},
                           self.agent_id, self._ikey))
            return changes
    """

    def declare_action(
        self,
        action_type: str,
        payload: dict,
        idempotency_key: str | None = None,
        expires_seconds: int = DEFAULT_EXPIRES_SECONDS,
    ) -> dict:
        """action_changes() stamped with the store's clock."""
        store = getattr(self, "store", None)
        return action_changes(
            action_type=action_type, payload=payload,
            agent_id=getattr(self, "agent_id", "?"),
            idempotency_key=idempotency_key,
            expires_seconds=expires_seconds,
            now=store.now() if store is not None else None,
        )

    def check_action_conflict(
        self,
        state: dict,
        action_type: str,
        idempotency_key: str,
        max_attempts: int | None = None,
    ) -> str:
        """
        Looks at *every* record with this idempotency_key, not just the first.

        Returns
        -------
        "none"      — no conflict, safe to declare
        "pivot"     — an attempt is pending or claimed (in-flight); consider alternative
        "abort"     — some attempt already succeeded; do not re-declare
        "retry"     — every attempt failed; safe to re-declare with same key
        "exhausted" — only when max_attempts is given: that many attempts
                      have already failed; stop re-declaring
        """
        existing = find_duplicate_action(state, action_type, idempotency_key)
        if existing is None:
            return "none"

        status = existing.get("status")
        aid    = existing.get("id", "?")
        me     = getattr(self, "agent_id", "?")

        if status in (PENDING, CLAIMED):
            logger.info(
                f"[{me}] Action conflict: {action_type} key={idempotency_key} "
                f"is {status} ({aid}) — pivot"
            )
            return "pivot"
        if status == SUCCESS:
            logger.info(
                f"[{me}] Action conflict: {action_type} key={idempotency_key} "
                f"already succeeded ({aid}) — abort"
            )
            return "abort"
        if status == FAILED:
            if max_attempts is not None:
                failures = sum(
                    1 for a in find_actions_by_key(state, action_type, idempotency_key)
                    if a.get("status") == FAILED
                )
                if failures >= max_attempts:
                    logger.warning(
                        f"[{me}] Action {action_type} key={idempotency_key} "
                        f"failed {failures} times (max_attempts={max_attempts}) "
                        f"— exhausted"
                    )
                    return "exhausted"
            logger.info(
                f"[{me}] Action conflict: {action_type} key={idempotency_key} "
                f"failed ({aid}) — retry allowed"
            )
            return "retry"
        return "none"


# ── helpers ───────────────────────────────────────────────────

# Timestamps carry their UTC offset ("2026-04-02T10:00:00-07:00") so that
# machines in different time zones, or a database clock in UTC, compare
# correctly. Older naive timestamps are read as this machine's local time.

def _local_now() -> datetime:
    return datetime.now().astimezone()

def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.astimezone()

def _parse_ts(value: str) -> datetime:
    return _aware(datetime.fromisoformat(value))

def _fmt(dt: datetime) -> str:
    return _aware(dt).isoformat(timespec="seconds")

_EPOCH = datetime.min.replace(tzinfo=timezone.utc)

def _declared_order(action: dict) -> tuple[datetime, str]:
    """Sort key: declared_at as an instant (unparseable → earliest), then id."""
    try:
        when = _parse_ts(action["declared_at"])
    except (KeyError, TypeError, ValueError):
        when = _EPOCH
    return when, str(action.get("id", ""))

def _now() -> str:
    return _fmt(_local_now())

def _future(seconds: int) -> str:
    return _fmt(_local_now() + timedelta(seconds=seconds))
