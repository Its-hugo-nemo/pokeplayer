"""V10 structural loop guard.

Purpose: bound every skill so a stuck task cannot spin, without recreating the
v8 mask livelock where a task is banned by a fingerprint that never changes.

Rules that make loops impossible by construction:

* one task runner owns every action (skills are step functions, no rule can
  rewrite an order or inject a competing action);
* an action key seen more than ``max_same_action`` times against the same state
  fingerprint is refused and escalated - the same input is never sent twice
  into an unchanged state (hard stop, per step);
* a failed task is NEVER banned permanently. The runner records a typed failure
  ``{reason, required_state}`` from the skill so the planner can insert the
  prerequisite task (heal, restock, train, deposit). The retry counter is keyed
  on ``(task_key, failure condition fingerprint)`` and expires when the
  blocking condition changes or after ``task_retry_cooldown_steps``; after
  ``max_task_retries`` consecutive failures the runner pauses and emits a
  ``task_paused`` diagnostic instead of looping;
* only durable ledger progress (badges, catches, map changes, trainer flags,
  money/bag/party changes) resets the no-progress budget. Tile walking does not.

Inputs: ledger observations, action keys, skill outcomes. Outputs:
``GuardDecision`` values and small counters. Side effects: none (in-memory
state that can be snapshotted into a checkpoint).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional, Tuple


def durable_fingerprint(ledger: Any) -> Tuple[Any, ...]:
    """Facts that mean real game progress (never walking in place)."""
    return (
        tuple(sorted(ledger.badges)),
        len(ledger.defeated_trainers),
        tuple(sorted(ledger.owned_species)),
        int(ledger.money),
        bool(ledger.has_pokedex),
        bool(ledger.game_clear),
        tuple(sorted(ledger.visited_maps)),
        tuple(sorted(zip(ledger.party_species, ledger.party_levels))),
        tuple(sorted(ledger.shiny_owned)),
        int(ledger.shiny_encounters),
    )


@dataclass
class GuardDecision:
    allow: bool
    escalate: bool = False
    reason: str = ""


@dataclass
class TaskFailure:
    """One task's last typed failure, keyed on its blocking condition."""

    count: int
    reason: str
    required_state: str
    condition_fp: str
    step: int


class LoopGuard:
    def __init__(
        self,
        max_same_action: int = 2,
        max_no_progress_steps: int = 8,
        max_task_retries: int = 3,
        task_retry_cooldown_steps: int = 120,
    ) -> None:
        self.max_same_action = max(1, int(max_same_action))
        self.max_no_progress_steps = max(1, int(max_no_progress_steps))
        self.max_task_retries = max(1, int(max_task_retries))
        self.task_retry_cooldown_steps = int(task_retry_cooldown_steps)
        self._action_seen: Dict[Tuple[str, str, Tuple[Any, ...]], int] = {}
        self._failures: Dict[str, TaskFailure] = {}
        self._no_progress = 0
        self._last_ledger_fp: Optional[Tuple[Any, ...]] = None
        self._step = 0
        self._task_steps = 0
        self.active_task_key: str = ""

    def begin_step(self) -> int:
        self._step += 1
        return self._step

    @property
    def no_progress_steps(self) -> int:
        return self._no_progress

    # ----- durable progress ------------------------------------------------
    def observe_ledger(self, ledger: Any) -> bool:
        fp = durable_fingerprint(ledger)
        made = self._last_ledger_fp is None or fp != self._last_ledger_fp
        if self._last_ledger_fp is not None and fp != self._last_ledger_fp:
            self._no_progress = 0
            # Drop expired failure rows to keep memory bounded.  Rows still
            # inside their cooldown stay so a retry loop cannot reset itself.
            self._failures = {
                k: v for k, v in self._failures.items()
                if self._step - v.step < self.task_retry_cooldown_steps
                and v.count <= self.max_task_retries
            }
        elif self._last_ledger_fp is None:
            self._no_progress = 0
        self._last_ledger_fp = fp
        return made

    def note_progress(self) -> None:
        self._no_progress = 0

    def note_step_without_progress(self) -> None:
        self._no_progress += 1

    def no_progress_exceeded(self) -> bool:
        return self._no_progress >= self.max_no_progress_steps

    def ledger_fp(self) -> Tuple[Any, ...]:
        return self._last_ledger_fp or ()

    # ----- repeated action -------------------------------------------------
    def check_action(self, action_key: str, state_fp: str, task_key: str = "") -> GuardDecision:
        """Refuse the same action sent more than N times in a row into the same state.

        Consecutive only: a state change between repeats (a walk step that moved
        the player, a battle round) resets the count.  The old cumulative counter
        killed a legitimate grass patrol the third time it revisited a tile
        ("repeated action catch:walk:12:57 on unchanged state (x3)") even though
        every tick walked a tile; the no-progress budget and the typed task
        failure counter still bound the task overall.
        """
        key = (task_key or self.active_task_key, str(action_key), str(state_fp))
        if key != getattr(self, "_last_action_key", None):
            self._action_seen = {key: 1}
            self._last_action_key = key
            return GuardDecision(True)
        n = self._action_seen.get(key, 0) + 1
        self._action_seen[key] = n
        if n > self.max_same_action:
            return GuardDecision(False, True, f"repeated action {action_key} on unchanged state (x{n})")
        return GuardDecision(True)

    def forget_action(self, action_key: str, state_fp: str, task_key: str = "") -> None:
        """Drop the repeat count for one action on one state (stall re-arm).

        Used after an escalation emits ``stalled`` once: the next tick must be
        able to try again instead of staying latched on a stale counter.
        """
        key = (task_key or self.active_task_key, str(action_key), str(state_fp))
        self._action_seen.pop(key, None)

    # ----- task lifecycle --------------------------------------------------
    def set_task(self, task_key: str) -> None:
        if task_key != self.active_task_key:
            self.active_task_key = task_key
            self._task_steps = 0

    def task_step_bound(self, limit: int) -> bool:
        self._task_steps += 1
        return self._task_steps >= limit

    @property
    def task_steps(self) -> int:
        return self._task_steps

    def record_task_failure(
        self,
        task_key: str,
        reason: str = "",
        required_state: str = "",
        condition_fp: str = "",
    ) -> GuardDecision:
        """Record a typed task failure; decide retry vs pause.

        The counter is keyed on the task plus the blocking-condition value. A
        different ``condition_fp`` (position, party, money, flags) resets the
        count: the world changed, so the task may be worth another attempt.
        Returns ``GuardDecision(True)`` while the retry budget lasts and
        ``GuardDecision(False, escalate=True)`` once the task should pause and
        emit a diagnostic. Rows expire by cooldown, so nothing is banned
        forever.
        """
        key = str(task_key)
        prev = self._failures.get(key)
        if prev is not None:
            changed = bool(condition_fp) and prev.condition_fp != condition_fp
            expired = (self._step - prev.step) >= self.task_retry_cooldown_steps
            if changed or expired:
                prev = None
        count = (prev.count if prev is not None else 0) + 1
        row = TaskFailure(
            count=count,
            reason=reason or (prev.reason if prev is not None else ""),
            required_state=required_state or (prev.required_state if prev is not None else ""),
            condition_fp=condition_fp,
            step=self._step,
        )
        self._failures[key] = row
        if count > self.max_task_retries:
            return GuardDecision(False, True, f"{reason or 'task failed'} (retries exhausted x{count})")
        return GuardDecision(True, False, reason)

    def task_retry_allowed(self, task_key: str, condition_fp: str = "") -> bool:
        """True if the task may be selected again now (not a permanent ban)."""
        key = str(task_key)
        row = self._failures.get(key)
        if row is None:
            return True
        if condition_fp and row.condition_fp != condition_fp:
            # A changed blocking condition clears the row (including a previously
            # empty fingerprint: record_task_failure treats that as changed too).
            same_map = False
            if row.required_state == "route" and row.condition_fp.startswith("map:"):
                # Route failures are keyed on the map ("map:<name>") while the caller
                # passes the tile-level state fingerprint (ui|map|x,y|...): stay blocked
                # while the map matches, clear the row only after leaving the map.
                parts = str(condition_fp).split("|")
                cur_map = parts[1] if len(parts) > 1 else str(condition_fp)
                same_map = row.condition_fp == f"map:{cur_map}"
            if not same_map:
                self._failures.pop(key, None)
                return True
        if (self._step - row.step) >= self.task_retry_cooldown_steps:
            self._failures.pop(key, None)
            return True
        return row.count <= self.max_task_retries

    def failure_for(self, task_key: str) -> Optional[TaskFailure]:
        return self._failures.get(str(task_key))

    def clear_task_failure(self, task_key: str) -> None:
        self._failures.pop(str(task_key), None)

    def reset_for_new_task(self) -> None:
        # Only _task_steps resets on a task switch: durable progress, not a task
        # change, owns the no-progress budget (module contract lines 20-21).
        self._task_steps = 0

    # ----- checkpoint support ---------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """Small JSON-safe view of all runner counters for a checkpoint."""
        return {
            "step": self._step,
            "task_steps": self._task_steps,
            "no_progress": self._no_progress,
            "active_task_key": self.active_task_key,
            "failures": {
                k: {
                    "count": v.count, "reason": v.reason,
                    "required_state": v.required_state,
                    "condition_fp": v.condition_fp, "step": v.step,
                }
                for k, v in self._failures.items()
            },
        }

    def restore(self, data: Dict[str, Any]) -> None:
        """Restore counters saved by :meth:`snapshot` (missing keys ignored)."""
        if not isinstance(data, dict):
            return
        try:
            self._step = int(data.get("step", self._step))
            self._task_steps = int(data.get("task_steps", self._task_steps))
            self._no_progress = int(data.get("no_progress", self._no_progress))
            self.active_task_key = str(data.get("active_task_key", self.active_task_key) or "")
            self._failures = {
                str(k): TaskFailure(
                    count=int(v.get("count", 1)),
                    reason=str(v.get("reason", "")),
                    required_state=str(v.get("required_state", "")),
                    condition_fp=str(v.get("condition_fp", "")),
                    step=int(v.get("step", 0)),
                )
                for k, v in dict(data.get("failures") or {}).items()
            }
        except (TypeError, ValueError):
            pass
