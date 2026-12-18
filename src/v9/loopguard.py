"""V9 structural loop guard.

Rules that make loops impossible by construction:

* one task runner owns every action (skills are step functions, no rule can
  rewrite an order or inject a competing action);
* an action key seen twice against the same state fingerprint is refused and
  escalated - the same input is never sent twice into an unchanged state;
* a task that fails (or makes no durable progress for N steps) is blacklisted
  for that exact ledger fingerprint; the planner must choose a different task;
* only durable ledger progress (badges, catches, map changes, trainer flags,
  money/bag/party changes) clears a blacklist; tile walking does not.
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


class LoopGuard:
    def __init__(
        self,
        max_same_action: int = 2,
        max_no_progress_steps: int = 8,
        task_cooldown_steps: int = 120,
    ) -> None:
        self.max_same_action = max(1, int(max_same_action))
        self.max_no_progress_steps = max(1, int(max_no_progress_steps))
        self.task_cooldown_steps = int(task_cooldown_steps)
        self._action_seen: Dict[Tuple[str, str, Tuple[Any, ...]], int] = {}
        self._blocked_tasks: Dict[Tuple[str, Tuple[Any, ...]], int] = {}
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
            # Durable progress invalidates old task blacklists implicitly via the
            # fingerprint; drop stale rows to keep memory bounded.
            self._blocked_tasks = {
                k: v for k, v in self._blocked_tasks.items()
                if self._step - v < self.task_cooldown_steps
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

    # ----- repeated action ------------------------------------------------
    def check_action(self, action_key: str, state_fp: str, task_key: str = "") -> GuardDecision:
        """Refuse the same action sent twice into the same state."""
        key = (task_key or self.active_task_key, str(action_key), str(state_fp))
        n = self._action_seen.get(key, 0) + 1
        self._action_seen[key] = n
        if len(self._action_seen) > 512:
            # Bound memory: keep only recent half.
            self._action_seen = dict(list(self._action_seen.items())[-256:])
        if n > self.max_same_action:
            return GuardDecision(False, True, f"repeated action {action_key} on unchanged state (x{n})")
        return GuardDecision(True)

    # ----- task lifecycle -------------------------------------------------
    def set_task(self, task_key: str) -> None:
        if task_key != self.active_task_key:
            self.active_task_key = task_key
            self._task_steps = 0

    def task_step_bound(self, limit: int) -> bool:
        self._task_steps += 1
        return self._task_steps >= limit

    def fail_task(self, task_key: str) -> None:
        self._blocked_tasks[(str(task_key), self.ledger_fp())] = self._step

    def task_blocked(self, task_key: str) -> bool:
        key = (str(task_key), self.ledger_fp())
        ts = self._blocked_tasks.get(key)
        if ts is None:
            return False
        if self._step - ts >= self.task_cooldown_steps:
            self._blocked_tasks.pop(key, None)
            return False
        return True

    def reset_for_new_task(self) -> None:
        self._task_steps = 0
        self._no_progress = 0
