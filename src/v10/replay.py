"""V10 replay harness and battle-fork benchmark (Phase 0 foundation).

* ReplayHarness drives an EngineV10 over a supplied driver/state for N ticks and
  records the trace, so stuck states can be replayed with the LLM stubbed out.
* BattleForkBenchmark compares the deterministic battle policy with recorded
  tactician decisions on saved battle states and aggregates outcome metrics
  (win rate, HP lost, PP spent, turns) when those are present.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .battle_policy import choose_battle_action


@dataclass
class ReplayResult:
    name: str
    ticks: int
    outcomes: List[Dict[str, Any]]
    final_map: str
    final_pos: Tuple[int, int]
    tasks_started: List[str] = field(default_factory=list)
    tasks_failed: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "ticks": self.ticks, "final_map": self.final_map,
            "final_pos": list(self.final_pos), "tasks_started": self.tasks_started,
            "tasks_failed": self.tasks_failed, "actions": self.actions,
            "outcomes": self.outcomes[-20:],
        }


class ReplayHarness:
    """Runs an EngineV10 over any driver exposing ``decoder.read_state``."""

    def __init__(self, world: Any = None) -> None:
        self.world = world

    def run(self, name: str, driver: Any, *, max_ticks: int = 200,
            engine_kwargs: Optional[Dict[str, Any]] = None,
            stop_when: Optional[Callable[[Any], bool]] = None) -> ReplayResult:
        from .runner import EngineV10
        from .world import World
        kwargs = dict(engine_kwargs or {})
        world = self.world or kwargs.pop("world", None) or World.load()
        engine = EngineV10(bus=getattr(driver, "bus", None), decoder=driver.decoder,
                          driver=driver, world=world, **kwargs)
        outcomes: List[Dict[str, Any]] = []
        started: List[str] = []
        failed: List[str] = []
        for _ in range(int(max_ticks)):
            res = engine.tick()
            outcomes.append(res.to_dict())
            if res.task and res.status == "running" and res.detail.startswith("task "):
                failed.append(res.task)
            if res.task and res.detail and res.task not in started:
                started.append(res.task)
            if stop_when is not None and stop_when(driver):
                break
            if res.status == "idle":
                break
        st = driver.decoder.read_state()
        return ReplayResult(
            name=name, ticks=len(outcomes), outcomes=outcomes,
            final_map=str(getattr(st, "map_name", "")),
            final_pos=(int(getattr(st, "x", 0)), int(getattr(st, "y", 0))),
            tasks_started=started, tasks_failed=failed,
            actions=list(getattr(driver, "actions", [])),
        )


@dataclass
class BattleSample:
    state: Any
    advisory: Dict[str, Any]
    recorded_action: Dict[str, Any] = field(default_factory=dict)
    recorded_win: Optional[bool] = None
    policy_hp_lost_pct: Optional[float] = None
    policy_pp_spent: Optional[int] = None
    policy_turns: Optional[int] = None
    recorded_hp_lost_pct: Optional[float] = None
    recorded_pp_spent: Optional[int] = None
    recorded_turns: Optional[int] = None
    intent: str = "fight"
    enemy_shiny: bool = False


def battle_fork_benchmark(samples: Iterable[BattleSample]) -> Dict[str, Any]:
    """Compare policy actions to recorded tactician actions (Phase 0/P2 gate)."""
    total = 0
    agree = 0
    mismatches: List[Dict[str, Any]] = []
    sums = {"policy_win": 0, "policy_n": 0, "recorded_win": 0, "recorded_n": 0,
            "policy_hp": 0.0, "recorded_hp": 0.0, "policy_pp": 0, "recorded_pp": 0,
            "policy_turns": 0, "recorded_turns": 0}
    for s in samples:
        total += 1
        action, reason = choose_battle_action(
            s.state, s.advisory, intent=s.intent, enemy_shiny=s.enemy_shiny,
        )
        rec = s.recorded_action or {}
        same = all(action.get(k) == rec.get(k) for k in ("tool", "slot", "item_id", "ball_item_id") if k in rec or k in action)
        if same:
            agree += 1
        else:
            mismatches.append({"policy": action, "recorded": rec, "reason": reason,
                               "map": getattr(s.state, "map_name", "")})
        if s.recorded_win is not None:
            sums["recorded_n"] += 1
            sums["recorded_win"] += 1 if s.recorded_win else 0
        if s.recorded_hp_lost_pct is not None:
            sums["recorded_hp"] += float(s.recorded_hp_lost_pct)
        if s.recorded_pp_spent is not None:
            sums["recorded_pp"] += int(s.recorded_pp_spent)
        if s.recorded_turns is not None:
            sums["recorded_turns"] += int(s.recorded_turns)
        if s.policy_hp_lost_pct is not None:
            sums["policy_hp"] += float(s.policy_hp_lost_pct)
        if s.policy_pp_spent is not None:
            sums["policy_pp"] += int(s.policy_pp_spent)
        if s.policy_turns is not None:
            sums["policy_turns"] += int(s.policy_turns)
    return {
        "samples": total,
        "agreement": (agree / total) if total else 0.0,
        "mismatches": mismatches[:20],
        "totals": sums,
        "note": "The gate for P2 is policy win-rate/HP-loss/PP/turns on live replay, "
                "not agreement percentage alone.",
    }
