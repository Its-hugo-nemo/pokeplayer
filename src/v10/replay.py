"""V10 replay harness and battle-fork benchmark (Phase 0 foundation).

* ReplayHarness drives an EngineV10 over a supplied driver/state for N ticks and
  records the trace, so stuck states can be replayed with the LLM stubbed out.
* BattleForkBenchmark compares the deterministic battle policy with recorded
  tactician decisions on saved battle states and aggregates outcome metrics
  (win rate, HP lost, PP spent, turns) when those are present.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .battle_policy import choose_battle_action


def load_battle_fixture(path: Any, emulator: Any = None) -> Dict[str, Any]:
    """Resolve a captured battle-entry fixture and optionally load its savestate.

    ``path`` may be the fixture directory (``index.json`` + ``battle_NN.ss1``)
    or a single ``battle_NN.ss1`` file; metadata is read from the sibling
    ``index.json``.  Captures are taken at the first stable ``BATTLE_ACTION``
    frame, before any menu input, so loading one gives the outcome-tier replay
    an identical starting state (RNG included).

    ``emulator`` is an optional bus/emulator object exposing
    ``load_state(path) -> bool`` and a ``decoder`` with ``read_state()``.  When
    it is passed, the savestate is loaded and the decoded state is verified to
    be the expected decision screen.  Returns a dict with keys ``savestate``,
    ``meta``, ``loaded`` and (when loaded) ``state``.
    """
    p = Path(path)
    if p.is_dir():
        index_path = p / "index.json"
        entries = json.loads(index_path.read_text()) if index_path.exists() else []
        if not entries:
            raise FileNotFoundError(f"no fixture entries in {p}")
        meta = dict(entries[0])
        ss_path = p / str(meta.get("savestate") or "")
    else:
        ss_path = p
        index_path = p.parent / "index.json"
        entries = json.loads(index_path.read_text()) if index_path.exists() else []
        meta = next((dict(e) for e in entries if e.get("savestate") == p.name), {"id": p.stem})
    if not ss_path.exists():
        raise FileNotFoundError(f"missing savestate {ss_path}")
    out: Dict[str, Any] = {"savestate": str(ss_path), "meta": meta, "loaded": False}
    if emulator is not None:
        ok = bool(emulator.load_state(str(ss_path)))
        if not ok:
            raise RuntimeError(f"emulator refused savestate {ss_path}")
        state = getattr(getattr(emulator, "decoder", None), "read_state", lambda: None)()
        if state is not None and meta.get("kind") == "battle_start":
            if not (getattr(state, "in_battle", False)
                    and getattr(state, "ui_screen", "") == "BATTLE_ACTION"):
                raise AssertionError(
                    f"fixture {ss_path.name} did not decode to BATTLE_ACTION "
                    f"(in_battle={getattr(state, 'in_battle', None)}, "
                    f"ui_screen={getattr(state, 'ui_screen', None)!r})")
        out.update({"loaded": True, "state": state})
    return out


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
