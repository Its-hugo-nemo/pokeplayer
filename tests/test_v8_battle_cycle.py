"""Regression: battle turns must feed the CycleEngine progress budget.

Live failure (steps 141-150): the bot walked to Route 2 grass (open ground, so
steps_without_durable_progress climbed to 5), won a wild battle (+21 EXP), and on the very next
overworld action the streak hit RECOVERY_BUDGET. Recovery fired claiming "grass_1 on Route2
produced no encounters" and pivoted the bot back toward the Mart. Root cause: only the overworld
step path called cycle.record_step; _finish_battle_action never did, so EXP/money/party changes
from won battles (and the in_battle state itself) were invisible to the budget.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from src.contracts import LiveBattleState, VisibleEnemyTeamHUD

from src.executor_v3 import ExecutionOutcome
from src.semantic_atlas import SemanticPOISet
from tests.test_v8_auto_heal import _make_engine, _party, _state


def _battle() -> LiveBattleState:
    return LiveBattleState(
        battle_type="WILD", is_double=False, active_own_slots=[1], own_battlers=[],
        visible_enemies=[], enemy_hud=VisibleEnemyTeamHUD(),
    )


def _with_exp(exp: int) -> list:
    return [replace(p, exp=exp) for p in _party(hp=48, pp=[25, 30, 30, 40])]


class TestV8BattleCycleProgress(unittest.TestCase):
    def _run_battle_action(self, engine, pre, post):
        engine.executor.execute = (  # type: ignore[method-assign]
            lambda call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None:
            ExecutionOutcome(True, str(call.get("tool") or "press"), "Battle action.", post, made_progress=True)
        )
        pois = SemanticPOISet(map_id="3:19", map_name=pre.map_name)
        return engine._finish_battle_action(pre, pois, {"tool": "battle_move", "slot": 1}, "", 0, 0.0)

    def test_won_battle_resets_no_progress_streak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            base = _state(engine, map_name="Route2", hp=48)
            pre = replace(base, ui_screen="BATTLE_ACTION", battle=_battle())
            post = replace(base, ui_screen="OVERWORLD", battle=None, party=_with_exp(421))
            engine.cycle.steps_without_durable_progress = 5
            engine.cycle.stall_count = 3
            engine._stuck_soft_used = 10

            out = self._run_battle_action(engine, pre, post)
            self.assertTrue(out["ok"])
            self.assertEqual(engine.cycle.steps_without_durable_progress, 0)
            self.assertEqual(engine.cycle.stall_count, 0)
            self.assertEqual(engine.cycle.get_masked_effects(post), set())
            self.assertEqual(engine._stuck_soft_used, -1)

    def test_mid_battle_turn_counts_as_activity_for_the_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            base = _state(engine, map_name="Route2", hp=48)
            pre = replace(base, ui_screen="BATTLE_TEXT", battle=_battle())
            post = replace(base, ui_screen="BATTLE_TEXT", battle=_battle())
            engine.cycle.steps_without_durable_progress = 5
            engine.cycle.stall_count = 3

            self._run_battle_action(engine, pre, post)
            self.assertEqual(engine.cycle.steps_without_durable_progress, 0)
            self.assertEqual(engine.cycle.stall_count, 0)


if __name__ == "__main__":
    unittest.main()
