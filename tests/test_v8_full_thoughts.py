"""V8.3: Qwen planner thoughts must not be cut off (schema caps + log caps).

Barrett saw Qwen responses ending mid-sentence in history.  Two causes, both fixed:
- the Strategist/Recovery JSON schemas capped `analysis` at 240 chars, so the planner's
  reasoning was truncated by the grammar itself (recovery rows landed at exactly 240);
- log_chat stored summary[:200] / detail[:360] and last_analysis was clipped at 400.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import RECOVERY_JSON_SCHEMA, STRATEGIST_JSON_SCHEMA
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.llm_client import CognitiveRouterV3, OllamaClientV3
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)


class TestPlannerSchemaRoom(unittest.TestCase):
    def test_planner_analysis_caps_allow_full_thinking(self) -> None:
        sp = STRATEGIST_JSON_SCHEMA["properties"]
        rp = RECOVERY_JSON_SCHEMA["properties"]
        self.assertGreaterEqual(sp["analysis"]["maxLength"], 1000)
        self.assertGreaterEqual(rp["analysis"]["maxLength"], 1000)
        self.assertGreaterEqual(sp["tactical_advice"]["maxLength"], 400)
        self.assertGreaterEqual(rp["tactical_advice"]["maxLength"], 400)
        self.assertGreaterEqual(rp["root_cause"]["maxLength"], 200)
        roster = sp["roster_plan"]["oneOf"][1]["properties"]
        self.assertGreaterEqual(roster["team_assessment"]["maxLength"], 300)

    def test_planner_output_budgets_fit_the_longer_text(self) -> None:
        cfg = V3Config()
        self.assertGreaterEqual(cfg.strategist_num_predict, 1000)
        self.assertGreaterEqual(cfg.recovery_num_predict, 1000)
        # retry ceiling must stay above the initial budget so a cut JSON can be retried
        self.assertGreaterEqual(cfg.structured_retry_max_predict, cfg.strategist_num_predict)


class TestLogKeepsFullThoughts(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def test_log_chat_keeps_long_detail_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            long_detail = "I should check the Mart before leaving town. " * 40  # 1800 chars
            long_summary = "Plan updated: explore and restock first. " * 9
            engine.log_chat("strategist", long_summary, detail=long_detail, model="qwen4-35b-a3b")
            e = engine._chat_log[-1]
            self.assertEqual(len(e.detail), 1800)
            self.assertEqual(len(e.summary), len(long_summary))
            self.assertEqual(e.model, "qwen4-35b-a3b")
            # the history row mirrors the full text too
            h = engine._history_log[-1]
            self.assertEqual(len(h["detail"]), 1800)

    def test_strategist_result_keeps_full_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            analysis = "Long term: the team lacks a Water answer for Brock; catch a Pidgey on Route 2, buy Poke Balls. " * 10
            self.assertGreater(len(analysis), 900)
            engine._apply_strategist_result({
                "analysis": analysis,
                "prep_needed": False,
                "campaign_goal": None,
                "prep_goal": None,
                "tactical_advice": "Hunt Pidgey near Route 2 grass.",
                "notebook_ops": {"add": [], "remove": []},
                "roster_plan": None,
                "long_term_goal_id": "catch_shiny",
            }, map_name="Route2")
            self.assertEqual(engine.goals.last_analysis, analysis.strip())
            self.assertTrue(engine.goals.last_analysis.startswith("Long term:"))

    def test_recovery_detail_kept_full(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            engine.log_chat("recovery", "Recovery pivot: X", detail="R" * 1200, model="qwen4-35b-a3b")
            self.assertEqual(len(engine._chat_log[-1].detail), 1200)


if __name__ == "__main__":
    unittest.main()
