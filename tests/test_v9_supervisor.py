"""V9 supervisor/worker loop tests.

Barrett's requirements:
- the Strategist (Supervisor) thinks much more often, observes whether the previous order was
  actually carried out, tracks long-term goals + the current goal, and gives the Executor only
  extremely short single-task orders;
- the Executor reports back (`order_status` done/working/blocked + short `order_report`).
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import STRATEGIST_JSON_SCHEMA, ActionRegistry, compile_executor_schema
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.goal_stack import GoalItem
from src.llm_client import EXECUTOR_SYSTEM_PROMPT, STRATEGIST_SYSTEM_PROMPT, CognitiveRouterV3, OllamaClientV3
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)


class TestSupervisorSchemasAndPrompts(unittest.TestCase):
    def test_strategist_schema_has_short_order_field(self) -> None:
        props = STRATEGIST_JSON_SCHEMA["properties"]
        self.assertIn("executor_task", props)
        self.assertLessEqual(props["executor_task"]["maxLength"], 120)
        self.assertIn("executor_task", STRATEGIST_JSON_SCHEMA["required"])
        # still tracks long-term goals / goals / team
        for k in ("long_term_goal_id", "prep_goal", "roster_plan", "tactical_advice"):
            self.assertIn(k, STRATEGIST_JSON_SCHEMA["required"])

    def test_executor_schema_reports_order_back(self) -> None:
        schema = compile_executor_schema(ActionRegistry(ui_screen="OVERWORLD"))
        props = schema["properties"]
        self.assertEqual(props["order_status"]["enum"], ["working", "done", "blocked"])
        self.assertLessEqual(props["order_report"]["maxLength"], 160)
        for k in ("order_status", "order_report", "note", "action"):
            self.assertIn(k, schema["required"])

    def test_prompts_describe_supervisor_and_worker_roles(self) -> None:
        sp = STRATEGIST_SYSTEM_PROMPT.lower()
        for token in ("supervisor", "observe", "verify", "executor_task", "order_status", "order_report",
                      "one extremely short", "single-task", "long_term_goals", "team review on every call"):
            self.assertIn(token, sp)
        ep = EXECUTOR_SYSTEM_PROMPT.lower()
        for token in ("current_order", "order_status", "order_report", "done", "blocked", "working"):
            self.assertIn(token, ep)
        self.assertIn("only task", ep)

    def test_supervisor_cadence_is_frequent(self) -> None:
        cfg = V3Config()
        self.assertLessEqual(cfg.strategist_every_steps, 10)
        self.assertLessEqual(cfg.strategist_min_gap_steps, 4)


class TestSupervisorEngine(unittest.TestCase):
    def _engine(self, td: str, **cfgkw) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False, **cfgkw)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _data(self, **kw):
        d = {
            "analysis": "Previous order confirmed: entered the lab.",
            "prep_needed": False,
            "campaign_goal": None,
            "prep_goal": None,
            "tactical_advice": "Talk to Prof. Oak",
            "notebook_ops": {"add": [], "remove": []},
            "roster_plan": None,
            "long_term_goal_id": "all_gym_badges",
        }
        d.update(kw)
        return d

    def test_apply_strategist_result_sets_short_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            engine._apply_strategist_result(self._data(executor_task="Talk to Prof. Oak"), map_name="PalletTown_ProfessorOaksLab")
            self.assertEqual(engine.current_order, "Talk to Prof. Oak")
            self.assertEqual(engine.order_status, "new")
            self.assertEqual(engine.order_report, "")

    def test_apply_falls_back_to_advice_when_order_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            engine._apply_strategist_result(self._data(tactical_advice="Buy 5 Poke Balls"), map_name="ViridianCity_Mart")
            self.assertEqual(engine.current_order, "Buy 5 Poke Balls")

    def test_order_report_parsed_and_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            st = engine._record_order_report({"order_status": "Done", "order_report": " Entered lab; Oak at 6,4 "})
            self.assertEqual(st, "done")
            self.assertEqual(engine.order_status, "done")
            self.assertEqual(engine.order_report, "Entered lab; Oak at 6,4")
            self.assertTrue(any("done" in x and "Oak at 6,4" in x for x in engine._order_reports))
            # unknown/missing status -> working
            self.assertEqual(engine._record_order_report({}), "working")

    def test_strategist_due_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td, strategist_every_steps=5, strategist_min_gap_steps=1)
            # fresh engine: no active goal -> due
            self.assertTrue(engine._strategist_due())
            engine.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
            # no order yet -> due
            self.assertTrue(engine._strategist_due())
            engine.current_order = "Walk north to Route 1"
            engine.order_status = "working"
            engine.force_replan = False
            engine.step_count = 1
            self.assertFalse(engine._strategist_due())
            engine.step_count = 5
            self.assertTrue(engine._strategist_due())  # periodic cycle
            engine.step_count = 1
            engine.order_status = "done"
            self.assertTrue(engine._strategist_due())  # finished -> immediate replan
            engine.order_status = "blocked"
            self.assertTrue(engine._strategist_due())
            engine.order_status = "working"
            engine.force_replan = True
            self.assertTrue(engine._strategist_due())

    def test_payloads_carry_order_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            st = replace(engine.decoder.read_state(), in_game=True, ui_screen="OVERWORLD")
            engine._last_state = st
            engine.current_order = "Enter lab door (16,13)"
            engine.order_status = "working"
            engine.order_report = "At the door now"
            engine._order_reports.append("step 4: working — At the door now")
            engine._recent_actions.append("explore_frontier: walked 3 steps")
            pois = SemanticPOISet(map_id="", map_name=st.map_name)
            sp = engine._build_strategist_payload(st, pois, "supervisor_cycle")
            self.assertEqual(sp["current_order"], "Enter lab door (16,13)")
            self.assertEqual(sp["order_status"], "working")
            self.assertEqual(sp["order_report"], "At the door now")
            self.assertIn("executor_reports", sp)
            self.assertIn("recent_actions", sp)
            ep = engine._build_executor_payload(st, pois)
            self.assertEqual(ep["current_order"], "Enter lab door (16,13)")

    def test_supervisor_runs_concurrently_every_step_by_default(self) -> None:
        cfg = V3Config()
        self.assertEqual(cfg.strategist_every_steps, 1)
        self.assertEqual(cfg.strategist_min_gap_steps, 1)
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            engine.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
            engine.current_order = "hunt_wild_pokemon grass_1"
            engine.order_status = "working"
            engine.force_replan = False
            for stp in (1, 3, 7, 11):
                engine.step_count = stp
                self.assertTrue(engine._strategist_due())

    def test_prompts_teach_game_facts_and_concrete_orders(self) -> None:
        sp = STRATEGIST_SYSTEM_PROMPT.lower()
        self.assertIn("game facts", sp)
        self.assertIn("wild pokemon battles give exp only, never money", sp)
        self.assertIn("only trainer battles pay prize money", sp)
        self.assertIn("only the pokemon in party slot 1", sp)
        self.assertIn("set_party_lead slot n", sp)
        self.assertIn("keep it: resend the same `executor_task` unchanged", sp)
        self.assertIn("one exact target", sp)
        self.assertIn("never write general guides", sp)
        self.assertIn("not permanently impassable", sp)
        ep = EXECUTOR_SYSTEM_PROMPT.lower()
        self.assertIn("names an action with an option", ep)
        self.assertIn("use exactly that legal action with that option", ep)

    def test_false_game_notes_are_rejected(self) -> None:
        from src.memory_v3 import is_control_note
        self.assertTrue(is_control_note("Viridian City Mart: $48 far too little for supplies. Must grind money on Route2."))
        self.assertTrue(is_control_note("Route2 grass_1 (35 tiles) yielded zero encounters during patrol — do not re-patrol this patch."))
        self.assertFalse(is_control_note("Viridian City Mart sells Poke Balls for $200."))


if __name__ == "__main__":
    unittest.main()
