"""V10 continuous Supervisor / isolated Executor contract tests.

Barrett's requirements:
- the Strategist is a continuous background monitor and planner; it must not churn the
  Executor's in-flight order between commands;
- the Executor sees only the immediate command it was given and works only on that command;
- the loop must not repeat failed orders or oscillate (code-side predicates, not LLM claims).
"""

from __future__ import annotations

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import STRATEGIST_JSON_SCHEMA
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.goal_stack import GoalItem
from src.llm_client import EXECUTOR_SYSTEM_PROMPT, STRATEGIST_SYSTEM_PROMPT, CognitiveRouterV3, LLMCallResult, OllamaClientV3
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)


class _ScriptedStrategistRouter(_StubRouter):
    def __init__(self, cfg: V3Config, task: str) -> None:
        super().__init__(cfg)
        self.task = task
        self.calls = 0

    def run_campaign_strategist(self, payload):  # type: ignore[override]
        self.calls += 1
        data = {
            "analysis": "Observed live state; issued order.",
            "prep_needed": False,
            "campaign_goal": None,
            "prep_goal": None,
            "tactical_advice": self.task,
            "notebook_ops": {"add": [], "remove": []},
            "roster_plan": None,
            "long_term_goal_id": "all_gym_badges",
            "executor_task": self.task,
            "order_action": "replace",
        }
        return LLMCallResult(
            ok=True, data=data, raw_text="{}", error="", latency_ms=1,
            tokens_per_sec=1.0, model="fake", prompt_tokens=1, truncated=False,
        )


def _data(**kw):
    d = {
        "analysis": "Verified live state.",
        "prep_needed": False,
        "campaign_goal": None,
        "prep_goal": None,
        "tactical_advice": "enter_door door_1",
        "notebook_ops": {"add": [], "remove": []},
        "roster_plan": None,
        "long_term_goal_id": "all_gym_badges",
        "executor_task": "enter_door door_1",
        "order_action": "replace",
    }
    d.update(kw)
    return d


class TestV10Contracts(unittest.TestCase):
    def _engine(self, td: str, **cfgkw) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False, **cfgkw)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, engine: AgentEngineV3, **kw):
        st = replace(engine.decoder.read_state(), in_game=True, ui_screen="OVERWORLD", **kw)
        engine._last_state = st
        return st

    def test_schema_and_prompts_include_order_contract(self) -> None:
        self.assertEqual(STRATEGIST_JSON_SCHEMA["properties"]["order_action"]["enum"], ["keep", "replace"])
        self.assertIn("order_action", STRATEGIST_JSON_SCHEMA["required"])
        sp = STRATEGIST_SYSTEM_PROMPT.lower()
        self.assertIn("order_action", sp)
        self.assertIn("continuous", sp)
        self.assertIn("order_attempts", sp)
        self.assertIn("order_failures_here", sp)
        ep = EXECUTOR_SYSTEM_PROMPT.lower()
        self.assertIn("only task", ep)
        self.assertNotIn("tactical_advice", ep)
        self.assertNotIn("active_goal", ep)
        self.assertNotIn("target_map", ep)

    def test_keep_preserves_inflight_order_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            eng.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge] Test"))
            eng._apply_strategist_result(_data(), map_name=st.map_name)
            eng.step_count = 1
            eng._record_order_report({"order_status": "working", "order_report": "Walking to door"})
            oid = eng.order_id
            task = eng.current_order
            # A background monitoring tick that tries to change the order while "keep" is set.
            eng._apply_strategist_result(
                _data(executor_task="explore_frontier frontier_1", tactical_advice="explore_frontier frontier_1", order_action="keep"),
                map_name=st.map_name,
            )
            self.assertEqual(eng.current_order, task)
            self.assertEqual(eng.order_status, "working")
            self.assertEqual(eng.order_report, "Walking to door")
            self.assertEqual(eng.order_id, oid)

    def test_replace_is_gated_by_min_dwell_then_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td, order_min_dwell_steps=2, order_stall_steps=99, order_lease_steps=99)
            st = self._state(eng)
            eng.step_count = 3
            eng.current_order = "enter_door door_1"
            eng.order_status = "new"
            eng._last_order_step = 3
            eng._order_last_progress_step = 3
            eng.order_id = 5
            # Fresh order, different kind -> rejected by min dwell.
            eng._apply_strategist_result(_data(executor_task="explore_frontier frontier_1"), map_name=st.map_name, trigger="monitor", reasoned_order_id=5)
            self.assertEqual(eng.current_order, "enter_door door_1")
            self.assertTrue(eng._order_rejections)
            # After dwell elapses the supervisor may replace it (reasoned against current id).
            eng.step_count = 6
            eng._apply_strategist_result(_data(executor_task="explore_frontier frontier_1"), map_name=st.map_name, trigger="monitor", reasoned_order_id=eng.order_id)
            self.assertEqual(eng.current_order, "explore_frontier frontier_1")
            self.assertEqual(eng.order_status, "new")
            self.assertGreater(eng.order_id, 5)

    def test_stale_supervisor_result_cannot_change_order_but_updates_notes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            eng.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge] Test"))
            eng.current_order = "enter_door door_1"
            eng.order_status = "working"
            eng.order_id = 9
            eng._apply_strategist_result(_data(executor_task="explore_frontier frontier_2"), map_name=st.map_name, reasoned_order_id=7)
            self.assertEqual(eng.current_order, "enter_door door_1")
            self.assertEqual(eng.order_status, "working")
            self.assertEqual(eng.order_id, 9)
            self.assertIn("Verified live state", eng.goals.last_analysis)

    def test_blocked_key_cooldown_blocks_same_map_no_fact_and_allows_new_fact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td, order_min_dwell_steps=0)
            st = self._state(eng)
            eng.step_count = 10
            eng.current_order = "enter_door door_9"
            eng.order_status = "blocked"
            eng.order_id = 2
            eng._record_order_attempt("blocked", "door requires badge", state=st, order_text="enter_door door_9", order_id=2)
            # Another working order is in flight; re-proposing the failed key on the same
            # map/state is rejected and the in-flight order is kept.
            eng.current_order = "cross_border EAST"
            eng.order_status = "working"
            eng.order_id = 3
            eng._last_order_step = 10
            eng._order_last_progress_step = 10
            eng._apply_strategist_result(_data(executor_task="enter_door door_9"), map_name=st.map_name, reasoned_order_id=3)
            self.assertEqual(eng.current_order, "cross_border EAST")
            self.assertEqual(eng.order_status, "working")
            # A different target is accepted immediately.
            eng._apply_strategist_result(_data(executor_task="enter_door door_3"), map_name=st.map_name, reasoned_order_id=3)
            self.assertEqual(eng.current_order, "enter_door door_3")
            # New checkable fact (money changed) lifts the cooldown for the old key.
            st2 = self._state(eng)
            eng._last_state = replace(st2, progression=replace(st2.progression, money=st2.progression.money + 100))
            eng.order_status = "working"
            eng._last_order_step = eng.step_count
            eng._order_last_progress_step = eng.step_count
            eng._apply_strategist_result(
                _data(executor_task="enter_door door_9"), map_name=st2.map_name, reasoned_order_id=eng.order_id
            )
            self.assertEqual(eng.current_order, "enter_door door_9")

    def test_repeating_finished_order_is_rejected_and_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            eng.current_order = "cross_border NORTH"
            eng.order_status = "blocked"
            eng.order_id = 4
            eng._apply_strategist_result(_data(executor_task="cross_border NORTH"), map_name=st.map_name, reasoned_order_id=4)
            self.assertEqual(eng.current_order, "")
            self.assertTrue(any("fresh" in r or "repeated" in r for r in eng._order_rejections))

    def test_attempt_log_persists_and_feeds_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            eng.step_count = 12
            eng.current_order = "enter_door door_9"
            eng.order_id = 3
            eng._record_order_attempt("blocked", "locked", state=st)
            self.assertTrue((Path(td) / "order_attempts.json").exists())
            sp = eng._build_strategist_payload(st, SemanticPOISet(map_id="", map_name=st.map_name), "monitor")
            self.assertTrue(any("enter_door door_9" in str(a) for a in sp["order_attempts"]))
            self.assertTrue(sp["order_failures_here"])
            self.assertFalse(sp["order_failures_here"][0]["retry_allowed"])
            # Reload in a fresh engine keeps the attempt log.
            eng2 = self._engine(td)
            self.assertTrue(any("enter_door door_9" in str(a) for a in eng2._order_attempts))

    def test_executor_payload_is_isolated_to_immediate_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            eng.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Beat Brock", target_map="PewterCity"))
            eng.current_order = "enter_door door_1"
            eng._order_actions.append("explore_frontier frontier:3 -> moved 2")
            eng._order_zero_delta_steps = 2
            ep = eng._build_executor_payload(st, SemanticPOISet(map_id="", map_name=st.map_name))
            for k in ("ui_screen", "map", "pos", "current_order", "order_age_steps", "order_recent_actions", "party", "order_warning"):
                self.assertIn(k, ep)
            for k in ("active_goal", "tactical_advice", "memory", "recent_dialogues", "steps_without_durable_progress", "recent_actions", "loop_warning"):
                self.assertNotIn(k, ep)

    def test_deterministic_order_action_parser_and_completion(self) -> None:
        from types import SimpleNamespace
        from src.action_schema import ActionRegistry, ActionSpec
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            reg = ActionRegistry(ui_screen="OVERWORLD")
            reg.add(ActionSpec("enter_door", "door", {
                "type": "object",
                "properties": {"tool": {"const": "enter_door"},
                               "poi_id": {"type": "string", "enum": ["door_5_9", "door_30_62"]}},
                "required": ["tool", "poi_id"], "additionalProperties": False,
            }))
            reg.add(ActionSpec("cross_border", "border", {
                "type": "object",
                "properties": {"tool": {"const": "cross_border"},
                               "direction": {"type": "string", "enum": ["NORTH", "EAST"]}},
                "required": ["tool", "direction"], "additionalProperties": False,
            }))
            self.assertEqual(eng._order_to_action("enter_door door_5_9", reg), {"tool": "enter_door", "poi_id": "door_5_9"})
            self.assertEqual(eng._order_to_action("cross_border north", reg), {"tool": "cross_border", "direction": "NORTH"})
            self.assertIsNone(eng._order_to_action("enter_door door_99_99", reg))
            self.assertIsNone(eng._order_to_action("enter_door with feeling", reg))
            st_done, _rep = eng._deterministic_order_result(
                {"tool": "enter_door", "poi_id": "door_5_9"},
                SimpleNamespace(ok=True, summary="Entered door (5,9) -> Route2_ViridianForest_NorthEntrance.", dialogue_seen=""),
            )
            self.assertEqual(st_done, "done")
            st_work, _rep = eng._deterministic_order_result(
                {"tool": "enter_door", "poi_id": "door_5_9"},
                SimpleNamespace(ok=True, summary="Battle started while approaching door.", dialogue_seen=""),
            )
            self.assertEqual(st_work, "working")
            st_block, _rep = eng._deterministic_order_result(
                {"tool": "enter_door", "poi_id": "door_5_9"},
                SimpleNamespace(ok=False, summary="Door (5,9) unreachable.", dialogue_seen=""),
            )
            self.assertEqual(st_block, "blocked")

    def test_background_thread_issues_order_and_stops_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False, strategist_tick_sec=1.0)
            router = _ScriptedStrategistRouter(cfg, "explore_frontier frontier_1")
            eng = AgentEngineV3(emu, cfg, rom_ref=ref, router=router)
            st = replace(eng.decoder.read_state(), in_game=True, ui_screen="OVERWORLD")
            eng._last_state = st
            eng.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge] Test"))
            eng.start_background()
            eng._publish_strategist_observation(st, SemanticPOISet(map_id="", map_name=st.map_name), trigger="startup")
            deadline = time.time() + 3.0
            while time.time() < deadline and eng.current_order != "explore_frontier frontier_1":
                eng._commit_pending_supervisor()
                time.sleep(0.05)
            self.assertEqual(eng.current_order, "explore_frontier frontier_1")
            self.assertEqual(eng.order_status, "new")
            self.assertGreaterEqual(router.calls, 1)
            eng.close()
            self.assertFalse(eng._strategist_thread.is_alive())


if __name__ == "__main__":
    unittest.main()
