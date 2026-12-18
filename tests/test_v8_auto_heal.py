"""V8 regression tests: deterministic heal inside a healing location.

Live failure (steps 232-246): Wartortle reached the Viridian City Pokemon Center with
the heal goal active (every attacking move at 0 PP), but the walk there had raised
steps_without_durable_progress, so Recovery fired on the doorstep and told the bot to
abandon the center. It left without healing and ping-ponged city <-> forest <-> gatehouse
for 14+ steps. The engine now runs heal_party directly when a heal goal is active inside
a healing location, and Recovery may no longer pop a heal goal while the party is hurt.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.executor_v3 import ExecutionOutcome
from src.goal_stack import GoalItem
from src.llm_client import CognitiveRouterV3, LLMCallResult, OllamaClientV3
from src.ram_decoder import OwnPokemon
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)
        self.recovery_calls = 0
        self.recovery_reply = {
            "root_cause": "Loop detected",
            "analysis": "abandon the Pokemon Center",
            "tactical_advice": "Abandon the Pokemon Center interior.",
            "pop_top_goal": True,
            "new_prep_goal": None,
            "notebook_ops": {"add": [], "remove": []},
        }

    def run_recovery_strategist(self, payload):
        self.recovery_calls += 1
        return LLMCallResult(True, dict(self.recovery_reply), "{}", "", 5, 50.0, "stub", 50, False)

    def run_tactical_executor(self, payload, registry, screenshot_path=None, temperature=0.15):
        raise AssertionError("executor LLM must not be needed for an auto-heal step")


def _party(*, hp: int, pp: list) -> list:
    return [
        OwnPokemon(
            slot=1, species_id=8, species="Wartortle", nickname="A", level=16, exp=400,
            hp=hp, max_hp=48, status=0, status_code="OK",
            atk=14, defn=16, spe=13, spa=15, spd=16,
            moves=["Water Gun", "Tail Whip", "Bubble", "Withdraw"],
            move_ids=[55, 39, 145, 110],
            pp=pp, max_pp=[25, 30, 30, 40],
        )
    ]



def _make_engine(td: str) -> AgentEngineV3:
    sym = SymbolRegistry()
    ref = build_test_rom_ref(sym)
    emu = FakeEmulator(sym)
    cfg = V3Config(state_dir=Path(td), real_time_1x=False)
    return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))


def _state(engine: AgentEngineV3, *, map_name: str, hp: int = 29, pp=None, screen: str = "OVERWORLD"):
    pp = pp if pp is not None else [0, 30, 0, 40]
    return replace(
        engine.decoder.read_state(),
        in_game=True,
        battle=None,
        field_locked=False,
        ui_screen=screen,
        map_name=map_name,
        party=_party(hp=hp, pp=pp),
    )


def _push_heal_goal(engine: AgentEngineV3) -> None:
    engine.goals.stack = []
    engine.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
    engine.goals.set_level(
        GoalItem(
            level="L1_PREP", kind="heal",
            objective="Heal party HP/PP at nearest Pokemon Center or home.",
            completion_condition="party_healthy", created_step=1, ttl_steps=60,
        )
    )


class TestV8AutoHeal(unittest.TestCase):
    def test_auto_heal_runs_heal_party_inside_center_with_heal_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity_PokemonCenter_1F")
            _push_heal_goal(engine)
            calls = []

            def fake_exec(call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None):
                calls.append(dict(call))
                healed = replace(state, party=_party(hp=48, pp=[25, 30, 30, 40]))
                return ExecutionOutcome(True, "heal_party", "Party fully restored (HP, status, and PP).", healed, made_progress=True)

            engine.executor.execute = fake_exec  # type: ignore[method-assign]
            pois = SemanticPOISet(map_id="5:4", map_name=st.map_name)
            out = engine._auto_heal_step(st, pois, "")
            self.assertIsNotNone(out)
            self.assertEqual(calls, [{"tool": "heal_party"}])
            self.assertEqual(out["tool"], "heal_party")
            self.assertTrue(out["ok"])
            self.assertEqual(engine._last_state.party[0].hp, 48)
            # A completed heal resets the no-progress streak so recovery cannot fire next step.
            self.assertEqual(engine.cycle.steps_without_durable_progress, 0)

    def test_auto_heal_skips_healthy_party(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity_PokemonCenter_1F", hp=48, pp=[25, 30, 30, 40])
            _push_heal_goal(engine)
            engine.executor.execute = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not heal a healthy party"))  # type: ignore[method-assign]
            self.assertIsNone(engine._auto_heal_step(st, SemanticPOISet(map_id="5:4", map_name=st.map_name), ""))

    def test_auto_heal_skips_outside_heal_location(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="Route2")
            _push_heal_goal(engine)
            engine.executor.execute = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not heal outside a healing location"))  # type: ignore[method-assign]
            self.assertIsNone(engine._auto_heal_step(st, SemanticPOISet(map_id="3:20", map_name=st.map_name), ""))

    def test_auto_heal_runs_without_heal_goal_when_party_urgent(self) -> None:
        # V15: urgent live party facts (no damaging PP / low HP / fainted) trigger the
        # deterministic heal even when the LLM never created an L1 heal goal.
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity_PokemonCenter_1F")
            engine.goals.stack = []
            engine.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
            calls = []

            def fake_exec(call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None):
                calls.append(dict(call))
                healed = replace(state, party=_party(hp=48, pp=[25, 30, 30, 40]))
                return ExecutionOutcome(True, "heal_party", "Party fully restored (HP, status, and PP).", healed, made_progress=True)

            engine.executor.execute = fake_exec  # type: ignore[method-assign]
            out = engine._auto_heal_step(st, SemanticPOISet(map_id="5:4", map_name=st.map_name), "")
            self.assertIsNotNone(out)
            self.assertEqual(calls, [{"tool": "heal_party"}])

    def test_auto_heal_failure_falls_back_without_returning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity_PokemonCenter_1F")
            _push_heal_goal(engine)
            calls = []

            def bad_exec(*a, **k):
                calls.append(1)
                return ExecutionOutcome(False, "heal_party", "NO_TALK", st)

            engine.executor.execute = bad_exec  # type: ignore[method-assign]
            engine.step_count = 50
            pois = SemanticPOISet(map_id="5:4", map_name=st.map_name)
            self.assertIsNone(engine._auto_heal_step(st, pois, ""))
            self.assertEqual(len(calls), 1)
            # Cooldown: the next step must not burn another FSM attempt on the same map.
            engine.step_count = 52
            self.assertIsNone(engine._auto_heal_step(st, pois, ""))
            self.assertEqual(len(calls), 1)

    def test_recovery_cannot_pop_heal_goal_while_party_hurt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity")
            _push_heal_goal(engine)
            ok = engine._run_recovery(st, SemanticPOISet(map_id="3:1", map_name=st.map_name))
            self.assertTrue(ok)
            self.assertEqual(engine.goals.active.kind, "heal")

    def test_recovery_cannot_replace_heal_goal_with_new_prep_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="Route2")
            _push_heal_goal(engine)
            engine.router.recovery_reply.update({
                "pop_top_goal": False,
                "new_prep_goal": {"kind": "recruit", "objective": "Recruit Pidgey or Rattata from Route2 grass."},
            })
            ok = engine._run_recovery(st, SemanticPOISet(map_id="3:20", map_name=st.map_name))
            self.assertTrue(ok)
            self.assertEqual(engine.goals.active.kind, "heal")

    def test_recovery_can_pop_non_heal_goal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity", hp=48, pp=[25, 30, 30, 40])
            engine.goals.stack = []
            engine.goals.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
            engine.goals.set_level(GoalItem(level="L1_PREP", kind="explore", objective="Explore Route2"))
            ok = engine._run_recovery(st, SemanticPOISet(map_id="3:1", map_name=st.map_name))
            self.assertTrue(ok)
            self.assertEqual(engine.goals.active.level, "L0_CAMPAIGN")


if __name__ == "__main__":
    unittest.main()


class TestV8AutoHealBeatsRecovery(unittest.TestCase):
    """A heal goal inside the center must execute even when the CycleGuard streak is due."""

    def test_step_once_heals_before_recovery_pivot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(td)
            st = _state(engine, map_name="ViridianCity_PokemonCenter_1F")
            _push_heal_goal(engine)
            engine.decoder.read_state = lambda *a, **k: st  # type: ignore[method-assign]
            engine.cycle.steps_without_durable_progress = 8
            engine.cycle.stall_count = 3
            healed = replace(st, party=_party(hp=48, pp=[25, 30, 30, 40]))
            engine.executor.execute = (
                lambda call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None:
                ExecutionOutcome(True, "heal_party", "Party fully restored (HP, status, and PP).", healed, made_progress=True)
            )
            out = engine.step_once()
            self.assertEqual(out.get("tool"), "heal_party")
            self.assertTrue(out.get("ok"))
            self.assertNotEqual(engine.goals.active.kind, "heal")  # satisfied heal goal auto-popped
            # Recovery must not have fired at all while the heal was protected, even with
            # the no-progress streak above RECOVERY_BUDGET and stall_count >= 3.
            self.assertEqual(engine.router.recovery_calls, 0)


class TestStaleHurtAdvice(unittest.TestCase):
    """Advice about a hurt party must not outlive the hurt (drove the healed bot back to the Center)."""

    def _engine(self, td: str):
        engine = _make_engine(td)
        # Match the fake state's open DAG gate so _sync_... leaves goals/advice alone and only
        # the stale-hurt-advice rule under test can clear it.
        engine.goals.stack = [GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[get_oaks_parcel] x")]
        engine.goals.tactical_advice = (
            "Wartortle HP is low (60%). Navigate to ViridianCity to use the Pokemon Center. "
            "Once healed, return to Viridian Forest to hunt Pidgey and Rattata."
        )
        engine.force_replan = False
        return engine

    def test_hurt_advice_cleared_when_party_fully_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            st = _state(engine, map_name="ViridianCity", hp=48, pp=[25,30,30,40])
            engine._sync_v7_campaign_and_guard(st)
            self.assertEqual(engine.goals.tactical_advice, "")
            self.assertTrue(engine.force_replan)

    def test_hurt_advice_kept_while_party_still_hurt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            st = _state(engine, map_name="ViridianCity", hp=29, pp=[25,30,30,40])
            engine._sync_v7_campaign_and_guard(st)
            self.assertIn("HP is low", engine.goals.tactical_advice)
