"""V14 battle truth, forced-switch loop fix, desync detection and screenshot tests."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from src.action_schema import STRATEGIST_JSON_SCHEMA, ActionRegistry, ActionSpec
from src.config import V3Config
from src.contracts import LiveBattleState, OwnPokemon, VisibleEnemyBattler, VisibleEnemyTeamHUD
from src.engine_v3 import AgentEngineV3, LIVE_MODES
from src.llm_client import STRATEGIST_SYSTEM_PROMPT, VISION_SCREEN_JSON_SCHEMA
from src.menu_fsms import BattleInputFSM
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter


def _mon(slot: int, species: str, level: int, hp: int, max_hp: int = 50) -> OwnPokemon:
    return OwnPokemon(
        slot=slot, species_id=1, species=species, nickname="A", level=level, exp=0,
        hp=hp, max_hp=max_hp, status=0, status_code="OK" if hp > 0 else "FNT",
        atk=10, defn=10, spe=10, spa=10, spd=10,
        moves=["Tackle", "Growl", "-", "-"], move_ids=[33, 45, 0, 0],
        pp=[35, 40, 0, 0], max_pp=[35, 40, 0, 0],
    )


def _battle(active_slots=(1,), enemy_hp=50) -> LiveBattleState:
    return LiveBattleState(
        battle_type="WILD", is_double=False, active_own_slots=list(active_slots),
        own_battlers=[],
        visible_enemies=[
            VisibleEnemyBattler(battler_idx=1, species_id=19, species="Rattata", level=5, hp_pct=enemy_hp, status_code="OK")
        ],
        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
    )


class TestBattleTruthV14(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, eng: AgentEngineV3, ui_screen: str = "PARTY_MENU", party=None, battle=None, map_name: str = "Route3"):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen=ui_screen, map_name=map_name)
        if party is not None:
            st.party = party
        st.battle = battle
        return st

    def test_live_mode_fsm_from_raw_predicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            base = self._state(eng, ui_screen="OVERWORLD", battle=None)
            self.assertEqual(eng._live_mode(base), "OVERWORLD")
            dead_active = self._state(
                eng, party=[_mon(1, "Wartortle", 24, 0, 65), _mon(2, "Mankey", 10, 20)], battle=_battle((1,))
            )
            self.assertEqual(eng._live_mode(dead_active), "FORCED_SWITCH")
            alive_switch = self._state(
                eng, party=[_mon(1, "Wartortle", 24, 30, 65), _mon(2, "Mankey", 10, 20)], battle=_battle((1,))
            )
            self.assertEqual(eng._live_mode(alive_switch), "OPTIONAL_SWITCH")
            action = self._state(eng, ui_screen="BATTLE_ACTION",
                                 party=[_mon(1, "Wartortle", 24, 30, 65), _mon(2, "Mankey", 10, 20)], battle=_battle((1,)))
            self.assertEqual(eng._live_mode(action), "BATTLE_MENU")
            dialogue = self._state(eng, ui_screen="OVERWORLD", battle=None)
            dialogue.field_locked = True
            self.assertEqual(eng._live_mode(dialogue), "DIALOGUE")
            boot = self._state(eng, ui_screen="OVERWORLD", battle=None)
            boot.in_game = False
            self.assertEqual(eng._live_mode(boot), "BOOT_MENU")

    def test_forced_switch_resolved_in_code_with_zero_llm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)

            class _NoLLM:
                def run_battle_tactician(self, *a, **k):
                    raise AssertionError("LLM tactician must not be called for forced switch")

                def run_battle_executor(self, *a, **k):
                    raise AssertionError("LLM battle executor must not be called for forced switch")

                def run_tactical_executor(self, *a, **k):
                    raise AssertionError("LLM executor must not be called for forced switch")

            eng.router = _NoLLM()  # type: ignore[assignment]
            eng.current_order = "explore_frontier frontier_24_5"
            state = SimpleNamespace(
                in_game=True, in_battle=True, ui_screen="PARTY_MENU", map_name="Route3", x=1, y=1,
                dialogue="", field_locked=False,
                party=[
                    SimpleNamespace(slot=1, species="Wartortle", level=24, hp=0, max_hp=65, hp_pct=0, status_code="FNT", is_egg=False, nickname="A"),
                    SimpleNamespace(slot=2, species="Mankey", level=10, hp=20, max_hp=25, hp_pct=80, status_code="OK", is_egg=False, nickname="A"),
                    SimpleNamespace(slot=3, species="Rattata", level=8, hp=15, max_hp=20, hp_pct=75, status_code="OK", is_egg=False, nickname="A"),
                ],
                battle=SimpleNamespace(battle_type="WILD", active_own_slots=[1], visible_enemies=[]),
                progression=SimpleNamespace(money=100),
            )
            eng._last_state = state
            captured = {}

            def fake_finish(st, pois, action, story_sig, ms, tps):
                captured["action"] = action
                return {"step": eng.step_count, "tool": action.get("tool"), "summary": "forced switch", "ok": True}

            eng._finish_battle_action = fake_finish  # type: ignore[method-assign]
            out = eng._step_battle(state, SemanticPOISet(map_id="", map_name="Route3"), ActionRegistry(ui_screen="PARTY_MENU"), [], "")
            self.assertEqual(captured["action"], {"tool": "battle_switch", "slot": 2})  # highest-level healthy bench
            self.assertEqual(out["tool"], "battle_switch")

    def test_no_damaging_move_auto_switches_to_bench_attacker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = replace(_mon(1, "Wartortle", 24, 30, 65), move_ids=[45, 0, 0, 0], pp=[40, 0, 0, 0], moves=["Tail Whip", "-", "-", "-"])
            bench = replace(_mon(2, "Mankey", 10, 20), move_ids=[33, 0, 0, 0], pp=[35, 0, 0, 0], moves=["Scratch", "-", "-", "-"])
            st = self._state(eng, ui_screen="BATTLE_ACTION", party=[active, bench], battle=_battle((1,)))
            eng.rom_ref.move_info = lambda mid: SimpleNamespace(is_status=(int(mid) == 45))  # type: ignore[method-assign]
            eng.router = SimpleNamespace()  # any LLM call would AttributeError
            captured = {}

            def fake_finish(state, pois, action, story_sig, ms, tps):
                captured["action"] = action
                return {"step": eng.step_count, "tool": action.get("tool"), "summary": "auto switch", "ok": True}

            eng._finish_battle_action = fake_finish  # type: ignore[method-assign]
            reg = ActionRegistry(ui_screen="BATTLE_ACTION")
            reg.add(ActionSpec("battle_switch", "switch", {
                "type": "object",
                "properties": {"tool": {"const": "battle_switch"}, "slot": {"type": "integer", "enum": [2]}},
                "required": ["tool", "slot"], "additionalProperties": False,
            }))
            eng._step_battle(st, SemanticPOISet(map_id="", map_name="Route3"), reg, [], "")
            self.assertEqual(captured["action"], {"tool": "battle_switch", "slot": 2})

    def test_execute_switch_from_already_open_party_menu(self) -> None:
        """Fault injection: forced-switch PARTY_MENU already open must switch without unwinding."""
        from copy import copy
        from src.menu_fsms import MenuResult
        sym = SymbolRegistry()
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(tempfile.mkdtemp()), real_time_1x=False)
        from src.frame_driver import FrameDriver
        from src.ram_decoder import FairPlayRAMDecoder

        ref = build_test_rom_ref(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        driver = FrameDriver(emu, dec, cfg)
        st = replace(dec.read_state(), in_game=True, ui_screen="PARTY_MENU", map_name="Route3")
        st.party = [_mon(1, "Wartortle", 24, 0, 65), _mon(2, "Mankey", 10, 20)]
        st.battle = _battle((1,))
        after = copy(st)
        after.ui_screen = "BATTLE_ACTION"
        after.battle = _battle((2,))
        current = {"st": st}

        class _FakeDriver:
            """Models the FRLG battle party menu: cursor moves on DOWN, A opens the
            'Do what with this PKMN?' window, A on the window confirms (leaves menu)."""
            decoder = SimpleNamespace(read_state=lambda: current["st"])

            def __init__(self):
                self.overlay = False

            def tap_button(self, button, predicate=None, max_frames=24):
                cur = current["st"]
                if self.overlay:
                    if button == "A":
                        self.overlay = False
                        current["st"] = after
                    elif button == "B":
                        self.overlay = False
                        current["st"] = replace(cur, dialogue="")
                elif button == "DOWN":
                    current["st"] = replace(cur, party_menu_slot=cur.party_menu_slot + 1)
                elif button == "UP":
                    current["st"] = replace(cur, party_menu_slot=max(0, cur.party_menu_slot - 1))
                elif button == "A":
                    self.overlay = True
                    current["st"] = replace(cur, dialogue="Do what with this PKMN?")
                res = current["st"]
                return True, res

            def _advance_one_frame(self):
                return None

        fsm = BattleInputFSM(_FakeDriver())  # type: ignore[arg-type]
        fsm.party_fsm = SimpleNamespace(navigate_to_slot=lambda slot: MenuResult(True, "OK", "nav", st), _party_context_menu_open=lambda s: False)  # type: ignore[assignment]
        called = {"open": 0}

        def fail_open():
            called["open"] += 1
            raise AssertionError("execute_switch opened the party menu even though PARTY_MENU was already open")

        fsm._open_party_menu = fail_open  # type: ignore[method-assign]
        res = fsm.execute_switch(2)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(called["open"], 0)
        self.assertIn("Switch to slot 2", res.detail)

    def test_payload_exposes_battle_truth_and_desync_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(
                eng, party=[_mon(1, "Wartortle", 24, 0, 65), _mon(2, "Mankey", 10, 20)], battle=_battle((1,))
            )
            eng._last_state = st
            eng._live_snapshot(st)
            sp = eng._build_strategist_payload(st, SemanticPOISet(map_id="", map_name="Route3"), "monitor")
            self.assertEqual(sp["live_mode"], "FORCED_SWITCH")
            self.assertTrue(sp["current_location"]["in_battle"])
            self.assertTrue(sp["battle"]["in_battle"])
            self.assertTrue(sp["battle"]["forced_switch"])
            self.assertEqual(sp["battle"]["fainted_slots"], [1])
            self.assertTrue(sp["battle"]["party"][0]["fainted"])
            self.assertTrue(sp["party_live"][0]["fainted"])
            self.assertIn("live_snapshot_version", sp)
            self.assertIn("desync_flags", sp)
            self.assertIn("engine_alerts", sp)

    def test_forced_switch_auto_alert_and_screenshot_request_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(
                eng, party=[_mon(1, "Wartortle", 24, 0, 65), _mon(2, "Mankey", 10, 20)], battle=_battle((1,))
            )
            eng._last_state = st
            eng._live_snapshot(st)
            flags = eng._desync_flags(st)
            self.assertTrue(any("forced_switch" in f for f in flags))
            # Supervisor request_screenshot flag is honored by apply.
            eng._apply_strategist_result({
                "analysis": "x", "prep_needed": False, "campaign_goal": None, "prep_goal": None,
                "roster_plan": None, "notebook_ops": {"add": [], "remove": []}, "tactical_advice": "x",
                "long_term_goal_id": "all_gym_badges", "executor_task": "", "order_action": "keep",
                "request_screenshot": True,
            })
            self.assertTrue(eng._screenshot_requested)
            # Stuck-screen detector raises a visible engine alert after K unchanged steps.
            sim = SimpleNamespace(
                in_game=True, in_battle=False, ui_screen="BATTLE_TEXT", map_name="Route3", x=1, y=1,
                dialogue="", field_locked=False, progression=SimpleNamespace(money=0),
                party=[SimpleNamespace(slot=1, species="Wartortle", level=24, hp=20, status_code="OK")],
                battle=None,
            )
            eng._last_screen_sig = None
            eng._screen_stuck_steps = 0
            for _ in range(4):
                eng._update_screen_progress(sim, action_applied=True)
            self.assertTrue(any(a.get("kind") == "stuck_screen" for a in eng._loop_alerts))


    def test_every_live_mode_has_a_legal_code_action(self) -> None:
        """Hugo review: iterate the enum so adding a live_mode fails until it has a handler."""
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            reg = ActionRegistry(ui_screen="MIXED")

            def add(name, props=None, required=()):
                p = {"tool": {"const": name}}
                p.update(props or {})
                reg.add(ActionSpec(name, name, {
                    "type": "object", "properties": p,
                    "required": ["tool", *required], "additionalProperties": False,
                }))

            add("press", {"button": {"type": "string", "enum": ["A", "B", "START"]}}, ("button",))
            add("battle_switch", {"slot": {"type": "integer", "enum": [2]}}, ("slot",))
            add("cancel_switch")
            add("battle_move", {"slot": {"type": "integer", "enum": [1]}}, ("slot",))
            add("battle_struggle")
            add("battle_run")
            dead = _mon(1, "Wartortle", 24, 0, 65)
            alive = _mon(2, "Mankey", 10, 20)
            for mode in LIVE_MODES:
                if mode == "BOOT_MENU":
                    st = self._state(eng, ui_screen="OVERWORLD", battle=None)
                    st.in_game = False
                elif mode == "OVERWORLD":
                    st = self._state(eng, ui_screen="OVERWORLD", battle=None)
                elif mode == "DIALOGUE":
                    st = self._state(eng, ui_screen="OVERWORLD", battle=None)
                    st.field_locked = True
                elif mode == "FORCED_SWITCH":
                    st = self._state(eng, party=[dead, alive], battle=_battle((1,)))
                elif mode == "OPTIONAL_SWITCH":
                    st = self._state(eng, party=[_mon(1, "Wartortle", 24, 30, 65), alive], battle=_battle((1,)))
                elif mode == "BATTLE_TEXT":
                    st = self._state(eng, ui_screen="BATTLE_TEXT", party=[alive], battle=_battle((1,)))
                elif mode == "BATTLE_MENU":
                    st = self._state(eng, ui_screen="BATTLE_ACTION", party=[alive], battle=_battle((1,)))
                elif mode == "BATTLE_BAG":
                    st = self._state(eng, ui_screen="BAG_MENU", party=[alive], battle=_battle((1,)))
                else:  # BATTLE_OTHER
                    st = self._state(eng, ui_screen="OTHER_MENU", party=[alive], battle=_battle((1,)))
                self.assertEqual(eng._live_mode(st), mode)
                act = eng._code_action_for_mode(st, reg)
                self.assertIsNotNone(act, f"live_mode {mode} has no code action")
                ok, why = reg.validate(act)
                self.assertTrue(ok, f"live_mode {mode} code action {act} invalid: {why}")
            # Dynamic UI_* screens also get a generic legal fallback handler.
            ui_st = self._state(eng, ui_screen="SHOP_OTHER", battle=None)
            act = eng._code_action_for_mode(ui_st, reg)
            self.assertIsNotNone(act)
            self.assertTrue(reg.validate(act)[0])

    def test_game_state_reload_resets_order_cooldowns_and_stuck_ledgers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.current_order = "explore_frontier frontier_1_2"
            eng.order_status = "working"
            eng._order_attempts.append({"order": "x", "outcome": "blocked"})
            eng._order_rejections.append("old cooldown")
            eng._screen_stuck_steps = 7
            eng._frame_stalled_steps = 5
            eng._on_game_state_reloaded()
            self.assertEqual(eng.current_order, "")
            self.assertEqual(eng.order_status, "")
            self.assertEqual(list(eng._order_attempts), [])
            self.assertEqual(list(eng._order_rejections), [])
            self.assertEqual(eng._screen_stuck_steps, 0)
            self.assertEqual(eng._frame_stalled_steps, 0)
            self.assertTrue(eng.force_replan)

    def test_blind_vision_agreement_computed_in_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            self.assertTrue(eng._vision_agrees("FORCED_SWITCH", "PARTY_MENU", {"screen_type": "PARTY_MENU"}))
            self.assertFalse(eng._vision_agrees("FORCED_SWITCH", "PARTY_MENU", {"screen_type": "OVERWORLD"}))
            self.assertTrue(eng._vision_agrees("BATTLE_MENU", "BATTLE_ACTION", {"screen_type": "BATTLE"}))
            self.assertTrue(eng._vision_agrees("OVERWORLD", "OVERWORLD", {"screen_type": "SHOP"}))
            self.assertFalse(eng._vision_agrees("OVERWORLD", "OVERWORLD", {"screen_type": "PARTY_MENU", "party_menu_visible": True}))
            self.assertTrue(eng._vision_agrees("FORCED_SWITCH", "PARTY_MENU", {"screen_type": "BLACK"}))  # transition frame

    def test_prompts_and_schema_support_screenshots_and_truth(self) -> None:
        self.assertIn("request_screenshot", STRATEGIST_JSON_SCHEMA["properties"])
        self.assertIn("request_screenshot", STRATEGIST_JSON_SCHEMA["required"])
        sp = STRATEGIST_SYSTEM_PROMPT
        self.assertIn("live_mode", sp)
        self.assertIn("FORCED_SWITCH", sp)
        self.assertIn("screen_vision", sp)
        self.assertIn("request_screenshot: true", sp)
        self.assertNotIn("claimed_engine_state", str(VISION_SCREEN_JSON_SCHEMA))
        self.assertIn("screen_type", VISION_SCREEN_JSON_SCHEMA["properties"])
        self.assertNotIn("agrees_with_claimed_state", VISION_SCREEN_JSON_SCHEMA["properties"])


if __name__ == "__main__":
    unittest.main()
