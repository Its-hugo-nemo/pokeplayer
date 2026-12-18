"""V16 semantic intent surface, context cap, and battle heal-loop guard tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import ActionRegistry, ActionSpec, build_action_registry
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.intent_api import KNOWN_UI_SCREENS, SCREEN_INTENTS, SUBSTAGE_INTENTS, coverage_gaps, is_incidental_menu
from src.semantic_atlas import SemanticAtlas, SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter
from tests.test_v14_battle_truth import _battle, _mon


class TestV16IntentAPI(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, eng: AgentEngineV3, *, ui="BATTLE_TEXT", party=None, battle=None, field_locked=False):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen=ui, map_name="Route3")
        st.party = party or [_mon(1, "Wartortle", 24, 60, 68)]
        st.battle = battle
        st.field_locked = field_locked
        return st

    def test_every_decoder_screen_has_explicit_intent_coverage(self) -> None:
        self.assertEqual(coverage_gaps(KNOWN_UI_SCREENS), {})
        for sc in KNOWN_UI_SCREENS:
            self.assertTrue(sc in SCREEN_INTENTS or sc in {"TITLE", "SHOP_MENU", "SAFARI_MENU", "SAVE_MENU", "LINK_MENU"}, sc)

    def test_registry_substage_and_declared_intents_match(self) -> None:
        from src.intent_api import allowed_intents
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng, ui="BATTLE_TEXT", battle=_battle((1,)))
            reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="m", map_name="Route3"), eng.rom_ref)
            self.assertTrue(reg.sub_stage in ("battle_text", "BATTLE_TEXT", "battle_action", "battle"))
            self.assertTrue(set(reg.specs) <= allowed_intents("BATTLE_TEXT"))

    def test_battle_text_exposes_semantic_continue_not_raw_press(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng, ui="BATTLE_TEXT", battle=_battle((1,)))
            reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="m", map_name="Route3"), eng.rom_ref)
            self.assertIn("battle_continue", reg.specs)
            self.assertNotIn("press", reg.specs)

    def test_other_menu_is_a_decision_screen_not_incidental(self) -> None:
        self.assertFalse(is_incidental_menu("OTHER_MENU"))
        self.assertNotIn("close_menu", SCREEN_INTENTS["OTHER_MENU"])
        self.assertTrue(SUBSTAGE_INTENTS.get("shop_quantity"))

    def test_registry_source_never_exposes_raw_press(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src" / "action_schema.py"
        self.assertNotIn('ActionSpec("press"', src.read_text(encoding="utf-8"))

    def test_incidental_menu_exposes_only_close_menu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng, ui="BAG_MENU", battle=_battle((1,)))
            reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="m", map_name="Route3"), eng.rom_ref)
            self.assertEqual(list(reg.specs.keys()), ["close_menu"])
            self.assertTrue(is_incidental_menu("BAG_MENU"))

    def test_battle_move_options_expose_type_power_pp_and_effectiveness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng, ui="BATTLE_ACTION", battle=_battle((1,)))
            reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="m", map_name="Route3"), eng.rom_ref)
            self.assertIn("battle_move", reg.specs)
            opts = reg.specs["battle_move"].prompt_info["move_options"]
            self.assertIn("1", opts)
            first = opts["1"]
            for key in ("move_id", "name", "type", "power", "pp", "max_pp", "is_status"):
                self.assertIn(key, first)

    def test_strategist_payload_is_bounded_even_with_large_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.config = replace(eng.config, strategist_payload_max_chars=6000)
            huge = {
                "recent_events": ["event " + "x" * 2000 for _ in range(50)],
                "seen_wild_by_map": {f"Map{i}": [f"species{i}_{j}" for j in range(50)] for i in range(50)},
                "atlas_summary": {"discovered_maps_count": 50, "maps": [{"map": "x" * 1000} for _ in range(50)]},
                "team_analytics": {"party": [{"moves": ["y" * 2000] * 20} for _ in range(50)]},
                "pois_here": {"items": [{"id": "p" * 2000} for _ in range(50)]},
                "current_order": "walk", "party_health": {"urgent": False},
            }
            out = eng._compact_strategist_payload(huge)
            self.assertLessEqual(eng._payload_chars(out), 6000)
            self.assertEqual(out.get("current_order"), "walk")
            self.assertIn("party_health", out)

    def test_heal_fail_count_blocks_repeating_battle_item(self) -> None:
        from tests.test_v15_sustain_and_battle_policy import TestV15
        t = TestV15()
        with tempfile.TemporaryDirectory() as td:
            eng = t._engine(td)
            st = t._state(
                eng,
                ui="BATTLE_ACTION",
                party=[_mon(1, "Wartortle", 24, 31, 68), _mon(2, "Mankey", 5, 0, 19)],
                battle=replace(_battle((1,)), battle_type="TRAINER"),
            )
            st.bag = type("Bag", (), {
                "items": [type("It", (), {"item_id": 13, "name": "Potion", "qty": 0})()],
                "berry_pouch": [], "poke_balls": [], "key_items": [], "tm_case": [],
                "has_item": lambda self, n: False,
            })()
            reg = ActionRegistry(ui_screen="BATTLE_ACTION")
            reg.add(ActionSpec("battle_run", "run", {"type": "object", "properties": {"tool": {"const": "battle_run"}}, "required": ["tool"], "additionalProperties": False}))
            reg.add(ActionSpec("battle_move", "move", {"type": "object", "properties": {"tool": {"const": "battle_move"}, "slot": {"type": "integer", "enum": [1, 2]}}, "required": ["tool", "slot"], "additionalProperties": False}))
            reg.add(ActionSpec("battle_use_item", "item", {"type": "object", "properties": {"tool": {"const": "battle_use_item"}, "item_id": {"type": "integer", "enum": [13]}, "target_slot": {"type": "integer", "enum": [1]}}, "required": ["tool", "item_id", "target_slot"], "additionalProperties": False}))
            reg.add(ActionSpec("battle_struggle", "strug", {"type": "object", "properties": {"tool": {"const": "battle_struggle"}}, "required": ["tool"], "additionalProperties": False}))
            eng.rom_ref.move_info = lambda mid: type("MV", (), {"is_status": int(mid) == 45, "type_name": "Normal", "type_id": 0, "power": 40})()
            eng._battle_heal_fail_count = 1
            st.ui_screen = "BATTLE_ACTION"
            act = eng._sanitize_battle_action(st, {"tool": "battle_use_item", "item_id": 13, "target_slot": 1})
            self.assertEqual(act.get("tool"), "battle_move")
