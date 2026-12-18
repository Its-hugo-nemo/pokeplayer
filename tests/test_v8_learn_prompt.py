"""Tests for the mid-battle move-learn YES/NO prompt.

Live incident (step ~2515): Wartortle levelled up mid-battle and the game asked
"Delete a move to make room for BITE?".  The decoder saw the battle message window and
returned ui_screen=BATTLE_TEXT, so the tactician kept choosing press B (which that prompt
ignores) for 60+ steps.  The prompt now has its own state and the learn FSM answers it.
"""

from __future__ import annotations

import unittest

from src.action_schema import build_action_registry
from src.charset import encode_gen3_string
from src.emulator import KEY_BITS
from src.frame_driver import FrameDriver
from src.menu_fsms import MoveLearnFSM
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import SemanticAtlas, SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref, pack_gen3_pokemon


class TestMoveLearnPrompt(unittest.TestCase):
    def setUp(self) -> None:
        self.sym = SymbolRegistry()
        self.ref = build_test_rom_ref(self.sym)
        self.emu = FakeEmulator(self.sym)
        self.decoder = FairPlayRAMDecoder(self.emu, self.ref, self.sym)
        self.driver = FrameDriver(self.emu, self.decoder)
        self.emu.set_party([
            pack_gen3_pokemon(8, 16, 48, 48, moves=(33, 145, 55, 0), pp=(35, 30, 25, 0))
        ])
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)  # in battle
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattlerControllerFuncs"), self.sym.addr("HandleInputChooseAction"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x08)
        self._prompt_text("Delete a move to make room for Bite?")

    def tearDown(self) -> None:
        self.driver.close()

    def _prompt_text(self, text: str) -> None:
        buf = self.sym.addr("gDisplayedStringBattle")
        self.emu.write_bytes(buf, encode_gen3_string(text) + b"\xff" * 4)

    def _clear_prompt(self) -> None:
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self._prompt_text("")

    def test_decoder_classifies_learn_prompt(self) -> None:
        st = self.decoder.read_state()
        self.assertTrue(st.in_battle)
        self.assertEqual(st.ui_screen, "MOVE_LEARN_PROMPT")
        self.assertIn("Delete a move", st.dialogue)

    def test_registry_offers_learn_actions_not_blind_press(self) -> None:
        st = self.decoder.read_state()
        reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="", map_name=st.map_name), self.ref)
        self.assertIn("learn_move_replace", reg.specs)
        self.assertIn("skip_new_move", reg.specs)
        self.assertNotIn("press", reg.specs)

    def test_replace_accepts_yes_then_steers_forget_cursor(self) -> None:
        ev = {"a": 0, "down": 0}

        def on_key(e: FakeEmulator, mask: int) -> None:
            if mask & KEY_BITS["DOWN"]:
                ev["down"] += 1
            if mask & KEY_BITS["A"]:
                ev["a"] += 1
                if ev["a"] == 1:
                    # YES on the prompt opens the forget-move summary screen
                    e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_ShowPokemonSummaryScreen"))
                elif ev["a"] == 3 and ev["down"] == 2:
                    # second A confirms forgetting slot 3 -> back to the battle message window
                    self._clear_prompt()

        self.emu.on_key_press = on_key
        res = MoveLearnFSM(self.driver).decide("replace", replace_slot=3)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(ev["down"], 2)
        self.assertEqual(ev["a"], 3)

    def test_skip_declines_with_b(self) -> None:
        ev = {"b": 0}

        def on_key(e: FakeEmulator, mask: int) -> None:
            if mask & KEY_BITS["B"]:
                ev["b"] += 1
                self._clear_prompt()

        self.emu.on_key_press = on_key
        res = MoveLearnFSM(self.driver).decide("skip", None)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(ev["b"], 1)


if __name__ == "__main__":
    unittest.main()
