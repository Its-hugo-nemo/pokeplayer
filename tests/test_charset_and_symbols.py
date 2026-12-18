"""Tests for Gen 3 charset decoding, SymbolRegistry .sym loading, and RomSpeciesRef."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.charset import decode_gen3_string, encode_gen3_string
from src.rom_ref import (
    GROWTH_ERRATIC,
    GROWTH_FAST,
    GROWTH_FLUCTUATING,
    GROWTH_MEDIUM_FAST,
    GROWTH_MEDIUM_SLOW,
    GROWTH_SLOW,
    exp_for_level,
    level_from_exp,
)
from src.symbols import SymbolRegistry
from tests.fake_emulator import build_test_rom_ref


class TestCharsetAndSymbols(unittest.TestCase):
    def test_variable_length_0xfc_control_codes(self) -> None:
        # 0xFC 0x04 (COLOR_HIGHLIGHT_SHADOW: 3 args) + "Hello" + 0xFC 0x0B (PLAY_BGM: 2 args) + "!"
        raw = (
            bytes([0xFC, 0x04, 0x01, 0x02, 0x03])
            + encode_gen3_string("Hello")[:-1]
            + bytes([0xFC, 0x0B, 0x34, 0x12])
            + bytes([0xFC, 0x07])  # RESET_FONT: 0 args
            + encode_gen3_string(" World!")
        )
        self.assertEqual(decode_gen3_string(raw), "Hello World!")

    def test_symbol_registry_sym_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym_file = Path(td) / "test.sym"
            sym_file.write_text(
                "02023be4 g 00000160 .ewram gBattleMons\n"
                "08134849 l 00000050 .text CB2_ShowPokemonSummaryScreen\n",
                encoding="utf-8",
            )
            reg = SymbolRegistry(sym_file)
            self.assertTrue(reg.loaded_from_sym)
            self.assertEqual(reg.addr("gBattleMons"), 0x02023BE4)
            # Thumb bit stripped from ROM function address
            self.assertEqual(reg.addr("CB2_ShowPokemonSummaryScreen"), 0x08134848)

    def test_exact_gen3_growth_rates(self) -> None:
        for gr in (
            GROWTH_MEDIUM_FAST,
            GROWTH_ERRATIC,
            GROWTH_FLUCTUATING,
            GROWTH_MEDIUM_SLOW,
            GROWTH_FAST,
            GROWTH_SLOW,
        ):
            for lv in (1, 5, 16, 36, 50, 75, 100):
                xp = exp_for_level(gr, lv)
                self.assertEqual(level_from_exp(gr, xp), lv, f"Mismatch for growth={gr}, lv={lv}")

    def test_rom_status_move_detection_fixes_sand_attack_and_poisonpowder(self) -> None:
        ref = build_test_rom_ref()
        self.assertTrue(ref.move_info("Sand-Attack").is_status)
        self.assertTrue(ref.move_info("Poisonpowder").is_status)
        self.assertTrue(ref.move_info("Harden").is_status)
        self.assertFalse(ref.move_info("Bite").is_status)
        self.assertTrue(ref.move_info("Surf").is_special)
        self.assertFalse(ref.move_info("Cut").is_special)


if __name__ == "__main__":
    unittest.main()
