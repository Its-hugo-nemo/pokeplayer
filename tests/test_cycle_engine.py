"""Tests for V3 Unified State-Graph Cycle & Progress Budget Engine."""

from __future__ import annotations

import unittest

from src.config import V3Config
from src.cycle_engine import CycleEngine
from src.memory_v3 import MemoryV3
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import SemanticAtlas
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class TestCycleEngine(unittest.TestCase):
    def test_viridian_school_blackboard_two_state_menu_cycle_masks_a_and_keeps_b(self) -> None:
        """Exact regression test for ViridianCity_School 'Which topic do you want to read?' -> A -> SLP -> back."""
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        emu.write_u8(sym.addr("sLockFieldControls"), 1)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        atlas = SemanticAtlas()
        mem = MemoryV3()
        cyc = CycleEngine()

        st_menu = dec.read_state()
        st_menu.dialogue = "Which topic do you want to read?"
        st_slp = dec.read_state()
        st_slp.dialogue = "SLP: A Pokemon cannot move while asleep."

        d0 = cyc.durable_progress_vector(st_menu, atlas, mem)

        # Cycle 1: press A on menu -> goes to SLP -> press A on SLP -> returns to menu
        cyc.record_step(st_menu, st_slp, "BTN:A", d0, d0, visual_changed=True)
        cyc.record_step(st_slp, st_menu, "BTN:A", d0, d0, visual_changed=True)
        # Cycle 2: press A on menu again -> goes to SLP -> returns to menu
        cyc.record_step(st_menu, st_slp, "BTN:A", d0, d0, visual_changed=True)
        cyc.record_step(st_slp, st_menu, "BTN:A", d0, d0, visual_changed=True)

        # Persistent per-state visit table MUST now mask BTN:A on the menu while keeping BTN:B!
        masked = cyc.get_masked_effects(st_menu)
        self.assertIn("BTN:A", masked)
        self.assertNotIn("BTN:B", masked)

    def test_multi_step_overworld_macro_cycle_triggers_mask_and_recovery(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        atlas = SemanticAtlas()
        mem = MemoryV3()
        cyc = CycleEngine()

        st = dec.read_state()
        d0 = cyc.durable_progress_vector(st, atlas, mem)

        # Repeat a 2-step macro cycle (border SOUTH -> border NORTH) with zero durable progress
        rep = None
        for eff in ("border:3:1:SOUTH", "border:3:1:NORTH", "border:3:1:SOUTH", "border:3:1:NORTH"):
            rep = cyc.record_step(st, st, eff, d0, d0)
        assert rep is not None
        self.assertTrue(rep.cycle_detected)
        self.assertEqual(rep.cycle_len, 2)
        self.assertTrue(rep.needs_recovery)
        masked = cyc.get_masked_effects(st)
        self.assertIn("border:3:1:SOUTH", masked)
        self.assertIn("border:3:1:NORTH", masked)

        # Real durable progress (e.g. new tile discovered) clears all masks & counters!
        d1 = (d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7], d0[8], d0[9] + 5, d0[10], d0[11], d0[12], d0[13])
        rep_ok = cyc.record_step(st, st, "frontier:3:1:sector_1_1", d0, d1)
        self.assertTrue(rep_ok.durable_progress)
        self.assertEqual(cyc.steps_without_durable_progress, 0)
        self.assertEqual(cyc.get_masked_effects(st), set())

    def test_pregame_oak_intro_visual_progress_never_masks_a(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        atlas = SemanticAtlas()
        mem = MemoryV3()
        cyc = CycleEngine()

        st = dec.read_state()
        st.in_game = False
        st.ui_screen = "OAK_INTRO"
        st.dialogue = ""
        d0 = cyc.durable_progress_vector(st, atlas, mem)

        # Pressing A 5 times while screen visually advances must NEVER mask BTN:A
        for _ in range(5):
            cyc.record_step(st, st, "BTN:A", d0, d0, visual_changed=True)
        self.assertNotIn("BTN:A", cyc.get_masked_effects(st))

        # Pressing B twice with ZERO visual change on OAK_INTRO MUST mask BTN:B
        for _ in range(2):
            cyc.record_step(st, st, "BTN:B", d0, d0, visual_changed=False)
        self.assertIn("BTN:B", cyc.get_masked_effects(st))

    def test_single_effect_repeat_is_masked_without_instant_recovery(self) -> None:
        """Two identical nav steps (a slow multi-hop route) is not a loop; don't pivot yet."""
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        atlas = SemanticAtlas()
        mem = MemoryV3()
        cyc = CycleEngine()
        st = dec.read_state()
        d0 = cyc.durable_progress_vector(st, atlas, mem)

        cyc.record_step(st, st, "BTN:B", d0, d0)
        rep = cyc.record_step(st, st, "nav:Route2_ViridianForest_NorthEntrance", d0, d0)
        self.assertFalse(rep.cycle_detected)
        self.assertFalse(rep.needs_recovery)
        rep = cyc.record_step(st, st, "nav:Route2_ViridianForest_NorthEntrance", d0, d0)
        self.assertTrue(rep.cycle_detected)
        self.assertEqual(rep.cycle_len, 1)
        # The repeated effect is masked (so the loop can't repeat) but Recovery is left to the
        # 6-step budget instead of firing at 3 actions.
        self.assertIn("nav:Route2_ViridianForest_NorthEntrance", cyc.get_masked_effects(st))
        self.assertLess(cyc.stall_count, 3)
        self.assertFalse(rep.needs_recovery)


if __name__ == "__main__":
    unittest.main()
