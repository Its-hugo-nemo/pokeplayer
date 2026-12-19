"""Integration tests for 1x FrameDriver and RAM-verified Menu Micro-FSMs."""

from __future__ import annotations

import struct
import unittest

from src.charset import encode_gen3_string
from src.emulator import KEY_BITS
from src.frame_driver import FrameDriver
from src.menu_fsms import (
    BagMenuFSM,
    BattleInputFSM,
    HealPartyFSM,
    MoveLearnFSM,
    NamingFSM,
    PCStorageFSM,
    PartyMenuFSM,
)
from src.ram_decoder import FairPlayRAMDecoder
from src.symbols import FLAG_SYS_POKEDEX_GET, SymbolRegistry
from src.semantic_atlas import PathStep
from tests.fake_emulator import FakeEmulator, build_test_rom_ref, pack_gen3_pokemon


class TestMenuFSMsAndFrameDriver(unittest.TestCase):
    def setUp(self) -> None:
        self.sym = SymbolRegistry()
        self.ref = build_test_rom_ref(self.sym)
        self.emu = FakeEmulator(self.sym)
        self.decoder = FairPlayRAMDecoder(self.emu, self.ref, self.sym)
        self.driver = FrameDriver(self.emu, self.decoder)

    def tearDown(self) -> None:
        self.driver.close()

    def test_party_lead_swap_computes_dynamic_hm_offset(self) -> None:
        # Slot 1: Squirtle; Slot 2: Wartortle knowing 2 field moves (Cut + Strength)
        m1 = pack_gen3_pokemon(7, 10, 30, 30, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0), pid=0x1111)
        m2 = pack_gen3_pokemon(8, 22, 60, 60, moves=(15, 70, 44, 55), pp=(30, 15, 25, 25), pid=0x2222)
        self.emu.set_party([m1, m2])
        self.emu.set_flag(FLAG_SYS_POKEDEX_GET, True)

        # Simulate the real FRLG field party menu flow:
        #   A on mon -> "Do what with this PKMN?" [0:SUMMARY, 1:CUT, 2:STRENGTH, 3:SWITCH]
        #   A on SWITCH -> "Move to where?" with cursor in gPartyMenu.slotId2
        #   A on target slot -> swap (slide) and back to the list.
        mode = {"stage": "OVERWORLD", "ctx_cursor": 0, "cut_triggered": False}
        var4 = self.sym.addr("gStringVar4")

        def set_dialogue(text):
            self.emu.write_bytes(var4, encode_gen3_string(text, max_len=160))

        def handler(e: FakeEmulator, mask: int) -> None:
            st = mode["stage"]
            if st == "OVERWORLD" and (mask & KEY_BITS["START"]):
                mode["stage"] = "START"
                e.write_u8(self.sym.addr("sLockFieldControls"), 1)
                e.write_u8(self.sym.addr("sStartMenuWindowId"), 0)
                e.write_u8(self.sym.addr("sStartMenuCursorPos"), 0)
            elif st == "START":
                cur = e.read_bytes(self.sym.addr("sStartMenuCursorPos"), 1)[0]
                if mask & KEY_BITS["DOWN"]:
                    e.write_u8(self.sym.addr("sStartMenuCursorPos"), cur + 1)
                elif mask & KEY_BITS["A"] and cur == 1:  # POKEMON row (after POKEDEX)
                    mode["stage"] = "PARTY"
                    e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_UpdatePartyMenu"))
                    e.write_u8(self.sym.addr("gPartyMenu") + 9, 0)
                    e.write_u8(self.sym.addr("gPartyMenu") + 10, 0)
                    set_dialogue("")
                elif mask & KEY_BITS["B"]:
                    mode["stage"] = "OVERWORLD"
                    e.write_u8(self.sym.addr("sLockFieldControls"), 0)
                    e.write_u8(self.sym.addr("sStartMenuWindowId"), 0xFF)
            elif st == "PARTY":
                cur = struct.unpack("<b", e.read_bytes(self.sym.addr("gPartyMenu") + 9, 1))[0]
                if mask & KEY_BITS["DOWN"]:
                    e.write_u8(self.sym.addr("gPartyMenu") + 9, min(1, cur + 1))
                elif mask & KEY_BITS["UP"]:
                    e.write_u8(self.sym.addr("gPartyMenu") + 9, max(0, cur - 1))
                elif mask & KEY_BITS["A"]:
                    mode["stage"] = "PARTY_CTX"
                    mode["ctx_cursor"] = 0
                    set_dialogue("Do what with this PKMN?")
                elif mask & KEY_BITS["B"]:
                    mode["stage"] = "START"
                    e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_Overworld"))
                    set_dialogue("")
            elif st == "PARTY_CTX":
                if mask & KEY_BITS["DOWN"]:
                    mode["ctx_cursor"] += 1
                elif mask & KEY_BITS["A"]:
                    if mode["ctx_cursor"] in (1, 2):
                        mode["cut_triggered"] = True  # BUG if HM triggered!
                        mode["stage"] = "PARTY"
                        set_dialogue("")
                    elif mode["ctx_cursor"] == 3:     # SWITCH = 1 + 2 field moves
                        mode["stage"] = "MOVE_TO_WHERE"
                        e.write_u8(self.sym.addr("gPartyMenu") + 10, 1)  # slotId2 = source
                        set_dialogue("Move to where?")
            elif st == "MOVE_TO_WHERE":
                cur2 = struct.unpack("<b", e.read_bytes(self.sym.addr("gPartyMenu") + 10, 1))[0]
                if mask & KEY_BITS["DOWN"]:
                    e.write_u8(self.sym.addr("gPartyMenu") + 10, min(1, cur2 + 1))
                elif mask & KEY_BITS["UP"]:
                    e.write_u8(self.sym.addr("gPartyMenu") + 10, max(0, cur2 - 1))
                elif mask & KEY_BITS["A"] and cur2 == 0:
                    e.set_party([m2, m1])
                    e.write_u8(self.sym.addr("gPartyMenu") + 9, 0)
                    mode["stage"] = "PARTY"
                    set_dialogue("")

        self.emu.on_key_press = handler
        fsm = PartyMenuFSM(self.driver)
        res = fsm.swap_party_lead(2)
        self.assertTrue(res.ok, res.detail)
        self.assertFalse(mode["cut_triggered"], "HM field move must never be accidentally triggered!")
        self.assertEqual(res.state.party[0].species, "Wartortle")

    def test_bag_persistent_cursor_and_evolution_stone_never_presses_b(self) -> None:
        eevee = pack_gen3_pokemon(133, 25, 65, 65, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0))
        self.emu.set_party([eevee])
        self.emu.set_bag_pocket(0, [(13, 3), (22, 2), (94, 1)])  # Potion, Super Potion, Thunderstone (idx 2)
        # Bag already open on pocket 0 with persistent cursor at idx 0 (BagStruct: +6 pocket u16, +8 itemsAbove[3] u16, +14 cursorPos[3] u16)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_BagMenuRun"))
        self.emu.write_u16(self.sym.addr("gBagMenuState") + 6, 0)
        self.emu.write_u16(self.sym.addr("gBagMenuState") + 8, 0)
        self.emu.write_u16(self.sym.addr("gBagMenuState") + 14, 0)

        stage = {"s": "BAG", "a_count": 0}

        def handler(e: FakeEmulator, mask: int) -> None:
            if stage["s"] == "BAG":
                cur = struct.unpack("<H", e.read_bytes(self.sym.addr("gBagMenuState") + 14, 2))[0]
                if mask & KEY_BITS["DOWN"]:
                    e.write_u16(self.sym.addr("gBagMenuState") + 14, cur + 1)
                elif mask & KEY_BITS["UP"]:
                    e.write_u16(self.sym.addr("gBagMenuState") + 14, max(0, cur - 1))
                elif mask & KEY_BITS["A"]:
                    stage["a_count"] += 1
                    if stage["a_count"] == 2 and cur == 2:  # USE Thunderstone -> PARTY_MENU
                        stage["s"] = "PARTY"
                        e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_PartyMenuUseItem"))
                        e.write_u8(self.sym.addr("gPartyMenu") + 9, 0)
            elif stage["s"] == "PARTY" and (mask & KEY_BITS["A"]):
                stage["s"] = "EVOLUTION"
                e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_BeginEvolutionScene"))

        self.emu.on_key_press = handler
        fsm = BagMenuFSM(self.driver)
        res = fsm.use_item("items", 94, target_slot=1)
        self.assertTrue(res.ok)
        self.assertEqual(res.status, "EVOLUTION_STARTED")
        # Strictly ZERO B presses sent after Evolution started!
        b_presses = [keys for keys in self.emu.pressed_history if "B" in keys]
        self.assertEqual(b_presses, [], "Evolution Stone must never trigger B presses!")

    def test_heal_fsm_waits_for_0_pp_and_overlaps_async_task(self) -> None:
        # Full HP (60/60) & status OK, but Bubble has 0/30 PP!
        mon_0pp = pack_gen3_pokemon(8, 22, 60, 60, moves=(145, 0, 0, 0), pp=(0, 0, 0, 0))
        mon_full = pack_gen3_pokemon(8, 22, 60, 60, moves=(145, 0, 0, 0), pp=(30, 0, 0, 0))
        self.emu.set_party([mon_0pp])

        heal_ticks = {"started": False, "frames": 0}

        def on_key(e: FakeEmulator, mask: int) -> None:
            if (mask & KEY_BITS["A"]) and not heal_ticks["started"]:
                heal_ticks["started"] = True
                e.write_u8(self.sym.addr("sLockFieldControls"), 1)

        def on_frame(e: FakeEmulator) -> None:
            if heal_ticks["started"]:
                heal_ticks["frames"] += 1
                if heal_ticks["frames"] == 40:
                    e.set_party([mon_full])
                    e.write_u8(self.sym.addr("sLockFieldControls"), 0)

        self.emu.on_key_press = on_key
        self.emu.on_frame = on_frame

        fsm = HealPartyFSM(self.driver)
        res, fut = fsm.heal_facing_healer(post_heal_overlap=lambda: "next_plan_ready")
        self.assertTrue(res.ok, res.detail)
        self.assertTrue(res.state.party[0].all_pp_full)
        self.assertEqual(res.state.party[0].pp[0], 30)
        self.assertIsNotNone(fut)
        self.assertEqual(fut.result(timeout=2.0), "next_plan_ready")

    def test_heal_fsm_detects_non_healer_npc(self) -> None:
        # Injured party; talking to a hint NPC locks the field, prints a line and unlocks
        # without healing -> must report NOT_HEALER so the caller can try another NPC.
        hurt = pack_gen3_pokemon(7, 10, 11, 30, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0))
        self.emu.set_party([hurt])
        talk = {"started": False, "frames": 0}

        def on_key(e: FakeEmulator, mask: int) -> None:
            if (mask & KEY_BITS["A"]) and not talk["started"]:
                talk["started"] = True
                e.write_u8(self.sym.addr("sLockFieldControls"), 1)

        def on_frame(e: FakeEmulator) -> None:
            if talk["started"]:
                talk["frames"] += 1
                if talk["frames"] == 30:
                    e.write_u8(self.sym.addr("sLockFieldControls"), 0)

        self.emu.on_key_press = on_key
        self.emu.on_frame = on_frame

        fsm = HealPartyFSM(self.driver)
        res, _fut = fsm.heal_facing_healer()
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "NOT_HEALER")

    def test_heal_fsm_reports_no_talk_without_field_lock(self) -> None:
        hurt = pack_gen3_pokemon(7, 10, 11, 30, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0))
        self.emu.set_party([hurt])
        fsm = HealPartyFSM(self.driver)
        res, fut = fsm.heal_facing_healer()
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "NO_TALK")
        self.assertIsNone(fut)

    def test_ledge_jump_sends_single_press_and_lands_2_tiles(self) -> None:
        self.emu.set_pos(3, 22, 5, 2)
        jump = {"active": False, "frames": 0}

        def on_key(e: FakeEmulator, mask: int) -> None:
            if mask & KEY_BITS["DOWN"]:
                jump["active"] = True

        def on_frame(e: FakeEmulator) -> None:
            if jump["active"]:
                jump["frames"] += 1
                if jump["frames"] == 28:  # Lands 2 tiles south at (5, 4) after ~28 frames
                    e.set_pos(3, 22, 5, 4)

        self.emu.on_key_press = on_key
        self.emu.on_frame = on_frame

        res = self.driver.walk_step(PathStep(direction="DOWN", target_xy=(5, 4), is_ledge=True))
        self.assertTrue(res.reached)
        self.assertEqual(res.reason, "ARRIVED")
        self.assertEqual((res.state.x, res.state.y), (5, 4))
        self.assertEqual(len(self.emu.pressed_history), 1, "Ledge jump must send exactly ONE directional press!")

    def test_battle_input_safari_move_learn_and_naming_grid(self) -> None:
        # NamingScreenData.currentPage: 1=UPPER, 2=LOWER, 0=SYMBOLS (FRLG keyboard)
        self.assertEqual(NamingFSM.locate_char("."), (1, 0, 7))  # real grid: ABCDEF<space>. -> col 7
        self.assertEqual(NamingFSM.locate_char("A"), (1, 0, 0))
        self.assertEqual(NamingFSM.locate_char("a"), (2, 0, 0))
        self.assertEqual(NamingFSM.locate_char("7"), (0, 1, 2))

        # Verify MoveLearnFSM replaces slot 3 cleanly
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_ShowPokemonSummaryScreen"))
        ml_state = {"downs": 0, "a": 0}

        def ml_key(e: FakeEmulator, mask: int) -> None:
            if mask & KEY_BITS["DOWN"]:
                ml_state["downs"] += 1
            elif mask & KEY_BITS["A"]:
                ml_state["a"] += 1
                if ml_state["a"] == 2 and ml_state["downs"] == 2:
                    e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))

        self.emu.on_key_press = ml_key
        ml_res = MoveLearnFSM(self.driver).decide("replace", replace_slot=3)
        self.assertTrue(ml_res.ok)
        self.assertEqual(ml_state["downs"], 2)

        # Verify BattleInputFSM Safari cursor steering [0=BALL, 1=BAIT, 2=ROCK, 3=RUN]
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattlerControllerFuncs"), self.sym.addr("HandleInputChooseAction"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x80)  # SAFARI
        self.emu.write_u8(self.sym.addr("gActionSelectionCursor"), 0)

        def saf_key(e: FakeEmulator, mask: int) -> None:
            cur = e.read_bytes(self.sym.addr("gActionSelectionCursor"), 1)[0]
            if mask & KEY_BITS["DOWN"]:
                e.write_u8(self.sym.addr("gActionSelectionCursor"), cur | 2)
            elif mask & KEY_BITS["RIGHT"]:
                e.write_u8(self.sym.addr("gActionSelectionCursor"), cur | 1)
            elif mask & KEY_BITS["A"] and cur == 2:  # ROCK
                e.write_u32(self.sym.addr("gBattlerControllerFuncs"), 0)

        self.emu.on_key_press = saf_key
        saf_res = BattleInputFSM(self.driver).execute_safari("rock")
        self.assertTrue(saf_res.ok)

        # Verify PCStorageFSM Box 5 switch: FRLG default button mode is HELP
        # (L/R are Help), so boxes scroll via LEFT/RIGHT with the cursor on the
        # BOX TITLE: UP enters the title, RIGHT advances the box, DOWN returns.
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x00)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_PokeStorage"))
        self.emu.set_current_box(1)
        m1 = pack_gen3_pokemon(7, 10, 30, 30)
        self.emu.set_party([m1])
        bmon = pack_gen3_pokemon(25, 1, 1, 1, exp=8000, is_box=True)
        self.emu.set_box_pokemon(5, 2, bmon)
        # RAM cursor mirror: sCursorArea (0=IN_BOX, 2=BOX_TITLE) & sCursorPosition.
        CA = self.sym.addr("sCursorArea")
        CP = self.sym.addr("sCursorPosition")
        self.emu.write_u8(CA, 0)
        self.emu.write_u8(CP, 0)
        pc_state = {"a": 0, "item": 0}

        def pc_key(e: FakeEmulator, mask: int) -> None:
            cur_b = struct.unpack("<I", e.read_bytes(e.PC_ADDR, 4))[0]
            area = e.read_bytes(CA, 1)[0]
            pos = e.read_bytes(CP, 1)[0]
            if mask & KEY_BITS["UP"]:
                if area == 0:
                    if pos >= 6:
                        e.write_u8(CP, pos - 6)
                    else:  # into the BOX TITLE cursor
                        e.write_u8(CA, 2)
                        e.write_u8(CP, 0)
            elif mask & KEY_BITS["DOWN"]:
                if area == 2:  # BOX TITLE -> grid at index 2
                    e.write_u8(CA, 0)
                    e.write_u8(CP, 2)
                elif area == 0 and pos + 6 < 30:
                    e.write_u8(CP, pos + 6)
            elif area == 2 and (mask & KEY_BITS["RIGHT"]):
                if cur_b < 13:
                    e.write_u32(e.PC_ADDR, cur_b + 1)
            elif area == 2 and (mask & KEY_BITS["LEFT"]):
                if cur_b > 0:
                    e.write_u32(e.PC_ADDR, cur_b - 1)
            elif area == 0 and (mask & KEY_BITS["LEFT"]):
                if pos % 6 != 0:
                    e.write_u8(CP, pos - 1)
            elif area == 0 and (mask & KEY_BITS["RIGHT"]):
                if pos % 6 != 5:
                    e.write_u8(CP, pos + 1)
            elif mask & KEY_BITS["A"]:
                pc_state["a"] += 1
                if pc_state["item"] == 0:
                    pc_state["item"] = 1  # opened the box-mon action menu
                elif pc_state["item"] == 1:
                    pc_state["item"] = 2  # picked WITHDRAW (item 0)
                    if cur_b == 4 and area == 0 and pos == 1:  # Box 5 slot 2 -> idx 1
                        e.set_party([m1, pack_gen3_pokemon(25, 20, 50, 50)])

        self.emu.on_key_press = pc_key
        pc_res = PCStorageFSM(self.driver).withdraw(box=5, box_slot=2)
        self.assertTrue(pc_res.ok)
        self.assertEqual(len(pc_res.state.party), 2)


    def test_battle_switch_waits_out_party_menu_open_transition_blip(self) -> None:
        """Opening the battle party menu decodes as BATTLE_TEXT for ~20 frames first.

        settle_screen used to accept that blip as final, fail the switch mid-open, and the
        next blind A opened the SHIFT submenu inside the party menu — switch loop forever.
        """
        s = self.sym
        self.emu.set_party([pack_gen3_pokemon(7, 10, 30, 30), pack_gen3_pokemon(16, 8, 24, 24)])
        self.emu.write_u8(s.addr("gMain") + 0x439, 0x02)  # in battle
        self.emu.write_u32(s.addr("gMain") + 0x04, s.addr("BattleMainCB2"))
        self.emu.write_u32(s.addr("gBattlerControllerFuncs"), s.addr("HandleInputChooseAction"))
        self.emu.write_u32(s.addr("gBattleTypeFlags"), 0)
        self.emu.write_u8(s.addr("gActionSelectionCursor"), 0)
        self.emu.write_u8(s.addr("gPartyMenu") + 9, 0)
        mode = {"s": "ACTION", "blip": 0, "party_a": 0}

        def on_frame(e: FakeEmulator) -> None:
            if mode["s"] == "OPENING":
                mode["blip"] += 1
                if mode["blip"] == 20:
                    e.write_u32(s.addr("gMain") + 0x04, s.addr("CB2_InitPartyMenu"))
                elif mode["blip"] == 45:
                    e.write_u32(s.addr("gMain") + 0x04, s.addr("CB2_UpdatePartyMenu"))
                    mode["s"] = "PARTY"

        def on_key(e: FakeEmulator, mask: int) -> None:
            if mode["s"] == "ACTION":
                if mask & KEY_BITS["DOWN"]:
                    e.write_u8(s.addr("gActionSelectionCursor"), 2)  # FIGHT -> POKEMON
                elif mask & KEY_BITS["A"]:
                    cur = e.read_bytes(s.addr("gActionSelectionCursor"), 1)[0]
                    if cur == 2:
                        mode["s"] = "OPENING"
                        mode["blip"] = 0
                        # callback2 stays BattleMainCB2 during the open transition
                        e.write_u32(s.addr("gBattlerControllerFuncs"), 0)
            elif mode["s"] == "PARTY":
                cur = struct.unpack("<b", e.read_bytes(s.addr("gPartyMenu") + 9, 1))[0]
                if mask & KEY_BITS["DOWN"]:
                    e.write_u8(s.addr("gPartyMenu") + 9, (cur + 1) % 2)
                elif mask & KEY_BITS["A"]:
                    mode["party_a"] += 1
                    if mode["party_a"] == 2:  # confirm SHIFT
                        e.write_u16(s.addr("gBattlerPartyIndexes"), 1)
                        e.write_u32(s.addr("gMain") + 0x04, s.addr("BattleMainCB2"))
                        e.write_u32(s.addr("gBattlerControllerFuncs"), 0)

        self.emu.on_frame = on_frame
        self.emu.on_key_press = on_key
        res = BattleInputFSM(self.driver).execute_switch(2)
        self.assertTrue(res.ok, res.detail)
        self.assertIn("Switch to slot 2", res.detail)
        self.assertEqual(res.state.battle.active_own_slots[0], 2)

    def test_move_learn_waits_out_screen_slide_before_failing(self) -> None:
        """The forget-move screen can read SUMMARY/BATTLE_TEXT for a few frames while sliding in.

        Bailing with FAILED there left the prompt open and the next blind A press overwrote
        slot 1 instead of the slot the tactician asked for.
        """
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_Overworld"))
        start = self.emu.frame
        slid = {"done": False}

        def slide_in(e: FakeEmulator) -> None:
            if not slid["done"] and e.frame >= start + 10:
                slid["done"] = True
                e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_ShowSummaryScreenToForgetMove"))

        self.emu.on_frame = slide_in
        self.assertNotEqual(self.decoder.read_state().ui_screen, "MOVE_LEARN")
        ml_state = {"downs": 0, "a": 0}

        def ml_key(e: FakeEmulator, mask: int) -> None:
            if mask & KEY_BITS["DOWN"]:
                ml_state["downs"] += 1
            elif mask & KEY_BITS["A"]:
                ml_state["a"] += 1
                if ml_state["a"] == 2 and ml_state["downs"] == 2:
                    e.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))

        self.emu.on_key_press = ml_key
        ml_res = MoveLearnFSM(self.driver).decide("replace", replace_slot=3)
        self.assertTrue(ml_res.ok, ml_res.detail)
        self.assertEqual(ml_state["downs"], 2)


if __name__ == "__main__":
    unittest.main()
