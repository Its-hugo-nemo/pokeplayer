"""Tests enforcing strict Fair-Play enemy boundaries, 15x10 Fog-of-War, and full own RAM decoding."""

from __future__ import annotations

import struct
import unittest

from src.charset import encode_gen3_string
from src.ram_decoder import FairPlayRAMDecoder, VisibleEnemyBattler
from src.symbols import (
    FLAG_BADGE01_GET,
    FLAG_SYS_POKEDEX_GET,
    FLAG_SYS_USE_STRENGTH,
    FLAG_WORLD_MAP_PALLET_TOWN,
    SymbolRegistry,
)
from tests.fake_emulator import (
    FakeEmulator,
    build_test_rom_ref,
    pack_battle_mon,
    pack_gen3_pokemon,
)


class TestFairPlayRAMDecoder(unittest.TestCase):
    def setUp(self) -> None:
        self.sym = SymbolRegistry()
        self.ref = build_test_rom_ref(self.sym)
        self.emu = FakeEmulator(self.sym)
        self.decoder = FairPlayRAMDecoder(self.emu, self.ref, self.sym)

    def test_fair_play_never_leaks_enemy_bench_or_raw_stats(self) -> None:
        # Player has Wartortle
        own = pack_gen3_pokemon(8, 22, 60, 65, moves=(44, 55, 145, 33), pp=(25, 25, 20, 35), stats=(45, 50, 42, 48, 52))
        self.emu.set_party([own])

        # Enemy Trainer has 3 Pokemon: active Starmie (50% HP, PAR), hidden Pikachu (healthy), hidden Zubat (fainted)
        e0 = pack_gen3_pokemon(121, 21, 30, 60, moves=(55, 44, 0, 0), pp=(20, 20, 0, 0), status=0x40, pid=1001)
        e1 = pack_gen3_pokemon(25, 24, 55, 55, moves=(84, 0, 0, 0), pp=(30, 0, 0, 0), status=0, pid=1002)
        e2 = pack_gen3_pokemon(41, 19, 0, 48, moves=(44, 0, 0, 0), pp=(25, 0, 0, 0), status=0, pid=1003)
        self.emu.set_enemy_party([e0, e1, e2])

        # Enter Trainer battle
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattlerControllerFuncs"), self.sym.addr("HandleInputChooseAction"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x08)  # TRAINER
        self.emu.write_bytes(self.sym.addr("gBattlerPartyIndexes"), struct.pack("<4H", 0, 0, 0, 0))
        self.emu.write_bytes(self.sym.addr("gBattleMons"), pack_battle_mon(8, 22, 60, 65, stat_stages={"atk": 1}))
        self.emu.write_bytes(
            self.sym.addr("gBattleMons") + 88,
            pack_battle_mon(121, 21, 30, 60, status1=0x40, status2=0x03, stat_stages={"spe": -1}),
        )

        st = self.decoder.read_state()
        self.assertTrue(st.in_battle)
        self.assertEqual(st.ui_screen, "BATTLE_ACTION")
        self.assertEqual(st.battle.battle_type, "TRAINER")

        # HUD Poké Ball counts only (no bench species leaked)
        self.assertEqual(st.battle.enemy_hud.total_balls, 3)
        self.assertEqual(st.battle.enemy_hud.healthy_balls, 1)
        self.assertEqual(st.battle.enemy_hud.status_balls, 1)
        self.assertEqual(st.battle.enemy_hud.fainted_balls, 1)

        # Only 1 visible active enemy; physically lacks raw HP, moves, stats, IVs
        self.assertEqual(len(st.battle.visible_enemies), 1)
        ve = st.battle.visible_enemies[0]
        self.assertIsInstance(ve, VisibleEnemyBattler)
        self.assertEqual(ve.species, "Starmie")
        self.assertEqual(ve.level, 21)
        self.assertEqual(ve.hp_pct, 50)
        self.assertEqual(ve.status_code, "PAR")
        self.assertEqual(ve.visible_stat_stages, {"spe": -1})
        self.assertIn("CONFUSED", ve.visible_volatiles)
        for forbidden in ("hp", "max_hp", "atk", "defn", "spe", "spa", "spd", "moves", "pp", "ability_id", "held_item_id"):
            self.assertFalse(hasattr(ve, forbidden), f"Fair-play leak: VisibleEnemyBattler must not have '{forbidden}'")

        # Own live battler DOES have exact stats & stages (visible to player)
        self.assertEqual(st.battle.own_battlers[0].hp, 60)
        self.assertEqual(st.battle.own_battlers[0].stat_stages["atk"], 1)

    def test_battle_intro_stale_gBattleMons_does_not_decode_enemy_as_fainted(self) -> None:
        """New battle intro: gBattleMons still holds the previous battle's fainted enemy."""
        own = pack_gen3_pokemon(8, 22, 60, 65, moves=(44, 55, 145, 33), pp=(25, 25, 20, 35))
        self.emu.set_party([own])
        # New wild Pidgey L5 19/19 already written to the enemy party.
        self.emu.set_enemy_party([pack_gen3_pokemon(16, 5, 19, 19, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0), pid=1001)])
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x00)  # WILD
        self.emu.write_bytes(self.sym.addr("gBattlerPartyIndexes"), struct.pack("<4H", 0, 0, 0, 0))
        # Stale gBattleMons[1] from the previous battle: Zubat L4 at 0 HP.
        self.emu.write_bytes(self.sym.addr("gBattleMons"), pack_battle_mon(8, 22, 60, 65))
        self.emu.write_bytes(self.sym.addr("gBattleMons") + 88, pack_battle_mon(41, 4, 0, 17))

        st = self.decoder.read_state()
        self.assertEqual(len(st.battle.visible_enemies), 1)
        ve = st.battle.visible_enemies[0]
        self.assertEqual(ve.species, "Pidgey")
        self.assertEqual(ve.level, 5)
        self.assertEqual(ve.hp_pct, 100)
        self.assertEqual(st.battle.enemy_hud.healthy_balls, 1)
        self.assertEqual(st.battle.enemy_hud.fainted_balls, 0)

    def test_mid_battle_enemy_hp_follows_live_party_record(self) -> None:
        own = pack_gen3_pokemon(8, 22, 60, 65, moves=(44, 55, 145, 33), pp=(25, 25, 20, 35))
        self.emu.set_party([own])
        self.emu.set_enemy_party([pack_gen3_pokemon(16, 5, 5, 19, moves=(33, 0, 0, 0), pp=(35, 0, 0, 0), pid=1001)])
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x00)
        self.emu.write_bytes(self.sym.addr("gBattlerPartyIndexes"), struct.pack("<4H", 0, 0, 0, 0))
        self.emu.write_bytes(self.sym.addr("gBattleMons"), pack_battle_mon(8, 22, 60, 65))
        self.emu.write_bytes(self.sym.addr("gBattleMons") + 88, pack_battle_mon(16, 5, 5, 19))
        st = self.decoder.read_state()
        self.assertEqual(st.battle.visible_enemies[0].hp_pct, 26)

    def test_transformed_enemy_keeps_battle_species(self) -> None:
        own = pack_gen3_pokemon(8, 22, 60, 65, moves=(44, 55, 145, 33), pp=(25, 25, 20, 35))
        self.emu.set_party([own])
        # Ditto (Reacted into Starmie copy: gBattleMons species changed, same level/HP).
        self.emu.set_enemy_party([pack_gen3_pokemon(41, 21, 60, 60, pid=1001)])
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x00)
        self.emu.write_bytes(self.sym.addr("gBattlerPartyIndexes"), struct.pack("<4H", 0, 0, 0, 0))
        self.emu.write_bytes(self.sym.addr("gBattleMons"), pack_battle_mon(8, 22, 60, 65))
        self.emu.write_bytes(self.sym.addr("gBattleMons") + 88, pack_battle_mon(121, 21, 60, 60))
        st = self.decoder.read_state()
        self.assertEqual(st.battle.visible_enemies[0].species, "Starmie")

    def test_strict_15x10_fog_of_war_viewport_filtering(self) -> None:
        self.emu.setup_vmap(30, 30)
        self.emu.set_pos(3, 3, 15, 15)
        # Object 1 inside viewport (17, 16); Object 2 outside viewport (28, 28)
        self.emu.set_object(1, 17, 16, gfx_id=92)  # item_ball
        self.emu.set_object(2, 28, 28, gfx_id=95)  # cut_tree far off-screen

        st = self.decoder.read_state()
        # Viewport tiles must all lie within [15-7..15+7] x [15-4..15+5] = [8..22] x [11..20]
        self.assertEqual(len(st.viewport_tiles), 15 * 10)
        for vt in st.viewport_tiles:
            self.assertTrue(8 <= vt.x <= 22)
            self.assertTrue(11 <= vt.y <= 20)

        # Only object 1 is exposed; off-screen object 2 is strictly hidden
        self.assertEqual([o.object_id for o in st.visible_objects], [1])
        self.assertEqual(st.visible_objects[0].kind, "item_ball")

    def test_full_own_ram_5_pockets_14_boxes_flags_vars_and_pp_ups(self) -> None:
        # Set badges, Pokedex, Strength, Fly unlock, high var (0x40A0 — truncated in v1!)
        self.emu.set_flag(FLAG_BADGE01_GET + 0, True)
        self.emu.set_flag(FLAG_BADGE01_GET + 1, True)
        self.emu.set_flag(FLAG_SYS_POKEDEX_GET, True)
        self.emu.set_flag(FLAG_SYS_USE_STRENGTH, True)
        self.emu.set_flag(FLAG_WORLD_MAP_PALLET_TOWN + 3, True)  # CeruleanCity
        self.emu.set_var(0x40A0, 0x1234)

        # Own Pokemon with 2 PP Ups on Move 1 (Bite base 25 -> 25*(5+2)//5 = 35 max PP)
        mon = pack_gen3_pokemon(8, 20, 55, 60, moves=(44, 55, 0, 0), pp=(20, 25, 0, 0), pp_bonuses=0x02)
        self.emu.set_party([mon])

        # All 5 bag pockets including qty > 99 (120 Potions!) and TM Case + Berry Pouch
        self.emu.set_bag_pocket(0, [(13, 120)])   # Potion x120
        self.emu.set_bag_pocket(1, [(350, 1), (364, 1)])  # Poke Flute, TM Case
        self.emu.set_bag_pocket(2, [(3, 10)])     # Great Ball x10
        self.emu.set_bag_pocket(3, [(339, 1)])    # HM01
        self.emu.set_bag_pocket(4, [(133, 5)])    # Oran Berry x5

        # Put a Pokemon in PC Box 11 Slot 14 (v1 only read Box 1!)
        box_mon = pack_gen3_pokemon(25, 1, 1, 1, exp=15625, moves=(84, 0, 0, 0), is_box=True, pid=0x9999)
        self.emu.set_current_box(11)
        self.emu.set_box_pokemon(11, 14, box_mon)

        st = self.decoder.read_state(read_all_pc_boxes=True)
        self.assertEqual(st.progression.badges, ["Boulder", "Cascade"])
        self.assertTrue(st.progression.has_pokedex)
        self.assertTrue(st.progression.strength_active)
        self.assertIn("CeruleanCity", st.progression.fly_towns_unlocked)
        self.assertEqual(st.progression.var(0x40A0), 0x1234)
        self.assertEqual(st.party[0].max_pp[0], 35)
        self.assertEqual(st.bag.item_qty(13), 120)
        self.assertEqual(st.bag.tm_case[0].name, "Hm01")
        self.assertEqual(st.bag.berry_pouch[0].name, "Oran Berry")
        self.assertEqual(st.current_pc_box, 11)
        self.assertIn(11, st.pc_boxes)
        self.assertEqual(st.pc_boxes[11][0].species, "Pikachu")
        self.assertEqual(st.pc_boxes[11][0].level, 25)  # Medium Fast: 25^3 = 15625

    def test_move_learn_summary_screen_classification(self) -> None:
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("CB2_ShowPokemonSummaryScreen"))
        self.emu.write_bytes(
            self.sym.addr("gDisplayedStringBattle"),
            encode_gen3_string("Delete an older move to learn Bite?"),
        )
        st = self.decoder.read_state()
        self.assertEqual(st.ui_screen, "MOVE_LEARN")


    def test_action_menu_after_dma3_transient_is_battle_action(self) -> None:
        """HandleChooseActionAfterDma3 is the action menu finishing its DMA copy: never BATTLE_TEXT."""
        own = pack_gen3_pokemon(8, 22, 60, 65, moves=(44, 55, 145, 33), pp=(25, 25, 20, 35))
        self.emu.set_party([own])
        self.emu.set_enemy_party([pack_gen3_pokemon(13, 4, 15, 15, moves=(40, 0, 0, 0), pp=(35, 0, 0, 0))])
        self.emu.write_u8(self.sym.addr("gMain") + 0x439, 0x02)
        self.emu.write_u32(self.sym.addr("gMain") + 0x04, self.sym.addr("BattleMainCB2"))
        self.emu.write_u32(self.sym.addr("gBattlerControllerFuncs"), self.sym.addr("HandleChooseActionAfterDma3"))
        self.emu.write_u32(self.sym.addr("gBattleTypeFlags"), 0x00)
        self.emu.write_bytes(self.sym.addr("gBattlerPartyIndexes"), struct.pack("<4H", 0, 0, 0, 0))
        st = self.decoder.read_state()
        self.assertTrue(st.in_battle)
        self.assertEqual(st.ui_screen, "BATTLE_ACTION")


if __name__ == "__main__":
    unittest.main()

