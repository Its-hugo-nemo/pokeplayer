"""Tests for V3 SemanticAtlas (non-walkable animated doors, ConditionalBlockers, wild patches)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import V3Config
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import SemanticAtlas, TileRecord, WarpRecord, map_id_of
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class TestSemanticAtlas(unittest.TestCase):
    def test_animated_door_reachable_without_leaking_behind_wall(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dec.read_state()
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        ma = atlas.maps[mid]

        dx, dy = st.x, st.y - 2
        for wx in range(0, 25):
            ma.tiles[f"{wx},{dy}"] = TileRecord(walkable=False, is_warp=(wx == dx))
        ma.tiles[f"{dx},{dy + 1}"] = TileRecord(walkable=True)
        ma.tiles[f"{dx},{dy - 1}"] = TileRecord(walkable=True)
        ma.warps[f"{dx},{dy}"] = WarpRecord(x=dx, y=dy)

        reach = atlas.directed_reachable_tiles(st.map_group, st.map_num, (st.x, st.y))
        self.assertIn((dx, dy), reach)
        self.assertNotIn((dx, dy - 1), reach)

        path = atlas.find_local_path(st.map_group, st.map_num, (st.x, st.y), (dx, dy))
        self.assertIsNotNone(path)
        self.assertEqual(path[-1].target_xy, (dx, dy))
        self.assertEqual(path[-1].direction, "UP")

    def test_conditional_blocker_seals_chokepoint_and_reopens_on_story_progress(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dec.read_state()
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        ma = atlas.maps[mid]

        bx, by = st.x, st.y - 1
        for wx in range(0, 25):
            ma.tiles[f"{wx},{by}"] = TileRecord(walkable=(wx == bx))
        ma.tiles[f"{bx},{by - 1}"] = TileRecord(walkable=True)

        # Initialize story sig, then seal chokepoint (bx, by)
        atlas.reconcile_story_progress("sig_v1")
        atlas.record_conditional_blocker(st.map_group, st.map_num, (bx, by), "npc_roadblock", "Private property!", "sig_v1")

        reach_sealed = atlas.directed_reachable_tiles(st.map_group, st.map_num, (st.x, st.y))
        self.assertNotIn((bx, by), reach_sealed)
        self.assertNotIn((bx, by - 1), reach_sealed)

        # Advance story_sig -> blocker auto-reopens!
        cleared = atlas.reconcile_story_progress("sig_v2_got_pokedex")
        self.assertEqual(cleared, 1)
        reach_open = atlas.directed_reachable_tiles(st.map_group, st.map_num, (st.x, st.y))
        self.assertIn((bx, by), reach_open)
        self.assertIn((bx, by - 1), reach_open)

        # Persistence roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "atlas.json"
            atlas.save(p)
            reloaded = SemanticAtlas(p)
            self.assertIn(mid, reloaded.maps)

    def test_find_adjacent_path_prefers_dist1_over_dist2_when_standing_at_dist2(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dec.read_state()
        atlas = SemanticAtlas()
        atlas.observe(st)

        # Target Pokeball at (st.x, st.y - 2) — player is currently at dist=2, dist=1 tile (st.x, st.y - 1) is walkable!
        res = atlas.find_adjacent_path(st.map_group, st.map_num, (st.x, st.y), (st.x, st.y - 2), allow_counter_dist2=True)
        self.assertIsNotNone(res)
        steps, face_dir = res
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0].target_xy, (st.x, st.y - 1))
        self.assertEqual(face_dir, "UP")

    def test_interact_poi_unconditionally_turns_10f_and_seals_field_locked_roadblock(self) -> None:
        import struct
        from src.charset import encode_gen3_string
        from src.emulator import KEY_BITS
        from src.executor_v3 import ActionExecutorV3
        from src.frame_driver import FrameDriver
        from src.ram_decoder import VisibleObject
        from src.symbols import SB1_POS_X, SB1_POS_Y

        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(real_time_1x=False)
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        drv = FrameDriver(emu, dec, cfg)
        atlas = SemanticAtlas()
        ex = ActionExecutorV3(drv, atlas)

        sb1 = struct.unpack("<I", emu.read_bytes(sym.addr("gSaveBlock1Ptr"), 4))[0]
        emu.write_bytes(sb1 + SB1_POS_X, struct.pack("<H", 7))
        emu.write_bytes(sb1 + SB1_POS_Y, struct.pack("<H", 7))
        st0 = dec.read_state()
        atlas.observe(st0)
        st0.visible_objects = [VisibleObject(object_id=3, x=7, y=10, facing="UP", gfx_id=55, kind="npc")]

        # Walking DOWN toward (7,8) triggers Oak's "Don't go away yet!" pushback to (7,7)
        stage = {"s": 0}

        def oak_pushback(e: FakeEmulator, mask: int) -> None:
            if (mask & KEY_BITS["DOWN"]) and stage["s"] == 0:
                stage["s"] = 1
                e.write_u8(sym.addr("sLockFieldControls"), 1)
                e.write_bytes(sym.addr("gStringVar4"), encode_gen3_string("OAK: Hey! Don't go away yet!", max_len=64))
            elif (mask & KEY_BITS["A"]) and stage["s"] == 1:
                stage["s"] = 2
                e.write_u8(sym.addr("sLockFieldControls"), 0)

        emu.on_key_press = oak_pushback
        out = ex._exec_interact_object(st0, 3, story_sig="sig1")
        self.assertIn("Don't go away yet!", out.dialogue_seen)
        self.assertFalse(out.made_progress)
        mid = map_id_of(st0.map_group, st0.map_num)
        self.assertIn("7,8", atlas.maps[mid].conditional_blockers)
        ex.close()
        drv.close()


if __name__ == "__main__":
    unittest.main()
