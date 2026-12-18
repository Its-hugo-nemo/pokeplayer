"""V8 pathfinding regressions: remembered NPCs are solid; long border walks are not clipped.

Live failure: in Viridian City the coffee old man stands at (21,6) in the north corridor.
A navigate_to_map hop planned from the WEST entry (outside the live viewport) walked a
straight line through his tile, stopped BLOCKED after 31 steps one tile short of him, never
reached the NORTH exit tile, recorded nothing, and the next plan re-ran the same path
(loop over steps 88-129). Separately a border exit 37+ tiles away was clipped by the old
36-step macro cap, so the crossing returned "(ARRIVED)" without ever leaving the map.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.config import V3Config
from src.contracts import ViewportTile
from src.ram_decoder import FairPlayRAMDecoder, VisibleObject
from src.semantic_atlas import BorderRecord, MapAtlas, SemanticAtlas, TileRecord, map_id_of
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class TestV8RememberedNPCPathing(unittest.TestCase):
    def _open_map(self, mid: str, name: str, w: int, h: int) -> MapAtlas:
        ma = MapAtlas(map_id=mid, map_name=name, is_indoors=False, map_w=w, map_h=h)
        for y in range(h):
            for x in range(w):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
        return ma

    def test_remembered_npc_tile_is_solid_for_pathfinding(self) -> None:
        atlas = SemanticAtlas()
        ma = self._open_map("3:41", "Route22", 6, 3)
        atlas.maps["3:41"] = ma

        open_path = atlas.find_local_path(3, 41, (0, 1), (5, 1))
        self.assertIsNotNone(open_path)
        self.assertEqual(len(open_path), 5)

        ma.npcs["9"] = {"x": 2, "y": 1, "kind": "npc"}
        path = atlas.find_local_path(3, 41, (0, 1), (5, 1))
        self.assertIsNotNone(path)
        self.assertNotIn((2, 1), [s.target_xy for s in path])
        self.assertEqual(len(path), 7)
        reach = atlas.directed_reachable_tiles(3, 41, (0, 1))
        self.assertIn((5, 1), reach)

    def test_observe_prunes_stale_remembered_npc_inside_viewport(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))
        vts = [
            ViewportTile(x=xx, y=yy, walkable=True, elevation=0, behavior=0)
            for yy in range(4, 7) for xx in range(4, 7)
        ]
        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_group=3, map_num=41,
            map_name="Route22", is_indoors=False, map_w=48, map_h=24, x=5, y=5,
            viewport_tiles=vts,
            visible_objects=[VisibleObject(object_id=3, x=4, y=4, facing="DOWN", gfx_id=55, kind="npc")],
            visible_warps=[], visible_signs=[], dialogue="", field_locked=False,
        )
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        ma = atlas.maps[mid]
        ma.npcs["1"] = {"x": 6, "y": 6, "kind": "npc"}      # inside viewport, not present now
        ma.npcs["2"] = {"x": 30, "y": 20, "kind": "npc"}    # outside viewport, keep
        atlas.observe(st)
        self.assertNotIn("1", ma.npcs)
        self.assertEqual(ma.npcs["2"], {"x": 30, "y": 20, "kind": "npc"})
        self.assertEqual(ma.npcs["3"], {"x": 4, "y": 4, "kind": "npc"})

    def test_border_walk_longer_than_36_steps_crosses(self) -> None:
        from src.executor_v3 import ActionExecutorV3

        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec0 = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))

        meta = {
            "3:41": dict(name="Route22", g=3, n=41, w=48, h=24),
            "3:1": dict(name="ViridianCity", g=3, n=1, w=48, h=40),
            "3:20": dict(name="Route2", g=3, n=20, w=24, h=80),
        }
        atlas = SemanticAtlas()
        for mid, md in meta.items():
            atlas.maps[mid] = self._open_map(mid, md["name"], md["w"], md["h"])
        atlas.maps["3:41"].borders["EAST"] = BorderRecord(
            direction="EAST", seen_exit_tiles=[(47, 17)], dest_map_id="3:1",
            dest_map_name="ViridianCity", visits=1,
        )
        atlas.maps["3:1"].borders["NORTH"] = BorderRecord(
            direction="NORTH", seen_exit_tiles=[(21, 0)], dest_map_id="3:20",
            dest_map_name="Route2", visits=1,
        )

        base = replace(
            dec0.read_state(), in_game=True, ui_screen="OVERWORLD", map_group=3, map_num=41,
            map_name="Route22", is_indoors=False, map_w=48, map_h=24, x=0, y=17,
            visible_objects=[], visible_warps=[], visible_signs=[], viewport_tiles=[],
            dialogue="", field_locked=False,
        )

        class _Res:
            def __init__(self, state, reached, reason, steps):
                self.state, self.reached, self.reason, self.steps_completed = state, reached, reason, steps

        class _Decoder:
            def read_state(self):
                return drv.cur

        class _Driver:
            def __init__(self):
                self.cur = base
                self.transitions = 0
                self.decoder = _Decoder()

            def walk_step(self, step):
                mid = map_id_of(self.cur.map_group, self.cur.map_num)
                md = meta[mid]
                tx, ty = step.target_xy
                if 0 <= tx < md["w"] and 0 <= ty < md["h"]:
                    self.cur = replace(self.cur, x=tx, y=ty)
                    return _Res(self.cur, True, "ARRIVED", 1)
                # stepping off the map edge: only the recorded border exits transition
                if mid == "3:41" and (tx, ty) == (48, 17):
                    self.cur = replace(self.cur, map_group=3, map_num=1, map_name="ViridianCity",
                                       is_indoors=False, map_w=48, map_h=40, x=0, y=17)
                    self.transitions += 1
                    return _Res(self.cur, False, "MAP_CHANGED", 1)
                if mid == "3:1" and (tx, ty) == (21, -1):
                    self.cur = replace(self.cur, map_group=3, map_num=20, map_name="Route2",
                                       is_indoors=False, map_w=24, map_h=80, x=8, y=79)
                    self.transitions += 1
                    return _Res(self.cur, False, "MAP_CHANGED", 1)
                return _Res(self.cur, False, "BLOCKED", 0)

            def press_and_wait(self, *a, **k):
                return True, self.cur

            def wait_for_warp_settlement(self, *a, **k):
                return False, self.cur

            def wait_until(self, predicate, max_frames=60, poll_every_frames=1):
                return bool(predicate(self.cur)), self.cur

        drv = _Driver()
        ex = ActionExecutorV3(drv, atlas)
        try:
            out = ex._exec_navigate_to(base, "Route2", "sig", None)
        finally:
            ex.close()
        self.assertEqual(out.state.map_name, "Route2")
        self.assertEqual(drv.transitions, 2)
        self.assertIn("Arrived in Route2", out.summary)


if __name__ == "__main__":
    unittest.main()
