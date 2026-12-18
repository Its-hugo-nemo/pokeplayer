"""V8 test: gatehouse interiors must not expose a phantom cave_1 wild patch."""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.config import V3Config
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import MapAtlas, SemanticAtlas, TileRecord
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class TestGatehouseWildPatch(unittest.TestCase):
    def _pois_for(self, name: str, mid: str):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))
        atlas = SemanticAtlas()
        ma = MapAtlas(map_id=mid, map_name=name, is_indoors=True, map_w=6, map_h=6)
        for y in range(6):
            for x in range(6):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
        atlas.maps[mid] = ma
        g, n = (int(v) for v in mid.split(":"))
        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD",
            map_group=g, map_num=n, map_name=name, is_indoors=True,
            x=2, y=2, map_w=6, map_h=6,
            visible_objects=[], visible_warps=[], visible_signs=[], viewport_tiles=[],
            dialogue="", field_locked=False,
        )
        return atlas.build_semantic_pois(st)

    def test_gatehouse_named_after_forest_offers_no_cave_patch(self) -> None:
        pois = self._pois_for("Route2_ViridianForest_SouthEntrance", "15:0")
        self.assertNotIn("cave_1", pois.wild_patches)

    def test_real_forest_dungeon_still_offers_cave_patch(self) -> None:
        pois = self._pois_for("ViridianForest", "1:0")
        self.assertIn("cave_1", pois.wild_patches)


if __name__ == "__main__":
    unittest.main()
