"""V8 regression tests: one-step anti-backtrack guard on map arrival.

Live failure (post-restart steps 7-12): the executor ping-ponged ViridianForest <->
Route2 (and earlier ViridianForest <-> SouthEntrance), picking the map it had just come
from as its next navigate_to_map target. _with_arrival_guard masks the previous map's
navigate target and any door that leads back to it for the first step after arriving.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.semantic_atlas import DoorPOI, SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _Router:
    pass


class TestArrivalGuard(unittest.TestCase):
    def _engine_and_state(self, td: str, map_name: str):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=_Router())  # type: ignore[arg-type]
        st = engine.decoder.read_state()
        st.in_game = True
        st.battle = None
        st.field_locked = False
        st.ui_screen = "OVERWORLD"
        st.map_name = map_name
        st.map_group = 1
        st.map_num = 0
        return engine, st

    @staticmethod
    def _pois() -> SemanticPOISet:
        pois = SemanticPOISet(map_id="1:0", map_name="ViridianForest")
        pois.doors["door_1"] = DoorPOI(poi_id="door_1", x=5, y=1, steps=4, visits=3, dest="Route2", status="HAS_UNEXPLORED", edge_key="warp:5,1")
        pois.doors["door_2"] = DoorPOI(poi_id="door_2", x=29, y=62, steps=8, visits=3, dest="Route2_ViridianForest_SouthEntrance", status="HAS_UNEXPLORED", edge_key="warp:29,62")
        pois.borders["SOUTH"] = {"direction": "SOUTH", "steps": 12, "visits": 2, "dest": "Route2", "status": "HAS_UNEXPLORED"}
        pois.borders["NORTH"] = {"direction": "NORTH", "steps": 20, "visits": 0, "dest": "PewterCity", "status": "UNVISITED"}
        return pois

    def test_masks_nav_and_door_back_to_previous_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine, st = self._engine_and_state(td, "ViridianForest")
            engine._came_from_map = "Route2"
            masked = engine._with_arrival_guard(st, self._pois(), {"frontier:1:0:sector_1_1"})
            self.assertIn("nav:Route2", masked)
            self.assertIn("door:1:0:5,1", masked)
            self.assertNotIn("door:1:0:29,62", masked)
            self.assertIn("frontier:1:0:sector_1_1", masked)
            # The border that leads straight back to the map just left is masked too.
            self.assertIn("border:1:0:SOUTH", masked)
            self.assertNotIn("border:1:0:NORTH", masked)

    def test_no_mask_without_arrival(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine, st = self._engine_and_state(td, "ViridianForest")
            engine._came_from_map = ""
            masked = engine._with_arrival_guard(st, self._pois(), set())
            self.assertEqual(masked, set())

    def test_no_mask_during_battle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine, st = self._engine_and_state(td, "ViridianForest")
            st.ui_screen = "BATTLE_ACTION"
            engine._came_from_map = "Route2"
            masked = engine._with_arrival_guard(st, self._pois(), set())
            self.assertEqual(masked, set())


if __name__ == "__main__":
    unittest.main()
