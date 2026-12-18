"""Regression: route search heap must not compare None with a tuple.

Live failure (restart step 7-8, step exceptions repeated every step): find_route_to_map pushed
(cost, map_id, entry_xy) where entry_xy is None for border/fly hops and a tuple for warp hops.
Two equal-cost hops to the same destination compared None < (x, y) and raised
TypeError: '<' not supported between instances of 'NoneType' and 'tuple'.
"""

from __future__ import annotations

import unittest

from src.semantic_atlas import BorderRecord, MapAtlas, SemanticAtlas, WarpRecord


class TestRouteSearchTie(unittest.TestCase):
    def test_equal_cost_warp_and_border_hops_do_not_crash_heap(self) -> None:
        atlas = SemanticAtlas()
        dest = MapAtlas(map_id="3:1", map_name="ViridianCity", is_indoors=False, map_w=30, map_h=40)
        src = MapAtlas(map_id="3:20", map_name="Route2", is_indoors=False, map_w=24, map_h=80)
        src.warps["5,13"] = WarpRecord(
            x=5, y=13, dest_map_id="3:1", dest_map_name="ViridianCity", dest_xy=(0, 0), visits=1
        )
        src.borders["SOUTH"] = BorderRecord(
            direction="SOUTH", seen_exit_tiles=[(23, 39)],
            dest_map_id="3:1", dest_map_name="ViridianCity", visits=1,
        )
        atlas.maps["3:20"] = src
        atlas.maps["3:1"] = dest
        # Warp hop cost 2.0 + 10*0.05 = 2.5; border hop cost 1.5 + 20*0.05 = 2.5 -> exact tie.
        atlas.directed_reachable_tiles = lambda *a, **k: {(5, 13): 10, (23, 39): 20}  # type: ignore[method-assign]

        hops = atlas.find_route_to_map(3, 20, (10, 79), "ViridianCity")
        self.assertIsNotNone(hops)
        self.assertEqual(len(hops), 1)
        self.assertEqual(hops[0].to_map_id, "3:1")


if __name__ == "__main__":
    unittest.main()
