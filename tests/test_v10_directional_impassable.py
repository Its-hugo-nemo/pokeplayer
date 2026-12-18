import unittest

from src.v10.world import World, WorldMap


class DirectionalImpassableTests(unittest.TestCase):
    def test_mtmoon_b2f_row14_blocks_north(self) -> None:
        world = World.load()
        m = world.map("MtMoon_B2F")
        self.assertIsNotNone(m)
        assert m is not None
        # Row 14 x27..34 carries MB_IMPASSABLE_NORTH (0x32).
        self.assertTrue(m.direction_blocked(28, 14, "UP"))
        self.assertFalse(m.direction_blocked(28, 14, "RIGHT"))
        # The destination tile itself is still a valid floor tile.
        self.assertEqual(m.blocked_dirs(28, 13), ())
        self.assertTrue(m.walkable(28, 13))

    def test_path_never_steps_up_through_directional_barrier(self) -> None:
        world = World.load()
        m = world.map("MtMoon_B2F")
        assert m is not None
        for goal in ((28, 13), (26, 13), (25, 21)):
            path = world.find_tile_path("MtMoon_B2F", (28, 14), goal)
            if path is None:
                continue
            cur = (28, 14)
            for nxt in path:
                dx, dy = nxt[0] - cur[0], nxt[1] - cur[1]
                if dx == 0 and dy == -1:
                    self.assertFalse(
                        m.direction_blocked(cur[0], cur[1], "UP"),
                        f"path steps UP from blocked tile {cur} toward {goal}",
                    )
                cur = nxt
            self.assertEqual(cur, goal)
        # Left/up via the non-barrier tile x=26 must still be routable.
        p = world.find_tile_path("MtMoon_B2F", (28, 14), (26, 13))
        self.assertIsNotNone(p)
        assert p is not None
        self.assertIn((26, 14), p)

    def test_worldmap_blocks_only_indicated_direction(self) -> None:
        m = WorldMap(
            name="T", map_id="MAP_T", width=3, height=3,
            collision=["000", "000", "000"], tall_grass=None,
            connections=[], warps=[], objects=[], signs=[], encounters=[],
            impassable=["...", ".↑.", "..."],
        )
        nb = set(World._neighbors(m, (1, 1), avoid=set(), warp_tiles=set()))
        self.assertNotIn((1, 0), nb)
        self.assertIn((1, 2), nb)
        self.assertIn((0, 1), nb)
        self.assertIn((2, 1), nb)

    def test_target_tile_opposite_flag_blocks_entry(self) -> None:
        """Engine also refuses ENTERING a tile whose flag names the opposite direction.

        IsMetatileDirectionallyImpassable checks the target metatile's behavior with
        the opposite-direction blocked func: stepping DOWN onto a MB_IMPASSABLE_NORTH
        tile (row 14 on MtMoon_B2F) is refused even though the tile is "walkable".
        """
        world = World.load()
        m = world.map("MtMoon_B2F")
        assert m is not None
        # Every barrier tile on row 14 x27..34 is closed to the cell directly above it
        # and refuses leaving upward itself.
        for x in range(27, 35):
            from_above = set(World._neighbors(m, (x, 13), avoid=set(), warp_tiles=set()))
            self.assertNotIn((x, 14), from_above, f"DOWN into barrier allowed at x={x}")
            from_below = set(World._neighbors(m, (x, 14), avoid=set(), warp_tiles=set()))
            self.assertNotIn((x, 13), from_below, f"UP off barrier allowed at x={x}")
        # A path that goes around via the open column x=26 still works.
        path = world.find_tile_path("MtMoon_B2F", (26, 13), (30, 15))
        self.assertIsNotNone(path)
        assert path is not None
        cur = (26, 13)
        for nxt in path:
            if nxt[0] == cur[0] and nxt[1] == cur[1] + 1 and cur[1] == 13 and 27 <= cur[0] <= 34:
                self.fail(f"path steps DOWN into barrier {cur} -> {nxt}")
            cur = nxt
        self.assertEqual(cur, (30, 15))


if __name__ == "__main__":
    unittest.main()
