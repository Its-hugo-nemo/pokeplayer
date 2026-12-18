"""V8 door-cycle fixes: phantom door-row tiles, standing-on-warp targets, probe guard."""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.config import V3Config
from src.contracts import GameStateV2
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import MapAtlas, SemanticAtlas, TileRecord, WarpRecord, map_id_of
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


def _room_atlas(warp_specs, w: int = 7, h: int = 5):
    """Indoor room, all walkable; warp_specs: list of (x, y, event_warp, dest_name)."""
    atlas = SemanticAtlas()
    ma = MapAtlas(map_id="7:0", map_name="SouthEntrance", is_indoors=True, map_w=w, map_h=h)
    for y in range(h):
        for x in range(w):
            ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
    for x, y, event_warp, dest_name in warp_specs:
        ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True, is_warp=True)
        ma.warps[f"{x},{y}"] = WarpRecord(
            x=x, y=y, event_warp=event_warp,
            dest_map_id="3:20" if dest_name else None,
            dest_map_name=dest_name, visits=1 if dest_name else 0,
        )
    atlas.maps["7:0"] = ma
    return atlas


class TestV8DoorCycle(unittest.TestCase):
    def _state(self, x: int, y: int) -> GameStateV2:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))
        return replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_group=7, map_num=0,
            map_name="SouthEntrance", is_indoors=True, map_w=7, map_h=5, x=x, y=y,
            visible_objects=[], visible_warps=[], visible_signs=[], viewport_tiles=[],
            dialogue="", field_locked=False,
        )

    def test_phantom_door_row_side_tiles_are_not_offered_as_doors(self) -> None:
        # Centre tile (2,4) carries the real warp event; (1,4)/(3,4) are warp-metatile
        # decoration that can never transition.
        atlas = _room_atlas([
            (1, 4, False, None),
            (2, 4, True, "Route2"),
            (3, 4, False, None),
            (2, 1, True, "ViridianForest"),
        ])
        st = self._state(2, 2)
        pois = atlas.build_semantic_pois(st)
        self.assertEqual(sorted((d.x, d.y) for d in pois.doors.values()), [(2, 1), (2, 4)])

    def test_warp_under_player_hidden_while_other_door_exists(self) -> None:
        atlas = _room_atlas([
            (2, 4, True, "Route2"),
            (2, 1, True, "ViridianForest"),
        ])
        st = self._state(2, 4)  # just arrived on the return warp
        pois = atlas.build_semantic_pois(st)
        self.assertEqual([(d.x, d.y) for d in pois.doors.values()], [(2, 1)])

        # Step off the warp: it becomes a normal door again.
        pois_off = atlas.build_semantic_pois(self._state(2, 3))
        self.assertIn((2, 4), [(d.x, d.y) for d in pois_off.doors.values()])

        # Only-door exception: an exit mat under the player (e.g. a healing room) stays usable.
        atlas_only = _room_atlas([(2, 4, True, "Route2")])
        pois_only = atlas_only.build_semantic_pois(self._state(2, 4))
        self.assertEqual([(d.x, d.y) for d in pois_only.doors.values()], [(2, 4)])

    def test_warp_record_event_flag_roundtrips(self) -> None:
        wr = WarpRecord.from_dict({"x": 1, "y": 2, "event_warp": False})
        self.assertFalse(wr.event_warp)
        self.assertFalse(wr.to_dict()["event_warp"])
        self.assertTrue(WarpRecord.from_dict({"x": 1, "y": 2}).event_warp)

    def test_probe_never_steps_onto_neighbouring_warp_tile(self) -> None:
        from src.executor_v3 import ActionExecutorV3

        atlas = _room_atlas([
            (2, 4, False, None),   # phantom being probed
            (3, 4, True, "Route2"),  # real neighbouring warp event
        ])
        base = self._state(2, 4)
        walkable = set(atlas.maps["7:0"].tiles.keys())

        class _Res:
            def __init__(self, state, reached, reason, steps):
                self.state, self.reached, self.reason, self.steps_completed = state, reached, reason, steps

        class _Decoder:
            def read_state(self):
                return drv.cur

        class _Driver:
            def __init__(self):
                self.cur = base
                self.walk_targets = []
                self.decoder = _Decoder()

            def walk_step(self, step):
                self.walk_targets.append(tuple(step.target_xy))
                tx, ty = step.target_xy
                if f"{tx},{ty}" in walkable:
                    self.cur = replace(self.cur, x=tx, y=ty)
                    return _Res(self.cur, True, "ARRIVED", 1)
                return _Res(self.cur, False, "BLOCKED", 0)

            def press_and_wait(self, *a, **k):
                return True, self.cur

            def wait_for_warp_settlement(self, *a, **k):
                return False, self.cur

        drv = _Driver()
        ex = ActionExecutorV3(drv, atlas)
        try:
            out = ex._exec_enter_door(base, 2, 4, "sig", None)
        finally:
            ex.close()
        self.assertIn("did not transition", out.summary)
        self.assertEqual(out.failed_edge_key, "warp:2,4")
        self.assertNotIn((3, 4), drv.walk_targets)
        self.assertIn((1, 4), drv.walk_targets)   # LEFT probe still tried
        self.assertIn((2, 3), drv.walk_targets)   # UP probe still tried


class TestV8NavigateMultiHop(unittest.TestCase):
    """navigate_to_map must walk the whole discovered route, not just its first hop."""

    def test_navigate_follows_two_hop_route_through_gatehouse(self) -> None:
        from src.executor_v3 import ActionExecutorV3
        from src.config import V3Config

        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec0 = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))

        # Route2 (3:20) --warp (5,5)--> Gatehouse (15:0) --warp (3,0)--> ViridianForest (1:0)
        meta = {
            "3:20": dict(name="Route2", g=3, n=20, w=7, h=7, indoors=False),
            "15:0": dict(name="Gatehouse", g=15, n=0, w=5, h=5, indoors=True),
            "1:0": dict(name="ViridianForest", g=1, n=0, w=5, h=5, indoors=False),
        }
        atlas = SemanticAtlas()
        for mid, md in meta.items():
            ma = MapAtlas(map_id=mid, map_name=md["name"], is_indoors=md["indoors"], map_w=md["w"], map_h=md["h"])
            for y in range(md["h"]):
                for x in range(md["w"]):
                    ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
            atlas.maps[mid] = ma
        atlas.maps["3:20"].warps["5,5"] = WarpRecord(
            x=5, y=5, dest_map_id="15:0", dest_map_name="Gatehouse", dest_xy=(3, 3), visits=1, enter_dir="UP")
        atlas.maps["15:0"].warps["3,0"] = WarpRecord(
            x=3, y=0, dest_map_id="1:0", dest_map_name="ViridianForest", dest_xy=(2, 2), visits=1)
        atlas.maps["15:0"].warps["3,4"] = WarpRecord(
            x=3, y=4, dest_map_id="3:20", dest_map_name="Route2", dest_xy=(5, 4), visits=1, enter_dir="DOWN")
        warps = {
            ("3:20", 5, 5): "15:0",
            ("15:0", 3, 0): "1:0",
            ("15:0", 3, 4): "3:20",
        }
        dest_xy = {("3:20", 5, 5): (3, 3), ("15:0", 3, 0): (2, 2), ("15:0", 3, 4): (5, 4)}

        base = replace(
            dec0.read_state(), in_game=True, ui_screen="OVERWORLD", map_group=3, map_num=20,
            map_name="Route2", is_indoors=False, map_w=7, map_h=7, x=5, y=4,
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

            def _map_ok(self, mid: str, xy) -> bool:
                md = meta[mid]
                return 0 <= xy[0] < md["w"] and 0 <= xy[1] < md["h"]

            def walk_step(self, step):
                mid = map_id_of(self.cur.map_group, self.cur.map_num)
                tx, ty = step.target_xy
                if not self._map_ok(mid, (tx, ty)):
                    return _Res(self.cur, False, "BLOCKED", 0)
                self.cur = replace(self.cur, x=tx, y=ty)
                dest = warps.get((mid, tx, ty))
                if dest:
                    md = meta[dest]
                    dx, dy = dest_xy[(mid, tx, ty)]
                    self.cur = replace(
                        self.cur, map_group=md["g"], map_num=md["n"], map_name=md["name"],
                        is_indoors=md["indoors"], map_w=md["w"], map_h=md["h"], x=dx, y=dy,
                    )
                    self.transitions += 1
                    return _Res(self.cur, False, "MAP_CHANGED", 1)
                return _Res(self.cur, True, "ARRIVED", 1)

            def press_and_wait(self, *a, **k):
                return True, self.cur

            def wait_for_warp_settlement(self, *a, **k):
                return False, self.cur

            def wait_until(self, predicate, max_frames=60, poll_every_frames=1):
                return bool(predicate(self.cur)), self.cur

        drv = _Driver()
        ex = ActionExecutorV3(drv, atlas)
        try:
            out = ex._exec_navigate_to(base, "ViridianForest", "sig", None)
        finally:
            ex.close()
        self.assertEqual(out.state.map_name, "ViridianForest")
        self.assertEqual(drv.transitions, 2)
        self.assertIn("Arrived in ViridianForest", out.summary)
        self.assertTrue(out.made_progress)
        self.assertTrue(out.ok)
        # The reverse guard must mask the FINAL hop origin (Gatehouse), not the step-start map.
        self.assertEqual(out.came_from_map, "Gatehouse")


class TestV8RoutableTargets(unittest.TestCase):
    """navigate_to_map must not drop goal maps that sort late alphabetically."""

    def test_goal_map_survives_target_list_cap(self) -> None:
        from src.action_schema import build_action_registry
        from src.config import V3Config

        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))

        atlas = SemanticAtlas()
        hub = MapAtlas(map_id="9:0", map_name="Hub", is_indoors=False, map_w=20, map_h=7)
        for y in range(7):
            for x in range(20):
                hub.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
        atlas.maps["9:0"] = hub

        # 15 alphabetically-early leaf maps + the goal map (sorts last).
        leaf_names = [f"A{i:02d}Town" for i in range(15)] + ["ViridianForest"]
        for i, name in enumerate(leaf_names):
            mid = f"9:{i + 1}"
            leaf = MapAtlas(map_id=mid, map_name=name, is_indoors=False, map_w=3, map_h=3)
            for y in range(3):
                for x in range(3):
                    leaf.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=True)
            leaf.warps["1,1"] = WarpRecord(x=1, y=1, dest_map_id="9:0", dest_map_name="Hub", dest_xy=(10, 3), visits=1)
            atlas.maps[mid] = leaf
            hub.warps[f"{i},0"] = WarpRecord(
                x=i, y=0, dest_map_id=mid, dest_map_name=name, dest_xy=(1, 1), visits=1)

        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_group=9, map_num=0,
            map_name="Hub", is_indoors=False, map_w=20, map_h=7, x=10, y=3,
            visible_objects=[], visible_warps=[], visible_signs=[], viewport_tiles=[],
            dialogue="", field_locked=False,
        )
        pois = atlas.build_semantic_pois(st)
        reg = build_action_registry(st, atlas, pois, ref)
        self.assertIn("navigate_to_map", reg.specs)
        offered = reg.specs["navigate_to_map"].prompt_info["maps"]
        self.assertIn("ViridianForest", offered)
        self.assertIn("A00Town", offered)
        self.assertGreaterEqual(len(offered), 16)


class TestV8PlannerHygiene(unittest.TestCase):
    """Planner text must not smuggle invented tools into advice, goals or notes."""

    def test_sanitize_drops_hallucinated_tool_sentence(self) -> None:
        from src.action_schema import sanitize_tool_references
        txt = (
            "ABANDON all door navigation. Use 'move_to' to teleport to [39,40]. "
            "Use navigate_to_map to reach ViridianForest."
        )
        out = sanitize_tool_references(txt, extra_allowed={"ViridianForest"})
        self.assertNotIn("move_to", out)
        self.assertIn("ABANDON all door navigation.", out)
        self.assertIn("navigate_to_map", out)
        # quoted map names and payload fields are legitimate references
        out2 = sanitize_tool_references("In 'ViridianForest' check 'legal_actions' first.")
        self.assertIn("ViridianForest", out2)

    def test_control_note_filter_rejects_do_not_use_notes(self) -> None:
        from src.memory_v3 import is_control_note
        self.assertTrue(is_control_note("DO NOT use 'enter_door' at (5,51). It is a cycle."))
        self.assertTrue(is_control_note(
            "DO NOT use 'enter_door' or 'explore_frontier' at Route2_ViridianForest_SouthEntrance. It triggers a cycle."))
        self.assertFalse(is_control_note("Viridian Forest has Caterpie and Weedle in tall grass."))
