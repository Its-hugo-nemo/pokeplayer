"""V18 regression tests: auto-heal override must never pin the bot on an impossible order.

Live loop: in PewterCity with a fainted party the override re-issued
`navigate_to_map PewterCity_PokemonCenter_1F` every step. That indoor Center was not a
legal navigate target (CycleGuard had masked the nav key after two failed attempts on
Route3, and the registry caps the enum), so the deterministic order check blocked it,
the Supervisor proposed another order, and the override overwrote it again — forever.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from src.action_schema import ActionRegistry, ActionSpec
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.semantic_atlas import DoorPOI, RouteStep, SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter
from tests.test_v14_battle_truth import _mon


class TestV18HealOrderLoop(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, eng: AgentEngineV3, map_name="PewterCity", group=3, num=2):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen="OVERWORLD",
                     map_name=map_name, battle=None, field_locked=False)
        st.map_group, st.map_num = group, num
        st.x, st.y = 43, 22
        st.party = [_mon(1, "Wartortle", 24, 48, 68), _mon(2, "Mankey", 5, 0, 19)]
        return st

    def _registry(self, nav_enum, door_enum=("door_17_25",)) -> ActionRegistry:
        reg = ActionRegistry(ui_screen="OVERWORLD")
        if nav_enum is not None:
            reg.add(ActionSpec("navigate_to_map", "nav", {
                "type": "object",
                "properties": {
                    "tool": {"const": "navigate_to_map"},
                    "map_name": {"type": "string", "enum": list(nav_enum)},
                },
                "required": ["tool", "map_name"],
            }))
        reg.add(ActionSpec("enter_door", "door", {
            "type": "object",
            "properties": {
                "tool": {"const": "enter_door"},
                "poi_id": {"type": "string", "enum": list(door_enum)},
            },
            "required": ["tool", "poi_id"],
        }))
        return reg

    def _atlas(self, eng: AgentEngineV3, route):
        eng.atlas.maps["3:2"] = SimpleNamespace(map_name="PewterCity")
        eng.atlas.maps["6:5"] = SimpleNamespace(map_name="PewterCity_PokemonCenter_1F")
        eng.atlas.find_route_to_map = lambda *a, **k: route  # type: ignore[method-assign]

    def _pois(self) -> SemanticPOISet:
        pois = SemanticPOISet(map_id="3:2", map_name="PewterCity")
        pois.doors["door_17_25"] = DoorPOI(
            poi_id="door_17_25", x=17, y=25, steps=31, visits=2,
            dest="PewterCity_PokemonCenter_1F", status="FULLY_EXPLORED_DEAD_END",
            edge_key="warp:17,25",
        )
        return pois

    def test_blocked_nav_center_order_falls_back_to_the_center_door(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            hop = RouteStep("3:2", "6:5", "PewterCity_PokemonCenter_1F", "warp",
                            "warp:17,25", via_xy=(17, 25), direction="UP")
            self._atlas(eng, [hop])
            reg = self._registry(nav_enum=["Route2", "Route3"])  # indoor Center missing
            eng.step_count = 40
            eng.current_order = "navigate_to_map PewterCity_PokemonCenter_1F"
            eng.order_status = "blocked"
            eng._record_order_attempt("blocked", "not available here", state=st)
            out = eng._auto_heal_override(st, reg, self._pois())
            self.assertEqual(out, "enter_door door_17_25")
            self.assertEqual(eng.current_order, "enter_door door_17_25")

    def test_legal_nav_order_is_still_preferred(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            hop = RouteStep("3:2", "6:5", "PewterCity_PokemonCenter_1F", "warp",
                            "warp:17,25", via_xy=(17, 25), direction="UP")
            self._atlas(eng, [hop])
            reg = self._registry(nav_enum=["PewterCity_PokemonCenter_1F"])
            eng.step_count = 40
            out = eng._auto_heal_override(st, reg, self._pois())
            self.assertEqual(out, "navigate_to_map PewterCity_PokemonCenter_1F")

    def test_no_legal_or_unblocked_heal_order_releases_the_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            self._atlas(eng, None)  # no route at all; nav enum also lacks the Center
            reg = self._registry(nav_enum=["Route2"])
            eng.step_count = 40
            eng.current_order = "cross_border EAST"
            eng.order_status = "working"
            out = eng._auto_heal_override(st, reg, self._pois())
            self.assertIsNone(out)
            # the Supervisor's working order is left intact, never overwritten by a dead order
            self.assertEqual(eng.current_order, "cross_border EAST")

    def test_recently_blocked_hop_is_not_reissued_in_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng)
            hop = RouteStep("3:2", "6:5", "PewterCity_PokemonCenter_1F", "warp",
                            "warp:17,25", via_xy=(17, 25), direction="UP")
            self._atlas(eng, [hop])
            reg = self._registry(nav_enum=None, door_enum=("door_17_25",))
            eng.step_count = 40
            eng.current_order = "enter_door door_17_25"
            eng.order_status = "blocked"
            eng._record_order_attempt("blocked", "Door unreachable.", state=st)
            out = eng._auto_heal_override(st, reg, self._pois())
            self.assertIsNone(out)

    def test_map_change_drops_stale_overworld_streak_masks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.cycle.overworld_streak_effects["nav:PewterCity_PokemonCenter_1F"] = 2
            eng.cycle.on_map_change()
            self.assertEqual(eng.cycle.overworld_streak_effects, {})


if __name__ == "__main__":
    unittest.main()
