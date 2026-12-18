"""End-to-end integration & static-contract tests for Pokemon LeafGreen AI V3."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from src.battle_plan import BattlePlan
from src.config import V3Config
from src.contracts import (
    BagPocketItem,
    BagState,
    BoxPokemon,
    EmulatorBus,
    GameState,
    LiveBattleState,
    LiveOwnBattler,
    ObservedEnemyMon,
    OwnPokemon,
    TrainerIntel,
    ViewportTile,
    VisibleEnemyBattler,
    VisibleEnemyTeamHUD,
    VisibleObject,
)
from src.engine_v3 import AgentEngineV3
from src.llm_client import CognitiveRouterV3, LLMCallResult, OllamaClientV3
from src.memory_v3 import MemoryV3
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class EndToEndStubRouterV3(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)

    def run_campaign_strategist(self, payload: Dict[str, Any]) -> LLMCallResult:
        return LLMCallResult(
            True,
            {
                "analysis": "Proceed",
                "prep_needed": False,
                "campaign_goal": {"objective": "Progress", "target_map": "PalletTown"},
                "prep_goal": None,
                "roster_plan": None,
                "notebook_ops": {"add": [], "remove": []},
                "tactical_advice": "Proceed",
            },
            "{}",
            "",
            10,
            50.0,
            "stub",
            100,
            False,
        )

    def run_tactical_executor(self, payload, registry, screenshot_path=None, temperature=0.15):
        first_tool = next(iter(registry.specs.keys()))
        spec = registry.specs[first_tool]
        act: Dict[str, Any] = {"tool": first_tool}
        for k, ps in spec.json_schema.get("properties", {}).items():
            if k == "tool":
                continue
            if "enum" in ps and ps["enum"]:
                act[k] = ps["enum"][0]
            elif ps.get("type") == "integer":
                act[k] = ps.get("minimum", 1)
        return act, LLMCallResult(True, {"analysis": "ok", "note": None}, "{}", "", 5, 50.0, "stub", 50, False)

    def run_battle_tactician(self, battle_id, payload, registry, prev_plan=None):
        first_tool = next(iter(registry.specs.keys()))
        spec = registry.specs[first_tool]
        act: Dict[str, Any] = {"tool": first_tool}
        for k, ps in spec.json_schema.get("properties", {}).items():
            if k == "tool":
                continue
            if "enum" in ps and ps["enum"]:
                act[k] = ps["enum"][0]
        plan = BattlePlan(
            battle_id=battle_id,
            revision=(prev_plan.revision + 1) if prev_plan else 1,
            goal="win_conserving_hp",
            thought_summary="Stub battle plan",
            committed_move_slot=act.get("slot") if first_tool == "battle_move" else None,
        )
        return plan, act, LLMCallResult(True, {"thought_summary": "Stub battle plan"}, "{}", "", 8, 50.0, "stub", 80, False)


def _sample_party() -> list[OwnPokemon]:
    return [
        OwnPokemon(
            slot=1,
            species_id=7,
            species="Squirtle",
            nickname="A",
            level=5,
            exp=135,
            hp=20,
            max_hp=20,
            status=0,
            status_code="OK",
            atk=10,
            defn=12,
            spe=9,
            spa=11,
            spd=12,
            moves=["Tackle", "Tail Whip", "-", "-"],
            move_ids=[33, 39, 0, 0],
            pp=[35, 30, 0, 0],
            max_pp=[35, 30, 0, 0],
        )
    ]


class TestEndToEndEngineV3(unittest.TestCase):
    def test_static_contracts_match_across_modules(self) -> None:
        sym = SymbolRegistry()
        emu = FakeEmulator(sym)
        self.assertIsInstance(emu, EmulatorBus)

        ti = TrainerIntel(trainer_key="k", map_name="PalletTown_ProfessorOaksLab")
        ti.get_or_add_mon("Bulbasaur", 5)
        self.assertIsNotNone(ti.find_mon("bulbasaur"))
        self.assertIsInstance(ti.observed_party, list)
        self.assertIsInstance(ti.trainer_items_used, list)

        mem = MemoryV3()
        self.assertTrue(hasattr(mem, "undefeated_trainers_in_map"))
        self.assertTrue(hasattr(mem, "recent_losses"))

        vt = ViewportTile(x=1, y=2, walkable=True, elevation=3, behavior=0, is_warp_tile=True)
        self.assertTrue(vt.is_warp_tile)
        vo = VisibleObject(object_id=1, x=2, y=3, facing="DOWN", gfx_id=92, kind="item_ball")
        self.assertEqual(vo.kind, "item_ball")

    def test_overworld_trainer_battle_wild_battle_shop_and_pc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=EndToEndStubRouterV3(cfg))
            base_read = engine.decoder.read_state

            scenario = {"mode": "OVERWORLD"}

            def _mock_read(*args, **kwargs):
                st: GameState = base_read(*args, **kwargs)
                st.in_game = True
                st.party = _sample_party()
                st.progression.money = 3000
                st.bag = BagState(
                    items=[BagPocketItem(13, "Potion", 2)],
                    poke_balls=[BagPocketItem(4, "Poke Ball", 5)],
                )
                mode = scenario["mode"]
                if mode == "OVERWORLD":
                    st.ui_screen = "OVERWORLD"
                    st.map_name = "PalletTown_ProfessorOaksLab"
                    st.visible_warps = [(st.x, st.y - 1)]
                    st.battle = None
                elif mode in ("TRAINER_BATTLE", "TRAINER_BATTLE_TEXT"):
                    st.ui_screen = "BATTLE_TEXT" if mode == "TRAINER_BATTLE_TEXT" else "BATTLE_ACTION"
                    st.map_name = "PalletTown_ProfessorOaksLab"
                    st.dialogue = "Foe BULBASAUR used Tackle!"
                    st.battle = LiveBattleState(
                        battle_type="TRAINER",
                        is_double=False,
                        active_own_slots=[1],
                        own_battlers=[
                            LiveOwnBattler(
                                battler_idx=0, party_slot=1, species_id=7, species="Squirtle",
                                level=5, hp=20, max_hp=20, atk=10, defn=12, spe=9, spa=11, spd=12,
                                type1=11, type2=11, ability_id=67, held_item_id=0,
                            )
                        ],
                        visible_enemies=[
                            VisibleEnemyBattler(
                                battler_idx=1, species_id=1, species="Bulbasaur",
                                level=5, hp_pct=100, status_code="OK",
                            )
                        ],
                        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
                    )
                elif mode == "WILD_BATTLE":
                    st.ui_screen = "BATTLE_ACTION"
                    st.map_name = "Route1"
                    st.battle = LiveBattleState(
                        battle_type="WILD",
                        is_double=False,
                        active_own_slots=[1],
                        own_battlers=[
                            LiveOwnBattler(
                                battler_idx=0, party_slot=1, species_id=7, species="Squirtle",
                                level=5, hp=20, max_hp=20, atk=10, defn=12, spe=9, spa=11, spd=12,
                                type1=11, type2=11, ability_id=67, held_item_id=0,
                            )
                        ],
                        visible_enemies=[
                            VisibleEnemyBattler(
                                battler_idx=1, species_id=16, species="Pidgey",
                                level=3, hp_pct=80, status_code="OK",
                            )
                        ],
                        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
                    )
                elif mode == "SHOP":
                    st.ui_screen = "BUY_MENU"
                    st.map_name = "ViridianCity_Mart"
                    st.battle = None
                    st.shop_items = [(4, "Poke Ball"), (13, "Potion")]
                elif mode == "PC":
                    st.ui_screen = "PC_STORAGE"
                    st.map_name = "ViridianCity_PokemonCenter_1F"
                    st.battle = None
                    st.pc_boxes = {
                        1: [BoxPokemon(box=1, slot=1, species_id=16, species="Pidgey", nickname="Pidgey", level=3, exp=50, moves=["Tackle", "-", "-", "-"], move_ids=[33, 0, 0, 0])]
                    }
                return st

            engine.decoder.read_state = _mock_read  # type: ignore[method-assign]

            # 1. Overworld tick
            out_ow = engine.step_once()
            self.assertNotIn("error", out_ow)

            # 2. Trainer Battle ticks (tick 1 starts encounter, tick 2 ingests dialogue observation + BattleTactician)
            scenario["mode"] = "TRAINER_BATTLE"
            out_tb = engine.step_once()
            self.assertNotIn("error", out_tb)
            scenario["mode"] = "TRAINER_BATTLE_TEXT"
            out_tb2 = engine.step_once()
            self.assertNotIn("error", out_tb2)
            self.assertIsNotNone(engine._active_trainer_intel)
            self.assertIsNotNone(engine._active_trainer_intel.find_mon("Bulbasaur"))
            self.assertIn("Tackle", engine._active_trainer_intel.find_mon("Bulbasaur").moves_observed)

            # 3. Transition out of trainer battle -> finishes TrainerIntel & records win
            scenario["mode"] = "OVERWORLD"
            out_post_tb = engine.step_once()
            self.assertNotIn("error", out_post_tb)
            self.assertIsNone(engine._active_trainer_intel)

            # 4. Wild Battle tick -> records seen_wild_by_map
            scenario["mode"] = "WILD_BATTLE"
            out_wb = engine.step_once()
            self.assertNotIn("error", out_wb)
            self.assertIn("Pidgey", engine.memory.seen_wild_by_map.get("Route1", []))

            # 5. Shop tick -> records known_shops
            scenario["mode"] = "SHOP"
            out_shop = engine.step_once()
            self.assertNotIn("error", out_shop)
            self.assertIn("ViridianCity_Mart", engine.memory.known_shops)

            # 6. PC tick -> runs cleanly with pc_boxes populated
            scenario["mode"] = "PC"
            out_pc = engine.step_once()
            self.assertNotIn("error", out_pc)

            engine.close()



    def test_v35_battle_fastpath_cancel_switch_drain_guard_and_snapshot(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            router = EndToEndStubRouterV3(cfg)
            tactician_calls = {"n": 0}
            orig_bt = router.run_battle_tactician

            def _counting_bt(*args, **kwargs):
                tactician_calls["n"] += 1
                return orig_bt(*args, **kwargs)

            router.run_battle_tactician = _counting_bt  # type: ignore[method-assign]
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=router)
            base_read = engine.decoder.read_state

            mode = {"ui": "PARTY_MENU", "dlg": "What will A do?"}

            def _mock_read(*args, **kwargs):
                st = base_read(*args, **kwargs)
                st.in_game = True
                st.party = _sample_party()
                st.ui_screen = mode["ui"]
                st.dialogue = mode["dlg"]
                st.map_name = "Route1"
                st.battle = LiveBattleState(
                    battle_type="WILD",
                    is_double=False,
                    active_own_slots=[1],
                    own_battlers=[
                        LiveOwnBattler(
                            battler_idx=0, party_slot=1, species_id=7, species="Squirtle",
                            level=9, hp=12, max_hp=28, atk=14, defn=16, spe=12, spa=15, spd=16,
                            type1=11, type2=11, ability_id=67, held_item_id=0,
                        )
                    ],
                    visible_enemies=[
                        VisibleEnemyBattler(
                            battler_idx=1, species_id=19, species="Rattata",
                            level=3, hp_pct=40, status_code="OK",
                        )
                    ],
                    enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
                )
                return st

            engine.decoder.read_state = _mock_read  # type: ignore[method-assign]

            # 1. Single-action cancel_switch uses zero-LLM fast-path, returns ok=False if still PARTY_MENU, writes snapshot
            out1 = engine.step_once()
            self.assertEqual(out1["tool"], "cancel_switch")
            self.assertFalse(out1["ok"])
            self.assertEqual(tactician_calls["n"], 0)
            snap_path = Path(td) / "game_snapshot.json"
            self.assertTrue(snap_path.exists())
            self.assertEqual(json.loads(snap_path.read_text())["step"], 1)

            # 2. _drain_pure_text must NEVER tap A on 'What will A do?'
            mode["ui"] = "BATTLE_TEXT"
            mode["dlg"] = "What will A do?"
            st_before = _mock_read()
            f_before = emu.frame
            st_after, _ = engine._drain_pure_text(st_before)
            self.assertEqual(emu.frame, f_before)

            # 3. Stale starter goal sanitization when party > 0
            engine._last_state = st_before
            engine._apply_strategist_result({
                "analysis": "test",
                "campaign_goal": {
                    "objective": "Explore Pallet Town and secure a starter Pokemon.",
                    "target_map": "PalletTown_PlayersHouse_2F",
                },
            }, map_name="Route1")
            self.assertNotIn("secure a starter", engine.goals.stack[0].objective.lower())
            self.assertNotEqual(engine.goals.stack[0].target_map, "PalletTown_PlayersHouse_2F")

            engine.close()


if __name__ == "__main__":
    unittest.main()
