"""Regression & invariant tests for v7 control plane."""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.action_schema import build_action_registry
from src.config import V3Config
from src.executor_v3 import ActionExecutorV3
from src.frame_driver import FrameDriver
from src.goal_stack import GoalItem, GoalStack
from src.menu_fsms import BattleInputFSM
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import SemanticAtlas, TileRecord, map_id_of
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref, pack_gen3_pokemon


class TestV7ControlPlane(unittest.TestCase):
    def _make_env(self):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        drv = FrameDriver(emu, dec, cfg)
        atlas = SemanticAtlas()
        return sym, ref, emu, cfg, dec, drv, atlas

    def test_wait_evolution_taps_a_and_never_presses_b(self) -> None:
        sym, ref, emu, cfg, dec, drv, atlas = self._make_env()
        st0 = dec.read_state()
        cur_screen = {"val": "EVOLUTION"}
        seen_keys = []

        dec.read_state = lambda: replace(st0, ui_screen=cur_screen["val"])
        orig_press = emu.press_keys

        def _hook(keys, hold_frames=6, release_frames=4):
            seen_keys.extend(keys)
            if "A" in keys:
                cur_screen["val"] = "OVERWORLD"
            return orig_press(keys, hold_frames=hold_frames, release_frames=release_frames)

        emu.press_keys = _hook
        orig_wait = drv.wait_until
        drv.wait_until = lambda pred, max_frames=300, poll_every_frames=1: orig_wait(
            pred, max_frames=2, poll_every_frames=1
        )
        ex = ActionExecutorV3(drv, atlas)
        pois = atlas.build_semantic_pois(st0)
        out = ex.execute({"tool": "wait_evolution"}, replace(st0, ui_screen="EVOLUTION"), pois, "")
        self.assertTrue(out.ok)
        self.assertIn("A", seen_keys)
        self.assertNotIn("B", seen_keys)

    def test_battle_run_unwinds_battle_move_before_running(self) -> None:
        sym, ref, emu, cfg, dec, drv, atlas = self._make_env()
        st0 = dec.read_state()
        stage = {"val": "BATTLE_MOVE", "in_battle": True}
        pressed = []

        dec.read_state = lambda: replace(st0, ui_screen=stage["val"])
        orig_press = emu.press_keys

        def _hook(keys, hold_frames=6, release_frames=4):
            pressed.extend(keys)
            if "B" in keys and stage["val"] == "BATTLE_MOVE":
                stage["val"] = "BATTLE_ACTION"
            elif "A" in keys and stage["val"] == "BATTLE_ACTION":
                stage["val"] = "OVERWORLD"
                stage["in_battle"] = False
            return orig_press(keys, hold_frames=hold_frames, release_frames=release_frames)

        emu.press_keys = _hook
        fsm = BattleInputFSM(drv)
        res = fsm.execute_run()
        self.assertTrue(res.ok, res.detail)
        self.assertIn("B", pressed)

    def test_goal_stack_dag_lock_and_ttl_auto_pop(self) -> None:
        sym, ref, emu, cfg, dec, drv, atlas = self._make_env()
        st = dec.read_state()
        gs = GoalStack()
        self.assertTrue(gs.sync_dag_campaign("starter_and_pokedex", "Get Pokedex", "Visit Viridian Mart", 10))
        self.assertFalse(gs.sync_dag_campaign("starter_and_pokedex", "Get Pokedex", "Visit Viridian Mart", 15))
        gs.push(GoalItem(level="L1_PREP", kind="explore", objective="Temp detour", created_step=10, ttl_steps=20))
        self.assertEqual(gs.active.level, "L1_PREP")
        self.assertEqual(gs.auto_pop_satisfied(st, current_step=25), [])
        msgs = gs.auto_pop_satisfied(st, current_step=30)
        self.assertEqual(len(msgs), 1)
        self.assertIn("Expired TTL", msgs[0])
        self.assertEqual(gs.active.level, "L0_CAMPAIGN")

    def test_hunt_wild_pokemon_intent_gated(self) -> None:
        sym, ref, emu, cfg, dec, drv, atlas = self._make_env()
        emu.set_party([pack_gen3_pokemon(species_id=7, level=5, hp=20, max_hp=20, moves=(33, 0, 0, 0))])
        st = dec.read_state()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        ma = atlas.maps[mid]
        ma.tiles[f"{st.x + 1},{st.y}"] = TileRecord(walkable=True, is_tall_grass=True)
        ma.tiles[f"{st.x + 2},{st.y}"] = TileRecord(walkable=True, is_tall_grass=True)
        pois = atlas.build_semantic_pois(st)

        reg_camp = build_action_registry(st, atlas, pois, ref, active_goal_kind="campaign", total_poke_balls=0)
        self.assertNotIn("hunt_wild_pokemon", reg_camp.specs)

        # Campaign objective that asks for training/recruiting must expose hunting:
        # otherwise the strategist's "hunt in the grass" advice is unexecutable and the
        # bot only ping-pongs between maps.
        reg_camp_train = build_action_registry(
            st, atlas, pois, ref, active_goal_kind="campaign", total_poke_balls=0,
            active_goal_objective="Earn Boulder Badge; train/recruit coverage for Brock.",
        )
        self.assertIn("hunt_wild_pokemon", reg_camp_train.specs)

        reg_camp_no_intent = build_action_registry(
            st, atlas, pois, ref, active_goal_kind="campaign", total_poke_balls=0,
            active_goal_objective="Earn the Boulder Badge in Pewter Gym.",
        )
        self.assertNotIn("hunt_wild_pokemon", reg_camp_no_intent.specs)

        reg_rec_empty = build_action_registry(st, atlas, pois, ref, active_goal_kind="recruit", total_poke_balls=0)
        self.assertNotIn("hunt_wild_pokemon", reg_rec_empty.specs)

        reg_rec_balls = build_action_registry(st, atlas, pois, ref, active_goal_kind="recruit", total_poke_balls=5)
        self.assertIn("hunt_wild_pokemon", reg_rec_balls.specs)

        reg_train = build_action_registry(st, atlas, pois, ref, active_goal_kind="train", total_poke_balls=0)
        self.assertIn("hunt_wild_pokemon", reg_train.specs)

    def test_router_num_ctx_split(self) -> None:
        from unittest.mock import MagicMock
        from src.llm_client import CognitiveRouterV3, OllamaClientV3

        from dataclasses import replace as _dc_replace

        # this test exercises the Ollama planner path + its num_ctx
        cfg = _dc_replace(V3Config(), planner_api="ollama")
        client = OllamaClientV3(cfg)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "message": {"content": '{"analysis": "ok", "action": {"tool": "press", "button": "A"}}'},
            "eval_count": 10,
            "eval_duration": 100_000_000,
            "prompt_eval_count": 50,
            "done_reason": "stop",
        }
        client._session.post = MagicMock(return_value=mock_resp)
        router = CognitiveRouterV3(client, cfg)
        res = router.run_campaign_strategist({"step": 1})
        self.assertTrue(res.ok, res.error)
        sent = client._session.post.call_args.kwargs["json"]
        self.assertEqual(sent["options"]["num_ctx"], 12288)

    def test_cross_border_making_progress_not_masked(self) -> None:
        from src.cycle_engine import CycleEngine

        sym, ref, emu, cfg, dec, drv, atlas = self._make_env()
        st1 = dec.read_state()
        st2 = replace(st1, x=st1.x, y=st1.y + 5)
        st3 = replace(st1, x=st1.x, y=st1.y + 10)
        ce = CycleEngine()
        d1 = (0, 0, 10, 0, 0, 0, ())
        for a, b in ((st1, st2), (st2, st3), (st3, st1)):
            ce.record_step(a, b, "border:3:19:SOUTH", d1, d1, visual_changed=True, action_ok=True)
        self.assertNotIn("border:3:19:SOUTH", ce.get_masked_effects(st1))
