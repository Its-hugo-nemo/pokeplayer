"""V8 regression tests: loop-control fixes, battle plan revision, notebook hygiene."""

from __future__ import annotations

import unittest
from dataclasses import replace
from typing import Optional

from src.battle_plan import BattleDiffWatcher, BattlePlan
from src.config import V3Config
from src.cycle_engine import CycleEngine
from src.goal_stack import GoalItem, GoalStack
from src.memory_v3 import HierarchicalNotebookAdapter, is_control_note
from src.ram_decoder import OwnPokemon
from src.contracts import LiveBattleState, LiveOwnBattler, VisibleEnemyBattler, VisibleEnemyTeamHUD
from src.ram_decoder import FairPlayRAMDecoder
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


def _party(hp_pct_slot1: int = 100) -> list:
    hp = max(1, 26 * hp_pct_slot1 // 100)
    return [
        OwnPokemon(
            slot=1, species_id=7, species="Squirtle", nickname="A", level=12, exp=400,
            hp=hp, max_hp=26, status=0, status_code="OK",
            atk=14, defn=16, spe=13, spa=15, spd=16,
            moves=["Tackle", "Tail Whip", "Bubble", "Water Gun"], move_ids=[33, 39, 145, 55],
            pp=[35, 30, 28, 25], max_pp=[35, 30, 30, 25],
        ),
        OwnPokemon(
            slot=2, species_id=16, species="Pidgey", nickname="B", level=10, exp=300,
            hp=24, max_hp=24, status=0, status_code="OK",
            atk=12, defn=11, spe=14, spa=10, spd=10,
            moves=["Tackle", "Sand Attack", "-", "-"], move_ids=[33, 28, 0, 0],
            pp=[35, 15, 0, 0], max_pp=[35, 15, 0, 0],
        ),
    ]


def _battle_state(dec: FairPlayRAMDecoder, *, enemy_hp: int = 100, own_hp: int = 100,
                  enemy_species: str = "Pidgey", enemy_level: int = 8,
                  own_species: str = "Squirtle", screen: str = "BATTLE_ACTION"):
    st = replace(dec.read_state(), in_game=True, ui_screen=screen, map_name="Route1")
    st.party = _party(own_hp)
    if own_species != "Squirtle":
        st.party[0] = replace(st.party[0], species_id=16, species="Pidgey", nickname="B")
    st.battle = LiveBattleState(
        battle_type="WILD",
        is_double=False,
        active_own_slots=[1],
        own_battlers=[
            LiveOwnBattler(
                battler_idx=0, party_slot=1, species_id=7 if own_species == "Squirtle" else 16,
                species=own_species, level=12, hp=26, max_hp=26, atk=14, defn=16, spe=13, spa=15, spd=16,
                type1=11, type2=11, ability_id=67, held_item_id=0,
            )
        ],
        visible_enemies=[
            VisibleEnemyBattler(
                battler_idx=1, species_id=16, species=enemy_species, level=enemy_level,
                hp_pct=enemy_hp, status_code="OK",
            )
        ],
        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
    )
    from src.contracts import BagState, BagPocketItem
    st.bag = BagState(poke_balls=[BagPocketItem(4, "Poke Ball", 5)])
    return st


class TestV8LoopControl(unittest.TestCase):
    def test_control_notes_are_never_stored_or_loaded(self) -> None:
        nb = HierarchicalNotebookAdapter()
        self.assertTrue(is_control_note("CycleGuard active: 'press' and 'interact' actions are HARD-BLOCKED in Oak Lab."))
        self.assertTrue(is_control_note("Move to [6,12] to break the loop and receive Pokedex."))
        self.assertFalse(is_control_note("Private property at [22,11] blocks northern passage."))
        # V8.1: strategy-panic notes written by the strategist during a false stall
        self.assertTrue(is_control_note("DO NOT enter door (16,13) or cross SOUTH border until a new map is reached."))
        self.assertTrue(is_control_note("Lab interaction is currently soft-locked/cycling; avoid re-entry."))
        self.assertTrue(is_control_note("Parcel delivery is stalled; pivot to exploration to clear cycle."))
        self.assertTrue(is_control_note("Lab door (16,13) is currently unresponsive/cycling."))
        self.assertTrue(is_control_note("Avoid navigating SOUTH on Route 22 as it is a blocked area."))
        self.assertTrue(is_control_note("The agent is repeatedly attempting to navigate to a blocked area."))
        # reject on add
        self.assertIsNone(nb.add_note("quest", "Break CycleGuard in Oak Lab by moving to [6,12]"))
        ok = nb.add_note("quest", "Deliver Oak's Parcel to Prof. Oak in Pallet Town.")
        self.assertIsNotNone(ok)
        # filter on load
        raw = nb.to_dict()
        raw["quests"].append({
            "id": "n99", "tier": "quest", "category": "quest",
            "text": "CycleGuard blocks 'interact'. Avoid press/interact.", "location": "Lab", "step": 1, "updated_at": 0,
        })
        nb2 = HierarchicalNotebookAdapter()
        nb2.load_dict(raw)
        self.assertFalse(any("CycleGuard" in n.text for n in nb2.quests))
        self.assertTrue(any("Parcel" in n.text for n in nb2.quests))

    def test_cycle_guard_never_masks_goal_actions(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        st = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_name="PalletTown_ProfessorOaksLab")
        ce = CycleEngine()
        b = ce.state_bucket(st)
        ce.state_effect_counts[b] = {
            "obj:4:3:5": 5,      # interact with an NPC (goal action) - must NOT be masked
            "sign:4:3:2,4": 5,
            "door:4:3:6,12": 3,  # movement effect - can be masked
            "frontier:4:3:s1": 3,
        }
        ce.overworld_streak_effects = {"obj:4:3:5": 5, "border:4:3:NORTH": 4}
        masked = ce.get_masked_effects(st)
        self.assertNotIn("obj:4:3:5", masked)
        self.assertNotIn("sign:4:3:2,4", masked)
        self.assertIn("door:4:3:6,12", masked)
        self.assertIn("frontier:4:3:s1", masked)
        self.assertIn("border:4:3:NORTH", masked)

    def test_prune_dag_goals_drops_done_gate(self) -> None:
        gs = GoalStack()
        gs.sync_dag_campaign("starter_and_pokedex", "Deliver Oak's Parcel", "Go talk to Oak", 10)
        self.assertEqual(gs.active.objective[:5], "[star")
        self.assertEqual(gs.prune_dag_goals({"starter_and_pokedex"}), [])
        removed = gs.prune_dag_goals(set())
        self.assertEqual(len(removed), 1)
        self.assertIsNone(gs.active)

    def test_volatile_system_flag_does_not_count_as_durable_progress(self) -> None:
        from src.cycle_engine import CycleEngine as CE
        sym = SymbolRegistry(); ref = build_test_rom_ref(sym); emu = FakeEmulator(sym); cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        st = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_name="PalletTown_ProfessorOaksLab")
        atlas = __import__("src.semantic_atlas", fromlist=["SemanticAtlas"]).SemanticAtlas()
        mem = __import__("src.memory_v3", fromlist=["MemoryV3"]).MemoryV3()
        import src.cycle_engine as ce_mod
        # flag 0x808 (volatile system flag) set vs clear -> identical durable vector
        from src.contracts import ProgressionState
        fa = ProgressionState(flags_raw=bytes(288))
        fb = ProgressionState(flags_raw=bytes([0]*256 + [0x01] + [0]*31))  # bit 2048 (0x800)
        va = CE.durable_progress_vector(replace(st, progression=fa), atlas, mem)
        vb = CE.durable_progress_vector(replace(st, progression=fb), atlas, mem)
        self.assertEqual(va[7], vb[7])
        # a low flag (story) still changes the vector
        fc = ProgressionState(flags_raw=bytes([0x01] + [0]*287))
        vc = CE.durable_progress_vector(replace(st, progression=fc), atlas, mem)
        self.assertNotEqual(va[7], vc[7])

    def test_border_ping_pong_is_masked_after_cycle_detection(self) -> None:
        from src.cycle_engine import CycleEngine as CE
        sym = SymbolRegistry(); ref = build_test_rom_ref(sym); emu = FakeEmulator(sym); cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        base = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD")
        a = replace(base, map_group=3, map_num=0, map_name="PalletTown", x=12, y=0)
        b = replace(base, map_group=3, map_num=19, map_name="Route1", x=12, y=39)
        ce = CE()
        d = (0, 0, 0, 0, 0, 0, ())
        seq = [(a, b, "border:3:0:NORTH"), (b, a, "border:3:19:SOUTH")] * 3
        last_rep = None
        for pre, post, eff in seq:
            last_rep = ce.record_step(pre, post, eff, d, d, visual_changed=False, action_ok=True)
        self.assertTrue(last_rep.cycle_detected)
        self.assertTrue(bool(ce.get_masked_effects(a)) or bool(ce.get_masked_effects(b)))

    def test_v8_config_single_resident_model_and_no_dead_fallback(self) -> None:
        cfg = V3Config()
        self.assertEqual(cfg.ollama_fallback_host, "")
        self.assertTrue(cfg.ollama_host.endswith(":11435"))
        self.assertEqual(cfg.primary_model, "gemma4:12b")
        self.assertEqual(cfg.executor_model, "gemma4:12b")
        self.assertLessEqual(cfg.executor_num_predict, 192)


class TestV8BattlePlan(unittest.TestCase):
    def _env(self):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        return dec

    def test_plan_from_flat_tactician_dict(self) -> None:
        data = {
            "analysis": "Pidgey is 4x weak to electric but I lead Squirtle.",
            "goal": "switch_train",
            "enemy_assessment": "Pidgey L8, full HP",
            "turn_directive": "Switch to slot 2 now",
            "matchup_notes": "slot 2 counters Pidgey",
            "want_catch": True,
            "catch_hp_threshold_pct": 35,
            "heal_below_hp_pct": 40,
            "preserve_slots": [2],
            "commit_move_slot": 3,
            "commit_until": "ko",
            "commit_max_turns": 3,
        }
        p = BattlePlan.from_llm_dict("b1", data, prev_revision=2)
        self.assertEqual(p.revision, 3)
        self.assertEqual(p.goal, "switch_train")
        self.assertEqual(p.matchup_notes, "slot 2 counters Pidgey")
        self.assertTrue(p.want_catch)
        self.assertEqual(p.catch_hp_threshold_pct, 35)
        self.assertEqual(p.heal_below_hp_pct, 40)
        self.assertEqual(p.preserve_slots, [2])
        self.assertEqual(p.committed_move_slot, 3)
        # want_catch + commit_until ko is contradictory: normalized to chip-until-catch-window
        self.assertEqual(p.commit_until, "catch_hp")
        self.assertEqual(p.commit_turns_left, 3)
        d = p.to_dict()
        self.assertEqual(d["commit"]["move_slot"], 3)
        self.assertEqual(d["catch_policy"]["catch_hp_threshold_pct"], 35)

    def test_plan_once_commit_has_no_persisted_turns(self) -> None:
        p = BattlePlan.from_llm_dict("b1", {"commit_move_slot": 2, "commit_until": "once", "commit_max_turns": 2})
        self.assertEqual(p.committed_move_slot, 2)
        self.assertEqual(p.commit_turns_left, 0)

    def test_battle_action_decodes_with_duplicate_sym_handler_name(self) -> None:
        """Stock .sym has 4 HandleInputChooseAction lines; the last is a 10-byte stub.

        Overwriting the default address with that duplicate made the decoder classify the
        open battle command menu as BATTLE_TEXT forever: the engine blind-pressed A, the
        tactician saw narration, and battle_catch failed to open the Bag.
        """
        import tempfile
        from pathlib import Path
        from src.symbols import SymbolRegistry
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "x.sym"
            sp.write_text(
                "0802e44c l 00000206 HandleInputChooseAction\n"
                "080dd590 l 00000184 HandleInputChooseAction\n"
                "080e7628 l 00000206 HandleInputChooseAction\n"
                "08156194 l 0000000a HandleInputChooseAction\n"
            )
            sym = SymbolRegistry(sp)
            self.assertEqual(sym.addr("HandleInputChooseAction"), 0x08156194)
            self.assertIn(0x0802E44C, sym.addrs("HandleInputChooseAction"))
            emu = FakeEmulator(sym)
            ref = build_test_rom_ref(sym)
            cfg = V3Config()
            dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
            emu.write_u8(sym.addr("gMain") + 0x439, 0x02)  # in battle flag
            emu.write_u32(sym.addr("gMain") + 0x04, sym.addr("BattleMainCB2"))
            for handler in (0x080E7628, 0x0802E44C):
                emu.write_u32(sym.addr("gBattlerControllerFuncs"), handler)
                st = dec.read_state()
                self.assertEqual(st.ui_screen, "BATTLE_ACTION", hex(handler))

    def test_bag_struct_pocket_scroll_and_cursor_offsets(self) -> None:
        """gBagMenuState is struct BagStruct: +6 pocket u16, +8 itemsAbove[3], +14 cursorPos[3]."""
        import struct
        sym = SymbolRegistry(); ref = build_test_rom_ref(sym); emu = FakeEmulator(sym); cfg = V3Config()
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        base = sym.addr("gBagMenuState")
        emu.write_u16(base + 6, 2)                 # pocket = POKE BALLS
        emu.write_bytes(base + 8, struct.pack("<3H", 1, 0, 0))   # itemsAbove
        emu.write_bytes(base + 14, struct.pack("<3H", 3, 1, 0))  # cursorPos
        st = dec.read_state()
        self.assertEqual(st.bag.active_pocket, 2)
        self.assertEqual(st.bag.scroll_pos[:3], [1, 0, 0])
        self.assertEqual(st.bag.cursor_pos[:3], [3, 1, 0])

    def test_catch_window_action_when_no_safe_chip(self) -> None:
        from src.battle_plan import catch_window_action
        plan = BattlePlan(battle_id="b1", want_catch=True, catch_hp_threshold_pct=35)
        ohko = {
            "battle_type": "WILD",
            "active_enemy": {"hp_pct": 100},
            "active_moves": [{"slot": 3, "move": "Bubble", "ko": "CERTAIN_OHKO"}],
        }
        # No damaging move can chip safely -> attack = KO = lost catch -> throw now.
        self.assertEqual(catch_window_action(plan, ohko, [4]), {"tool": "battle_catch", "ball_item_id": 4})
        # Safe chip move exists and enemy above threshold -> let the plan weaken first.
        chip = {
            "battle_type": "WILD",
            "active_enemy": {"hp_pct": 100},
            "active_moves": [{"slot": 1, "safe_catch_chip": True}],
        }
        self.assertIsNone(catch_window_action(plan, chip, [4]))
        # At/below threshold -> throw now even with a chip move available.
        low = dict(chip, active_enemy={"hp_pct": 30})
        self.assertEqual(catch_window_action(plan, low, [7]), {"tool": "battle_catch", "ball_item_id": 7})
        # No catch intent / no balls / trainer battle -> never overridden.
        self.assertIsNone(catch_window_action(BattlePlan(battle_id="b1"), ohko, [4]))
        self.assertIsNone(catch_window_action(plan, ohko, []))
        self.assertIsNone(catch_window_action(plan, dict(ohko, battle_type="TRAINER"), [4]))

    def test_engine_catch_window_uses_live_advisory_and_registry(self) -> None:
        from types import SimpleNamespace
        from src.action_schema import build_action_registry
        from src.engine_v3 import AgentEngineV3
        from src.semantic_atlas import SemanticAtlas, SemanticPOISet
        from src.symbols import SymbolRegistry
        from tests.fake_emulator import FakeEmulator, build_test_rom_ref
        sym = SymbolRegistry(); ref = build_test_rom_ref(sym); emu = FakeEmulator(sym); cfg = V3Config(real_time_1x=False)
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        st = _battle_state(dec, enemy_hp=100)
        engine = object.__new__(AgentEngineV3)
        engine.advisor = SimpleNamespace(build_advisory=lambda *a, **k: {
            "battle_type": "WILD",
            "active_enemy": {"hp_pct": 100},
            "active_moves": [{"slot": 3, "move": "Bubble", "ko": "CERTAIN_OHKO"}],
        })
        engine._active_trainer_intel = None
        engine.battle_plan = BattlePlan(battle_id="b1", want_catch=True, catch_hp_threshold_pct=35)
        reg = build_action_registry(st, SemanticAtlas(), SemanticPOISet(map_id="3:20", map_name="Route1"), ref)
        self.assertIn("battle_catch", reg.specs)
        self.assertEqual(engine._catch_window_action(st, reg), {"tool": "battle_catch", "ball_item_id": 4})
        # Plan without catch intent: no forced throw.
        engine.battle_plan = BattlePlan(battle_id="b1", want_catch=False)
        self.assertIsNone(engine._catch_window_action(st, reg))

    def test_hp_threshold_is_edge_triggered(self) -> None:
        dec = self._env()
        w = BattleDiffWatcher()
        plan = BattlePlan(battle_id="b1", heal_below_hp_pct=40)
        s1 = _battle_state(dec, own_hp=100)
        w.check_revision_triggers(s1, plan, [])
        w.update_baseline(s1)  # pre-action baseline 100%
        s2 = _battle_state(dec, own_hp=55)   # dropped but still above threshold
        w.check_revision_triggers(s2, plan, []); w.update_baseline(s2)
        s3 = _battle_state(dec, own_hp=35)   # crossed threshold
        trig = w.check_revision_triggers(s3, plan, [])
        self.assertTrue(any(t.startswith("hp_below_plan_threshold") for t in trig), trig)
        w.update_baseline(s3)
        s4 = _battle_state(dec, own_hp=30)   # still below: no repeated threshold trigger
        trig2 = w.check_revision_triggers(s4, plan, [])
        self.assertFalse(any(t.startswith("hp_below_plan_threshold") for t in trig2), trig2)

    def test_catch_threshold_crossing_and_switch_verification(self) -> None:
        dec = self._env()
        w = BattleDiffWatcher()
        plan = BattlePlan(battle_id="b1", want_catch=True, catch_hp_threshold_pct=35)
        s1 = _battle_state(dec, enemy_hp=100)
        w.check_revision_triggers(s1, plan, []); w.update_baseline(s1)
        s2 = _battle_state(dec, enemy_hp=30)
        trig = w.check_revision_triggers(s2, plan, [])
        self.assertTrue(any(t.startswith("catch_hp_reached") for t in trig), trig)
        w.update_baseline(s2)
        s3 = _battle_state(dec, enemy_hp=28)   # still below, no repeated catch trigger
        self.assertFalse(any(t.startswith("catch_hp_reached") for t in w.check_revision_triggers(s3, plan, [])))

        # failed switch: asked for Pidgey (16), active stayed Squirtle (7)
        w2 = BattleDiffWatcher()
        w2.expect_switch(16)
        trig = w2.check_revision_triggers(s3, plan, [])
        self.assertTrue(any(t.startswith("switch_failed") for t in trig), trig)
        w2.expect_switch(16)
        s4 = _battle_state(dec, own_species="Pidgey")
        trig = w2.check_revision_triggers(s4, plan, [])
        self.assertIn("switch_completed", trig)

    def test_battle_stall_trigger_is_edge_triggered(self) -> None:
        dec = self._env()
        w = BattleDiffWatcher()
        plan = BattlePlan(battle_id="b1")
        s = _battle_state(dec)
        w.check_revision_triggers(s, plan, [])
        w.update_baseline(s)
        fired = []
        for turn in range(1, 10):
            trig = w.check_revision_triggers(s, plan, [])
            fired.append(any(t.startswith("battle_stall") for t in trig))
            w.update_baseline(s)
        self.assertEqual(fired, [False, False, False, True, False, False, False, True, False])

    def test_action_failure_and_periodic_refresh_triggers(self) -> None:
        dec = self._env()
        w = BattleDiffWatcher()
        plan = BattlePlan(battle_id="b1")
        s = _battle_state(dec)
        w.check_revision_triggers(s, plan, [])
        w.update_baseline(s)
        w.note_action_failure("battle_switch", "stuck")
        trig = w.check_revision_triggers(s, plan, [])
        self.assertIn("action_failed:battle_switch", trig)
        for _ in range(BattleDiffWatcher.PERIODIC_REFRESH_ACTIONS + 1):
            w.update_baseline(s)
        trig = w.check_revision_triggers(s, plan, [])
        self.assertTrue(any(t.startswith("periodic_plan_refresh") for t in trig), trig)
        w.on_plan_revised()
        self.assertEqual(w.actions_since_plan_revision, 0)


if __name__ == "__main__":
    unittest.main()


class TestV8RememberedNPCs(unittest.TestCase):
    """A quest NPC stays targetable across an already-explored room (Oak delivery loop)."""

    def _env(self):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(real_time_1x=False)
        dec = FairPlayRAMDecoder(emu, ref, sym, cfg)
        return sym, ref, emu, cfg, dec

    def test_atlas_remembers_npc_and_roundtrips(self) -> None:
        from src.semantic_atlas import SemanticAtlas, MapAtlas, map_id_of
        from src.ram_decoder import VisibleObject
        _sym, _ref, _emu, _cfg, dec = self._env()
        st = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD")
        st.visible_objects = [VisibleObject(object_id=8, x=10, y=8, facing="DOWN", gfx_id=55, kind="npc")]
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        self.assertEqual(atlas.maps[mid].npcs["8"], {"x": 10, "y": 8, "kind": "npc"})
        self.assertEqual(atlas.remembered_npc_pos(st.map_group, st.map_num, 8), (10, 8))
        raw = atlas.maps[mid].to_dict()
        self.assertEqual(raw["npcs"]["8"]["x"], 10)
        clone = MapAtlas.from_dict(raw)
        self.assertEqual(clone.npcs["8"]["y"], 8)

    def test_remembered_npc_is_a_poi_target_outside_viewport(self) -> None:
        from src.semantic_atlas import SemanticAtlas, map_id_of
        from src.ram_decoder import VisibleObject
        _sym, _ref, _emu, _cfg, dec = self._env()
        st = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_name="PalletTown_ProfessorOaksLab")
        st.visible_objects = [VisibleObject(object_id=8, x=10, y=8, facing="DOWN", gfx_id=55, kind="npc")]
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        # step away: Oak is no longer inside the live viewport
        st2 = replace(st, x=10, y=12, visible_objects=[])
        pois = atlas.build_semantic_pois(st2)
        targets = [o for o in pois.objects.values() if o.object_id == 8]
        self.assertEqual(len(targets), 1)
        self.assertTrue(targets[0].remembered)
        self.assertEqual((targets[0].x, targets[0].y), (10, 8))
        self.assertTrue(targets[0].to_prompt().get("remembered"))
        # talk records are keyed by the NPC tile (ObjectEvent slot ids shift between map loads)
        for _ in range(2):
            atlas.record_npc_talk(st.map_group, st.map_num, 8, "OAK: Hm.", caused_state_change=False, pos=(10, 8))
        self.assertGreaterEqual(atlas.maps[mid].npc_talks["10,8"]["no_progress"], 2)
        self.assertFalse([o for o in atlas.build_semantic_pois(st2).objects.values() if o.object_id == 8])
        # story progress (e.g. parcel picked up) resets the no-progress pruning
        atlas.reconcile_story_progress("sig_a")
        atlas.reconcile_story_progress("sig_b")
        self.assertEqual(atlas.maps[mid].npc_talks["10,8"]["no_progress"], 0)
        self.assertTrue([o for o in atlas.build_semantic_pois(st2).objects.values() if o.object_id == 8])

    def test_executor_forgets_remembered_npc_when_absent(self) -> None:
        from src.semantic_atlas import SemanticAtlas, map_id_of
        from src.executor_v3 import ActionExecutorV3
        from src.frame_driver import FrameDriver
        from src.symbols import SB1_POS_X, SB1_POS_Y
        import struct
        sym, _ref, emu, _cfg, dec = self._env()
        drv = FrameDriver(emu, dec, V3Config(real_time_1x=False))
        atlas = SemanticAtlas()
        ex = ActionExecutorV3(drv, atlas)
        st0 = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD")
        sb1 = struct.unpack("<I", emu.read_bytes(sym.addr("gSaveBlock1Ptr"), 4))[0]
        emu.write_bytes(sb1 + SB1_POS_X, struct.pack("<H", 7))
        emu.write_bytes(sb1 + SB1_POS_Y, struct.pack("<H", 7))
        st0 = dec.read_state()
        atlas.observe(st0)
        mid = map_id_of(st0.map_group, st0.map_num)
        atlas.maps[mid].npcs["3"] = {"x": 7, "y": 8, "kind": "npc"}
        st0 = replace(st0, visible_objects=[])
        out = ex._exec_interact_object(st0, 3, story_sig="sig1")
        self.assertIn("not here", out.summary)
        self.assertNotIn("3", atlas.maps[mid].npcs)
        ex.close()
        drv.close()

    def test_heal_candidates_put_nurse_then_cached_healer_first(self) -> None:
        from src.semantic_atlas import SemanticAtlas, MapAtlas, map_id_of
        from src.executor_v3 import ActionExecutorV3
        from src.frame_driver import FrameDriver
        from src.ram_decoder import VisibleObject
        _sym, _ref, emu, cfg, dec = self._env()
        drv = FrameDriver(emu, dec, cfg)
        atlas = SemanticAtlas()
        ex = ActionExecutorV3(drv, atlas)
        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD",
            map_group=5, map_num=4, map_name="ViridianCity_PokemonCenter_1F", x=7, y=8,
        )
        mid = map_id_of(st.map_group, st.map_num)
        ma = MapAtlas(map_id=mid, map_name=st.map_name, is_indoors=True, map_w=15, map_h=10)
        ma.npcs = {
            "1": {"x": 7, "y": 2, "kind": "npc"},   # Nurse Joy behind the north counter
            "2": {"x": 12, "y": 5, "kind": "npc"},  # PC-corner NPC (visible from the door)
            "4": {"x": 1, "y": 4, "kind": "npc"},
        }
        atlas.maps[mid] = ma
        st = replace(st, visible_objects=[VisibleObject(object_id=2, x=12, y=5, facing="DOWN", gfx_id=55, kind="npc")])
        cands = ex._heal_candidates(st)
        self.assertEqual([c[0] for c in cands][0], 1)  # topmost (nurse) first even if remembered only
        self.assertEqual(len(cands), 3)
        ex._heal_npc_by_map[mid] = 2
        self.assertEqual(ex._heal_candidates(st)[0][0], 2)  # cached successful healer wins
        ex.close()
        drv.close()

    def test_executor_walks_to_and_interacts_with_remembered_npc(self) -> None:
        from src.semantic_atlas import SemanticAtlas, map_id_of
        from src.executor_v3 import ActionExecutorV3
        from src.frame_driver import FrameDriver
        from src.ram_decoder import VisibleObject
        _sym, _ref, emu, _cfg, dec = self._env()
        drv = FrameDriver(emu, dec, V3Config(real_time_1x=False))
        atlas = SemanticAtlas()
        ex = ActionExecutorV3(drv, atlas)
        st0 = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD", x=7, y=7)
        atlas.observe(st0)
        mid = map_id_of(st0.map_group, st0.map_num)
        atlas.maps[mid].npcs["3"] = {"x": 7, "y": 10, "kind": "npc"}
        st0 = replace(st0, visible_objects=[])
        live = VisibleObject(object_id=3, x=7, y=10, facing="DOWN", gfx_id=55, kind="npc")
        seen = {}

        def fake_walk(steps, *a, **k):
            seen["steps"] = len(steps)
            arrived = replace(st0, x=7, y=9, visible_objects=[live])
            return True, "ARRIVED", arrived, len(steps), 0, None

        ex._walk_and_observe = fake_walk
        out = ex._exec_interact_object(st0, 3, story_sig="sig1")
        self.assertGreater(seen["steps"], 0)
        self.assertIn("Interacted with npc (id=3)", out.summary)
        self.assertEqual(out.target_object_id, 3)
        ex.close()
        drv.close()


class TestV8RoomExploration(unittest.TestCase):
    """Fully mapped rooms stay explorable so an out-of-view quest NPC can be found."""

    def _env(self):
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config(real_time_1x=False))
        return dec

    def test_fully_observed_map_offers_unvisited_tile_frontiers(self) -> None:
        from src.semantic_atlas import SemanticAtlas, MapAtlas, TileRecord
        dec = self._env()
        atlas = SemanticAtlas()
        ma = MapAtlas(map_id="4:3", map_name="PalletTown_ProfessorOaksLab", is_indoors=True, map_w=5, map_h=5)
        for y in range(5):
            for x in range(5):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=(x, y) not in ((2, 1), (3, 1)))
        atlas.maps["4:3"] = ma
        from src.ram_decoder import VisibleObject
        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD",
            map_group=4, map_num=3, map_name="PalletTown_ProfessorOaksLab",
            x=2, y=4, map_w=5, map_h=5,
            visible_objects=[VisibleObject(object_id=1, x=3, y=1, facing="DOWN", gfx_id=48, kind="npc")],
        )
        pois = atlas.build_semantic_pois(st)
        targets = [(f.x, f.y) for f in pois.frontiers.values()]
        self.assertIn((2, 1), targets)
        # an NPC-occupied tile can never be stepped on, so it is not offered as a frontier
        self.assertNotIn((3, 1), targets)
        ma.tiles["2,1"].visited = True
        self.assertEqual(len(atlas.build_semantic_pois(st).frontiers), 0)
        # indoor-only fallback: an outdoor map keeps its fog-of-war frontier semantics
        ma2 = MapAtlas(map_id="3:0", map_name="PalletTown", is_indoors=False, map_w=5, map_h=5)
        for y in range(5):
            for x in range(5):
                ma2.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=(x, y) != (2, 1))
        atlas.maps["3:0"] = ma2
        st_out = replace(st, map_group=3, map_num=0, map_name="PalletTown")
        self.assertEqual(len(atlas.build_semantic_pois(st_out).frontiers), 0)

    def test_raw_press_refused_while_move_learn_prompt_open(self) -> None:
        """A blind A on the forget-move cursor silently overwrites the selected (slot 1) move."""
        from src.executor_v3 import ActionExecutorV3
        from src.frame_driver import FrameDriver
        from src.semantic_atlas import SemanticAtlas, SemanticPOISet
        from tests.fake_emulator import pack_gen3_pokemon
        dec = self._env()
        drv = FrameDriver(dec.bus, dec, V3Config(real_time_1x=False))
        sym = dec.symbols
        emu = dec.bus
        atlas = SemanticAtlas()
        ex = ActionExecutorV3(drv, atlas)
        emu.set_party([pack_gen3_pokemon(7, 13, 36, 36)])
        emu.write_u8(sym.addr("gMain") + 0x439, 0x02)
        emu.write_u32(sym.addr("gMain") + 0x04, sym.addr("CB2_ShowSummaryScreenToForgetMove"))
        st = dec.read_state()
        self.assertEqual(st.ui_screen, "MOVE_LEARN")
        pois = SemanticPOISet(map_id="", map_name=st.map_name)
        out = ex.execute({"tool": "press", "button": "A"}, st, pois)
        self.assertFalse(out.ok)
        self.assertIn("learn_move_replace", out.summary)
        ex.close()
        drv.close()

    def test_newly_visited_tile_is_not_durable_progress(self) -> None:
        from src.cycle_engine import CycleEngine
        from src.memory_v3 import MemoryV3
        from src.semantic_atlas import SemanticAtlas, MapAtlas, TileRecord
        dec = self._env()
        st = replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD")
        atlas = SemanticAtlas()
        ma = MapAtlas(map_id="4:3", map_name="PalletTown_ProfessorOaksLab", is_indoors=True, map_w=3, map_h=3)
        for y in range(3):
            for x in range(3):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=False)
        atlas.maps["4:3"] = ma
        mem = MemoryV3()
        before = CycleEngine.durable_progress_vector(st, atlas, mem)
        ma.tiles["1,1"].visited = True
        after = CycleEngine.durable_progress_vector(st, atlas, mem)
        # Walking onto a never-visited tile is traversal, not campaign progress: counting it
        # reset the CycleGuard and every NPC's no_progress counter on each walk step.
        self.assertEqual(before, after)

    def test_gatehouse_entrance_map_offers_no_unvisited_tile_frontiers(self) -> None:
        """Warp corridors named *Entrance must not offer +0-tile indoor 'frontiers'."""
        from src.semantic_atlas import SemanticAtlas, MapAtlas, TileRecord
        dec = self._env()
        atlas = SemanticAtlas()
        ma = MapAtlas(
            map_id="15:0", map_name="Route2_ViridianForest_SouthEntrance",
            is_indoors=True, map_w=5, map_h=4,
        )
        for y in range(4):
            for x in range(5):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=False)
        atlas.maps["15:0"] = ma
        st = replace(
            dec.read_state(), in_game=True, ui_screen="OVERWORLD",
            map_group=15, map_num=0, map_name="Route2_ViridianForest_SouthEntrance",
            x=2, y=2, map_w=5, map_h=4, visible_objects=[],
        )
        self.assertEqual(len(atlas.build_semantic_pois(st).frontiers), 0)

    def test_unproductive_transition_and_quoted_do_not_notes_are_control_state(self) -> None:
        self.assertTrue(is_control_note("Route 2 grass_1 is unproductive; prioritize unseen frontiers for recruitment."))
        self.assertTrue(is_control_note("Avoid grass_1 on Route 2; it is flagged as unproductive. Focus on frontier tiles."))
        self.assertTrue(is_control_note(
            "Transition zone loop: Route2_ViridianForest_SouthEntrance is a gateway. Do not 'explore_frontier' here; use 'navigate_to_map'."))
        self.assertFalse(is_control_note("Route 2 tall grass has Pidgey and Rattata."))

    def test_active_failures_ignores_pre_restart_future_step_numbers(self) -> None:
        """Step numbers reset on restart; old failures must not look 'active' forever."""
        from src.memory_v3 import MemoryV3
        mem = MemoryV3()
        mem.record_failure(step=64, map_name="Route2", tool="hunt_wild_pokemon",
                           reason="CycleGuard masked hunt:3:20:grass_1")
        mem.record_failure(step=5, map_name="Route2", tool="press", reason="recent failure")
        act = mem.active_failures(current_step=10)
        self.assertEqual([f["tool"] for f in act], ["press"])
        # Once the live step counter legitimately reaches 70, the step-64 failure is recent again.
        self.assertEqual([f["tool"] for f in mem.active_failures(current_step=70)], ["hunt_wild_pokemon"])
