"""V15 structural tests: healing/PP sustain, no save reload, EXP lead rotation,
battle survival policy, and battle party-menu context overlay handling."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from src.action_schema import ActionRegistry, ActionSpec
from src.config import V3Config
from src.contracts import LiveBattleState, OwnPokemon, VisibleEnemyBattler, VisibleEnemyTeamHUD
from src.engine_v3 import AgentEngineV3
from src.goal_stack import GoalItem
from src.menu_fsms import BattleInputFSM, MenuResult
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter
from tests.test_v14_battle_truth import _battle, _mon


class TestV15(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, eng: AgentEngineV3, *, party=None, map_name="Route3", ui="OVERWORLD", battle=None, bag=None):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen=ui, map_name=map_name, battle=None)
        st.party = party or [_mon(1, "Wartortle", 24, 48, 68)]
        st.battle = battle
        st.field_locked = False
        if bag is not None:
            st.bag = bag
        return st

    def _reg(self) -> ActionRegistry:
        reg = ActionRegistry(ui_screen="BATTLE_MENU")

        def add(name, props=None, required=()):
            p = {"tool": {"const": name}}
            p.update(props or {})
            reg.add(ActionSpec(name, name, {
                "type": "object", "properties": p,
                "required": ["tool", *required], "additionalProperties": False,
            }))

        add("press", {"button": {"type": "string", "enum": ["A", "B"]}}, ("button",))
        add("battle_run")
        add("battle_switch", {"slot": {"type": "integer", "enum": [1, 2, 3, 4]}}, ("slot",))
        add("battle_move", {"slot": {"type": "integer", "enum": [1, 2, 3, 4]}}, ("slot",))
        add("battle_use_item", {"item_id": {"type": "integer", "enum": [13]}, "target_slot": {"type": "integer", "enum": [1, 2]}}, ("item_id", "target_slot"))
        add("battle_struggle")
        return reg

    # ---------------- healing / sustain ----------------
    def test_party_heal_urgent_detects_fainted_low_hp_status_and_zero_damage_pp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            healthy = [_mon(1, "Wartortle", 24, 48, 68), _mon(2, "Mankey", 5, 19, 19)]
            st = self._state(eng, party=healthy)
            self.assertFalse(eng._party_heal_urgent(st))
            # fainted party member
            st.party = [healthy[0], _mon(2, "Mankey", 5, 0, 19)]
            self.assertTrue(eng._party_heal_urgent(st))
            # low hp
            st.party = [_mon(1, "Wartortle", 24, 20, 68), healthy[1]]
            self.assertTrue(eng._party_heal_urgent(st))
            # status
            st.party = [_mon(1, "Wartortle", 24, 48, 68), replace(healthy[1], status=8)]
            self.assertTrue(eng._party_heal_urgent(st))
            # zero damaging PP (Water Gun/Bubble 0, status moves still have PP)
            st.party = [replace(healthy[0], pp=[0, 30, 0, 40]), healthy[1]]
            self.assertTrue(eng._party_heal_urgent(st))

    def test_auto_heal_override_routes_to_nearest_center_and_heals_at_center(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.atlas.maps["3:20"] = SimpleNamespace(map_name="Route3")
            eng.atlas.maps["5:4"] = SimpleNamespace(map_name="PewterCity_PokemonCenter_1F")
            eng.atlas.find_route_to_map = lambda *a, **k: [1, 2]  # type: ignore[method-assign]
            st = self._state(eng, party=[_mon(1, "Wartortle", 24, 0, 68), _mon(2, "Mankey", 5, 19, 19)])
            st.map_group, st.map_num = 3, 20
            eng.current_order = "explore_frontier frontier_17_15"
            self.assertEqual(eng._auto_heal_override(st), "navigate_to_map PewterCity_PokemonCenter_1F")
            self.assertTrue(eng.current_order.startswith("navigate_to_map "))
            self.assertEqual(eng.goals.active.kind, "heal")
            self.assertEqual(eng.goals.active.target_map, "PewterCity_PokemonCenter_1F")
            # already at healer: deterministic heal runs without any LLM goal
            eng.goals.stack = [GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="x")]
            eng.active_goal = None
            st2 = self._state(eng, party=[_mon(1, "Wartortle", 24, 48, 68), _mon(2, "Mankey", 5, 0, 19)],
                              map_name="PewterCity_PokemonCenter_1F")
            calls = []

            def fake_exec(call, state, pois, story_sig="", **kw):
                calls.append(dict(call))
                healed = replace(state, party=[_mon(1, "Wartortle", 24, 68, 68), _mon(2, "Mankey", 5, 19, 19)])
                from src.executor_v3 import ExecutionOutcome
                return ExecutionOutcome(True, "heal_party", "Party fully restored (HP, status, and PP).", healed, made_progress=True)

            eng.executor.execute = fake_exec  # type: ignore[method-assign]
            out = eng._auto_heal_step(st2, SemanticPOISet(map_id="5:4", map_name=st2.map_name), "")
            self.assertIsNotNone(out)
            self.assertEqual(calls, [{"tool": "heal_party"}])

    # ---------------- no state reload / autosave hygiene ----------------
    def test_hard_stuck_ledger_never_reloads_game_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.config = replace(eng.config, stuck_hard_steps=1)
            eng.step_count = 10
            eng._last_progress_step = 0
            eng.current_order = "explore_frontier x"
            st = self._state(eng, party=[_mon(1, "Wartortle", 24, 68, 68)])
            calls = {"load": 0}
            orig_load = eng.bus.load_state
            eng.bus.load_state = lambda *a, **k: calls.__setitem__("load", calls["load"] + 1) or True  # type: ignore[method-assign]
            rolled = eng._check_stuck_ledger(st)
            self.assertFalse(rolled)
            self.assertEqual(calls["load"], 0)
            self.assertEqual(eng.current_order, "")

    def test_autosave_skips_battle_menus_and_hurt_party(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            saved = {"n": 0}
            eng.bus.save_state = lambda *a, **k: saved.__setitem__("n", saved["n"] + 1) or True  # type: ignore[method-assign]
            healthy = self._state(eng, party=[_mon(1, "Wartortle", 24, 68, 68)])
            eng._maybe_autosave(healthy, force=True)
            self.assertEqual(saved["n"], 1)
            hurt = self._state(eng, party=[_mon(1, "Wartortle", 24, 20, 68)])
            eng._maybe_autosave(hurt, force=True)
            self.assertEqual(saved["n"], 1)
            menu = self._state(eng, party=[_mon(1, "Wartortle", 24, 68, 68)], ui="BATTLE_TEXT")
            eng._maybe_autosave(menu, force=True)
            self.assertEqual(saved["n"], 1)
            battle = self._state(eng, party=[_mon(1, "Wartortle", 24, 68, 68)], battle=_battle((1,)))
            eng._maybe_autosave(battle, force=True)
            self.assertEqual(saved["n"], 1)

    # ---------------- EXP sharing / lead rotation ----------------
    def test_lead_rotation_swaps_overleveled_lead_for_lowest_healthy_bench(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            party = [
                _mon(1, "Wartortle", 24, 60, 68),
                _mon(2, "Mankey", 5, 19, 19),
                _mon(3, "Spearow", 3, 15, 15),
            ]
            st = self._state(eng, party=party)
            # V15 gate: unknown map => no rotation; observed safe wild ceiling L3 allows Spearow L3.
            self.assertIsNone(eng._auto_lead_rotation_step(st, SemanticPOISet(map_id="3:20", map_name="Route3"), ""))
            eng.memory.seen_wild_max_level_by_map["Route3"] = 3
            captured = []
            from src.executor_v3 import ExecutionOutcome

            def fake_exec(call, state, pois, story_sig="", **kw):
                captured.append(dict(call))
                swapped = [state.party[2], state.party[1], state.party[0]]
                return ExecutionOutcome(True, "set_party_lead", "Swapped Spearow into lead.", replace(state, party=swapped), made_progress=True)

            eng.executor.execute = fake_exec  # type: ignore[method-assign]
            out = eng._auto_lead_rotation_step(st, SemanticPOISet(map_id="3:20", map_name="Route3"), "")
            self.assertIsNotNone(out)
            self.assertEqual(captured, [{"tool": "set_party_lead", "slot": 3}])
            self.assertTrue(eng._training_needed(st))
            # balanced party -> no rotation
            balanced = self._state(eng, party=[_mon(1, "Wartortle", 12, 60, 68), _mon(2, "Mankey", 10, 19, 19)])
            self.assertFalse(eng._training_needed(balanced))
            self.assertIsNone(eng._auto_lead_rotation_step(balanced, SemanticPOISet(map_id="3:20", map_name="Route3"), ""))
            # candidate below observed wild ceiling -> never rotate a weak lead into stronger wilds
            eng._last_lead_rotate_step = -999
            weak = self._state(eng, party=[_mon(1, "Wartortle", 24, 60, 68), _mon(2, "Mankey", 5, 19, 19)])
            eng.memory.seen_wild_max_level_by_map["Route3"] = 9
            self.assertIsNone(eng._auto_lead_rotation_step(weak, SemanticPOISet(map_id="3:20", map_name="Route3"), ""))

    # ---------------- battle survival policy ----------------
    def test_wild_battle_with_no_damaging_pp_and_weak_bench_flees(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = replace(_mon(1, "Wartortle", 24, 60, 68), move_ids=[45, 0, 0, 0], pp=[30, 0, 0, 0], moves=["Tail Whip", "-", "-", "-"])
            bench = _mon(2, "Mankey", 5, 19, 19)
            batt = _battle((1,))
            batt.visible_enemies[0].level = 11
            st = self._state(eng, ui="BATTLE_ACTION", party=[active, bench], battle=batt)
            eng.rom_ref.move_info = lambda mid: SimpleNamespace(is_status=(int(mid) == 45))  # type: ignore[method-assign]
            act = eng._battle_safety_override(st, self._reg())
            self.assertEqual(act, {"tool": "battle_run"})

    def test_trainer_no_damaging_pp_switches_to_only_damaging_bench(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = replace(_mon(1, "Wartortle", 24, 60, 68), move_ids=[45, 0, 0, 0], pp=[30, 0, 0, 0], moves=["Tail Whip", "-", "-", "-"])
            bench = _mon(2, "Mankey", 5, 19, 19)
            batt = replace(_battle((1,)), battle_type="TRAINER")
            batt.visible_enemies[0].level = 11
            st = self._state(eng, ui="BATTLE_ACTION", party=[active, bench], battle=batt)
            eng.rom_ref.move_info = lambda mid: SimpleNamespace(is_status=(int(mid) == 45))  # type: ignore[method-assign]
            act = eng._battle_safety_override(st, self._reg())
            self.assertEqual(act, {"tool": "battle_switch", "slot": 2})

    def test_refuses_switch_to_status_only_mon_while_active_can_attack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = _mon(2, "Mankey", 5, 19, 19)  # has Scratch
            status_only = replace(_mon(1, "Wartortle", 24, 57, 68), move_ids=[45, 0, 0, 0], pp=[30, 0, 0, 0], moves=["Tail Whip", "-", "-", "-"])
            st = self._state(eng, ui="BATTLE_ACTION", party=[status_only, active], battle=_battle((2,)))
            eng.rom_ref.move_info = lambda mid: SimpleNamespace(is_status=(int(mid) == 45))  # type: ignore[method-assign]
            out = eng._sanitize_battle_action(st, {"tool": "battle_switch", "slot": 1})
            self.assertEqual(out, {"tool": "battle_move", "slot": 1})
            # switching to a damaging target is allowed untouched
            self.assertEqual(eng._sanitize_battle_action(st, {"tool": "battle_switch", "slot": 2}), {"tool": "battle_switch", "slot": 2})
            # after 2 tactical switches in one battle, further switching is refused -> attack
            eng._battle_switch_count = 2
            self.assertEqual(eng._sanitize_battle_action(st, {"tool": "battle_switch", "slot": 1}), {"tool": "battle_move", "slot": 1})

    def test_forced_switch_prefers_damaging_attacker_over_status_only_high_level(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            status_only = replace(_mon(1, "Wartortle", 24, 60, 68), move_ids=[45, 0, 0, 0], pp=[30, 0, 0, 0], moves=["Tail Whip", "-", "-", "-"])
            bench = _mon(2, "Mankey", 5, 19, 19)
            dead = _mon(3, "Rattata", 2, 0, 13)
            st = self._state(eng, ui="PARTY_MENU", party=[status_only, bench, dead], battle=_battle((3,)))
            eng.rom_ref.move_info = lambda mid: SimpleNamespace(is_status=(int(mid) == 45))  # type: ignore[method-assign]
            self.assertEqual(eng._pick_forced_switch(st).slot, 2)

    def test_wild_battle_outmatched_active_flees(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = _mon(1, "Mankey", 5, 19, 19)
            st = self._state(eng, ui="BATTLE_ACTION", party=[active], battle=_battle((1,), enemy_hp=100))
            st.battle.visible_enemies[0].level = 11
            act = eng._battle_safety_override(st, self._reg())
            self.assertEqual(act, {"tool": "battle_run"})

    def test_low_hp_switches_to_safe_pivot_then_uses_potion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            active = _mon(1, "Wartortle", 24, 15, 68)  # 22%
            bench = _mon(2, "Mankey", 10, 24, 25)
            st = self._state(eng, ui="BATTLE_ACTION", party=[active, bench], battle=replace(_battle((1,)), battle_type="TRAINER"))
            eng.advisor.build_advisory = lambda *a, **k: {  # type: ignore[method-assign]
                "active_own": {"incoming_threat": {"ko_risk": "OHKO_RISK"}},
                "bench_matchups": [{"slot": 2, "switch_safety": "SAFE_PIVOT", "best_move": "Scratch (1x ~50%)"}],
            }
            act = eng._battle_safety_override(st, self._reg())
            self.assertEqual(act, {"tool": "battle_switch", "slot": 2})
            # no safe pivot + potion in bag -> battle_use_item; trainer battle (no run)
            st2 = self._state(eng, ui="BATTLE_ACTION", party=[active], battle=replace(_battle((1,)), battle_type="TRAINER"))
            st2.bag = SimpleNamespace(items=[SimpleNamespace(item_id=13, name="Potion", qty=2)], berry_pouch=[], poke_balls=[])
            act2 = eng._battle_safety_override(st2, self._reg())
            self.assertEqual(act2, {"tool": "battle_use_item", "item_id": 13, "target_slot": 1})

    # ---------------- battle party menu overlay/timing ----------------
    def test_battle_party_display_order_is_raw_party_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            # FRLG swaps gPlayerParty on switch (deployed mon at slot1) and the battle
            # party menu displays raw order; target Rattata slot3 is visual row 3.
            st = self._state(eng, party=[_mon(1, "Mankey", 5, 0, 19), _mon(2, "Wartortle", 24, 60, 68), _mon(3, "Rattata", 2, 13, 13), _mon(4, "Spearow", 3, 15, 15)], battle=_battle((1,)))
            self.assertEqual(BattleInputFSM._battle_display_order(st), [1, 2, 3, 4])
            self.assertEqual(BattleInputFSM._battle_display_order(st).index(3) + 1, 3)

    def test_party_context_overlay_is_closed_before_navigation(self) -> None:
        class _FakeDriver:
            def __init__(self, st):
                self.st = st
                self.b_presses = 0
                self.down_presses = 0
                self.decoder = SimpleNamespace(read_state=lambda: self.st)

            def _advance_one_frame(self):
                return None

            def tap_button(self, btn, predicate=None, max_frames=24):
                if btn == "B":
                    self.b_presses += 1
                    if self.st.dialogue:
                        self.st = replace(self.st, dialogue="")
                elif btn == "DOWN":
                    self.down_presses += 1
                    self.st = replace(self.st, party_menu_slot=min(3, self.st.party_menu_slot + 1))
                return True, self.st

        st = replace(
            self._engine(tempfile.mkdtemp()).decoder.read_state(),
            in_game=True, ui_screen="PARTY_MENU", map_name="Route3",
            dialogue="Do what with this PKMN?", party_menu_slot=0,
        )
        st.party = [_mon(i, f"M{i}", 10, 20) for i in range(1, 4)]
        st.battle = _battle((1,))
        drv = _FakeDriver(st)
        from src.menu_fsms import PartyMenuFSM
        fsm = PartyMenuFSM(drv)  # type: ignore[arg-type]
        res = fsm.navigate_to_slot(3)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(drv.b_presses, 1)
        self.assertEqual(res.state.party_menu_slot, 2)

    def test_execute_switch_survives_delayed_context_menu_open(self) -> None:
        """Fault injection: pressing A on slot opens SHIFT/SEND OUT menu delayed ~20 frames.
        Old code's immediate second A was dropped and left the overlay open; new code waits."""
        class _DelayedDriver:
            def __init__(self, st):
                self.st = st
                self.frames = 0
                self.overlay = bool(getattr(st, "dialogue", ""))
                self.overlay_ready = 0
                self.decoder = SimpleNamespace(read_state=lambda: self.st)

            def _advance_one_frame(self):
                self.frames += 1

            def wait_until(self, predicate, max_frames=90):
                for _ in range(max_frames):
                    if predicate(self.st):
                        return True, self.st
                    self._advance_one_frame()
                    self._refresh()
                return predicate(self.st), self.st

            def _refresh(self):
                if self.overlay and self.frames >= self.overlay_ready:
                    pass
                if self.st.ui_screen == "BATTLE_ACTION":
                    return
                dlg = "Do what with this PKMN?" if self.overlay else ""
                self.st = replace(self.st, dialogue=dlg)

            def tap_button(self, btn, predicate=None, max_frames=24):
                self.frames += 1
                self._refresh()
                if self.overlay:
                    if self.frames < self.overlay_ready:
                        pass  # key dropped while menu opens
                    elif btn == "A":
                        self.overlay = False
                        self.st = replace(self.st, ui_screen="BATTLE_ACTION", dialogue="")
                    elif btn == "B":
                        self.overlay = False
                        self._refresh()
                else:
                    if btn == "DOWN":
                        self.st = replace(self.st, party_menu_slot=min(2, self.st.party_menu_slot + 1))
                    elif btn == "UP":
                        self.st = replace(self.st, party_menu_slot=max(0, self.st.party_menu_slot - 1))
                    elif btn == "B":
                        self.st = replace(self.st, ui_screen="BATTLE_ACTION")
                    elif btn == "A":
                        self.overlay = True
                        self.overlay_ready = self.frames + 20
                        self._refresh()
                if predicate is not None:
                    return self.wait_until(predicate, max_frames=max_frames)
                return True, self.st

        st = replace(
            self._engine(tempfile.mkdtemp()).decoder.read_state(),
            in_game=True, ui_screen="PARTY_MENU", map_name="Route3",
            dialogue="Do what with this PKMN?", party_menu_slot=0,
        )
        st.party = [_mon(i, f"M{i}", 10, 20) for i in range(1, 4)]
        st.battle = _battle((1,))
        drv = _DelayedDriver(st)
        fsm = BattleInputFSM(drv)  # type: ignore[arg-type]
        fsm.party_fsm = type("_P", (), {"navigate_to_slot": lambda self2, slot: MenuResult(True, "OK", "nav", drv.st), "_party_context_menu_open": lambda self2, s: "do what with this" in str(getattr(s, "dialogue", "")).lower()})()  # type: ignore[assignment]
        # bypass action-menu open; simulate already-open party menu (forced switch context).
        res = fsm.execute_switch(3)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(res.state.ui_screen, "BATTLE_ACTION")


if __name__ == "__main__":
    unittest.main()
