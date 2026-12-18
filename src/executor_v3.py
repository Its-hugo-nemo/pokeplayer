"""V3 Symbolic POI ActionExecutor with Wild Encounter Patrol & Async Overlap."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .frame_driver import FrameDriver
from .menu_fsms import (
    BagMenuFSM,
    BattleInputFSM,
    HealPartyFSM,
    MoveLearnFSM,
    NamingFSM,
    PartyMenuFSM,
    PCStorageFSM,
    ShopFSM,
    _unwind_to_overworld,
    settle_screen,
    unwind_to_battle_action,
)
from .ram_decoder import GameStateV2
from .semantic_atlas import (
    BORDER_DIR_TO_STEP,
    DIRS,
    PathStep,
    SemanticAtlas,
    SemanticPOISet,
    WildPatchPOI,
    map_id_of,
)


@dataclass
class ExecutionOutcome:
    ok: bool
    tool: str
    summary: str
    state: GameStateV2
    made_progress: bool = False
    dialogue_seen: str = ""
    target_object_id: Optional[int] = None
    target_xy: Optional[Tuple[int, int]] = None
    used_edge_key: Optional[str] = None
    failed_edge_key: Optional[str] = None
    overlap_future: Optional[Future] = None
    came_from_map: str = ""  # map name of the last hop origin (multi-hop navigate arrivals)


class ActionExecutorV3:
    """Deterministic V3 executor resolving symbolic POIs to 1x FrameDriver & MenuFSM routines."""

    MAX_STEPS_PER_MACRO = 24

    def __init__(self, driver: FrameDriver, atlas: SemanticAtlas) -> None:
        self.driver = driver
        self.atlas = atlas
        self.party_fsm = PartyMenuFSM(driver)
        self.bag_fsm = BagMenuFSM(driver)
        self.move_learn_fsm = MoveLearnFSM(driver)
        self.heal_fsm = HealPartyFSM(driver)
        self.shop_fsm = ShopFSM(driver)
        self.pc_fsm = PCStorageFSM(driver)
        self.battle_fsm = BattleInputFSM(driver)
        self.naming_fsm = NamingFSM(driver)
        self._last_walk_target_xy: Optional[Tuple[int, int]] = None
        self._walk_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v3-walk-ov")
        self._heal_npc_by_map: Dict[str, int] = {}

    def close(self) -> None:
        self._walk_pool.shutdown(wait=False)

    def _can_surf(self, state: GameStateV2) -> bool:
        if state.is_surfing:
            return True
        if "Soul" not in state.progression.badges:
            return False
        return any(m.strip().lower() == "surf" for p in state.party for m in p.moves)

    def _walk_and_observe(
        self,
        steps: List[PathStep],
        max_steps: Optional[int] = None,
        walk_overlap_fn: Optional[Callable[[], Any]] = None,
    ) -> Tuple[bool, str, GameStateV2, int, int, Optional[Future]]:
        total_new_tiles = 0
        done = 0
        self._last_walk_target_xy = None
        st = self.driver.decoder.read_state()
        limit = max_steps if max_steps is not None else self.MAX_STEPS_PER_MACRO
        clipped = steps[:limit]
        ov_fut: Optional[Future] = None
        if walk_overlap_fn is not None and len(clipped) >= 14:
            ov_fut = self._walk_pool.submit(walk_overlap_fn)

        for step in clipped:
            res = self.driver.walk_step(step)
            st = res.state
            done += res.steps_completed
            if st.in_game and not st.in_battle:
                total_new_tiles += self.atlas.observe(st)
            if res.reason != "ARRIVED":
                self._last_walk_target_xy = step.target_xy
                return res.reached, res.reason, st, done, total_new_tiles, ov_fut
        return True, "ARRIVED", st, done, total_new_tiles, ov_fut

    def _face_and_tap_a(self, face_dir: str) -> GameStateV2:
        # Unconditionally hold face_dir for 10f (Gen 3 requires >=8f to turn reliably; target tile is solid).
        _, st = self.driver.press_and_wait([face_dir], hold_frames=10, release_frames=6, max_frames=24)
        _, st = self.driver.tap_button(
            "A",
            predicate=lambda s: s.field_locked or bool(s.dialogue) or s.ui_screen != "OVERWORLD",
            max_frames=45,
        )
        return st

    def _drain_scripted_dialogue(
        self,
        st: GameStateV2,
        pre_dialogue: str = "",
        max_pages: int = 12,
    ) -> Tuple[GameStateV2, str]:
        """Drain strictly non-choice NPC/cutscene dialogue triggered on FIELD_LOCKED."""
        pre_clean = " ".join((pre_dialogue or "").split()).strip()
        pages: List[str] = []

        def _capture(cur_dlg: str) -> bool:
            clean = " ".join((cur_dlg or "").split()).strip()
            if not clean:
                return False
            if not pages and pre_clean and clean == pre_clean:
                return False
            if not pages or clean != pages[-1]:
                pages.append(clean)
            return True

        def _looks_choice(txt: str) -> bool:
            low = (txt or "").strip().lower()
            if not low:
                return False
            if low.startswith("what will ") and low.endswith("do?"):
                return False
            return "?" in low or any(
                w in low for w in (" yes", " no", "which ", "choose", "buy", "sell", "heal", "deposit", "withdraw")
            )

        if st.field_locked and not st.in_battle and st.ui_screen == "OVERWORLD":
            if not _capture(st.dialogue):
                _, st = self.driver.wait_until(
                    lambda s: (
                        not s.field_locked
                        or s.in_battle
                        or s.ui_screen != "OVERWORLD"
                        or (" ".join((s.dialogue or "").split()).strip() not in ("", pre_clean))
                    ),
                    max_frames=45,
                )
                _capture(st.dialogue)

        for _ in range(max_pages):
            if not st.field_locked or st.in_battle or st.ui_screen != "OVERWORLD":
                break
            if _looks_choice(st.dialogue):
                break
            _, st = self.driver.tap_button("A", max_frames=36)
            _capture(st.dialogue)

        return st, " ".join(pages)[:240]

    def execute(
        self,
        call: Dict[str, Any],
        state: GameStateV2,
        pois: SemanticPOISet,
        story_sig: str = "",
        post_heal_overlap: Optional[Callable[[], Any]] = None,
        walk_overlap_fn: Optional[Callable[[], Any]] = None,
    ) -> ExecutionOutcome:
        tool = str(call.get("tool") or "")

        if tool == "wait_evolution":
            # Evolution animation ignores A (only B cancels), while the completion
            # text box waits indefinitely for an A press to exit CB2_EvolutionScene.
            ok, st = self.driver.wait_until(lambda s: s.ui_screen != "EVOLUTION", max_frames=240)
            for _ in range(8):
                if ok:
                    break
                ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "EVOLUTION", max_frames=45)
            return ExecutionOutcome(ok, tool, "Evolution finished." if ok else "Evolution timed out.", st, made_progress=ok)

        if tool == "enter_name":
            res = self.naming_fsm.enter_name(str(call.get("name") or "RED")[:7])
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "accept_default_name":
            _, st = self.driver.tap_button("START", max_frames=24)
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "NAMING", max_frames=90)
            return ExecutionOutcome(ok, tool, "Accepted default name.", st, made_progress=ok)

        if tool == "learn_move_replace":
            res = self.move_learn_fsm.decide("replace", int(call["replace_slot"]))
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "skip_new_move":
            res = self.move_learn_fsm.decide("skip", None)
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "press":
            # A raw press on the learn/forget cursor silently overwrites whichever move is
            # selected (default slot 1) — never let a blind press decide a move replacement.
            cur = settle_screen(self.driver, ("MOVE_LEARN",), max_frames=12, confirm_frames=2)
            if cur.ui_screen == "MOVE_LEARN":
                return ExecutionOutcome(
                    False,
                    tool,
                    "Move-learn prompt is open; a blind press would overwrite a move — "
                    "use learn_move_replace or skip_new_move.",
                    cur,
                    made_progress=False,
                )
            btn = str(call.get("button") or "A").upper()
            _, st = self.driver.tap_button(btn, max_frames=42)
            return ExecutionOutcome(True, tool, f"Pressed {btn}.", st, made_progress=True)

        # V16 semantic dialogue/prompt intents (no raw button tools exposed to the model)
        if tool in ("advance_dialogue", "confirm_prompt", "battle_continue"):
            prev = state.dialogue
            _, st = self.driver.tap_button("A", max_frames=42)
            changed = (st.ui_screen != state.ui_screen) or (st.dialogue != prev)
            detail = "Advanced dialogue/prompt." if changed else "A did not change the screen or dialogue."
            return ExecutionOutcome(changed or st.ui_screen != state.ui_screen, tool, detail, st, made_progress=changed)

        if tool == "decline_prompt":
            prev = state.dialogue
            _, st = self.driver.tap_button("B", max_frames=42)
            changed = (st.ui_screen != state.ui_screen) or (st.dialogue != prev)
            detail = "Declined/cancelled prompt." if changed else "B did not change the screen or dialogue."
            return ExecutionOutcome(changed or st.ui_screen != state.ui_screen, tool, detail, st, made_progress=changed)

        if tool == "close_menu":
            if state.in_battle:
                st = state
                for _ in range(4):
                    if st.ui_screen not in ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN"):
                        break
                    _, st = self.driver.tap_button("B", max_frames=60)
                ok = st.ui_screen not in ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN")
                return ExecutionOutcome(ok, tool, "Closed incidental battle menu." if ok else f"Could not close menu ({st.ui_screen}).", st, made_progress=ok)
            st = state
            for _ in range(4):
                if st.ui_screen not in ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN"):
                    break
                _, st = self.driver.tap_button("B", max_frames=60)
            ok = st.ui_screen == "OVERWORLD" or st.in_battle
            return ExecutionOutcome(ok, tool, "Closed incidental menu." if ok else f"Could not close menu ({st.ui_screen}).", st, made_progress=ok)

        # Battle Tools
        if tool == "battle_move":
            slot = int(call["slot"])
            tstr = str(call.get("target") or "enemy_1")
            tidx = 1 if tstr.endswith("_3") else 0
            res = self.battle_fsm.execute_move(slot, target_index=tidx)
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "battle_struggle":
            res = self.battle_fsm.execute_struggle()
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "battle_switch":
            slot = int(call["slot"])
            expected = state.party[slot - 1] if 1 <= slot <= len(state.party) else None
            res = self.battle_fsm.execute_switch(slot, expected_mon=expected)
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "cancel_switch":
            ok, st = self.driver.tap_button(
                "B",
                predicate=lambda s: s.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "OVERWORLD"),
                max_frames=120,
            )
            if st.ui_screen == "PARTY_MENU":
                ok, st = self.driver.tap_button(
                    "B",
                    predicate=lambda s: s.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "OVERWORLD"),
                    max_frames=90,
                )
            exited = st.ui_screen != "PARTY_MENU"
            if exited:
                return ExecutionOutcome(True, tool, "Cancelled optional switch.", st, made_progress=True)
            # B cannot cancel a FORCED switch menu. Escalate instead of looping B forever:
            # switch in the highest-level healthy party mon that is not the active one.
            fresh = self.driver.decoder.read_state()
            active_slots = set()
            if fresh.battle is not None:
                try:
                    active_slots = set(int(x) for x in (fresh.battle.active_own_slots or []))
                except Exception:
                    active_slots = set()
            alive = [p for p in fresh.party if p.hp > 0 and not getattr(p, "is_egg", False)]
            cands = [p for p in alive if p.slot not in active_slots] or alive
            if cands:
                tgt = max(cands, key=lambda p: (p.level, p.hp, -p.slot))
                res = self.battle_fsm.execute_switch(tgt.slot, expected_mon=tgt)
                if res.ok:
                    return ExecutionOutcome(
                        True, "battle_switch",
                        f"B could not cancel switch; forced switch to slot {tgt.slot} ({tgt.species}).",
                        res.state, made_progress=True,
                    )
                return ExecutionOutcome(False, tool, f"Still in {st.ui_screen} after B; fallback switch failed: {res.detail}", res.state)
            return ExecutionOutcome(False, tool, f"Still in {st.ui_screen} after B and no healthy bench Pokemon.", st)

        if tool == "battle_catch":
            self.battle_fsm.ensure_action_menu()
            res = self.bag_fsm.use_item("poke_balls", int(call["ball_item_id"]))
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "battle_use_item":
            iid = int(call["item_id"])
            tslot = int(call["target_slot"])
            pocket = "berry_pouch" if any(it.item_id == iid for it in state.bag.berry_pouch) else "items"
            self.battle_fsm.ensure_action_menu()
            res = self.bag_fsm.use_item(pocket, iid, target_slot=tslot)
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "battle_run":
            res = self.battle_fsm.execute_run()
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "safari_action":
            res = self.battle_fsm.execute_safari(str(call["action"]))
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        # Shop Tools
        if tool == "open_shop":
            return self._exec_open_shop(state)

        if tool == "shop_buy":
            iid = int(call["item_id"])
            qty = int(call.get("qty", 1))
            ref = getattr(self.driver.decoder, "rom_ref", None)
            price = 0
            if ref is not None and iid in getattr(ref, "items", {}):
                price = int(ref.items[iid].price)
            if price > 0:
                cap = max(0, int(state.progression.money) // price)
                if cap <= 0:
                    return ExecutionOutcome(
                        False, tool,
                        f"Cannot afford item {iid} (${price}) with ${state.progression.money}; buy something cheaper or leave.",
                        state, made_progress=False,
                    )
                # Clamp to what the wallet covers so the prompt never asks for an
                # impossible quantity (which fails forever with the money unchanged).
                qty = max(1, min(qty, cap, 10))
            res = self.shop_fsm.buy_item(iid, qty)
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "exit_shop":
            res = self.shop_fsm.exit_shop()
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        # Overworld Symbolic POI Tools
        if tool == "explore_frontier":
            f = pois.frontiers.get(str(call["poi_id"]))
            if f is None:
                return ExecutionOutcome(False, tool, f"Unknown frontier {call['poi_id']}.", state)
            return self._exec_explore_frontier(state, f.x, f.y, story_sig, walk_overlap_fn)

        if tool == "enter_door":
            d = pois.doors.get(str(call["poi_id"]))
            if d is None:
                return ExecutionOutcome(False, tool, f"Unknown door {call['poi_id']}.", state)
            return self._exec_enter_door(state, d.x, d.y, story_sig, walk_overlap_fn)

        if tool == "cross_border":
            return self._exec_cross_border(state, str(call["direction"]).upper(), story_sig, walk_overlap_fn)

        if tool == "navigate_to_map":
            return self._exec_navigate_to(state, str(call["map_name"]), story_sig, walk_overlap_fn)

        if tool == "read_sign":
            sg = pois.signs.get(str(call["poi_id"]))
            if sg is None:
                return ExecutionOutcome(False, tool, f"Unknown sign {call['poi_id']}.", state)
            return self._exec_read_sign(state, sg.x, sg.y, story_sig)

        if tool == "interact_poi":
            obj = pois.objects.get(str(call["poi_id"]))
            if obj is None:
                return ExecutionOutcome(False, tool, f"Unknown POI {call['poi_id']}.", state)
            return self._exec_interact_object(state, obj.object_id, story_sig)

        if tool == "hunt_wild_pokemon":
            patch = pois.wild_patches.get(str(call["poi_id"]))
            if patch is None:
                return ExecutionOutcome(False, tool, f"Unknown wild patch {call['poi_id']}.", state)
            return self._exec_hunt_wild_pokemon(state, patch)

        if tool == "heal_party":
            return self._exec_heal_party(state, post_heal_overlap=post_heal_overlap)

        if tool == "set_party_lead":
            res = self.party_fsm.swap_party_lead(int(call["slot"]))
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "teach_tm_hm":
            res = self.bag_fsm.use_item("tm_case", int(call["item_id"]), target_slot=int(call["party_slot"]))
            return ExecutionOutcome(res.ok, tool, res.detail, res.state, made_progress=res.ok)

        if tool == "use_field_move":
            return self._exec_field_move(state, str(call["move"]).lower(), str(call.get("fly_city") or ""))

        if tool == "pc_deposit":
            return self._exec_pc_op(state, "deposit", party_slot=int(call["party_slot"]))

        if tool == "pc_withdraw":
            return self._exec_pc_op(state, "withdraw", box=int(call["box"]), box_slot=int(call["slot"]))

        return ExecutionOutcome(False, tool, f"Unhandled tool '{tool}'.", state)

    def _exec_explore_frontier(
        self,
        state: GameStateV2,
        tx: int,
        ty: int,
        story_sig: str,
        walk_overlap_fn: Optional[Callable[[], Any]],
    ) -> ExecutionOutcome:
        ma = self.atlas.maps.get(map_id_of(state.map_group, state.map_num))
        path = self.atlas.find_local_path(
            state.map_group, state.map_num, (state.x, state.y), (tx, ty),
            can_surf=self._can_surf(state), visible_objects=state.visible_objects, avoid_warp_tiles=True,
        )
        if path is None:
            path = self.atlas.find_local_path(
                state.map_group, state.map_num, (state.x, state.y), (tx, ty),
                can_surf=self._can_surf(state), visible_objects=state.visible_objects, avoid_warp_tiles=False,
            )
        if path is None:
            return ExecutionOutcome(False, "explore_frontier", f"Frontier ({tx},{ty}) unreachable.", state)
        if not path:
            for dname, (dx, dy) in DIRS.items():
                nx, ny = state.x + dx, state.y + dy
                if ma is None or f"{nx},{ny}" not in ma.tiles:
                    res = self.driver.walk_step(PathStep(dname, (nx, ny)))
                    nt = self.atlas.observe(res.state) if res.state.in_game and not res.state.in_battle else 0
                    return ExecutionOutcome(res.reached or nt > 0, "explore_frontier", f"Probed {dname} (+{nt} tiles).", res.state, made_progress=(res.reached or nt > 0))
            return ExecutionOutcome(False, "explore_frontier", f"Already at ({tx},{ty}).", state)

        ok, reason, st, steps_done, new_tiles, ov_fut = self._walk_and_observe(path, walk_overlap_fn=walk_overlap_fn)
        if reason == "FIELD_LOCKED" or st.field_locked:
            blocker_xy = self._last_walk_target_xy
            st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
            map_changed = (st.map_group, st.map_num) != (state.map_group, state.map_num)
            pushed_back = (not map_changed) and (not st.in_battle) and (st.x, st.y) == (state.x, state.y)
            if (not map_changed) and (not st.in_battle) and dlg and blocker_xy is not None and (st.x, st.y) != blocker_xy:
                self.atlas.record_conditional_blocker(state.map_group, state.map_num, blocker_xy, "npc_roadblock", dlg, story_sig)
            summary = f"Stopped by NPC/event at ({st.x},{st.y}) saying: '{dlg[:140]}'" if dlg else f"Walked {steps_done} steps [FIELD_LOCKED, +{new_tiles} tiles]."
            return ExecutionOutcome(True, "explore_frontier", summary, st, made_progress=(not pushed_back) and (new_tiles > 0 or map_changed or st.in_battle), dialogue_seen=dlg, overlap_future=ov_fut)
        prog = steps_done > 0 or new_tiles > 0 or reason in ("MAP_CHANGED", "BATTLE_STARTED")
        return ExecutionOutcome(ok or prog, "explore_frontier", f"Walked {steps_done} steps toward ({tx},{ty}) [{reason}, +{new_tiles} tiles].", st, made_progress=prog, overlap_future=ov_fut)

    def _exec_enter_door(
        self,
        state: GameStateV2,
        wx: int,
        wy: int,
        story_sig: str,
        walk_overlap_fn: Optional[Callable[[], Any]],
    ) -> ExecutionOutcome:
        prev_g, prev_n = state.map_group, state.map_num
        edge_key = f"warp:{wx},{wy}"
        path = self.atlas.find_local_path(
            prev_g, prev_n, (state.x, state.y), (wx, wy),
            can_surf=self._can_surf(state), visible_objects=state.visible_objects, avoid_warp_tiles=True,
        )
        if path is None:
            return ExecutionOutcome(False, "enter_door", f"Door ({wx},{wy}) unreachable.", state, failed_edge_key=edge_key)

        ok, reason, st, steps_done, new_tiles, ov_fut = self._walk_and_observe(path, max_steps=48, walk_overlap_fn=walk_overlap_fn)
        if reason == "MAP_CHANGED" or (st.map_group, st.map_num) != (prev_g, prev_n):
            enter_dir = path[-1].direction if path else None
            self.atlas.observe(st)
            self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=enter_dir)
            return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
        if reason == "BATTLE_STARTED":
            return ExecutionOutcome(True, "enter_door", "Battle started while approaching door.", st, made_progress=True, overlap_future=ov_fut)
        if st.in_battle:
            return ExecutionOutcome(True, "enter_door", "Battle started while approaching door.", st, made_progress=True, overlap_future=ov_fut)

        # Standing on warp tile or animated door fade locked
        if (st.x, st.y) == (wx, wy) or st.field_locked:
            ok_w, st = self.driver.wait_for_warp_settlement(prev_g, prev_n, max_frames=120)
            if ok_w and (st.map_group, st.map_num) != (prev_g, prev_n):
                enter_dir = path[-1].direction if path else None
                self.atlas.observe(st)
                self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=enter_dir)
                return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
            if st.field_locked:
                st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
                if (st.map_group, st.map_num) != (prev_g, prev_n):
                    self.atlas.observe(st)
                    self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP")
                    return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                if dlg or (st.x, st.y) == (wx, wy):
                    # FRLG exit warps print a route notice ("LEAVING VIRIDIAN FOREST /
                    # PEWTER CITY AHEAD") and then warp a few frames after the text closes.
                    # Wait for that transition before calling the door locked.
                    ok_w2, st2 = self.driver.wait_for_warp_settlement(prev_g, prev_n, max_frames=150)
                    if ok_w2 and (st2.map_group, st2.map_num) != (prev_g, prev_n):
                        st = st2
                        self.atlas.observe(st)
                        self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP")
                        return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                    if st2.field_locked:
                        st = st2
                if dlg and st.field_locked:
                    self.atlas.record_conditional_blocker(prev_g, prev_n, (wx, wy), "locked_door", dlg, story_sig)
                    return ExecutionOutcome(False, "enter_door", f"Door ({wx},{wy}) locked: '{dlg[:120]}'", st, made_progress=False, dialogue_seen=dlg, overlap_future=ov_fut)

        # V10: a scripted text/battle interruption while walking clears, then the walk must
        # continue toward the door in the SAME action (e.g. the "LEAVING VIRIDIAN FOREST"
        # notice in front of the exit warp). Previously this fell through to a final
        # "Approached door ... FIELD_LOCKED" failure and the Supervisor concluded the door
        # was permanently locked.
        if (
            (st.x, st.y) != (wx, wy) and not st.field_locked and not st.in_battle
            and (st.x, st.y) != (state.x, state.y)
        ):
            path2 = self.atlas.find_local_path(
                prev_g, prev_n, (st.x, st.y), (wx, wy),
                can_surf=self._can_surf(st), visible_objects=st.visible_objects, avoid_warp_tiles=True,
            )
            if path2:
                ok2, reason2, st2, steps2, new2, _ov2 = self._walk_and_observe(path2, max_steps=48, walk_overlap_fn=walk_overlap_fn)
                st = st2
                steps_done += steps2
                new_tiles += new2
                if (st.map_group, st.map_num) != (prev_g, prev_n):
                    enter_dir = path2[-1].direction if path2 else None
                    self.atlas.observe(st)
                    self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=enter_dir)
                    return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                if st.in_battle:
                    return ExecutionOutcome(True, "enter_door", "Battle started while approaching door.", st, made_progress=True, overlap_future=ov_fut)
                if st.field_locked:
                    st, dlg2 = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
                    if (st.map_group, st.map_num) != (prev_g, prev_n):
                        self.atlas.observe(st)
                        self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP")
                        return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                    if dlg2 and st.field_locked:
                        self.atlas.record_conditional_blocker(prev_g, prev_n, (wx, wy), "locked_door", dlg2, story_sig)
                        return ExecutionOutcome(False, "enter_door", f"Door ({wx},{wy}) locked: '{dlg2[:120]}'", st, made_progress=False, dialogue_seen=dlg2, overlap_future=ov_fut)

        # Standing on doorstep adjacent to non-walkable animated door -> push directly into (wx, wy)
        if abs(st.x - wx) + abs(st.y - wy) == 1 and not st.field_locked:
            ddx, ddy = wx - st.x, wy - st.y
            d_door = next((dn for dn, (vx, vy) in DIRS.items() if (vx, vy) == (ddx, ddy)), None)
            if d_door:
                _, st = self.driver.press_and_wait([d_door], hold_frames=10, release_frames=6, max_frames=24)
                res_d = self.driver.walk_step(PathStep(d_door, (wx, wy)))
                st = res_d.state
                if st.field_locked or (st.map_group, st.map_num) != (prev_g, prev_n):
                    _, st = self.driver.wait_for_warp_settlement(prev_g, prev_n, max_frames=120)
                if (st.map_group, st.map_num) != (prev_g, prev_n):
                    self.atlas.observe(st)
                    self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=d_door)
                    return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) {d_door} -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                if st.field_locked:
                    st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
                    if (st.map_group, st.map_num) != (prev_g, prev_n):
                        self.atlas.observe(st)
                        self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP")
                        return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) {d_door} -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                    if dlg:
                        ok_w2, st2 = self.driver.wait_for_warp_settlement(prev_g, prev_n, max_frames=150)
                        if ok_w2 and (st2.map_group, st2.map_num) != (prev_g, prev_n):
                            st = st2
                            self.atlas.observe(st)
                            self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=d_door)
                            return ExecutionOutcome(True, "enter_door", f"Entered door ({wx},{wy}) {d_door} -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                        if st2.field_locked:
                            st = st2
                    if dlg and st.field_locked:
                        self.atlas.record_conditional_blocker(prev_g, prev_n, (wx, wy), "locked_door", dlg, story_sig)
                        return ExecutionOutcome(False, "enter_door", f"Door ({wx},{wy}) locked: '{dlg[:120]}'", st, made_progress=False, dialogue_seen=dlg, overlap_future=ov_fut)

        # Indoor doormat / stairs requiring directional press off warp tile
        if (st.x, st.y) == (wx, wy) and not st.field_locked:
            ma = self.atlas.maps.get(map_id_of(prev_g, prev_n))
            wr = ma.warps.get(f"{wx},{wy}") if ma else None
            probe_dirs = ([wr.enter_dir] if (wr and wr.enter_dir) else []) + (
                ["DOWN", "RIGHT", "LEFT", "UP"] if st.is_indoors else ["UP", "DOWN", "LEFT", "RIGHT"]
            )
            opp = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
            seen_d: set[str] = set()
            for d in probe_dirs:
                if not d or d in seen_d:
                    continue
                seen_d.add(d)
                if (st.x, st.y) != (wx, wy):
                    break
                dx, dy = DIRS[d]
                nxy = (wx + dx, wy + dy)
                # Never probe by stepping onto a DIFFERENT warp tile: that would fire the
                # neighbouring door and mis-attribute its destination to (wx,wy) (how the
                # decorative side tile of a door row used to "prove" it led somewhere).
                if ma is not None and f"{nxy[0]},{nxy[1]}" in ma.warps:
                    continue
                if st.facing != d:
                    _, st = self.driver.press_and_wait([d], hold_frames=4, release_frames=4, max_frames=16)
                res = self.driver.walk_step(PathStep(d, nxy))
                st = res.state
                if st.field_locked or (st.map_group, st.map_num) != (prev_g, prev_n):
                    _, st = self.driver.wait_for_warp_settlement(prev_g, prev_n, max_frames=90)
                if (st.map_group, st.map_num) != (prev_g, prev_n):
                    self.atlas.observe(st)
                    self.atlas.record_transition(prev_g, prev_n, (wx, wy), st, cause="STEP_WARP", enter_dir=d)
                    return ExecutionOutcome(True, "enter_door", f"Triggered door ({wx},{wy}) {d} -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
                if (st.x, st.y) == (wx + dx, wy + dy):
                    res_b = self.driver.walk_step(PathStep(opp[d], (wx, wy)))
                    st = res_b.state
            return ExecutionOutcome(False, "enter_door", f"Warp ({wx},{wy}) did not transition.", st, failed_edge_key=edge_key, overlap_future=ov_fut)

        prog = steps_done > 0 or new_tiles > 0
        return ExecutionOutcome(prog, "enter_door", f"Approached door ({wx},{wy}) ({steps_done} steps, {reason}).", st, made_progress=prog, failed_edge_key=None if prog else edge_key, overlap_future=ov_fut)

    def _exec_cross_border(
        self,
        state: GameStateV2,
        bdir: str,
        story_sig: str,
        walk_overlap_fn: Optional[Callable[[], Any]],
    ) -> ExecutionOutcome:
        prev_g, prev_n = state.map_group, state.map_num
        prev_mid = map_id_of(prev_g, prev_n)
        edge_key = f"border:{bdir}"
        ma = self.atlas.maps.get(prev_mid)
        br = ma.borders.get(bdir) if ma else None
        active_tiles = br.active_exit_tiles() if br is not None else []
        if br is None or not active_tiles:
            return ExecutionOutcome(False, "cross_border", f"No passable exit tiles for {bdir}.", state, failed_edge_key=edge_key)

        reach = self.atlas.directed_reachable_tiles(
            prev_g, prev_n, (state.x, state.y), can_surf=self._can_surf(state), visible_objects=state.visible_objects
        )
        cands = [t for t in active_tiles if t in reach]
        if not cands:
            return ExecutionOutcome(False, "cross_border", f"Border {bdir} unreachable.", state, failed_edge_key=edge_key)
        target_tile = min(cands, key=lambda t: reach[t])
        path = self.atlas.find_local_path(
            prev_g, prev_n, (state.x, state.y), target_tile, can_surf=self._can_surf(state), visible_objects=state.visible_objects
        )
        if path is None:
            return ExecutionOutcome(False, "cross_border", f"No path to {bdir}.", state, failed_edge_key=edge_key)

        step_dir = BORDER_DIR_TO_STEP[bdir]
        dx, dy = DIRS[step_dir]
        full_steps = list(path) + [PathStep(step_dir, (target_tile[0] + dx, target_tile[1] + dy))]
        # The border exit tile can be a long walk away (Viridian City's WEST entry to its
        # NORTH exit is 37 tiles): the old 36-step cap clipped the macro one step short of
        # the exit tile and reported "(ARRIVED)" without ever crossing. Cover the whole path.
        ok, reason, st, steps_done, new_tiles, ov_fut = self._walk_and_observe(
            full_steps, max_steps=max(36, min(96, len(full_steps) + 2)), walk_overlap_fn=walk_overlap_fn
        )
        if (st.map_group, st.map_num) != (prev_g, prev_n):
            self.atlas.observe(st)
            self.atlas.record_transition(prev_g, prev_n, target_tile, st, cause="STEP_BORDER", border_dir=bdir)
            return ExecutionOutcome(True, "cross_border", f"Crossed {bdir} -> {st.map_name}.", st, made_progress=True, used_edge_key=edge_key, overlap_future=ov_fut)
        if reason == "FIELD_LOCKED" or st.field_locked:
            blocker_xy = self._last_walk_target_xy
            st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
            map_changed = (st.map_group, st.map_num) != (prev_g, prev_n)
            if map_changed:
                self.atlas.record_transition(prev_g, prev_n, target_tile, st, cause="STEP_BORDER", border_dir=bdir)
            pushed_back = (not map_changed) and (not st.in_battle) and (st.x, st.y) == (state.x, state.y)
            if (not map_changed) and (not st.in_battle) and dlg and blocker_xy is not None and (st.x, st.y) != blocker_xy:
                self.atlas.record_conditional_blocker(prev_g, prev_n, blocker_xy, "npc_roadblock", dlg, story_sig)
            summary = f"Stopped by NPC/event crossing {bdir}: '{dlg[:140]}'" if dlg else f"Moved {steps_done} steps toward {bdir} (FIELD_LOCKED)."
            return ExecutionOutcome(True, "cross_border", summary, st, made_progress=(not pushed_back) and (map_changed or st.in_battle or new_tiles > 0), dialogue_seen=dlg, overlap_future=ov_fut)
        if reason == "BLOCKED" and (st.x, st.y) == target_tile:
            self.atlas.record_blocked_border_tile(prev_mid, bdir, target_tile)
            return ExecutionOutcome(False, "cross_border", f"Border {bdir} blocked by trees/wall at {target_tile}.", st, made_progress=False, failed_edge_key=edge_key, overlap_future=ov_fut)
        prog = steps_done > 0 or new_tiles > 0 or reason == "BATTLE_STARTED"
        return ExecutionOutcome(prog, "cross_border", f"Moved {steps_done} steps toward {bdir} ({reason}).", st, made_progress=prog, failed_edge_key=None if prog else edge_key, overlap_future=ov_fut)

    def _exec_navigate_to(
        self,
        state: GameStateV2,
        target_map: str,
        story_sig: str,
        walk_overlap_fn: Optional[Callable[[], Any]],
    ) -> ExecutionOutcome:
        if state.map_name.lower() == target_map.strip().lower():
            return ExecutionOutcome(True, "navigate_to_map", f"Already in {state.map_name}.", state, made_progress=False)
        # Follow the discovered route hop by hop until the target map is reached (or a
        # hop is interrupted: battle, menu, locked field, failed crossing).  Planning a
        # whole route and then executing only its first hop put the re-plan back on the
        # LLM at every transit map: with the Viridian Forest gatehouse it picked
        # "South Entrance" at Route2 and "Viridian City" at the gatehouse, and the two
        # choices ping-ponged (Route2 <-> South Entrance) forever without ever taking
        # the gatehouse's forest door.
        cur = state
        started_mg, started_mn = state.map_group, state.map_num
        hops_done = 0
        last_summary = ""
        last_from_map = ""
        max_hops = 4
        for _ in range(max_hops):
            if cur.map_name.lower() == target_map.strip().lower():
                break
            if cur.in_battle or cur.ui_screen != "OVERWORLD" or cur.field_locked:
                break
            can_fly = (
                not cur.is_indoors
                and "Thunder" in cur.progression.badges
                and any(m.strip().lower() == "fly" for p in cur.party for m in p.moves)
            )
            route = self.atlas.find_route_to_map(
                cur.map_group, cur.map_num, (cur.x, cur.y), target_map,
                can_surf=self._can_surf(cur), can_fly=can_fly, unlocked_fly_towns=cur.progression.fly_towns_unlocked,
            )
            if not route:
                if hops_done == 0:
                    return ExecutionOutcome(False, "navigate_to_map", f"No known route to {target_map}.", cur)
                break
            hop = route[0]
            hop_mg, hop_mn = cur.map_group, cur.map_num
            if hop.edge_kind == "warp" and hop.via_xy is not None:
                out = self._exec_enter_door(cur, hop.via_xy[0], hop.via_xy[1], story_sig, walk_overlap_fn)
            elif hop.edge_kind == "border" and hop.direction is not None:
                out = self._exec_cross_border(cur, hop.direction, story_sig, walk_overlap_fn)
            elif hop.edge_kind == "fly":
                out = self._exec_field_move(cur, "fly", hop.to_map_name)
            else:
                if hops_done == 0:
                    return ExecutionOutcome(False, "navigate_to_map", f"Unsupported hop {hop.edge_kind}.", cur)
                break
            last_summary = out.summary
            hop_from_map = cur.map_name
            cur = out.state
            hops_done += 1
            reached_hop = (cur.map_group, cur.map_num) != (hop_mg, hop_mn)
            if not reached_hop:
                # Hop did not cross into the next map (blocked path, battle en route, menu
                # popped up): hand control back with the hop's own outcome details.
                prog = out.made_progress or hops_done > 1
                return ExecutionOutcome(out.ok if hops_done == 1 else (out.ok or prog), "navigate_to_map",
                                        out.summary if hops_done == 1 else f"Navigated {hops_done - 1} hop(s), then: {out.summary}",
                                        cur, made_progress=prog, dialogue_seen=out.dialogue_seen,
                                        used_edge_key=out.used_edge_key,
                                        failed_edge_key=out.failed_edge_key if hops_done == 1 else None,
                                        overlap_future=out.overlap_future)
            last_from_map = hop_from_map
            if (cur.ui_screen != "OVERWORLD" or cur.field_locked) and not cur.in_battle:
                # Let the map transition finish settling before planning the next hop.
                _, cur = self.driver.wait_until(
                    lambda s: (not s.in_battle) and s.ui_screen == "OVERWORLD" and not s.field_locked,
                    max_frames=60,
                )
            if cur.in_battle or cur.ui_screen != "OVERWORLD":
                break
        arrived = cur.map_name.lower() == target_map.strip().lower()
        if arrived:
            summary = f"Arrived in {cur.map_name} ({hops_done} hop(s))."
        elif hops_done >= max_hops:
            summary = f"Navigated {hops_done} hop(s) toward {target_map} (stopping here)."
        else:
            summary = f"Navigated {hops_done} hop(s) toward {target_map}: {last_summary}"
        progressed = hops_done > 0 and (cur.map_group, cur.map_num) != (started_mg, started_mn)
        return ExecutionOutcome(arrived or progressed, "navigate_to_map", summary, cur, made_progress=arrived or progressed, came_from_map=last_from_map)

    def _exec_hunt_wild_pokemon(self, state: GameStateV2, patch: WildPatchPOI) -> ExecutionOutcome:
        """Walk into reachable tall grass/cave/water and patrol up to 32 steps until a wild battle starts."""
        st = state
        tiles = list(patch.sample_tiles)
        if not tiles:
            return ExecutionOutcome(False, "hunt_wild_pokemon", "No encounter tiles in patch.", state)

        # 1. Walk to nearest encounter tile if not already on one
        if (st.x, st.y) not in tiles:
            path = self.atlas.find_local_path(
                st.map_group, st.map_num, (st.x, st.y), tiles[0],
                can_surf=self._can_surf(st), visible_objects=st.visible_objects,
            )
            if path is None:
                return ExecutionOutcome(False, "hunt_wild_pokemon", f"Patch {patch.poi_id} unreachable.", state)
            _, reason, st, steps_done, _, _ = self._walk_and_observe(path, max_steps=24)
            if reason == "BATTLE_STARTED" or st.in_battle:
                return ExecutionOutcome(True, "hunt_wild_pokemon", f"Wild encounter triggered en route to {patch.poi_id}!", st, made_progress=True)
            if reason in ("MAP_CHANGED", "FIELD_LOCKED"):
                return ExecutionOutcome(True, "hunt_wild_pokemon", f"Interrupted ({reason}) heading to {patch.poi_id}.", st, made_progress=True)

        # 2. Patrol back-and-forth across adjacent encounter tiles up to 32 steps
        ma = self.atlas.maps.get(map_id_of(st.map_group, st.map_num))
        patrol_steps = 0
        dir_items = list(DIRS.items())
        for pidx in range(32):
            if st.in_battle or st.field_locked or (st.map_group, st.map_num) != (state.map_group, state.map_num):
                break
            # Rotate direction preference each step to oscillate smoothly across encounter tiles
            rotated = dir_items[pidx % 4:] + dir_items[:pidx % 4]
            chosen_step: Optional[PathStep] = None
            for dname, (dx, dy) in rotated:
                nx, ny = st.x + dx, st.y + dy
                if (nx, ny) in tiles:
                    chosen_step = PathStep(dname, (nx, ny), requires_surf=(patch.kind == "water"))
                    break
            if chosen_step is None and ma is not None:
                for dname, (dx, dy) in DIRS.items():
                    nx, ny = st.x + dx, st.y + dy
                    nt = ma.tiles.get(f"{nx},{ny}")
                    if nt is not None and nt.walkable and not nt.is_warp and (patch.kind != "tall_grass" or nt.is_tall_grass):
                        chosen_step = PathStep(dname, (nx, ny))
                        break
            if chosen_step is None:
                break
            res = self.driver.walk_step(chosen_step)
            st = res.state
            patrol_steps += res.steps_completed
            if st.in_battle or res.reason == "BATTLE_STARTED":
                return ExecutionOutcome(True, "hunt_wild_pokemon", f"Triggered wild encounter after {patrol_steps} patrol steps in {patch.poi_id}!", st, made_progress=True)
            if res.reason != "ARRIVED":
                break
            # Rotate tiles so we oscillate between adjacent tiles cleanly
            if len(tiles) >= 2:
                tiles.append(tiles.pop(0))

        return ExecutionOutcome(patrol_steps > 0, "hunt_wild_pokemon", f"Patrolled {patch.poi_id} ({patrol_steps} steps; no encounter yet).", st, made_progress=False)

    def _exec_interact_object(self, state: GameStateV2, object_id: int, story_sig: str = "") -> ExecutionOutcome:
        obj = next((o for o in state.visible_objects if o.object_id == object_id), None)
        remembered = False
        if obj is not None:
            tx, ty = obj.x, obj.y
        else:
            # V8: an NPC the atlas has seen on this map stays targetable after leaving the live
            # 15x10 viewport. Walk to its last-seen tile and re-resolve the live object there.
            remembered = True
            pos = self.atlas.remembered_npc_pos(state.map_group, state.map_num, object_id)
            if pos is None:
                return ExecutionOutcome(False, "interact_poi", f"object_id {object_id} no longer visible.", state)
            tx, ty = int(pos[0]), int(pos[1])
        adj = self.atlas.find_adjacent_path(
            state.map_group, state.map_num, (state.x, state.y), (tx, ty),
            can_surf=self._can_surf(state), visible_objects=state.visible_objects,
        )
        if adj is None:
            return ExecutionOutcome(False, "interact_poi", f"Cannot reach object {object_id}.", state)
        steps, face_dir = adj
        st = state
        if steps:
            _, reason, st, _, _, _ = self._walk_and_observe(steps)
            if reason == "FIELD_LOCKED" or st.field_locked:
                blocker_xy = self._last_walk_target_xy
                st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
                map_changed = (st.map_group, st.map_num) != (state.map_group, state.map_num)
                pushed_back = (not map_changed) and (not st.in_battle) and (
                    (st.x, st.y) == (state.x, state.y) or (blocker_xy is not None and (st.x, st.y) != blocker_xy)
                )
                if (not map_changed) and (not st.in_battle) and dlg and blocker_xy is not None and (st.x, st.y) != blocker_xy:
                    self.atlas.record_conditional_blocker(state.map_group, state.map_num, blocker_xy, "npc_roadblock", dlg, story_sig)
                summary = f"Stopped by NPC/event at ({st.x},{st.y}) saying: '{dlg[:120]}'" if dlg else f"Triggered FIELD_LOCKED approaching object {object_id}."
                return ExecutionOutcome(True, "interact_poi", summary, st, made_progress=(not pushed_back), dialogue_seen=dlg)
            if reason in ("BATTLE_STARTED", "MAP_CHANGED"):
                return ExecutionOutcome(True, "interact_poi", f"Triggered {reason} approaching object {object_id}.", st, made_progress=True)
        if remembered:
            live_obj = next((o for o in st.visible_objects if o.object_id == object_id), None)
            if live_obj is None:
                self.atlas.forget_npc(state.map_group, state.map_num, object_id)
                return ExecutionOutcome(
                    True, "interact_poi",
                    f"Reached last-seen tile ({tx},{ty}) of npc (id={object_id}) but it is not here; memory refreshed.",
                    st, made_progress=False,
                )
            obj = live_obj
            if (live_obj.x, live_obj.y) != (tx, ty):
                adj2 = self.atlas.find_adjacent_path(
                    state.map_group, state.map_num, (st.x, st.y), (live_obj.x, live_obj.y),
                    can_surf=self._can_surf(st), visible_objects=st.visible_objects,
                )
                if adj2 is not None:
                    steps2, face2 = adj2
                    if steps2:
                        _, reason2, st, _, _, _ = self._walk_and_observe(steps2)
                        if reason2 in ("BATTLE_STARTED", "MAP_CHANGED") or st.field_locked:
                            return ExecutionOutcome(True, "interact_poi", f"Triggered {reason2} approaching object {object_id}.", st, made_progress=True)
                    face_dir = face2
        st = self._face_and_tap_a(face_dir)
        st, dlg_seen = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
        self.atlas.observe(st)
        kind = obj.kind if obj is not None else "npc"
        return ExecutionOutcome(
            True, "interact_poi",
            f"Interacted with {kind} (id={object_id})" + (f": '{dlg_seen[:120]}'" if dlg_seen else "."),
            st, made_progress=False, dialogue_seen=dlg_seen, target_object_id=object_id,
            target_xy=(tx, ty),
        )

    def _exec_read_sign(self, state: GameStateV2, sx: int, sy: int, story_sig: str = "") -> ExecutionOutcome:
        adj = self.atlas.find_adjacent_path(
            state.map_group, state.map_num, (state.x, state.y), (sx, sy),
            can_surf=self._can_surf(state), visible_objects=state.visible_objects, allow_counter_dist2=False,
        )
        if adj is None:
            return ExecutionOutcome(False, "read_sign", f"Cannot reach sign ({sx},{sy}).", state)
        steps, face_dir = adj
        st = state
        if steps:
            _, reason, st, _, _, _ = self._walk_and_observe(steps)
            if reason == "FIELD_LOCKED" or st.field_locked:
                blocker_xy = self._last_walk_target_xy
                st, dlg = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue)
                map_changed = (st.map_group, st.map_num) != (state.map_group, state.map_num)
                pushed_back = (not map_changed) and (not st.in_battle) and (
                    (st.x, st.y) == (state.x, state.y) or (blocker_xy is not None and (st.x, st.y) != blocker_xy)
                )
                if (not map_changed) and (not st.in_battle) and dlg and blocker_xy is not None and (st.x, st.y) != blocker_xy:
                    self.atlas.record_conditional_blocker(state.map_group, state.map_num, blocker_xy, "npc_roadblock", dlg, story_sig)
                summary = f"Stopped by NPC/event at ({st.x},{st.y}) saying: '{dlg[:120]}'" if dlg else "Triggered FIELD_LOCKED approaching sign."
                return ExecutionOutcome(True, "read_sign", summary, st, made_progress=(not pushed_back), dialogue_seen=dlg)
            if reason in ("BATTLE_STARTED", "MAP_CHANGED"):
                return ExecutionOutcome(True, "read_sign", f"Triggered {reason} approaching sign.", st, made_progress=True)
        st = self._face_and_tap_a(face_dir)
        st, full_text = self._drain_scripted_dialogue(st, pre_dialogue=state.dialogue, max_pages=6)
        self.atlas.record_sign_text(state.map_group, state.map_num, sx, sy, full_text or "(inspected)")
        self.atlas.observe(st)
        return ExecutionOutcome(True, "read_sign", f"Read sign ({sx},{sy}): '{full_text[:90]}'" if full_text else f"Inspected sign ({sx},{sy}).", st, made_progress=bool(full_text), dialogue_seen=full_text)

    def _heal_candidates(self, state: GameStateV2) -> List[Tuple[int, int, int]]:
        """NPCs on this map that could be the healer, best guess first.

        Merge remembered atlas NPCs with currently visible ones and order by the
        strongest structural hint: the NPC we already healed at, then the topmost
        NPC (Nurse Joy is behind the north counter), then by (y, distance).
        """
        mid = map_id_of(state.map_group, state.map_num)
        pos_by_id: Dict[int, Tuple[int, int]] = {}
        ma = self.atlas.maps.get(mid)
        if ma is not None:
            for oid_s, rec in ma.npcs.items():
                try:
                    pos_by_id[int(oid_s)] = (int(rec.get("x", -1)), int(rec.get("y", -1)))
                except (TypeError, ValueError):
                    continue
        for o in state.visible_objects:
            if o.kind == "npc":
                pos_by_id[int(o.object_id)] = (int(o.x), int(o.y))
        cached = self._heal_npc_by_map.get(mid)

        def _key(item: Tuple[int, Tuple[int, int]]) -> Tuple[int, int, int, int]:
            oid, (x, y) = item
            return (0 if oid == cached else 1, y, abs(x - state.x), x)

        return [(oid, xy[0], xy[1]) for oid, xy in sorted(pos_by_id.items(), key=_key)]

    @staticmethod
    def _face_dir_to(frm: Tuple[int, int], to: Tuple[int, int]) -> Optional[str]:
        dx, dy = to[0] - frm[0], to[1] - frm[1]
        if dx == 0 and dy < 0:
            return "UP"
        if dx == 0 and dy > 0:
            return "DOWN"
        if dy == 0 and dx < 0:
            return "LEFT"
        if dy == 0 and dx > 0:
            return "RIGHT"
        return None

    def _exec_heal_party(
        self,
        state: GameStateV2,
        post_heal_overlap: Optional[Callable[[], Any]] = None,
    ) -> ExecutionOutcome:
        candidates = self._heal_candidates(state)
        if not candidates:
            return ExecutionOutcome(False, "heal_party", "No NPC visible or remembered to ask for a heal.", state)

        last_detail = ""
        last_state = state
        for idx, (oid, hx, hy) in enumerate(candidates):
            adj = self.atlas.find_adjacent_path(
                state.map_group, state.map_num, (state.x, state.y), (hx, hy),
                can_surf=self._can_surf(state), visible_objects=state.visible_objects, allow_counter_dist2=True,
            )
            if adj is None:
                continue
            steps, face_dir = adj
            if steps:
                self._walk_and_observe(steps)
            cur = self.driver.decoder.read_state()
            if (not cur.in_game) or cur.in_battle or cur.map_group != state.map_group or cur.map_num != state.map_num:
                return ExecutionOutcome(False, "heal_party", "Left the map or entered a battle on the way to the healer.", cur)
            if cur.field_locked or cur.ui_screen != "OVERWORLD":
                cur = _unwind_to_overworld(self.driver)
            face = self._face_dir_to((cur.x, cur.y), (hx, hy)) or face_dir
            self.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
            # Only overlap the post-heal strategist call on the likeliest healer.
            res, fut = self.heal_fsm.heal_facing_healer(post_heal_overlap=post_heal_overlap if idx == 0 else None)
            if res.ok:
                self._heal_npc_by_map[map_id_of(state.map_group, state.map_num)] = oid
                return ExecutionOutcome(True, "heal_party", res.detail, res.state, made_progress=True, overlap_future=fut)
            last_detail = f"{res.detail} (npc id={oid})"
            last_state = res.state
            if res.state.field_locked:
                last_state = _unwind_to_overworld(self.driver)
        return ExecutionOutcome(False, "heal_party", last_detail or "No NPC on this map could heal the party.", last_state)

    def _exec_open_shop(self, state: GameStateV2) -> ExecutionOutcome:
        npcs = [o for o in state.visible_objects if o.kind == "npc"]
        if not npcs:
            return ExecutionOutcome(False, "open_shop", "No visible shop clerk in viewport.", state)
        clerk = min(npcs, key=lambda o: (o.x, o.y))
        adj = self.atlas.find_adjacent_path(
            state.map_group, state.map_num, (state.x, state.y), (clerk.x, clerk.y),
            can_surf=self._can_surf(state), visible_objects=state.visible_objects, allow_counter_dist2=True,
        )
        if adj is None:
            return ExecutionOutcome(False, "open_shop", "Cannot reach shop clerk counter.", state)
        steps, face_dir = adj
        if steps:
            self._walk_and_observe(steps)
        self.driver.press_and_wait([face_dir], hold_frames=10, release_frames=6, max_frames=24)
        res = self.shop_fsm.open_buy_menu_facing_clerk()
        return ExecutionOutcome(res.ok, "open_shop", res.detail, res.state, made_progress=res.ok)

    def _exec_pc_op(
        self,
        state: GameStateV2,
        op: str,
        party_slot: int = 1,
        box: int = 1,
        box_slot: int = 1,
    ) -> ExecutionOutcome:
        st = state
        if st.ui_screen != "PC_STORAGE":
            pc_cands = [(13, 4), (15, 4), (max(1, state.map_w - 2), 4)]
            for px, py in pc_cands:
                adj = self.atlas.find_adjacent_path(
                    st.map_group, st.map_num, (st.x, st.y), (px, py),
                    can_surf=self._can_surf(st), visible_objects=st.visible_objects, allow_counter_dist2=False,
                )
                if adj is not None:
                    steps, face_dir = adj
                    if steps:
                        self._walk_and_observe(steps)
                    st = self._face_and_tap_a(face_dir)
                    for _ in range(4):
                        if st.ui_screen == "PC_STORAGE":
                            break
                        _, st = self.driver.tap_button("A", max_frames=36)
                    if st.ui_screen == "PC_STORAGE":
                        break
        if st.ui_screen != "PC_STORAGE":
            return ExecutionOutcome(False, f"pc_{op}", "Could not open PC_STORAGE.", st)
        if op == "deposit":
            res = self.pc_fsm.deposit_party_slot(party_slot)
        else:
            res = self.pc_fsm.withdraw_box_slot(box, box_slot)
        return ExecutionOutcome(res.ok, f"pc_{op}", res.detail, res.state, made_progress=res.ok)

    def _exec_field_move(self, state: GameStateV2, move_low: str, fly_city: str = "") -> ExecutionOutcome:
        holder = next((p for p in state.party if any(m.strip().lower() == move_low for m in p.moves)), None)
        if holder is None:
            return ExecutionOutcome(False, "use_field_move", f"No party Pokemon knows {move_low}.", state)
        if move_low in ("cut", "strength", "rock smash", "surf"):
            _, st = self.driver.tap_button("A", max_frames=45)
            _, st = self.driver.tap_button("A", max_frames=45)
            return ExecutionOutcome(True, "use_field_move", f"Triggered field move {move_low}.", st, made_progress=True)
        res = self.party_fsm.open_party_menu_from_overworld()
        if not res.ok:
            return ExecutionOutcome(False, "use_field_move", res.detail, res.state)
        res = self.party_fsm.navigate_to_slot(holder.slot)
        if not res.ok:
            return ExecutionOutcome(False, "use_field_move", res.detail, res.state)
        _, st = self.driver.tap_button("A", max_frames=24)
        _, st = self.driver.tap_button("DOWN", max_frames=16)
        _, st = self.driver.tap_button("A", max_frames=45)
        if move_low == "fly" and fly_city:
            _, st = self.driver.tap_button("A", max_frames=90)
        return ExecutionOutcome(True, "use_field_move", f"Used field move {move_low}.", st, made_progress=True)
