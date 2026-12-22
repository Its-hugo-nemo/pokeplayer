"""RAM-verified Menu Micro-FSMs built on condition-driven FrameDriver.

Eliminates every v1 blind-macro failure:
- PartyMenuFSM computes dynamic HM/field-move offsets before SWITCH (never accidentally runs Cut/Fly/Dig!).
- BagMenuFSM reads persistent gBagPositionStruct cursors across main pockets + FRLG TM Case / Berry Pouch,
  selects specific Poke Ball tiers, selects exact Ether move slots, and NEVER cancels Evolution Stones with B!
- HealPartyFSM verifies HP == max_hp AND status == 0 AND all_pp_full (fixing 0-PP early exits).
- MoveLearnFSM cleanly drives CB2_ShowPokemonSummaryScreen to replace or skip moves.
- PCStorageFSM operates across all 14 boxes with standalone deposit, withdraw, and swap.
- BattleInputFSM verifies BATTLE_ACTION -> BATTLE_MOVE transition, handles 0-PP Struggle, Doubles, and Safari Zone.
- NamingFSM uses the exact Gen 3 FRLG keyboard grid with free LLM-chosen names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .frame_driver import FrameDriver
from .ram_decoder import GameStateV2, OwnPokemon, decode_gen3_string

# Exact Gen 3 FRLG Naming Screen Keyboard (pret/pokefirered src/naming_screen.c).
# KEYBOARD page ids are 4 rows x 8 columns; cursor column 8 is the button column.
# NamingScreenData.currentPage uses its own enum: 0=SYMBOLS, 1=UPPER, 2=LOWER,
# and SELECT cycles UPPER -> LOWER -> SYMBOLS -> UPPER with a page-swap animation.
NAMING_PAGE_SYMBOLS = 0
NAMING_PAGE_UPPER = 1
NAMING_PAGE_LOWER = 2
NAMING_PAGE_COLS = {NAMING_PAGE_SYMBOLS: 6, NAMING_PAGE_UPPER: 8, NAMING_PAGE_LOWER: 8}
NAMING_GRID_UPPER = [
    "ABCDEF .",
    "GHIJKL ,",
    "MNOPQRS\x00",
    "TUVWXYZ\x00",
]
NAMING_GRID_LOWER = [
    "abcdef .",
    "ghijkl ,",
    "mnopqrs\x00",
    "tuvwxyz\x00",
]
NAMING_GRID_OTHERS = [
    "01234\x00\x00",
    "56789\x00\x00",
    "!?♂♀/-\x00\x00",
    "…“”‘'\x00\x00\x00",
]
NAMING_GRIDS = {
    NAMING_PAGE_UPPER: NAMING_GRID_UPPER,
    NAMING_PAGE_LOWER: NAMING_GRID_LOWER,
    NAMING_PAGE_SYMBOLS: NAMING_GRID_OTHERS,
}


@dataclass
class MenuResult:
    ok: bool
    status: str  # OK | EVOLUTION_STARTED | ABORTED | FAILED | TIMEOUT
    detail: str
    state: GameStateV2


# FRLG party-menu constants (pret/pokefirered include/constants/party_menu.h).
PARTY_LAYOUT_SINGLE = 0
PARTY_LAYOUT_DOUBLE = 1
PARTY_LAYOUT_MULTI = 2
PARTY_ACTION_CHOOSE_MON = 0
PARTY_ACTION_SEND_OUT = 1
PARTY_SLOT_CONFIRM = 6          # SLOT_CONFIRM = PARTY_SIZE
PARTY_SLOT_CANCEL = 7           # SLOT_CANCEL = PARTY_SIZE + 1
_SWITCH_REJECT_PHRASES = (
    "has no energy", "already in battle", "already selected", "can't battle",
    "cannot battle", "can't be switched", "can't switch", "prevent switching",
)


class PartyMenuActuator:
    """Button-level, RAM-verified party-menu cursor executor.

    Never trust a canned button script.  Read the live cursor/screen from RAM,
    predict what ONE button does, press it, wait for the predicted change,
    re-read, and re-decide from what is actually observed.  If the predicted
    change does not happen, recover from the observed state (close the overlay /
    re-read) instead of pressing blindly again.

    FRLG mechanics (pret/pokefirered src/party_menu.c):
      * gPartyMenu.slotId (+9) is the 0-based visual cursor.  UP/DOWN step
        linearly through live party slots, skipping empty ones; UP from slot 0
        and DOWN from the last slot land on CANCEL (7; CONFIRM is 6).  This
        linear order is valid for BOTH the single (field) and double (battle)
        layouts, so every move here uses UP/DOWN only.
      * In the double (battle) layout LEFT/RIGHT only jump columns
        (UpdatePartySelectionDoubleLayout); they are never needed.
      * A on a party mon opens the "Do what with this PKMN?" selection window.
        Its cursor starts at option 0 = SHIFT (optional switch, action
        CHOOSE_MON=0) or SEND OUT (forced switch, action SEND_OUT=1); both call
        CursorCB_SendMon -> TrySwitchInPokemon.  B picks the last option (CANCEL)
        and only closes the window.
      * B on the mon list itself is ignored for SEND_OUT (forced) and cancels
        for CHOOSE_MON (optional).
      * TrySwitchInPokemon rejects hp==0 ("has no energy"), the already deployed
        mon ("already in battle"), eggs, etc., prints a message and returns to
        the mon list (still PARTY_MENU).
    """

    OVERLAY_TEXT = "do what with this"

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    # ---- live-state helpers ------------------------------------------------
    def _read(self) -> GameStateV2:
        return self.driver.decoder.read_state()

    def overlay_open(self, st: GameStateV2) -> bool:
        if self.OVERLAY_TEXT in str(getattr(st, "dialogue", "") or "").lower():
            return True
        # The "Do what with this PKMN?" window is also readable from the game's
        # own sPartyMenuInternal: windowId[0] != 0xFF and numActions > 0
        # (struct PartyMenuInternal: task+exitCallback+bitfield = 0x0C,
        # windowId[3] at +0x0C, actions[8] at +0x0F, numActions at +0x17).
        # Dialogue-only detection flaked in battle switch confirm (re-A/nooverlay).
        try:
            dec = self.driver.decoder
            syms = getattr(dec, "symbols", None)
            bus = getattr(dec, "bus", None)
            if syms is None or bus is None:
                return False
            base = syms.get("sPartyMenuInternal", 0)
            if not base:
                return False
            ptr = int.from_bytes(bus.read_bytes(base, 4), "little")
            if not ptr:
                return False
            raw = bus.read_bytes(ptr, 0x18)
            return len(raw) >= 0x18 and raw[0x0C] != 0xFF and raw[0x17] > 0
        except Exception:
            return False

    @staticmethod
    def is_forced_menu(st: GameStateV2) -> bool:
        """The game's own forced-vs-optional truth for an open party menu."""
        try:
            return int(getattr(st, "party_menu_action", PARTY_ACTION_CHOOSE_MON) or 0) == PARTY_ACTION_SEND_OUT
        except Exception:
            return False

    @staticmethod
    def _slot(st: GameStateV2) -> int:
        try:
            return int(getattr(st, "party_menu_slot", 0))
        except Exception:
            return 0

    def _advance(self, frames: int = 1) -> None:
        adv = getattr(self.driver, "_advance_one_frame", None)
        if callable(adv):
            for _ in range(max(1, frames)):
                adv()

    def _poll(self, predicate: Callable[[GameStateV2], bool], max_frames: int = 90,
              poll_every: int = 1) -> Tuple[bool, GameStateV2]:
        st = self._read()
        elapsed = 0
        step = max(1, poll_every)
        while elapsed < max_frames:
            if predicate(st):
                return True, st
            self._advance(step)
            elapsed += step
            st = self._read()
        return bool(predicate(st)), st

    # ---- actions ------------------------------------------------------------
    def dismiss_overlay(self, max_attempts: int = 2) -> GameStateV2:
        """Close an open 'Do what with this PKMN?' window with B (selects CANCEL)."""
        st = self._read()
        for _ in range(max_attempts):
            if not self.overlay_open(st):
                return st
            _, st = self.driver.tap_button(
                "B",
                predicate=lambda s: (not self.overlay_open(s)) or s.ui_screen != "PARTY_MENU",
                max_frames=75,
            )
        return st

    def navigate(self, target_slot: int, max_moves: int = 24,
                 use_slot2: bool = False) -> MenuResult:
        """Steer the party cursor to target_slot (1-based), verifying every press.

        ``use_slot2`` reads ``gPartyMenu.slotId2`` instead of ``slotId``: during
        the field "Move to where?" prompt (PARTY_ACTION_SWITCH) the moving cursor
        is slotId2 (GetCurrentPartySlotPtr) while slotId stays on the source mon.
        """
        target_idx = int(target_slot) - 1
        slot_attr = "party_menu_slot2" if use_slot2 else "party_menu_slot"

        def _cursor(s: GameStateV2) -> int:
            try:
                return int(getattr(s, slot_attr, 0) or 0)
            except Exception:
                return 0
        st = self._read()
        if st.ui_screen != "PARTY_MENU":
            return MenuResult(False, "FAILED", f"Expected PARTY_MENU, got {st.ui_screen}.", st)
        if target_idx < 0:
            return MenuResult(False, "FAILED", f"Invalid party slot {target_slot}.", st)
        blocked = 0
        trace: List[str] = []
        for _ in range(max_moves):
            st = self._read()
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(False, "ABORTED", f"Left PARTY_MENU while navigating ({st.ui_screen}).", st)
            if self.overlay_open(st):
                trace.append("overlay->B")
                st = self.dismiss_overlay()
                if st.ui_screen != "PARTY_MENU":
                    return MenuResult(False, "ABORTED", f"Left PARTY_MENU while closing overlay ({st.ui_screen}).", st)
                continue
            cur = _cursor(st)
            if cur == target_idx:
                ok, st2 = self._poll(
                    lambda s: s.ui_screen == "PARTY_MENU" and _cursor(s) == target_idx,
                    max_frames=6, poll_every=2,
                )
                if st2.ui_screen == "PARTY_MENU" and _cursor(st2) == target_idx:
                    return MenuResult(True, "OK", f"Cursor on slot {target_slot} (verified).", st2)
                continue
            btn = "DOWN" if (cur < 0 or cur >= PARTY_SLOT_CONFIRM or cur < target_idx) else "UP"
            prev = cur
            _, st2 = self.driver.tap_button(
                btn,
                predicate=lambda s, p=prev: _cursor(s) != p or s.ui_screen != "PARTY_MENU",
                max_frames=45,
            )
            if st2.ui_screen != "PARTY_MENU":
                return MenuResult(False, "ABORTED", f"Left PARTY_MENU while navigating ({st2.ui_screen}).", st2)
            new = _cursor(st2)
            if new == prev:
                blocked += 1
                st3 = self._read()
                if self.overlay_open(st3):
                    st3 = self.dismiss_overlay()
                    blocked = 0
                    continue
                if blocked >= 2:
                    return MenuResult(
                        False, "TIMEOUT",
                        f"Cursor stuck at {prev} moving to slot {target_slot} "
                        f"({trace[-3:]} ui={st3.ui_screen} dlg={str(st3.dialogue)[:24]!r}).", st3,
                    )
                self._advance(4)
            else:
                blocked = 0
        st = self._read()
        return MenuResult(False, "TIMEOUT", f"Failed to reach party slot {target_slot} (at {_cursor(st) + 1}).", st)

    def confirm_send_out(self, target_slot: int, attempts: int = 3) -> MenuResult:
        """Select the hovered mon and confirm SHIFT / SEND OUT with verified presses.

        Handles the selection window (option 0), a SUMMARY screen opened by a
        misplaced window cursor (backs out, retries), a swallowed A (retries once
        per attempt) and TrySwitchInPokemon's own reject messages (status
        ``REJECTED`` + the game text).  Success = the screen left PARTY_MENU.
        """
        target_idx = int(target_slot) - 1
        trace: List[str] = []
        for attempt in range(attempts):
            st = self._read()
            if st.ui_screen in ("SUMMARY_SCREEN", "MOVE_LEARN"):
                self.driver.tap_button("B", max_frames=75)
                self._poll(lambda s: s.ui_screen == "PARTY_MENU", max_frames=90, poll_every=2)
                continue
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(True, "OK", f"Left PARTY_MENU ({st.ui_screen}); switch accepted.", st)
            if self.overlay_open(st):
                st = self.dismiss_overlay()
                if st.ui_screen != "PARTY_MENU":
                    return MenuResult(True, "OK", f"Left PARTY_MENU ({st.ui_screen}); switch accepted.", st)
            if self._slot(st) != target_idx:
                nav = self.navigate(target_slot)
                if not nav.ok:
                    return nav
                st = nav.state
            # A on the hovered mon opens the "Do what with this PKMN?" window.
            _, st = self.driver.tap_button(
                "A",
                predicate=lambda s: self.overlay_open(s) or s.ui_screen != "PARTY_MENU",
                max_frames=60,
            )
            if st.ui_screen in ("SUMMARY_SCREEN", "MOVE_LEARN"):
                trace.append("summary")
                self.driver.tap_button("B", max_frames=75)
                self._poll(lambda s: s.ui_screen == "PARTY_MENU", max_frames=90, poll_every=2)
                continue
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(True, "OK", f"Left PARTY_MENU ({st.ui_screen}); switch accepted.", st)
            if not self.overlay_open(st):
                # Wait briefly for the window to paint; if it never appears the A was
                # swallowed, so press A exactly once more.
                _, st = self._poll(lambda s: self.overlay_open(s) or s.ui_screen != "PARTY_MENU",
                                   max_frames=36, poll_every=2)
                if st.ui_screen != "PARTY_MENU":
                    return MenuResult(True, "OK", f"Left PARTY_MENU ({st.ui_screen}); switch accepted.", st)
                if not self.overlay_open(st):
                    trace.append(f"re-A{attempt}")
                    _, st = self.driver.tap_button(
                        "A",
                        predicate=lambda s: self.overlay_open(s) or s.ui_screen != "PARTY_MENU",
                        max_frames=60,
                    )
                    if st.ui_screen != "PARTY_MENU":
                        return MenuResult(True, "OK", f"Left PARTY_MENU ({st.ui_screen}); switch accepted.", st)
                    if not self.overlay_open(st):
                        trace.append(f"nooverlay{attempt}")
                        continue
            # Window is open: confirm option 0 (SHIFT optional / SEND OUT forced ->
            # both CursorCB_SendMon).  Its message prints / input may drop A for a
            # few frames, so re-read and press A again while the window is STILL
            # open — never close the window with B here (B picks CANCEL).
            for _press in range(3):
                self._advance(4)
                st = self._read()
                if st.ui_screen != "PARTY_MENU" or not self.overlay_open(st):
                    break
                _, st = self.driver.tap_button(
                    "A",
                    predicate=lambda s: (not self.overlay_open(s)) or s.ui_screen != "PARTY_MENU",
                    max_frames=45,
                )
                if st.ui_screen != "PARTY_MENU" or not self.overlay_open(st):
                    break
            if st.ui_screen in ("SUMMARY_SCREEN", "MOVE_LEARN"):
                # A misplaced selection-window cursor (or a stray D-pad press while
                # the window was open) picked SUMMARY instead of SEND OUT.  Back out,
                # let the party list re-open, and retry the whole confirm.
                trace.append("summary_after_confirm")
                self.driver.tap_button("B", max_frames=75)
                self._poll(lambda s: s.ui_screen == "PARTY_MENU", max_frames=90, poll_every=2)
                continue
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(True, "OK", f"Switch to slot {target_slot} requested (left PARTY_MENU -> {st.ui_screen}).", st)
            if self.overlay_open(st):
                trace.append(f"overlay_stuck{attempt}")
                continue
            # Still in the menu: either a reject message is printing or the menu re-opened.
            _, st = self._poll(lambda s: s.ui_screen != "PARTY_MENU" or bool(str(s.dialogue or "").strip()),
                               max_frames=30, poll_every=2)
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(True, "OK", f"Switch to slot {target_slot} requested (left PARTY_MENU -> {st.ui_screen}).", st)
            low = str(st.dialogue or "").lower()
            if any(p in low for p in _SWITCH_REJECT_PHRASES):
                return MenuResult(False, "REJECTED", f"Game rejected the switch: {str(st.dialogue)[:90]}", st)
            trace.append(f"still_menu{attempt}")
        st = self._read()
        return MenuResult(False, "FAILED", f"Could not confirm switch to slot {target_slot} ({' | '.join(trace)}).", st)


def _unwind_to_overworld(driver: FrameDriver, max_taps: int = 10) -> GameStateV2:
    """Safely unwind menus back to unlocked OVERWORLD — NEVER presses B during EVOLUTION.

    Each B tap settles before the next one: back-to-back taps at 36-60-frame spacing
    bounced OTHER_MENU (TM Case list) -> BAG_MENU -> OTHER_MENU without converging
    and left the field TM Case open after teaching HM01 Cut.
    """
    st = driver.decoder.read_state()
    for _ in range(max_taps):
        if st.ui_screen == "EVOLUTION":
            return st
        if st.ui_screen == "OVERWORLD" and not st.field_locked:
            return st
        before = (st.ui_screen, st.dialogue or "", bool(st.field_locked))
        _, st = driver.tap_button("B", max_frames=36)
        try:
            _, st = driver.wait_until(
                lambda s, b=before: (s.ui_screen, s.dialogue or "", bool(s.field_locked)) != b,
                max_frames=45,
            )
        except Exception:
            st = driver.decoder.read_state()
    return st


class PartyMenuFSM:
    """RAM-verified Party Menu navigation with dynamic HM/field-move context menu offsets."""

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    def _party_context_menu_open(self, st: GameStateV2) -> bool:
        return "do what with this" in str(getattr(st, "dialogue", "") or "").lower()

    def navigate_to_slot(self, target_slot: int, max_steps: int = 16) -> MenuResult:
        """Steer gPartyMenu.slotId (0-based) cleanly to target_slot (1-based).

        Delegates to PartyMenuActuator: every D-pad press is verified against the
        decoded cursor and re-planned from the observed slot (no blind UP/DOWN runs).
        """
        return PartyMenuActuator(self.driver).navigate(target_slot, max_moves=max(24, max_steps))

    def _start_menu_pokemon_row(self, state: GameStateV2) -> int:
        """Exact FRLG Start Menu row index for POKEMON (accounting for Pokedex & Safari RETIRE)."""
        row = 0
        if state.progression.safari_mode:
            row += 1  # RETIRE is top entry in Safari Zone
        if state.progression.has_pokedex:
            row += 1  # POKEDEX precedes POKEMON
        return row

    def open_party_from_overworld(self) -> MenuResult:
        st = self.driver.decoder.read_state()
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return MenuResult(False, "FAILED", f"Cannot open Start Menu from {st.ui_screen}.", st)

        ok, st = self.driver.tap_button("START", predicate=lambda s: s.ui_screen == "START_MENU", max_frames=45)
        if not ok:
            return MenuResult(False, "FAILED", "START did not open Start Menu.", st)

        target_row = self._start_menu_pokemon_row(st)
        for _ in range(8):
            if st.start_menu_cursor == target_row:
                break
            btn = "DOWN" if st.start_menu_cursor < target_row else "UP"
            prev_c = st.start_menu_cursor
            _, st = self.driver.tap_button(btn, predicate=lambda s, p=prev_c: s.start_menu_cursor != p, max_frames=24)

        ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen == "PARTY_MENU", max_frames=90)
        # START opens the menu with a short input lock: the immediate A can be
        # swallowed while START_MENU is still animating (live: "Failed to enter
        # PARTY_MENU from Start Menu"), then the second A enters.  Retry bounded.
        for _ in range(2):
            if ok:
                break
            if st.ui_screen != "START_MENU":
                break
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen == "PARTY_MENU", max_frames=90)
        if not ok:
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, "FAILED", "Failed to enter PARTY_MENU from Start Menu.", st)
        return MenuResult(True, "OK", "Opened PARTY_MENU.", st)

    def swap_party_lead(self, slot: int) -> MenuResult:
        """Swap party ``slot`` (2..6) into Slot 1 from the field party menu.

        FRLG flow (pret/pokefirered src/party_menu.c SetPartyMonFieldSelectionActions,
        CursorCB_Switch, GetCurrentPartySlotPtr, SwitchPartyMon):
          * A on the mon opens "Do what with this PKMN?" with the cursor on SUMMARY.
            Actions are [SUMMARY, <field moves...>, SWITCH, ITEM/MAIL, CANCEL];
            SWITCH is 1 + len(mon.field_moves) DOWNs from SUMMARY.
          * A on SWITCH prints "Move to where?" and moves the cursor with
            gPartyMenu.slotId2, NOT slotId (slotId stays on the source index).
            Navigation here must read slotId2 or it sees a frozen cursor and times
            out (the old code's live failure: "Lead Pokemon PID did not update").
          * A on the destination runs the slide animation; gPlayerParty is swapped
            inside SwitchPartyMon() before the list returns.  Wait for party[0].pid
            and never press B while the animation runs.
        """
        st = self.driver.decoder.read_state()
        if not (2 <= int(slot) <= len(st.party)):
            return MenuResult(False, "FAILED", f"Invalid lead swap slot {slot}.", st)
        target = st.party[slot - 1]
        target_pid = int(getattr(target, "pid", 0) or 0)

        def _lead_pid(s: GameStateV2) -> int:
            return int(getattr(s.party[0], "pid", 0) or 0) if s.party else 0

        if _lead_pid(st) == target_pid:
            return MenuResult(True, "OK", f"{target.species} already leads.", st)

        opened = self.open_party_from_overworld()
        if not opened.ok:
            return opened
        st = opened.state
        nav = self.navigate_to_slot(slot)
        if not nav.ok:
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, nav.status, nav.detail, st)
        st = nav.state
        actuator = PartyMenuActuator(self.driver)

        # Selection window: "Do what with this PKMN?"
        _, st = self.driver.tap_button(
            "A",
            predicate=lambda s: actuator.overlay_open(s) or s.ui_screen != "PARTY_MENU",
            max_frames=60,
        )
        if st.ui_screen in ("SUMMARY_SCREEN", "MOVE_LEARN"):
            self.driver.tap_button("B", max_frames=75)
            self.driver.wait_until(lambda s: s.ui_screen == "PARTY_MENU", max_frames=90)
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, "FAILED", "Opened SUMMARY instead of the selection window.", st)
        if st.ui_screen != "PARTY_MENU" or not actuator.overlay_open(st):
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, "FAILED", f"Selection window did not open (ui={st.ui_screen}).", st)

        mon = st.party[slot - 1] if slot - 1 < len(st.party) else target
        downs = 1 + len(list(getattr(mon, "field_moves", []) or []))
        for _ in range(downs):
            _, st = self.driver.tap_button("DOWN", max_frames=18)
        _, st = self.driver.tap_button(
            "A",
            predicate=lambda s: "move to where" in str(s.dialogue or "").lower()
            or s.ui_screen != "PARTY_MENU",
            max_frames=60,
        )
        if st.ui_screen in ("SUMMARY_SCREEN", "MOVE_LEARN"):
            self.driver.tap_button("B", max_frames=75)
            self.driver.wait_until(lambda s: s.ui_screen == "PARTY_MENU", max_frames=90)
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, "FAILED", "Opened SUMMARY instead of SWITCH (cursor offset).", st)
        if st.ui_screen != "PARTY_MENU" or "move to where" not in str(st.dialogue or "").lower():
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, "FAILED",
                              f"SWITCH not selected (ui={st.ui_screen}, dlg={str(st.dialogue)[:32]!r}).", st)

        # "Move to where?": cursor is gPartyMenu.slotId2.
        nav1 = actuator.navigate(1, use_slot2=True)
        if not nav1.ok:
            st = _unwind_to_overworld(self.driver)
            return MenuResult(False, nav1.status, nav1.detail, st)
        st = nav1.state
        _, st = self.driver.tap_button(
            "A",
            predicate=lambda s: _lead_pid(s) == target_pid or s.ui_screen != "PARTY_MENU",
            max_frames=180,
        )
        if _lead_pid(st) != target_pid:
            ok, st2 = self.driver.wait_until(lambda s: _lead_pid(s) == target_pid, max_frames=180)
            if ok:
                st = st2
        # Let the slide animation and list return settle before leaving the menu.
        self.driver.wait_until(
            lambda s: s.ui_screen == "PARTY_MENU" and _lead_pid(s) == target_pid,
            max_frames=90,
        )
        st = _unwind_to_overworld(self.driver)
        # B presses sent while the party-menu slide is still settling can be
        # swallowed, leaving START_MENU open; close it with bounded verified B.
        for _ in range(3):
            if st.ui_screen == "OVERWORLD" and not st.field_locked:
                break
            if st.ui_screen != "START_MENU":
                break
            _, st = self.driver.tap_button(
                "B", predicate=lambda s: s.ui_screen == "OVERWORLD" and not s.field_locked,
                max_frames=90,
            )
        if _lead_pid(st) == target_pid:
            return MenuResult(True, "OK", f"Swapped {target.species} into Lead Slot 1.", st)
        return MenuResult(False, "FAILED",
                          f"Lead Pokemon PID did not update after swap (ui={st.ui_screen}).", st)

    def battle_switch(self, target_party_slot: int, expected_mon: Optional[OwnPokemon] = None) -> MenuResult:
        """V8: delegate to the robust BattleInputFSM.execute_switch (kept for compatibility)."""
        return BattleInputFSM(self.driver).execute_switch(target_party_slot, expected_mon=expected_mon)


class BagMenuFSM:
    """RAM-verified Bag Menu FSM using live gBagPositionStruct across all 5 FRLG pockets."""

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver
        self.party_fsm = PartyMenuFSM(driver)

    def _start_menu_bag_row(self, state: GameStateV2) -> int:
        row = 0
        if state.progression.safari_mode:
            row += 1
        if state.progression.has_pokedex:
            row += 1
        if len(state.party) > 0:
            row += 1
        return row

    def open_bag(self) -> MenuResult:
        st = self.driver.decoder.read_state()
        if st.ui_screen == "BAG_MENU":
            return MenuResult(True, "OK", "Bag already open.", st)

        if st.in_battle:
            return self._open_battle_bag(st)

        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return MenuResult(False, "FAILED", f"Cannot open Bag from {st.ui_screen}.", st)

        ok, st = self.driver.tap_button("START", predicate=lambda s: s.ui_screen == "START_MENU", max_frames=45)
        if not ok:
            return MenuResult(False, "FAILED", "START did not open Start Menu.", st)
        target_row = self._start_menu_bag_row(st)
        for _ in range(8):
            if st.start_menu_cursor == target_row:
                break
            btn = "DOWN" if st.start_menu_cursor < target_row else "UP"
            prev_c = st.start_menu_cursor
            _, st = self.driver.tap_button(btn, predicate=lambda s, p=prev_c: s.start_menu_cursor != p, max_frames=24)
        st = self.driver.decoder.read_state()
        for _ in range(4):
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen == "BAG_MENU", max_frames=90)
            if ok or st.ui_screen == "BAG_MENU":
                return MenuResult(True, "OK", "Opened overworld BAG_MENU.", st)
            if st.ui_screen != "START_MENU":
                break
            # A dropped on the Start menu row: settle briefly and press again.
            st = self.driver.decoder.read_state()
        return MenuResult(False, "FAILED", "Failed to open bag.", st)

    @staticmethod
    def _battle_dpad_to(cur: int, target: int) -> str:
        """Direction for the FRLG 2x2 battle action menu (0 FIGHT, 1 BAG, 2 POKEMON, 3 RUN)."""
        if cur // 2 == target // 2:
            return "RIGHT" if target % 2 > cur % 2 else "LEFT"
        return "DOWN" if target // 2 > cur // 2 else "UP"

    def _open_battle_bag(self, st: GameStateV2) -> MenuResult:
        """Open the battle Bag with closed-loop, verified presses (no blind RIGHT+A).

        The action menu reads BATTLE_ACTION on its first hardware frame
        (HandleChooseActionAfterDma3) and drops the first D-pad tap; the old blind
        RIGHT+A then selected FIGHT (BATTLE_MOVE) and returned "Failed to open
        battle bag", leaving the cursor wherever it landed.  Every tap here must
        move gActionSelectionCursor before it counts; a dropped tap re-settles and
        retries, and a stray FIGHT/MOVE screen is backed out with B.
        """
        for _attempt in range(5):
            if st.ui_screen == "BAG_MENU":
                return MenuResult(True, "OK", "Opened battle BAG_MENU." if _attempt else "Bag already open.", st)
            if st.ui_screen == "BATTLE_TEXT":
                # battle menus open/close with a slide that decodes BATTLE_TEXT
                st = settle_screen(self.driver, ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "BAG_MENU", "PARTY_MENU"), max_frames=90)
            if st.ui_screen == "BAG_MENU":
                return MenuResult(True, "OK", "Opened battle BAG_MENU.", st)
            if st.ui_screen in ("BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU"):
                st = unwind_to_battle_action(self.driver)
                st = self.driver.decoder.read_state()
            if st.ui_screen != "BATTLE_ACTION":
                return MenuResult(False, "FAILED", f"Cannot open battle bag from {st.ui_screen}.", st)
            for _ in range(10):
                cur = int(st.battle.action_cursor) if st.battle is not None else None
                if cur == 1 or cur is None:
                    break
                key = self._battle_dpad_to(cur, 1)
                _, st = self.driver.tap_button(
                    key,
                    predicate=lambda s, p=cur: s.ui_screen != "BATTLE_ACTION" or s.battle is None
                        or int(s.battle.action_cursor) != p,
                    max_frames=30,
                )
                if st.ui_screen != "BATTLE_ACTION":
                    break
            if st.ui_screen != "BATTLE_ACTION":
                continue
            if st.battle is None or int(st.battle.action_cursor) != 1:
                continue  # cursor never reached BAG: never press A blind
            _, st = self.driver.tap_button(
                "A", predicate=lambda s: s.ui_screen == "BAG_MENU", max_frames=120)
            if st.ui_screen == "BAG_MENU":
                return MenuResult(True, "OK", "Opened battle BAG_MENU.", st)
            # A was dropped (still BATTLE_ACTION), selected FIGHT (BATTLE_MOVE) or the
            # menu is sliding: the next loop settles/backs out and retries.
        return MenuResult(False, "FAILED", "Failed to open battle bag.", st)

    @staticmethod
    def _bag_sig(st: GameStateV2) -> Tuple[Any, ...]:
        """Observable bag state: screen, dialogue, pocket, cursors and ball count."""
        return (st.ui_screen, st.dialogue or "", int(st.bag.active_pocket),
                tuple(int(c) for c in st.bag.cursor_pos), tuple(int(c) for c in st.bag.scroll_pos),
                sum(int(b.qty) for b in st.bag.poke_balls))

    def _tap_until_changed(self, key: str, max_taps: int = 8, max_frames: int = 36) -> GameStateV2:
        """Tap ``key`` until an observable bag state change lands.

        The bag slide-in and its selection message drop early taps, so a
        single blind tap either does nothing or fires later in the wrong
        window.  Each tap is verified against ``_bag_sig``; a dropped tap is
        simply retried.
        """
        st = self.driver.decoder.read_state()
        for _ in range(max_taps):
            before = self._bag_sig(st)
            _, st = self.driver.tap_button(
                key, predicate=lambda s, b=before: self._bag_sig(s) != b, max_frames=max_frames)
            if self._bag_sig(st) != before:
                break
        return st

    def _select_main_pocket(self, target_pocket: int) -> MenuResult:
        """Steer FRLG's 3 main Bag pockets (0=Items, 1=Key Items, 2=Poke Balls) via live gBagPositionStruct."""
        st = self.driver.decoder.read_state()
        for _ in range(5):
            if st.bag.active_pocket == target_pocket:
                return MenuResult(True, "OK", f"Selected pocket {target_pocket}.", st)
            btn = "RIGHT" if st.bag.active_pocket < target_pocket else "LEFT"
            prev_p = st.bag.active_pocket
            _, st = self.driver.tap_button(btn, predicate=lambda s, p=prev_p: s.bag.active_pocket != p, max_frames=30)
        return MenuResult(False, "FAILED", f"Could not switch to bag pocket {target_pocket}.", st)

    def _select_item_in_pocket(self, pocket_idx: int, item_id: int) -> MenuResult:
        """Steer live persistent cursor + scroll in `gBagPositionStruct` to exact `item_id`."""
        st = self.driver.decoder.read_state()
        pocket_names = ("items", "key_items", "poke_balls", "tm_case", "berry_pouch")
        items = st.bag.pocket_list(pocket_names[pocket_idx])
        target_idx = next((i for i, it in enumerate(items) if it.item_id == item_id), -1)
        if target_idx < 0:
            return MenuResult(False, "FAILED", f"item_id {item_id} not found in pocket {pocket_names[pocket_idx]}.", st)
        if pocket_idx == 4:
            # Berry Pouch has its own ListMenu; gBagMenuState.cursorPos only has
            # 3 live entries, so cursor_pos[4] is a 0 placeholder forever and the
            # verified loop timed out.  Steer clamped blind instead.
            for _ in range(len(items)):
                self.driver.tap_button("UP", max_frames=12)
            for _ in range(target_idx):
                self.driver.tap_button("DOWN", max_frames=12)
            return MenuResult(True, "OK", f"Steered Berry Pouch cursor to item index {target_idx} (blind).",
                              self.driver.decoder.read_state())

        def _cur(s: GameStateV2) -> int:
            if pocket_idx == 3:
                return s.bag.tm_case_cursor + s.bag.tm_case_scroll
            return s.bag.cursor_pos[pocket_idx] + s.bag.scroll_pos[pocket_idx]

        for _ in range(len(items) + 6):
            cur_idx = _cur(st)
            if cur_idx == target_idx:
                return MenuResult(True, "OK", f"Cursor aligned on item index {target_idx}.", st)
            btn = "DOWN" if cur_idx < target_idx else "UP"
            _, st = self.driver.tap_button(
                btn,
                predicate=lambda s, prev=cur_idx: _cur(s) != prev,
                max_frames=24,
            )
        return MenuResult(False, "TIMEOUT", f"Failed to align cursor to item_id {item_id}.", st)

    def use_item(
        self,
        pocket: str,
        item_id: int,
        target_slot: Optional[int] = None,
        move_slot: Optional[int] = None,
        replace_move_slot: Optional[int] = None,
    ) -> MenuResult:
        """Use item from items/key_items/poke_balls/tm_case/berry_pouch with Evolution Stone safety."""
        ball_qty_before = sum(int(b.qty) for b in self.driver.decoder.read_state().bag.poke_balls)
        opened = self.open_bag()
        if not opened.ok:
            return opened

        pocket_map = {"items": 0, "key_items": 1, "poke_balls": 2}
        if pocket in pocket_map:
            p_idx = pocket_map[pocket]
            sel_p = self._select_main_pocket(p_idx)
            if not sel_p.ok:
                return sel_p
            sel_i = self._select_item_in_pocket(p_idx, item_id)
            if not sel_i.ok:
                return sel_i
        else:
            # FRLG TM Case & Berry Pouch live inside Key Items pocket (pocket 1)
            sel_p = self._select_main_pocket(1)
            if not sel_p.ok:
                return sel_p
            container_name = "tm case" if pocket == "tm_case" else "berry pouch"
            st = self.driver.decoder.read_state()
            container = next((it for it in st.bag.key_items if container_name in it.name.lower()), None)
            if container is None:
                return MenuResult(False, "FAILED", f"{container_name} not in Key Items pocket.", st)
            sel_c = self._select_item_in_pocket(1, container.item_id)
            if not sel_c.ok:
                return sel_c
            # Open the TM Case / Berry Pouch: A on the Key Item opens the item
            # context menu (OPEN is entry 0 for TM CASE), then A selects OPEN.
            # TM Case is open while sTMCaseDynamicResources is non-NULL (its
            # active-pocket field stays on Key Items and gBagPositionStruct has
            # no TM Case cursor, so the old active_pocket==3 test never passed).
            p_idx = 3 if pocket == "tm_case" else 4
            for _ in range(6):
                st = self.driver.decoder.read_state()
                if pocket == "tm_case" and st.ui_screen == "OTHER_MENU" and not st.bag.tm_case_open:
                    break
                if pocket == "tm_case" and st.ui_screen == "OTHER_MENU":
                    # TM Case list (CB2 outside the bag menu callbacks) is up.
                    break
                if pocket == "berry_pouch" and st.bag.active_pocket == 4:
                    break
                _, st = self.driver.tap_button("A", max_frames=45)
            st = self.driver.decoder.read_state()
            if pocket == "tm_case" and st.ui_screen != "OTHER_MENU":
                return MenuResult(False, "FAILED", "TM Case did not open from Key Items.", st)
            sel_i = self._select_item_in_pocket(p_idx, item_id)
            if not sel_i.ok:
                return sel_i

        # Select item -> USE.  The bag slide-in / selected message drops early A
        # taps; press until an observable change lands, then confirm the same way.
        if pocket == "tm_case":
            # A opens the USE/GIVE/EXIT context menu (default USE); next A
            # (after any dropped press) fades into the party menu for item use.
            for _ in range(6):
                st = self.driver.decoder.read_state()
                if st.ui_screen == "PARTY_MENU":
                    break
                _, st = self.driver.tap_button("A", max_frames=60)
            st = self.driver.decoder.read_state()
        else:
            st = self._tap_until_changed("A", max_taps=8, max_frames=36)
            if st.ui_screen == "BAG_MENU":
                st = self._tap_until_changed("A", max_taps=8, max_frames=36)

        # If target party slot needed (Potions, Revives, Status heals, Ethers, Evolution Stones, TMs/HMs)
        if st.ui_screen == "PARTY_MENU" and target_slot is not None:
            nav = self.party_fsm.navigate_to_slot(target_slot)
            if not nav.ok:
                return nav
            _, st = self.driver.tap_button("A", max_frames=60)
            # Ether/Elixir move selection prompt
            if move_slot is not None and st.ui_screen == "PARTY_MENU":
                for _ in range(max(0, move_slot - 1)):
                    _, st = self.driver.tap_button("DOWN", max_frames=18)
                _, st = self.driver.tap_button("A", max_frames=60)

        # HM/TM teaching to a mon with 4 moves: FRLG asks to make room (default
        # YES = A) then opens the move-forget summary screen; replace the chosen
        # slot with MoveLearnFSM so the new HM move is really learned.
        if replace_move_slot in (1, 2, 3, 4) and not st.in_battle:
            def _settled(s: GameStateV2) -> bool:
                if s.ui_screen in ("MOVE_LEARN", "MOVE_LEARN_PROMPT"):
                    return True
                return s.ui_screen == "OVERWORLD" and not s.field_locked and not s.dialogue

            # FRLG overworld TM/HM with 4 moves: the "Should a move be deleted
            # and replaced...?" YES/NO prompt renders inside PARTY_MENU with the
            # dialogue set (not a distinct learn UI).  Accept YES with A, advance
            # the "Which move should be forgotten?" message, wait for the forget
            # summary (MOVE_LEARN) to fade in, then replace the chosen slot.
            for _ in range(28):
                st = self.driver.decoder.read_state()
                if st.in_battle or _settled(st):
                    break
                dlg = (st.dialogue or "").lower()
                if st.ui_screen == "PARTY_MENU" and not dlg:
                    _, st = self.driver.tap_button("B", max_frames=60)
                    continue
                if "stop trying to teach" in dlg:
                    _, st = self.driver.tap_button("B", max_frames=45)
                else:
                    _, st = self.driver.tap_button("A", max_frames=35)
                try:
                    self.driver.wait_until(_settled, max_frames=95)
                except Exception:
                    pass
            st = self.driver.decoder.read_state()
            if st.ui_screen in ("MOVE_LEARN", "MOVE_LEARN_PROMPT"):
                mres = MoveLearnFSM(self.driver).decide("replace", int(replace_move_slot))
                if not mres.ok:
                    return mres
                st = mres.state
                # Finish the item-use UI: Acknowledge the "forgot / learned"
                # messages, then B out of any menu / party menu until OVERWORLD.
                for _ in range(70):
                    st = self.driver.decoder.read_state()
                    if st.ui_screen == "OVERWORLD" and not st.field_locked:
                        break
                    if st.ui_screen == "EVOLUTION":
                        return MenuResult(True, "EVOLUTION_STARTED", "Evolution scene triggered; B-unwind suppressed.", st)
                    if st.ui_screen == "PARTY_MENU" and not st.dialogue:
                        _, st = self.driver.tap_button("B", max_frames=60)
                    elif st.dialogue or (st.ui_screen == "OVERWORLD" and st.field_locked):
                        _, st = self.driver.tap_button("A", max_frames=45)
                    else:
                        _, st = self.driver.tap_button("B", max_frames=45)
                    try:
                        self.driver.wait_until(lambda s: s.ui_screen == "OVERWORLD" and not s.field_locked, max_frames=45)
                    except Exception:
                        pass

        # CRITICAL EVOLUTION STONE GUARD: NEVER press B if evolution scene started!
        if st.ui_screen == "EVOLUTION":
            return MenuResult(True, "EVOLUTION_STARTED", "Evolution scene triggered; B-unwind suppressed.", st)

        if not st.in_battle and st.ui_screen not in ("OVERWORLD", "MOVE_LEARN"):
            st = _unwind_to_overworld(self.driver)
            if st.ui_screen == "EVOLUTION":
                return MenuResult(True, "EVOLUTION_STARTED", "Evolution scene started after item use.", st)
        if pocket == "poke_balls" and st.in_battle:
            # Postcondition: a thrown ball leaves the bag.  The old code returned OK
            # after blind A presses while no ball was ever thrown (qty stayed 5 across
            # every "Used item_id 4 from poke_balls." line).
            if sum(int(b.qty) for b in st.bag.poke_balls) >= ball_qty_before:
                return MenuResult(False, "FAILED",
                                  f"Poke Ball not consumed (qty {ball_qty_before}) at {st.ui_screen}; throw did not happen.", st)
        return MenuResult(True, "OK", f"Used item_id {item_id} from {pocket}.", st)


class MoveLearnFSM:
    """RAM-verified FSM for Gen 3 CB2_ShowPokemonSummaryScreen move-learn / move-forget."""

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    def decide(self, action: str, replace_slot: Optional[int] = None) -> MenuResult:
        st = self.driver.decoder.read_state()
        if st.ui_screen == "MOVE_LEARN_PROMPT":
            # In-battle YES/NO prompt "Delete a move to make room for X?" (cursor starts on YES).
            # There is no forget screen yet: A accepts YES and opens the summary screen, B declines.
            if action == "skip":
                ok, st = self.driver.tap_button(
                    "B", predicate=lambda s: s.ui_screen != "MOVE_LEARN_PROMPT", max_frames=120
                )
                return MenuResult(ok, "OK" if ok else "FAILED", "Skipped learning new move." if ok else "Skip failed.", st)
            if action == "replace" and replace_slot in (1, 2, 3, 4):
                _, st = self.driver.tap_button("A", max_frames=24)
                if st.ui_screen != "MOVE_LEARN":
                    st = settle_screen(self.driver, ("MOVE_LEARN",), max_frames=120, confirm_frames=3)
                if st.ui_screen != "MOVE_LEARN":
                    return MenuResult(False, "FAILED", f"Learn prompt YES did not open the forget screen (got {st.ui_screen}).", st)
            else:
                return MenuResult(False, "FAILED", f"Invalid move-learn action={action}, slot={replace_slot}.", st)
        if st.ui_screen != "MOVE_LEARN":
            # The learn/forget screen slides in and its control-fn pointer can briefly read
            # BATTLE_TEXT/SUMMARY for a few frames. Settle before failing: bailing here
            # leaves the prompt open, and the next blind A press overwrites slot 1.
            st = settle_screen(self.driver, ("MOVE_LEARN",), max_frames=120, confirm_frames=3)
        if st.ui_screen != "MOVE_LEARN":
            return MenuResult(False, "FAILED", f"Expected MOVE_LEARN screen, got {st.ui_screen}.", st)

        if action == "skip":
            # Press B to cancel forgetting -> confirm YES to give up learning
            _, st = self.driver.tap_button("B", max_frames=45)
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "MOVE_LEARN", max_frames=90)
            return MenuResult(ok, "OK" if ok else "FAILED", "Skipped learning new move." if ok else "Skip failed.", st)

        if action == "replace" and replace_slot in (1, 2, 3, 4):
            # Move cursor from slot 1 to replace_slot
            for _ in range(replace_slot - 1):
                _, st = self.driver.tap_button("DOWN", max_frames=18)
            _, st = self.driver.tap_button("A", max_frames=36)
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "MOVE_LEARN", max_frames=90)
            return MenuResult(
                ok,
                "OK" if ok else "FAILED",
                f"Replaced move slot {replace_slot}." if ok else f"Failed replacing slot {replace_slot}.",
                st,
            )

        return MenuResult(False, "FAILED", f"Invalid move-learn action={action}, slot={replace_slot}.", st)


class HealPartyFSM:
    """Verifies full HP, status == 0, AND full PP restoration (never exits early on 0 PP)."""

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    @staticmethod
    def party_fully_restored(state: GameStateV2) -> bool:
        if not state.party:
            return True
        return all(
            (p.hp == p.max_hp and p.status == 0 and p.all_pp_full)
            for p in state.party
            if not p.is_egg
        )

    def heal_facing_healer(self, post_heal_overlap: Optional[Callable[[], object]] = None) -> Tuple[MenuResult, Optional[object]]:
        """Talk to the NPC we are facing and carry the heal conversation to the end.

        FRLG prints every line at the player's text speed and only then shows the
        YES/NO prompt / runs the heal script, so blind fixed-frame mashing desyncs.
        Drive the script off live RAM instead:
          * press A once and wait for the field lock (the conversation actually started);
          * while the script holds the field, press A to page text / accept the default YES;
          * when the script releases the field: party restored => success;
            still hurt => this NPC was not a healer (the caller may try the next one).
        """
        st = self.driver.decoder.read_state()
        if st.field_locked or st.ui_screen != "OVERWORLD":
            st = _unwind_to_overworld(self.driver)
        _, st = self.driver.tap_button("A", predicate=lambda s: s.field_locked or s.in_battle, max_frames=60)
        if st.in_battle:
            return MenuResult(False, "BATTLE", "A battle started instead of a heal conversation.", st), None
        if not st.field_locked:
            return MenuResult(False, "NO_TALK", "Talking to this NPC did not start a conversation.", st), None

        fut = self.driver.start_overlapped_task(post_heal_overlap) if post_heal_overlap is not None else None
        elapsed = 0
        while elapsed < 1200:
            st = self.driver.decoder.read_state()
            if not st.field_locked and not st.in_battle and st.ui_screen == "OVERWORLD":
                if self.party_fully_restored(st):
                    return MenuResult(True, "OK", "Party fully restored (HP, status, and PP).", st), fut
                # Script released the field without healing. Give a short grace window in case
                # a chained heal script is about to start; otherwise this NPC is not a healer.
                restarted, st2 = self.driver.wait_until(
                    lambda s: s.field_locked or s.in_battle or s.ui_screen != "OVERWORLD", max_frames=24
                )
                if restarted:
                    continue
                st = st2
                if self.party_fully_restored(st):
                    return MenuResult(True, "OK", "Party fully restored (HP, status, and PP).", st), fut
                return MenuResult(False, "NOT_HEALER", "Dialogue ended without healing the party (not a healer).", st), fut
            if st.in_battle:
                return MenuResult(False, "BATTLE", "A battle interrupted the heal conversation.", st), fut
            self.driver.bus.press_keys(["A"], hold_frames=4, release_frames=8)
            self.driver.wait_for_input_drain(max_frames=18)
            elapsed += 12
        return MenuResult(False, "TIMEOUT", "Heal conversation did not restore the party in time.", st), fut


class ShopFSM:
    """RAM-verified Buy/Sell FSM working across all Marts, Celadon Dept Store, and Indigo Plateau."""

    # FRLG BuyMenu text printers live in EWRAM sTextPrinters (32 slots x 0x24 bytes):
    # +0x04 = windowId, +0x1B = active. The shop message box is window 2.
    _SHOP_MSG_WINDOW = 2
    _TP_STRIDE = 0x24
    _TP_COUNT = 32

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    def _message_printing(self) -> bool:
        """True while the shop message box is still printing text.

        FRLG prints shop messages at the player's text speed and only then runs the
        next step (quantity box / YES-NO menu / money deduction). Blind A-mashing
        without this signal desyncs the whole purchase sequence.
        """
        try:
            dec = self.driver.decoder
            base = dec.symbols.addr("sTextPrinters")
            if not base:
                return False
            raw = dec.bus.read_bytes(base, self._TP_STRIDE * self._TP_COUNT)
        except Exception:
            return False
        for i in range(self._TP_COUNT):
            off = i * self._TP_STRIDE
            if raw[off + 0x1B] and raw[off + 0x04] == self._SHOP_MSG_WINDOW:
                return True
        return False

    def _wait_print_started(self, max_frames: int = 90) -> bool:
        for _ in range(max_frames):
            if self._message_printing():
                return True
            _advance_frames(self.driver, 1)
        return self._message_printing()

    def _wait_print_idle(self, max_frames: int = 900, tap_a_every: int = 0) -> bool:
        """Wait until the shop message finishes printing. Optional A taps only speed text up."""
        for f in range(max_frames):
            if not self._message_printing():
                return True
            if tap_a_every and f > 0 and f % tap_a_every == 0:
                self.driver.bus.press_keys(
                    ["A"],
                    hold_frames=self.driver.config.tap_hold_frames,
                    release_frames=self.driver.config.tap_release_frames,
                )
            _advance_frames(self.driver, 1)
        return not self._message_printing()

    def _ensure_item_list(self) -> GameStateV2:
        """Cancel any leftover quantity box / purchase prompt back to the item list.

        FRLG's shop message buffer is ambiguous when empty (it is cleared both on the
        item list and while the quantity box is open), so an A press probes which
        screen we are on: "Certainly..." means an item was just selected, while
        "... you want N ..." means a quantity box was just confirmed.
        """
        if self._message_printing():
            self._wait_print_idle(900)
        st = self.driver.decoder.read_state()
        d = (st.dialogue or "").strip().lower()
        if "you want" in d or "okay" in d:
            # YES/NO purchase prompt still open -> answer NO back to the item list.
            self.driver.press_and_wait(["B"])
            self._wait_print_idle(240)
            _advance_frames(self.driver, 16)
            return self.driver.decoder.read_state()
        if "thank" in d or "carry" in d or "enough money" in d or "room" in d:
            # Post-purchase / rejection message awaiting dismissal.
            self.driver.press_and_wait(["A"])
            _advance_frames(self.driver, 16)
            return self.driver.decoder.read_state()
        if d:
            return st  # price/description text on screen -> already at the item list

        # Empty dialogue: probe with A.
        self.driver.press_and_wait(["A"])
        if self._wait_print_started(120):
            self._wait_print_idle(900)
            st2 = self.driver.decoder.read_state()
            d2 = (st2.dialogue or "").strip().lower()
            if "you want" in d2 or "okay" in d2:
                # A just confirmed the leftover quantity box -> NO on the prompt.
                self.driver.press_and_wait(["B"])
                self._wait_print_idle(240)
                _advance_frames(self.driver, 16)
                return self.driver.decoder.read_state()
            if "certainly" in d2:
                # We were on the item list and selected row 0; quantity box is open now.
                self.driver.press_and_wait(["B"])
                self._wait_print_idle(240)
                _advance_frames(self.driver, 16)
                return self.driver.decoder.read_state()
            if "carry" in d2 or "enough" in d2 or "room" in d2:
                self.driver.press_and_wait(["A"])
                _advance_frames(self.driver, 16)
                return self.driver.decoder.read_state()
            return st2
        return st

    def open_buy_menu_facing_clerk(self) -> MenuResult:
        """Talk to clerk and reliably advance greeting + [BUY / SELL / SEE YA!] into BUY_MENU."""
        st = self.driver.decoder.read_state()
        if st.ui_screen == "BUY_MENU":
            return MenuResult(True, "OK", "Already in BUY_MENU.", st)
        _, st = self.driver.tap_button("A", max_frames=45)
        for _ in range(6):
            if st.ui_screen == "BUY_MENU":
                return MenuResult(True, "OK", "Opened BUY_MENU.", st)
            if not st.field_locked and st.ui_screen == "OVERWORLD":
                return MenuResult(False, "ABORTED", "Clerk dialogue ended without opening BUY_MENU.", st)
            ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen == "BUY_MENU", max_frames=45)
            if ok or st.ui_screen == "BUY_MENU":
                return MenuResult(True, "OK", "Opened BUY_MENU.", st)
        return MenuResult(st.ui_screen == "BUY_MENU", "OK" if st.ui_screen == "BUY_MENU" else "TIMEOUT", "Talked to clerk.", st)

    def exit_shop(self) -> MenuResult:
        """Exit BUY_MENU / shop greeting cleanly back to unlocked OVERWORLD."""
        st = self.driver.decoder.read_state()
        for _ in range(20):
            if st.ui_screen == "OVERWORLD" and not st.field_locked:
                return MenuResult(True, "OK", "Exited shop menu.", st)
            # FRLG text boxes only react once printing finishes; wait out each print so
            # every B press makes real progress instead of being eaten by a message.
            self.driver.press_and_wait(["B"])
            self._wait_print_idle(240)
            _advance_frames(self.driver, 10)
            st = self.driver.decoder.read_state()
        ok = st.ui_screen == "OVERWORLD" and not st.field_locked
        return MenuResult(ok, "OK" if ok else "TIMEOUT", "Exited shop menu." if ok else f"Shop exit ended on {st.ui_screen}.", st)

    def buy_item(self, item_id: int, qty: int) -> MenuResult:
        st = self.driver.decoder.read_state()
        if st.ui_screen != "BUY_MENU":
            return MenuResult(False, "FAILED", f"Expected BUY_MENU, got {st.ui_screen}.", st)
        idx = next((i for i, (iid, _) in enumerate(st.shop_items) if iid == item_id), -1)
        if idx < 0:
            return MenuResult(False, "FAILED", f"item_id {item_id} not in live sShopData stock.", st)

        qty = max(1, min(int(qty), 99))

        # Normalize away any prompt left over from an interrupted earlier attempt.
        st = self._ensure_item_list()
        money_before = st.progression.money
        qty_before = st.bag.item_qty(item_id)

        # Steer item cursor deterministically: UP clamps at the top row, then DOWN idx.
        for _ in range(len(st.shop_items) + 1):
            _, st = self.driver.tap_button("UP", max_frames=18)
        for _ in range(idx):
            _, st = self.driver.tap_button("DOWN", max_frames=18)

        # Select item -> "POKé BALL? Certainly. How many would you like?" prints, then the
        # quantity box appears. Do NOT tap A while this message prints: A would confirm qty 1.
        _, st = self.driver.tap_button("A", max_frames=24)
        if not self._wait_print_started(90):
            return MenuResult(False, "FAILED", f"Selecting item_id {item_id} did not open the quantity dialog.", st)
        self._wait_print_idle(900)
        _advance_frames(self.driver, 6)

        # Quantity box is open (starts at 1): press UP (qty - 1) times, then A confirms.
        for _ in range(qty - 1):
            _, st = self.driver.tap_button("UP", max_frames=15)
        _, st = self.driver.tap_button("A", max_frames=24)
        if not self._wait_print_started(90):
            return MenuResult(False, "FAILED", "Confirming quantity did not open the purchase prompt.", st)
        # "..., and you want N. That will be $X. Okay?" prints; A may speed the text safely
        # because once printing ends the next screen is the YES/NO prompt we want to accept.
        self._wait_print_idle(900, tap_a_every=45)
        self.driver.wait_for_input_drain(90)
        _advance_frames(self.driver, 10)

        # Confirm YES (a speed-up A may already have confirmed it).
        confirmed = self._message_printing()
        for _ in range(4):
            if confirmed:
                break
            cur = self.driver.decoder.read_state()
            if cur.progression.money < money_before or cur.bag.item_qty(item_id) > qty_before:
                confirmed = True
                break
            self.driver.press_and_wait(["A"])
            if self._wait_print_started(90):
                confirmed = True
                break
        if not confirmed:
            return MenuResult(False, "FAILED", "Purchase confirmation did not register on the YES/NO prompt.", self.driver.decoder.read_state())

        # "Here you go! Thank you!" prints, then money is deducted and the game waits for A/B.
        self._wait_print_idle(900, tap_a_every=45)
        self.driver.wait_for_input_drain(90)
        _advance_frames(self.driver, 10)

        st = self.driver.decoder.read_state()
        # Require the requested item to have increased: a money drop alone can be
        # the neighbouring item (the UP/DOWN steering above is unverified) and used
        # to report "Bought item x0".
        if st.bag.item_qty(item_id) > qty_before:
            bought = st.bag.item_qty(item_id) - qty_before
            spent = money_before - st.progression.money
            # Dismiss "Here you go!" screen and return cleanly to the item list.
            _, st = self.driver.tap_button("A", max_frames=30)
            _advance_frames(self.driver, 12)
            st = self.driver.decoder.read_state()
            return MenuResult(True, "OK", f"Bought item_id {item_id} x{bought} for ${spent}.", st)

        detail = (st.dialogue or "").strip()
        if detail:
            # Clear the rejection message ("You can't carry any more..." / "You don't have enough money.")
            self.driver.press_and_wait(["A"])
            _advance_frames(self.driver, 12)
        st = self.driver.decoder.read_state()
        return MenuResult(False, "FAILED", f"Purchase did not complete (money={st.progression.money}, last_msg={detail[:60]!r}).", st)


class PCStorageFSM:
    """Closed-loop Bill's PC storage controls (FRLG), verified live.

    PCSkill has already entered the storage in OPTION_DEPOSIT or
    OPTION_WITHDRAW, so CB2_PokeStorage is active.  The storage input handler
    ignores key presses while its init/fade/cursor-move animations run, so the
    FSM does NOT count presses: it reads the cursor RAM (sCursorArea /
    sCursorPosition: 0=IN_BOX, 1=IN_PARTY, 2=BOX_TITLE, 3=BUTTONS) and retries
    each direction until the cursor actually moves, then carries on from where
    the cursor really is.

    OPTION_DEPOSIT: cursor starts in the PARTY column at slot 0.  Move it to
    party_slot-1, then A (STORE menu) -> A (pick STORE) -> A (confirm the
    default box chooser) and wait for the party count to drop in RAM.

    OPTION_WITHDRAW: cursor starts in the box grid at index 0 (row 0 col 0).
    UP enters the BOX TITLE cursor; LEFT/RIGHT there scroll boxes (default
    button mode is HELP, so L/R are Help — NOT box scroll).  DOWN re-enters
    the grid at index 2 (row 0 col 2); walk the grid to box_slot-1 without
    wrapping, then A opens the 5-item mon menu (0=WITHDRAW, SUMMARY, MARK,
    RELEASE, CANCEL) with the cursor on WITHDRAW; the next A picks WITHDRAW
    and the grab/place animation adds the mon to the party (verified by RAM).
    """

    CURSOR_IN_BOX = 0
    CURSOR_IN_PARTY = 1
    CURSOR_BOX_TITLE = 2
    CURSOR_BUTTONS = 3

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    def _read(self) -> GameStateV2:
        return self.driver.decoder.read_state()

    def _read_boxes(self) -> GameStateV2:
        return self.driver.decoder.read_state(read_all_pc_boxes=True)

    def _wait(self, frames: int) -> None:
        self.driver.wait_until(lambda s: False, max_frames=max(1, int(frames)))

    # ----- raw cursor reads (sCursorArea/sCursorPosition) -----------------
    def _cursor(self) -> Optional[Tuple[int, int]]:
        dec = getattr(self.driver, "decoder", None)
        bus = getattr(dec, "bus", None)
        syms = getattr(dec, "symbols", None)
        if bus is None or syms is None:
            return None
        try:
            area = int(bus.read_bytes(syms.addr("sCursorArea"), 1)[0])
            pos = int(bus.read_bytes(syms.addr("sCursorPosition"), 1)[0])
            return area, pos
        except Exception:
            return None

    def _advance(self, n: int = 1) -> None:
        adv = getattr(self.driver, "_advance_one_frame", None)
        for _ in range(max(0, int(n))):
            if callable(adv):
                adv()

    def _step_cursor(self, btn: str, max_retries: int = 5) -> Optional[Tuple[int, int]]:
        """Press one direction until the RAM cursor actually changes.

        Inputs are ignored during the storage fade/init and while a cursor move
        animation is still running, so a fixed press count is unreliable:
        we press, poll the cursor, and press the same key again if it did not
        register yet.  Returns the cursor after it changed (or None if the
        cursor cannot be read, e.g. a test double without RAM symbols).
        """
        for _ in range(max_retries):
            prev = self._cursor()
            if prev is None:
                self.driver.tap_button(btn, max_frames=24)
                return None
            self.driver.tap_button(btn, max_frames=20)
            for _f in range(20):
                cur = self._cursor()
                if cur is not None and cur != prev:
                    return cur
                self._advance(1)
            # Press was ignored (transition still running): wait and retry.
            self._wait(10)
        return self._cursor()

    def _move_to_area(self, btn: str, area: int, max_retries: int = 8) -> Optional[Tuple[int, int]]:
        """Press `btn` until the cursor area becomes `area` (or can't read)."""
        for _ in range(max_retries):
            cur = self._cursor()
            if cur is None:
                self.driver.tap_button(btn, max_frames=24)
                return None
            if cur[0] == area:
                return cur
            prev = cur
            self.driver.tap_button(btn, max_frames=20)
            for _f in range(18):
                nc = self._cursor()
                if nc is not None and nc != prev:
                    cur = nc
                    break
                self._advance(1)
            else:
                self._wait(10)
        return self._cursor()

    # ----- deposit -------------------------------------------------------
    def deposit(self, party_slot: int) -> MenuResult:
        st = self._read_boxes()
        if st.ui_screen != "PC_STORAGE":
            return MenuResult(False, "FAILED", f"Expected PC_STORAGE, got {st.ui_screen}.", st)
        before_count = len(st.party)
        if before_count <= 1:
            return MenuResult(False, "FAILED", "Refusing to deposit last party Pokemon.", st)
        if party_slot < 1 or party_slot > before_count:
            return MenuResult(False, "FAILED", f"Party slot {party_slot} out of range 1..{before_count}.", st)
        target = party_slot - 1

        # OPTION_DEPOSIT: cursor lives in the PARTY column; close the loop on
        # sCursorPosition until it rests on the wanted party slot.
        cur = self._cursor()
        if cur is not None:
            for _ in range(40):
                cur = self._cursor()
                if cur is None:
                    break
                area, pos = cur
                if area == self.CURSOR_IN_PARTY and pos == target:
                    break
                if area != self.CURSOR_IN_PARTY:
                    # Waiting on the fade/init: DOWN enters the party column.
                    self._move_to_area("DOWN", self.CURSOR_IN_PARTY)
                    continue
                btn = "DOWN" if pos < target else "UP"
                nxt = self._step_cursor(btn)
                if nxt is None:
                    break
            cur = self._cursor()
            if cur is not None and not (cur[0] == self.CURSOR_IN_PARTY and cur[1] == target):
                return MenuResult(False, "FAILED",
                                  f"Storage cursor did not reach party slot {party_slot} (cursor={cur}).", self._read())
        else:
            # No RAM symbols (test double): blind move, kept for old fakes.
            for _ in range(party_slot - 1):
                self.driver.tap_button("DOWN", max_frames=18)

        # Mosaic settle, then: A opens the 1-item STORE menu, A picks STORE,
        # A confirms the default box chooser.  Stop the moment RAM shows the
        # party count dropped so no extra A lands in the storage main UI.
        self._wait(45)
        self.driver.tap_button("A", max_frames=24)
        self._wait(36)
        self.driver.tap_button("A", max_frames=24)
        self._wait(44)
        self.driver.tap_button("A", max_frames=30)
        ok, st = self.driver.wait_until(lambda s: len(s.party) < before_count, max_frames=360)
        if len(st.party) < before_count:
            self._wait(55)
            st = self._read()
            return MenuResult(True, "OK", f"Deposited party slot {party_slot}.", st)
        # If an early press was eaten, the box chooser may just need its confirm.
        self.driver.tap_button("A", max_frames=30)
        ok, st = self.driver.wait_until(lambda s: len(s.party) < before_count, max_frames=300)
        if len(st.party) < before_count:
            self._wait(55)
            st = self._read()
            return MenuResult(True, "OK", f"Deposited party slot {party_slot}.", st)
        return MenuResult(False, "FAILED", "Party count unchanged after deposit attempt.", self._read())

    # ----- withdraw ------------------------------------------------------
    def withdraw(self, box: int, box_slot: int) -> MenuResult:
        st = self._read_boxes()
        if st.ui_screen != "PC_STORAGE":
            return MenuResult(False, "FAILED", f"Expected PC_STORAGE, got {st.ui_screen}.", st)
        if not (1 <= int(box_slot) <= 30):
            # The cursor walk below clamps to 0..29; an out-of-range slot would
            # then compare against a slot that can never be present and report
            # success on the first poll.
            return MenuResult(False, "FAILED", f"Box slot {box_slot} out of range 1..30.", st)
        before_count = len(st.party)
        if before_count >= 6:
            return MenuResult(False, "FAILED", "Party already full (6/6).", st)

        # 1) Enter the BOX TITLE cursor (UP from box slot 0) — closed loop.
        cur = self._move_to_area("UP", self.CURSOR_BOX_TITLE)
        if cur is not None and cur[0] != self.CURSOR_BOX_TITLE:
            return MenuResult(False, "FAILED", f"Cursor did not reach BOX TITLE (cursor={cur}).", self._read())

        # 2) Scroll boxes with LEFT/RIGHT while the cursor sits on the BOX TITLE
        #    (HELP button mode: L/R are Help, never box scroll).
        st = self._read_boxes()
        for _ in range(20):
            cur_box = int(getattr(st, "current_pc_box", 0) or 0)
            if cur_box == box:
                break
            btn = "RIGHT" if cur_box < box else "LEFT"
            self.driver.tap_button(btn, max_frames=24)
            self._wait(22)
            st = self._read_boxes()
        if int(getattr(st, "current_pc_box", 0) or 0) != box:
            return MenuResult(False, "TIMEOUT",
                              f"Could not navigate to PC Box {box} (at {st.current_pc_box}).", st)

        # 3) DOWN re-enters the box grid at index 2 (row 0, col 2).
        cur = self._move_to_area("DOWN", self.CURSOR_IN_BOX)
        if cur is not None and cur[0] != self.CURSOR_IN_BOX:
            return MenuResult(False, "FAILED", f"Cursor did not re-enter the box grid (cursor={cur}).", self._read())

        # 4) Walk the grid to the wanted slot (idx = box_slot - 1) without wrap.
        idx = max(0, min(29, int(box_slot) - 1))
        if self._cursor() is not None:
            reached = False
            for _ in range(80):
                cur = self._cursor()
                if cur is None:
                    break
                area, pos = cur
                if area != self.CURSOR_IN_BOX:
                    cur = self._move_to_area("DOWN", self.CURSOR_IN_BOX)
                    if cur is None:
                        break
                    continue
                if pos == idx:
                    reached = True
                    break
                pr, pc = divmod(int(pos), 6)
                tr, tc = divmod(idx, 6)
                if pc != tc:
                    btn = "RIGHT" if tc > pc else "LEFT"
                else:
                    btn = "DOWN" if tr > pr else "UP"
                nxt = self._step_cursor(btn)
                if nxt is None:
                    break
            if not reached:
                return MenuResult(False, "FAILED",
                                  f"Storage cursor did not reach box slot {box_slot} (cursor={self._cursor()}).",
                                  self._read())
        else:
            # No RAM symbols: blind path from the documented start position.
            row, col = divmod(idx, 6)
            for _ in range(abs(col - 2)):
                self.driver.tap_button("RIGHT" if col > 2 else "LEFT", max_frames=18)
            for _ in range(row):
                self.driver.tap_button("DOWN", max_frames=18)

        # 5) A opens the 5-item mon menu (cursor on WITHDRAW = item 0), the next
        #    A picks WITHDRAW -> grab/party/place animation moves the mon into
        #    the party.  NOTE: gPlayerPartyCount is NOT refreshed during the
        #    storage session (FRLG only recalculates it when the box UI exits),
        #    so the live verification is the box slot becoming empty in RAM.
        #    The animation ignores input, so never send extra A presses after
        #    the pick except one retry when the first pair was eaten by the
        #    mon-display mosaic.
        idx = max(0, min(29, int(box_slot) - 1))
        self._wait(55)
        for _attempt in range(4):
            self.driver.tap_button("A", max_frames=24)   # open mon action menu
            self._wait(35)
            self.driver.tap_button("A", max_frames=24)   # pick WITHDRAW (item 0)
            for _poll in range(14):
                self._wait(26)
                stp = self._read_boxes()
                mons = (stp.pc_boxes or {}).get(box) or []
                still = any(int(getattr(m, "slot", 0) or 0) == int(box_slot) for m in mons)
                if not still or len(stp.party) > before_count:
                    self._wait(65)                       # let place/hide animation finish
                    st2 = self._read_boxes()
                    return MenuResult(True, "OK", f"Withdrew Box {box} slot {box_slot}.", st2)
        return MenuResult(False, "FAILED", "Withdraw did not clear the box slot.", self._read())


_BATTLE_ACTION_SCREENS = ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET")
_BATTLE_MENU_SCREENS = _BATTLE_ACTION_SCREENS + ("PARTY_MENU", "BAG_MENU", "OTHER_MENU", "SUMMARY_SCREEN")


def _advance_frames(driver: FrameDriver, frames: int) -> None:
    adv = getattr(driver, "_advance_one_frame", None)
    for _ in range(max(0, frames)):
        if callable(adv):
            adv()


def settle_screen(driver: FrameDriver, targets: Tuple[str, ...], max_frames: int = 90, confirm_frames: int = 3) -> GameStateV2:
    """Wait until ui_screen is in `targets` and stays there for confirm_frames.

    The RAM decoder derives the screen from a control-function pointer that briefly
    passes through other values during menu transitions (e.g. BATTLE_TEXT pulses when
    closing the move menu). Accepting a single frame hit mis-reads those transitions.
    """
    st = driver.decoder.read_state()
    elapsed = 0
    while elapsed < max_frames:
        if st.ui_screen in targets:
            ok = True
            for _ in range(confirm_frames):
                _advance_frames(driver, 1)
                elapsed += 1
                st = driver.decoder.read_state()
                if st.ui_screen not in targets:
                    ok = False
                    break
            if ok:
                return st
            continue
        _advance_frames(driver, 1)
        elapsed += 1
        st = driver.decoder.read_state()
    return st


_MENU_SCREENS = ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OTHER_MENU", "SUMMARY_SCREEN")


def unwind_to_battle_action(driver: FrameDriver, max_taps: int = 5) -> GameStateV2:
    """Press B until the BATTLE_ACTION menu is confirmed showing (from move/target/bag/party menus).

    B from the move menu pulses through BATTLE_TEXT for a few frames before landing on
    BATTLE_ACTION, so each press is followed by a settle wait instead of trusting the first read.
    """
    st = driver.decoder.read_state()
    for _ in range(max_taps):
        if st.ui_screen == "BATTLE_ACTION":
            return st
        if st.ui_screen == "BATTLE_TEXT":
            # Battle menus open/close with a slide animation; the decoder reports those
            # frames as BATTLE_TEXT. Wait (never press A here!) for a menu to settle.
            st = settle_screen(driver, ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
            if st.ui_screen == "BATTLE_ACTION":
                return st
            if st.ui_screen not in _MENU_SCREENS:
                break
            continue
        if st.ui_screen in _MENU_SCREENS:
            prev = st.ui_screen
            driver.tap_button(
                "B",
                predicate=lambda s, p=prev: s.ui_screen != p,
                max_frames=40,
            )
            st = settle_screen(driver, ("BATTLE_ACTION", "BATTLE_TEXT", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
            continue
        break
    return st


class BattleInputFSM:
    """RAM-verified battle menu steering (V8: every transition verified, every action unwound to BATTLE_ACTION first)."""

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver
        self.party_fsm = PartyMenuFSM(driver)

    def _advance(self, frames: int = 1) -> None:
        adv = getattr(self.driver, "_advance_one_frame", None)
        for _ in range(frames):
            if callable(adv):
                adv()
            else:
                self.driver.decoder.read_state()

    def _settle_screen(self, targets: Tuple[str, ...], max_frames: int = 90, confirm_frames: int = 3) -> GameStateV2:
        return settle_screen(self.driver, targets, max_frames=max_frames, confirm_frames=confirm_frames)

    def _steer_2x2(self, cur: int, target: int, reader: Callable[[GameStateV2], int]) -> GameStateV2:
        """Steer any Gen 3 2x2 battle cursor [0=TL, 1=TR, 2=BL, 3=BR] reading live RAM."""
        st = self.driver.decoder.read_state()
        for _ in range(10):
            c = reader(st)
            if c == target:
                return st
            cr, cc = divmod(int(c) % 4, 2)
            tr, tc = divmod(int(target) % 4, 2)
            if cc != tc:
                btn = "RIGHT" if tc > cc else "LEFT"
            else:
                btn = "DOWN" if tr > cr else "UP"
            _, st = self.driver.tap_button(btn, predicate=lambda s, p=c: reader(s) != p, max_frames=24)
        return st

    def ensure_action_menu(self) -> GameStateV2:
        st = self.driver.decoder.read_state()
        if st.ui_screen == "BATTLE_TEXT":
            # Could be a menu slide animation: wait for it to settle before touching A/B.
            st = self._settle_screen(("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
            if st.ui_screen == "BATTLE_TEXT":
                # Genuine battle narration: advance with A until a menu appears.
                st = self._drain_battle_text_to_menu(max_taps=12)
                st = self._settle_screen(("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
                if st.ui_screen == "BATTLE_TEXT":
                    return st
        if st.ui_screen in ("BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OTHER_MENU"):
            st = unwind_to_battle_action(self.driver)
        return st

    def _drain_battle_text_to_menu(self, max_taps: int = 10) -> GameStateV2:
        """Advance non-choice battle narration (appear/intro/exp/…, or START) back to a menu."""
        st = self.driver.decoder.read_state()
        for _ in range(max_taps):
            if st.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"):
                return st
            if st.ui_screen == "BATTLE_TEXT":
                _, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "BATTLE_TEXT", max_frames=30)
            else:
                break
        return st

    def _open_party_menu(self) -> MenuResult:
        st = self.ensure_action_menu()
        if st.ui_screen != "BATTLE_ACTION":
            return MenuResult(False, "FAILED", f"Expected BATTLE_ACTION, got {st.ui_screen}.", st)
        st = self._steer_2x2(
            st.battle.action_cursor if st.battle else 0,
            2,  # POKEMON = bottom-left
            lambda s: s.battle.action_cursor if s.battle else 0,
        )
        _, st = self.driver.tap_button("A", max_frames=24)
        # Opening the battle party menu runs a callback transition first (BattleMainCB2 +
        # OpenPartyMenuToChooseMon -> CB2_InitPartyMenu -> CB2_UpdatePartyMenu) that decodes
        # as BATTLE_TEXT for ~20 frames. BATTLE_TEXT is NOT a final answer here: accepting it
        # reported failure mid-open and then the next blind A landed inside the party menu
        # (opened the SHIFT submenu on slot 1), looping switch attempts forever.
        st = self._settle_screen(("PARTY_MENU",), max_frames=90)
        if st.ui_screen != "PARTY_MENU":
            return MenuResult(False, "FAILED", f"Pressing A on POKEMON did not open PARTY_MENU (now {st.ui_screen}).", st)
        return MenuResult(True, "OK", "Opened battle PARTY_MENU.", st)

    @staticmethod
    def _battle_display_order(st: GameStateV2) -> List[int]:
        """Original party slots in the in-battle party-menu VISUAL order.

        The in-battle party menu displays gPlayerParty in raw order (slot1..6), and the
        game swaps gPlayerParty entries on each switch so the deployed mon moves to the
        top. Live forced-switch evidence: raw [Mankey FNT, Wartortle, Rattata, Spearow]
        with target Rattata slot3 selected raw slot2 when a healthy-first mapping was
        used; direct raw order selected the right mon. `gPartyMenu.slotId` is just the
        0-based visual row index matching that list.
        """
        return [p.slot for p in st.party]

    def _resolve_switch_target(self, st: GameStateV2, target_party_slot: int,
                               expected_mon: Optional[OwnPokemon] = None) -> Optional[OwnPokemon]:
        """Find the intended party mon in the live list.

        Identity = PID when non-zero; otherwise the species/level/hp/nickname
        tuple.  When several party members share that identity (same species,
        same stats, or fixtures with pid 0) prefer the slot the caller named,
        never blindly the first match.
        """
        tgt: Optional[OwnPokemon] = None
        if expected_mon is not None:
            if int(getattr(expected_mon, "pid", 0) or 0):
                matches = [p for p in st.party if p.pid == expected_mon.pid]
            else:
                matches = [
                    p for p in st.party
                    if p.species_id == expected_mon.species_id
                    and p.level == expected_mon.level
                    and p.hp == expected_mon.hp
                    and p.nickname == expected_mon.nickname
                ]
            if matches:
                tgt = next((p for p in matches if p.slot == expected_mon.slot), matches[0])
        if tgt is None and 1 <= target_party_slot <= len(st.party):
            tgt = st.party[target_party_slot - 1]
        return tgt

    def execute_switch(self, target_party_slot: int, expected_mon: Optional[OwnPokemon] = None) -> MenuResult:
        """Switch/send out a bench Pokemon through the verified cursor actuator.

        Open the menu if needed -> verify the target against the fresh party list
        -> PartyMenuActuator.navigate (verified cursor) -> confirm_send_out (verified
        selection window/confirm; TrySwitchInPokemon reject messages are surfaced
        as status REJECTED).  Forced menus are recognised from gPartyMenu.action
        (SEND_OUT), never inferred from a possibly stale HP/slot decode.
        """
        st = self.driver.decoder.read_state()
        if not st.in_battle:
            return MenuResult(False, "FAILED", "Not in battle.", st)

        tgt = self._resolve_switch_target(st, target_party_slot, expected_mon)
        if tgt is None:
            return MenuResult(False, "FAILED", f"Target party slot {target_party_slot} not found.", st)
        if tgt.is_egg or tgt.hp <= 0:
            return MenuResult(False, "FAILED", f"Target slot {tgt.slot} ({tgt.species}) cannot battle.", st)
        active_slots = list(st.battle.active_own_slots) if st.battle else []
        active_fainted = False
        if st.battle is not None and getattr(st.battle, "own_battlers", None):
            try:
                active_fainted = int(st.battle.own_battlers[0].hp) <= 0
            except Exception:
                active_fainted = False
        forced_menu = (st.ui_screen == "PARTY_MENU" and PartyMenuActuator.is_forced_menu(st))
        if tgt.slot in active_slots and not (active_fainted or forced_menu):
            return MenuResult(False, "FAILED", f"Target slot {tgt.slot} ({tgt.species}) is already active.", st)

        actuator = PartyMenuActuator(self.driver)
        if st.ui_screen == "PARTY_MENU":
            if actuator.overlay_open(st):
                st = actuator.dismiss_overlay()
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(False, "FAILED", f"Left PARTY_MENU before navigating ({st.ui_screen}).", st)
        else:
            opened = self._open_party_menu()
            if not opened.ok:
                return opened
            st = opened.state
            if st.ui_screen != "PARTY_MENU":
                return MenuResult(False, "FAILED", f"Could not open PARTY_MENU (now {st.ui_screen}).", st)

        # Fresh resolve on the open menu: gPlayerParty is reordered by switches.
        tgt2 = self._resolve_switch_target(st, target_party_slot, tgt)
        if tgt2 is None:
            return MenuResult(False, "FAILED", f"Target slot {target_party_slot} not found in open menu.", st)
        order = self._battle_display_order(st)
        try:
            visual_slot = order.index(tgt2.slot) + 1
        except ValueError:
            visual_slot = tgt2.slot
        nav = actuator.navigate(visual_slot)
        if not nav.ok:
            return nav
        res = actuator.confirm_send_out(visual_slot)
        if res.ok:
            return MenuResult(True, "OK",
                              f"Switch to slot {tgt2.slot} ({tgt2.species}) requested. {res.detail}"[:300],
                              res.state)
        return MenuResult(False, res.status, res.detail, res.state)

    def execute_move(self, slot: int, target_index: int = 0) -> MenuResult:
        """Select the move. Can start from BATTLE_ACTION OR directly from BATTLE_MOVE/BATTLE_TARGET."""
        last_detail = ""
        for _attempt in range(3):
            st = self.driver.decoder.read_state()
            if st.ui_screen == "BATTLE_TEXT":
                # menu slide animation vs narration: wait first, only press A if it persists
                st = self._settle_screen(("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
                if st.ui_screen == "BATTLE_TEXT":
                    st = self._drain_battle_text_to_menu(max_taps=12)
                    st = self._settle_screen(("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "BAG_MENU", "OVERWORLD"), max_frames=110)
            if st.ui_screen in ("PARTY_MENU", "BAG_MENU", "OTHER_MENU") or st.ui_screen in ("BATTLE_ACTION",):
                if st.ui_screen != "BATTLE_ACTION":
                    st = unwind_to_battle_action(self.driver)
                if st.ui_screen == "BATTLE_ACTION":
                    st = self._steer_2x2(
                        st.battle.action_cursor if st.battle else 0,
                        0,  # FIGHT
                        lambda s: s.battle.action_cursor if s.battle else 0,
                    )
                    _, st = self.driver.tap_button("A", max_frames=24)
                    st = self._settle_screen(("BATTLE_MOVE", "BATTLE_TARGET", "BATTLE_TEXT", "BATTLE_ACTION"), max_frames=110)
                    if st.ui_screen == "BATTLE_TEXT":
                        # could be the move menu still sliding in, or narration
                        st = self._settle_screen(("BATTLE_MOVE", "BATTLE_TARGET", "BATTLE_ACTION"), max_frames=110)
                    if st.ui_screen == "BATTLE_TEXT":
                        last_detail = "FIGHT opened narration instead of BATTLE_MOVE."
                        continue
                    if st.ui_screen == "BATTLE_ACTION":
                        last_detail = "FIGHT press did not open the move menu."
                        continue

            # Now expect BATTLE_MOVE (or BATTLE_TARGET for double battles)
            if st.ui_screen == "BATTLE_TARGET":
                return self._confirm_move_menu(st, slot, target_index)
            if st.ui_screen != "BATTLE_MOVE":
                last_detail = f"Expected BATTLE_MOVE, got {st.ui_screen}."
                continue

            target_move_idx = slot - 1
            st = self._steer_2x2(
                st.battle.move_cursor if st.battle else 0,
                target_move_idx,
                lambda s: s.battle.move_cursor if s.battle else 0,
            )
            _, st = self.driver.tap_button("A", max_frames=24)
            st = self._settle_screen(("BATTLE_TARGET", "BATTLE_TEXT", "BATTLE_MOVE", "BATTLE_ACTION"), max_frames=110)
            if st.ui_screen == "BATTLE_TEXT":
                return MenuResult(True, "OK", f"Executed move slot {slot}.", st)
            if st.ui_screen == "BATTLE_TARGET":
                for _ in range(max(0, int(target_index))):
                    _, st = self.driver.tap_button("RIGHT", max_frames=18)
                _, st = self.driver.tap_button("A", max_frames=24)
                st = self._settle_screen(("BATTLE_TEXT", "BATTLE_ACTION", "BATTLE_MOVE"), max_frames=110)
                if st.ui_screen == "BATTLE_TARGET":
                    return MenuResult(False, "FAILED", "Double Battle target confirm failed.", st)
                return MenuResult(True, "OK", f"Executed move slot {slot} on target {target_index + 1}.", st)
            if st.ui_screen == "BATTLE_MOVE":
                # the menu is still up: our A press was eaten by the slide animation; retry
                last_detail = f"Move menu still open after selecting slot {slot}."
                continue
            if st.ui_screen == "BATTLE_ACTION":
                last_detail = "Move selection fell back to BATTLE_ACTION."
                continue
            return MenuResult(True, "OK", f"Executed move slot {slot}.", st)
        return MenuResult(False, "FAILED", last_detail or f"Could not execute move slot {slot}.", self.driver.decoder.read_state())

    def _confirm_move_menu(self, st: GameStateV2, slot: int, target_index: int) -> MenuResult:
        """Already in BATTLE_TARGET: confirm the target."""
        for _ in range(max(0, int(target_index))):
            _, st = self.driver.tap_button("RIGHT", max_frames=18)
        _, st = self.driver.tap_button("A", max_frames=24)
        st = self._settle_screen(("BATTLE_TEXT", "BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET"), max_frames=110)
        if st.ui_screen == "BATTLE_TARGET":
            return MenuResult(False, "FAILED", "Double Battle target confirm failed.", st)
        return MenuResult(True, "OK", f"Executed move slot {slot} on target {target_index + 1}.", st)

    def execute_struggle(self) -> MenuResult:
        """Select FIGHT when all moves have 0 PP / disabled (triggers Struggle automatically in Gen 3)."""
        st = self.ensure_action_menu()
        if st.ui_screen != "BATTLE_ACTION":
            return MenuResult(False, "FAILED", f"Expected BATTLE_ACTION for Struggle, got {st.ui_screen}.", st)
        st = self._steer_2x2(
            st.battle.action_cursor if st.battle else 0,
            0,
            lambda s: s.battle.action_cursor if s.battle else 0,
        )
        _, st = self.driver.tap_button("A", max_frames=24)
        st = self._settle_screen(("BATTLE_TEXT", "OVERWORLD", "BATTLE_ACTION"), max_frames=60)
        ok = st.ui_screen in ("BATTLE_TEXT", "OVERWORLD")
        return MenuResult(ok, "OK" if ok else "FAILED", "Executed Struggle via FIGHT." if ok else "Struggle failed.", st)

    def execute_run(self) -> MenuResult:
        st = self.ensure_action_menu()
        if st.ui_screen == "BATTLE_TEXT":
            st = self._drain_battle_text_to_menu()
        if st.ui_screen != "BATTLE_ACTION":
            return MenuResult(False, "FAILED", f"Expected BATTLE_ACTION for Run, got {st.ui_screen}.", st)
        st = self._steer_2x2(
            st.battle.action_cursor if st.battle else 0,
            3,  # RUN = bottom-right
            lambda s: s.battle.action_cursor if s.battle else 0,
        )
        _, st = self.driver.tap_button("A", max_frames=24)
        st = self._settle_screen(("BATTLE_TEXT", "BATTLE_ACTION", "OVERWORLD"), max_frames=60)
        ok = st.ui_screen != "BATTLE_ACTION"
        return MenuResult(ok, "OK" if ok else "FAILED", "Selected RUN." if ok else "RUN failed.", st)

    def execute_safari(self, action: str) -> MenuResult:
        """Exact Safari Zone 2x2 menu: [0=BALL, 1=BAIT, 2=ROCK, 3=RUN]."""
        idx_map = {"ball": 0, "bait": 1, "rock": 2, "run": 3}
        target = idx_map.get(action.lower())
        if target is None:
            return MenuResult(False, "FAILED", f"Unknown Safari action '{action}'.", self.driver.decoder.read_state())
        st = self.ensure_action_menu()
        if st.ui_screen != "BATTLE_ACTION":
            return MenuResult(False, "FAILED", f"Expected BATTLE_ACTION in Safari, got {st.ui_screen}.", st)
        st = self._steer_2x2(
            st.battle.action_cursor if st.battle else 0,
            target,
            lambda s: s.battle.action_cursor if s.battle else 0,
        )
        _, st = self.driver.tap_button("A", max_frames=24)
        st = self._settle_screen(("BATTLE_TEXT", "BATTLE_ACTION", "OVERWORLD"), max_frames=60)
        ok = st.ui_screen != "BATTLE_ACTION"
        return MenuResult(ok, "OK" if ok else "FAILED", f"Executed Safari {action}.", st)


class NamingFSM:
    """Verified Gen 3 FRLG naming-screen driver.

    Every press is checked against live NamingScreenData RAM: page id, cursor
    sprite sX/sY, and decoded textBuffer.  No blind cursor tracking, no fixed
    sleeps for the fade-in or page-swap animation, and the saved destination
    string is verified after OK so a wrong name can never be reported as OK.
    """

    def __init__(self, driver: FrameDriver) -> None:
        self.driver = driver

    @staticmethod
    def locate_char(ch: str) -> Optional[Tuple[int, int, int]]:
        """Return (currentPage, row, col): 1=UPPER, 2=LOWER, 0=SYMBOLS."""
        for page in (NAMING_PAGE_UPPER, NAMING_PAGE_LOWER, NAMING_PAGE_SYMBOLS):
            for r, line in enumerate(NAMING_GRIDS[page]):
                c = line.find(ch)
                if c != -1:
                    return (page, r, c)
        return None

    def _read(self) -> GameStateV2:
        return self.driver.decoder.read_state()

    @staticmethod
    def _fail(msg: str, st: GameStateV2) -> MenuResult:
        return MenuResult(False, "FAILED", msg, st)

    def _tap_verified(self, key: str, predicate: Callable[[GameStateV2], bool],
                      max_frames: int = 30, attempts: int = 4) -> Tuple[bool, GameStateV2]:
        st = self._read()
        for _ in range(attempts):
            ok, st = self.driver.tap_button(key, predicate=predicate, max_frames=max_frames)
            if ok and predicate(st):
                return True, st
            st = self._read()
            if predicate(st):
                return True, st
        return False, st

    def _dismiss_sent_to_pc_message(self, max_taps: int = 12) -> Tuple[bool, GameStateV2]:
        """Dismiss the full-party "transferred to Someone's PC" message on the naming screen.

        In FRLG (naming_screen.c MainState_PressedOKButton) confirming the nickname while
        the party is already full keeps the naming screen up in
        STATE_WAIT_SENT_TO_PC_MESSAGE (not STATE_HANDLE_INPUT, so ``naming_ready`` is
        False) and prints a multi-page "X was transferred to Someone's PC." text box
        (DisplaySentToPCMessage / MainState_WaitSentToPCMessage). Each page needs an A
        press after printing; only an A press on the final page transitions to
        STATE_FADE_OUT and closes the screen. A single tap fired while the text printer
        is still active is swallowed (it only speeds up the print), so a fixed
        one-or-two-tap sequence strands the screen in that state forever -- which is
        exactly what the full-party PC-overflow catch loop did after the "allow
        catching with a full party" change. Tap A repeatedly (bounded) until the
        screen leaves NAMING.
        """
        st = self._read()
        for _ in range(max_taps):
            if st.ui_screen != "NAMING":
                return True, st
            ok, st = self.driver.tap_button(
                "A", predicate=lambda s: s.ui_screen != "NAMING", max_frames=70
            )
            if ok or st.ui_screen != "NAMING":
                return True, st
        return False, st

    def enter_name(self, name: str) -> MenuResult:
        name = "".join(ch for ch in str(name or "") if self.locate_char(ch) is not None)
        if not name:
            return self._fail("empty or unsupported name.", self._read())
        st = self._read()
        if st.ui_screen != "NAMING":
            return self._fail(f"Expected NAMING screen, got {st.ui_screen}.", st)

        ok, st = self.driver.wait_until(
            lambda s: s.ui_screen == "NAMING" and bool(getattr(s, "naming_ready", False)),
            max_frames=300,
        )
        if not ok:
            # A naming screen stuck non-ready can be the post-confirm full-party
            # "transferred to Someone's PC." message state (STATE_WAIT_SENT_TO_PC_MESSAGE);
            # the typed name was already saved before that box appeared. Recover by
            # dismissing the pages instead of failing the tick forever.
            if st.ui_screen == "NAMING" and not bool(getattr(st, "naming_ready", False)):
                pending_name = str(getattr(st, "naming_text", "") or "").strip()
                cleared, cleared_st = self._dismiss_sent_to_pc_message()
                if cleared or cleared_st.ui_screen != "NAMING":
                    return MenuResult(
                        True, "OK",
                        f"Dismissed post-confirm PC-transfer message; '{pending_name}' was already confirmed.",
                        cleared_st,
                    )
                st = cleared_st
            return self._fail("naming screen never became input-ready.", st)

        max_chars = int(getattr(st, "naming_max_chars", 10) or 10)
        name = name[:max_chars]
        dest_ptr = int(getattr(st, "naming_dest_buffer", 0) or 0)

        # Clear any pre-existing text (B is unconditional DeleteTextCharacter).
        cleared = not bool(st.naming_text)
        for _ in range(16):
            st = self._read()
            if st.ui_screen != "NAMING":
                return self._fail("naming screen closed while clearing.", st)
            if not st.naming_text:
                cleared = True
                break
            n = len(st.naming_text)
            ok, st = self._tap_verified(
                "B",
                lambda s, n=n: s.ui_screen == "NAMING" and len(s.naming_text) < n,
                max_frames=28, attempts=3,
            )
            if not ok:
                break
        if not cleared:
            return self._fail(f"could not clear existing name text '{getattr(st, 'naming_text', '')}'.", st)

        for ch in name:
            loc = self.locate_char(ch)
            if loc is None:
                return self._fail(f"char {ch!r} not on keyboard.", st)
            target_page, tr, tc = loc
            st = self._read()
            if st.ui_screen != "NAMING":
                return self._fail("naming screen closed while typing.", st)

            page_guard = 0
            while st.naming_page != target_page:
                page_guard += 1
                if page_guard > 4:
                    return self._fail(f"page selector stuck on {st.naming_page}, wanted {target_page}.", st)
                old_page = st.naming_page
                ok, st = self._tap_verified(
                    "SELECT",
                    lambda s, old=old_page: (
                        s.ui_screen == "NAMING" and bool(getattr(s, "naming_ready", False))
                        and s.naming_page != old
                    ),
                    max_frames=180, attempts=2,
                )
                if not ok:
                    return self._fail(f"SELECT did not change page {old_page} -> {target_page}.", st)

            cols = NAMING_PAGE_COLS.get(st.naming_page, 8)
            if not (0 <= st.naming_cursor_x < cols and 0 <= st.naming_cursor_y < 4):
                return self._fail(
                    f"cursor off keyboard at ({st.naming_cursor_x},{st.naming_cursor_y}) page {st.naming_page}.",
                    st,
                )

            row_guard = 0
            while st.naming_cursor_y != tr:
                row_guard += 1
                if row_guard > 8:
                    return self._fail(f"cursor row stuck at {st.naming_cursor_y}, wanted {tr}.", st)
                y = st.naming_cursor_y
                key = "DOWN" if tr > y else "UP"
                ey = (y + 1) % 4 if key == "DOWN" else (y - 1) % 4
                ok, st = self._tap_verified(
                    key,
                    lambda s, ey=ey: (
                        s.ui_screen == "NAMING" and bool(getattr(s, "naming_ready", False))
                        and s.naming_cursor_y == ey
                    ),
                    max_frames=28, attempts=3,
                )
                if not ok:
                    return self._fail(f"{key} did not move cursor row to {ey}.", st)

            col_guard = 0
            while st.naming_cursor_x != tc:
                col_guard += 1
                if col_guard > 8:
                    return self._fail(f"cursor col stuck at {st.naming_cursor_x}, wanted {tc}.", st)
                x = st.naming_cursor_x
                key = "RIGHT" if tc > x else "LEFT"
                ex = (x + 1) % cols if key == "RIGHT" else (x - 1) % cols
                ok, st = self._tap_verified(
                    key,
                    lambda s, ex=ex: (
                        s.ui_screen == "NAMING" and bool(getattr(s, "naming_ready", False))
                        and s.naming_cursor_x == ex
                    ),
                    max_frames=28, attempts=3,
                )
                if not ok:
                    return self._fail(f"{key} did not move cursor col to {ex}.", st)

            expected = st.naming_text + ch
            ok, st = self._tap_verified(
                "A",
                lambda s, exp=expected: s.ui_screen == "NAMING" and s.naming_text == exp,
                max_frames=32, attempts=3,
            )
            if not ok:
                return self._fail(
                    f"pressing A on '{ch}' ({tr},{tc}) did not append; text is '{getattr(st, 'naming_text', '')}'.",
                    st,
                )

        st = self._read()
        if st.naming_text != name:
            return self._fail(f"typed text '{st.naming_text}' != intended '{name}'.", st)

        cols = NAMING_PAGE_COLS.get(st.naming_page, 8)
        ok, st = self._tap_verified(
            "START",
            lambda s, cols=cols: (
                s.ui_screen == "NAMING" and bool(getattr(s, "naming_ready", False))
                and s.naming_cursor_x == cols and s.naming_cursor_y == 2
            ),
            max_frames=36, attempts=2,
        )
        if not ok:
            return self._fail("START did not move the cursor to OK.", st)

        ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "NAMING", max_frames=120)
        if not ok and st.ui_screen == "NAMING":
            if bool(getattr(st, "naming_ready", False)):
                # The OK press was dropped while input was still live; re-press A only
                # when the cursor is still on the OK button (A anywhere else types a char).
                cols = NAMING_PAGE_COLS.get(st.naming_page, 8)
                if st.naming_cursor_x == cols and st.naming_cursor_y == 2:
                    ok, st = self.driver.tap_button(
                        "A", predicate=lambda s: s.ui_screen != "NAMING", max_frames=120
                    )
            if not ok and st.ui_screen == "NAMING" and not bool(getattr(st, "naming_ready", False)):
                # Full party: FRLG keeps the naming screen up in
                # STATE_WAIT_SENT_TO_PC_MESSAGE printing the multi-page "X was
                # transferred to Someone's PC." box. It takes repeated A presses
                # (one per page after printing; a tap fired mid-print is swallowed).
                ok, st = self._dismiss_sent_to_pc_message()
        if not ok and st.ui_screen != "NAMING":
            ok = True
        if not ok:
            return MenuResult(False, "TIMEOUT", f"name '{name}' typed but naming screen did not close.", st)

        if dest_ptr:
            try:
                saved = decode_gen3_string(
                    self.driver.decoder.bus.read_bytes(dest_ptr, 16)
                ).strip()
            except Exception as exc:
                return self._fail(f"name '{name}' confirmed but dest read failed: {exc}", st)
            if saved != name:
                return self._fail(f"naming saved '{saved}' instead of '{name}'.", st)
        return MenuResult(True, "OK", f"Entered name '{name}'.", st)
