"""Regression tests for the full-party "transferred to Someone's PC" naming flow.

After a catch with a full party, confirming the nickname leaves the FRLG naming screen
in STATE_WAIT_SENT_TO_PC_MESSAGE while it prints a multi-page "X was transferred to
Someone's PC." box over the keyboard. ``naming_ready`` is False in that state (it is
only True in STATE_HANDLE_INPUT), and the box needs repeated A presses until the text
finishes printing and the screen fades out. The old driver tapped A at most twice and
then declared a TIMEOUT; every later tick then called enter_name again and failed
"naming screen never became input-ready." forever.
"""

from __future__ import annotations

from dataclasses import replace

from src.menu_fsms import (
    NAMING_GRIDS,
    NAMING_PAGE_COLS,
    NamingFSM,
)
from tests.v10_fixtures import make_state


class _Bus:
    def read_bytes(self, addr, n):  # pragma: no cover - dest_ptr is 0 in these tests
        return b"\xff" * n


class _Decoder:
    def __init__(self, driver):
        self.driver = driver
        self.bus = _Bus()

    def read_state(self):
        return self.driver.state


class FakeNamingDriver:
    """Scripted NamingScreenData: page, cursor, text, ready flag and A-press effects."""

    def __init__(self, *, ready=True, text="", page=1, cursor=(0, 0),
                 pc_taps_needed=0, drop_first_ok_a=False, never_closes=False):
        self.state = replace(
            make_state(ui_screen="NAMING", in_battle=True),
            naming_screen_type="POKEMON",
            naming_ready=ready,
            naming_page=page,
            naming_cursor_x=cursor[0],
            naming_cursor_y=cursor[1],
            naming_text=text,
            naming_max_chars=10,
            naming_dest_buffer=0,
        )
        self.decoder = _Decoder(self)
        self.keys = []
        self.pc_taps_needed = int(pc_taps_needed)
        self.pc_remaining = 0
        self.drop_first_ok_a = drop_first_ok_a
        self.never_closes = never_closes
        self._in_pc_message = not ready
        self.pc_remaining = int(pc_taps_needed) if not ready else 0
        self._awaiting_first_ok = ready

    # -- FrameDriver API used by NamingFSM ---------------------------------
    def wait_until(self, predicate, max_frames=300, poll_every_frames=1):
        st = self.decoder.read_state()
        return bool(predicate(st)), st

    def tap_button(self, key, predicate=None, max_frames=90):
        self.keys.append(key)
        self._apply(key)
        st = self.decoder.read_state()
        ok = bool(predicate(st)) if predicate is not None else True
        return ok, st

    # -- scripted screen model ---------------------------------------------
    def _apply(self, key):
        st = self.state
        if st.ui_screen != "NAMING":
            return
        if self._in_pc_message:
            if key == "A":
                self._pc_tap()
            return
        if not st.naming_ready:
            return
        cols = NAMING_PAGE_COLS.get(st.naming_page, 8)
        on_ok = st.naming_cursor_x == cols and st.naming_cursor_y == 2
        if key == "A" and on_ok:
            # Confirm OK: the game enters STATE_PRESSED_OK (not ready).
            if self._awaiting_first_ok and self.drop_first_ok_a:
                self._awaiting_first_ok = False
                return  # dropped press while input was still live
            self.state = replace(st, naming_ready=False)
            if self.never_closes or self.pc_taps_needed > 0:
                self._in_pc_message = True
                self.pc_remaining = self.pc_taps_needed
            else:
                self.state = replace(self.state, ui_screen="BATTLE_TEXT")
            return
        if key == "START":
            self.state = replace(st, naming_cursor_x=cols, naming_cursor_y=2)
        elif key == "SELECT":
            self.state = replace(st, naming_page={1: 2, 2: 0, 0: 1}[st.naming_page])
        elif key == "B":
            self.state = replace(st, naming_text=st.naming_text[:-1])
        elif key in ("UP", "DOWN", "LEFT", "RIGHT"):
            x, y = st.naming_cursor_x, st.naming_cursor_y
            if key == "DOWN":
                y = (y + 1) % 4
            elif key == "UP":
                y = (y - 1) % 4
            elif key == "RIGHT":
                x = (x + 1) % cols
            else:
                x = (x - 1) % cols
            self.state = replace(st, naming_cursor_x=x, naming_cursor_y=y)
        elif key == "A":
            rows = NAMING_GRIDS.get(st.naming_page, ())
            if 0 <= st.naming_cursor_y < len(rows):
                line = rows[st.naming_cursor_y]
                if 0 <= st.naming_cursor_x < len(line):
                    ch = line[st.naming_cursor_x]
                    self.state = replace(st, naming_text=st.naming_text + ch)

    def _pc_tap(self):
        if self.never_closes:
            return
        if self.pc_remaining > 1:
            self.pc_remaining -= 1
            return
        self.pc_remaining = 0
        self._in_pc_message = False
        self.state = replace(self.state, ui_screen="BATTLE_TEXT", naming_ready=False)


def test_full_party_pc_transfer_message_takes_repeated_a_presses_to_close():
    # 5 taps needed (print speedup + page advances + final dismiss); old code did 2.
    drv = FakeNamingDriver(pc_taps_needed=5)
    res = NamingFSM(drv).enter_name("Python")
    assert res.ok, res.detail
    assert res.status == "OK"
    assert drv.state.ui_screen == "BATTLE_TEXT"
    # Typed the name, moved to OK, then tapped A enough times to clear all pages.
    assert drv.state.naming_text == "Python"
    assert drv.keys.count("A") >= 1 + 5


def test_dropped_ok_press_then_pc_transfer_message_still_recovers():
    drv = FakeNamingDriver(pc_taps_needed=3, drop_first_ok_a=True)
    res = NamingFSM(drv).enter_name("Kernel")
    assert res.ok, res.detail
    assert drv.state.ui_screen == "BATTLE_TEXT"


def test_wedged_after_confirm_enter_name_dismisses_message_instead_of_failing_forever():
    # Resume state observed live: keyboard still showing, name already confirmed
    # ("Python was transferred to Someone's PC." box up), naming_ready False.
    drv = FakeNamingDriver(ready=False, text="Python", pc_taps_needed=3)
    res = NamingFSM(drv).enter_name("Router")
    assert res.ok, res.detail
    assert "Dismissed post-confirm PC-transfer message" in res.detail
    assert "Python" in res.detail
    assert drv.state.ui_screen == "BATTLE_TEXT"
    assert drv.keys == ["A", "A", "A"]


def test_stuck_naming_screen_taps_are_bounded_and_fail_cleanly():
    drv = FakeNamingDriver(ready=False, text="Python", never_closes=True)
    res = NamingFSM(drv).enter_name("Router")
    assert not res.ok
    assert "naming screen never became input-ready." in res.detail
    assert len(drv.keys) == 12  # bounded, never an infinite tap loop
