"""Tests for the verified battle-bag input path (Menu class bug #2, 17:25-17:45 UTC).

Live trace: every wild encounter logged "Failed to open battle bag." then
"Used item_id 4 from poke_balls." alternately; Poke Ball count stayed 5 and no
species was caught in 1100 steps.  Cause: the battle action menu reads
BATTLE_ACTION on its first hardware frame and drops the first D-pad tap, so the
old blind RIGHT+A selected FIGHT; and use_item pressed two blind A taps without
checking that a ball was consumed.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.menu_fsms import BagMenuFSM


class _BagStub:
    """Minimal driver modelling dropped taps in the battle action menu / bag."""

    def __init__(self, st, *, drop_right: bool = False, drop_a: int = 0) -> None:
        self.st = st
        self.drop_right = drop_right
        self.drop_a = drop_a
        self.taps = []
        self.decoder = self

        class _D:
            def __init__(self, outer):
                self.outer = outer

            def read_state(self):
                return self.outer.st

        self._dec = _D(self)

    def read_state(self):
        return self.st

    def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
        self.taps.append(button)
        changed = False
        if button == "RIGHT" and self.st.ui_screen == "BATTLE_ACTION":
            if self.drop_right:
                self.drop_right = False
            else:
                self.st.battle.action_cursor = 1
                changed = True
        elif button == "A":
            if self.st.ui_screen == "BATTLE_ACTION" and self.st.battle.action_cursor == 1:
                if self.drop_a > 0:
                    self.drop_a -= 1
                else:
                    self.st.ui_screen = "BAG_MENU"
                    changed = True
            elif self.st.ui_screen == "BAG_MENU":
                if self.drop_a > 0:
                    self.drop_a -= 1
                else:
                    self.st.dialogue = "POKé BALL is selected."
                    changed = True
        ok = bool(predicate(self.st)) if predicate is not None else True
        return ok, self.st


def _battle_state():
    return SimpleNamespace(
        ui_screen="BATTLE_ACTION", in_battle=True, dialogue="",
        battle=SimpleNamespace(action_cursor=0),
        bag=SimpleNamespace(active_pocket=2, cursor_pos=[0, 0, 0, 0, 0], scroll_pos=[0, 0, 0, 0, 0],
                            poke_balls=[SimpleNamespace(qty=5)]),
    )


def test_action_menu_dpad_mapping_is_2x2():
    assert BagMenuFSM._battle_dpad_to(0, 1) == "RIGHT"
    assert BagMenuFSM._battle_dpad_to(2, 1) == "UP"
    assert BagMenuFSM._battle_dpad_to(1, 3) == "DOWN"
    assert BagMenuFSM._battle_dpad_to(2, 3) == "RIGHT"


def test_open_battle_bag_retries_a_dropped_right_press():
    st = _battle_state()
    stub = _BagStub(st, drop_right=True)
    fsm = BagMenuFSM(stub)
    fsm.driver.decoder = stub  # alias
    res = fsm.open_bag()
    assert res.ok and res.state.ui_screen == "BAG_MENU"
    assert stub.taps[:2] == ["RIGHT", "RIGHT"], "the dropped RIGHT must be pressed again"


def test_open_battle_bag_retries_a_dropped_a_press():
    st = _battle_state()
    stub = _BagStub(st, drop_a=1)
    fsm = BagMenuFSM(stub)
    res = fsm.open_bag()
    assert res.ok and res.state.ui_screen == "BAG_MENU"
    assert stub.taps.count("A") >= 2


def test_bag_tap_until_changed_retries_dropped_taps():
    st = _battle_state()
    st.ui_screen = "BAG_MENU"
    stub = _BagStub(st, drop_a=2)
    fsm = BagMenuFSM(stub)
    out = fsm._tap_until_changed("A", max_taps=6)
    assert out.dialogue == "POKé BALL is selected."
    assert len(stub.taps) == 3  # two dropped taps + one that landed
