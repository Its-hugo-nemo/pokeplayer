"""Stray-menu escape (live TM Case wedge) + watchdog hardening + wide snapshot.

Live wedge (step 87745 -> 305k, 2 days): after teaching HM01 Cut the field TM
Case list stayed open.  CB2 is neither Overworld nor Bag, so the decoder read
OTHER_MENU; the free-form handler pressed A (re-opening the party menu), the
party-menu handler pressed 6 raw B taps and stopped at OTHER_MENU again, and the
4-tick cycle repeated forever.  The overworld_screen text-tick exclusion also
cleared the watchdog deque every 4 ticks, so no detector fired.
"""
from __future__ import annotations

from src.v10.runner import EngineV10
from tests.v10_fixtures import FakeWorldDriver, make_state
from src.v10.world import World

WORLD = World.load()


class _MenuCycleDriver:
    """B backs out OTHER_MENU -> BAG_MENU -> OVERWORLD; A re-opens PARTY_MENU."""

    def __init__(self, state):
        self.state = state
        self.taps = []
        self.bus = None
        self.decoder = self

    def read_state(self, *a, **k):
        return self.state

    def wait_until(self, predicate, max_frames=90, **_k):
        return bool(predicate(self.state)), self.state

    def tap_button(self, button, predicate=None, max_frames=90, **_k):
        self.taps.append(button)
        if button == "B":
            if self.state.ui_screen == "OTHER_MENU":
                self.state.ui_screen = "BAG_MENU"
            elif self.state.ui_screen == "BAG_MENU":
                self.state.ui_screen = "OVERWORLD"
                self.state.field_locked = False
        elif button == "A":
            if self.state.ui_screen == "OTHER_MENU":
                self.state.ui_screen = "PARTY_MENU"
        return True, self.state


def test_other_menu_settles_then_b_escapes_without_pressing_a():
    st = make_state(map_name="CeruleanCity", x=39, y=33, ui_screen="OTHER_MENU")
    st.field_locked = True
    driver = _MenuCycleDriver(st)
    eng = EngineV10(bus=None, decoder=driver, driver=driver, world=WORLD)
    eng._watchdog_cooldown_until = 10 ** 9
    results = [eng.tick() for _ in range(6)]
    assert st.ui_screen == "OVERWORLD" and not st.field_locked
    assert "A" not in driver.taps, "must never press A on an unknown menu screen"
    assert any("left stray menu -> OVERWORLD" in r.detail for r in results)
    assert all("settling" in r.detail for r in results[:2])


def test_watchdog_fires_on_small_cycle_of_changing_signatures():
    """4 signatures alternating over a full window, 8x each (< 12 repeat threshold)."""
    st = make_state(map_name="CeruleanCity", x=0, y=33, ui_screen="PC_STORAGE")
    st.field_locked = True
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    eng._watchdog_cooldown_until = 0
    stalled = None
    for i in range(60):
        st.x = i % 4  # 4 distinct signatures, each well below WATCHDOG_MIN_REPEATS
        r = eng.tick()
        if r.skill == "watchdog":
            stalled = r
            break
    assert stalled is not None, "4-signature cycle must trip the watchdog"
    assert stalled.status == "stalled"
    assert "small cycle" in stalled.detail


def test_wide_snapshot_flags_no_durable_progress(tmp_path):
    st = make_state(map_name="Route3", x=10, y=9)
    st.ui_screen = "PC_STORAGE"
    st.field_locked = True
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, state_dir=tmp_path)
    eng._watchdog_cooldown_until = 10 ** 9
    eng.tick()  # baseline snapshot (first call happens during tick)
    for _ in range(3):
        eng._wide_snap_next_ts = 0.0
        eng._maybe_wide_snapshot()
    assert (tmp_path / "v10_wide_snapshot.json").exists()
    assert (tmp_path / "WIDE_LOOP_ALERT.json").exists()
    assert any(r.get("event") == "wide_loop_alert" for r in eng.recent_outcomes)
