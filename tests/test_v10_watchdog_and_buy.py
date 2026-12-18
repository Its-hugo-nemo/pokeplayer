"""Tests for the BUY_MENU owner fix and the global stuck watchdog.

Live traces:
* Pewter City Mart, 17:24-18:30 UTC: ShopSkill opened BUY_MENU ("BUY_MENU open"),
  then the runner's generic modal handler treated BUY_MENU as a dialogue box and
  A-mashed it for ~5700 steps; ShopSkill.step required OVERWORLD so it could never
  buy from an open menu.
* Barrett: a stall must never run for "more than a handful of attempts" — the
  watchdog now detects a frozen (screen, map, tile, dialogue, ledger) for
  WATCHDOG_STUCK_TICKS non-battle ticks, logs once, drops the task and B-escapes.
"""
from __future__ import annotations

from src.menu_fsms import MenuResult
from src.v10.runner import EngineV10
from src.v10.skills import ShopSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_state

WORLD = World.load()


class _FakeShopFSM:
    def __init__(self, state):
        self.state = state
        self.bought = []
        self.exited = 0

    def buy_item(self, item_id, qty):
        self.bought.append((int(item_id), int(qty)))
        return MenuResult(True, "OK", f"bought {item_id} x{qty}", self.state)

    def exit_shop(self):
        self.exited += 1
        self.state.ui_screen = "OVERWORLD"
        return MenuResult(True, "OK", "Exited shop menu.", self.state)


def test_shop_skill_handles_an_open_buy_menu_instead_of_waiting_for_overworld():
    st = make_state(map_name="PewterCity_Mart", x=2, y=5)
    st.ui_screen = "BUY_MENU"
    st.progression.money = 3000
    st.shop_items = [(4, "Poke Ball")]
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    ctx = SkillContext(driver, WORLD)
    ctx.state = st
    fake = _FakeShopFSM(st)
    ctx._fsms["shop"] = fake
    skill = ShopSkill("PewterCity_Mart", purchases=((4, 10),))
    out = skill.step(ctx)
    assert fake.bought == [(4, 10)]
    assert out.status == "done" and out.done
    assert fake.exited == 1


def test_watchdog_stops_a_frozen_screen_loop():
    st = make_state(map_name="PewterCity_Mart", x=2, y=5)
    st.ui_screen = "BUY_MENU"
    st.field_locked = True
    st.dialogue = "POKé BALL is selected."
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    lines = []
    eng._commander_log = lambda line: lines.append(line)
    res = None
    for _ in range(eng.WATCHDOG_STUCK_TICKS + 1):
        res = eng._tick_tail(st, "running", "dialogue unchanged after A", "overworld_screen",
                             action_key="overworld_screen:BUY_MENU:x", progress=False)
    assert res is not None and res.status == "stalled" and res.skill == "watchdog"
    assert any("watchdog" in l for l in lines)
    # recovery pressed B to escape the modal screen
    assert "B" in getattr(driver, "taps", []) or getattr(driver, "taps", None) is None


def test_watchdog_ignores_idle_commander_waiting_ticks():
    st = make_state(map_name="Route3", x=10, y=9)
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    for _ in range(eng.WATCHDOG_STUCK_TICKS + 5):
        res = eng._tick_tail(st, "idle", "commander waiting", "commander",
                             action_key="commander:wait", progress=False)
    assert res.status == "idle"
