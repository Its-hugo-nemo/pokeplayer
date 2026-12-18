"""Tests for p1u/p1v + heal threshold: BUY_MENU owner, watchdog, pacing, 20% heal.

Live traces:
* Pewter City Mart 18:14-18:34 UTC: ShopSkill opened BUY_MENU, the generic modal
  handler A-mashed it ~5700 steps (ShopSkill refused non-OVERWORLD, the runner
  intercepted BUY_MENU before the skill).
* Global watchdog: repeated normalized tick signatures (alternating running /
  stalled details) over a rolling window -> B-out, drop order, STUCK_ALERT.json.
* Pacing: sync tick_frames() ran uncapped (hundreds of fps -> sped-up game).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from src.frame_driver import FrameDriver
from src.menu_fsms import MenuResult
from src.v10.planner import party_needs_healing
from src.v10.runner import EngineV10
from src.v10.skills import ShopSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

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


def test_shop_skill_buys_from_an_open_buy_menu():
    st = make_state(map_name="PewterCity_Mart", x=2, y=5)
    st.ui_screen = "BUY_MENU"
    st.progression.money = 3000
    st.shop_items = [(4, "Poke Ball")]
    driver = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(driver, WORLD)
    ctx.state = st
    fake = _FakeShopFSM(st)
    ctx._fsms["shop"] = fake
    skill = ShopSkill("PewterCity_Mart", purchases=((4, 10),))
    out = skill.step(ctx)
    assert fake.bought == [(4, 10)]
    assert out.status == "done" and out.done
    assert fake.exited == 1


def test_shop_skill_refuses_unaffordable_purchase_before_opening_shop():
    st = make_state(map_name="PewterCity_Mart", x=2, y=5)
    st.progression.money = 196
    driver = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(driver, WORLD)
    ctx.state = st
    ctx.rom_ref = SimpleNamespace(items={4: SimpleNamespace(price=200)})
    ctx._fsms["shop"] = _FakeShopFSM(st)
    out = ShopSkill("PewterCity_Mart", purchases=((4, 10),)).step(ctx)
    assert out.status == "failed" and out.reason == "insufficient_money"


def test_watchdog_aborts_a_frozen_screen_loop(tmp_path):
    st = make_state(map_name="Route3", x=10, y=9)
    st.ui_screen = "PC_STORAGE"
    st.field_locked = True
    st.dialogue = ""
    driver = FakeWorldDriver(WORLD, st)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, state_dir=tmp_path)
    results = [eng.tick() for _ in range(20)]
    wd = [r for r in results if r.skill == "watchdog"]
    assert wd, "frozen screen loop must trip the watchdog"
    assert wd[0].status == "stalled"
    assert (tmp_path / "STUCK_ALERT.json").exists()


def test_party_heal_threshold_is_20_percent():
    assert party_needs_healing(make_state(party=[make_mon(hp=5, max_hp=25)]))   # 20%
    assert not party_needs_healing(make_state(party=[make_mon(hp=6, max_hp=25)]))  # 24%


def test_frame_driver_paces_to_real_gba_speed_when_enabled():
    class _Bus:
        external_ticker = False

        def __init__(self):
            self.n = 0

        def tick_frames(self, count=1):
            self.n += count
            return self.n

        def status(self):
            return self.n, False, 0

    drv = FrameDriver.__new__(FrameDriver)
    drv.bus = _Bus()
    drv.config = SimpleNamespace(target_fps=60)
    drv.pace_1x = True
    t0 = time.perf_counter()
    for _ in range(6):
        drv._advance_one_frame()
    dt = time.perf_counter() - t0
    assert dt >= 6 * (1.0 / 60.0) * 0.8, f"expected 1x pacing, 6 frames took {dt:.3f}s"
    drv.pace_1x = False
    t0 = time.perf_counter()
    for _ in range(60):
        drv._advance_one_frame()
    assert time.perf_counter() - t0 < 0.3


def test_textbox_unresponsive_after_three_rounds_presses_b():
    from tests.test_v10_stalls import ScriptedDriver
    st = make_state(ui_screen="DIALOGUE", dialogue="OAK: Welcome to the world of POKEMON!")
    st.field_locked = True
    driver = ScriptedDriver([st])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)
    eng._watchdog_cooldown_until = 10 ** 9  # this test covers the text-box round bound
    results = [eng.tick() for _ in range(26)]
    assert any("task dropped" in r.detail for r in results)
    assert "B" in driver.taps
