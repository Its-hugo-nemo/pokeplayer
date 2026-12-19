"""Runtime-blocked tiles must never strand the bot permanently.

Live failure (2026-12-18, MtMoon_B2F): a BLOCKED walk step recorded the target tile
in ``World.blocked_tiles``; over the run enough choke-point tiles were poisoned to
split the map's region graph, so every route task failed with
``no static route MtMoon_B2F (14,8) -> ...`` and the bot idled in the fossil chamber
for hours.  A service restart cleared ``blocked_tiles`` and the same path worked
immediately.  These tests pin the three structural guards:

1. runtime-blocked tiles expire (TTL) and the region graph heals by itself;
2. NavigateSkill forgets provisional blocks and re-plans before reporting no route;
3. a walk step confirms a block with one retry so a dropped press does not poison
   a tile in the first place.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.frame_driver import FrameDriver
from src.semantic_atlas import PathStep
from src.v10.loopguard import LoopGuard
from src.v10.runner import EngineV10
from src.v10.skills import NavigateSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_state

WORLD = World.load()

# Four tiles around the MtMoon_B2F fossil-chamber spot (14,8): poisoning all four
# isolates that tile as its own region (live trace: `no static route ... (14,8)`).
_CHAMBER_BLOCKS = [(14, 7), (14, 9), (13, 8), (15, 8)]


def test_runtime_blocked_tiles_expire_and_restore_the_route():
    w = World(WORLD.pack)
    now = [1000.0]
    w._clock = lambda: now[0]
    for tile in _CHAMBER_BLOCKS:
        w.note_blocked("MtMoon_B2F", tile)
    assert w.find_region_route("MtMoon_B2F", (14, 8), "CeruleanCity") is None

    now[0] += w.BLOCKED_TILE_TTL_SEC - 1
    assert w.find_region_route("MtMoon_B2F", (14, 8), "CeruleanCity") is None

    now[0] += 2
    assert w.find_region_route("MtMoon_B2F", (14, 8), "CeruleanCity") is not None
    assert not w.blocked_tiles.get("MtMoon_B2F")


def test_repeated_blocks_escalate_the_tile_ttl():
    """A permanently refused tile must not be re-tried every 2 minutes."""
    w = World(WORLD.pack)
    now = [1000.0]
    w._clock = lambda: now[0]
    w.note_blocked("Route24", (6, 30))
    assert w._blocked_ttl("Route24", (6, 30)) == w.BLOCKED_TILE_TTL_SEC
    now[0] += w.BLOCKED_TILE_TTL_SEC + 1
    w.note_blocked("Route24", (6, 30))          # blocked again after expiry
    assert w._blocked_ttl("Route24", (6, 30)) == w.BLOCKED_TILE_TTL_SEC * 2
    now[0] += w.BLOCKED_TILE_TTL_SEC * 2 - 1
    assert (6, 30) in w.runtime_blocked_tiles("Route24")
    for _ in range(10):
        w.note_blocked("Route24", (6, 30))
    assert w._blocked_ttl("Route24", (6, 30)) == w.BLOCKED_TILE_MAX_TTL_SEC
    w.clear_blocked("Route24")
    assert w._blocked_strikes.get("Route24") is None


def test_navigate_self_heals_poisoned_route_before_failing():
    w = World(WORLD.pack)
    for tile in _CHAMBER_BLOCKS:
        w.note_blocked("MtMoon_B2F", tile)
    assert w.find_region_route("MtMoon_B2F", (14, 8), "CeruleanCity") is None

    st = make_state(map_name="MtMoon_B2F", x=14, y=8, ui_screen="OVERWORLD")
    drv = FakeWorldDriver(w, st)
    ctx = SkillContext(drv, w, rom_ref=None, guard=LoopGuard())
    ctx.state = st
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status != "failed", out.detail
    assert "no static route" not in out.detail
    assert not w.blocked_tiles.get("MtMoon_B2F")


def _walk_driver(drop_first_presses: int):
    """FrameDriver whose bus moves one tile RIGHT after N dropped presses."""

    class _Bus:
        external_ticker = False

        def __init__(self):
            self.presses = 0
            self.state = make_state(map_name="Route3", x=10, y=9)

        def press_button(self, key, hold_frames=0, release_frames=0, run=False):
            self.presses += 1
            if self.presses > drop_first_presses:
                self.state.x += 1

        def tick_frames(self, count=1):
            return count

        def status(self):
            return 0, False, 0

    class _Decoder:
        def __init__(self, bus):
            self.bus = bus

        def read_state(self):
            return self.bus.state

    bus = _Bus()
    drv = FrameDriver(bus, _Decoder(bus), config=SimpleNamespace(
        target_fps=60, walk_hold_frames=12, walk_release_frames=4, ledge_wait_frames=40))
    return drv, bus


def test_walk_step_retries_a_dropped_press_before_reporting_blocked():
    drv, bus = _walk_driver(drop_first_presses=1)
    res = drv.walk_step(PathStep(direction="RIGHT", target_xy=(11, 9)))
    assert res.reached is True
    assert res.reason == "ARRIVED"
    assert bus.presses == 2


def test_walk_step_still_reports_blocked_after_the_confirmation_retry():
    drv, bus = _walk_driver(drop_first_presses=99)
    res = drv.walk_step(PathStep(direction="RIGHT", target_xy=(11, 9)))
    assert res.reached is False
    assert res.reason == "BLOCKED"
    assert bus.presses == 2


def test_watchdog_recovery_clears_runtime_blocked_tiles(tmp_path):
    w = World(WORLD.pack)
    st = make_state(map_name="Route3", x=10, y=9)
    st.ui_screen = "PC_STORAGE"
    st.field_locked = True
    st.dialogue = ""
    driver = FakeWorldDriver(w, st)
    driver.bus = None
    w.note_blocked("Route3", (10, 9))
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=w, state_dir=tmp_path)
    results = [eng.tick() for _ in range(20)]
    assert any(r.skill == "watchdog" for r in results)
    assert not w.blocked_tiles.get("Route3")
