"""Tests for V10 one-way ledge extraction, directed A*, reachability, and Navigator."""
from __future__ import annotations

from typing import List

from src.contracts import BagPocketItem
from src.frame_driver import WalkResult
from src.semantic_atlas import PathStep
from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner
from src.v10.skills import CatchSkill, NavigateSkill, SkillContext
from src.v10.world import DIRS, World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state


def _make_world(
    name: str,
    collision: List[str],
    ledges: List[str] | None = None,
    tall_grass: List[str] | None = None,
    encounters: List[dict] | None = None,
) -> World:
    h = len(collision)
    w = len(collision[0]) if h else 0
    return World({
        "version": 2,
        "maps": {
            name: {
                "id": f"MAP_{name.upper()}",
                "layout_width": w,
                "layout_height": h,
                "collision": collision,
                "ledges": ledges,
                "tall_grass": tall_grass,
                "connections": [],
                "warps": [],
                "objects": [],
                "signs": [],
                "encounters": encounters or [],
            }
        },
        "major_trainers": [],
    })


class LedgeRecordingDriver(FakeWorldDriver):
    """FakeWorldDriver that records PathSteps and executes 2-tile ledge jumps."""

    def __init__(self, world: World, state) -> None:
        super().__init__(world, state)
        self.steps_seen: List[PathStep] = []

    def walk_step(self, step: PathStep) -> WalkResult:
        self.steps_seen.append(step)
        if not step.is_ledge:
            return super().walk_step(step)
        st = self.state
        m = self.world.map(st.map_name)
        dx, dy = DIRS[step.direction]
        assert m is not None
        assert m.ledge_at(st.x + dx, st.y + dy) == step.direction
        lx, ly = st.x + 2 * dx, st.y + 2 * dy
        assert m.walkable(lx, ly)
        self.actions.append(f"ledge:{step.direction}")
        st.x, st.y = lx, ly
        st.facing = step.direction
        st.frame += 32
        return WalkResult(True, "ARRIVED", st, steps_completed=1)


def test_synthetic_one_way_ledge_row_and_non_standable():
    w = _make_world(
        "SynthLedge",
        collision=["0000000"] * 7,
        ledges=[
            ".......",
            ".......",
            ".......",
            "SSSSSSS",
            ".......",
            ".......",
            ".......",
        ],
    )
    m = w.map("SynthLedge")
    assert m is not None
    # Ledge tiles are never standable.
    assert not m.walkable(3, 3)
    assert m.ledge_at(3, 3) == "DOWN"
    assert m.walkable(3, 2) and m.walkable(3, 4)

    # North -> South jumps the ledge in one step to (3, 4).
    path = w.find_tile_path("SynthLedge", (3, 1), (3, 5))
    assert path == [(3, 2), (3, 4), (3, 5)]
    assert (3, 3) not in path
    steps = w.path_steps("SynthLedge", (3, 1), path)
    assert steps == [
        PathStep("DOWN", (3, 2), is_ledge=False),
        PathStep("DOWN", (3, 4), is_ledge=True),
        PathStep("DOWN", (3, 5), is_ledge=False),
    ]

    # South -> North cannot jump up the ledge.
    assert w.find_tile_path("SynthLedge", (3, 5), (3, 1)) is None

    # Standing on a ledge tile is never suggested even with allow_goal_blocked=True.
    assert w.find_tile_path("SynthLedge", (3, 1), (3, 3), allow_goal_blocked=True) is None


def test_ledge_grid_alignment_short_rows():
    w = _make_world(
        "ShortLedge",
        collision=["00000"] * 4,
        ledges=["..S", ".."],
    )
    m = w.map("ShortLedge")
    assert m is not None
    assert m.ledges == ["..S..", ".....", ".....", "....."]
    assert m.ledge_at(2, 0) == "DOWN"
    assert m.ledge_at(4, 3) is None


def test_real_pack_route4_ledges_and_cerulean_route():
    world = World.load()
    assert world.pack["version"] >= 2
    r4 = world.map("Route4")
    r3 = world.map("Route3")
    assert r4 is not None and r4.ledges is not None
    assert r3 is not None and r3.ledges is not None
    assert any("S" in row for row in r4.ledges)
    assert any("S" in row for row in r3.ledges)

    # From Route4 (11, 19) (west of Mt. Moon), all RIGHT exits are unreachable.
    exits = world.border_exits("Route4", "RIGHT")
    assert exits
    assert all(world.find_tile_path("Route4", (11, 19), ex) is None for ex in exits)

    # Region-aware routing (p1g): the only walking route to Cerulean City leaves
    # Route 4's west region through the Mt Moon cave, so the first hop is the
    # Route4 (19,5) warp into MtMoon_1F, not the unreachable RIGHT border.
    st = make_state(map_name="Route4", x=11, y=19, party=[make_mon(level=15)])
    drv = LedgeRecordingDriver(world, st)
    ctx = SkillContext(drv, world)
    ctx.state = st
    rr = world.find_region_route("Route4", (11, 19), "CeruleanCity")
    assert rr and rr[0].kind == "warp" and rr[0].to_map == "MtMoon_1F" and rr[0].warp_xy == (19, 5)
    out = NavigateSkill("CeruleanCity").step(ctx)
    assert out.status == "running", out

    # From Mt. Moon east exit (32, 5), a path to RIGHT border exists via >=1 ledge jump.
    paths = [p for ex in exits if (p := world.find_tile_path("Route4", (32, 5), ex)) is not None]
    assert paths
    best = min(paths, key=len)
    steps = world.path_steps("Route4", (32, 5), best)
    assert any(s.is_ledge for s in steps)

    # Multi-segment map route Route3 -> MtMoon_1F -> Route4 -> CeruleanCity resolves cleanly.
    assert world.find_map_route("Route3", "MtMoon_1F") is not None
    assert world.find_map_route("MtMoon_1F", "Route4") is not None
    assert world.find_map_route("Route4", "CeruleanCity") is not None


def test_nearest_reachable_grass_beyond_96_manhattan_cap():
    # 20x20 map: >100 unreachable grass tiles near (1, 1) walled off by '1',
    # and one reachable grass tile at (18, 18) behind an east-facing ledge at (10, 1).
    coll = [["0"] * 20 for _ in range(20)]
    grass = [["0"] * 20 for _ in range(20)]
    ledges = [["."] * 20 for _ in range(20)]

    # Box of 11x11 unreachable grass tiles at x=1..11, y=3..13 (121 tiles, all closer than (18,18)).
    for x in range(0, 13):
        coll[2][x] = "1"
        coll[14][x] = "1"
    for y in range(2, 15):
        coll[y][0] = "1"
        coll[y][12] = "1"
    for y in range(3, 14):
        for x in range(1, 12):
            grass[y][x] = "1"

    # Separate east side with a one-way 'E' ledge at x=10, y=1 (blocked everywhere else on x=10).
    for y in range(20):
        if y != 1:
            coll[y][10] = "1"
    ledges[1][10] = "E"
    grass[18][18] = "1"

    w = _make_world(
        "FarGrass",
        collision=["".join(r) for r in coll],
        ledges=["".join(r) for r in ledges],
        tall_grass=["".join(r) for r in grass],
    )
    target, path = w.nearest_reachable_grass("FarGrass", (1, 1))
    assert target == (18, 18)
    assert path is not None and path[-1] == (18, 18)
    steps = w.path_steps("FarGrass", (1, 1), path)
    assert any(s.is_ledge and s.direction == "RIGHT" and s.target_xy == (11, 1) for s in steps)


def test_planner_and_catch_grass_reachable_only_via_ledge():
    w = _make_world(
        "LedgeGrass",
        collision=[
            "00000",
            "00000",
            "00000",
            "00000",
            "00000",
            "00000",
        ],
        ledges=[
            ".....",
            ".....",
            "SSSSS",
            ".....",
            ".....",
            ".....",
        ],
        tall_grass=[
            "00000",
            "00000",
            "00000",
            "00000",
            "00000",
            "00100",
        ],
        encounters=[{"species_id": 19, "slot": "land_mons", "min_level": 3, "max_level": 5}],
    )
    reachable = w.reachable_tiles_from("LedgeGrass", (2, 1))
    assert (2, 5) in reachable
    assert (2, 2) not in reachable

    st = make_state(map_name="LedgeGrass", x=2, y=1, party=[make_mon(level=10)])
    st.bag.poke_balls = [BagPocketItem(item_id=4, name="Poke Ball", qty=5)]
    ledger = ProgressLedger.from_state(st, w, extra={"dex_owned": set()})
    cands = Planner(w).catch_candidates(ledger, [19])
    assert cands and cands[0][0] == "LedgeGrass"

    drv = LedgeRecordingDriver(w, st)
    ctx = SkillContext(drv, w)
    ctx.state = st
    ctx.ledger = ledger
    out = CatchSkill("LedgeGrass", species_id=19).step(ctx)
    assert out.status == "running"
    assert (drv.state.x, drv.state.y) == (2, 5)
    assert any(s.is_ledge and s.direction == "DOWN" and s.target_xy == (2, 3) for s in drv.steps_seen)


def test_navigator_emits_is_ledge_pathstep():
    w = _make_world(
        "NavLedge",
        collision=["00000"] * 6,
        ledges=[
            ".....",
            ".....",
            "SSSSS",
            ".....",
            ".....",
            ".....",
        ],
    )
    st = make_state(map_name="NavLedge", x=2, y=1, party=[make_mon(level=10)])
    drv = LedgeRecordingDriver(w, st)
    ctx = SkillContext(drv, w)
    ctx.state = st
    out = NavigateSkill("NavLedge", target_xy=(2, 5)).step(ctx)
    assert out.status == "done"
    assert (drv.state.x, drv.state.y) == (2, 5)
    assert any(s.is_ledge and s.direction == "DOWN" and s.target_xy == (2, 3) for s in drv.steps_seen)
