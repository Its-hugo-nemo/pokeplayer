"""Tests for V10 cave encounter surface and unlatched task-pause recovery (P1i).

Covers:
1. Synthetic cave map (no tall_grass, land_mons encounters, passable floor,
   warps, objects, ledges) -> encounter_tiles, CatchSkill, TrainSkill walk
   reachable floor tiles without ``catch:nograss``.
2. Real pack ``MtMoon_B2F`` -> encounter tiles reachable from ``(12, 31)`` and
   ``Planner.catch_candidates`` resolves cave species there.
3. Planner excludes maps whose encounter sites are missing or unreachable and
   records skip reasons in ``last_skipped_candidates``.
4. Paused candidate with unknown ``required_state`` -> next tick selects an
   alternative candidate and clears ``_pending_failure`` instead of stalling.
5. No-candidate pause -> emits ``stalled`` once, does not latch forever, re-arms
   after cooldown, and still writes checkpoints on stable overworld ticks.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from src.contracts import BagPocketItem, BagState
from src.v10.ledger import ProgressLedger
from src.v10.planner import Planner, Task
from src.v10.runner import EngineV10
from src.v10.skills import CatchSkill, SkillContext, TrainSkill
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


def _synthetic_cave_world() -> World:
    pack = {
        "maps": {
            "Cave_Floor": {
                "id": "MAP_CAVE_FLOOR",
                "layout_width": 6,
                "layout_height": 5,
                "collision": [
                    "111111",
                    "100001",
                    "100001",
                    "100001",
                    "111111",
                ],
                "tall_grass": None,
                "ledges": [
                    "......",
                    "...S..",
                    "......",
                    "......",
                    "......",
                ],
                "warps": [{"x": 1, "y": 1, "dest_map_name": "", "dest_warp_id": 0}],
                "objects": [{"x": 4, "y": 1, "kind": "npc", "script": "", "graphics": ""}],
                "signs": [],
                "connections": [],
                "encounters": [
                    {"slot": "land_mons", "species_id": 41, "min_level": 8, "max_level": 10},
                ],
                "map_type": "MAP_TYPE_UNDERGROUND",
                "region": "",
            },
            "Ledge_Blocked_Grass": {
                "id": "MAP_LEDGE_BLOCKED",
                "layout_width": 5,
                "layout_height": 5,
                "collision": [
                    "11111",
                    "10101",
                    "10101",
                    "10101",
                    "11111",
                ],
                "tall_grass": [
                    "00000",
                    "00010",
                    "00010",
                    "00000",
                    "00000",
                ],
                "warps": [],
                "objects": [],
                "signs": [],
                "connections": [],
                "encounters": [
                    {"slot": "land_mons", "species_id": 19, "min_level": 3, "max_level": 4},
                ],
            },
        },
        "major_trainers": [],
        "trainer_names": {},
        "trainer_constants": {},
        "species_constants": {"SPECIES_ZUBAT": 41, "SPECIES_RATTATA": 19},
        "landmarks": [],
        "encounter_species_leafgreen": [41, 19],
        "gift_species": [],
        "static_species": [],
        "starter_species": [],
        "obtainable_species_single_cart": [41, 19],
        "heal_npcs": {},
        "evolutions": {},
    }
    return World(pack)


def test_synthetic_cave_encounter_tiles_and_skills_walk_floor():
    w = _synthetic_cave_world()
    tiles = set(w.encounter_tiles("Cave_Floor"))
    assert tiles, "cave with land_mons should expose passable floor tiles"
    assert (1, 1) not in tiles, "warp tile must be excluded"
    assert (4, 1) not in tiles, "object tile must be excluded"
    assert (3, 1) not in tiles, "ledge tile must be excluded"
    assert (2, 2) in tiles

    st = make_state(map_name="Cave_Floor", x=1, y=1, party=[make_mon(level=10)])
    st.bag = BagState(poke_balls=[BagPocketItem(item_id=4, name="Poke Ball", qty=5)])
    drv = FakeWorldDriver(w, st)
    ledger = ProgressLedger.from_state(st, w, extra={"dex_owned": set()})
    ctx = SkillContext(drv, w)
    ctx.state = st
    ctx.ledger = ledger

    catch_skill = CatchSkill("Cave_Floor", species_id=41)
    out1 = catch_skill.step(ctx)
    assert out1.status == "running" and out1.action_key != "catch:nograss"
    assert drv.actions, "CatchSkill must step onto a reachable cave floor tile"
    # Second step while already on floor tile must still step to an adjacent tile.
    out2 = catch_skill.step(ctx)
    assert out2.status == "running" and out2.action_key != "catch:nograss"
    assert len(drv.actions) >= 2

    # TrainSkill also walks cave floor tiles without train:nograss.
    train_skill = TrainSkill(level_target=15)
    out3 = train_skill.step(ctx)
    assert out3.status == "running" and out3.action_key != "train:nograss"
    assert len(drv.actions) >= 3


def test_full_party_catch_is_not_blocked():
    w = _synthetic_cave_world()
    st = make_state(map_name="Cave_Floor", x=2, y=2,
                    party=[make_mon(level=10 + i) for i in range(6)])
    st.bag = BagState(poke_balls=[BagPocketItem(item_id=4, name="Poke Ball", qty=5)])
    drv = FakeWorldDriver(w, st)
    ledger = ProgressLedger.from_state(st, w, extra={"dex_owned": set()})
    ctx = SkillContext(drv, w)
    ctx.state = st
    ctx.ledger = ledger
    out = CatchSkill("Cave_Floor", species_id=41).step(ctx)
    assert out.status != "blocked", out
    assert out.action_key != "catch:partyfull"
    assert out.detail != "party full"


def test_mt_moon_b2f_real_pack_encounter_tiles_and_planner():
    enc = WORLD.encounter_tiles("MtMoon_B2F")
    assert enc, "MtMoon_B2F has land_mons encounters and must yield floor tiles"
    target, path = WORLD.pick_encounter_targets("MtMoon_B2F", (12, 31))
    assert target is not None and path is not None

    p = Planner(WORLD)
    st = make_state(map_name="MtMoon_B2F", x=12, y=31, party=[make_mon(level=15)])
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}})
    # Zubat (41) is in MtMoon_B2F land_mons.
    cands = p.catch_candidates(ledger, [41])
    assert any(m == "MtMoon_B2F" and sid == 41 for m, sid, _ in cands)

    # CatchSkill on MtMoon_B2F at (12, 31) walks instead of failing catch:nograss.
    st.bag = BagState(poke_balls=[BagPocketItem(item_id=4, name="Poke Ball", qty=5)])
    drv = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    ctx.ledger = ledger
    out = CatchSkill("MtMoon_B2F", species_id=41).step(ctx)
    assert out.status == "running" and out.action_key != "catch:nograss"
    assert drv.actions


def test_planner_excludes_unreachable_grass_and_maps_nograss_prereq_none():
    w = _synthetic_cave_world()
    p = Planner(w)
    st = make_state(map_name="Ledge_Blocked_Grass", x=1, y=1, party=[make_mon(level=10)])
    ledger = ProgressLedger.from_state(st, w, extra={"dex_owned": set()})
    cands = p.catch_candidates(ledger, [19])
    assert not cands
    assert any(r["map"] == "Ledge_Blocked_Grass" and r["reason"] == "unreachable_encounter_site"
               for r in p.last_skipped_candidates)
    assert p.prerequisite_task(st, ledger, {"reason": "no_encounter_site", "required_state": "encounter_site"}) is None
    assert p.prerequisite_task(st, ledger, {"reason": "catch:nograss", "required_state": ""}) is None


class _MockBus:
    def save_state(self, _path: str) -> bool:
        return True


class _MockDecoder:
    def __init__(self, state):
        self._state = state

    def read_state(self):
        return self._state


class _MockDriver:
    def __init__(self, state):
        self.decoder = _MockDecoder(state)

    def close(self):
        pass


class _QueuedPlanner:
    def __init__(self, tasks: List[Task]):
        self.tasks = list(tasks)

    def prerequisite_task(self, _state, _ledger, _failure):
        return None

    def next_task(self, _state, _ledger, blocked_keys=None):
        blocked = blocked_keys or set()
        for t in self.tasks:
            if t.key not in blocked:
                return t
        return None


def _make_engine(tmp_path: Path, tasks: List[Task], cooldown: int = 5) -> EngineV10:
    st = make_state(map_name="Route3", x=10, y=9, party=[make_mon(level=15)])
    eng = EngineV10(
        world=WORLD,
        bus=_MockBus(),
        symbols=None,
        driver=_MockDriver(st),
        planner=_QueuedPlanner(tasks),
        state_dir=str(tmp_path),
        checkpoint_every=1,
    )
    eng.guard.task_retry_cooldown_steps = cooldown
    eng._observe = lambda: (st, ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8}}))
    return eng


def test_paused_candidate_skips_to_next_candidate_and_clears_pending_failure(tmp_path: Path):
    bad = Task("explore", (("map", "BadMap"),))
    good = Task("explore", (("map", "Route3"),))
    eng = _make_engine(tmp_path, [bad, good])
    eng._pending_failure = {
        "task": bad.key,
        "reason": "repeated_action",
        "required_state": "",
        "detail": "loop guard",
        "paused": True,
    }
    res = eng.tick()
    assert not res.stalled
    assert res.status == "done"
    assert res.task == good.label
    assert eng._pending_failure is None


def test_no_candidate_paused_emits_stalled_once_rearms_and_writes_checkpoint(tmp_path: Path):
    only = Task("explore", (("map", "BadMap"),))
    eng = _make_engine(tmp_path, [only], cooldown=4)
    state_fp = eng._state_fp(eng.driver.decoder.read_state(), ProgressLedger.from_state(
        eng.driver.decoder.read_state(), WORLD, extra={"dex_owned": {8}}
    ))
    # Exhaust retries on the only candidate.
    for _ in range(eng.guard.max_task_retries + 1):
        eng.guard.record_task_failure(only.key, reason="no_encounter_site", required_state="encounter_site",
                                       condition_fp=state_fp)
    eng._pending_failure = {
        "task": only.key,
        "reason": "no_encounter_site",
        "required_state": "encounter_site",
        "detail": "no encounter tiles",
        "paused": True,
    }

    r1 = eng.tick()
    assert r1.status == "stalled" and r1.stalled
    assert eng._pending_failure is None
    assert (tmp_path / "checkpoints" / "latest.json").exists(), "checkpoint must still be written"

    # Subsequent ticks during cooldown must not emit stalled every tick.
    statuses = [eng.tick().status for _ in range(2)]
    assert all(s == "idle" for s in statuses), f"expected idle during cooldown, got {statuses}"

    # After cooldown expires, the candidate is re-armed and attempted again.
    r_after = eng.tick()
    assert r_after.status in ("running", "done")
    assert r_after.task == only.label
