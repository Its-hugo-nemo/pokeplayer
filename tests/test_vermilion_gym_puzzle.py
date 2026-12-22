"""Vermilion gym trash-can switch puzzle solver (Lt. Surge double lock)."""
from __future__ import annotations

from src.v10.ledger import ProgressLedger
from src.v10.skills import (
    ChallengeSkill,
    SkillContext,
    _VERMILION_CAN_NEIGHBORS,
    _VERMILION_CAN_TILES,
    _classify_vermilion_can_message,
)
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state


def _ctx(world, driver, st):
    ctx = SkillContext(driver, world)
    ctx.ledger = ProgressLedger()
    ctx.state = st
    return ctx


class _SeqDriver:
    """Minimal driver returning queued states for tap_button presses."""
    def __init__(self, states):
        self.states = list(states)

    def read_state(self):
        return self.states[0]

    def tap_button(self, btn, **k):
        s = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        if len(self.states) == 0:
            self.states = [s]
        return True, s

    def wait_until(self, pred, max_frames=60, **k):
        s = self.states[0]
        if pred(s):
            return True, s
        if len(self.states) > 1:
            self.states.pop(0)
            s = self.states[0]
        return pred(s), s

    def press_and_wait(self, keys, **k):
        return True, self.states[0]


def test_can_grid_and_neighbors_match_pokefirered():
    assert _VERMILION_CAN_TILES[1] == (1, 10)
    assert _VERMILION_CAN_TILES[5] == (9, 10)
    assert _VERMILION_CAN_TILES[15] == (9, 14)
    assert _VERMILION_CAN_NEIGHBORS[1] == [2, 6]
    assert _VERMILION_CAN_NEIGHBORS[5] == [4, 10]
    assert _VERMILION_CAN_NEIGHBORS[7] == [8, 6, 12, 2]


def test_message_classification():
    assert _classify_vermilion_can_message("Nope! There's only trash here.") == "nope"
    assert _classify_vermilion_can_message(
        "Hey! There's a switch under the trash! Turn it on! The first electric lock opened!") == "first"
    assert _classify_vermilion_can_message(
        "The second electric lock opened! The motorized door opened!") == "second"
    assert _classify_vermilion_can_message(
        "Nope! There's only trash here. Hey! The electric locks were reset!") == "reset"


def test_open_beams_makes_surge_reachable():
    world = World.load()
    assert world.path_to_adjacent("VermilionCity_Gym", (5, 19), (5, 2),
                                  avoid_warps=True) is None
    ChallengeSkill._open_vermilion_beams(world)
    adj = world.path_to_adjacent("VermilionCity_Gym", (5, 19), (5, 2), avoid_warps=True)
    assert adj is not None
    # walking through the doorway tile (5,6)/(5,7) is now possible
    assert world.maps["VermilionCity_Gym"].walkable(5, 6)
    assert world.maps["VermilionCity_Gym"].walkable(5, 7)


def test_puzzle_inspect_wrong_can_pops_queue():
    world = World.load()
    st0 = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                     party=[make_mon(level=20)])
    st0.facing = "UP"
    locked = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                        party=[make_mon(level=20)])
    locked.facing = "UP"
    locked.field_locked = True
    locked.dialogue = "Nope! There's only trash here."
    unlocked = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                          party=[make_mon(level=20)])
    unlocked.facing = "UP"
    driver = _SeqDriver([locked, unlocked])
    sk = ChallengeSkill(trainer_id=416, map_name="VermilionCity_Gym", kind="gym", order=3)
    ctx = _ctx(world, driver, st0)
    out = sk.step(ctx)
    assert "nope" in out.detail and sk._pz_queue == list(range(2, 16))


def test_puzzle_first_lock_moves_to_neighbors():
    world = World.load()
    st0 = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                     party=[make_mon(level=20)])
    st0.facing = "UP"
    locked = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                        party=[make_mon(level=20)])
    locked.facing = "UP"; locked.field_locked = True
    locked.dialogue = "Hey! There's a switch under the trash! Turn it on!"
    page2 = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                       party=[make_mon(level=20)])
    page2.facing = "UP"; page2.field_locked = True
    page2.dialogue = "The first electric lock opened!"
    unlocked = make_state(map_name="VermilionCity_Gym", x=1, y=11,
                          party=[make_mon(level=20)])
    unlocked.facing = "UP"
    driver = _SeqDriver([locked, page2, unlocked])
    sk = ChallengeSkill(trainer_id=416, map_name="VermilionCity_Gym", kind="gym", order=3)
    ctx = _ctx(world, driver, st0)
    out = sk.step(ctx)
    assert "first electric lock" in out.detail
    assert sk._pz_first == 1 and sk._pz_phase == "second"
    assert sk._pz_queue == [2, 6]


def test_puzzle_second_lock_opens_beams_and_solves():
    world = World.load()
    st0 = make_state(map_name="VermilionCity_Gym", x=5, y=11,
                     party=[make_mon(level=20)])
    st0.facing = "UP"
    locked = make_state(map_name="VermilionCity_Gym", x=5, y=11,
                        party=[make_mon(level=20)])
    locked.facing = "UP"; locked.field_locked = True
    locked.dialogue = "The second electric lock opened! The motorized door opened!"
    unlocked = make_state(map_name="VermilionCity_Gym", x=5, y=11,
                          party=[make_mon(level=20)])
    unlocked.facing = "UP"
    driver = _SeqDriver([locked, unlocked])
    sk = ChallengeSkill(trainer_id=416, map_name="VermilionCity_Gym", kind="gym", order=3)
    sk._pz_phase = "second"
    sk._pz_queue = [3, 7, 1]
    ctx = _ctx(world, driver, st0)
    out = sk.step(ctx)
    assert "second electric lock" in out.detail
    assert sk._pz_solved is True
    assert world.path_to_adjacent("VermilionCity_Gym", (5, 11), (5, 2), avoid_warps=True) is not None


def test_blocked_tile_avoided_not_rewalked():
    """Regression: remembered blocker (6,13) must route around, not repeat into it."""
    world = World.load()
    world.note_blocked("VermilionCity_Gym", (6, 13))
    st = make_state(map_name="VermilionCity_Gym", x=5, y=13, party=[make_mon(level=20)])
    st.visible_objects = []
    sk = ChallengeSkill(416, "VermilionCity_Gym", "gym", 3)
    sk._pz_phase = "scan"
    sk._pz_queue = [9, 10, 11, 12, 13, 14, 15]
    calls = []

    class _D:
        def read_state(self):
            return st

        def walk_step(self, step):
            calls.append(step)
            return type("R", (), {"state": st, "reason": "BLOCKED", "steps_completed": 0})()

    ctx = _ctx(world, _D(), st)
    sk._vermilion_puzzle(ctx, st)
    assert calls and calls[0].target_xy != (6, 13)


def test_beams_reopened_after_thunder_badge_on_fresh_world():
    """Restart after Surge: static pack has beams on; badge must reopen them."""
    from src.v10.skills import ChallengeSkill as CS
    world = World.load()
    assert world.path_to_adjacent("VermilionCity_Gym", (5, 3), (5, 19), avoid_warps=True) is None

    class _Ledger:
        badges = ["Boulder", "Cascade", "Thunder"]

        def trainer_defeated(self, tid):
            return tid == 416

    assert CS.open_beams_if_gym_cleared(world, _Ledger()) is True
    assert world.path_to_adjacent("VermilionCity_Gym", (5, 3), (5, 19), avoid_warps=True) is not None
