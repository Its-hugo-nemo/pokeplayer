"""Even-party training mode: level the weakest party members up to within 2 levels.

goal_focus=even_party offers a `train(even=1,spread=2)` candidate first; TrainSkill
swaps the weakest healthy non-egg member into the lead (wild battles give it EXP) and
picks the nearest reachable grass map whose wild levels fit the trainee.
"""

from __future__ import annotations

from src.menu_fsms import MenuResult
from src.v10.ledger import ProgressLedger
from src.v10.memory import ModelMemory
from src.v10.planner import Task
from src.v10.runner import EngineV10
from src.v10.skills import SkillContext, TrainSkill, build_skill
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


class FakePartyFSM:
    def __init__(self, state):
        self.state = state
        self.calls = []

    def swap_party_lead(self, slot):
        self.calls.append(int(slot))
        mon = self.state.party[slot - 1]
        rest = [p for i, p in enumerate(self.state.party, start=1) if i != int(slot)]
        new = [mon] + rest
        for i, p in enumerate(new, start=1):
            p.slot = i
        self.state.party = new
        return MenuResult(True, "OK", f"swapped {mon.species}", self.state)


def _party():
    return [
        make_mon(slot=1, species_id=8, species="Wartortle", level=28, pid=1),
        make_mon(slot=2, species_id=16, species="Pidgey", level=13, pid=2),
        make_mon(slot=3, species_id=19, species="Rattata", level=8, pid=3),
        make_mon(slot=4, species_id=13, species="Weedle", level=5, pid=4),
        make_mon(slot=5, species_id=10, species="Caterpie", level=4, pid=5),
        make_mon(slot=6, species_id=39, species="Jigglypuff", level=3, pid=6),
    ]


def _ctx(state):
    drv = FakeWorldDriver(WORLD, state)
    ctx = SkillContext(drv, WORLD, rom_ref=None, guard=None)
    ctx.state = state
    ctx.ledger = ProgressLedger.from_state(state, WORLD, extra={})
    ctx._fsms["party"] = FakePartyFSM(state)
    return ctx


def test_even_train_done_when_spread_within_two():
    st = make_state(map_name="CeruleanCity", party=[make_mon(slot=1, level=27), make_mon(slot=2, level=25, pid=2)])
    ctx = _ctx(st)
    out = TrainSkill(1, even=True, spread=2).step(ctx)
    assert out.status == "done" and out.done
    assert "even" in out.detail


def test_even_train_keeps_party_order_and_picks_weakest_map():
    # No overworld party-menu lead swap (that FSM is unreliable); the battle branch
    # switches the weakest member in for EXP instead.
    st = make_state(map_name="CeruleanCity", party=_party())
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    out = skill.step(ctx)
    assert out.status == "running"
    assert ctx._fsms["party"].calls == []
    assert st.party[0].species == "Wartortle"
    assert skill._train_map is not None
    assert TrainSkill._enc_max_level(WORLD.maps[skill._train_map]) <= 5


def test_even_trainee_slot_is_weakest_healthy_member():
    from src.v10.planner import Task as _Task
    st = make_state(map_name="CeruleanCity", party=_party())
    drv = FakeWorldDriver(WORLD, st)
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD)
    eng.active_task = _Task("train", (("even", 1), ("spread", 2)))
    assert eng._even_trainee_slot(st) == 6          # Jigglypuff L3
    st.party[5].hp = 0
    assert eng._even_trainee_slot(st) == 5          # next weakest healthy
    eng.active_task = _Task("train", (("level_target", 19), ("trainer", "MISTY")))
    assert eng._even_trainee_slot(st) == 0


def test_even_train_picks_level_appropriate_grass():
    st = make_state(map_name="CeruleanCity", party=_party())
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    m3 = skill._pick_even_map(ctx, 3)
    assert m3 is not None
    em3 = TrainSkill._enc_max_level(WORLD.maps[m3])
    assert em3 <= 5, (m3, em3)  # weakest reachable grass (Route1/Route2)
    skill._train_map = None
    m10 = skill._pick_even_map(ctx, 10)
    em10 = TrainSkill._enc_max_level(WORLD.maps[m10])
    assert 8 <= em10 <= 11, (m10, em10)


def test_build_skill_passes_even_params():
    st = make_state(map_name="CeruleanCity", party=_party())
    sk = build_skill(Task("train", (("even", 1), ("spread", 2))), st, WORLD,
                     ProgressLedger.from_state(st, WORLD, extra={}))
    assert isinstance(sk, TrainSkill) and sk.even and sk.spread == 2


def test_even_candidate_offered_first_only_for_even_focus_and_not_when_hurt():
    st = make_state(map_name="CeruleanCity", party=_party())
    drv = FakeWorldDriver(WORLD, st)
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD)
    ledger = ProgressLedger.from_state(st, WORLD, extra={})
    eng.memory = ModelMemory(goal_focus="even_party")
    cands, _blocked = eng._build_decision_candidates(st, ledger, "fp")
    assert cands and cands[0].key == "train(even=1,spread=2)"
    # Other focuses do not get the even order.
    eng.memory = ModelMemory(goal_focus="all_gym_badges")
    cands2, _ = eng._build_decision_candidates(st, ledger, "fp")
    assert all(c.key != "train(even=1,spread=2)" for c in cands2)
    # A hurt party keeps the heal task first (even train waits).
    st.party[0].hp = 0
    eng.memory = ModelMemory(goal_focus="even_party")
    cands3, _ = eng._build_decision_candidates(st, ledger, "fp1")
    assert cands3 and cands3[0].kind == "heal"


def test_even_map_skips_maps_behind_one_way_ledges():
    # Route4 is one-way west->east: standing on its Cerulean-side segment, the
    # map graph can reach Route1/Route2 via a warp that is not locally walkable.
    st = make_state(map_name="Route4", x=107, y=12, party=_party())
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    pick = skill._pick_even_map(ctx, 3)
    assert pick is not None
    assert pick not in ("Route1", "Route2")
    assert skill._map_reachable(ctx, st, pick)
