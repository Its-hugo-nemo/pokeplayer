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


def test_even_train_travels_to_low_map_before_swapping_weakest_lead():
    # Lowest healthy member (Jigglypuff L3) is the trainee, but the skill must
    # first travel to a grass map low enough for that level; only on arrival is
    # the weak mon swapped into the lead (so it does not lead transit battles).
    party = _party()
    party[4].level = 5           # tie lowest at 5 so Route2 (wild max 5) is safe
    party[5].level = 5
    st = make_state(map_name="CeruleanCity", party=party)
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    out = skill.step(ctx)
    assert out.status == "running"
    assert ctx._fsms["party"].calls == []      # not yet at the low-level grass
    target = skill._pick_even_map(ctx, 5)
    assert target == "Route2", target
    assert TrainSkill._enc_max_level(WORLD.maps[target]) <= 5
    st.map_name = target
    st.x, st.y = 3, 3
    out2 = skill.step(ctx)
    assert out2.status == "running"
    assert ctx._fsms["party"].calls == [4]      # lowest-slot L5 Weedle swapped in
    assert st.party[0].species == "Weedle"
    out3 = skill.step(ctx)
    assert out3.status == "running"
    assert ctx._fsms["party"].calls == [4]      # already lead: no second swap
    assert skill._train_map == target
    assert skill._map_reachable(ctx, st, skill._train_map)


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
    st = make_state(map_name="PewterCity", x=16, y=16, party=_party())
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    m3 = skill._pick_even_map(ctx, 3)
    assert m3 is not None
    em3 = TrainSkill._enc_max_level(WORLD.maps[m3])
    assert em3 <= 5, (m3, em3)  # Route2 grass fits a L3 trainee
    skill._train_map = None
    m10 = skill._pick_even_map(ctx, 10)
    em10 = TrainSkill._enc_max_level(WORLD.maps[m10])
    assert 8 <= em10 <= 11, (m10, em10)


def test_runner_offers_bill_quest_instead_of_even_before_ticket():
    from src.v10.planner import Task as _Task
    st = make_state(map_name="Route4", x=84, y=17, party=_party(),
                    badges=["Boulder", "Cascade"])
    drv = FakeWorldDriver(WORLD, st)
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD)
    eng.memory = ModelMemory(goal_focus="even_party")
    ledger = ProgressLedger.from_state(st, WORLD, extra={})
    cands, _ = eng._build_decision_candidates(st, ledger, "fp-q")
    assert cands and cands[0].kind == "quest" and cands[0].param_dict.get("id") == "bill_ss_ticket"
    assert not any(t.key == "train(even=1,spread=2)" for t in cands)


def test_route4_east_cannot_use_mtmoon_warp_region_and_loops_via_route5():
    from src.v10.world import World as _W
    w = _W.load()
    assert w.region_of("Route4", (84, 17)) != w.region_of("Route4", (32, 5))
    r = w.find_region_route("Route4", (84, 17), "Route2", None)
    assert r is not None
    maps = [e.to_map for e in r]
    assert maps[0] == "CeruleanCity" and "Route5" in maps and maps[-1] == "Route2", maps


def test_build_skill_passes_even_params():
    st = make_state(map_name="CeruleanCity", party=_party())
    sk = build_skill(Task("train", (("even", 1), ("spread", 2))), st, WORLD,
                     ProgressLedger.from_state(st, WORLD, extra={}))
    assert isinstance(sk, TrainSkill) and sk.even and sk.spread == 2


def test_even_candidate_offered_first_for_any_focus_and_not_when_hurt():
    st = make_state(map_name="CeruleanCity", party=_party())
    drv = FakeWorldDriver(WORLD, st)
    eng = EngineV10(bus=None, decoder=drv.decoder, driver=drv, world=WORLD)
    ledger = ProgressLedger.from_state(st, WORLD, extra={})
    eng.memory = ModelMemory(goal_focus="even_party")
    cands, _blocked = eng._build_decision_candidates(st, ledger, "fp")
    assert cands and cands[0].key == "train(even=1,spread=2)"
    # The standing order must not depend on the commander's goal_focus (it was
    # overwritten to beat_major_trainers live and the bench stopped levelling).
    eng.memory = ModelMemory(goal_focus="beat_major_trainers")
    cands2, _ = eng._build_decision_candidates(st, ledger, "fp2")
    assert cands2 and cands2[0].key == "train(even=1,spread=2)"
    # A hurt party keeps the heal task first (even train waits).
    st.party[0].hp = 0
    eng.memory = ModelMemory(goal_focus="even_party")
    cands3, _ = eng._build_decision_candidates(st, ledger, "fp1")
    assert cands3 and cands3[0].kind == "heal"


def test_even_map_picks_route2_for_level5_from_route4_east_loop():
    # Route4's east pocket is an SCC separate from MtMoon's warp region; a
    # valid route to the low-level west now loops Cerulean -> Route5 -> Route6
    # -> Vermilion -> Route11 -> Diglett's Cave -> Route2 (after Bill's ticket
    # opens Route5).  Route4 itself (wild max 12) is too high for a L5 trainee.
    st = make_state(map_name="Route4", x=84, y=17, party=_party())
    ctx = _ctx(st)
    skill = TrainSkill(1, even=True, spread=2)
    pick = skill._pick_even_map(ctx, 5)
    assert pick == "Route2", pick
    assert TrainSkill._enc_max_level(WORLD.maps[pick]) <= 5
    assert skill._map_reachable(ctx, st, pick)


class FakeBattleFSM:
    def __init__(self, state):
        self.state = state
        self.switches = []

    def execute_switch(self, slot, expected_mon=None):
        from src.menu_fsms import MenuResult
        self.switches.append(int(slot))
        return MenuResult(True, "OK", f"switched to slot {slot}", self.state)


def test_battle_first_action_switches_weak_lead_to_strongest_partner():
    """Barrett's EXP split: weak lead stays a participant, switch resolves before
    the enemy move, strongest partner finishes the battle -> 50/50 EXP."""
    from src.v10.skills import BattleSkill
    party = [
        make_mon(slot=1, species_id=10, species="Caterpie", level=4, pid=5,
                 moves=["Tackle"], move_ids=[33], pp=[35], max_pp=[35]),
        make_mon(slot=2, species_id=8, species="Wartortle", level=30, pid=1),
    ]
    st = make_state(map_name="Route2", party=party)
    st.ui_screen = "BATTLE_ACTION"
    from src.contracts import LiveBattleState, VisibleEnemyBattler, VisibleEnemyTeamHUD
    st.battle = LiveBattleState(
        battle_type="WILD", is_double=False, active_own_slots=[1], own_battlers=[],
        visible_enemies=[VisibleEnemyBattler(battler_idx=1, species_id=16, species="Pidgey",
                                             level=5, hp_pct=100, status_code="OK")],
        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
    )
    drv = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(drv, WORLD, rom_ref=None)
    ctx.state = st
    ctx.ledger = ProgressLedger.from_state(st, WORLD, extra={})
    ctx._fsms["battle"] = FakeBattleFSM(st)
    skill = BattleSkill()                       # non-even battles keep the split
    out = skill.step(ctx)
    assert ctx._fsms["battle"].switches == [2]
    assert "lead split" in out.detail and "battle_switch" in out.detail
    # Even-party training (trainee_slot set) must NOT switch to the carry and
    # share EXP: only the lowest-level trainee is being trained.
    skill2 = BattleSkill(trainee_slot=1)
    out2 = skill2.step(ctx)
    assert "lead split" not in out2.detail, out2.detail
    assert skill2._lead_split_done is False
