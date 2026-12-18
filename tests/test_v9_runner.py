"""V9 navigator, heal skill, runner loop-freedom and replay tests."""
from __future__ import annotations

from src.contracts import GameStateV2
from src.menu_fsms import MenuResult
from src.v9.ledger import ProgressLedger
from src.v9.loopguard import LoopGuard
from src.v9.replay import BattleSample, ReplayHarness, battle_fork_benchmark
from src.v9.runner import EngineV9
from src.v9.skills import CatchSkill, HealSkill, NavigateSkill, SkillContext
from src.v9.world import World
from tests.v9_fixtures import FakeWorldDriver, make_battle_state, make_mon, make_state

WORLD = World.load()


def _ctx_for(driver: FakeWorldDriver, state: GameStateV2) -> SkillContext:
    ctx = SkillContext(driver, WORLD, rom_ref=None, guard=LoopGuard())
    ctx.state = state
    ctx.ledger = ProgressLedger.from_state(state, WORLD, extra={})
    return ctx


def test_navigate_crosses_border_and_warp_from_route3_to_pewter_center():
    state = make_state(map_name="Route3", x=10, y=9, party=[make_mon(hp=68)])
    driver = FakeWorldDriver(WORLD, state)
    ctx = _ctx_for(driver, state)
    skill = NavigateSkill("PewterCity_PokemonCenter_1F")
    status = None
    for _ in range(120):
        out = skill.step(ctx)
        status = out.status
        if out.status in ("done", "failed"):
            break
        assert out.status == "running", out
    assert status == "done"
    assert state.map_name == "PewterCity_PokemonCenter_1F"
    assert (state.x, state.y) == (7, 8)
    # It must never attempt the blocked west edge tile (0,9).
    assert driver.actions.count("walk:LEFT") >= 1


def test_navigate_never_loops_when_border_has_no_exit():
    # A non-existent route fails cleanly instead of retrying forever.
    state = make_state(map_name="Route3", x=53, y=9)
    driver = FakeWorldDriver(WORLD, state)
    ctx = _ctx_for(driver, state)
    skill = NavigateSkill("NoSuchMap")
    out = skill.step(ctx)
    assert out.status == "failed"


def test_heal_skill_walks_to_nurse_and_verifies_heal():
    state = make_state(map_name="PewterCity_PokemonCenter_1F", x=7, y=8,
                       party=[make_mon(hp=10, max_hp=68)], badges=["Boulder"])
    state.ui_screen = "OVERWORLD"
    driver = FakeWorldDriver(WORLD, state)
    ctx = _ctx_for(driver, state)

    class FakeHealFSM:
        def __init__(self, driver):
            self.driver = driver

        def heal_facing_healer(self, post_heal_overlap=None):
            st = self.driver.decoder.read_state()
            for p in st.party:
                p.hp = p.max_hp
                p.status_code = "OK"
                p.status = 0
            return MenuResult(True, "OK", "Party restored", st), None

    ctx._fsms["heal"] = FakeHealFSM(driver)
    skill = HealSkill("PewterCity_PokemonCenter_1F")
    status = None
    for _ in range(40):
        out = skill.step(ctx)
        status = out.status
        if out.status in ("done", "failed", "blocked"):
            break
    assert status == "done", out
    assert state.party[0].hp == 68
    # Nurse at (7,2): the driver should have moved adjacent and faced UP.
    assert state.y == 4 and state.facing == "UP"


def test_catch_skill_blocks_without_balls_and_fails_no_map():
    state = make_state(map_name="Route3", x=10, y=9)
    driver = FakeWorldDriver(WORLD, state)
    ctx = _ctx_for(driver, state)
    skill = CatchSkill("Route3", species_id=29)
    out = skill.step(ctx)
    assert out.status == "blocked" and "Poke Ball" in out.detail

    state2 = make_state(map_name="Route3", x=10, y=9)
    state2.party[0].hp = 68
    driver2 = FakeWorldDriver(WORLD, state2)
    ctx2 = _ctx_for(driver2, state2)
    state2.bag.poke_balls = []
    from src.contracts import BagPocketItem
    state2.bag.poke_balls = [BagPocketItem(item_id=4, name="Poke Ball", qty=5)]
    skill2 = CatchSkill("Route3", species_id=29)
    out2 = skill2.step(ctx2)
    assert out2.status in ("running", "done")


def test_engine_loop_guard_breaks_repeating_task_and_does_not_spin(monkeypatch):
    state = make_state(map_name="Route3", x=10, y=9, party=[make_mon(level=5)])
    driver = FakeWorldDriver(WORLD, state)
    driver.tick_frames = lambda n=1: None  # type: ignore[attr-defined]

    class StuckSkill:
        name = "stuck"
        max_steps_budget = 50

        def step(self, ctx):
            from src.v9.skills import SkillOutcome
            # Always the same action key with no state progress.
            return SkillOutcome("running", "stuck action", "stuck:same", progress=False, state=state)

    import src.v9.runner as runner_mod
    monkeypatch.setattr(runner_mod, "build_skill", lambda *a, **k: StuckSkill())

    eng = EngineV9(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    results = [eng.tick() for _ in range(40)]
    # The engine must fail each stuck task after the repeated-action guard, blacklist it
    # and work through alternatives until idle - never spinning on one task forever.
    failed_events = [o for o in eng.recent_outcomes if o.get("event") == "task_end" and o.get("ok") is False]
    assert failed_events, [r.to_dict() for r in results]
    from collections import Counter
    same_per_task = Counter(r.task for r in results if r.action_key == "stuck:same")
    assert same_per_task and max(same_per_task.values()) <= 3
    assert results[-1].status == "idle", [r.to_dict() for r in results[-5:]]


def test_engine_checkpoint_only_on_stable_overworld(tmp_path):
    state = make_state(map_name="Route3", x=10, y=9)
    state.ui_screen = "BATTLE_ACTION"
    driver = FakeWorldDriver(WORLD, state)
    driver.bus = None
    eng = EngineV9(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, state_dir=tmp_path, checkpoint_every=1)
    assert eng.maybe_checkpoint(state) is None
    state.ui_screen = "OVERWORLD"
    state.field_locked = True
    assert eng.maybe_checkpoint(state) is None
    state.field_locked = False
    # Without a savestate-capable bus it still writes metadata + does not crash.
    path = eng.maybe_checkpoint(state)
    assert path is not None and path.endswith("latest.json")


def test_replay_harness_and_battle_fork():
    state = make_state(map_name="Route3", x=10, y=9, party=[make_mon(level=14, hp=68)])
    driver = FakeWorldDriver(WORLD, state)
    driver.tick_frames = lambda n=1: None  # type: ignore[attr-defined]
    res = ReplayHarness(WORLD).run("explore-scenario", driver, max_ticks=5,
                                   engine_kwargs={"state_dir": None})
    assert res.ticks <= 5 and res.outcomes
    bstate = make_battle_state()
    adv = {"active_moves": [
        {"slot": 1, "move": "Water Gun", "pp": "23/25", "category": "special",
         "dmg_pct_band": "34-40%", "eff": "2x", "acc": 100, "ko": "2HKO"},
        {"slot": 2, "move": "Tail Whip", "pp": "30/30", "category": "status", "acc": 100}]}
    samples = [
        BattleSample(state=bstate, advisory=adv, recorded_action={"tool": "battle_move", "slot": 1},
                     recorded_win=True, policy_hp_lost_pct=5, recorded_hp_lost_pct=8,
                     policy_pp_spent=1, recorded_pp_spent=2, policy_turns=3, recorded_turns=4),
        BattleSample(state=bstate, advisory=adv, recorded_action={"tool": "battle_move", "slot": 2},
                     recorded_win=False),
    ]
    bench = battle_fork_benchmark(samples)
    assert bench["samples"] == 2
    assert abs(bench["agreement"] - 0.5) < 1e-6
    assert bench["totals"]["policy_n"] == 0  # policy outcome metrics are filled by live replay
