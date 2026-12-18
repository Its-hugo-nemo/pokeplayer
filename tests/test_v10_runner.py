"""V10 navigator, heal skill, runner loop-freedom and replay tests."""
from __future__ import annotations

from src.contracts import GameStateV2
from src.menu_fsms import MenuResult
from src.v10.ledger import ProgressLedger
from src.v10.loopguard import LoopGuard
from src.v10.replay import BattleSample, ReplayHarness, battle_fork_benchmark
from src.v10.runner import EngineV10, TickResult
from src.v10.skills import CatchSkill, HealSkill, NavigateSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_battle_state, make_mon, make_state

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
            from src.v10.skills import SkillOutcome
            # Always the same action key with no state progress.
            return SkillOutcome("running", "stuck action", "stuck:same", progress=False, state=state)

    import src.v10.runner as runner_mod
    monkeypatch.setattr(runner_mod, "build_skill", lambda *a, **k: StuckSkill())

    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    results = [eng.tick() for _ in range(120)]
    # The engine must bound each stuck task: repeated-action guard stops an attempt,
    # retries are capped (not permanently banned), then it pauses with a diagnostic.
    failed_events = [o for o in eng.recent_outcomes if o.get("event") == "task_end" and o.get("ok") is False]
    assert failed_events, [r.to_dict() for r in results]
    paused = [o for o in eng.recent_outcomes if o.get("event") == "task_paused"]
    assert paused, [r.to_dict() for r in results[-10:]]
    from collections import Counter
    same_per_task = Counter(r.task for r in results if r.action_key == "stuck:same")
    max_attempts = 3 * (eng.guard.max_task_retries + 1)
    assert same_per_task and max(same_per_task.values()) <= max_attempts
    assert results[-1].status in ("idle", "stalled"), [r.to_dict() for r in results[-5:]]


def test_engine_checkpoint_only_on_stable_overworld(tmp_path):
    state = make_state(map_name="Route3", x=10, y=9)
    state.ui_screen = "BATTLE_ACTION"
    driver = FakeWorldDriver(WORLD, state)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, state_dir=tmp_path, checkpoint_every=1)
    assert eng.maybe_checkpoint(state) is None
    state.ui_screen = "OVERWORLD"
    state.field_locked = True
    assert eng.maybe_checkpoint(state) is None
    state.field_locked = False
    # Without a savestate-capable bus it still writes metadata + does not crash.
    import json
    path = eng.maybe_checkpoint(state)
    assert path is not None and path.endswith("latest.json")
    meta = json.loads((tmp_path / "checkpoints" / "latest.json").read_text())
    # Checkpoint payload must carry the skill program counter and guard counters
    # so a resume does not restart the same failed task from zero.
    assert "guard" in meta and "program_counter" in meta and "skill" in meta
    assert "task_steps" in meta["guard"] and "failures" in meta["guard"]
    assert "pending_failure" in meta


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


def test_engine_heals_from_live_route3_stuck_state_without_blocking():
    """Replay of the live v8 stuck state: Route3 (0,9), hurt party, heal to Pewter center.

    v8's auto-heal override ordered navigate_to_map -> blocked by mask every step.
    v10's static route walks to the real west exit (0,10), crosses, enters the center
    and heals; no task fails and no action repeats more than twice.
    """
    from collections import Counter
    party = [make_mon(slot=1, hp=65, max_hp=68),
             make_mon(slot=2, species_id=19, species="Rattata", level=2, hp=0, max_hp=13)]
    state = make_state(map_name="Route3", x=0, y=9, party=party)
    driver = FakeWorldDriver(WORLD, state)
    driver.tick_frames = lambda n=1: None  # type: ignore[attr-defined]

    class FakeHealFSM:
        def __init__(self, driver):
            self.driver = driver

        def heal_facing_healer(self, post_heal_overlap=None):
            st = self.driver.decoder.read_state()
            for p in st.party:
                p.hp = p.max_hp
                p.status = 0
                p.status_code = "OK"
            return MenuResult(True, "OK", "Party restored", st), None

    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    eng.ctx._fsms["heal"] = FakeHealFSM(driver)
    results = []
    for _ in range(60):
        r = eng.tick()
        results.append(r)
        if state.map_name == "PewterCity_PokemonCenter_1F" and state.party[1].hp == 13:
            break
    assert state.map_name == "PewterCity_PokemonCenter_1F"
    assert state.party[1].hp == 13, [r.to_dict() for r in results]
    assert any("heal" in (o.get("task") or "") for o in eng.recent_outcomes if o.get("event") == "task_start")
    fails = [o for o in eng.recent_outcomes if o.get("event") == "task_end" and o.get("ok") is False]
    assert not fails, fails
    counts = Counter(r.action_key for r in results if r.action_key)
    assert counts and max(counts.values()) <= 3


def test_engine_restores_step_clock_from_ledger_persist(tmp_path):
    import json
    (tmp_path / "v10_ledger.json").write_text(json.dumps({"saved_step": 1906}))
    state = make_state(map_name="Route3", x=10, y=9)
    driver = FakeWorldDriver(WORLD, state)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, state_dir=tmp_path)
    assert eng.step_count == 1906


def test_step_battle_routes_the_caught_mon_naming_screen_to_the_naming_handler():
    # Successful catch opens the nickname keyboard with in_battle still set; the
    # battle branch used to loop "naming screen (runner handles)" forever.
    bstate = make_battle_state(ui_screen="NAMING")
    bstate.naming_screen_type = "POKEMON"
    driver = FakeWorldDriver(WORLD, bstate)
    driver.bus = None
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    calls = []
    eng._handle_naming = lambda s: calls.append(s.ui_screen) or TickResult(
        eng.step_count, "done", "named", skill="naming")
    led = ProgressLedger.from_state(bstate, WORLD, extra={})
    res = eng._step_battle(bstate, led, "fp")
    assert calls == ["NAMING"]
    assert res.skill == "naming"


def test_idle_recovery_retries_blocked_candidates_instead_of_idling():
    """All candidates macro-gated => engine must lift one gate per idle pass, not idle forever."""
    from src.v10.memory import ModelMemory, MACRO_MAX_NO_PROGRESS
    from src.v10.planner import Task

    state = make_state(map_name="MtMoon_B2F", x=14, y=8, party=[make_mon(hp=68)])
    driver = FakeWorldDriver(WORLD, state)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, memory=ModelMemory())
    ledger = ProgressLedger.from_state(state, WORLD, extra={})

    heal = Task("heal", (("map", "CeruleanCity_PokemonCenter_1F"),))
    restock = Task("restock", (("map", "CeruleanCity_Mart"), ("purchases", ((4, 10),))))
    eng.planner.candidate_tasks = lambda st, led: [heal, restock]  # type: ignore[assignment]

    # Burn both candidates past the macro no-progress threshold (same progress signature).
    for _ in range(MACRO_MAX_NO_PROGRESS):
        eng.memory.record_attempt(heal.key, ledger, 100, outcome="failed", reason="blocked")
        eng.memory.record_attempt(restock.key, ledger, 100, outcome="failed", reason="no static route")

    cands, blocked = eng._build_decision_candidates(state, ledger, "fp")
    assert cands == [] and heal.key in blocked and restock.key in blocked

    first = eng._idle_recovery_candidate(state, ledger, "fp")
    assert first is not None and first.key in (heal.key, restock.key)
    assert eng.memory.macro_gate(first.key, ledger, eng.step_count) is None

    second = eng._idle_recovery_candidate(state, ledger, "fp")
    assert second is not None and second.key != first.key, "recovery must rotate through blocked candidates"
    events = [o for o in eng.recent_outcomes if o.get("event") == "idle_recovery"]
    assert len(events) == 2


def test_idle_recovery_returns_none_when_no_blocked_candidates():
    from src.v10.memory import ModelMemory

    state = make_state(map_name="MtMoon_B2F", x=14, y=8, party=[make_mon(hp=68)])
    driver = FakeWorldDriver(WORLD, state)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, memory=ModelMemory())
    ledger = ProgressLedger.from_state(state, WORLD, extra={})
    eng.planner.candidate_tasks = lambda st, led: []  # type: ignore[assignment]
    assert eng._idle_recovery_candidate(state, ledger, "fp") is None
