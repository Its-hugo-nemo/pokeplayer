"""Hard 30-minute active-goal rotation tests."""
from __future__ import annotations

import time
from types import SimpleNamespace

from src.v10.commander import Proposal
from src.v10.ledger import ProgressLedger
from src.v10.memory import GOAL_FOCUS_MAX_SECONDS, ModelMemory, goal_for_task
from src.v10.planner import Task
from src.v10.runner import EngineV10
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


def _uneven_state():
    return make_state(
        map_name="Route3", x=10, y=9,
        party=[
            make_mon(slot=1, species_id=8, species="Wartortle", level=24, max_hp=68),
            make_mon(slot=2, species_id=19, species="Rattata", level=5, max_hp=20),
        ],
    )


def _engine(mem):
    st = _uneven_state()
    driver = FakeWorldDriver(WORLD, st)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD,
                    commander=None, memory=mem, commander_threaded=False, commander_wait_sec=0.1)
    return eng, driver, st


def test_goal_clock_and_persistence(tmp_path):
    mem = ModelMemory()
    assert mem.set_goal_focus("even_party", step=10, now=1000)
    assert mem.goal_focus_since == 1000
    assert mem.goal_age_seconds(now=1000 + GOAL_FOCUS_MAX_SECONDS - 1) == GOAL_FOCUS_MAX_SECONDS - 1
    assert not mem.goal_rotation_due(now=1000 + GOAL_FOCUS_MAX_SECONDS - 1)
    assert mem.goal_rotation_due(now=1000 + GOAL_FOCUS_MAX_SECONDS)

    # Rewriting the same focus must not reset the 30-minute clock.
    mem.set_goal_focus("even_party", step=20, now=5000)
    assert mem.goal_focus_since == 1000
    mem.save(tmp_path)
    loaded = ModelMemory.load(tmp_path)
    assert loaded.goal_focus == "even_party"
    assert loaded.goal_focus_since == 1000


def test_rotation_filters_out_expired_goal_candidates():
    mem = ModelMemory()
    mem.set_goal_focus("even_party", step=10, now=time.time() - GOAL_FOCUS_MAX_SECONDS - 5)
    eng, _driver, st = _engine(mem)
    led = ProgressLedger.from_state(st, WORLD, extra={})
    cands, blocked = eng._build_decision_candidates(st, led, "fp")
    keys = [t.key for t in cands]
    assert "train(even=1,spread=2)" in blocked
    assert "train(even=1,spread=2)" not in keys
    goals = {goal_for_task(t) for t in cands if goal_for_task(t)}
    assert goals and "even_party" not in goals
    # Next in cycle after even_party is complete_pokedex; catch candidates exist.
    assert "complete_pokedex" in goals


def test_rotation_target_cycle():
    mem = ModelMemory()
    eng, _driver, st = _engine(mem)
    led = ProgressLedger.from_state(st, WORLD, extra={})
    tasks = [Task("train", (("even", 1), ("spread", 2))),
             Task("catch", (("map", "Route3"), ("species_id", 27))),
             Task("explore", (("map", "Route3"),))]
    assert eng._goal_rotation_target(tasks, led, "even_party") == "complete_pokedex"
    assert eng._goal_rotation_target(tasks, led, "complete_pokedex") == "explore_world"


def test_commit_overrides_stale_goal_when_cap_due():
    mem = ModelMemory()
    mem.set_goal_focus("even_party", step=10, now=time.time() - GOAL_FOCUS_MAX_SECONDS - 5)
    eng, _driver, st = _engine(mem)
    led = ProgressLedger.from_state(st, WORLD, extra={})
    chosen = Task("catch", (("map", "Route3"), ("species_id", 27)))
    prop = Proposal(order=chosen.key, why="switch to pokedex", team="", loss_review="",
                    memory_patch={"goal_focus": "even_party"}, ok=True)
    now = time.time()
    eng._commit_commander_decision(prop, chosen, held=False, error="", state=st, ledger=led)
    assert eng.memory.goal_focus == "complete_pokedex"
    assert eng.memory.goal_focus_since >= int(now)
    assert eng.memory.goal_focus_step == eng.step_count


def test_expired_active_goal_order_is_dropped_for_rotation():
    mem = ModelMemory()
    mem.set_goal_focus("even_party", step=10, now=time.time() - GOAL_FOCUS_MAX_SECONDS - 5)
    st = _uneven_state()
    driver = FakeWorldDriver(WORLD, st)
    picked = []

    class FakeCmd:
        def propose(self, digest, context_version=None):
            order = digest["candidates"][0]["key"]
            picked.append((order, list(digest["candidates"])))
            return Proposal(order=order, why="rotate", team="", loss_review="",
                            memory_patch={}, ok=True)

    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD,
                    commander=FakeCmd(), memory=mem, commander_threaded=False,
                    commander_wait_sec=0.1)
    old = Task("train", (("even", 1), ("spread", 2)))
    eng.active_task = old
    eng.active_skill = object()
    eng.tick()
    assert eng.active_task is not None
    assert eng.active_task.key != old.key
    assert eng.memory.goal_focus != "even_party"
    assert picked
    keys = [c["key"] for c in picked[0][1]]
    assert old.key not in keys
