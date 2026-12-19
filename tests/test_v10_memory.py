"""Tests for the V10 model-memory plan layer, macro-progress tracker and digest.

Contract with the commander layer (Hugo):
    memory.commander_digest(state, ledger, world, memory, context_version=..., ...)
    ModelMemory.apply_patch(patch, state=..., ledger=..., world=..., step=...)
"""
from __future__ import annotations

import json

import pytest

from src.menu_fsms import MenuResult  # noqa: F401  (import sanity for shared pkg)
from src.v10.ledger import ProgressLedger
from src.v10.memory import (
    GOAL_IDS, MAX_LESSONS, ModelMemory, commander_digest, is_forbidden_plan_text,
)
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()
SOME_SPECIES = sorted(WORLD.obtainable_species)[0]
OTHER_SPECIES = sorted(WORLD.obtainable_species)[1]
SOME_MAP = sorted(WORLD.maps.keys())[0]


def _ledger(state=None, *, owned=None, badges=None, money=722, levels=None):
    st = state or make_state(party=[make_mon(level=24)])
    led = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": set(owned or ())})
    led.badges = list(badges or [])
    led.money = money
    if levels:
        led.party_levels = list(levels)
    return led


# ----- plan persistence ---------------------------------------------------------

def test_memory_save_load_roundtrip(tmp_path):
    mem = ModelMemory(goal_focus="all_gym_badges", plan_version=3, updated_step=12)
    mem.team_plan = {"summary": "balance water/flying", "lead_slot": 1,
                     "targets": [{"species_id": SOME_SPECIES, "role": "special attacker"}]}
    mem.lessons = [{"id": 1, "text": "Bring Water Gun to Pewter Gym",
                    "evidence_step": 10, "expires_step": 300, "bind_kind": "map", "bind_value": SOME_MAP}]
    mem.macro = {"train(level_target=14)": {"attempts": 3, "no_progress": 1, "last_step": 9}}
    mem.save(tmp_path)
    loaded = ModelMemory.load(tmp_path)
    assert loaded.goal_focus == "all_gym_badges"
    assert loaded.team_plan["lead_slot"] == 1
    assert loaded.lessons[0]["text"] == "Bring Water Gun to Pewter Gym"
    assert loaded.macro["train(level_target=14)"]["attempts"] == 3
    assert ModelMemory.load(tmp_path / "missing").goal_focus == ""


# ----- apply_patch: validation + atomicity --------------------------------------

def test_apply_valid_patch():
    mem = ModelMemory()
    led = _ledger()
    patch = {
        "goal_focus": "all_gym_badges",
        "team_plan": {"summary": "need a water type and a ground counter",
                      "lead_slot": 1,
                      "targets": [{"species_id": SOME_SPECIES, "role": "sweeper"}]},
        "lessons_add": [{"text": "Brock's Geodude resists normal moves; use water",
                         "evidence_step": 48, "bind_kind": "map", "bind_value": SOME_MAP,
                         "ttl_steps": 100}],
    }
    applied, errors = mem.apply_patch(patch, ledger=led, world=WORLD, step=50)
    assert errors == []
    assert mem.goal_focus == "all_gym_badges"
    assert mem.team_plan["targets"][0]["species_id"] == SOME_SPECIES
    assert len(mem.lessons) == 1 and mem.lessons[0]["expires_step"] == 150
    assert mem.plan_version == 1 and mem.updated_step == 50
    assert applied["goal_focus"] == "all_gym_badges"


def test_patch_is_atomic_on_any_error():
    mem = ModelMemory(goal_focus="explore_world")
    led = _ledger()
    patch = {
        "goal_focus": "all_gym_badges",
        "lessons_add": [{"text": "x" * 20}]  # missing evidence_step -> error
    }
    applied, errors = mem.apply_patch(patch, ledger=led, world=WORLD, step=50)
    assert applied == {} and errors
    assert mem.goal_focus == "explore_world" and mem.plan_version == 0
    assert mem.lessons == []


def test_patch_rejects_unknown_keys_and_allows_custom_goal():
    mem = ModelMemory()
    led = _ledger()
    _, errors = mem.apply_patch({"plan": "do stuff"}, ledger=led, world=WORLD, step=5)
    assert any("unknown patch keys" in e for e in errors)
    applied, errors = mem.apply_patch({"goal_focus": "Catch Drowzee before Surge"},
                                      ledger=led, world=WORLD, step=5)
    assert not errors and applied["goal_focus"] == "Catch Drowzee before Surge"
    assert mem.goal_focus == "Catch Drowzee before Surge"
    _, errors = mem.apply_patch({"goal_focus": "x" * 100}, ledger=led, world=WORLD, step=6)
    assert any("longer than" in e for e in errors)
    _, errors = mem.apply_patch({"goal_focus": "break the loop"}, ledger=led, world=WORLD, step=7)
    assert any("control/loop" in e for e in errors)


def test_patch_rejects_done_goal():
    led = _ledger()
    led.shiny_owned = [25]
    assert led.goals(WORLD)["shiny"]["done"] is True
    mem = ModelMemory()
    _, errors = mem.apply_patch({"goal_focus": "shiny"}, ledger=led, world=WORLD, step=5)
    assert any("already done" in e for e in errors)


def test_team_plan_validation():
    mem = ModelMemory()
    led = _ledger()
    _, errors = mem.apply_patch({"team_plan": {
        "targets": [{"species_id": 9999, "role": "x"}], "lead_slot": 0}}, ledger=led, world=WORLD, step=5)
    assert any("not obtainable" in e for e in errors)
    _, errors = mem.apply_patch({"team_plan": {"lead_slot": 9}}, ledger=led, world=WORLD, step=5)
    assert any("lead_slot" in e for e in errors)
    _, errors = mem.apply_patch({"team_plan": {"summary": "avoid going south, it is a loop"}},
                                ledger=led, world=WORLD, step=5)
    assert any("control/loop" in e for e in errors)
    assert mem.team_plan["summary"] == ""


# ----- lessons: evidence, control talk, eviction, cap ---------------------------

@pytest.mark.parametrize("text", [
    "soft-lock in the house, avoid the exit",
    "Do not go route 2 south, it is a loop",
    "stalled at the stairs, pivot to catching",
    "Route 3 has looping grass, skip it",
])
def test_lessons_reject_control_loop_talk(text):
    mem = ModelMemory()
    led = _ledger()
    _, errors = mem.apply_patch({"lessons_add": [{"text": text, "evidence_step": 10}]},
                                ledger=led, world=WORLD, step=12)
    assert errors
    assert mem.lessons == []


def test_lesson_requires_recent_evidence_step():
    mem = ModelMemory()
    led = _ledger()
    _, errors = mem.apply_patch({"lessons_add": [{"text": "Pidgey is weak to electric", "evidence_step": 0}]},
                                ledger=led, world=WORLD, step=10)
    assert any("evidence_step" in e for e in errors)
    _, errors = mem.apply_patch({"lessons_add": [{"text": "Pidgey is weak to electric", "evidence_step": 900}]},
                                ledger=led, world=WORLD, step=10)
    assert any("future" in e for e in errors)
    assert mem.lessons == []
    # Older evidence is allowed: the model may cite a past failed battle/route
    # for a lesson learned later (the old 200-step 'not recent' rejection was
    # rejecting whole patches, including goal_focus updates).
    applied, errors = mem.apply_patch(
        {"lessons_add": [{"text": "Sandshrew is Electric-proof for Lt. Surge",
                          "evidence_step": 2}]},
        ledger=led, world=WORLD, step=10)
    assert not errors
    assert len(mem.lessons) == 1 and mem.lessons[0]["evidence_step"] == 2
    _, errors = mem.apply_patch({"lessons_add": [{"text": "Pidgey is weak to electric", "evidence_step": 8,
                                                  "bind_kind": "map", "bind_value": "NOPE_MAP"}]},
                                ledger=led, world=WORLD, step=10)
    assert any("unknown" in e for e in errors)


def test_lessons_evict_on_ttl_and_bound_condition():
    led = _ledger(badges=["Boulder"])
    mem = ModelMemory()
    mem.apply_patch({"lessons_add": [
        {"text": "After the gym, buy potions at the mart", "evidence_step": 10, "ttl_steps": 30},
        {"text": "Catch a ground type for the electric gym", "evidence_step": 10,
         "bind_kind": "badge", "bind_value": 1},
        {"text": "Train the bench to level 30 before the next gym", "evidence_step": 10,
         "bind_kind": "level", "bind_value": 30},
    ]}, ledger=led, world=WORLD, step=10)
    assert len(mem.lessons) == 3
    # none evicted yet
    assert mem.prune(led, 20) == []
    # TTL expires at step 40
    removed = mem.prune(led, 40)
    assert len(removed) == 1 and len(mem.lessons) == 2
    # level bound: evicts when the party reaches 30
    led.party_levels = [30, 5]
    removed = mem.prune(led, 41)
    assert len(removed) == 1 and len(mem.lessons) == 1
    # badge bound: evicts once the badge count changes
    led.badges = ["Boulder", "Cascade"]
    removed = mem.prune(led, 42)
    assert len(removed) == 1 and mem.lessons == []


def test_lessons_capped_after_pruning():
    led = _ledger()
    mem = ModelMemory()
    for _ in range(3):
        mem.apply_patch({"lessons_add": [
            {"text": f"Use type advantage in battle {i}", "evidence_step": 10, "ttl_steps": 10}
            for i in range(4)
        ]}, ledger=led, world=WORLD, step=10)
    assert len(mem.lessons) <= MAX_LESSONS
    # expired lessons are pruned on the next add -> room opens up again
    mem.apply_patch({"lessons_add": [{"text": "Buy Poke Balls at the mart", "evidence_step": 60,
                                       "ttl_steps": 300}]}, ledger=led, world=WORLD, step=60)
    assert len(mem.lessons) <= MAX_LESSONS
    assert any("Poke Balls" in l["text"] for l in mem.lessons)


# ----- macro progress tracker (multi-task oscillation gate) ---------------------

def test_macro_gate_blocks_repeated_no_progress_and_cooldown_lifts():
    led = _ledger()
    mem = ModelMemory()
    key = "challenge(kind=gym,map=PewterCity_Gym,order=1,trainer_id=414)"
    for step in (10, 12, 14, 16):
        mem.record_attempt(key, led, step, outcome="failed", reason="outleveled")
    assert mem.macro[key]["no_progress"] == 4
    reason = mem.macro_gate(key, led, 17)
    assert reason and "4x without progress" in reason and "retry in 39 steps" in reason
    # cooldown expires -> candidate allowed again (then re-gated if still no progress)
    assert mem.macro_gate(key, led, 16 + 40 + 1) is None
    # a durable progress change lifts the gate immediately
    led2 = _ledger(owned={SOME_SPECIES, OTHER_SPECIES})  # dex changed
    assert mem.macro_gate(key, led2, 17) is None
    assert mem.macro_summary()[0]["task_key"] == key


def test_macro_progress_resets_no_progress_streak():
    led = _ledger()
    mem = ModelMemory()
    key = "catch(map=Route1,species_id=16)"
    for step in (1, 2, 3):
        mem.record_attempt(key, led, step)
    assert mem.macro[key]["no_progress"] == 3
    led.money += 500  # sig changes (money // 100) -> counts as progress signature change
    mem.record_attempt(key, led, 4)
    assert mem.macro[key]["no_progress"] == 1
    assert mem.macro_gate(key, led, 5) is None


# ----- digest contract ----------------------------------------------------------

def test_commander_digest_contains_facts_goals_plan_candidates_outcomes():
    st = make_state(party=[make_mon(slot=1, species_id=8, species="Wartortle", level=24, hp=30, max_hp=68),
                           make_mon(slot=2, species_id=56, species="Mankey", level=5, hp=19, max_hp=19)])
    st.map_name = "Route3"
    led = _ledger(st, owned={8, 56}, badges=["Boulder"], money=722)
    mem = ModelMemory(goal_focus="all_gym_badges")
    mem.apply_patch({
        "team_plan": {"summary": "need water coverage", "lead_slot": 1,
                      "targets": [{"species_id": SOME_SPECIES, "role": "wall"}]},
        "lessons_add": [{"text": "Geodude resists normal moves", "evidence_step": 44,
                         "bind_kind": "map", "bind_value": st.map_name}],
    }, ledger=led, world=WORLD, step=45)
    cands = [{"key": "heal(map=Route3_PokemonCenter_1F)", "label": "heal at center", "kind": "heal"},
             {"key": "challenge(kind=gym,order=1)", "label": "challenge gym", "kind": "challenge"}]
    outcomes = [{"step": 44, "event": "task_done", "detail": "walked 4 tiles"}]
    d = commander_digest(st, led, WORLD, mem, context_version=7, candidates=cands,
                         current_order="heal(map=Route3_PokemonCenter_1F)", order_status="running",
                         order_age_steps=3, recent_outcomes=outcomes, extra={"step": 45,
                                                                             "loss_review_needed": False})
    assert d["context_version"] == 7
    assert d["facts"]["map"] == "Route3"
    assert d["facts"]["money"] == 722
    assert d["facts"]["badges"] == ["Boulder"]
    assert len(d["facts"]["party"]) == 2 and d["facts"]["party"][0]["species"] == "Wartortle"
    assert d["facts"]["party"][0]["hp_pct"] == 44
    assert d["facts"]["obtainable_count"] == len(WORLD.obtainable_species)
    for gid in GOAL_IDS:
        assert gid in d["goals"]
    assert d["plan"]["goal_focus"] == "all_gym_badges"
    assert d["plan"]["team_plan"]["targets"][0]["role"] == "wall"
    assert d["plan"]["lessons"][0]["text"].startswith("Geodude")
    assert [c["key"] for c in d["candidates"]] == [c["key"] for c in cands]
    assert d["outcomes"][0]["event"] == "task_done"
    assert d["current"]["order"].startswith("heal(")
    assert "macro_progress" in d
    json.dumps(d)  # must be JSON-serializable for the model payload


def test_digest_prunes_invalidated_lessons_before_showing_them():
    st = make_state(party=[make_mon(level=24)])
    led = _ledger(st)
    mem = ModelMemory()
    mem.apply_patch({"lessons_add": [{"text": "Use water moves on Rock types", "evidence_step": 44,
                                       "ttl_steps": 500, "bind_kind": "map",
                                       "bind_value": st.map_name}]},
                    ledger=led, world=WORLD, step=45)
    assert len(mem.lessons) == 1
    d = commander_digest(st, led, WORLD, mem, extra={"step": 46})
    assert len(d["plan"]["lessons"]) == 1
    # facts changed (different map in ledger) -> evicted next digest
    led.map_name = "ViridianCity"
    st.map_name = "ViridianCity"
    d2 = commander_digest(st, led, WORLD, mem, extra={"step": 47})
    assert d2["plan"]["lessons"] == []


def test_rebase_step_clock_lifts_cooldown_from_a_previous_run():
    led = _ledger()
    mem = ModelMemory()
    key = "catch(map=Route2,species_id=16)"
    for step in (1990, 1992, 1994, 1996):
        mem.record_attempt(key, led, step, outcome="repeated_action", reason="loop")
    assert mem.macro_gate(key, led, 2000) is not None
    # resumed run restarts the step clock below the persisted last_step
    assert mem.rebase_step_clock(481) == 1
    assert mem.macro[key]["retry_after_step"] <= 481
    assert mem.macro[key]["no_progress"] == 4  # streak kept: re-gates after one more failure
    assert mem.macro_gate(key, led, 482) is None
