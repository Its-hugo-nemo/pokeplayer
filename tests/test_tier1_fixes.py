"""Tier-1 fixes: nav subordinate outcomes, Ghost immunities, pre-evolution lookup."""
from __future__ import annotations

from types import SimpleNamespace

from src.rom_ref import parse_type_chart
from src.v10.planner import Planner
from src.v10.skills import HealSkill, SkillContext, SkillOutcome, _nav_progress
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


def test_type_chart_continues_past_foresight_separator():
    # (atk, def, mult*10): Fire->Bug 2x, Fire->Steel 0.5x, separator, Normal->Ghost 0, Fighting->Ghost 0, ENDTABLE
    chunk = bytes([10, 6, 20, 10, 8, 5, 0xFE, 0xFE, 0, 0, 7, 0, 1, 7, 0, 0xFF, 0xFF, 0])
    chart = parse_type_chart(chunk)
    assert chart[(0, 7)] == 0.0 and chart[(1, 7)] == 0.0
    assert chart[(10, 6)] == 2.0 and chart[(10, 8)] == 0.5
    assert (0xFE, 0xFE) not in chart and (0xFF, 0xFF) not in chart


def test_pre_evolution_candidates_reads_the_species_constant_table():
    planner = Planner(WORLD)
    assert 25 in planner.pre_evolution_candidates(26)   # Raichu <- Pikachu
    assert 35 in planner.pre_evolution_candidates(36)   # Clefable <- Clefairy
    assert 37 in planner.pre_evolution_candidates(38)   # Ninetales <- Vulpix


def test_nav_arrival_is_progress_not_task_completion():
    done = SkillOutcome("done", "crossed LEFT -> CeruleanCity", "nav:cross:Route9:LEFT", progress=True, done=True)
    out = _nav_progress(done)
    assert out.status == "running" and out.done is False and out.progress is True
    running = SkillOutcome("running", "walking", "nav:walk", progress=True)
    assert _nav_progress(running) is running


def test_heal_skill_does_not_finish_when_nav_reaches_the_center():
    st = make_state(map_name="Route3", x=10, y=9, party=[make_mon(hp=5, max_hp=25)])
    driver = FakeWorldDriver(WORLD, st)
    ctx = SkillContext(driver, WORLD)
    ctx.state = st
    skill = HealSkill("CeruleanCity_PokemonCenter_1F")
    skill._nav = SimpleNamespace(
        target_map="CeruleanCity_PokemonCenter_1F",
        step=lambda _ctx: SkillOutcome("done", "warped to CeruleanCity_PokemonCenter_1F",
                                       "nav:warp:Route3:(1,1)", progress=True, done=True, state=st),
    )
    out = skill.step(ctx)
    assert out.status == "running" and out.done is False and out.progress is True
