"""Goal switching, PC-box awareness and PC swap candidate/skill tests."""
from __future__ import annotations

import copy
from types import SimpleNamespace

from src.contracts import BoxPokemon
from src.v10.ledger import ProgressLedger
from src.v10.memory import ModelMemory, commander_digest, goal_for_task
from src.v10.planner import Planner, Task
from src.v10.skills import PCSkill, SkillContext, build_skill
from src.v10.world import World
from tests.v10_fixtures import make_mon, make_state

WORLD = World.load()


def _box_mon(box=1, slot=1, species_id=27, species="Sandshrew", level=10):
    return BoxPokemon(box=box, slot=slot, species_id=species_id, species=species,
                      nickname=species, level=level, exp=0, moves=[], move_ids=[])


def _full_party_state():
    party = [make_mon(slot=i, species_id=sp, species=nm, level=lv, max_hp=50)
             for i, (sp, nm, lv) in enumerate([
                 (15, "Beedrill", 10), (19, "Rattata", 10), (16, "Pidgey", 15),
                 (39, "Jigglypuff", 31), (9, "Blastoise", 40), (12, "Butterfree", 13),
             ], start=1)]
    st = make_state(map_name="Route6", party=party)
    st.pc_boxes = {1: [_box_mon(1, 1, 27, "Sandshrew", 10),
                       _box_mon(1, 2, 56, "Mankey", 10)]}
    return st


def _ledger(st):
    led = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": set()})
    return led


def test_goal_for_task_maps_active_work():
    assert goal_for_task(Task("catch", (("map", "Route3"), ("species_id", 27)))) == "complete_pokedex"
    assert goal_for_task(Task("train", (("even", 1), ("spread", 2)))) == "even_party"
    assert goal_for_task(Task("explore", (("map", "Route3"),))) == "explore_world"
    assert goal_for_task(Task("challenge", (("kind", "gym"), ("order", 3)))) == "all_gym_badges"
    assert goal_for_task(Task("challenge", (("kind", "elite_four"), ("order", 1)))) == "beat_elite_four"
    assert goal_for_task(Task("pc_swap", (("box", 1), ("slot", 1)))) == ""


def test_digest_exposes_pc_boxes():
    st = _full_party_state()
    led = _ledger(st)
    mem = ModelMemory(goal_focus="all_gym_badges", goal_focus_step=0)
    d = commander_digest(st, led, WORLD, mem, extra={"step": 100})
    assert d["facts"]["pc_box_count"] == 2
    assert d["facts"]["pc_boxes"][0]["species"] == "Sandshrew"
    assert d["facts"]["pc_boxes"][0]["box"] == 1
    assert d["plan"]["goal_focus_age_steps"] == 100


def test_planner_offers_pc_swap_candidates_for_full_party():
    st = _full_party_state()
    led = _ledger(st)
    tasks = Planner(WORLD).candidate_tasks(st, led)
    pc = [t for t in tasks if t.kind == "pc_swap"]
    assert len(pc) == 2
    assert any("Sandshrew" in t.key for t in pc)
    task = pc[0]
    sk = build_skill(task, st, WORLD, led)
    assert isinstance(sk, PCSkill)
    assert sk._swap_party_slot(st) == 1  # Beedrill L10 is weakest; lowest slot wins ties


def test_pc_skill_deposits_weakest_then_withdraws_box_mon():
    st = _full_party_state()
    st.map_name = "CeruleanCity_PokemonCenter_1F"
    st.ui_screen = "PC_STORAGE"
    led = _ledger(st)
    calls = []

    class FakePC:
        def __init__(self, state):
            self.state = state

        def deposit(self, slot):
            calls.append(("deposit", slot))
            s = copy.deepcopy(self.state)
            deposited = s.party.pop(slot - 1)
            self.state = s
            return SimpleNamespace(ok=True, detail=f"deposited slot {slot}", state=s)

        def withdraw(self, box, box_slot):
            calls.append(("withdraw", box, box_slot))
            s = copy.deepcopy(self.state)
            s.party.append(make_mon(slot=len(s.party) + 1, species_id=27,
                                    species="Sandshrew", level=10, max_hp=40))
            self.state = s
            return SimpleNamespace(ok=True, detail=f"withdrew box {box} slot {box_slot}", state=s)

    skill = PCSkill(1, 1, mon="Sandshrew", lvl=10)
    holder = {}

    class FakeDriver:
        def tap_button(self, button, max_frames=60):
            calls.append(("tap", button))
            s = copy.deepcopy(holder["ctx"].state)
            s.ui_screen = "OVERWORLD"
            s.field_locked = False
            return True, s

    ctx = SkillContext(driver=FakeDriver(), world=WORLD, guard=None)
    holder["ctx"] = ctx
    ctx.state = st
    ctx.ledger = led
    ctx._fsms["pc"] = FakePC(st)

    out1 = skill.step(ctx)
    assert out1.status == "running" and out1.progress
    assert ctx.state.ui_screen == "PC_STORAGE"
    assert len(ctx.state.party) == 5
    out2 = skill.step(ctx)
    assert out2.status == "done" and out2.done
    assert [c for c in calls if c[0] != "tap"] == [("deposit", 1), ("withdraw", 1, 1)]
    assert any(c[0] == "tap" for c in calls)
    assert ctx.state.ui_screen == "OVERWORLD"
    assert any(p.species == "Sandshrew" for p in ctx.state.party)
    assert not any(p.species == "Beedrill" for p in ctx.state.party)


def test_pc_stand_coordinate_is_the_pc_tile_not_the_town_map():
    """(11,1) is MB_PC (0x83); (12,1)/(13,1) are MB_REGION_MAP (0x85) town-map tiles.

    Standing at (12,2) and pressing A opens the Town Map, never the PC.
    """
    from src.v10.skills import PCSkill
    # Every standard center uses LAYOUT_POKEMON_CENTER_1F (15x10).  Indigo Plateau's
    # center has its own 25x18 layout and is excluded here.
    centers = [n for n, m in WORLD.maps.items()
               if n.endswith("_PokemonCenter_1F") and (m.width, m.height) == (15, 10)]
    assert centers
    for n in centers:
        m = WORLD.maps[n]
        assert PCSkill.PC_STAND == (11, 2) and PCSkill.PC_TILE == (11, 1)
        assert m.walkable(*PCSkill.PC_STAND), n
        assert not m.walkable(*PCSkill.PC_TILE), n
