"""Tests: persistent long-term goals + :8780 stream UI layout/thinking feed.

Barrett's asks:
- long-term goals (explore world, beat every trainer, complete Pokedex, all badges,
  Elite Four, catch a shiny) with the bot always advancing one of them;
- :8780 stream page: 2x3 party grid, smaller team cards, chat panel ~half height with
  the map filling the rest, chat feed showing only model thinking.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from src.config import V3Config
from src.contracts import BoxPokemon, OwnPokemon, TrainerIntel
from src.engine_v3 import AgentEngineV3
from src.llm_client import STRATEGIST_SYSTEM_PROMPT, CognitiveRouterV3, OllamaClientV3
from src.longterm_goals import (
    LONG_TERM_GOAL_IDS,
    evaluate_long_term_goals,
    is_shiny_pid,
)
from src.memory_v3 import MemoryV3
from src.semantic_atlas import MapAtlas, SemanticAtlas, TileRecord
from src.symbols import SymbolRegistry
from src.web_server import STREAM_PAGE, stream_thought_text
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)


def _mon(species: str = "Wartortle", pid: int = 0x12345678, otid: int = 0, opts: int = 4) -> OwnPokemon:
    return OwnPokemon(
        slot=1, species_id=8, species=species, nickname="Kernel", level=16, exp=400,
        hp=48, max_hp=48, status=0, status_code="OK",
        atk=14, defn=16, spe=13, spa=15, spd=16,
        moves=["Water Gun", "Tail Whip", "Bubble", "Withdraw"][:opts],
        move_ids=[55, 39, 145, 110][:opts],
        pp=[25, 30, 30, 40][:opts], max_pp=[25, 30, 30, 40][:opts],
        pid=pid, otid=otid,
    )


def _box(species: str, pid: int = 0x12345678, otid: int = 0) -> BoxPokemon:
    return BoxPokemon(box=1, slot=1, species_id=16, species=species, nickname=species,
                      level=5, exp=0, moves=["Tackle"], move_ids=[33], pid=pid, otid=otid)


def _atlas(n_maps: int = 2) -> SemanticAtlas:
    atlas = SemanticAtlas()
    for i in range(n_maps):
        ma = MapAtlas(map_id=f"3:{i}", map_name=f"Map{i}", is_indoors=False, map_w=2, map_h=2)
        for y in range(2):
            for x in range(2):
                ma.tiles[f"{x},{y}"] = TileRecord(walkable=True, visited=(i == 0))
        atlas.maps[ma.map_id] = ma
    return atlas


class _Base(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _state(self, engine: AgentEngineV3):
        return replace(engine.decoder.read_state(), in_game=True, ui_screen="OVERWORLD", party=[_mon()])


class TestLongTermGoals(unittest.TestCase):
    def test_six_goals_and_ids(self) -> None:
        self.assertEqual(
            set(LONG_TERM_GOAL_IDS),
            {"explore_world", "beat_every_trainer", "complete_pokedex", "all_gym_badges", "beat_elite_four", "catch_shiny"},
        )
        goals = evaluate_long_term_goals(SimpleNamespace(party=[], pc_boxes={}), _atlas(), MemoryV3())
        self.assertEqual({g["id"] for g in goals}, set(LONG_TERM_GOAL_IDS))
        for g in goals:
            self.assertIn("title", g)
            self.assertIn("hint", g)
            self.assertIn("progress", g)
            self.assertIsInstance(g["done"], bool)

    def test_shiny_formula(self) -> None:
        # Gen3: (PID hi ^ PID lo ^ OTID hi ^ OTID lo) < 8
        pid = 0x12345678  # hi ^ lo = 0x444C
        self.assertTrue(is_shiny_pid(pid, (0x444C << 16) | 0x0000))
        self.assertFalse(is_shiny_pid(pid, 0))
        self.assertFalse(is_shiny_pid(0, 0))
        # low 3 bits of the xor give the value; 0x444D ^ 8 = ... test a threshold pair
        base = (pid & 0xFFFF) ^ (pid >> 16)
        self.assertTrue(is_shiny_pid(pid, ((base ^ 7) << 16)))
        self.assertFalse(is_shiny_pid(pid, ((base ^ 8) << 16)))

    def test_progress_reflects_state(self) -> None:
        st = SimpleNamespace(
            party=[_mon("Wartortle")],
            pc_boxes={1: [_box("Pidgey"), _box("Rattata")]},
            progression=SimpleNamespace(badges=["Boulder", "Cascade"]),
            map_name="Route2",
        )
        goals = {g["id"]: g for g in evaluate_long_term_goals(st, _atlas(2), MemoryV3())}
        self.assertIn("3/151", goals["complete_pokedex"]["progress"])
        self.assertFalse(goals["complete_pokedex"]["done"])
        self.assertIn("2/8", goals["all_gym_badges"]["progress"])
        self.assertFalse(goals["all_gym_badges"]["done"])
        self.assertIn("2 maps discovered", goals["explore_world"]["progress"])
        self.assertFalse(goals["catch_shiny"]["done"])
        self.assertIn("No shiny", goals["catch_shiny"]["progress"])
        # all 8 badges + a shiny in the PC box flips those to done
        st2 = SimpleNamespace(
            party=st.party,
            pc_boxes={1: [_box("Pidgey", pid=0x12345678, otid=(0x444C << 16))]},
            progression=SimpleNamespace(badges=[
                "Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth"]),
            map_name="Route2",
        )
        goals2 = {g["id"]: g for g in evaluate_long_term_goals(st2, _atlas(2), MemoryV3())}
        self.assertTrue(goals2["all_gym_badges"]["done"])
        self.assertTrue(goals2["catch_shiny"]["done"])
        self.assertIn("Caught a shiny", goals2["catch_shiny"]["progress"])

    def test_trainer_counts(self) -> None:
        mem = MemoryV3()
        mem.trainers["t1"] = TrainerIntel(trainer_key="t1", map_name="Route2", wins=1, losses=0)
        mem.trainers["t2"] = TrainerIntel(trainer_key="t2", map_name="Route2", wins=0, losses=1)
        st = SimpleNamespace(party=[], pc_boxes={}, progression=SimpleNamespace(badges=[]), map_name="Route2")
        goals = {g["id"]: g for g in evaluate_long_term_goals(st, _atlas(1), mem)}
        self.assertIn("1 trainers beaten", goals["beat_every_trainer"]["progress"])
        self.assertIn("1 known undefeated", goals["beat_every_trainer"]["progress"])
        self.assertFalse(goals["beat_every_trainer"]["done"])

    def test_strategist_prompt_and_schema_require_long_term_focus(self) -> None:
        low = STRATEGIST_SYSTEM_PROMPT.lower()
        self.assertIn("long-term goals", low)
        for token in ("long_term_goals", "long_term_goal_id", "long_term_focus", "any order"):
            self.assertIn(token, low)
        from src.action_schema import STRATEGIST_JSON_SCHEMA
        self.assertIn("long_term_goal_id", STRATEGIST_JSON_SCHEMA["properties"])
        self.assertEqual(list(STRATEGIST_JSON_SCHEMA["properties"]["long_term_goal_id"]["enum"]), list(LONG_TERM_GOAL_IDS))
        self.assertIn("long_term_goal_id", STRATEGIST_JSON_SCHEMA["required"])


class TestEngineLongTermFocus(_Base):
    def test_strategist_result_sets_focus_and_skips_done(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            engine.long_term_goals = evaluate_long_term_goals(self._state(engine), _atlas(), MemoryV3())
            base = {
                "analysis": "Team review done",
                "prep_needed": False,
                "campaign_goal": None,
                "prep_goal": None,
                "tactical_advice": "Keep hunting Route 2",
                "notebook_ops": {"add": [], "remove": []},
                "roster_plan": None,
            }
            engine._apply_strategist_result({**base, "long_term_goal_id": "catch_shiny"}, map_name="Route2")
            self.assertEqual(engine.long_term_focus, "catch_shiny")
            # done goal is refused
            for g in engine.long_term_goals:
                if g["id"] == "all_gym_badges":
                    g["done"] = True
            engine._apply_strategist_result({**base, "long_term_goal_id": "all_gym_badges"}, map_name="Route2")
            self.assertEqual(engine.long_term_focus, "catch_shiny")

    def test_payload_includes_long_term_goals_and_default_focus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._engine(td)
            st = self._state(engine)
            payload = engine._build_strategist_payload(st, __import__("src.semantic_atlas", fromlist=["SemanticPOISet"]).SemanticPOISet(map_id="", map_name="Route2"), "test")
            self.assertEqual(len(payload["long_term_goals"]), 6)
            self.assertIn(payload["long_term_focus"], LONG_TERM_GOAL_IDS)


class TestStreamUi(unittest.TestCase):
    def test_stream_page_layout_markers(self) -> None:
        self.assertIn("grid-template-columns:repeat(2, minmax(0, 1fr))", STREAM_PAGE)
        self.assertIn("grid-template-rows:repeat(3, auto)", STREAM_PAGE)
        self.assertIn('id="minimap"', STREAM_PAGE)
        self.assertIn("/minimap.png", STREAM_PAGE)
        self.assertIn("#chat { flex:0 0 42%", STREAM_PAGE)
        # old full-width bottom party strip is gone
        self.assertNotIn("height:148px", STREAM_PAGE)
        self.assertNotIn("width:76px", STREAM_PAGE)

    def test_stream_chat_shows_only_thinking(self) -> None:
        entries = [
            SimpleNamespace(role="executor", summary="cross_border -> Crossed NORTH", detail="Go north to Route 2 to hunt Pidgey."),
            SimpleNamespace(role="memory", summary="Notes: +n5", detail=""),
            SimpleNamespace(role="goals", summary="DAG Gate -> [badge_boulder]", detail=""),
            SimpleNamespace(role="executor", summary="press -> Pressed A.", detail=""),
            SimpleNamespace(role="strategist", summary="Plan updated: Explore Route 2", detail="Route 2 frontiers are next."),
            SimpleNamespace(role="battle_tactician", summary="BattlePlan rev#12 (win)", detail="Water Gun kills Pidgey in two hits."),
            SimpleNamespace(role="battle_plan", summary="Executing commit", detail=""),
            SimpleNamespace(role="error", summary="Executor failed: timeout", detail=""),
            SimpleNamespace(role="recovery", summary="Recovery pivot: loop", detail=""),
        ]
        got = [(e.role, stream_thought_text(e)) for e in entries if stream_thought_text(e)]
        self.assertEqual([g[0] for g in got], ["executor", "strategist", "battle_tactician", "recovery"])
        self.assertEqual(got[0][1], "Go north to Route 2 to hunt Pidgey.")
        self.assertEqual(got[3][1], "Recovery pivot: loop")  # recovery falls back to summary


if __name__ == "__main__":
    unittest.main()
