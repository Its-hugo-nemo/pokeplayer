"""Tests: computer-themed nicknames for caught Pokemon + team balance plumbing.

Barrett's rules:
- any Pokemon the bot catches gets a real computer-related name (word, <= 7 letters),
- the planner keeps a fresh team-composition / moveset review (roster_plan.team_assessment)
  and re-plans when the team composition or movesets change.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import STRATEGIST_JSON_SCHEMA
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.executor_v3 import ExecutionOutcome
from src.goal_stack import RosterPlan
from src.llm_client import STRATEGIST_SYSTEM_PROMPT, CognitiveRouterV3, OllamaClientV3
from src.nicknames import COMPUTER_NICKNAMES, _UNIQUE_NAMES, pick_computer_nickname, used_names_from_state
from src.ram_decoder import BoxPokemon, OwnPokemon
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _StubRouter(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)

    def run_tactical_executor(self, payload, registry, screenshot_path=None, temperature=0.15):
        raise AssertionError("executor LLM must not be needed for a nickname step")


def _party(species: str = "Wartortle", nickname: str = "A") -> list:
    return [
        OwnPokemon(
            slot=1, species_id=8, species=species, nickname=nickname, level=16, exp=400,
            hp=48, max_hp=48, status=0, status_code="OK",
            atk=14, defn=16, spe=13, spa=15, spd=16,
            moves=["Water Gun", "Tail Whip", "Bubble", "Withdraw"],
            move_ids=[55, 39, 145, 110],
            pp=[25, 30, 30, 40], max_pp=[25, 30, 30, 40],
        )
    ]


class TestComputerNicknames(unittest.TestCase):
    def test_pool_is_real_words_fitting_the_name_grid(self) -> None:
        self.assertGreaterEqual(len(_UNIQUE_NAMES), 80)
        lowered = {n.lower() for n in COMPUTER_NICKNAMES}
        self.assertEqual(len(lowered), len(COMPUTER_NICKNAMES), "no duplicate names in the pool")
        for name in COMPUTER_NICKNAMES:
            self.assertTrue(name.isalpha(), name)
            self.assertTrue(name.isascii(), name)
            self.assertTrue(2 <= len(name) <= 7, name)

    def test_pick_skips_used_names_case_insensitively(self) -> None:
        first = pick_computer_nickname([], seed=0)
        second = pick_computer_nickname([first], seed=0)
        self.assertNotEqual(first.lower(), second.lower())
        # A species name already owned is also skipped (no duplicate-looking mon).
        third = pick_computer_nickname([first.upper(), second], seed=0)
        self.assertNotIn(third.lower(), {first.lower(), second.lower()})
        # Deterministic for the same seed + used set.
        self.assertEqual(pick_computer_nickname([first], seed=7), pick_computer_nickname([first], seed=7))

    def test_used_names_covers_party_and_pc_boxes(self) -> None:
        class S:
            party = _party(nickname="Kernel")
            pc_boxes = {
                1: [
                    BoxPokemon(
                        box=1, slot=1, species_id=16, species="Pidgey", nickname="Pixel",
                        level=5, exp=0, moves=["Tackle"], move_ids=[33],
                    )
                ]
            }

        used = {n.lower() for n in used_names_from_state(S())}
        self.assertIn("kernel", used)
        self.assertIn("pixel", used)
        self.assertIn("pidgey", used)
        self.assertNotEqual(pick_computer_nickname(used_names_from_state(S()), seed=0).lower(), "kernel")

    def test_names_no_collision_over_many_catches(self) -> None:
        used = ["A", "Wartortle"]
        for i in range(40):
            name = pick_computer_nickname(used, seed=i)
            self.assertNotIn(name.lower(), {u.lower() for u in used})
            used.append(name)
        self.assertEqual(len({u.lower() for u in used[2:]}), 40)


class TestNicknameStep(unittest.TestCase):
    def _make_engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        return AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))

    def _naming_state(self, engine: AgentEngineV3, screen_type: str = "POKEMON"):
        return replace(
            engine.decoder.read_state(),
            in_game=True,
            battle=None,
            field_locked=True,
            ui_screen="NAMING",
            naming_screen_type=screen_type,
            party=_party(),
        )

    def test_naming_step_enters_computer_word_and_skips_llm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._make_engine(td)
            st = self._naming_state(engine)
            calls = []

            def fake_exec(call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None):
                calls.append(dict(call))
                return ExecutionOutcome(True, "enter_name", "Entered name.", replace(state, ui_screen="OVERWORLD"), made_progress=True)

            engine.executor.execute = fake_exec  # type: ignore[method-assign]
            out = engine._auto_nickname_step(st, SemanticPOISet(map_id="", map_name="Route2"), "")
            self.assertIsNotNone(out)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["tool"], "enter_name")
            name = calls[0]["name"]
            self.assertIn(name, _UNIQUE_NAMES)
            self.assertNotIn(name.lower(), {"a", "wartortle"})
            self.assertIn(name, out["summary"])

    def test_non_pokemon_naming_is_left_to_normal_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._make_engine(td)
            st = self._naming_state(engine, screen_type="PLAYER")
            engine.executor.execute = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not name the player"))  # type: ignore[method-assign]
            self.assertIsNone(engine._auto_nickname_step(st, SemanticPOISet(map_id="", map_name="Route2"), ""))

    def test_failed_fsm_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = self._make_engine(td)
            st = self._naming_state(engine)

            def fake_exec(call, state, pois, story_sig="", post_heal_overlap=None, walk_overlap_fn=None):
                return ExecutionOutcome(False, "enter_name", "Expected NAMING screen.", state, made_progress=False)

            engine.executor.execute = fake_exec  # type: ignore[method-assign]
            self.assertIsNone(engine._auto_nickname_step(st, SemanticPOISet(map_id="", map_name="Route2"), ""))


class TestTeamReviewPlumbing(unittest.TestCase):
    def test_strategist_prompt_requires_team_review_every_call(self) -> None:
        low = STRATEGIST_SYSTEM_PROMPT.lower()
        self.assertIn("team review on every call", low)
        self.assertIn("team_analytics", low)
        for key in ("team_assessment", "recruitment_targets", "move_tm_roadmap", "pc_plan"):
            self.assertIn(key, low)
        self.assertIn("balance the types", low.replace("balance types", "balance the types"))

    def test_roster_plan_schema_and_roundtrip_include_team_assessment(self) -> None:
        rp_schema = STRATEGIST_JSON_SCHEMA["properties"]["roster_plan"]["oneOf"][1]
        self.assertIn("team_assessment", rp_schema["properties"])
        self.assertIn("team_assessment", rp_schema["required"])
        rp = RosterPlan(team_assessment="Needs a Water counter; two Normal types share Fighting weakness.")
        self.assertEqual(RosterPlan.from_dict(rp.to_dict()).team_assessment, rp.team_assessment)

    def test_team_change_forces_replan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))
            st = replace(engine.decoder.read_state(), in_game=True, ui_screen="OVERWORLD", party=_party())
            self.assertFalse(engine._note_team_change(st))  # first observation seeds the signature
            self.assertFalse(engine._note_team_change(st))  # unchanged -> no replan
            # a new move learned / replaced changes the moveset signature
            evolved = replace(st.party[0], move_ids=[55, 39, 145, 44], moves=["Water Gun", "Tail Whip", "Bubble", "Bite"])
            st2 = replace(st, party=[evolved])
            self.assertTrue(engine._note_team_change(st2))
            self.assertTrue(engine.force_replan)
            # a catch / evolution changes the species id
            engine.force_replan = False
            caught = replace(st.party[0], species_id=25, species="Pikachu")
            self.assertTrue(engine._note_team_change(replace(st, party=[st.party[0], caught])))
            self.assertTrue(engine.force_replan)
    def test_embedded_json_in_planner_text_is_truncated(self) -> None:
        from src.engine_v3 import clean_model_text
        raw = 'Missing coverage. Shared weakness.\\",\\"recruitment_targets\\":[\\"Pidgey\\"],\\"pc_plan\\":\\"\\"'
        self.assertEqual(clean_model_text(raw), "Missing coverage. Shared weakness.")
        self.assertEqual(clean_model_text("Normal sentence, with comma: untouched."), "Normal sentence, with comma: untouched.")

    def test_apply_strategist_result_cleans_roster_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))
            data = {
                "analysis": "Team review done",
                "prep_needed": False,
                "campaign_goal": None,
                "prep_goal": None,
                "tactical_advice": "Hunt Pidgey on Route 2",
                "notebook_ops": {"add": [], "remove": []},
                "roster_plan": {
                    "preferred_lead_mode": "combat",
                    "preferred_lead_slot": 1,
                    "lead_reason": "Wartortle leads",
                    "recruitment_targets": ["Pidgey"],
                    "pc_plan": "",
                    "move_tm_roadmap": "Learn Bite at L19",
                    "team_assessment": 'Missing Electric coverage.\\",\\"recruitment_targets\\":[\\"Pidgey\\"],\\"pc_plan\\":\\"\\"',
                },
            }
            engine._apply_strategist_result(data, map_name="Route2")
            self.assertEqual(engine.roster.team_assessment, "Missing Electric coverage.")
            self.assertEqual(engine.roster.recruitment_targets, ["Pidgey"])
            self.assertEqual(engine.roster.move_tm_roadmap, "Learn Bite at L19")


if __name__ == "__main__":
    unittest.main()
