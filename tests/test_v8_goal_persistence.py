"""V8 tests: non-heal prep goals must not auto-pop just because the party is healthy.

Live failure (Route2, steps 102-120): the strategist set L1_PREP (recruit) every few
steps ("Explore the 35 unseen frontiers on Route 2 to find and capture a Pidgey or
Rattata", also "Purchase Poke Balls at ViridianCity_Mart") with
completion_condition="party_healthy". auto_pop_satisfied treated that as satisfied at
full HP and popped each goal on the next step, so the bot never restocked or caught
anything; it fell back to the L0 campaign and the battle fast-path fled every wild
encounter (battle_run) while hunting grass_1, only to walk the blocked SOUTH border
again.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.config import V3Config
from src.engine_v3 import _prep_condition, _wants_wild_battles
from src.goal_stack import GoalItem, GoalStack
from src.ram_decoder import OwnPokemon
from src.ram_decoder import GameStateV2


def _healthy_state() -> GameStateV2:
    mon = OwnPokemon(
        slot=1, species_id=8, species="Wartortle", nickname="A", level=19, exp=400,
        hp=55, max_hp=55, status=0, status_code="OK",
        atk=14, defn=16, spe=13, spa=15, spd=16,
        moves=["Water Gun"], move_ids=[55], pp=[25], max_pp=[25],
    )
    st = GameStateV2(frame=0, in_game=True, ui_screen="OVERWORLD", cb2_ptr=0, field_locked=False)
    st.party = [mon]
    return st


class TestV8GoalPersistence(unittest.TestCase):
    def test_recruit_goal_with_party_healthy_survives_full_hp(self) -> None:
        st = _healthy_state()
        gs = GoalStack()
        gs.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
        gs.set_level(
            GoalItem(
                level="L1_PREP", kind="recruit",
                objective="Catch a Pidgey on Route 2.",
                completion_condition="party_healthy", created_step=10, ttl_steps=35,
            )
        )
        self.assertEqual(gs.auto_pop_satisfied(st, current_step=11), [])
        self.assertEqual(gs.active.kind, "recruit")

    def test_restock_goal_with_party_healthy_survives_full_hp(self) -> None:
        st = _healthy_state()
        gs = GoalStack()
        gs.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
        gs.set_level(
            GoalItem(
                level="L1_PREP", kind="restock",
                objective="Buy Poke Balls at ViridianCity_Mart.",
                completion_condition="party_healthy", created_step=10, ttl_steps=35,
            )
        )
        self.assertEqual(gs.auto_pop_satisfied(st, current_step=11), [])
        self.assertEqual(gs.active.kind, "restock")

    def test_heal_goal_still_pops_when_party_healthy(self) -> None:
        st = _healthy_state()
        gs = GoalStack()
        gs.set_level(GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Test"))
        gs.set_level(
            GoalItem(
                level="L1_PREP", kind="heal",
                objective="Heal party.", completion_condition="party_healthy",
                created_step=10, ttl_steps=60,
            )
        )
        msgs = gs.auto_pop_satisfied(st, current_step=11)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(gs.active.level, "L0_CAMPAIGN")

    def test_prep_condition_normalizes_non_heal_party_healthy(self) -> None:
        self.assertEqual(_prep_condition("recruit", "party_healthy"), "custom")
        self.assertEqual(_prep_condition("restock", "party_healthy"), "custom")
        self.assertEqual(_prep_condition("heal", "party_healthy"), "party_healthy")
        self.assertEqual(_prep_condition("recruit", "reached_target_map"), "reached_target_map")

    def test_campaign_text_wants_wild_battles_suppresses_auto_flee(self) -> None:
        gs = GoalStack()
        gs.set_level(
            GoalItem(
                level="L0_CAMPAIGN", kind="campaign",
                objective="[badge_boulder] Traverse Viridian Forest & earn Boulder Badge — train/recruit coverage for Brock.",
            )
        )
        self.assertTrue(_wants_wild_battles(gs))
        gs.set_level(
            GoalItem(level="L0_CAMPAIGN", kind="campaign", objective="[badge_boulder] Reach Pewter City.")
        )
        self.assertFalse(_wants_wild_battles(gs))
        gs.tactical_advice = "Hunt wild Pokemon in the grass for EXP."
        self.assertTrue(_wants_wild_battles(gs))


if __name__ == "__main__":
    unittest.main()
