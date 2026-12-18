"""Tests for V3 3-Tier Hierarchical Memory & Fair-Play Trainer Intel."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.memory_v3 import MemoryV3


class TestMemoryV3(unittest.TestCase):
    def test_three_tier_auto_archival_shop_and_wild_sightings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "memory_v3.json"
            mem = MemoryV3(save_path=p)

            # Tier 1 scratchpad note in PalletTown + Tier 2 quest note (allowed notebook types:
            # a custom/partial goal and an uncompleted NPC quest).
            n1 = mem.notebook.add_note("reminder", "Need to buy Poke Balls before Pewter Gym.", location="PalletTown", step=1)
            n2 = mem.notebook.add_note("quest", "Deliver Oak's Parcel to Prof. Oak in Pallet Town.", location="ViridianCity", step=10)
            self.assertIsNotNone(n1)
            self.assertIsNotNone(n2)
            self.assertEqual(n1.tier, "scratchpad")
            self.assertEqual(n2.tier, "quest")

            # Moving to ViridianCity after 50 steps archives stale PalletTown scratchpad note automatically!
            archived = mem.notebook.archive_stale_scratchpad("ViridianCity", current_step=60, max_age_steps=45)
            self.assertEqual(archived, 1)
            self.assertEqual(len(mem.notebook.scratchpad), 0)
            self.assertEqual(len(mem.notebook.quests), 1)

            # Tier 3 world knowledge: shops + wild sightings + fair-play trainer intel
            mem.record_shop_stock("ViridianCity_Mart", [(4, "Poke Ball"), (13, "Potion")])
            self.assertTrue(mem.record_wild_sighting("Route22", "Mankey"))
            self.assertFalse(mem.record_wild_sighting("Route22", "Mankey"))

            ti = mem.start_trainer_encounter("PewterCity_Gym", "Geodude", 12, total_balls=2)
            ev = mem.ingest_battle_observation(ti, "Geodude", 12, "Foe GEODUDE used Rock Tomb!")
            self.assertEqual(len(ev), 1)
            mem.finish_trainer_encounter(ti, won=False, summary="Lost to Rock Tomb.")
            mem.save()

            # Reload and verify persistence
            mem2 = MemoryV3(save_path=p)
            self.assertIn("ViridianCity_Mart", mem2.known_shops)
            self.assertEqual(mem2.seen_wild_by_map["Route22"], ["Mankey"])
            self.assertEqual(len(mem2.after_action_reports), 1)



    def test_trainer_intel_contract_and_legacy_deserialization(self) -> None:
        from src.contracts import TrainerIntel

        ti = TrainerIntel.from_dict({
            "trainer_key": "pewter|brock",
            "map_name": "PewterCity_Gym",
            "seen_mons": [{"species": "Onix", "level": 14, "moves_observed": ["Rock Tomb"]}],
            "observed_heal_items": ["Full Heal"],
            "losses": 1,
        })
        self.assertEqual(len(ti.observed_party), 1)
        self.assertEqual(ti.trainer_items_used, ["Full Heal"])
        self.assertEqual(ti.last_outcome, "LOSS")
        self.assertIsNotNone(ti.find_mon("onix"))
        self.assertIsNone(ti.find_mon("Geodude"))
        d = ti.to_dict()
        self.assertIn("observed_party", d)
        self.assertIn("trainer_items_used", d)


if __name__ == "__main__":
    unittest.main()
