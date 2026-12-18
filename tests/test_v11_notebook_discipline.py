"""V11 notebook discipline tests (Barrett 2026-12-17).

The notebook holds ONLY: an uncompleted NPC quest, a useful NPC/shop location, or a
custom/partial goal. It must reject logs of completed actions and pathing/exploration facts,
and regularly prune stale/unnecessary notes.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.memory_v3 import HierarchicalNotebookAdapter, is_unnecessary_note
from src.llm_client import EXECUTOR_SYSTEM_PROMPT, STRATEGIST_SYSTEM_PROMPT


class TestNotebookDiscipline(unittest.TestCase):
    def test_allowed_note_types_pass(self) -> None:
        allowed = [
            "Deliver Oak's Parcel to Prof. Oak in his lab.",
            "Return to Prof. Oak with the Parcel for the Pokedex quest.",
            "Viridian City Mart sells Poke Balls for $200; buy supplies before Pewter Gym.",
            "Train Mankey to level 12 before challenging the Pewter Gym leader.",
            "Find the Pewter Gym leader Brock and beat him for the Boulder Badge.",
            "Viridian City Pokemon Center nurse heals party for free.",
            "Custom goal: catch a Pidgey for the team before leaving Route 2.",
        ]
        for t in allowed:
            self.assertFalse(is_unnecessary_note(t), msg=t)

    def test_action_and_pathing_notes_are_rejected(self) -> None:
        rejected = [
            "Viridian Forest fully explored. North doors (4,9),(5,9) lead to Route2_ViridianForest_NorthEntrance.",
            "Route2 north border leads to Pewter City (16 steps).",
            "Entered door (5,9) -> Route2_ViridianForest_NorthEntrance.",
            "Entered Viridian City Mart and bought 5 Poke Balls.",
            "Wartortle L22 defeated Weedle and caught Rattata.",
            "Read sign at (23,1): TRAINER TIPS.",
            "Route2 has 35 unseen frontiers with wild Rattata — ideal grinding spot.",
            "Viridian Forest door 6,9 message 'LEAVING VIRIDIAN FOREST PEWTER CITY AHEAD' confirms exit.",
            "Route22 north gate requires Boulder Badge — impassable until Pewter Gym is beaten.",
            "Walked 20 steps toward the north exit.",
        ]
        for t in rejected:
            self.assertTrue(is_unnecessary_note(t), msg=t)

    def test_add_update_and_load_filter_unnecessary_notes(self) -> None:
        nb = HierarchicalNotebookAdapter()
        self.assertIsNone(nb.add_note("discovery", "Entered Route2 and walked 16 steps north."))
        ok = nb.add_note("quest", "Deliver Oak's Parcel to Prof. Oak in Pallet Town.")
        self.assertIsNotNone(ok)
        self.assertIsNone(nb.add_note("quest", "Fully explored Viridian Forest; north doors lead to Pewter."))
        self.assertTrue(nb.update_note(ok.id, "Entered the lab and talked to Oak.") is False)
        self.assertTrue(nb.update_note(ok.id, "Talk to Prof. Oak in his lab to deliver the Parcel.") is True)
        # Loading old state drops action/pathing notes from active lists and archive.
        raw = nb.to_dict()
        raw["scratchpad"].append({
            "id": "n90", "tier": "scratchpad", "category": "discovery",
            "text": "Viridian Forest fully explored. North doors lead to Pewter.", "location": "ViridianForest", "step": 2, "updated_at": 0,
        })
        raw["archived_notes"].append({"id": "n91", "text": "Route2 north border leads to Pewter City (16 steps).", "location": "Route2"})
        nb2 = HierarchicalNotebookAdapter()
        nb2.load_dict(raw)
        texts = [n.text for n in nb2._all_active()]
        self.assertTrue(any("Parcel" in t for t in texts))
        self.assertFalse(any("fully explored" in t.lower() or "north border" in t.lower() for t in texts))
        self.assertFalse(any("north border" in str(a.get("text", "")).lower() for a in nb2.archived_notes))

    def test_prune_removes_clutter_and_old_scratchpad(self) -> None:
        from src.memory_v3 import MemoryNote
        nb = HierarchicalNotebookAdapter()
        nb.scratchpad.append(MemoryNote(
            id="n50", tier="scratchpad", category="reminder",
            text="Need to buy Potions at the Mart before Pewter Gym.", location="ViridianCity", step=1,
        ))
        nb.quests.append(MemoryNote(
            id="n51", tier="quest", category="quest",
            text="Deliver Oak's Parcel to Prof. Oak.", location="PalletTown", step=1,
        ))
        nb.scratchpad.append(MemoryNote(
            id="n52", tier="scratchpad", category="reminder",
            text="Route2 north border leads to Pewter City.", location="Route2", step=200,
        ))
        removed = nb.prune_unnecessary_notes(current_step=130, max_age_steps=120)
        self.assertEqual(removed, 2)  # old scratchpad goal + pathing clutter note
        self.assertEqual(len(nb.scratchpad), 0)
        self.assertEqual(len(nb.quests), 1)

    def test_prompts_define_strict_notebook_policy(self) -> None:
        sp = STRATEGIST_SYSTEM_PROMPT.lower()
        self.assertIn("notebook discipline", sp)
        self.assertIn("uncompleted npc quest", sp)
        self.assertIn("useful npc or shop location", sp)
        self.assertIn("custom/partial goal", sp)
        self.assertIn("never write what the agent has done", sp)
        self.assertIn("on every call remove notes", sp)
        ep = EXECUTOR_SYSTEM_PROMPT.lower()
        self.assertIn("almost always null", ep)
        self.assertIn("never note what you did", ep)
        self.assertNotIn("only durable game facts (places, npcs, items)", ep)


if __name__ == "__main__":
    unittest.main()
