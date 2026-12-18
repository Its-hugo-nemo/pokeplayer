"""V12 shop affordability guard tests (Barrett 2026-12-16).

Bot decided the Mart was unusable because it looped open_shop/exit_shop with $48: the
Supervisor ordered shop_buy without checking money, BUY_MENU hid shop_buy (nothing
affordable) so only exit_shop was legal, and recovery misread the loop as a broken shop.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.memory_v3 import MemoryV3, is_unnecessary_note
from src.llm_client import STRATEGIST_SYSTEM_PROMPT
from src.rom_ref import ItemInfo
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter
from src.symbols import SymbolRegistry


class TestShopAffordability(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        eng = AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))
        eng.rom_ref.items[2] = ItemInfo(2, "Potion", 300, 0)
        eng.rom_ref.items[3] = ItemInfo(3, "Antidote", 100, 0)
        eng.rom_ref.items[4] = ItemInfo(4, "Poke Ball", 200, 0)
        return eng

    def _state(self, eng: AgentEngineV3, money: int = 48, screen: str = "OVERWORLD", map_name: str = "PewterCity_Mart"):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen=screen, map_name=map_name)
        return replace(st, progression=replace(st.progression, money=money))

    def test_unaffordable_shop_buy_and_open_shop_are_blocked_in_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            st = self._state(eng, money=48)
            why = eng._order_shop_problem("shop_buy item_id=2 qty=3", st)
            self.assertIn("cannot afford Potion x3", why)
            self.assertIn("$900", why)
            self.assertIn("$48", why)
            self.assertIn("trainer battles", why)
            self.assertIn("not enough money", eng._order_shop_problem("open_shop", st))
            # Affordable orders pass.
            rich = self._state(eng, money=1000)
            self.assertEqual(eng._order_shop_problem("shop_buy item_id=2 qty=3", rich), "")
            self.assertEqual(eng._order_shop_problem("open_shop", rich), "")
            # Unknown item / not in BUY_MENU stock.
            self.assertIn("unknown shop item_id", eng._order_shop_problem("shop_buy item_id=99 qty=1", rich))
            menu = self._state(eng, money=1000, screen="BUY_MENU")
            menu = replace(menu, shop_items=[(4, "Poke Ball")])
            self.assertIn("is not in PewterCity_Mart stock", eng._order_shop_problem("shop_buy item_id=2 qty=1", menu))
            self.assertEqual(eng._order_shop_problem("shop_buy item_id=4 qty=1", menu), "")

    def test_open_shop_hidden_when_no_money(self) -> None:
        from dataclasses import replace as dc_replace
        from src.ram_decoder import FairPlayRAMDecoder
        from src.semantic_atlas import SemanticAtlas
        from src.action_schema import build_action_registry
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dc_replace(dec.read_state(), in_game=True, ui_screen="OVERWORLD", map_name="PewterCity_Mart")
        st = dc_replace(st, progression=dc_replace(st.progression, money=48))
        atlas = SemanticAtlas()
        atlas.observe(st)
        reg = build_action_registry(st, atlas, atlas.build_semantic_pois(st), ref)
        self.assertNotIn("open_shop", reg.specs)
        st2 = dc_replace(st, progression=dc_replace(st.progression, money=500))
        atlas2 = SemanticAtlas()
        atlas2.observe(st2)
        reg2 = build_action_registry(st2, atlas2, atlas2.build_semantic_pois(st2), ref)
        self.assertIn("open_shop", reg2.specs)

    def test_prompt_states_shop_price_facts_and_not_broken(self) -> None:
        sp = STRATEGIST_SYSTEM_PROMPT
        self.assertIn("Poke Balls cost $200", sp)
        self.assertIn("below an item's price", sp)
        self.assertIn("NEVER that the shop is broken or unusable", sp)
        self.assertIn("do NOT order `shop_buy`", sp)

    def test_shop_advisory_broken_notes_are_rejected_and_purged(self) -> None:
        bad = [
            "Viridian City Mart: $48 too low for any item (Poke Ball $200, Potion $300). Do not return until richer.",
            "Pewter City Mart is unusable/broken; do not return or try to buy there.",
            "Shop is stalling; avoid entering the Mart again.",
        ]
        for t in bad:
            self.assertTrue(is_unnecessary_note(t), msg=t)
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryV3(save_path=Path(td) / "memory_v3.json")
            self.assertIsNone(mem.notebook.add_note("discovery", bad[0]))
            # Rejection is visible so the Supervisor doesn't re-emit it.
            self.assertTrue(any("Do not return" in r.get("text", "") for r in mem.notebook.recent_rejected))
            # A proper goal note survives.
            ok = mem.notebook.add_note("todo", "Earn $200 from trainer battles to buy Poke Balls at the Mart.")
            self.assertIsNotNone(ok)
            self.assertFalse(is_unnecessary_note(ok.text))


if __name__ == "__main__":
    unittest.main()
