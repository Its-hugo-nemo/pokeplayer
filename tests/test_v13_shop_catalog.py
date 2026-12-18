"""V13 shop catalog tests (Barrett 2026-12-16).

Bot guessed item_id=1 (Master Ball), 3 (Great Ball), 2 (Ultra Ball) because known_shops only
stored item names and the payload had no live stock with item_ids/prices. It gave up saying the
shop was impossible instead of picking Poke Ball item_id=4 from the stock list.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.action_schema import ActionRegistry, ActionSpec
from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.llm_client import STRATEGIST_SYSTEM_PROMPT
from src.memory_v3 import MemoryV3
from src.rom_ref import ItemInfo
from src.semantic_atlas import SemanticPOISet
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref
from tests.test_v10_continuous_supervisor import _StubRouter


class TestShopCatalog(unittest.TestCase):
    def _engine(self, td: str) -> AgentEngineV3:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        cfg = V3Config(state_dir=Path(td), real_time_1x=False)
        eng = AgentEngineV3(emu, cfg, rom_ref=ref, router=_StubRouter(cfg))
        eng.rom_ref.items[1] = ItemInfo(1, "Master Ball", 0, 0)
        eng.rom_ref.items[2] = ItemInfo(2, "Ultra Ball", 1200, 0)
        eng.rom_ref.items[3] = ItemInfo(3, "Great Ball", 600, 0)
        eng.rom_ref.items[4] = ItemInfo(4, "Poke Ball", 200, 0)
        eng.rom_ref.items[13] = ItemInfo(13, "Potion", 300, 0)
        return eng

    def _state(self, eng: AgentEngineV3, money: int = 1668, screen: str = "OVERWORLD",
               map_name: str = "PewterCity_Mart", shop_items=None):
        st = replace(eng.decoder.read_state(), in_game=True, ui_screen=screen, map_name=map_name)
        st = replace(st, progression=replace(st.progression, money=money))
        if shop_items is not None:
            st = replace(st, shop_items=shop_items)
        return st

    def test_old_name_only_shops_upgrade_to_item_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "memory_v3.json"
            mem = MemoryV3(save_path=p)
            mem.known_shops = {"PewterCity_Mart": ["Poké Ball", "Potion"]}
            mem.save()
            mem2 = MemoryV3(save_path=p)
            self.assertEqual(mem2.known_shops["PewterCity_Mart"][0]["name"], "Poké Ball")
            self.assertIsNone(mem2.known_shops["PewterCity_Mart"][0]["id"])
            eng = self._engine(td)
            cat = eng._shop_catalog("PewterCity_Mart")
            self.assertEqual([c["item_id"] for c in cat], [4, 13])
            self.assertEqual([c["price"] for c in cat], [200, 300])

    def test_record_shop_stock_keeps_ids_and_prices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryV3(save_path=Path(td) / "memory_v3.json")
            mem.record_shop_stock("PewterCity_Mart", [(4, "Poke Ball", 200), (13, "Potion", 300)])
            self.assertEqual(mem.known_shops["PewterCity_Mart"], [
                {"id": 4, "name": "Poke Ball", "price": 200},
                {"id": 13, "name": "Potion", "price": 300},
            ])

    def test_guessed_ball_ids_rejected_with_available_stock_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.memory.record_shop_stock("PewterCity_Mart", [(4, "Poke Ball", 200), (13, "Potion", 300)])
            st = self._state(eng, money=1668)
            # Master Ball has price 0 -> never purchasable.
            why = eng._order_shop_problem("shop_buy item_id=1 qty=10", st)
            self.assertIn("not purchasable", why)
            self.assertIn("Available here: item_id=4 Poke Ball ($200)", why)
            # Great/Ultra Balls are price>0 but not in this shop's stock.
            why3 = eng._order_shop_problem("shop_buy item_id=3 qty=8", st)
            self.assertIn("not in PewterCity_Mart stock", why3)
            self.assertIn("item_id=4 Poke Ball", why3)
            why2 = eng._order_shop_problem("shop_buy item_id=2 qty=8", st)
            self.assertIn("not in PewterCity_Mart stock", why2)
            # Poke Ball id=4 is allowed, and by-name orders resolve to the live id too.
            self.assertEqual(eng._order_shop_problem("shop_buy item_id=4 qty=2", st), "")
            self.assertEqual(eng._order_shop_problem("shop_buy Poke Ball qty=2", st), "")
            self.assertIn("cannot afford Poke Ball x10", eng._order_shop_problem("shop_buy item_id=4 qty=10", st))
            # Missing item_id with no resolvable name is rejected with guidance.
            self.assertIn("needs an item_id", eng._order_shop_problem("shop_buy qty=2", st))

    def test_payload_exposes_current_shop_stock_and_known_shop_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            eng.memory.record_shop_stock("PewterCity_Mart", [(4, "Poke Ball", 200), (13, "Potion", 300)])
            st = self._state(eng, money=250, screen="BUY_MENU", shop_items=[(4, "Poke Ball"), (13, "Potion")])
            sp = eng._build_strategist_payload(st, SemanticPOISet(map_id="", map_name=st.map_name), "monitor")
            shop = sp["current_shop"]
            self.assertEqual(shop["map"], "PewterCity_Mart")
            self.assertTrue(shop["open"])
            self.assertEqual(shop["money"], 250)
            self.assertEqual([(s["item_id"], s["name"], s["price"], s["affordable"]) for s in shop["stock"]], [
                (4, "Poke Ball", 200, True),
                (13, "Potion", 300, False),
            ])
            self.assertEqual(shop["affordable_item_ids"], [4])
            self.assertEqual(sp["known_shops"]["PewterCity_Mart"][0], {"item_id": 4, "name": "Poke Ball", "price": 200})
            self.assertEqual(sp["known_shops"]["PewterCity_Mart"][1]["item_id"], 13)

    def test_shop_buy_parses_deterministically_inside_buy_menu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = self._engine(td)
            reg = ActionRegistry(ui_screen="BUY_MENU")
            reg.add(ActionSpec("shop_buy", "buy", {
                "type": "object",
                "properties": {
                    "tool": {"const": "shop_buy"},
                    "item_id": {"type": "integer", "enum": [4, 13]},
                    "qty": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["tool", "item_id", "qty"], "additionalProperties": False,
            }))
            self.assertEqual(eng._order_to_action("shop_buy item_id=4 qty=5", reg),
                             {"tool": "shop_buy", "item_id": 4, "qty": 5})
            self.assertIsNone(eng._order_to_action("shop_buy item_id=1 qty=5", reg))
            from types import SimpleNamespace
            st, _ = eng._deterministic_order_result(
                {"tool": "shop_buy", "item_id": 4, "qty": 5},
                SimpleNamespace(ok=True, summary="Bought item_id 4 x5 for $1000.", state=None),
            )
            self.assertEqual(st, "done")

    def test_prompt_requires_live_stock_item_ids(self) -> None:
        sp = STRATEGIST_SYSTEM_PROMPT
        self.assertIn("current_shop.stock", sp)
        self.assertIn("known_shops", sp)
        self.assertIn("item_id=4", sp)
        self.assertIn("Master/Ultra/Great Balls", sp)
        self.assertIn("Available here: item_id=", sp)


if __name__ == "__main__":
    unittest.main()
