"""Regression tests for the ShopFSM purchase flow under real FRLG message timing.

FRLG prints every shop message at the player's text speed and only then advances
(quantity box -> purchase prompt -> YES/NO -> "Here you go!" -> money deduction).
The previous FSM mashed A on fixed frame counts and desynchronised, looping forever
on a prompt while reporting "Purchase did not change bag quantity or money".

The fake below models that timing: shop messages are "printed" over many frames
(tracked in the EWRAM sTextPrinters table, window 2) and A/B only speed printing.
"""

from __future__ import annotations

import struct
import unittest

from src.charset import encode_gen3_string
from src.config import V3Config
from src.emulator import KEY_BITS
from src.frame_driver import FrameDriver
from src.menu_fsms import ShopFSM
from src.ram_decoder import FairPlayRAMDecoder
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class _FakeShop:
    """Deterministic model of the FRLG BuyMenu CB2 flow with print delays."""

    PRINT_FRAMES = 40
    PRICES = {4: 200, 13: 300, 14: 100, 18: 200}
    NAMES = {4: "POKé BALL", 13: "POTION", 14: "ANTIDOTE", 18: "PARLYZ HEAL"}

    def __init__(self, emu: FakeEmulator, sym: SymbolRegistry, items=(4, 13)) -> None:
        self.emu = emu
        self.sym = sym
        self.items = list(items)
        self.cursor = 0
        self.item = self.items[0]
        self.qty = 1
        self.money = 3032
        self.bags = {4: 5, 13: 0}
        self.state = "LIST"
        self.print_left = 0
        self.after_print = None
        self.after_print_deduct = 0
        self.tp_base = sym.addr("sTextPrinters") + 2 * 0x24
        self.var4 = sym.addr("gStringVar4")
        emu.write_u32(sym.addr("gMain") + 0x04, sym.addr("CB2_BuyMenu"))
        emu.write_u8(sym.addr("sLockFieldControls"), 1)
        emu.set_shop_items(self.items)
        emu.set_money(self.money)
        emu.set_bag_pocket(2, [(iid, q) for iid, q in self.bags.items() if q > 0])
        self._sync_dialogue("$200")
        emu.on_key_press = self._on_key
        emu.on_frame = self._on_frame

    def _sync_dialogue(self, text: str) -> None:
        data = encode_gen3_string(text)
        self.emu.write_bytes(self.var4, data + b"\x00" * (160 - len(data)))

    def _start_print(self, text: str, next_state: str, deduct: int = 0) -> None:
        self._sync_dialogue(text)
        self.emu.write_u8(self.tp_base + 0x04, 2)
        self.emu.write_u8(self.tp_base + 0x1B, 1)
        self.print_left = self.PRINT_FRAMES
        self.after_print = next_state
        self.after_print_deduct = deduct

    def _to_list(self) -> None:
        self.state = "LIST"
        self.print_left = 0
        self.after_print = None
        self._sync_dialogue("$%d" % self.money)

    def _max_qty(self, iid: int) -> int:
        return max(1, min(99, self.money // self.PRICES[iid]))

    def _on_key(self, e: FakeEmulator, mask: int) -> None:
        if self.print_left > 0:
            if mask & (KEY_BITS["A"] | KEY_BITS["B"]):
                self.print_left = min(self.print_left, 2)  # speed up printing
            return
        if self.state == "LIST":
            if mask & KEY_BITS["UP"]:
                self.cursor = max(0, self.cursor - 1)
            elif mask & KEY_BITS["DOWN"]:
                self.cursor = min(len(self.items) - 1, self.cursor + 1)
            elif mask & KEY_BITS["A"]:
                self.item = self.items[self.cursor]
                self.qty = 1
                if self.money < self.PRICES[self.item]:
                    self._start_print("You don't have enough money.", "WAIT_A")
                else:
                    self._start_print(
                        "%s? Certainly. How many would you like?" % self.NAMES[self.item], "QTY"
                    )
        elif self.state == "QTY":
            if mask & KEY_BITS["UP"]:
                self.qty = min(self._max_qty(self.item), self.qty + 1)
            elif mask & KEY_BITS["DOWN"]:
                self.qty = max(1, self.qty - 1)
            elif mask & KEY_BITS["A"]:
                self._start_print(
                    "%s, and you want %d. That will be $%d. Okay?"
                    % (self.NAMES[self.item], self.qty, self.PRICES[self.item] * self.qty),
                    "YESNO",
                )
            elif mask & KEY_BITS["B"]:
                self._to_list()
        elif self.state == "YESNO":
            if mask & KEY_BITS["A"]:
                self.bags[self.item] = self.bags.get(self.item, 0) + self.qty
                cost = self.PRICES[self.item] * self.qty
                self._start_print("Here you go! Thank you!", "WAIT_RETURN", deduct=cost)
            elif mask & KEY_BITS["B"]:
                self._to_list()
        elif self.state in ("WAIT_RETURN", "WAIT_A"):
            if mask & (KEY_BITS["A"] | KEY_BITS["B"]):
                self._to_list()

    def _on_frame(self, e: FakeEmulator) -> None:
        if self.print_left <= 0:
            return
        self.print_left -= 1
        if self.print_left == 0:
            e.write_u8(self.tp_base + 0x1B, 0)
            self.state = self.after_print or "LIST"
            if self.after_print_deduct:
                self.money -= self.after_print_deduct
                self.after_print_deduct = 0
                e.set_money(self.money)
            if self.state == "QTY":
                # Real FRLG clears the message window when the quantity box opens.
                self.emu.write_bytes(self.var4, b"\xFF" + b"\x00" * 159)
            elif self.state == "YESNO":
                pass  # "..., and you want N ... Okay?" stays on screen
            else:
                self._sync_dialogue("$%d" % self.money)
            e.set_bag_pocket(2, [(iid, q) for iid, q in self.bags.items() if q > 0])


class TestShopFSM(unittest.TestCase):
    def setUp(self) -> None:
        self.sym = SymbolRegistry()
        self.ref = build_test_rom_ref(self.sym)
        self.emu = FakeEmulator(self.sym)
        self.decoder = FairPlayRAMDecoder(self.emu, self.ref, self.sym)
        self.driver = FrameDriver(self.emu, self.decoder)
        self.shop = None

    def tearDown(self) -> None:
        self.driver.close()

    def _make_shop(self) -> ShopFSM:
        self.shop = _FakeShop(self.emu, self.sym)
        return ShopFSM(self.driver)

    def test_buy_waits_for_message_print_and_buys_exact_qty(self) -> None:
        fsm = self._make_shop()
        res = fsm.buy_item(4, 3)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(self.shop.bags[4], 8)
        self.assertEqual(self.shop.money, 2432)
        self.assertIn("x3", res.detail)

    def test_buy_recovers_when_quantity_box_left_open(self) -> None:
        fsm = self._make_shop()
        # Simulate an interrupted earlier attempt sitting in the quantity box.
        self.emu.on_key_press(self.emu, KEY_BITS["A"])  # select item -> prints "Certainly..."
        for _ in range(self.shop.PRINT_FRAMES + 2):
            self.emu.tick_frames(1)
        self.assertEqual(self.shop.state, "QTY")
        res = fsm.buy_item(13, 2)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(self.shop.bags[13], 2)
        self.assertEqual(self.shop.money, 3032 - 600)

    def test_buy_recovers_when_purchase_prompt_left_open(self) -> None:
        fsm = self._make_shop()
        self.emu.on_key_press(self.emu, KEY_BITS["A"])
        for _ in range(self.shop.PRINT_FRAMES + 2):
            self.emu.tick_frames(1)
        self.emu.on_key_press(self.emu, KEY_BITS["A"])  # confirm qty -> "you want ... Okay?"
        for _ in range(self.shop.PRINT_FRAMES + 2):
            self.emu.tick_frames(1)
        self.assertEqual(self.shop.state, "YESNO")
        res = fsm.buy_item(4, 1)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(self.shop.bags[4], 6)
        self.assertEqual(self.shop.money, 2832)

    def test_buy_quantity_is_clamped_to_affordable(self) -> None:
        fsm = self._make_shop()
        self.shop.money = 700
        self.emu.set_money(700)
        res = fsm.buy_item(4, 5)
        self.assertTrue(res.ok, res.detail)
        self.assertIn("x3", res.detail)  # 700 // 200 = 3
        self.assertEqual(self.shop.money, 100)

    def test_two_purchases_in_a_row(self) -> None:
        fsm = self._make_shop()
        r1 = fsm.buy_item(4, 2)
        r2 = fsm.buy_item(13, 1)
        self.assertTrue(r1.ok, r1.detail)
        self.assertTrue(r2.ok, r2.detail)
        self.assertEqual(self.shop.bags[4], 7)
        self.assertEqual(self.shop.bags[13], 1)
        self.assertEqual(self.shop.money, 3032 - 400 - 300)


if __name__ == "__main__":
    unittest.main()
