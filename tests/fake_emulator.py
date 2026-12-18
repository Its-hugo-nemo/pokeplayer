"""Deterministic in-memory GBA RAM simulator implementing EmulatorBus for Phase 1 tests."""

from __future__ import annotations

import struct
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

from src.charset import encode_gen3_string
from src.emulator import KEY_BITS
from src.ram_decoder import SUBSTRUCT_ORDERS
from src.rom_ref import ItemInfo, MoveInfo, RomSpeciesRef, SpeciesInfo
from src.symbols import (
    SB1_FLAGS,
    SB1_MAP_GROUP,
    SB1_MAP_NUM,
    SB1_MONEY,
    SB1_POS_X,
    SB1_POS_Y,
    SB1_RIVAL_NAME,
    SB1_VARS,
    SB2_ENCRYPTION_KEY,
    SB2_PLAYER_NAME,
    SymbolRegistry,
)


def pack_gen3_pokemon(
    species_id: int,
    level: int,
    hp: int,
    max_hp: int,
    moves: Tuple[int, int, int, int] = (33, 0, 0, 0),
    pp: Tuple[int, int, int, int] = (35, 0, 0, 0),
    pp_bonuses: int = 0,
    exp: int = 1000,
    held_item_id: int = 0,
    status: int = 0,
    nickname: str = "",
    pid: int = 0x12345678,
    otid: int = 0x00010002,
    stats: Tuple[int, int, int, int, int] = (30, 30, 30, 30, 30),
    is_egg: bool = False,
    ability_bit: int = 0,
    is_box: bool = False,
) -> bytes:
    """Pack a valid encrypted 100B Gen 3 Party Pokemon or 80B BoxPokemon."""
    buf = bytearray(80 if is_box else 100)
    struct.pack_into("<II", buf, 0, pid, otid)
    nick_bytes = encode_gen3_string(nickname or f"Mon{species_id}", max_len=10)
    buf[8:8 + len(nick_bytes)] = nick_bytes

    g_sub = bytearray(12)
    struct.pack_into("<HHIB", g_sub, 0, species_id, held_item_id, exp, pp_bonuses)

    a_sub = bytearray(12)
    struct.pack_into("<HHHHBBBB", a_sub, 0, *moves, *pp)

    e_sub = bytearray(12)
    m_sub = bytearray(12)
    iv_word = (15) | (15 << 5) | (15 << 10) | (15 << 15) | (15 << 20) | (15 << 25)
    if is_egg:
        iv_word |= 1 << 30
    if ability_bit:
        iv_word |= 1 << 31
    struct.pack_into("<I", m_sub, 4, iv_word)

    order = SUBSTRUCT_ORDERS[pid % 24]
    sub_map = {"G": g_sub, "A": a_sub, "E": e_sub, "M": m_sub}
    plain = b"".join(sub_map[ch] for ch in order)

    key = pid ^ otid
    for i in range(12):
        word = struct.unpack_from("<I", plain, i * 4)[0] ^ key
        struct.pack_into("<I", buf, 32 + i * 4, word)

    if not is_box:
        struct.pack_into("<I", buf, 80, status)
        buf[84] = level
        struct.pack_into("<HHHHHHH", buf, 86, hp, max_hp, *stats)

    return bytes(buf)


def pack_battle_mon(
    species_id: int,
    level: int,
    hp: int,
    max_hp: int,
    stats: Tuple[int, int, int, int, int] = (40, 40, 40, 40, 40),
    type1: int = 11,
    type2: int = 11,
    ability_id: int = 67,
    held_item_id: int = 0,
    stat_stages: Optional[Dict[str, int]] = None,
    status1: int = 0,
    status2: int = 0,
) -> bytes:
    """Pack an 88B Gen 3 struct BattlePokemon."""
    buf = bytearray(88)
    struct.pack_into("<HHHHHH", buf, 0x00, species_id, *stats)
    stage_names = ("hp", "atk", "def", "spe", "spa", "spd", "acc", "eva")
    stages = [6] * 8
    if stat_stages:
        for i, name in enumerate(stage_names):
            if name in stat_stages:
                stages[i] = max(0, min(12, 6 + stat_stages[name]))
    buf[0x18:0x20] = bytes(stages)
    buf[0x20] = ability_id
    buf[0x21] = type1
    buf[0x22] = type2
    struct.pack_into("<H", buf, 0x28, hp)
    buf[0x2A] = level
    struct.pack_into("<H", buf, 0x2C, max_hp)
    struct.pack_into("<H", buf, 0x2E, held_item_id)
    struct.pack_into("<I", buf, 0x4C, status1)
    struct.pack_into("<I", buf, 0x50, status2)
    return bytes(buf)


def build_test_rom_ref(symbols: Optional[SymbolRegistry] = None) -> RomSpeciesRef:
    """Build a populated RomSpeciesRef without requiring a copyrighted GBA ROM file."""
    ref = RomSpeciesRef(symbols=symbols)
    ref.exact_maps.update({
        (3, 0): "PalletTown",
        (3, 1): "ViridianCity",
        (3, 2): "PewterCity",
        (3, 3): "CeruleanCity",
        (3, 20): "Route2",
        (3, 21): "Route3",
        (3, 22): "Route4",
        (4, 1): "CeruleanCity_PokemonCenter_1F",
        (4, 2): "CeladonCity_DepartmentStore_4F",
        (4, 3): "IndigoPlateau_PokemonCenter_1F",
        (1, 1): "MtMoon_1F",
        (1, 2): "MtMoon_B1F",
    })
    for sp in (
        SpeciesInfo(7, "Squirtle", 44, 48, 65, 43, 50, 64, 11, 11, catch_rate=45, growth_rate=3, ability1=67),
        SpeciesInfo(8, "Wartortle", 59, 63, 80, 58, 65, 80, 11, 11, catch_rate=45, growth_rate=3, ability1=67),
        SpeciesInfo(25, "Pikachu", 35, 55, 30, 90, 50, 40, 13, 13, catch_rate=190, growth_rate=0, ability1=9),
        SpeciesInfo(133, "Eevee", 55, 55, 50, 55, 45, 65, 0, 0, catch_rate=45, growth_rate=0, ability1=50),
        SpeciesInfo(41, "Zubat", 40, 45, 35, 55, 30, 40, 3, 2, catch_rate=255, growth_rate=0, ability1=39),
        SpeciesInfo(121, "Starmie", 60, 75, 85, 115, 100, 85, 11, 14, catch_rate=60, growth_rate=5, ability1=35),
        SpeciesInfo(16, "Pidgey", 40, 45, 40, 56, 35, 35, 0, 2, catch_rate=255, growth_rate=3, ability1=51),
        SpeciesInfo(92, "Gastly", 30, 35, 30, 80, 100, 35, 7, 3, catch_rate=190, growth_rate=3, ability1=26),
    ):
        ref.register_species(sp)

    for mv in (
        MoveInfo(15, "Cut", 0, 50, 0, 95, 30),
        MoveInfo(19, "Fly", 0, 70, 2, 95, 15),
        MoveInfo(28, "Sand-Attack", 23, 0, 4, 100, 15),
        MoveInfo(33, "Tackle", 0, 35, 0, 95, 35),
        MoveInfo(44, "Bite", 31, 60, 17, 100, 25),
        MoveInfo(55, "Water Gun", 0, 40, 11, 100, 25),
        MoveInfo(57, "Surf", 0, 95, 11, 100, 15),
        MoveInfo(70, "Strength", 0, 80, 0, 100, 15),
        MoveInfo(77, "Poisonpowder", 66, 0, 3, 75, 35),
        MoveInfo(84, "Thundershock", 6, 40, 13, 100, 30),
        MoveInfo(106, "Harden", 11, 0, 0, 0, 30),
        MoveInfo(145, "Bubble", 70, 20, 11, 100, 30),
    ):
        ref.register_move(mv)

    for it in (
        ItemInfo(1, "Master Ball", 0, 2),
        ItemInfo(2, "Ultra Ball", 1200, 2),
        ItemInfo(3, "Great Ball", 600, 2),
        ItemInfo(4, "Poke Ball", 200, 2),
        ItemInfo(13, "Potion", 300, 0),
        ItemInfo(22, "Super Potion", 700, 0),
        ItemInfo(24, "Revive", 1500, 0),
        ItemInfo(34, "Ether", 1200, 0),
        ItemInfo(94, "Thunderstone", 2100, 0),
        ItemInfo(133, "Oran Berry", 20, 4),
        ItemInfo(202, "Light Ball", 100, 0),
        ItemInfo(289, "Tm01", 3000, 3),
        ItemInfo(316, "Tm28", 2000, 3),
        ItemInfo(339, "Hm01", 0, 3),
        ItemInfo(341, "Hm03", 0, 3),
        ItemInfo(350, "Poke Flute", 0, 1),
        ItemInfo(364, "Tm Case", 0, 1),
        ItemInfo(365, "Berry Pouch", 0, 1),
    ):
        ref.register_item(it)

    return ref


class FakeEmulator:
    """In-memory GBA EWRAM/IWRAM bus implementing EmulatorBus with scriptable input hooks."""

    SB1_ADDR = 0x02025000
    SB2_ADDR = 0x02029000
    VMAP_ADDR = 0x02030000
    PC_ADDR = 0x02000100
    BAG_ITEMS_ADDR = 0x0202B000
    BAG_KEY_ADDR = 0x0202B200
    BAG_BALLS_ADDR = 0x0202B400
    BAG_TM_ADDR = 0x0202B600
    BAG_BERRY_ADDR = 0x0202B800
    SHOP_LIST_ADDR = 0x0202BA00

    def __init__(self, symbols: Optional[SymbolRegistry] = None) -> None:
        self.symbols = symbols or SymbolRegistry()
        self.ewram = bytearray(0x40000)
        self.iwram = bytearray(0x8000)
        self.frame = 0
        self.external_ticker = False
        self._queue: Deque[Dict[str, int]] = deque()
        self._current: Optional[Dict[str, int]] = None
        self.pressed_history: List[List[str]] = []
        self.on_key_press: Optional[Callable[["FakeEmulator", int], None]] = None
        self.on_frame: Optional[Callable[["FakeEmulator"], None]] = None
        self.enc_key = 0x1234ABCD
        self._init_default_in_game()

    def _init_default_in_game(self) -> None:
        s = self.symbols
        self.write_u32(s.addr("gSaveBlock1Ptr"), self.SB1_ADDR)
        self.write_u32(s.addr("gSaveBlock2Ptr"), self.SB2_ADDR)
        self.write_u32(s.addr("gPokemonStoragePtr"), self.PC_ADDR)
        self.write_u32(s.addr("gMain") + 0x04, s.addr("CB2_Overworld"))
        self.write_u8(s.addr("sStartMenuWindowId"), 0xFF)
        self.write_u32(self.SB2_ADDR + SB2_ENCRYPTION_KEY, self.enc_key)
        self.write_bytes(self.SB2_ADDR + SB2_PLAYER_NAME, encode_gen3_string("Nova", 8))
        self.write_bytes(self.SB1_ADDR + SB1_RIVAL_NAME, encode_gen3_string("Vex", 8))
        self.set_money(3000)
        self.set_pos(3, 3, 10, 10)  # CeruleanCity (10,10)
        self.setup_vmap(24, 24)
        # Wire 5 bag pockets
        pockets = [
            (self.BAG_ITEMS_ADDR, 40),
            (self.BAG_KEY_ADDR, 30),
            (self.BAG_BALLS_ADDR, 16),
            (self.BAG_TM_ADDR, 58),
            (self.BAG_BERRY_ADDR, 43),
        ]
        for i, (ptr, cap) in enumerate(pockets):
            self.write_bytes(s.addr("gBagPockets") + i * 8, struct.pack("<IHH", ptr, cap, 0))

    @property
    def connected(self) -> bool:
        return True

    def _slice(self, addr: int) -> Tuple[bytearray, int]:
        if 0x02000000 <= addr < 0x02040000:
            return self.ewram, addr - 0x02000000
        if 0x03000000 <= addr < 0x03008000:
            return self.iwram, addr - 0x03000000
        raise ValueError(f"Address {hex(addr)} outside FakeEmulator RAM")

    def write_bytes(self, addr: int, data: bytes) -> None:
        mem, off = self._slice(addr)
        mem[off:off + len(data)] = data

    def write_u8(self, addr: int, val: int) -> None:
        self.write_bytes(addr, bytes([val & 0xFF]))

    def write_u16(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<H", val & 0xFFFF))

    def write_u32(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<I", val & 0xFFFFFFFF))

    def read_bytes(self, addr: int, length: int) -> bytes:
        mem, off = self._slice(addr)
        return bytes(mem[off:off + length])

    def read_multi(self, regions: List[Tuple[int, int]]) -> List[bytes]:
        return [self.read_bytes(a, l) for a, l in regions]

    def set_pos(self, map_group: int, map_num: int, x: int, y: int, map_type: int = 1) -> None:
        self.write_bytes(self.SB1_ADDR + SB1_POS_X, struct.pack("<hhBB", x, y, map_group, map_num))
        self.write_u8(self.symbols.addr("gMapHeader") + 0x17, map_type)

    def set_money(self, amount: int) -> None:
        self.write_u32(self.SB1_ADDR + SB1_MONEY, amount ^ self.enc_key)

    def set_flag(self, flag_id: int, value: bool = True) -> None:
        addr = self.SB1_ADDR + SB1_FLAGS + (flag_id >> 3)
        cur = self.read_bytes(addr, 1)[0]
        if value:
            cur |= 1 << (flag_id & 7)
        else:
            cur &= ~(1 << (flag_id & 7))
        self.write_u8(addr, cur)

    def set_var(self, var_id: int, value: int) -> None:
        idx = var_id - 0x4000
        self.write_u16(self.SB1_ADDR + SB1_VARS + idx * 2, value)

    def setup_vmap(self, map_w: int, map_h: int, default_tile: int = 0x0001) -> None:
        vw, vh = map_w + 14, map_h + 14
        self.vmap_w, self.vmap_h = vw, vh
        self.write_bytes(self.symbols.addr("gBackupMapLayout"), struct.pack("<iiI", vw, vh, self.VMAP_ADDR))
        tiles = struct.pack("<H", default_tile) * (vw * vh)
        self.write_bytes(self.VMAP_ADDR, tiles)

    def set_vmap_tile(self, x: int, y: int, metatile_id: int = 1, collision: int = 0, elevation: int = 0) -> None:
        vx, vy = x + 7, y + 7
        val = (metatile_id & 0x3FF) | ((collision & 3) << 10) | ((elevation & 0xF) << 12)
        off = (vy * self.vmap_w + vx) * 2
        self.write_u16(self.VMAP_ADDR + off, val)

    def set_object(self, slot: int, x: int, y: int, gfx_id: int = 1, facing: int = 1, trainer_type: int = 0, sight: int = 0) -> None:
        base = self.symbols.addr("gObjectEvents") + slot * 36
        buf = bytearray(36)
        buf[0x00] = 0x01  # active
        buf[0x05] = gfx_id
        buf[0x07] = trainer_type
        struct.pack_into("<hh", buf, 0x10, x + 7, y + 7)
        buf[0x18] = facing
        buf[0x19] = sight
        self.write_bytes(base, bytes(buf))

    def set_party(self, mons: List[bytes]) -> None:
        self.write_u8(self.symbols.addr("gPlayerPartyCount"), len(mons))
        self.write_bytes(self.symbols.addr("gPlayerParty"), b"\x00" * 600)
        for i, raw in enumerate(mons[:6]):
            self.write_bytes(self.symbols.addr("gPlayerParty") + i * 100, raw)

    def set_enemy_party(self, mons: List[bytes]) -> None:
        self.write_u8(self.symbols.addr("gEnemyPartyCount"), len(mons))
        self.write_bytes(self.symbols.addr("gEnemyParty"), b"\x00" * 600)
        for i, raw in enumerate(mons[:6]):
            self.write_bytes(self.symbols.addr("gEnemyParty") + i * 100, raw)

    def set_bag_pocket(self, pocket_idx: int, items: List[Tuple[int, int]]) -> None:
        addrs = (self.BAG_ITEMS_ADDR, self.BAG_KEY_ADDR, self.BAG_BALLS_ADDR, self.BAG_TM_ADDR, self.BAG_BERRY_ADDR)
        base = addrs[pocket_idx]
        self.write_bytes(base, b"\x00" * (40 * 4))
        low_key = self.enc_key & 0xFFFF
        for i, (iid, qty) in enumerate(items):
            raw_q = qty if pocket_idx == 1 else (qty ^ low_key)
            self.write_bytes(base + i * 4, struct.pack("<HH", iid, raw_q))

    def set_box_pokemon(self, box_1based: int, slot_1based: int, raw80: bytes) -> None:
        off = 4 + ((box_1based - 1) * 30 + (slot_1based - 1)) * 80
        self.write_bytes(self.PC_ADDR + off, raw80)

    def set_current_box(self, box_1based: int) -> None:
        self.write_u32(self.PC_ADDR, box_1based - 1)

    def set_shop_items(self, item_ids: List[int]) -> None:
        for i, iid in enumerate(item_ids):
            self.write_u16(self.SHOP_LIST_ADDR + i * 2, iid)
        self.write_u32(self.symbols.addr("sShopData") + 4, self.SHOP_LIST_ADDR)
        self.write_u16(self.symbols.addr("sShopData") + 16, len(item_ids))

    def status(self) -> Tuple[int, bool, int]:
        return self.frame, (self._current is not None or len(self._queue) > 0), len(self._queue)

    def press_keys(self, keys: List[str], hold_frames: int = 8, release_frames: int = 8) -> None:
        mask = 0
        up = [k.upper() for k in keys]
        for k in up:
            mask |= KEY_BITS.get(k, 0)
        self.pressed_history.append(up)
        self._queue.append({"mask": mask, "hold": hold_frames, "release": release_frames, "fired": 0})

    def press_button(self, button: str, hold_frames: int = 8, release_frames: int = 8, run: bool = False) -> None:
        keys = [button.upper()]
        if run and button.upper() in ("UP", "DOWN", "LEFT", "RIGHT"):
            keys.append("B")
        self.press_keys(keys, hold_frames=hold_frames, release_frames=release_frames)

    def clear_keys(self) -> None:
        self._queue.clear()
        self._current = None

    def tick_frames(self, count: int = 1) -> int:
        for _ in range(max(1, count)):
            self.frame += 1
            if self._current is None and self._queue:
                self._current = self._queue.popleft()
            if self._current is not None:
                if not self._current["fired"]:
                    self._current["fired"] = 1
                    if self.on_key_press is not None:
                        self.on_key_press(self, self._current["mask"])
                if self._current["hold"] > 0:
                    self._current["hold"] -= 1
                elif self._current["release"] > 0:
                    self._current["release"] -= 1
                else:
                    self._current = None
            if self.on_frame is not None:
                self.on_frame(self)
        return self.frame

    def screenshot(self, output_path: str) -> bool:
        return True

    def save_state(self, output_path: str) -> bool:
        return True

    def load_state(self, input_path: str) -> bool:
        return True
