"""Fair-play Gen 3 ROM species, move, item, type-chart, growth, learnset, and evolution reference.

Strictly reads static species/move/item Pokédex knowledge and tileset metatile attributes
for decoding the player's visible 15x10 viewport. Never exposes unseen map layouts or
off-screen warps/items to the agent.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .charset import decode_gen3_string
from .symbols import SymbolRegistry

NUM_SPECIES = 412
NUM_MOVES = 355
NUM_ITEMS = 377
NUM_METATILES_IN_PRIMARY = 640

TYPE_NAMES: Dict[int, str] = {
    0: "Normal",
    1: "Fighting",
    2: "Flying",
    3: "Poison",
    4: "Ground",
    5: "Rock",
    6: "Bug",
    7: "Ghost",
    8: "Steel",
    9: "Mystery",
    10: "Fire",
    11: "Water",
    12: "Grass",
    13: "Electric",
    14: "Psychic",
    15: "Ice",
    16: "Dragon",
    17: "Dark",
}

SPECIAL_TYPES = frozenset({10, 11, 12, 13, 14, 15, 16, 17})

NATURE_NAMES = (
    "Hardy", "Lonely", "Brave", "Adamant", "Naughty",
    "Bold", "Docile", "Relaxed", "Impish", "Lax",
    "Timid", "Hasty", "Serious", "Jolly", "Naive",
    "Modest", "Mild", "Quiet", "Bashful", "Rash",
    "Calm", "Gentle", "Sassy", "Careful", "Quirky",
)

# Gen 3 field moves that insert extra entries BEFORE "SWITCH" in FRLG's Party Context Menu
FIELD_MOVES = frozenset({
    "cut",
    "fly",
    "surf",
    "strength",
    "flash",
    "dig",
    "teleport",
    "softboiled",
    "milk drink",
    "sweet scent",
    "rock smash",
    "waterfall",
})

HM_MOVES = frozenset({
    "cut",
    "fly",
    "surf",
    "strength",
    "flash",
    "rock smash",
    "waterfall",
})

# Gen 3 growth rate constants (gSpeciesInfo +19)
GROWTH_MEDIUM_FAST = 0
GROWTH_ERRATIC = 1
GROWTH_FLUCTUATING = 2
GROWTH_MEDIUM_SLOW = 3
GROWTH_FAST = 4
GROWTH_SLOW = 5


def exp_for_level(growth_rate: int, level: int) -> int:
    """Exact Gen 3 experience threshold for a given growth rate and level (1..100)."""
    n = max(1, min(100, int(level)))
    if n <= 1:
        return 0
    if growth_rate == GROWTH_FAST:
        return (4 * n * n * n) // 5
    if growth_rate == GROWTH_SLOW:
        return (5 * n * n * n) // 4
    if growth_rate == GROWTH_MEDIUM_SLOW:
        return max(0, (6 * n * n * n) // 5 - 15 * n * n + 100 * n - 140)
    if growth_rate == GROWTH_ERRATIC:
        if n <= 50:
            return (n * n * n * (100 - n)) // 50
        if n <= 68:
            return (n * n * n * (150 - n)) // 100
        if n <= 98:
            return (n * n * n * ((1911 - 10 * n) // 3)) // 500
        return (n * n * n * (160 - n)) // 100
    if growth_rate == GROWTH_FLUCTUATING:
        if n <= 15:
            return (n * n * n * (((n + 1) // 3) + 24)) // 50
        if n <= 36:
            return (n * n * n * (n + 14)) // 50
        return (n * n * n * ((n // 2) + 32)) // 50
    return n * n * n  # GROWTH_MEDIUM_FAST


def level_from_exp(growth_rate: int, exp: int) -> int:
    """Exact Gen 3 level decoded from BoxPokemon experience points (replaces rough cube root)."""
    if exp <= 0:
        return 1
    lo, hi = 1, 100
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exp_for_level(growth_rate, mid) <= exp:
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass(frozen=True)
class SpeciesInfo:
    species_id: int
    name: str
    hp: int
    atk: int
    defn: int
    spe: int
    spa: int
    spd: int
    type1: int
    type2: int
    catch_rate: int = 45
    exp_yield: int = 64
    growth_rate: int = GROWTH_MEDIUM_FAST
    ability1: int = 0
    ability2: int = 0

    @property
    def types(self) -> Tuple[str, ...]:
        t1 = TYPE_NAMES.get(self.type1, "Normal")
        if self.type2 == self.type1:
            return (t1,)
        return (t1, TYPE_NAMES.get(self.type2, "Normal"))


@dataclass(frozen=True)
class MoveInfo:
    move_id: int
    name: str
    effect: int
    power: int
    type_id: int
    accuracy: int
    pp: int
    secondary_chance: int = 0
    target: int = 0
    priority: int = 0
    flags: int = 0

    @property
    def is_status(self) -> bool:
        return self.power == 0

    @property
    def is_special(self) -> bool:
        return self.type_id in SPECIAL_TYPES

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, "Normal")


def parse_type_chart(chunk: bytes) -> Dict[Tuple[int, int], float]:
    """Parse FRLG ``gTypeEffectiveness`` triplets (atk, def, mult*10).

    The table has a TYPE_FORESIGHT (0xFE,0xFE,0) section separator before the
    Normal->Ghost and Fighting->Ghost immunity rows, and ends with the
    TYPE_ENDTABLE (0xFF,0xFF,0) triplet.  Stopping at 0xFE dropped both Ghost
    immunities.
    """
    chart: Dict[Tuple[int, int], float] = {}
    for i in range(0, len(chunk) - 2, 3):
        atk_t, def_t, mult = chunk[i], chunk[i + 1], chunk[i + 2]
        if atk_t == 0xFF or def_t == 0xFF:
            break
        if atk_t == 0xFE and def_t == 0xFE:
            continue
        chart[(atk_t, def_t)] = mult / 10.0
    return chart


@dataclass(frozen=True)
class ItemInfo:
    item_id: int
    name: str
    price: int = 0
    pocket: int = 0


@dataclass(frozen=True)
class EvolutionEntry:
    method: int
    param: int
    target_species_id: int


class RomSpeciesRef:
    """Static Gen 3 Pokédex/move/item/learnset tables & viewport tileset attribute helper."""

    def __init__(
        self,
        rom_path: Optional[Path] = None,
        map_groups_path: Optional[Path] = None,
        symbols: Optional[SymbolRegistry] = None,
    ) -> None:
        self.symbols = symbols or SymbolRegistry()
        self.rom: bytes = b""
        self.species: Dict[int, SpeciesInfo] = {}
        self.moves: Dict[int, MoveInfo] = {}
        self.moves_by_name: Dict[str, MoveInfo] = {}
        self.items: Dict[int, ItemInfo] = {}
        self.type_chart: Dict[Tuple[int, int], float] = {}
        self.map_names: Dict[int, str] = {}
        self.exact_maps: Dict[Tuple[int, int], str] = {}
        self.learnsets: Dict[int, List[Tuple[int, int]]] = {}  # species_id -> [(level, move_id)]
        self.evolutions: Dict[int, List[EvolutionEntry]] = {}  # species_id -> [EvolutionEntry]
        self.tmhm_masks: Dict[int, int] = {}                   # species_id -> 64-bit TM/HM bitmask

        if map_groups_path and map_groups_path.exists():
            self._load_map_groups(map_groups_path)
        if rom_path and rom_path.exists():
            raw = rom_path.read_bytes()
            if len(raw) >= 0x400000:
                self.rom = raw
                self._load_rom_tables(raw)

    def _load_map_groups(self, path: Path) -> None:
        mg = json.loads(path.read_text(encoding="utf-8"))
        for g_idx, g_name in enumerate(mg.get("group_order", [])):
            for m_idx, m_name in enumerate(mg.get(g_name, [])):
                self.exact_maps[(g_idx, m_idx)] = m_name

    def _load_rom_tables(self, rom: bytes) -> None:
        sp_names_off = self.symbols.rom_offset("gSpeciesNames")
        sp_info_off = self.symbols.rom_offset("gSpeciesInfo")
        mv_names_off = self.symbols.rom_offset("gMoveNames")
        mv_data_off = self.symbols.rom_offset("gBattleMoves")
        items_off = self.symbols.rom_offset("gItems")
        type_eff_off = self.symbols.rom_offset("gTypeEffectiveness")
        map_sec_off = self.symbols.rom_offset("gRegionMapEntries")

        # 1. Species (412 x 11B name, 412 x 28B SpeciesInfo)
        for sid in range(NUM_SPECIES):
            n_off = sp_names_off + sid * 11
            i_off = sp_info_off + sid * 28
            if n_off + 11 > len(rom) or i_off + 28 > len(rom):
                continue
            name = decode_gen3_string(rom[n_off:n_off + 11]).title()
            b = rom[i_off:i_off + 28]
            self.species[sid] = SpeciesInfo(
                species_id=sid,
                name=name or f"Species#{sid}",
                hp=b[0],
                atk=b[1],
                defn=b[2],
                spe=b[3],
                spa=b[4],
                spd=b[5],
                type1=b[6],
                type2=b[7],
                catch_rate=b[8],
                exp_yield=b[9],
                growth_rate=b[19],
                ability1=b[22],
                ability2=b[23],
            )

        # 2. Moves (355 x 13B name, 355 x 12B BattleMove)
        for mid in range(NUM_MOVES):
            n_off = mv_names_off + mid * 13
            m_off = mv_data_off + mid * 12
            if n_off + 13 > len(rom) or m_off + 12 > len(rom):
                continue
            name = decode_gen3_string(rom[n_off:n_off + 13]).title()
            b = rom[m_off:m_off + 12]
            prio = int.from_bytes(b[7:8], "little", signed=True)
            info = MoveInfo(
                move_id=mid,
                name=name or ("-" if mid == 0 else f"Move#{mid}"),
                effect=b[0],
                power=b[1],
                type_id=b[2],
                accuracy=b[3],
                pp=b[4],
                secondary_chance=b[5],
                target=b[6],
                priority=prio,
                flags=b[8],
            )
            self.moves[mid] = info
            if info.name and info.name != "-":
                self.moves_by_name[info.name.lower()] = info

        # 3. Items (377 x 44B Item)
        for iid in range(NUM_ITEMS):
            off = items_off + iid * 44
            if off + 44 > len(rom):
                continue
            name = decode_gen3_string(rom[off:off + 14]).title()
            price = struct.unpack_from("<H", rom, off + 16)[0]
            pocket = rom[off + 26]
            self.items[iid] = ItemInfo(item_id=iid, name=name or f"Item#{iid}", price=price, pocket=pocket)

        # 4. Type chart triplets (atk, def, mult*10)
        if type_eff_off > 0 and type_eff_off + 3 <= len(rom):
            chunk = rom[type_eff_off:type_eff_off + 0x180]
            self.type_chart = parse_type_chart(chunk)

        # 5. Map section names (starting at MAPSEC_PALLET_TOWN = 88, 109 entries)
        if map_sec_off > 0:
            for idx in range(109):
                ptr_off = map_sec_off + idx * 4
                if ptr_off + 4 > len(rom):
                    break
                ptr = struct.unpack_from("<I", rom, ptr_off)[0]
                if 0x08000000 <= ptr < 0x09000000:
                    s_off = ptr - 0x08000000
                    name = decode_gen3_string(rom[s_off:s_off + 28])
                    if name:
                        self.map_names[88 + idx] = name.title()

        # 6. Optional Level-Up Learnsets, Evolutions, and TM/HM Learnsets (when offsets valid)
        self._load_learnsets_and_evolutions(rom)

    def _load_learnsets_and_evolutions(self, rom: bytes) -> None:
        ls_off = self.symbols.rom_offset("gLevelUpLearnsets")
        if 0 < ls_off and ls_off + NUM_SPECIES * 4 <= len(rom):
            for sid in range(NUM_SPECIES):
                ptr = struct.unpack_from("<I", rom, ls_off + sid * 4)[0]
                if not (0x08000000 <= ptr < 0x09000000):
                    continue
                off = ptr - 0x08000000
                entries: List[Tuple[int, int]] = []
                for k in range(32):
                    if off + k * 2 + 2 > len(rom):
                        break
                    val = struct.unpack_from("<H", rom, off + k * 2)[0]
                    if val == 0xFFFF:
                        break
                    move_id = val & 0x01FF
                    lv = (val >> 9) & 0x7F
                    if 1 <= move_id < NUM_MOVES and 1 <= lv <= 100:
                        entries.append((lv, move_id))
                if entries:
                    self.learnsets[sid] = entries

        evo_off = self.symbols.rom_offset("gEvolutionTable")
        if 0 < evo_off and evo_off + NUM_SPECIES * 40 <= len(rom):
            for sid in range(NUM_SPECIES):
                base = evo_off + sid * 40
                evos: List[EvolutionEntry] = []
                for slot in range(5):
                    method, param, target = struct.unpack_from("<HHH", rom, base + slot * 8)
                    if method == 0 or target == 0 or target >= NUM_SPECIES:
                        continue
                    evos.append(EvolutionEntry(method=method, param=param, target_species_id=target))
                if evos:
                    self.evolutions[sid] = evos

        tm_off = self.symbols.rom_offset("sTMHMLearnsets")
        if 0 < tm_off and tm_off + NUM_SPECIES * 8 <= len(rom):
            for sid in range(NUM_SPECIES):
                mask = struct.unpack_from("<Q", rom, tm_off + sid * 8)[0]
                self.tmhm_masks[sid] = mask

    def register_species(self, info: SpeciesInfo) -> None:
        self.species[info.species_id] = info

    def register_move(self, info: MoveInfo) -> None:
        self.moves[info.move_id] = info
        if info.name and info.name != "-":
            self.moves_by_name[info.name.lower()] = info

    def register_item(self, info: ItemInfo) -> None:
        self.items[info.item_id] = info

    def species_name(self, species_id: int) -> str:
        sp = self.species.get(species_id)
        return sp.name if sp else f"Species#{species_id}"

    def move_name(self, move_id: int) -> str:
        if move_id == 0:
            return "-"
        mv = self.moves.get(move_id)
        return mv.name if mv else f"Move#{move_id}"

    def move_info(self, move_id_or_name: int | str) -> Optional[MoveInfo]:
        if isinstance(move_id_or_name, int):
            return self.moves.get(move_id_or_name)
        return self.moves_by_name.get(move_id_or_name.strip().lower())

    def move_base_pp(self, move_id: int) -> int:
        mv = self.moves.get(move_id)
        return mv.pp if mv else 0

    def item_name(self, item_id: int) -> str:
        if item_id == 0:
            return "-"
        it = self.items.get(item_id)
        return it.name if it else f"Item#{item_id}"

    def exact_map_name(self, map_group: int, map_num: int, section_id: int = 0) -> str:
        if map_group == 0x7F and map_num == 0x7F:
            return "DynamicWarp"
        return self.exact_maps.get((map_group, map_num)) or self.map_names.get(section_id, f"Map_{map_group}_{map_num}")

    def effectiveness(self, atk_type: int, def_t1: int, def_t2: int) -> float:
        if atk_type == 9:
            return 1.0
        m1 = self.type_chart.get((atk_type, def_t1), 1.0)
        m2 = 1.0 if def_t2 == def_t1 else self.type_chart.get((atk_type, def_t2), 1.0)
        return m1 * m2

    def upcoming_moves(self, species_id: int, current_level: int, window: int = 6) -> List[Tuple[int, str]]:
        """Return [(level, move_name)] learnable within the next `window` levels."""
        return [
            (lv, self.move_name(mid))
            for lv, mid in self.learnsets.get(species_id, [])
            if current_level < lv <= current_level + window
        ]

    def can_learn_tmhm_index(self, species_id: int, tmhm_index: int) -> bool:
        """Check 0-based TM/HM compatibility index (0..49 = TM01..50, 50..57 = HM01..08)."""
        if not (0 <= tmhm_index < 64):
            return False
        return bool(self.tmhm_masks.get(species_id, 0) & (1 << tmhm_index))

    def read_layout_tileset_attrs(self, layout_ptr: int) -> Tuple[int, int, int, int]:
        """Return (map_w, map_h, pri_attr_rom_off, sec_attr_rom_off) for decoding visible viewport metatiles."""
        if not self.rom or not (0x08000000 <= layout_ptr < 0x09000000):
            return 0, 0, 0, 0
        off = layout_ptr - 0x08000000
        if off + 24 > len(self.rom):
            return 0, 0, 0, 0
        mw, mh, _bptr, _blk_ptr, pri_ts, sec_ts = struct.unpack_from("<iiIIII", self.rom, off)
        return max(0, mw), max(0, mh), self._tileset_attr_offset(pri_ts), self._tileset_attr_offset(sec_ts)

    def _tileset_attr_offset(self, ts_ptr: int) -> int:
        if not (0x08000000 <= ts_ptr < 0x09000000):
            return 0
        toff = ts_ptr - 0x08000000
        if toff + 24 > len(self.rom):
            return 0
        attr_ptr = struct.unpack_from("<I", self.rom, toff + 0x14)[0]
        if 0x08000000 <= attr_ptr < 0x09000000:
            aoff = attr_ptr - 0x08000000
            if aoff + 16 <= len(self.rom):
                return aoff
        return 0

    def metatile_behavior(self, metatile_id: int, pri_attr_off: int, sec_attr_off: int) -> int:
        """Return 9-bit metatile behavior ID for a visible tile."""
        if not self.rom:
            return 0
        if 0 <= metatile_id < NUM_METATILES_IN_PRIMARY and pri_attr_off > 0:
            off = pri_attr_off + metatile_id * 4
            if off + 4 <= len(self.rom):
                return struct.unpack_from("<I", self.rom, off)[0] & 0x1FF
        elif NUM_METATILES_IN_PRIMARY <= metatile_id < 1024 and sec_attr_off > 0:
            off = sec_attr_off + (metatile_id - NUM_METATILES_IN_PRIMARY) * 4
            if off + 4 <= len(self.rom):
                return struct.unpack_from("<I", self.rom, off)[0] & 0x1FF
        return 0

    def read_visible_map_warps(
        self, events_ptr: int, px: int, py: int, dx_min: int = -7, dx_max: int = 7, dy_min: int = -4, dy_max: int = 5
    ) -> List[Dict[str, int]]:
        """Read ONLY warp tiles lying inside the player's visible 15x10 GBA viewport (no destination peeking!).

        Note: Under Fog-of-War, we do NOT reveal `dest_group/dest_num` before the player traverses the warp;
        we only expose that a visible door/stair/ladder/pad exists at `(x, y)` inside the screen!
        """
        if not self.rom or not (0x08000000 <= events_ptr < 0x09000000):
            return []
        ev_off = events_ptr - 0x08000000
        if ev_off + 20 > len(self.rom):
            return []
        warp_count = self.rom[ev_off + 1]
        warps_ptr = struct.unpack_from("<I", self.rom, ev_off + 8)[0]
        if warp_count == 0 or not (0x08000000 <= warps_ptr < 0x09000000):
            return []
        w_off = warps_ptr - 0x08000000
        if w_off + warp_count * 8 > len(self.rom):
            return []
        visible: List[Dict[str, int]] = []
        # Read ALL warps (no 32-warp truncation!), filtering strictly to visible viewport coords
        for i in range(warp_count):
            wx, wy, elev, _wid, _dnum, _dgrp = struct.unpack_from("<hhBBBB", self.rom, w_off + i * 8)
            if (px + dx_min) <= wx <= (px + dx_max) and (py + dy_min) <= wy <= (py + dy_max):
                visible.append({"x": wx, "y": wy, "elevation": elev})
        return visible

    def read_visible_signs(
        self, events_ptr: int, px: int, py: int, dx_min: int = -7, dx_max: int = 7, dy_min: int = -4, dy_max: int = 5
    ) -> List[Dict[str, int]]:
        """Read ONLY visible signs inside the player's 15x10 viewport (hidden items are NOT exposed without Itemfinder)."""
        if not self.rom or not (0x08000000 <= events_ptr < 0x09000000):
            return []
        ev_off = events_ptr - 0x08000000
        if ev_off + 20 > len(self.rom):
            return []
        bg_c = self.rom[ev_off + 3]
        bg_p = struct.unpack_from("<I", self.rom, ev_off + 16)[0]
        if bg_c == 0 or not (0x08000000 <= bg_p < 0x09000000):
            return []
        bg_off = bg_p - 0x08000000
        if bg_off + bg_c * 12 > len(self.rom):
            return []
        signs: List[Dict[str, int]] = []
        for i in range(bg_c):
            bx, by, _elev, kind, _val = struct.unpack_from("<HHBBxxI", self.rom, bg_off + i * 12)
            if kind in (0, 1, 2, 3, 4):
                if (px + dx_min) <= bx <= (px + dx_max) and (py + dy_min) <= by <= (py + dy_max):
                    signs.append({"x": bx, "y": by})
        return signs
