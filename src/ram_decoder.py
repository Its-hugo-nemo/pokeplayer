"""Fair-play Gen 3 LeafGreen (BPGE Rev 1) RAM state decoder.

Strictly enforces two architectural invariants:
1. Fair-play enemy boundary: never exposes unrevealed enemy bench species/levels/moves,
   enemy raw HP/stats/IVs/EVs, or unprocced abilities/items.
2. Fog-of-war 15x10 viewport boundary: never reads or exposes tiles, warps, signs,
   or objects outside the player's live 240x160 GBA screen ([x-7..x+7] x [y-4..y+5]).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .charset import decode_gen3_string
from .config import V2Config
from .emulator import EmulatorBus
from .rom_ref import (
    FIELD_MOVES,
    GROWTH_MEDIUM_FAST,
    NATURE_NAMES,
    RomSpeciesRef,
    level_from_exp,
    exp_for_level,
)
from .symbols import (
    BADGE_NAMES,
    FLAG_BADGE01_GET,
    FLAG_SYS_B_DASH,
    FLAG_SYS_POKEDEX_GET,
    FLAG_SYS_SAFARI_MODE,
    FLAG_SYS_USE_FLASH,
    FLAG_SYS_USE_STRENGTH,
    FLY_TOWN_FLAGS,
    SB1_FLAGS,
    SB1_FLAGS_LEN,
    SB1_MAP_GROUP,
    SB1_MAP_NUM,
    SB1_MONEY,
    SB1_POS_X,
    SB1_POS_Y,
    SB1_RIVAL_NAME,
    SB1_VARS,
    SB1_VARS_LEN,
    SB2_ENCRYPTION_KEY,
    SB2_PLAYER_NAME,
    SymbolRegistry,
)

SUBSTRUCT_ORDERS = (
    "GAEM", "GAME", "GEAM", "GEMA", "GMAE", "GMEA",
    "AGEM", "AGME", "AEGM", "AEMG", "AMGE", "AMEG",
    "EGAM", "EGMA", "EAGM", "EAMG", "EMGA", "EMAG",
    "MGAE", "MGEA", "MAGE", "MAEG", "MEGA", "MEAG",
)

FACING_MAP: Dict[int, str] = {1: "DOWN", 2: "UP", 3: "LEFT", 4: "RIGHT"}
LEDGE_BEHAVIORS: Dict[int, str] = {0x38: "RIGHT", 0x39: "LEFT", 0x3A: "UP", 0x3B: "DOWN"}
SPIN_BEHAVIORS: Dict[int, str] = {0x40: "RIGHT", 0x41: "LEFT", 0x42: "UP", 0x43: "DOWN"}
WATER_BEHAVIORS = frozenset({0x10, 0x11, 0x12, 0x13, 0x14, 0x15})
TALL_GRASS_BEHAVIORS = frozenset({0x02, 0xD1})
HOLE_BEHAVIORS = frozenset({0x66, 0x67})
WARP_TILE_BEHAVIORS = frozenset({0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F})

# Known FRLG ObjectEvent graphicsId classifications
GFX_KIND_MAP: Dict[int, str] = {
    92: "item_ball",
    95: "cut_tree",
    96: "rock",
    97: "boulder",
    98: "fossil",
    102: "snorlax",
}


def decode_status_code(status: int) -> str:
    if status == 0:
        return "OK"
    if status & 0x07:
        return "SLP"
    if status & 0x08:
        return "PSN"
    if status & 0x10:
        return "BRN"
    if status & 0x20:
        return "FRZ"
    if status & 0x40:
        return "PAR"
    if status & 0x80:
        return "TOX"
    return "STS"


def decode_volatiles(status2: int) -> List[str]:
    """Decode screen-visible Gen 3 BattlePokemon.status2 flags."""
    out: List[str] = []
    if status2 & 0x00000007:
        out.append("CONFUSED")
    if status2 & 0x0000E000:
        out.append("BOUND")
    if status2 & 0x000F0000:
        out.append("INFATUATED")
    if status2 & 0x00400000:
        out.append("RECHARGE")
    if status2 & 0x01000000:
        out.append("SUBSTITUTE")
    if status2 & 0x04000000:
        out.append("TRAPPED")
    if status2 & 0x10000000:
        out.append("CURSED")
    return out


def decode_side_screens(side_bits: int) -> List[str]:
    screens: List[str] = []
    if side_bits & 0x0001:
        screens.append("REFLECT")
    if side_bits & 0x0002:
        screens.append("LIGHT_SCREEN")
    if side_bits & 0x0010:
        screens.append("SPIKES")
    if side_bits & 0x0020:
        screens.append("SAFEGUARD")
    if side_bits & 0x0100:
        screens.append("MIST")
    return screens


def decode_weather(weather_bits: int) -> str:
    if weather_bits & 0x0007:
        return "RAIN"
    if weather_bits & 0x0018:
        return "SANDSTORM"
    if weather_bits & 0x0060:
        return "SUN"
    if weather_bits & 0x0080:
        return "HAIL"
    return "CLEAR"


from .contracts import (
    BagPocketItem,
    BagState,
    BoxPokemon,
    GameState,
    GameStateV2,
    LiveBattleState,
    LiveOwnBattler,
    OwnPokemon,
    ProgressionState,
    ViewportTile,
    VisibleEnemyBattler,
    VisibleEnemyTeamHUD,
    VisibleObject,
)


def _decrypt_substructs(raw: bytes, pid: int, otid: int) -> Tuple[bytes, str]:
    key = pid ^ otid
    order = SUBSTRUCT_ORDERS[pid % 24]
    dec = bytearray(48)
    for i in range(12):
        word = struct.unpack_from("<I", raw, 32 + i * 4)[0] ^ key
        struct.pack_into("<I", dec, i * 4, word)
    return bytes(dec), order


def decode_own_party_pokemon(raw: bytes, slot: int, rom_ref: RomSpeciesRef) -> Optional[OwnPokemon]:
    """Decode full player-visible 100-byte Gen 3 Party Pokemon struct."""
    if len(raw) < 100:
        return None
    pid, otid = struct.unpack_from("<II", raw, 0)
    if pid == 0 and otid == 0:
        return None

    nickname = decode_gen3_string(raw[8:18])
    dec, order = _decrypt_substructs(raw, pid, otid)
    g_idx = order.index("G") * 12
    a_idx = order.index("A") * 12
    m_idx = order.index("M") * 12

    species_id, held_item_id, exp, pp_bonuses = struct.unpack_from("<HHIB", dec, g_idx)
    if species_id == 0 or species_id > 411:
        return None

    m1, m2, m3, m4 = struct.unpack_from("<HHHH", dec, a_idx)
    pp1, pp2, pp3, pp4 = struct.unpack_from("<BBBB", dec, a_idx + 8)
    iv_egg_ab = struct.unpack_from("<I", dec, m_idx + 4)[0]
    is_egg = bool((iv_egg_ab >> 30) & 1)
    ab_bit = (iv_egg_ab >> 31) & 1

    status = struct.unpack_from("<I", raw, 80)[0]
    level = raw[84]
    hp, max_hp, atk, defn, spe, spa, spd = struct.unpack_from("<HHHHHHH", raw, 86)
    if level == 0 or level > 100 or max_hp == 0 or max_hp > 999 or hp > max_hp:
        return None

    sp_info = rom_ref.species.get(species_id)
    growth_rate = sp_info.growth_rate if sp_info else GROWTH_MEDIUM_FAST
    ability_id = 0
    if sp_info is not None:
        ability_id = sp_info.ability2 if (ab_bit and sp_info.ability2) else sp_info.ability1

    exp_to_next = 0 if level >= 100 else max(0, exp_for_level(growth_rate, level + 1) - exp)
    move_ids = [m1, m2, m3, m4]
    moves = [rom_ref.move_name(mid) for mid in move_ids]
    max_pp: List[int] = []
    for idx, mid in enumerate(move_ids):
        base = rom_ref.move_base_pp(mid)
        ups = (pp_bonuses >> (2 * idx)) & 0x03
        max_pp.append((base * (5 + ups)) // 5 if base > 0 else 0)

    sp_name = rom_ref.species_name(species_id)
    return OwnPokemon(
        slot=slot,
        species_id=species_id,
        species=sp_name,
        nickname=nickname or sp_name,
        level=level,
        hp=hp,
        max_hp=max_hp,
        atk=atk,
        defn=defn,
        spe=spe,
        spa=spa,
        spd=spd,
        status=status,
        status_code=decode_status_code(status),
        moves=moves,
        move_ids=move_ids,
        pp=[pp1, pp2, pp3, pp4],
        max_pp=max_pp,
        exp=exp,
        exp_to_next=exp_to_next,
        held_item_id=held_item_id,
        held_item=rom_ref.item_name(held_item_id),
        nature=NATURE_NAMES[pid % 25],
        ability_id=ability_id,
        is_egg=is_egg,
        otid=otid,
        pid=pid,
    )


def decode_box_pokemon(raw: bytes, box: int, slot: int, rom_ref: RomSpeciesRef) -> Optional[BoxPokemon]:
    """Decode full 80-byte Gen 3 BoxPokemon struct with exact growth-rate level."""
    if len(raw) < 80:
        return None
    pid, otid = struct.unpack_from("<II", raw, 0)
    if pid == 0 and otid == 0:
        return None
    nickname = decode_gen3_string(raw[8:18])
    dec, order = _decrypt_substructs(raw, pid, otid)
    g_idx = order.index("G") * 12
    a_idx = order.index("A") * 12
    m_idx = order.index("M") * 12

    species_id, held_item_id, exp = struct.unpack_from("<HHI", dec, g_idx)
    if species_id == 0 or species_id > 411:
        return None
    move_ids = list(struct.unpack_from("<HHHH", dec, a_idx))
    iv_egg_ab = struct.unpack_from("<I", dec, m_idx + 4)[0]
    is_egg = bool((iv_egg_ab >> 30) & 1)

    sp_info = rom_ref.species.get(species_id)
    growth_rate = sp_info.growth_rate if sp_info else GROWTH_MEDIUM_FAST
    level = level_from_exp(growth_rate, exp)
    sp_name = rom_ref.species_name(species_id)
    return BoxPokemon(
        box=box,
        slot=slot,
        species_id=species_id,
        species=sp_name,
        nickname=nickname or sp_name,
        level=level,
        exp=exp,
        moves=[rom_ref.move_name(mid) for mid in move_ids],
        move_ids=move_ids,
        held_item_id=held_item_id,
        held_item=rom_ref.item_name(held_item_id),
        nature=NATURE_NAMES[pid % 25],
        is_egg=is_egg,
        otid=otid,
        pid=pid,
    )


def _decode_enemy_visible_slot(raw: bytes) -> Optional[Tuple[int, int, int, int, int]]:
    """Internal helper reading ONLY (species_id, level, hp, max_hp, status) to compute HUD icons / HP%."""
    if len(raw) < 100:
        return None
    pid, otid = struct.unpack_from("<II", raw, 0)
    if pid == 0 and otid == 0:
        return None
    dec, order = _decrypt_substructs(raw, pid, otid)
    g_idx = order.index("G") * 12
    species_id = struct.unpack_from("<H", dec, g_idx)[0]
    if species_id == 0 or species_id > 411:
        return None
    status = struct.unpack_from("<I", raw, 80)[0]
    level = raw[84]
    hp, max_hp = struct.unpack_from("<HH", raw, 86)
    if level == 0 or level > 100 or max_hp == 0 or max_hp > 999 or hp > max_hp:
        return None
    return species_id, level, hp, max_hp, status


def _decode_battle_mon_struct(raw: bytes) -> Dict[str, Any]:
    """Decode one 88-byte Gen 3 struct BattlePokemon (gBattleMons[i])."""
    species_id, atk, defn, spe, spa, spd = struct.unpack_from("<HHHHHH", raw, 0x00)
    # +0x18: statStages[8] (HP, ATK, DEF, SPE, SPA, SPD, ACC, EVA), neutral = 6
    stages_raw = raw[0x18:0x20]
    stage_names = ("hp", "atk", "def", "spe", "spa", "spd", "acc", "eva")
    stat_stages = {stage_names[i]: int(stages_raw[i]) - 6 for i in range(1, 8)}
    ability_id = raw[0x20]
    type1 = raw[0x21]
    type2 = raw[0x22]
    hp = struct.unpack_from("<H", raw, 0x28)[0]
    level = raw[0x2A]
    max_hp = struct.unpack_from("<H", raw, 0x2C)[0]
    held_item_id = struct.unpack_from("<H", raw, 0x2E)[0]
    status1 = struct.unpack_from("<I", raw, 0x4C)[0]
    status2 = struct.unpack_from("<I", raw, 0x50)[0]
    return {
        "species_id": species_id,
        "atk": atk,
        "defn": defn,
        "spe": spe,
        "spa": spa,
        "spd": spd,
        "stat_stages": stat_stages,
        "ability_id": ability_id,
        "type1": type1,
        "type2": type2,
        "hp": hp,
        "max_hp": max_hp,
        "level": level,
        "held_item_id": held_item_id,
        "status1": status1,
        "status2": status2,
    }


def _decode_disable_struct(raw: bytes) -> Dict[str, int]:
    """Decode one 28-byte Gen 3 struct DisableStruct (gDisableStructs[i])."""
    if len(raw) < 28:
        return {"disabled_move_id": 0, "encored_move_id": 0, "protect_uses": 0, "taunt_turns": 0}
    disabled_move = struct.unpack_from("<H", raw, 0x04)[0]
    encored_move = struct.unpack_from("<H", raw, 0x06)[0]
    protect_uses = raw[0x08]
    taunt_turns = raw[0x10] & 0x0F
    return {
        "disabled_move_id": disabled_move,
        "encored_move_id": encored_move,
        "protect_uses": protect_uses,
        "taunt_turns": taunt_turns,
    }


def reconcile_active_party_slot(
    party: List[Any],
    reported_slot: int,
    battler_species_id: int,
    battler_hp: int,
    battler_level: int = 0,
) -> int:
    """Relocate a gBattlerPartyIndexes slot to the party entry the battler really is.

    FRLG reorders gPlayerParty (the fainted/active entry is swapped out) while
    gBattlerPartyIndexes keeps the old index for some frames. Read against the
    stale index, ``party[slot - 1]`` names the wrong mon: a fainted Rattata at
    slot 1 was read as the healthy Wartortle at slot 3, the V10 policy believed
    the active mon was alive, and every tick pressed B into a forced-switch
    menu that ignores B until the loop guard emitted ``stalled`` forever.

    gBattleMons[bi] still decodes the deployed mon's species/HP/level, so when
    the indexed party entry is a different species, relocate by species and use
    HP (then level) to disambiguate duplicates. Returns ``reported_slot`` when
    no better match exists.
    """
    n = len(party)
    if n == 0 or not (1 <= reported_slot <= n):
        return reported_slot
    if battler_species_id <= 0:
        return reported_slot
    cur = party[reported_slot - 1]
    if int(getattr(cur, "species_id", 0) or 0) == battler_species_id:
        return reported_slot
    matches = [p for p in party if int(getattr(p, "species_id", 0) or 0) == battler_species_id]
    if not matches:
        return reported_slot
    best_p = matches[0]
    best_score = -1
    for p in matches:
        hp_ok = int(getattr(p, "hp", -1)) == int(battler_hp)
        lvl_ok = battler_level <= 0 or int(getattr(p, "level", -1)) == int(battler_level)
        score = (2 if hp_ok else 0) + (1 if lvl_ok else 0)
        if score > best_score:
            best_score = score
            best_p = p
    return int(getattr(best_p, "slot", 0) or (party.index(best_p) + 1))


class FairPlayRAMDecoder:
    """Reads player-visible state from GBA RAM without peeking unseen maps or enemy benches."""

    def __init__(
        self,
        bus: EmulatorBus,
        rom_ref: RomSpeciesRef,
        symbols: Optional[SymbolRegistry] = None,
        config: Optional[V2Config] = None,
        behavior_lookup: Optional[Callable[[int, int, int], int]] = None,
    ) -> None:
        self.bus = bus
        self.rom_ref = rom_ref
        self.symbols = symbols or rom_ref.symbols
        self.config = config or V2Config()
        self._behavior_lookup = behavior_lookup or rom_ref.metatile_behavior

    def _in_ewram(self, ptr: int) -> bool:
        return 0x02000000 <= ptr < 0x02040000

    def read_state(self, read_all_pc_boxes: bool = False) -> GameStateV2:
        frame, _, _ = self.bus.status()
        s = self.symbols

        b1 = self.bus.read_multi([
            (s.addr("gSaveBlock1Ptr"), 4),           # 0
            (s.addr("gSaveBlock2Ptr"), 4),           # 1
            (s.addr("gBackupMapLayout"), 12),        # 2
            (s.addr("gMain") + 0x439, 1),            # 3 inBattle flag
            (s.addr("gMain") + 0x04, 4),             # 4 callback2
            (s.addr("sLockFieldControls"), 1),       # 5
            (s.addr("gPlayerPartyCount"), 1),        # 6
            (s.addr("gEnemyPartyCount"), 1),         # 7
            (s.addr("gBattleTypeFlags"), 4),         # 8
            (s.addr("gMapHeader"), 0x1C),            # 9
            (s.addr("gPlayerAvatar"), 0x20),         # 10
            (s.addr("gPlayerParty"), 600),           # 11
            (s.addr("gEnemyParty"), 600),            # 12 (strictly filtered to HUD counts + active visible bar)
            (s.addr("gDisplayedStringBattle"), 160), # 13
            (s.addr("gStringVar4"), 160),            # 14
            (s.addr("gObjectEvents"), 0x240),        # 15
            (s.addr("gBagPockets"), 40),             # 16: ALL 5 pockets x 8B
            (s.addr("gBagMenuState"), 20),           # 17: FRLG struct BagMenuState (pocket +5, scroll[3] +6, cursor[3] +12)
            (s.addr("sNamingScreen"), 4),            # 18
            (s.addr("sOakSpeechResources"), 4),      # 19
            (s.addr("gBattlerPartyIndexes"), 8),     # 20: 4 battlers u16[4]
            (s.addr("gBattlerControllerFuncs"), 4),  # 21
            (s.addr("gActionSelectionCursor"), 1),   # 22
            (s.addr("gMoveSelectionCursor"), 1),     # 23
            (s.addr("gPartyMenu"), 12),              # 24
            (s.addr("gPokemonStoragePtr"), 4),       # 25
            (s.addr("sStartMenuCursorPos"), 2),      # 26
            (s.addr("sStartMenuWindowId"), 1),       # 27
            (s.addr("sShopData"), 20),               # 28
            (s.addr("gBattleMons"), 4 * 88),         # 29
            (s.addr("gDisableStructs"), 4 * 28),     # 30
            (s.addr("gSideStatuses"), 4),            # 31 u16[2]
            (s.addr("gBattleWeather"), 2),           # 32 u16
            (s.addr("gNumSafariBalls"), 1),          # 33
            (s.addr("gSafariZoneStepCounter"), 2),   # 34
        ])

        sb1_ptr = struct.unpack("<I", b1[0])[0]
        sb2_ptr = struct.unpack("<I", b1[1])[0]
        vmap_w, vmap_h, vmap_ptr = struct.unpack("<iiI", b1[2])
        in_battle_flag = bool(b1[3][0] & 0x02)
        cb2_ptr = struct.unpack("<I", b1[4])[0] & ~1
        lock_field_raw = bool(b1[5][0])
        party_count = min(b1[6][0], 6)
        enemy_count = min(b1[7][0], 6)
        battle_type_flags = struct.unpack("<I", b1[8])[0]

        layout_ptr = struct.unpack_from("<I", b1[9], 0x00)[0]
        events_ptr = struct.unpack_from("<I", b1[9], 0x04)[0]
        map_sec_id = b1[9][0x14]
        map_type = b1[9][0x17]
        is_indoors = map_type in (4, 8, 9)

        avatar_flags = b1[10][0x00]
        is_surfing = bool(avatar_flags & 0x08)
        on_bike = bool(avatar_flags & 0x06)
        # Player facing lives in gObjectEvents[gPlayerAvatar.objectEventId].facingDirection
        # (PlayerAvatar+0x05 = objectEventId; ObjectEvent+0x18 = facingDirection nibble).
        # Reading PlayerAvatar+0x04 returned spriteId instead, producing a random
        # direction (and a stale DOWN fallback).
        facing_dir = "DOWN"
        try:
            oe_id = int(b1[10][0x05] & 0x3F)
            oe_off = oe_id * 0x24 + 0x18
            if 0 <= oe_off < len(b1[15]):
                facing_dir = FACING_MAP.get(b1[15][oe_off] & 0x0F, "DOWN")
        except Exception:
            pass

        naming_ptr = struct.unpack("<I", b1[18])[0]
        oak_speech_ptr = struct.unpack("<I", b1[19])[0]
        battle_ctrl_fn = struct.unpack("<I", b1[21])[0] & ~1
        action_cursor = b1[22][0]
        move_cursor = b1[23][0]
        # FRLG struct PartyMenu: exitCallback +0 (4), task +4 (4), bitfield
        # menuType:4/layout:2/chooseMonsBattleType:2 at +8, s8 slotId +9,
        # s8 slotId2 +10, u8 action +11 (PARTY_ACTION_*).
        pm_byte = b1[24][8]
        party_menu_type = pm_byte & 0x0F
        party_menu_layout = (pm_byte >> 4) & 0x03
        party_menu_slot = struct.unpack_from("<b", b1[24], 9)[0]
        party_menu_slot2 = struct.unpack_from("<b", b1[24], 10)[0]
        party_menu_action = b1[24][11]
        ps_ptr = struct.unpack("<I", b1[25])[0]
        start_menu_cursor = b1[26][0]
        start_menu_count = b1[26][1]
        start_menu_win = b1[27][0]

        in_party_menu_cb = cb2_ptr in s.party_menu_cb2s()
        in_bag_menu_cb = cb2_ptr in s.bag_menu_cb2s()
        in_summary_cb = cb2_ptr in s.summary_screen_cb2s()
        in_evolution_cb = cb2_ptr in s.evolution_cb2s()
        in_party_reorder_view = bool(in_battle_flag and in_party_menu_cb)

        battle_menu_ready = (
            cb2_ptr == s.addr("BattleMainCB2")
            and battle_ctrl_fn in (
                s.addrs("HandleInputChooseAction")
                | s.addrs("HandleInputChooseMove")
                | s.addrs("HandleInputChooseTarget")
            )
        )
        field_locked = (not battle_menu_ready) if in_battle_flag else lock_field_raw

        in_game = self._in_ewram(sb1_ptr) and self._in_ewram(sb2_ptr)
        x = y = map_group = map_num = 0
        progression = ProgressionState()
        bag = BagState()
        vmap_tiles = b""

        # Parse FRLG struct BagStruct gBagMenuState (include/item_menu.h):
        # +0 bagCallback(4) | +4 location u8 | +5 bagOpen u8 | +6 pocket u16 |
        # +8 itemsAbove u16[3] (scroll) | +14 cursorPos u16[3]. (Old code read +5 as
        # pocket -> got bagOpen (0/1), so selecting the Poke Balls pocket "failed".)
        bag_pos_raw = b1[17]
        if len(bag_pos_raw) >= 20:
            # gBagMenuState.pocket is 0-based with 5 values: 0 items, 1 key items,
            # 2 poke balls, 3 TM case, 4 berry pouch.  Clamping to 2 made pockets
            # 3/4 (TM Case open check, Berry Pouch) unobservable.
            bag.active_pocket = min(4, struct.unpack_from("<H", bag_pos_raw, 6)[0])
            scroll3 = list(struct.unpack_from("<3H", bag_pos_raw, 8))
            cursor3 = list(struct.unpack_from("<3H", bag_pos_raw, 14))
            bag.scroll_pos = scroll3 + [0, 0]
            bag.cursor_pos = cursor3 + [0, 0]
        try:
            tm_dyn = self.bus.read_bytes(s.addr("sTMCaseDynamicResources"), 4)
            bag.tm_case_open = struct.unpack("<I", tm_dyn)[0] != 0
            tm_raw = self.bus.read_bytes(s.addr("sTMCaseStaticResources"), 12)
            bag.tm_case_cursor, bag.tm_case_scroll = struct.unpack_from("<HH", tm_raw, 8)
        except Exception:
            pass

        if in_game:
            regions2: List[Tuple[int, int]] = [
                (sb1_ptr + SB1_POS_X, 6),           # 0: x, y, mapGroup, mapNum
                (sb1_ptr + SB1_MONEY, 4),           # 1: encrypted money
                (sb1_ptr + SB1_FLAGS, SB1_FLAGS_LEN),  # 2: ALL 288B flags
                (sb1_ptr + SB1_VARS, SB1_VARS_LEN),    # 3: ALL 512B vars (0x4000..0x40FF)
                (sb2_ptr + SB2_ENCRYPTION_KEY, 4),  # 4: encryption key
                (sb2_ptr + SB2_PLAYER_NAME, 8),     # 5: player name
                (sb1_ptr + SB1_RIVAL_NAME, 8),      # 6: rival name
            ]

            valid_vmap = (
                self._in_ewram(vmap_ptr)
                and 14 <= vmap_w <= 220
                and 14 <= vmap_h <= 220
                and (vmap_w * vmap_h * 2) <= 45000
            )
            vmap_idx = -1
            if valid_vmap:
                vmap_idx = len(regions2)
                regions2.append((vmap_ptr, vmap_w * vmap_h * 2))

            # All 5 bag pockets: 0=items, 1=key_items, 2=poke_balls, 3=tm_case, 4=berry_pouch
            pocket_indices: List[int] = [-1] * 5
            for p_i in range(5):
                p_ptr, p_cap = struct.unpack_from("<IH", b1[16], p_i * 8)
                if self._in_ewram(p_ptr) and 1 <= p_cap <= 80:
                    pocket_indices[p_i] = len(regions2)
                    regions2.append((p_ptr, p_cap * 4))

            b2 = self.bus.read_multi(regions2)
            x, y, map_group, map_num = struct.unpack("<hhBB", b2[0])
            raw_money = struct.unpack("<I", b2[1])[0]
            flags_raw = b2[2]
            vars_raw = b2[3]
            enc_key = struct.unpack("<I", b2[4])[0]
            money = raw_money ^ enc_key
            if money > 999999:
                money = 0

            vars_u16 = list(struct.unpack(f"<{len(vars_raw) // 2}H", vars_raw))
            progression = ProgressionState(
                money=money,
                player_name=decode_gen3_string(b2[5]),
                rival_name=decode_gen3_string(b2[6]),
                flags_raw=flags_raw,
                vars_u16=vars_u16,
            )
            progression.badges = [
                BADGE_NAMES[i] for i in range(8) if progression.flag(FLAG_BADGE01_GET + i)
            ]
            progression.has_pokedex = progression.flag(FLAG_SYS_POKEDEX_GET)
            progression.has_running_shoes = progression.flag(FLAG_SYS_B_DASH)
            progression.flash_active = progression.flag(FLAG_SYS_USE_FLASH)
            progression.strength_active = progression.flag(FLAG_SYS_USE_STRENGTH)
            progression.safari_mode = progression.flag(FLAG_SYS_SAFARI_MODE)
            progression.fly_towns_unlocked = [
                town for town, fid in FLY_TOWN_FLAGS if progression.flag(fid)
            ]

            if vmap_idx != -1:
                vmap_tiles = b2[vmap_idx]

            low_key = enc_key & 0xFFFF
            pocket_attrs = ("items", "key_items", "poke_balls", "tm_case", "berry_pouch")
            for p_i, attr in enumerate(pocket_attrs):
                r_idx = pocket_indices[p_i]
                if r_idx == -1:
                    continue
                raw_p = b2[r_idx]
                decoded_items: List[BagPocketItem] = []
                for slot_i in range(len(raw_p) // 4):
                    iid, raw_q = struct.unpack_from("<HH", raw_p, slot_i * 4)
                    if not (1 <= iid <= 376):
                        continue
                    qty = 1 if attr == "key_items" else (raw_q ^ low_key)
                    if 1 <= qty <= 999:
                        decoded_items.append(
                            BagPocketItem(item_id=iid, name=self.rom_ref.item_name(iid), qty=qty)
                        )
                setattr(bag, attr, decoded_items)

        # Detect Oak intro speech / uninitialized map
        in_oak_speech = self._in_ewram(oak_speech_ptr)
        if in_oak_speech or (map_group == 0 and map_num == 0) or not vmap_tiles:
            in_game = False
            in_battle_flag = False
            vmap_tiles = b""

        # Naming screen check
        naming_screen_type = "NONE"
        naming_ready = False
        naming_page = 1
        naming_cursor_x = 0
        naming_cursor_y = 0
        naming_text = ""
        naming_max_chars = 10
        naming_dest_buffer = 0
        if cb2_ptr == s.addr("CB2_NamingScreen") and self._in_ewram(naming_ptr):
            try:
                ns_meta = self.bus.read_bytes(naming_ptr + 0x1E2C, 8)
                tmpl_num = ns_meta[0]
                dest_buf = struct.unpack_from("<I", ns_meta, 4)[0]
                if dest_buf == sb2_ptr + SB2_PLAYER_NAME or tmpl_num == 0:
                    naming_screen_type = "PLAYER"
                    naming_max_chars = 7
                elif dest_buf == sb1_ptr + SB1_RIVAL_NAME or tmpl_num == 4:
                    naming_screen_type = "RIVAL"
                    naming_max_chars = 7
                else:
                    naming_screen_type = "POKEMON"
                    naming_max_chars = 10 if tmpl_num in (2, 3) else 8
                ns_state = self.bus.read_bytes(naming_ptr + 0x1E10, 1)[0]
                naming_ready = (ns_state == 2)  # STATE_HANDLE_INPUT; inputs live
                naming_page = self.bus.read_bytes(naming_ptr + 0x1E22, 1)[0]
                cursor_sprite = self.bus.read_bytes(naming_ptr + 0x1E23, 1)[0]
                naming_dest_buffer = dest_buf
                naming_text = decode_gen3_string(self.bus.read_bytes(naming_ptr + 0x1800, 16))
                if cursor_sprite <= 64:
                    sp = self.bus.read_bytes(s.addr("gSprites") + cursor_sprite * 0x44 + 0x2E, 4)
                    naming_cursor_x, naming_cursor_y = struct.unpack("<hh", sp)
            except Exception:
                naming_screen_type = "PLAYER" if not progression.player_name else "POKEMON"

        # Own party
        party: List[OwnPokemon] = []
        if in_game:
            for i in range(party_count):
                mon = decode_own_party_pokemon(b1[11][i * 100:(i + 1) * 100], i + 1, self.rom_ref)
                if mon is not None:
                    party.append(mon)

        # Dialogue (read early to classify MOVE_LEARN cleanly, avoiding stale battle text in menus)
        raw_battle_str = decode_gen3_string(b1[13])
        raw_overworld_str = decode_gen3_string(b1[14])

        # Exact UI screen classification
        if not in_game:
            if naming_screen_type != "NONE":
                ui_screen = "NAMING"
            elif in_oak_speech:
                ui_screen = "OAK_INTRO"
            else:
                ui_screen = "TITLE"
        elif naming_screen_type != "NONE":
            ui_screen = "NAMING"
        elif in_evolution_cb:
            ui_screen = "EVOLUTION"
        elif in_summary_cb:
            dl_check = (raw_battle_str + " " + raw_overworld_str).lower()
            if cb2_ptr == s.addr("CB2_ShowSummaryScreenToForgetMove") or in_battle_flag or any(
                k in dl_check for k in ("learn", "delete", "forget", "move")
            ):
                ui_screen = "MOVE_LEARN"
            else:
                ui_screen = "SUMMARY_SCREEN"
        elif in_party_menu_cb:
            ui_screen = "PARTY_MENU"
        elif in_bag_menu_cb:
            ui_screen = "BAG_MENU"
        elif cb2_ptr == s.addr("CB2_BuyMenu"):
            ui_screen = "BUY_MENU"
        elif cb2_ptr == s.addr("CB2_PokeStorage"):
            ui_screen = "PC_STORAGE"
        elif in_battle_flag:
            if "delete a move to make room for" in raw_battle_str.lower():
                # Mid-battle level-up move prompt (YES/NO): it renders inside the battle
                # message window, so it used to be classified BATTLE_TEXT and the tactician
                # pressed B forever. Own state so the learn FSM answers it deterministically.
                ui_screen = "MOVE_LEARN_PROMPT"
            elif cb2_ptr == s.addr("BattleMainCB2") and battle_ctrl_fn in (
                s.addrs("HandleInputChooseAction") | s.addrs("HandleChooseActionAfterDma3")
            ):
                # HandleChooseActionAfterDma3 is the action-menu callback while the menu window's
                # DMA3 text copy finishes (same screen as HandleInputChooseAction, "What will X do?"
                # already visible). Treating that frame as BATTLE_TEXT made the fast-path blind-press
                # A: with the cursor on BAG it opened the bag menu, which then flipped back to the
                # transient frame, looping press-A forever after a battle_catch returned to the menu.
                ui_screen = "BATTLE_ACTION"
            elif cb2_ptr == s.addr("BattleMainCB2") and battle_ctrl_fn in (
                s.addrs("HandleInputChooseMove") | s.addrs("HandleChooseMoveAfterDma3")
            ):
                ui_screen = "BATTLE_MOVE"
            elif cb2_ptr == s.addr("BattleMainCB2") and battle_ctrl_fn in s.addrs("HandleInputChooseTarget"):
                ui_screen = "BATTLE_TARGET"
            else:
                ui_screen = "BATTLE_TEXT"
        elif cb2_ptr in (s.addr("CB2_Overworld"), s.addr("CB2_OverworldBasic"), 0):
            ui_screen = "START_MENU" if (field_locked and start_menu_win != 0xFF) else "OVERWORLD"
        else:
            ui_screen = "OTHER_MENU"

        dialogue = ""
        if in_battle_flag and ui_screen not in ("PARTY_MENU", "BAG_MENU", "MOVE_LEARN"):
            dialogue = raw_battle_str
        if not dialogue and (not in_game or field_locked or in_battle_flag or ui_screen in ("PARTY_MENU", "BAG_MENU", "MOVE_LEARN")):
            if len(raw_overworld_str) >= 3 and sum(c.isalnum() for c in raw_overworld_str) >= 3:
                dialogue = raw_overworld_str

        # Live Battle State (strict fair-play filtering!)
        battle_state: Optional[LiveBattleState] = None
        if in_game and in_battle_flag:
            is_double = bool(battle_type_flags & 0x01)
            is_trainer = bool(battle_type_flags & 0x08)
            is_safari = bool(battle_type_flags & 0x80)
            if is_safari:
                btype = "SAFARI"
            elif is_double and is_trainer:
                btype = "DOUBLE_TRAINER"
            elif is_double:
                btype = "DOUBLE_WILD"
            elif is_trainer:
                btype = "TRAINER"
            else:
                btype = "WILD"

            b_party_idxs = struct.unpack("<4H", b1[20])
            own_indices = [0, 2] if is_double else [0]
            enemy_indices = [1, 3] if is_double else [1]

            active_own_slots: List[int] = []
            own_battlers: List[LiveOwnBattler] = []
            for bi in own_indices:
                # V15: ALWAYS report the true original party slot (gBattlerPartyIndexes),
                # even while the in-battle party menu is open. Forcing pslot=1 in
                # "reorder view" made active_own_slots claim slot1 while the deployed mon
                # was slot2; switching back to slot1 then navigated to the active mon in the
                # reordered menu ("A is already in battle!") and looped. The menu's visual
                # order is now derived by BattleInputFSM._battle_display_order from the true
                # active slot.
                raw_idx = b_party_idxs[bi]
                raw_slot = (raw_idx + 1) if raw_idx < max(1, len(party)) else 1
                bm = _decode_battle_mon_struct(b1[29][bi * 88:(bi + 1) * 88])
                pslot = reconcile_active_party_slot(
                    party, raw_slot, bm["species_id"], bm["hp"], bm["level"]
                )
                active_own_slots.append(pslot)
                ds = _decode_disable_struct(b1[30][bi * 28:(bi + 1) * 28])
                if bm["species_id"] > 0:
                    own_battlers.append(
                        LiveOwnBattler(
                            battler_idx=bi,
                            party_slot=pslot,
                            species_id=bm["species_id"],
                            species=self.rom_ref.species_name(bm["species_id"]),
                            level=bm["level"],
                            hp=bm["hp"],
                            max_hp=bm["max_hp"],
                            atk=bm["atk"],
                            defn=bm["defn"],
                            spe=bm["spe"],
                            spa=bm["spa"],
                            spd=bm["spd"],
                            type1=bm["type1"],
                            type2=bm["type2"],
                            ability_id=bm["ability_id"],
                            held_item_id=bm["held_item_id"],
                            stat_stages=bm["stat_stages"],
                            volatiles=decode_volatiles(bm["status2"]),
                            disabled_move_id=ds["disabled_move_id"],
                            encored_move_id=ds["encored_move_id"],
                            taunt_turns=ds["taunt_turns"],
                            protect_uses=ds["protect_uses"],
                        )
                    )

            # Fair-Play Enemy HUD Ball Counts ONLY (zero bench species/levels/moves!)
            hud = VisibleEnemyTeamHUD()
            enemy_slots_basic: Dict[int, Tuple[int, int, int, int, int]] = {}
            scan_limit = enemy_count if enemy_count > 0 else 6
            for ei in range(scan_limit):
                parsed = _decode_enemy_visible_slot(b1[12][ei * 100:(ei + 1) * 100])
                if parsed is None:
                    continue
                enemy_slots_basic[ei] = parsed
                hud.total_balls += 1
                _, _, ehp, _, est = parsed
                if ehp <= 0:
                    hud.fainted_balls += 1
                elif est != 0:
                    hud.status_balls += 1
                else:
                    hud.healthy_balls += 1

            # Active visible enemies ONLY (species, level, visible HP%, visible status, visible stage shifts & volatiles)
            visible_enemies: List[VisibleEnemyBattler] = []
            for bi in enemy_indices:
                bm = _decode_battle_mon_struct(b1[29][bi * 88:(bi + 1) * 88])
                sp_id = bm["species_id"]
                e_lv = bm["level"]
                e_hp = bm["hp"]
                e_mhp = bm["max_hp"]
                e_st = bm["status1"]
                # The enemy party record is written BEFORE the battle intro, while gBattleMons
                # keeps the PREVIOUS battle's battler until InitBattleMon runs (gMain.inBattle is
                # already set): for those ~15 intro frames the stale copy had species set and
                # hp 0, so the enemy decoded as fainted ("0% HP" / "defeated") right as a wild
                # battle started and the tactician planned as if the battle were over.
                # Prefer the live party record for species/level/HP/status; keep the gBattleMons
                # copy only when it looks like a genuine Transform (same level and exact HP,
                # different species) or when no party record decodes.
                basic = enemy_slots_basic.get(b_party_idxs[bi] if bi < len(b_party_idxs) else 0)
                if basic is None and bi == 1:
                    basic = next(iter(enemy_slots_basic.values()), None)
                if basic is not None:
                    transformed = (
                        sp_id != 0 and sp_id != basic[0]
                        and e_lv == basic[1] and e_hp == basic[2] and e_mhp == basic[3]
                    )
                    if not transformed:
                        sp_id, e_lv, e_hp, e_mhp, e_st = basic
                elif sp_id == 0 or e_mhp <= 0 or e_hp <= 0:
                    # No readable party record and an empty/fainted-looking battle copy: this is
                    # either a 1-frame slot rewrite during the intro or an unused battler slot.
                    continue
                if sp_id > 0:
                    hp_pct = int(round((e_hp / e_mhp) * 100)) if e_mhp > 0 else 0
                    # Only expose non-zero stat stage deltas (visibly animated on screen)
                    vis_stages = {k: v for k, v in bm["stat_stages"].items() if v != 0}
                    visible_enemies.append(
                        VisibleEnemyBattler(
                            battler_idx=bi,
                            species_id=sp_id,
                            species=self.rom_ref.species_name(sp_id),
                            level=e_lv,
                            hp_pct=max(0, min(100, hp_pct)),
                            status_code=decode_status_code(e_st),
                            visible_stat_stages=vis_stages,
                            visible_volatiles=decode_volatiles(bm["status2"]),
                        )
                    )

            own_side_bits, enemy_side_bits = struct.unpack("<HH", b1[31])
            weather_bits = struct.unpack("<H", b1[32])[0]
            battle_state = LiveBattleState(
                battle_type=btype,
                is_double=is_double,
                active_own_slots=active_own_slots,
                own_battlers=own_battlers,
                visible_enemies=visible_enemies,
                enemy_hud=hud,
                own_side_screens=decode_side_screens(own_side_bits),
                enemy_side_screens=decode_side_screens(enemy_side_bits),
                weather=decode_weather(weather_bits),
                safari_balls=b1[33][0],
                safari_steps=struct.unpack("<H", b1[34])[0],
                action_cursor=action_cursor,
                move_cursor=move_cursor,
            )

        # Shop items (when BUY_MENU open)
        shop_items: List[Tuple[int, str]] = []
        if ui_screen == "BUY_MENU":
            item_list_ptr = struct.unpack_from("<I", b1[28], 4)[0]
            item_count = struct.unpack_from("<H", b1[28], 16)[0]
            if 1 <= item_count <= 40 and (self._in_ewram(item_list_ptr) or 0x08000000 <= item_list_ptr < 0x0A000000):
                try:
                    raw_shop = self.bus.read_bytes(item_list_ptr, item_count * 2)
                    for i in range(item_count):
                        iid = struct.unpack_from("<H", raw_shop, i * 2)[0]
                        if 1 <= iid <= 376:
                            shop_items.append((iid, self.rom_ref.item_name(iid)))
                except Exception:
                    pass

        map_name = self.rom_ref.exact_map_name(map_group, map_num, map_sec_id) if in_game else "Title / Intro"
        map_w = map_h = pri_attr_off = sec_attr_off = 0
        viewport_tiles: List[ViewportTile] = []
        visible_objects: List[VisibleObject] = []
        visible_warps: List[Tuple[int, int]] = []
        visible_signs: List[Tuple[int, int]] = []
        visible_border_dirs: List[str] = []

        # Strict 15x10 Fog-of-War Viewport Extraction
        if in_game and not in_battle_flag:
            map_w, map_h, pri_attr_off, sec_attr_off = self.rom_ref.read_layout_tileset_attrs(layout_ptr)
            if (map_w == 0 or map_h == 0) and vmap_w > 14 and vmap_h > 14:
                map_w = vmap_w - 14
                map_h = vmap_h - 14

            dx0, dx1 = self.config.viewport_dx_min, self.config.viewport_dx_max
            dy0, dy1 = self.config.viewport_dy_min, self.config.viewport_dy_max

            vis_warps_raw = self.rom_ref.read_visible_map_warps(events_ptr, x, y, dx0, dx1, dy0, dy1)
            visible_warps = [(w["x"], w["y"]) for w in vis_warps_raw]
            vis_warp_set = set(visible_warps)
            vis_warp_event_set = set(visible_warps)

            vis_signs_raw = self.rom_ref.read_visible_signs(events_ptr, x, y, dx0, dx1, dy0, dy1)
            visible_signs = [(sg["x"], sg["y"]) for sg in vis_signs_raw]

            # Decode ONLY tiles inside [x+dx0..x+dx1] x [y+dy0..y+dy1]
            if vmap_tiles and vmap_w > 0 and vmap_h > 0:
                border_seen: Set[str] = set()
                for ty in range(y + dy0, y + dy1 + 1):
                    for tx in range(x + dx0, x + dx1 + 1):
                        if map_w > 0 and map_h > 0 and not (0 <= tx < map_w and 0 <= ty < map_h):
                            continue
                        vx, vy = tx + 7, ty + 7
                        if not (0 <= vx < vmap_w and 0 <= vy < vmap_h):
                            continue
                        off = (vy * vmap_w + vx) * 2
                        if off + 2 > len(vmap_tiles):
                            continue
                        raw_t = struct.unpack_from("<H", vmap_tiles, off)[0]
                        metatile_id = raw_t & 0x03FF
                        collision = (raw_t >> 10) & 0x03
                        elevation = (raw_t >> 12) & 0x0F
                        beh = self._behavior_lookup(metatile_id, pri_attr_off, sec_attr_off)
                        walkable = collision == 0
                        is_warp_event = (tx, ty) in vis_warp_event_set
                        is_warp_t = is_warp_event or (beh in WARP_TILE_BEHAVIORS)
                        if is_warp_t and (tx, ty) not in vis_warp_set:
                            vis_warp_set.add((tx, ty))
                            visible_warps.append((tx, ty))

                        viewport_tiles.append(
                            ViewportTile(
                                x=tx,
                                y=ty,
                                walkable=walkable,
                                elevation=elevation,
                                behavior=beh,
                                ledge_dir=LEDGE_BEHAVIORS.get(beh),
                                is_water=beh in WATER_BEHAVIORS,
                                is_tall_grass=beh in TALL_GRASS_BEHAVIORS,
                                spin_dir=SPIN_BEHAVIORS.get(beh),
                                is_hole=beh in HOLE_BEHAVIORS,
                                is_warp_tile=is_warp_t,
                                is_warp_event=is_warp_event,
                            )
                        )
                        if walkable and not is_indoors and map_w > 0 and map_h > 0:
                            if ty == 0:
                                border_seen.add("NORTH")
                            if ty == map_h - 1:
                                border_seen.add("SOUTH")
                            if tx == 0:
                                border_seen.add("WEST")
                            if tx == map_w - 1:
                                border_seen.add("EAST")
                visible_border_dirs = sorted(border_seen)

            # Active ObjectEvents filtered strictly to the 15x10 viewport
            obj_raw = b1[15]
            for idx in range(1, 16):
                off = idx * 36
                flags0 = obj_raw[off]
                if not (flags0 & 0x01):
                    continue
                if obj_raw[off + 0x01] & 0x20:  # invisible flag
                    continue
                gfx_id = obj_raw[off + 0x05]
                trainer_type = obj_raw[off + 0x07]
                ox, oy = struct.unpack_from("<hh", obj_raw, off + 0x10)
                ox -= 7
                oy -= 7
                if not ((x + dx0) <= ox <= (x + dx1) and (y + dy0) <= oy <= (y + dy1)):
                    continue
                ofacing = FACING_MAP.get(obj_raw[off + 0x18] & 0x0F, "DOWN")
                # +0x19 is the rangeX/rangeY nibble byte; trainer sight range is
                # trainerRange_berryTreeId at +0x1D (struct ObjectEvent).
                sight_range = obj_raw[off + 0x1D] if trainer_type in (1, 3) else 0
                visible_objects.append(
                    VisibleObject(
                        object_id=idx,
                        x=ox,
                        y=oy,
                        facing=ofacing,
                        gfx_id=gfx_id,
                        kind=GFX_KIND_MAP.get(gfx_id, "npc"),
                        trainer_type=trainer_type,
                        sight_range=sight_range,
                    )
                )

        # All 14 PC Boxes (player's own PC storage — read in Center, PC_STORAGE, or when requested)
        pc_boxes: Dict[int, List[BoxPokemon]] = {}
        current_pc_box = 1
        should_read_pc = (
            in_game
            and self._in_ewram(ps_ptr)
            and (read_all_pc_boxes or ui_screen == "PC_STORAGE" or "pokemoncenter" in map_name.lower())
        )
        if should_read_pc:
            try:
                cur_b_raw = self.bus.read_bytes(ps_ptr, 4)
                current_pc_box = min(14, max(1, struct.unpack("<I", cur_b_raw)[0] + 1))
                all_boxes_raw = self.bus.read_bytes(ps_ptr + 4, 14 * 30 * 80)
                for b_idx in range(14):
                    box_mons: List[BoxPokemon] = []
                    b_base = b_idx * 30 * 80
                    for s_idx in range(30):
                        raw_m = all_boxes_raw[b_base + s_idx * 80:b_base + (s_idx + 1) * 80]
                        bmon = decode_box_pokemon(raw_m, b_idx + 1, s_idx + 1, self.rom_ref)
                        if bmon is not None:
                            box_mons.append(bmon)
                    if box_mons:
                        pc_boxes[b_idx + 1] = box_mons
            except Exception:
                pass

        return GameStateV2(
            frame=frame,
            in_game=in_game,
            ui_screen=ui_screen,
            cb2_ptr=cb2_ptr,
            field_locked=field_locked,
            map_group=map_group,
            map_num=map_num,
            map_name=map_name,
            is_indoors=is_indoors,
            map_w=map_w,
            map_h=map_h,
            x=x,
            y=y,
            facing=facing_dir,
            is_surfing=is_surfing,
            on_bike=on_bike,
            progression=progression,
            party=party,
            pc_boxes=pc_boxes,
            current_pc_box=current_pc_box,
            bag=bag,
            battle=battle_state,
            viewport_tiles=viewport_tiles,
            visible_objects=visible_objects,
            visible_warps=visible_warps,
            visible_signs=visible_signs,
            visible_border_dirs=visible_border_dirs,
            dialogue=dialogue,
            start_menu_cursor=start_menu_cursor,
            start_menu_count=start_menu_count,
            party_menu_slot=party_menu_slot,
            party_menu_type=party_menu_type,
            party_menu_layout=party_menu_layout,
            party_menu_action=party_menu_action,
            party_menu_slot2=party_menu_slot2,
            shop_items=shop_items,
            naming_screen_type=naming_screen_type,
            naming_ready=naming_ready,
            naming_page=naming_page,
            naming_cursor_x=naming_cursor_x,
            naming_cursor_y=naming_cursor_y,
            naming_text=naming_text,
            naming_max_chars=naming_max_chars,
            naming_dest_buffer=naming_dest_buffer,
            in_party_reorder_view=in_party_reorder_view,
        )
