"""Canonical shared dataclasses & Protocols for Pokemon LeafGreen AI V3.

Single source of truth eliminating cross-module contract drift between
ram_decoder, memory_v3, battle_advisor, engine_v3, semantic_atlas,
executor_v3, progression_dag, goal_stack, and web_server.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from .rom_ref import FIELD_MOVES


@runtime_checkable
class EmulatorBus(Protocol):
    """Abstract interface implemented by EmbeddedMGBAClient and test FakeEmulator."""

    @property
    def connected(self) -> bool: ...

    def status(self) -> Tuple[int, bool, int]: ...

    def read_bytes(self, addr: int, length: int) -> bytes: ...

    def read_multi(self, regions: List[Tuple[int, int]]) -> List[bytes]: ...

    def press_keys(self, keys: List[str], hold_frames: int = 8, release_frames: int = 8) -> None: ...

    def press_button(self, button: str, hold_frames: int = 8, release_frames: int = 8, run: bool = False) -> None: ...

    def clear_keys(self) -> None: ...

    def tick_frames(self, count: int = 1) -> int: ...

    def screenshot(self, output_path: str) -> bool: ...

    def save_state(self, output_path: str) -> bool: ...

    def load_state(self, input_path: str) -> bool: ...


@dataclass
class OwnPokemon:
    """Full player-visible summary data for one of the player's own party Pokemon."""

    slot: int
    species_id: int
    species: str
    nickname: str
    level: int
    hp: int
    max_hp: int
    atk: int
    defn: int
    spe: int
    spa: int
    spd: int
    status: int
    status_code: str
    moves: List[str]
    move_ids: List[int]
    pp: List[int]
    max_pp: List[int]
    exp: int = 0
    exp_to_next: int = 0
    held_item_id: int = 0
    held_item: str = "-"
    nature: str = "Hardy"
    ability_id: int = 0
    is_egg: bool = False
    otid: int = 0
    pid: int = 0

    @property
    def hp_pct(self) -> int:
        return int((self.hp / self.max_hp) * 100) if self.max_hp > 0 else 0

    @property
    def field_moves(self) -> List[str]:
        return [m for m in self.moves if m.strip().lower() in FIELD_MOVES]

    @property
    def all_pp_full(self) -> bool:
        return all(
            (p >= mp) for m, p, mp in zip(self.moves, self.pp, self.max_pp) if m != "-" and mp > 0
        )

    @property
    def total_usable_pp(self) -> int:
        return sum(p for m, p in zip(self.moves, self.pp) if m != "-")


@dataclass
class BoxPokemon:
    """Full player-visible data for a Pokemon stored in PC Boxes 1..14."""

    box: int
    slot: int
    species_id: int
    species: str
    nickname: str
    level: int
    exp: int
    moves: List[str]
    move_ids: List[int]
    held_item_id: int = 0
    held_item: str = "-"
    nature: str = "Hardy"
    is_egg: bool = False
    otid: int = 0
    pid: int = 0


@dataclass
class BagPocketItem:
    item_id: int
    name: str
    qty: int


@dataclass
class BagState:
    items: List[BagPocketItem] = field(default_factory=list)
    key_items: List[BagPocketItem] = field(default_factory=list)
    poke_balls: List[BagPocketItem] = field(default_factory=list)
    tm_case: List[BagPocketItem] = field(default_factory=list)
    berry_pouch: List[BagPocketItem] = field(default_factory=list)
    active_pocket: int = 0
    cursor_pos: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    scroll_pos: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    # FRLG TM Case (TMs + HMs) keeps its cursor in sTMCaseStaticResources, not
    # gBagPositionStruct, and is open while sTMCaseDynamicResources is non-NULL.
    tm_case_open: bool = False
    tm_case_cursor: int = 0
    tm_case_scroll: int = 0

    def pocket_list(self, pocket: str) -> List[BagPocketItem]:
        return getattr(self, pocket, [])

    def has_item(self, name_substr: str, pocket: Optional[str] = None) -> bool:
        q = name_substr.strip().lower()
        pockets = [self.pocket_list(pocket)] if pocket else [
            self.items, self.key_items, self.poke_balls, self.tm_case, self.berry_pouch
        ]
        return any(q in it.name.lower() and it.qty > 0 for p in pockets for it in p)

    def item_qty(self, item_id: int) -> int:
        for p in (self.items, self.key_items, self.poke_balls, self.tm_case, self.berry_pouch):
            for it in p:
                if it.item_id == item_id:
                    return it.qty
        return 0


@dataclass
class LiveOwnBattler:
    """Live in-battle stats, stat stages, volatiles, and move locks for the player's own active Pokemon."""

    battler_idx: int
    party_slot: int
    species_id: int
    species: str
    level: int
    hp: int
    max_hp: int
    atk: int
    defn: int
    spe: int
    spa: int
    spd: int
    type1: int
    type2: int
    ability_id: int
    held_item_id: int
    stat_stages: Dict[str, int] = field(default_factory=dict)
    volatiles: List[str] = field(default_factory=list)
    disabled_move_id: int = 0
    encored_move_id: int = 0
    taunt_turns: int = 0
    protect_uses: int = 0


@dataclass
class VisibleEnemyBattler:
    """Strictly fair-play active enemy info visible on screen (zero raw HP/stats/moves/IVs)."""

    battler_idx: int
    species_id: int
    species: str
    level: int
    hp_pct: int  # 0..100 visible HP bar percentage only
    status_code: str
    visible_stat_stages: Dict[str, int] = field(default_factory=dict)
    visible_volatiles: List[str] = field(default_factory=list)


@dataclass
class VisibleEnemyTeamHUD:
    """Visible Trainer Poke Ball HUD bar counts (zero bench species/level/move peeking)."""

    total_balls: int = 0
    healthy_balls: int = 0
    status_balls: int = 0
    fainted_balls: int = 0

    @property
    def alive_balls(self) -> int:
        return self.healthy_balls + self.status_balls


@dataclass
class LiveBattleState:
    battle_type: str  # WILD | TRAINER | SAFARI | DOUBLE_WILD | DOUBLE_TRAINER
    is_double: bool
    active_own_slots: List[int]
    own_battlers: List[LiveOwnBattler]
    visible_enemies: List[VisibleEnemyBattler]
    enemy_hud: VisibleEnemyTeamHUD
    own_side_screens: List[str] = field(default_factory=list)
    enemy_side_screens: List[str] = field(default_factory=list)
    weather: str = "CLEAR"
    safari_balls: int = 0
    safari_steps: int = 0
    action_cursor: int = 0
    move_cursor: int = 0
    target_cursor: int = 0


@dataclass(frozen=True)
class ViewportTile:
    """One tile inside the live 15x10 GBA viewport."""

    x: int
    y: int
    walkable: bool
    elevation: int
    behavior: int
    ledge_dir: Optional[str] = None
    is_water: bool = False
    is_tall_grass: bool = False
    spin_dir: Optional[str] = None
    is_hole: bool = False
    is_warp_tile: bool = False
    # True only when the tile carries a real map warp event; warp-metatile
    # decoration tiles (side tiles of a door row) are is_warp_tile without this.
    is_warp_event: bool = False


@dataclass(frozen=True)
class VisibleObject:
    """One active ObjectEvent inside the live 15x10 GBA viewport."""

    object_id: int
    x: int
    y: int
    facing: str
    gfx_id: int
    kind: str  # npc | item_ball | cut_tree | rock | boulder | fossil | snorlax
    trainer_type: int = 0
    sight_range: int = 0


@dataclass
class ProgressionState:
    badges: List[str] = field(default_factory=list)
    has_pokedex: bool = False
    has_running_shoes: bool = False
    flash_active: bool = False
    strength_active: bool = False
    safari_mode: bool = False
    fly_towns_unlocked: List[str] = field(default_factory=list)
    money: int = 0
    player_name: str = ""
    rival_name: str = ""
    flags_raw: bytes = b""
    vars_u16: List[int] = field(default_factory=list)

    def flag(self, flag_id: int) -> bool:
        byte_idx = flag_id >> 3
        bit_idx = flag_id & 7
        if 0 <= byte_idx < len(self.flags_raw):
            return bool(self.flags_raw[byte_idx] & (1 << bit_idx))
        return False

    def var(self, var_id: int) -> int:
        idx = var_id - 0x4000
        if 0 <= idx < len(self.vars_u16):
            return self.vars_u16[idx]
        return 0


@dataclass
class GameStateV2:
    frame: int
    in_game: bool
    ui_screen: str
    cb2_ptr: int
    field_locked: bool
    map_group: int = 0
    map_num: int = 0
    map_name: str = "Title / Intro"
    is_indoors: bool = False
    map_w: int = 0
    map_h: int = 0
    x: int = 0
    y: int = 0
    facing: str = "DOWN"
    is_surfing: bool = False
    on_bike: bool = False
    progression: ProgressionState = field(default_factory=ProgressionState)
    party: List[OwnPokemon] = field(default_factory=list)
    pc_boxes: Dict[int, List[BoxPokemon]] = field(default_factory=dict)
    current_pc_box: int = 1
    bag: BagState = field(default_factory=BagState)
    battle: Optional[LiveBattleState] = None
    viewport_tiles: List[ViewportTile] = field(default_factory=list)
    visible_objects: List[VisibleObject] = field(default_factory=list)
    visible_warps: List[Tuple[int, int]] = field(default_factory=list)
    visible_signs: List[Tuple[int, int]] = field(default_factory=list)
    visible_border_dirs: List[str] = field(default_factory=list)
    dialogue: str = ""
    start_menu_cursor: int = 0
    start_menu_count: int = 0
    party_menu_slot: int = 0
    party_menu_type: int = 0
    # FRLG gPartyMenu decoded fields (pret/pokefirered include/party_menu.h):
    # layout 0=single (field), 1=double (battle), 2=multi; action 0=CHOOSE_MON
    # (optional switch), 1=SEND_OUT (forced replacement after faint).
    party_menu_layout: int = 0
    party_menu_action: int = 0
    party_menu_slot2: int = -1
    shop_items: List[Tuple[int, str]] = field(default_factory=list)
    naming_screen_type: str = "NONE"
    # Live NamingScreenData fields (pret/pokefirered src/naming_screen.c,
    # struct NamingScreenData): ready = STATE_HANDLE_INPUT (2); page is the
    # engine's currentPage (0=SYMBOLS, 1=UPPER, 2=LOWER); cursor is the cursor
    # sprite's data[0]/data[1] (sX/sY); text is the current textBuffer.
    naming_ready: bool = False
    naming_page: int = 1
    naming_cursor_x: int = 0
    naming_cursor_y: int = 0
    naming_text: str = ""
    naming_max_chars: int = 10
    naming_dest_buffer: int = 0
    in_party_reorder_view: bool = False

    @property
    def in_battle(self) -> bool:
        return self.battle is not None


GameState = GameStateV2


@dataclass
class ObservedEnemyMon:
    """Strictly fair-play observed enemy Pokemon record."""

    species: str
    level: int
    moves_observed: List[str] = field(default_factory=list)
    ability_observed: Optional[str] = None
    held_item_observed: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "species": self.species,
            "level": self.level,
            "moves_observed": list(self.moves_observed),
            "ability_observed": self.ability_observed,
            "held_item_observed": self.held_item_observed,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ObservedEnemyMon":
        return cls(
            species=str(d["species"]),
            level=int(d.get("level", 1)),
            moves_observed=list(d.get("moves_observed", [])),
            ability_observed=d.get("ability_observed"),
            held_item_observed=d.get("held_item_observed"),
        )


@dataclass
class TrainerIntel:
    """Fair-play persistent rematch memory for one Trainer."""

    trainer_key: str
    map_name: str
    trainer_name: str = ""
    total_balls_seen: int = 1
    observed_party: List[ObservedEnemyMon] = field(default_factory=list)
    trainer_items_used: List[str] = field(default_factory=list)
    attempts: int = 0
    losses: int = 0
    wins: int = 0
    last_loss_summary: str = ""
    last_outcome: str = ""
    last_seen_ts: float = field(default_factory=time.time)

    def find_mon(self, species: str) -> Optional[ObservedEnemyMon]:
        target = (species or "").strip().lower()
        if not target:
            return None
        for m in self.observed_party:
            if m.species.strip().lower() == target:
                return m
        return None

    def get_or_add_mon(self, species: str, level: int) -> ObservedEnemyMon:
        for m in self.observed_party:
            if m.species.lower() == species.lower() and abs(m.level - level) <= 1:
                m.level = max(m.level, level)
                return m
        mon = ObservedEnemyMon(species=species, level=level)
        self.observed_party.append(mon)
        return mon

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trainer_key": self.trainer_key,
            "map_name": self.map_name,
            "trainer_name": self.trainer_name,
            "total_balls_seen": self.total_balls_seen,
            "observed_party": [m.to_dict() for m in self.observed_party],
            "trainer_items_used": list(self.trainer_items_used),
            "attempts": self.attempts,
            "losses": self.losses,
            "wins": self.wins,
            "last_loss_summary": self.last_loss_summary,
            "last_outcome": self.last_outcome,
            "last_seen_ts": self.last_seen_ts,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainerIntel":
        raw_party = d.get("observed_party")
        if raw_party is None:
            raw_party = d.get("seen_mons", [])
        raw_items = d.get("trainer_items_used")
        if raw_items is None:
            raw_items = d.get("observed_heal_items", [])
        wins = int(d.get("wins", 0))
        losses = int(d.get("losses", 0))
        last_outcome = str(d.get("last_outcome", ""))
        if not last_outcome:
            if wins > 0 and losses == 0:
                last_outcome = "WIN"
            elif losses > 0:
                last_outcome = "LOSS"
        return cls(
            trainer_key=str(d["trainer_key"]),
            map_name=str(d.get("map_name", "")),
            trainer_name=str(d.get("trainer_name", "")),
            total_balls_seen=int(d.get("total_balls_seen", 1)),
            observed_party=[ObservedEnemyMon.from_dict(m) for m in raw_party],
            trainer_items_used=list(raw_items),
            attempts=int(d.get("attempts", 0)),
            losses=losses,
            wins=wins,
            last_loss_summary=str(d.get("last_loss_summary", "")),
            last_outcome=last_outcome,
            last_seen_ts=float(d.get("last_seen_ts", time.time())),
        )
