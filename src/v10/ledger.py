"""V10 RAM-derived completion ledger and goal predicates.

One typed fact store computed from live RAM (plus the static world pack).  The
LLM never writes to it.  Goals are predicates over this ledger, not prose.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .world import World

TRAINER_FLAGS_START = 0x500
FLAG_BADGE01_GET = 0x820
FLAG_SYS_GAME_CLEAR = 0x82C
POKEDEX_OWNED_OFFSET = 0x28  # gSaveBlock2 + 0x18 (struct Pokedex) + 0x10 (owned[52])
POKEDEX_SEEN_OFFSET = 0x5C   # gSaveBlock2 + 0x18 + 0x44 (seen[52])
DEX_FLAGS_BYTES = 52


def _flag(flags_raw: bytes, flag_id: int) -> bool:
    idx = flag_id >> 3
    if 0 <= idx < len(flags_raw):
        return bool(flags_raw[idx] & (1 << (flag_id & 7)))
    return False


def _dex_bits(raw: bytes, species_id: int) -> bool:
    flag_id = int(species_id) - 1
    if flag_id < 0:
        return False
    idx = flag_id >> 3
    return idx < len(raw) and bool(raw[idx] & (1 << (flag_id & 7)))


def is_shiny(pid: int, otid: int) -> bool:
    """Gen 3 shiny test: (pid_hi ^ pid_lo ^ otid_hi ^ otid_lo) < 8."""
    if not pid and not otid:
        return False
    return (((pid >> 16) ^ (pid & 0xFFFF) ^ (otid >> 16) ^ (otid & 0xFFFF)) & 0xFFFF) < 8


def even_party_state(levels: Iterable[int], spread: int = 2) -> Tuple[bool, int, int]:
    """(done, reference_level, weakest_level) for the even_party training goal.

    The strongest member is the carry and is excluded from the reference, so the
    starter's lead does not make the bench grind forever (merging everyone up to
    the carry was ~10^4 kills at 50% EXP).  The bench is even when the weakest
    member is within ``spread`` levels of the second-highest; a two-mon party
    compares against its highest so the single bench mon still trains.  Egg
    levels are the caller's job to exclude.
    """
    lv = sorted((int(x) for x in levels), reverse=True)
    if len(lv) < 2:
        return True, (lv[0] if lv else 0), (lv[0] if lv else 0)
    ref = lv[1] if len(lv) >= 3 else lv[0]
    return (ref - lv[-1] <= int(spread)), ref, lv[-1]


class V10MemoryReader:
    """Extra RAM reads the shared v8 decoder does not expose."""

    def __init__(self, bus: Any, symbols: Any) -> None:
        self.bus = bus
        self.symbols = symbols

    def read(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "dex_owned": set(),
            "dex_seen": set(),
            "enemy_pid": 0,
            "enemy_otid": 0,
            "enemy_shiny": False,
        }
        try:
            sb2_raw = self.bus.read_bytes(self.symbols.addr("gSaveBlock2Ptr"), 4)
            sb2 = struct.unpack("<I", sb2_raw)[0]
            if 0x02000000 <= sb2 < 0x02040000:
                raw = self.bus.read_bytes(sb2 + POKEDEX_OWNED_OFFSET, DEX_FLAGS_BYTES * 2)
                owned, seen = raw[:DEX_FLAGS_BYTES], raw[DEX_FLAGS_BYTES:]
                out["dex_owned"] = {sid for sid in range(1, 387) if _dex_bits(owned, sid)}
                out["dex_seen"] = {sid for sid in range(1, 387) if _dex_bits(seen, sid)}
        except Exception:
            pass
        try:
            raw = self.bus.read_bytes(self.symbols.addr("gEnemyParty"), 8)
            pid, otid = struct.unpack("<II", raw)
            out["enemy_pid"] = pid
            out["enemy_otid"] = otid
            out["enemy_shiny"] = is_shiny(pid, otid)
        except Exception:
            pass
        return out


@dataclass
class ProgressLedger:
    """Typed RAM-derived facts.  Persisted only the non-RAM counters."""

    step: int = 0
    map_name: str = ""
    pos: Tuple[int, int] = (0, 0)
    money: int = 0
    badges: List[str] = field(default_factory=list)
    has_pokedex: bool = False
    game_clear: bool = False
    party_species: List[int] = field(default_factory=list)
    party_levels: List[int] = field(default_factory=list)
    owned_species: Set[int] = field(default_factory=set)
    seen_species: Set[int] = field(default_factory=set)
    defeated_trainers: Set[int] = field(default_factory=set)
    visited_maps: Set[str] = field(default_factory=set)
    encounters: int = 0
    shiny_encounters: int = 0
    shiny_owned: List[int] = field(default_factory=list)
    enemy_pid: int = 0
    enemy_otid: int = 0
    enemy_shiny: bool = False
    last_wild_species: Optional[int] = None

    # ----- construction ---------------------------------------------------
    @classmethod
    def from_state(
        cls,
        state: GameStateV2,
        world: World,
        extra: Optional[Dict[str, Any]] = None,
        previous: Optional["ProgressLedger"] = None,
    ) -> "ProgressLedger":
        extra = extra or {}
        flags = state.progression.flags_raw or b""
        badges = list(state.progression.badges or [])
        defeated = {tid for tid in range(768) if _flag(flags, TRAINER_FLAGS_START + tid)}
        owned: Set[int] = set(extra.get("dex_owned") or set())
        seen: Set[int] = set(extra.get("dex_seen") or set())
        for p in state.party:
            if p.species_id:
                owned.add(int(p.species_id))
        for box in (state.pc_boxes or {}).values():
            for p in box:
                if p.species_id:
                    owned.add(int(p.species_id))
        shiny_owned = sorted({
            int(p.species_id) for p in state.party if is_shiny(int(p.pid), int(p.otid))
        } | {
            int(p.species_id)
            for box in (state.pc_boxes or {}).values()
            for p in box
            if is_shiny(int(p.pid), int(p.otid))
        })
        visited = set(previous.visited_maps) if previous else set()
        if state.map_name and state.in_game:
            visited.add(state.map_name)
        encounters = previous.encounters if previous else 0
        shiny_encounters = previous.shiny_encounters if previous else 0
        enemy_shiny = bool(extra.get("enemy_shiny"))
        if state.in_battle and state.battle is not None and state.battle.battle_type == "WILD":
            if previous is None or not previous.enemy_shiny:
                pass
        # Count a wild encounter once per battle entrance: the runner passes
        # encounter_started=True via extra when a new battle id appears.
        if extra.get("encounter_started"):
            encounters += 1
            if enemy_shiny:
                shiny_encounters += 1
        shiny_owned = sorted(set(shiny_owned) | (set(previous.shiny_owned) if previous else set()))
        return cls(
            step=0,
            map_name=state.map_name if state.in_game else "",
            pos=(int(state.x), int(state.y)),
            money=int(state.progression.money),
            badges=badges,
            has_pokedex=bool(state.progression.has_pokedex or _flag(flags, 0x829)),
            game_clear=_flag(flags, FLAG_SYS_GAME_CLEAR),
            party_species=[int(p.species_id) for p in state.party if not getattr(p, "is_egg", False)],
            party_levels=[int(p.level) for p in state.party if not getattr(p, "is_egg", False)],
            owned_species=owned,
            seen_species=seen | owned,
            defeated_trainers=defeated,
            visited_maps=visited,
            encounters=encounters,
            shiny_encounters=shiny_encounters,
            shiny_owned=shiny_owned,
            enemy_pid=int(extra.get("enemy_pid", 0) or 0),
            enemy_otid=int(extra.get("enemy_otid", 0) or 0),
            enemy_shiny=enemy_shiny,
            last_wild_species=previous.last_wild_species if previous else None,
        )

    # ----- persistence ----------------------------------------------------
    def persist_dict(self) -> Dict[str, Any]:
        return {
            "visited_maps": sorted(self.visited_maps),
            "encounters": self.encounters,
            "shiny_encounters": self.shiny_encounters,
            "shiny_owned": sorted(self.shiny_owned),
        }

    def restore_persist(self, d: Dict[str, Any]) -> None:
        self.visited_maps |= set(d.get("visited_maps") or [])
        self.encounters = max(self.encounters, int(d.get("encounters") or 0))
        self.shiny_encounters = max(self.shiny_encounters, int(d.get("shiny_encounters") or 0))
        self.shiny_owned = sorted(set(self.shiny_owned) | {int(x) for x in d.get("shiny_owned") or []})

    # ----- queries --------------------------------------------------------
    def trainer_defeated(self, trainer_id: int) -> bool:
        return int(trainer_id) in self.defeated_trainers

    def major_trainers_report(self, world: World) -> List[Dict[str, Any]]:
        """One row per major fight (champion's three starter ids collapse to one)."""
        rows: List[Dict[str, Any]] = []
        champion_ids = {int(t["trainer_id"]) for t in world.major_trainers if t.get("kind") == "champion"}
        seen_champ = False
        for t in world.major_trainers:
            kind = t.get("kind", "")
            if kind == "champion":
                if seen_champ:
                    continue
                seen_champ = True
                beaten = any(self.trainer_defeated(i) for i in champion_ids) or self.game_clear
            else:
                beaten = self.trainer_defeated(int(t["trainer_id"]))
            rows.append({
                "kind": kind, "order": int(t.get("order", 0)), "name": t.get("name", ""),
                "trainer_id": int(t["trainer_id"]), "map": t.get("map", ""),
                "beaten": beaten, "badge_flag": t.get("badge_flag"),
            })
        return rows

    def required_species(self, world: World) -> Set[int]:
        """Single-cart obtainable set: wild/gift/static closure + the chosen starter line."""
        required = set(world.obtainable_species)
        # Add the starter line(s) for any owned starter, else all three as candidates.
        starter_families = self._starter_families(world)
        owned_starters = [f for f in starter_families if f & self.owned_species]
        if owned_starters:
            for f in owned_starters:
                required |= f
        else:
            for f in starter_families:
                required |= f
        return required

    @staticmethod
    def _starter_families(world: World) -> List[Set[int]]:
        const_to_id = {v: k for k, v in world.species_constants.items()}
        families: List[Set[int]] = []
        for base_id in world.starter_species:
            fam: Set[int] = {int(base_id)}
            frontier = [const_to_id.get(int(base_id), "")]
            while frontier:
                c = frontier.pop()
                for d in world.evolutions.get(c, []):
                    did = world.species_constants.get(d)
                    if did and did not in fam:
                        fam.add(int(did))
                        if d not in frontier:
                            frontier.append(d)
            families.append(fam)
        return families

    def goals(self, world: World) -> Dict[str, Dict[str, Any]]:
        reports = self.major_trainers_report(world)
        gyms = [r for r in reports if r["kind"] == "gym"]
        e4 = [r for r in reports if r["kind"] in ("elite_four", "champion")]
        required = self.required_species(world)
        owned_req = self.owned_species & required
        landmarks = set(world.landmarks)
        visited = self.visited_maps & landmarks
        results: Dict[str, Dict[str, Any]] = {
            "explore_world": {
                "done": len(landmarks) > 0 and visited == landmarks,
                "progress": f"{len(visited)}/{len(landmarks)} maps visited",
                "done_count": len(visited), "total": len(landmarks),
            },
            "beat_major_trainers": {
                "done": all(r["beaten"] for r in reports) and bool(reports),
                "progress": f"{sum(1 for r in reports if r['beaten'])}/{len(reports)} major trainers beaten",
                "remaining": [f"{r['kind']}:{r['name']}" for r in reports if not r["beaten"]],
            },
            "all_gym_badges": {
                "done": len(gyms) >= 8 and all(r["beaten"] for r in gyms) and len(self.badges) >= 8,
                "progress": f"{len(self.badges)}/8 badges, {sum(1 for r in gyms if r['beaten'])}/8 gym leaders beaten",
            },
            "beat_elite_four": {
                "done": bool(self.game_clear) and len(self.badges) >= 8,
                "progress": f"game_clear={self.game_clear}, badges={len(self.badges)}/8, "
                            f"e4={sum(1 for r in e4 if r['beaten'])}/{len(e4)}",
            },
            "complete_pokedex": {
                "done": required.issubset(self.owned_species),
                "progress": f"{len(owned_req)}/{len(required)} single-cart obtainable species owned",
                "missing_count": len(required - self.owned_species),
            },
            "even_party": {
                "done": even_party_state(self.party_levels)[0],
                "progress": (
                    f"party levels {min(self.party_levels)}..{max(self.party_levels)} "
                    f"(bench ref {even_party_state(self.party_levels)[1]}, "
                    f"weakest {even_party_state(self.party_levels)[2]})"
                    if self.party_levels else "no party levels"
                ),
            },
            "shiny": {
                "done": bool(self.shiny_owned),
                "progress": f"shiny owned={self.shiny_owned}, shiny encounters={self.shiny_encounters}",
            },
        }
        return results

    def missing_species(self, world: World) -> Set[int]:
        return self.required_species(world) - self.owned_species

    def to_summary(self) -> Dict[str, Any]:
        return {
            "map": self.map_name, "pos": list(self.pos), "money": self.money,
            "badges": list(self.badges), "owned_species": len(self.owned_species),
            "defeated_trainers": len(self.defeated_trainers),
            "visited_maps": len(self.visited_maps), "encounters": self.encounters,
            "shiny_encounters": self.shiny_encounters, "enemy_shiny": self.enemy_shiny,
            "party": list(zip(self.party_species, self.party_levels)),
        }
