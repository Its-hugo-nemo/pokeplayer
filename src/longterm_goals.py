"""Persistent long-term goals the agent always works toward.

Barrett's rule: the bot gets a set of long-term goals it actively works on, in any
order, and it must always be advancing at least one of them:
  * explore the entire game world,
  * defeat every trainer,
  * complete the Pokedex,
  * collect every gym badge,
  * beat the Elite Four,
  * catch at least one shiny Pokemon.

The evaluator reads only live player-visible state (party, PC boxes, badges,
WorldAtlas, remembered trainers), so progress is always truthful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

TOTAL_SPECIES = 151
TOTAL_GYM_BADGES = 8


@dataclass(frozen=True)
class LongTermGoal:
    goal_id: str
    title: str
    hint: str
    progress_fn: Callable[[Any, Any, Any, Any], Tuple[bool, str]]


def is_shiny_pid(pid: int, otid: int) -> bool:
    """Gen 3 shiny check: (PID hi ^ PID lo ^ OTID hi ^ OTID lo) < 8."""
    try:
        pid = int(pid)
        otid = int(otid)
    except (TypeError, ValueError):
        return False
    if pid == 0:
        return False
    v = ((pid >> 16) & 0xFFFF) ^ (pid & 0xFFFF) ^ ((otid >> 16) & 0xFFFF) ^ (otid & 0xFFFF)
    return v < 8


def _owned_species(state: Any) -> set:
    out = set()
    for p in getattr(state, "party", []) or []:
        if not getattr(p, "is_egg", False) and getattr(p, "species", ""):
            out.add(str(p.species).strip().lower())
    for mons in (getattr(state, "pc_boxes", {}) or {}).values():
        for bm in mons or []:
            if not getattr(bm, "is_egg", False) and getattr(bm, "species", ""):
                out.add(str(bm.species).strip().lower())
    return out


def _shiny_names(state: Any) -> List[str]:
    found: List[str] = []
    for p in getattr(state, "party", []) or []:
        if is_shiny_pid(getattr(p, "pid", 0), getattr(p, "otid", 0)):
            found.append(str(getattr(p, "nickname", "") or getattr(p, "species", "?")))
    for mons in (getattr(state, "pc_boxes", {}) or {}).values():
        for bm in mons or []:
            if is_shiny_pid(getattr(bm, "pid", 0), getattr(bm, "otid", 0)):
                found.append(str(getattr(bm, "nickname", "") or getattr(bm, "species", "?")))
    return found


def _explore_world(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    maps = list(getattr(atlas, "maps", {}).values())
    discovered = len(maps)
    fully = 0
    visited_tiles = 0
    seen_tiles = 0
    for m in maps:
        try:
            st = atlas.map_exploration_status(m.map_id)
            if st.get("fully_explored"):
                fully += 1
        except Exception:
            pass
        for t in getattr(m, "tiles", {}).values():
            seen_tiles += 1
            if getattr(t, "visited", False):
                visited_tiles += 1
    # Cannot prove the whole game is explored from local state; keep it open and report depth.
    return False, f"{discovered} maps discovered ({fully} fully explored), {visited_tiles}/{seen_tiles} tiles walked; current map {getattr(state, 'map_name', '?')}"


def _beat_every_trainer(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    trainers = getattr(memory, "trainers", None) or {}
    beaten = 0
    undefeated = 0
    for t in trainers.values():
        wins = int(getattr(t, "wins", 0) or 0)
        losses = int(getattr(t, "losses", 0) or 0)
        if wins > 0:
            beaten += 1
        if losses > 0 and wins == 0:
            undefeated += 1
    return False, f"{beaten} trainers beaten, {undefeated} known undefeated trainers still to beat"


def _complete_pokedex(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    owned = _owned_species(state)
    n = len(owned)
    return n >= TOTAL_SPECIES, f"{n}/{TOTAL_SPECIES} species owned (catch new species in tall grass, caves and with fishing/surfing where possible)"


def _gym_badges(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    badges = list(getattr(getattr(state, "progression", None), "badges", []) or [])
    missing = [b for b in ("Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth") if b not in badges]
    return len(badges) >= TOTAL_GYM_BADGES, f"{len(badges)}/{TOTAL_GYM_BADGES} badges; missing {', '.join(missing) if missing else 'none'}"


def _elite_four(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    badges = list(getattr(getattr(state, "progression", None), "badges", []) or [])
    reached = any("indigoplateau" in str(getattr(m, "map_name", "")).lower() for m in getattr(atlas, "maps", {}).values())
    done = False  # Hall of Fame / game-clear flag is not decoded; stay open and report prep state.
    if len(badges) >= TOTAL_GYM_BADGES and reached:
        return done, "All 8 badges and Indigo Plateau reached: defeat Lorelei, Bruno, Agatha, Lance and the Champion (bring Lv50+ team, full healing stock)"
    return done, f"Need all 8 badges and Victory Road -> Indigo Plateau first ({len(badges)}/8 badges, Indigo Plateau {'reached' if reached else 'not reached'})"


def _catch_shiny(state: Any, atlas: Any, memory: Any, rom_ref: Any) -> Tuple[bool, str]:
    shinies = _shiny_names(state)
    if shinies:
        return True, "Caught a shiny: " + ", ".join(shinies[:3])
    owned = len(_owned_species(state))
    return False, f"No shiny caught yet ({owned} Pokemon owned); keep catching in tall grass/caves — shinies are rare, any species counts"


LONG_TERM_GOALS: Tuple[LongTermGoal, ...] = (
    LongTermGoal(
        "explore_world",
        "Explore the entire game world",
        "Fully explore every discovered map and keep reaching new ones: follow unseen frontiers, enter unvisited doors, cross uncrossed borders, read unread signs, and walk every reachable tile.",
        _explore_world,
    ),
    LongTermGoal(
        "beat_every_trainer",
        "Defeat every trainer in Kanto",
        "Seek out and beat every trainer: talk to visible trainers, accept battles, and rematch remembered undefeated trainers on maps you visit.",
        _beat_every_trainer,
    ),
    LongTermGoal(
        "complete_pokedex",
        "Complete the Pokedex",
        "Catch every species: carry Poke Balls, weaken wild Pokemon then throw balls; use grass, caves, fishing/surfing where accessible; keep new species in the party or PC.",
        _complete_pokedex,
    ),
    LongTermGoal(
        "all_gym_badges",
        "Collect all 8 gym badges",
        "Earn every Kanto gym badge: prepare type coverage and healing stock, then challenge each gym leader.",
        _gym_badges,
    ),
    LongTermGoal(
        "beat_elite_four",
        "Beat the Elite Four and become Champion",
        "After all 8 badges, cross Victory Road to Indigo Plateau and defeat Lorelei, Bruno, Agatha, Lance and the Champion.",
        _elite_four,
    ),
    LongTermGoal(
        "catch_shiny",
        "Catch at least one shiny Pokemon",
        "Catch and keep at least one shiny Pokemon: any wild encounter can be shiny, keep catching species and check owned Pokemon for shiny colouring.",
        _catch_shiny,
    ),
)

LONG_TERM_GOAL_IDS: Tuple[str, ...] = tuple(g.goal_id for g in LONG_TERM_GOALS)


def evaluate_long_term_goals(state: Any, atlas: Any, memory: Any, rom_ref: Any = None) -> List[Dict[str, Any]]:
    """Evaluate every long-term goal from live state; returns prompt-ready dicts."""
    out: List[Dict[str, Any]] = []
    for g in LONG_TERM_GOALS:
        try:
            done, progress = g.progress_fn(state, atlas, memory, rom_ref)
        except Exception as exc:  # never let goal telemetry crash the step
            done, progress = False, f"progress unavailable ({type(exc).__name__})"
        out.append({
            "id": g.goal_id,
            "title": g.title,
            "hint": g.hint,
            "done": bool(done),
            "progress": str(progress)[:200],
        })
    return out
