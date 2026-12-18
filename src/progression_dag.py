"""Player-known Kanto Story-Flag Progression DAG and Readiness Telemetry.

Replaces v1's frozen linear badges_required milestones:
- Every gate checks live player-visible RAM state (badges, Pokedex, key items, TM/HM pocket, party, WorldAtlas).
- Supports Kanto's non-linear midgame (Erika / Koga / Sabrina / Blaine in any order).
- Surfaces factual Readiness Telemetry (HP, PP, supplies, cash, HM coverage, undefeated Trainer rematch intel).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .memory_v3 import MemoryV3 as CampaignMemory
from .ram_decoder import GameStateV2
from .semantic_atlas import SemanticAtlas as WorldAtlas


@dataclass(frozen=True)
class ProgressionNode:
    node_id: str
    title: str
    prereqs: Tuple[str, ...]
    check_done: Callable[[GameStateV2, WorldAtlas], bool]
    hint: str


from typing import Tuple


def _has_badge(state: GameStateV2, name: str) -> bool:
    return name in state.progression.badges


def _has_key_or_tm(state: GameStateV2, substr: str) -> bool:
    q = substr.lower()
    return (
        any(q in it.name.lower() for it in state.bag.key_items)
        or any(q in it.name.lower() for it in state.bag.tm_case)
    )


def _party_has_move(state: GameStateV2, move_name: str) -> bool:
    q = move_name.lower()
    return any(m.strip().lower() == q for p in state.party for m in p.moves)


def _atlas_visited(atlas: WorldAtlas, substr: str) -> bool:
    q = substr.lower()
    return any(q in ma.map_name.lower() for ma in atlas.maps.values())


KANTO_NODES: Tuple[ProgressionNode, ...] = (
    ProgressionNode(
        "pick_starter",
        "Meet Prof. Oak and pick a starter Pokemon",
        (),
        lambda s, a: len(s.party) > 0,
        "Exit Pallet Town NORTH toward Route 1 to meet Prof. Oak, then pick a starter in Oak's Lab.",
    ),
    ProgressionNode(
        "get_oaks_parcel",
        "Pick up Oak's Parcel from Viridian City Mart",
        ("pick_starter",),
        lambda s, a: s.progression.has_pokedex or _has_key_or_tm(s, "parcel"),
        "Walk NORTH through Route 1 to Viridian City and enter ViridianCity_Mart to receive Oak's Parcel from the clerk.",
    ),
    ProgressionNode(
        "starter_and_pokedex",
        "Deliver Oak's Parcel to Prof. Oak in Pallet Town",
        ("get_oaks_parcel",),
        lambda s, a: len(s.party) > 0 and s.progression.has_pokedex,
        "You have Oak's Parcel! Go SOUTH from ViridianCity -> Route1 -> PalletTown -> PalletTown_ProfessorOaksLab and talk to Prof. Oak for the Pokedex (Mart shop unlocks after).",
    ),
    ProgressionNode(
        "badge_boulder",
        "Traverse Viridian Forest & earn Boulder Badge (Pewter Gym)",
        ("starter_and_pokedex",),
        lambda s, a: _has_badge(s, "Boulder"),
        "Prepare for Rock-type Pewter Gym (Brock); train/recruit coverage and stock Potions/Antidotes.",
    ),
    ProgressionNode(
        "reach_cerulean",
        "Cross Route 3 & Mt. Moon to reach Cerulean City",
        ("badge_boulder",),
        lambda s, a: _atlas_visited(a, "ceruleancity") or _has_badge(s, "Cascade"),
        "Heal at Mt. Moon Center, explore Mt. Moon caves, claim fossil, exit to Route 4 -> Cerulean.",
    ),
    ProgressionNode(
        "bill_ss_ticket",
        "Help Bill at Sea Cottage for S.S. Ticket",
        ("reach_cerulean",),
        lambda s, a: _has_key_or_tm(s, "s.s. ticket") or _has_key_or_tm(s, "hm01") or _party_has_move(s, "cut"),
        "Head north across Nugget Bridge (Route 24/25) to Sea Cottage and help Bill.",
    ),
    ProgressionNode(
        "badge_cascade",
        "Earn Cascade Badge (Cerulean Gym — unlocks Cut)",
        ("reach_cerulean",),
        lambda s, a: _has_badge(s, "Cascade"),
        "Prepare strong Water/Psychic counters & status heals for Misty before challenging Cerulean Gym.",
    ),
    ProgressionNode(
        "hm01_cut",
        "Obtain HM01 Cut on S.S. Anne (Vermilion City)",
        ("bill_ss_ticket",),
        lambda s, a: _has_key_or_tm(s, "hm01") or _party_has_move(s, "cut"),
        "Travel south via Route 5/6 Underground Path to Vermilion City, board S.S. Anne, talk to Captain.",
    ),
    ProgressionNode(
        "badge_thunder",
        "Earn Thunder Badge (Vermilion Gym — unlocks Fly)",
        ("badge_cascade", "hm01_cut"),
        lambda s, a: _has_badge(s, "Thunder"),
        "Teach Cut to a helper, prepare Ground/Electric counter (e.g. Diglett's Cave) for Lt. Surge.",
    ),
    ProgressionNode(
        "reach_celadon",
        "Traverse Rock Tunnel -> Lavender -> Celadon City",
        ("badge_cascade", "hm01_cut"),
        lambda s, a: _atlas_visited(a, "celadoncity") or _has_badge(s, "Rainbow"),
        "Cut bush east of Cerulean (Route 9/10), cross Rock Tunnel to Lavender Town, head west via Route 8/7 to Celadon.",
    ),
    ProgressionNode(
        "silph_scope",
        "Clear Celadon Rocket Hideout for Silph Scope",
        ("reach_celadon",),
        lambda s, a: _has_key_or_tm(s, "silph scope") or _has_key_or_tm(s, "poke flute"),
        "Visit Celadon Mansion for Tea, explore Game Corner secret poster -> Rocket Hideout -> defeat Giovanni for Silph Scope.",
    ),
    ProgressionNode(
        "hm02_fly",
        "Obtain HM02 Fly (Route 16 secret house)",
        ("reach_celadon",),
        lambda s, a: _has_key_or_tm(s, "hm02") or _party_has_move(s, "fly"),
        "Head west from Celadon onto Route 16, cut bush north to secret house for HM02 Fly.",
    ),
    ProgressionNode(
        "badge_rainbow",
        "Earn Rainbow Badge (Celadon Gym — unlocks Strength)",
        ("reach_celadon",),
        lambda s, a: _has_badge(s, "Rainbow"),
        "Prepare Fire/Ice/Flying/Psychic counters & Antidotes/Parlyz Heals for Erika.",
    ),
    ProgressionNode(
        "poke_flute",
        "Rescue Mr. Fuji in Pokemon Tower for Poke Flute",
        ("silph_scope",),
        lambda s, a: _has_key_or_tm(s, "poke flute") or _atlas_visited(a, "fuchsiacity"),
        "Climb Lavender Pokemon Tower with Silph Scope (watch for Levitate Ghosts), rescue Mr. Fuji.",
    ),
    ProgressionNode(
        "safari_surf_and_strength",
        "Obtain HM03 Surf & HM04 Strength in Fuchsia / Safari Zone",
        ("poke_flute",),
        lambda s, a: (_has_key_or_tm(s, "hm03") or _party_has_move(s, "surf"))
        and (_has_key_or_tm(s, "hm04") or _party_has_move(s, "strength")),
        "Wake Snorlax with Poke Flute, reach Fuchsia City, get Secret House HM03 Surf & Gold Teeth -> Warden HM04 Strength.",
    ),
    ProgressionNode(
        "badge_soul",
        "Earn Soul Badge (Fuchsia Gym — unlocks Surf)",
        ("poke_flute",),
        lambda s, a: _has_badge(s, "Soul"),
        "Prepare Psychic/Ground (non-Levitate) counters & Antidotes for Koga's Poison gym.",
    ),
    ProgressionNode(
        "badge_marsh",
        "Clear Saffron Silph Co. & earn Marsh Badge (Saffron Gym)",
        ("reach_celadon",),
        lambda s, a: _has_badge(s, "Marsh"),
        "Give Celadon Tea to Saffron gate guard, liberate Silph Co. (Card Key, Rival, Giovanni), prepare physical/Dark/Ghost counters for Sabrina.",
    ),
    ProgressionNode(
        "badge_volcano",
        "Unlock Cinnabar Gym (Pokemon Mansion Secret Key) & earn Volcano Badge",
        ("badge_soul", "safari_surf_and_strength"),
        lambda s, a: _has_badge(s, "Volcano"),
        "Surf south from Pallet Town (Route 21) to Cinnabar Island, get Secret Key in Mansion, prepare Water/Ground/Rock counters for Blaine.",
    ),
    ProgressionNode(
        "badge_earth",
        "Earn Earth Badge (Viridian Gym — 8th Badge)",
        ("badge_boulder", "badge_cascade", "badge_thunder", "badge_rainbow", "badge_soul", "badge_marsh", "badge_volcano"),
        lambda s, a: _has_badge(s, "Earth"),
        "Return to Viridian Gym; prepare Water/Grass/Ice counters for Giovanni's Ground team.",
    ),
    ProgressionNode(
        "indigo_plateau",
        "Cross Route 22/23 & Victory Road (Strength/Surf) to Indigo Plateau",
        ("badge_earth", "badge_rainbow", "safari_surf_and_strength"),
        lambda s, a: _atlas_visited(a, "indigoplateau"),
        "Bring Strength & Surf users, full healing stock, navigate Victory Road boulder switches to Indigo Plateau.",
    ),
    ProgressionNode(
        "elite_four_champion",
        "Defeat Elite Four (Lorelei, Bruno, Agatha, Lance) & Champion",
        ("indigo_plateau",),
        lambda s, a: False,  # Final victory goal (Hall of Fame)
        "Stock Full Restores, Hyper Potions, Revives, Full Heals; build balanced Lv.52-60 team covering Ice, Fighting, Ghost, Dragon, and Rival.",
    ),
)


class KantoDAG:
    """Evaluates completed and currently open Kanto progression gates strictly from live state."""

    def evaluate(self, state: GameStateV2, atlas: WorldAtlas) -> Dict[str, Any]:
        done_ids = {n.node_id for n in KANTO_NODES if n.check_done(state, atlas)}
        open_nodes: List[Dict[str, str]] = []
        for n in KANTO_NODES:
            if n.node_id in done_ids:
                continue
            if all(p in done_ids for p in n.prereqs):
                open_nodes.append({"id": n.node_id, "title": n.title, "hint": n.hint})
        return {
            "completed_count": len(done_ids),
            "total_gates": len(KANTO_NODES),
            "completed_ids": sorted(done_ids),
            "open_gates": open_nodes,
        }


def compute_readiness_telemetry(
    state: GameStateV2,
    atlas: WorldAtlas,
    memory: CampaignMemory,
) -> Dict[str, Any]:
    """Pure factual party & supply readiness report (strictly player-discovered, zero spoilers)."""
    party = [p for p in state.party if not p.is_egg]
    if not party:
        out: Dict[str, Any] = {
            "party_count": 0,
            "money": state.progression.money,
        }
        if memory.recent_losses(limit=2):
            out["recent_losses"] = memory.recent_losses(limit=2)
        return out

    alive = [p for p in party if p.hp > 0]
    fainted = [p for p in party if p.hp <= 0]
    statused = [p for p in alive if p.status != 0]
    low_hp = [p for p in alive if p.hp_pct < 50]
    low_pp = [p for p in alive if p.total_usable_pp <= 8]
    levels = [p.level for p in party]

    def _sum_bag(keywords: Tuple[str, ...]) -> int:
        total = 0
        for it in list(state.bag.items) + list(state.bag.berry_pouch):
            low = it.name.lower()
            if any(k in low for k in keywords):
                total += it.qty
        return total

    potions = _sum_bag(("potion", "fresh water", "soda pop", "lemonade", "moomoo", "full restore"))
    revives = _sum_bag(("revive", "sacred ash"))
    status_heals = _sum_bag(("antidote", "parlyz", "burn heal", "ice heal", "awakening", "full heal", "full restore"))
    balls = sum(b.qty for b in state.bag.poke_balls)

    party_moves_low = {m.strip().lower() for p in party for m in p.moves if m != "-"}
    tm_names_low = {it.name.lower() for it in state.bag.tm_case}
    owned_hms: Dict[str, str] = {}
    for hm_name, hm_code in (("Cut", "hm01"), ("Fly", "hm02"), ("Surf", "hm03"), ("Strength", "hm04"), ("Flash", "hm05")):
        if hm_name.lower() in party_moves_low:
            owned_hms[hm_name] = "learned"
        elif any(hm_code in t for t in tm_names_low):
            owned_hms[hm_name] = "in_bag"

    # Known Centers and Shops discovered so far in permanent WorldAtlas
    known_centers = sorted({ma.map_name for ma in atlas.maps.values() if "pokemoncenter" in ma.map_name.lower()})
    known_shops = sorted(
        {ma.map_name for ma in atlas.maps.values() if any(k in ma.map_name.lower() for k in ("_mart", "departmentstore"))}
    )

    res: Dict[str, Any] = {
        "party_count": len(party),
        "alive": len(alive),
        "fainted": len(fainted),
        "statused_slots": [p.slot for p in statused],
        "low_hp_slots": [p.slot for p in low_hp],
        "low_pp_slots": [p.slot for p in low_pp],
        "min_lv": min(levels),
        "max_lv": max(levels),
        "level_spread": max(levels) - min(levels),
        "needs_heal": bool(fainted or low_hp or low_pp or statused),
        "supplies": {
            "money": state.progression.money,
            "potions": potions,
            "revives": revives,
            "status_heals": status_heals,
            "poke_balls": balls,
        },
        "known_centers": known_centers[-4:],
        "known_shops": known_shops[-4:],
        "undefeated_trainers_here": memory.undefeated_trainers_in_map(state.map_name),
        "recent_losses": memory.recent_losses(limit=2),
    }
    if owned_hms:
        res["owned_hms"] = owned_hms
    return res
