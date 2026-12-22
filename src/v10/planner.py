"""V10 deterministic task planner (v10.0: no LLM).

Expands the typed ledger + static world into one bounded task at a time.
Progression is a static badge/E4-gated list; dex targeting is generic: missing
species come from the ledger and locations from the static encounter tables -
there are no per-species scripts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .ledger import ProgressLedger
from .world import World

# Level targets by fight order (single progression list; not species-specific).
# [gym 1..8, elite 1..4, champion]
DEFAULT_LEVEL_TARGETS = {
    ("gym", 1): 14, ("gym", 2): 19, ("gym", 3): 24, ("gym", 4): 29,
    ("gym", 5): 34, ("gym", 6): 38, ("gym", 7): 42, ("gym", 8): 45,
    ("elite_four", 1): 50, ("elite_four", 2): 51, ("elite_four", 3): 52,
    ("elite_four", 4): 53, ("champion", 5): 55,
}


@dataclass(frozen=True)
class Task:
    kind: str  # heal | train | catch | challenge | explore | battle
    params: Tuple[Tuple[str, Any], ...] = ()

    @property
    def param_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    @property
    def key(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in sorted(self.params))
        return f"{self.kind}({p})"

    @property
    def label(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params)
        return f"{self.kind} {p}".strip()


def party_knows_cut(state: GameStateV2) -> bool:
    try:
        for p in (getattr(state, "party", None) or []):
            for mv in (getattr(p, "moves", None) or []):
                if str(mv).strip().lower() == "cut":
                    return True
    except Exception:
        pass
    return False


def has_ss_ticket(state: GameStateV2) -> bool:
    try:
        return any("ticket" in str(getattr(it, "name", "")).lower() and int(getattr(it, "qty", 0) or 0) > 0
                   for it in (getattr(getattr(state, "bag", None), "key_items", None) or []))
    except Exception:
        return False


def needs_hm_cut(state: GameStateV2) -> bool:
    """HM01 Cut comes from the S.S. Anne captain once the S.S. Ticket is held;
    teaching it unlocks Vermilion Gym (Lt. Surge) and the Route9 east path."""
    return has_ss_ticket(state) and not party_knows_cut(state)


def needs_bill_ss_ticket(state: GameStateV2) -> bool:
    """True after the Cascade Badge when the S.S. Ticket is still missing.

    The ticket is the key item Bill gives at Sea Cottage; Cerulean City's map
    script blocks the Route5 exit with the policeman/Slowbro until it is held.
    """
    try:
        if "Cascade" not in (getattr(state.progression, "badges", None) or []):
            return False
        if any("ticket" in str(getattr(it, "name", "")).lower()
               for it in (state.bag.key_items or [])):
            return False
        return True
    except Exception:
        return False


def party_needs_healing(state: GameStateV2, ledger: Optional[ProgressLedger] = None) -> bool:
    if not state.party:
        return False
    for p in state.party:
        if getattr(p, "is_egg", False):
            continue
        if p.hp <= 0:
            return True
        if p.hp_pct <= 20:
            return True
        if getattr(p, "status_code", "OK") != "OK":
            return True
        damaging_pp = 0
        damaging_max = 0
        for mid, pp, mpp in zip(p.move_ids, p.pp, p.max_pp):
            if int(mid or 0) and int(mpp or 0) > 0:
                damaging_max += int(mpp)
                damaging_pp += int(pp)
        if damaging_max > 0 and damaging_pp <= max(1, int(damaging_max * 0.15)):
            return True
    return False


class Planner:
    def __init__(self, world: World, level_targets: Optional[Dict[Tuple[str, int], int]] = None) -> None:
        self.world = world
        self.level_targets = dict(DEFAULT_LEVEL_TARGETS if level_targets is None else level_targets)
        self.last_skipped_candidates: List[Dict[str, Any]] = []

    # ----- helpers ---------------------------------------------------------
    def level_target(self, trainer: Dict[str, Any]) -> int:
        return int(self.level_targets.get((str(trainer.get("kind")), int(trainer.get("order", 0))), 30))

    def next_major_fight(self, ledger: ProgressLedger) -> Optional[Dict[str, Any]]:
        """First unbeaten major trainer in progression order (gyms first, then E4+champion)."""
        report = ledger.major_trainers_report(self.world)
        gyms = sorted([r for r in report if r["kind"] == "gym"], key=lambda r: r["order"])
        beat_gyms = sum(1 for r in gyms if r["beaten"])
        if beat_gyms < len(gyms):
            for g in gyms:
                if not g["beaten"]:
                    return g
            return None
        # E4 + champion in order.
        late = sorted([r for r in report if r["kind"] in ("elite_four", "champion")],
                      key=lambda r: (r["order"], r["kind"] != "elite_four"))
        for r in late:
            if not r["beaten"]:
                return r
        return None

    def less_than_two_party(self, state: GameStateV2) -> bool:
        return sum(1 for p in state.party if not getattr(p, "is_egg", False)) < 2

    def nearest_unvisited_landmark(self, ledger: ProgressLedger) -> Optional[str]:
        missing = [m for m in self.world.landmarks if m not in ledger.visited_maps]
        if not missing:
            return None
        if not ledger.map_name:
            return missing[0]
        dist = self.world.map_distances(ledger.map_name)
        scored = [(dist[m], m) for m in missing if m in dist]
        if not scored:
            return None
        scored.sort()
        return scored[0][1]

    def pre_evolution_candidates(self, species_id: int) -> List[int]:
        """Encounterable species in the same evolution family as ``species_id``."""
        id_to_const = {v: k for k, v in self.world.species_constants.items()}
        # Build reverse evolution edges from the species-constant table.
        rev: Dict[str, List[str]] = {}
        for src, dests in self.world.evolutions.items():
            for d in dests:
                rev.setdefault(d, []).append(src)
        root = id_to_const.get(int(species_id), "")
        frontier = [root] if root else []
        seen: Set[str] = set(frontier)
        out: List[int] = []
        while frontier:
            c = frontier.pop()
            for p in rev.get(c, []):
                if p in seen:
                    continue
                seen.add(p)
                sid = self.world.species_constants.get(p)
                if sid and self.world.maps_with_species(int(sid)):
                    out.append(int(sid))
                frontier.append(p)
        if self.world.maps_with_species(int(species_id)):
            out.append(int(species_id))
        return sorted(set(out))

    def reachable_maps(self, ledger: ProgressLedger) -> Set[str]:
        """Maps reachable in the static route graph from the current map.

        Before surf/HM gating exists in the pack, connectivity is the honest
        approximation of reachability: a species whose only encounter maps are
        disconnected from the current map is not planned yet, so the planner
        cannot select a task that would loop against an unimplemented skill.
        """
        cur = ledger.map_name
        if not cur or cur not in self.world.maps:
            return set(self.world.maps)
        return set(self.world.map_distances(cur).keys())

    def unreachable_species(self, ledger: ProgressLedger, missing: Iterable[int]) -> Set[int]:
        """Missing species with no reachable encounter map (excluded from tasks)."""
        reach = self.reachable_maps(ledger)
        out: Set[int] = set()
        for sid in missing:
            locs = self.world.where_to_find(int(sid), ledger.map_name)
            if not locs:
                # Pre-evolution candidates may still be reachable below.
                cands = self.pre_evolution_candidates(int(sid))
                if not any(
                    (pre in ledger.owned_species) or
                    any(loc["map"] in reach for loc in self.world.where_to_find(pre, ledger.map_name))
                    for pre in cands
                ):
                    out.add(int(sid))
                continue
            if not any(loc["map"] in reach for loc in locs):
                out.add(int(sid))
        return out

    @staticmethod
    def _catchable_encounter(loc: Dict[str, Any]) -> bool:
        """True when the catch skill can actually trigger this encounter.

        CatchSkill walks tall grass or cave/indoor ``land_mons`` floor tiles:
        ``land_mons`` slots are reachable now; water (surf), fishing (rod)
        and rock-smash slots need skills this stack does not implement yet.
        """
        return str(loc.get("slot", "")) == "land_mons"

    def _encounter_site_reachable(self, ledger: ProgressLedger, map_name: str) -> Tuple[bool, str]:
        """True when ``map_name`` has at least one encounter tile reachable by the skill."""
        cache = getattr(self, "_enc_site_cache", None)
        if cache is not None and map_name in cache:
            return cache[map_name]
        result = self._encounter_site_reachable_uncached(ledger, map_name)
        if cache is not None:
            cache[map_name] = result
        return result

    def _encounter_site_reachable_uncached(self, ledger: ProgressLedger, map_name: str) -> Tuple[bool, str]:
        enc_tiles = self.world.encounter_tiles(map_name)
        if not enc_tiles:
            return False, "no_encounter_site"
        if ledger.map_name in self.world.maps and self.world.region_of(ledger.map_name, ledger.pos) is not None:
            if map_name == ledger.map_name:
                target, _ = self.world.pick_encounter_targets(map_name, ledger.pos)
                if target is not None:
                    return True, ""
            seen_regions: Set[int] = set()
            reps: List[Tuple[int, int]] = []
            for xy in enc_tiles:
                rid = self.world.region_of(map_name, xy)
                if rid is not None and rid not in seen_regions:
                    seen_regions.add(rid)
                    reps.append(xy)
            if not reps:
                return False, "no_encounter_site"
            for rep in reps:
                if self.world.find_region_route(ledger.map_name, ledger.pos, map_name, rep) is not None:
                    return True, ""
            return False, "unreachable_encounter_site"
        return True, ""

    def _filter_catch_locs(
        self,
        ledger: ProgressLedger,
        reach: Set[str],
        species_id: int,
        locs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        usable: List[Dict[str, Any]] = []
        for loc in locs:
            m = loc["map"]
            if m not in reach:
                self.last_skipped_candidates.append({"map": m, "species_id": int(species_id), "reason": "unreachable_map"})
                continue
            if not self._catchable_encounter(loc):
                self.last_skipped_candidates.append({
                    "map": m, "species_id": int(species_id),
                    "reason": f"non_land_slot:{loc.get('slot', '')}",
                })
                continue
            ok, skip_reason = self._encounter_site_reachable(ledger, m)
            if not ok:
                self.last_skipped_candidates.append({"map": m, "species_id": int(species_id), "reason": skip_reason})
                continue
            usable.append(loc)
        return usable

    def catch_candidates(self, ledger: ProgressLedger, missing: Iterable[int]) -> List[Tuple[str, int, Dict[str, Any]]]:
        """(map, species_id, encounter) choices for missing species, nearest first.

        Locations are intersected with maps reachable from the current map
        (see :meth:`reachable_maps`), limited to ``land_mons`` encounters, and
        filtered to maps with at least one reachable encounter site (tall grass
        or cave/indoor floor). Skipped locations are recorded in
        ``last_skipped_candidates``.
        """
        self.last_skipped_candidates = []
        self._enc_site_cache = {}
        reach = self.reachable_maps(ledger)
        choices: List[Tuple[int, str, int, Dict[str, Any]]] = []
        for sid in sorted(missing):
            locs = self._filter_catch_locs(
                ledger, reach, int(sid), self.world.where_to_find(int(sid), ledger.map_name)
            )
            if not locs:
                for pre in self.pre_evolution_candidates(int(sid)):
                    if pre in ledger.owned_species:
                        # Owned pre-evolution: train to evolve (handled as train/evolve task).
                        choices.append((97, ledger.map_name or "", pre, {"evolve_for": int(sid)}))
                    else:
                        pre_locs = self._filter_catch_locs(
                            ledger, reach, pre, self.world.where_to_find(pre, ledger.map_name)
                        )
                        for loc in pre_locs:
                            choices.append((50, loc["map"], pre, {**loc, "evolve_for": int(sid)}))
                continue
            for loc in locs:
                route = self.world.find_map_route(ledger.map_name, loc["map"]) if ledger.map_name in self.world.maps else None
                cost = len(route) if route is not None else 60
                choices.append((cost, loc["map"], int(sid), loc))
        choices.sort(key=lambda t: (t[0], t[1], t[2]))
        return [(m, sid, info) for _, m, sid, info in choices]

    def prerequisite_task(self, state: GameStateV2, ledger: ProgressLedger,
                          failure: Optional[Dict[str, Any]]) -> Optional[Task]:
        """Map a failed task's ``required_state`` to the prerequisite task.

        The loop guard never bans the failed task; the planner inserts the
        prerequisite first (heal, restock, train) and retries the original task
        on a later selection. Unknown requirements return None so the runner
        uses bounded retry and then pauses with a diagnostic.
        """
        if not failure:
            return None
        req = str(failure.get("required_state") or "")
        reason = str(failure.get("reason") or "")
        if req == "route":
            # Navigate found no walkable path from the current map region to the
            # task target (one-way ledges / cave-linked map regions).  There is no
            # generic prerequisite task for a missing route: the runner keys the
            # retry budget on the map (not the tile) so a stalled position cannot
            # reset it, skips the task there, and picks the next candidate or
            # emits the bounded paused diagnostic.
            return None
        if req == "encounter_site" or reason in ("no_encounter_site", "catch:nograss", "train:nograss"):
            # Target map has no reachable encounter surface: skip candidate
            # rather than freezing on an unknown prerequisite.
            return None
        if req in ("heal", "pp_zero", "party_fainted") or reason == "party_needs_healing":
            heal_map = self.world.heal_map_for(state.map_name or ledger.map_name) or ""
            return Task("heal", (("map", heal_map),))
        if req in ("poke_balls", "balls") or reason == "no_poke_balls":
            mart = self.nearest_mart(state.map_name or ledger.map_name)
            if mart and int(ledger.money) >= 200:
                return Task("restock", (("map", mart), ("purchases", ((4, 10),))))
            return None
        if req in ("level", "under_leveled"):
            nxt = self.next_major_fight(ledger)
            if nxt is not None:
                target = self.level_target(nxt)
                party_levels = list(ledger.party_levels) or [p.level for p in state.party]
                if not party_levels or max(party_levels) < target:
                    return Task("train", (("level_target", target), ("trainer", nxt["name"])))
            return None
        return None

    # ----- main decision ---------------------------------------------------
    def nearest_mart(self, current_map: str) -> Optional[str]:
        marts = [n for n in self.world.maps if n.endswith("_Mart")]
        if not marts:
            return None
        if current_map in marts:
            return current_map
        best = None
        for m in marts:
            route = self.world.find_map_route(current_map, m) if current_map in self.world.maps else None
            if route is not None and (best is None or len(route) < best[0]):
                best = (len(route), m)
        # No reachable mart: return None (callers skip the restock instead of
        # emitting an arbitrary unreachable target that retries forever).
        return best[1] if best else None

    def candidate_tasks(self, state: GameStateV2, ledger: ProgressLedger) -> List[Task]:
        """All currently sensible tasks in priority order (used with block filtering)."""
        out: List[Task] = []
        # 1. Sustain.
        if party_needs_healing(state, ledger):
            heal_map = self.world.heal_map_for(state.map_name or ledger.map_name)
            out.append(Task("heal", (("map", heal_map or ""),)))

        # 1b. Story gate: Bill's S.S. Ticket opens Cerulean City's south exit
        # (Route5/Vermilion); the map script parks the policeman on the door
        # approach until the ticket is held.
        if needs_bill_ss_ticket(state):
            out.append(Task("quest", (("id", "bill_ss_ticket"),)))
        elif needs_hm_cut(state):
            out.append(Task("quest", (("id", "hm_cut"),)))

        # 2. Campaign: next major fight, training to its level target first.
        nxt = self.next_major_fight(ledger)
        if nxt is not None:
            target_lvl = self.level_target(nxt)
            party_levels = list(ledger.party_levels) or [p.level for p in state.party]
            max_level = max(party_levels) if party_levels else 0
            if max_level < target_lvl:
                out.append(Task("train", (("level_target", target_lvl), ("trainer", nxt["name"]))))
            if (
                self.less_than_two_party(state)
                and nxt["kind"] == "gym" and nxt["order"] <= 2
                and any(b.qty > 0 for b in state.bag.poke_balls)
            ):
                out.append(Task("catch", (("map", ""), ("species_id", 0))))
            out.append(Task("challenge", (
                ("kind", nxt["kind"]), ("order", nxt["order"]),
                ("trainer_id", nxt["trainer_id"]), ("map", nxt["map"]),
            )))

        # 3. Restock balls when a catch is next and the bag is empty.
        # Affordability is checked before the order reaches the model: a $196
        # wallet cannot buy a $200 Poke Ball, so restock is not an executable
        # candidate until the player has money.
        if not any(b.qty > 0 for b in state.bag.poke_balls) and int(ledger.money) >= 200:
            mart = self.nearest_mart(state.map_name or ledger.map_name)
            if mart:
                out.append(Task("restock", (("map", mart), ("purchases", ((4, 10),)))))

        # 3b. PC swap candidates: when the party is full, offer each boxed mon
        # from Bill's PC so the commander can consider the PC when planning for
        # an upcoming gym or after a lost battle. The skill deposits the weakest
        # non-egg party member and withdraws the chosen boxed mon.
        try:
            party_n = len([p for p in (state.party or []) if not getattr(p, "is_egg", False)])
            boxes = getattr(state, "pc_boxes", None) or {}
            rows = []
            if party_n >= 6:
                for box_no, mons in (boxes.items() if isinstance(boxes, dict) else []):
                    for m in (mons or []):
                        if getattr(m, "is_egg", False) or getattr(m, "species", "") in ("", "-"):
                            continue
                        rows.append((int(getattr(m, "level", 0) or 0), int(box_no),
                                     int(getattr(m, "slot", 0) or 0),
                                     str(getattr(m, "species", "") or "")))
            rows.sort(key=lambda r: (-r[0], r[1], r[2]))
            for lvl, box_no, slot, species in rows[:8]:
                out.append(Task("pc_swap", (("box", box_no), ("slot", slot),
                                            ("mon", species), ("lvl", lvl))))
        except Exception:
            pass

        # 3c. CutTree candidates once Cut is known: cuttable trees seal the
        # Vermilion Gym path (VermilionCity (19,24)) and Route9 east to Route10
        # (Route9 (2,8)); offer any pack CutTree with a reachable approach tile.
        if party_knows_cut(state):
            try:
                w = self.world
                cut_done = getattr(w, "cut_trees", set())
                cur_map = str(state.map_name or ledger.map_name or "")
                cur_xy = (int(getattr(state, "x", 0) or 0), int(getattr(state, "y", 0) or 0))
                if cur_map in w.maps:
                    # Only trees that gate progress are candidates.  Cut trees
                    # regrow on every map reload, so sweeping every CutTree object
                    # re-cut the same respawned trees for days; require one side
                    # reachable now, the other side blocked, and the blocked side
                    # connecting onward to another map (warp/border).
                    reach_nodes = w.reachable_region_nodes(cur_map, cur_xy)
                    for mname, mm in w.maps.items():
                        for o in getattr(mm, "objects", []) or []:
                            if "CutTree" not in str(getattr(o, "script", "") or ""):
                                continue
                            txy = (int(getattr(o, "x", 0) or 0), int(getattr(o, "y", 0) or 0))
                            if (mname, txy[0], txy[1]) in cut_done:
                                continue
                            if not w.cut_tree_opens_route(mname, txy, reach_nodes, from_map=cur_map):
                                continue
                            approach = None
                            if mname == cur_map:
                                adj = w.path_to_adjacent(
                                    mname, cur_xy, txy, avoid_warps=True,
                                    avoid=w.static_object_tiles(mname), fallback_without_avoid=True)
                                if adj is not None and adj[0]:
                                    approach = adj[0][-1]
                            else:
                                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                                    ax, ay = txy[0] + dx, txy[1] + dy
                                    if not (mm.walkable(ax, ay) and w.region_of(mname, (ax, ay)) is not None):
                                        continue
                                    if w.find_region_route(cur_map, cur_xy, mname, (ax, ay)) is not None:
                                        approach = (ax, ay)
                                        break
                            if approach is None:
                                continue
                            out.append(Task("cut_tree", (("map", mname), ("x", txy[0]), ("y", txy[1]))))
            except Exception:
                pass

        # 4. Exploration (all maps/landmarks).
        target_map = self.nearest_unvisited_landmark(ledger)
        if target_map is not None:
            out.append(Task("explore", (("map", target_map),)))

        # 5. Dex completion: generic, ledger + static encounter tables.
        missing = ledger.missing_species(self.world)
        if missing:
            cands = self.catch_candidates(ledger, missing)
            for m, sid, info in cands[:5]:
                if "evolve_for" in info and sid in ledger.owned_species:
                    out.append(Task("train", (("level_target", max(ledger.party_levels or [1]) + 5),
                                              ("evolve_for", int(info["evolve_for"])))))
                else:
                    out.append(Task("catch", (("map", m), ("species_id", int(sid)))))
        # Progression-unlock priority is applied in the runner AFTER guard /
        # cooldown filtering, so blocked cut_tree orders can never suppress the
        # regular goal candidates (train/explore/challenge/...) and idle the bot.
        return out

    def next_task(self, state: GameStateV2, ledger: ProgressLedger,
                  blocked_keys: Optional[Set[str]] = None) -> Optional[Task]:
        blocked = blocked_keys or set()
        cands = self.candidate_tasks(state, ledger)
        for t in cands:
            if t.key not in blocked:
                return t
        return None


class SupervisorV101:
    """Event-driven planner hook (not used in v10.0).  Builds a compact digest and
    validates a returned plan patch against the allowed task set."""

    ALLOWED_KINDS = {"heal", "train", "catch", "challenge", "explore", "hunt_if_choice"}

    @staticmethod
    def digest(ledger: ProgressLedger, world: World, planner: Planner,
               active_task: Optional[Task], last_outcomes: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "state": ledger.to_summary(),
            "goals": {k: {"done": v["done"], "progress": v["progress"]} for k, v in ledger.goals(world).items()},
            "missing_species": sorted(ledger.missing_species(world))[:20],
            "next_auto_task": planner.next_task.__name__,
            "active_task": active_task.label if active_task else None,
            "recent_outcomes": last_outcomes[-5:],
        }

    @classmethod
    def validate_patch(cls, patch: Dict[str, Any], allowed_task_keys: Iterable[str]) -> Tuple[bool, str]:
        if not isinstance(patch, dict):
            return False, "patch is not an object"
        kind = patch.get("task_kind")
        if kind not in cls.ALLOWED_KINDS:
            return False, f"unknown task_kind {kind!r}"
        key = patch.get("task_key")
        if key is not None and key not in set(allowed_task_keys):
            return False, f"task_key {key!r} not offered"
        return True, ""
