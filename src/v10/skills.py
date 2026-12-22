"""V10 deterministic skills.

Every skill is a resumable step function over the live state.  Skills never
change the plan or write each other's state; they return a structured outcome.
The runner is the only writer and the loop guard bounds every skill.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .ledger import ProgressLedger
from .loopguard import LoopGuard
from .planner import Task, party_needs_healing
from .world import DIRS, OPPOSITE, World
from .battle_policy import choose_battle_action


@dataclass
class SkillOutcome:
    status: str  # running | done | blocked | failed
    detail: str = ""
    action_key: str = ""
    progress: bool = False
    state: Optional[GameStateV2] = None
    done: bool = False
    # Typed failure for the planner: what was missing so it can insert the
    # prerequisite task (heal, poke_balls, level, party_full, money...).
    reason: str = ""
    required_state: str = ""


def _nav_progress(out: SkillOutcome) -> SkillOutcome:
    """Arrival at a navigation target is progress for the owning skill, not task completion.

    Skills delegate the travel leg to NavigateSkill, which reports status "done"
    (done=True) the moment the target map/tile is reached.  Returning that
    outcome straight to the runner marks the heal/shop/quest/catch/train/pc task
    finished without the actual action (68 live tasks ended on "crossed/warped").
    """
    if out.status == "done" or out.done:
        return SkillOutcome("running", out.detail, out.action_key, progress=True,
                            state=out.state)
    return out


class SkillContext:
    """Per-run dependencies.  Menu FSMs are created lazily on first use."""

    def __init__(self, driver: Any, world: World, rom_ref: Any = None,
                 guard: Optional[LoopGuard] = None) -> None:
        self.driver = driver
        self.world = world
        self.rom_ref = rom_ref
        self.guard = guard
        self.state: Optional[GameStateV2] = None
        self.ledger: Optional[ProgressLedger] = None
        self._fsms: Dict[str, Any] = {}

    def fsm(self, name: str) -> Any:
        if name not in self._fsms:
            from .. import menu_fsms as mf
            cls = {
                "battle": mf.BattleInputFSM,
                "bag": mf.BagMenuFSM,
                "heal": mf.HealPartyFSM,
                "shop": mf.ShopFSM,
                "party": mf.PartyMenuFSM,
                "move_learn": mf.MoveLearnFSM,
                "naming": mf.NamingFSM,
                "pc": mf.PCStorageFSM,
            }[name]
            self._fsms[name] = cls(self.driver)
        return self._fsms[name]


def _visible_object_avoid(state: GameStateV2, world: Any = None) -> Set[Tuple[int, int]]:
    """Tiles occupied by NPC/object sprites to keep out of paths.

    Combines live ``visible_objects`` (trainers who moved/walked next to the
    player) with the static pack's object list for the current map (scientists,
    item balls, fossils).  The decoder only reports a subset of NPCs; relying on
    it alone walked the player into the Mt Moon B2F scientist at (13,11) and got
    ``blocked walking LEFT`` from (14,11).
    """
    out: Set[Tuple[int, int]] = set()
    own = (getattr(state, "x", None), getattr(state, "y", None))
    map_name = str(getattr(state, "map_name", ""))
    m = world.map(map_name) if world is not None else None
    # Fossil object tiles: the Mt Moon B2F fossils stand in the only corridor out
    # of the fossil chamber.  Live RAM's visible_objects is accurate (the taken
    # fossil disappears from the list), so live fossil objects are solid tiles to
    # avoid; the static pack lists BOTH fossils forever, so pack fossil entries
    # are ignored (otherwise the freed corridor tile stays sealed after pickup).
    fossil_tiles: Set[Tuple[int, int]] = set()
    if m is not None:
        for o in getattr(m, "objects", []) or []:
            if "Fossil" in str(getattr(o, "script", "")):
                fossil_tiles.add((int(getattr(o, "x", 0)), int(getattr(o, "y", 0))))
    cut_done = getattr(world, "cut_trees", set()) if world is not None else set()
    for o in getattr(state, "visible_objects", []) or []:
        x = getattr(o, "x", None)
        y = getattr(o, "y", None)
        if x is None or y is None:
            continue
        # A cut tree's object can stay in live visible_objects for a while (or be
        # reported with stale data); its tile is walkable in-game once cut, so
        # never avoid it — at CeruleanCity (26,32) the tree is the sole gate out
        # of the garden pocket and the live entry sealed the bot inside forever.
        if (str(map_name), int(x), int(y)) in cut_done:
            continue
        if (int(x), int(y)) != own:
            out.add((int(x), int(y)))
    if m is not None:
        for o in getattr(m, "objects", []) or []:
            ox, oy = getattr(o, "x", None), getattr(o, "y", None)
            if ox is None or oy is None or (int(ox), int(oy)) == own:
                continue
            if (int(ox), int(oy)) in fossil_tiles:
                continue
            # Decorative '0x0' pack objects sit ON warp tiles (e.g. the
            # SSAnne_2F_Corridor captains-office door at (30,2)): they are
            # scenery, not blockers; avoiding them sealed the warp forever.
            if str(getattr(o, "script", "") or "").strip().lower() in ("", "0x0", "0x00", "null", "0", "-1"):
                continue
            if "CutTree" in str(getattr(o, "script", "") or "") and (
                str(map_name), int(ox), int(oy)
            ) in getattr(world, "cut_trees", set()):
                continue
            out.add((int(ox), int(oy)))
    if world is not None:
        getter = getattr(world, "runtime_blocked_tiles", None)
        dynamic = getter(map_name) if callable(getter) else (
            (getattr(world, "blocked_tiles", None) or {}).get(map_name, set()) or set())
        for tile in dynamic:
            if tile != own:
                out.add(tile)
    return out


def _clear_runtime_blocks(world: Any, map_name: str) -> bool:
    """Forget provisional runtime-blocked tiles on ``map_name``; True if any cleared.

    A single BLOCKED walk step (dropped input press, NPC that later moves, a taken
    fossil) records the tile in ``world.blocked_tiles``.  If that tile is a choke
    point the region graph loses its edges and every route task fails with
    ``no static route`` forever — a trap only a service restart cleared.  Callers
    clear once and re-plan before reporting the map unreachable.
    """
    clear = getattr(world, "clear_blocked", None)
    if callable(clear):
        return bool(clear(map_name))
    blocks = getattr(world, "blocked_tiles", None) or {}
    tiles = blocks.pop(str(map_name), None)
    if tiles:
        for attr in ("_region_cache",):
            cache = getattr(world, attr, None)
            if isinstance(cache, dict):
                cache.pop(str(map_name), None)
        world._region_graph_cache = None
        cache = getattr(world, "_region_route_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        return True
    return False


def _route_edge_key(edge: Any):
    kind = getattr(edge, "kind", "")
    if kind == "warp" and getattr(edge, "warp_xy", None) is not None:
        return (edge.from_map, edge.from_region, "warp", tuple(edge.warp_xy))
    if kind == "border":
        return (edge.from_map, edge.from_region, "border", edge.direction)
    return None


def _ban_route_edge(world: Any, edge: Any) -> bool:
    """Ban a routed warp/border edge whose local path is blocked by objects.

    The region graph does not model most NPC/Snorlax tiles (they can move or be
    defeated), so a route can keep choosing an edge whose corridor is sealed
    (Route12 pocket behind Snorlax -> every heal/pc/nav task failed with
    "warp (14,21) unreachable").  World.ban_region_edge remembers that for a
    TTL and invalidates the route graph so the router picks another way round.
    """
    fn = getattr(world, "ban_region_edge", None)
    if not callable(fn):
        return False
    key = _route_edge_key(edge)
    if key is None:
        return False
    return bool(fn(key))


def _try_reroute_after_ban(world: Any, edge: Any, cur_map: str, st: Any,
                           target_map: str, target_xy: Any, depth: int):
    """Ban a sealed edge ONLY if an alternative region route exists.

    If no alternative exists the provisional ban is rolled back, leaving the
    world clean for the next attempt (the obstacle may move) and preserving the
    fast-fail message for callers/tests.  Returns True when the caller should
    recurse into an alternate route.
    """
    key = _route_edge_key(edge)
    if key is None or depth >= 12:
        return False
    if not _ban_route_edge(world, edge):
        return False
    alt = world.find_region_route(cur_map, (st.x, st.y), target_map, target_xy)
    if alt is not None:
        return True
    unban = getattr(world, "unban_region_edge", None)
    if callable(unban):
        unban(key)
    return False


def _path_avoiding(world: Any, map_name: str, start: Tuple[int, int], goal: Tuple[int, int],
                   avoid: Set[Tuple[int, int]], *, allow_goal_blocked: bool = False,
                   avoid_warps: bool = False) -> Optional[List[Tuple[int, int]]]:
    """find_tile_path restricted to paths that avoid object tiles.

    NO static fallback: when every path crosses an avoided tile the goal is
    reported unreachable (None) with a typed task failure.  The old fallback
    walked straight into a known obstacle (Route 2 CutTree (16,62)) and the
    resulting BLOCKED failure re-planned the identical path forever.
    """
    return world.find_tile_path(map_name, start, goal, allow_goal_blocked=allow_goal_blocked,
                                avoid_warps=avoid_warps, avoid=avoid or None)


def _dir_between(a: Tuple[int, int], b: Tuple[int, int]) -> str:
    dx, dy = b[0] - a[0], b[1] - a[1]
    for d, (vx, vy) in DIRS.items():
        if (vx, vy) == (dx, dy):
            return d
    raise ValueError(f"not adjacent: {a} -> {b}")


def _walk_tiles(ctx: SkillContext, tiles: List[Tuple[int, int]], limit: int = 8) -> Tuple[str, int, int, str]:
    """Walk up to ``limit`` path steps (1-tile walks or 2-tile ledge jumps).

    Postcondition: driver position advances along ``tiles`` (emitting
    ``PathStep(..., is_ledge=True)`` for 2-tile ledge jumps) or stops on
    battle, map change, field lock, or blocker.
    """
    from ..semantic_atlas import PathStep
    moved = 0
    for tile in tiles[:limit]:
        st = ctx.state
        assert st is not None
        if st.in_battle:
            return "battle", moved, 0, "battle started"
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return "interrupt", moved, 0, f"interrupted on {st.ui_screen}"
        cur = (st.x, st.y)
        cur_map = ctx.world.map(st.map_name) if ctx.world is not None else None
        direction, is_ledge = World.step_between(cur, tile, cur_map)
        res = ctx.driver.walk_step(PathStep(direction, tile, is_ledge=is_ledge))
        ctx.state = res.state
        st = res.state
        if res.reason == "BATTLE_STARTED":
            return "battle", moved, 0, "battle started while walking"
        if res.reason == "MAP_CHANGED":
            return "map_changed", moved + res.steps_completed, res.steps_completed, f"warped to {st.map_name}"
        if res.reason == "FIELD_LOCKED":
            return "interrupt", moved, 0, f"field locked at {tile}"
        if res.reason in ("BLOCKED", "TIMEOUT") or (st.x, st.y) != tile:
            # Remember the blocking tile for this map: the static pack can mark it
            # walkable while a live NPC/remaining object stands there (fossil
            # corridor on Mt Moon B2F, scientist NPCs). Later paths avoid it.
            # A one-way MB_IMPASSABLE_* edge blocks leaving the current tile (flag ==
            # travel direction) or entering the target (flag == opposite direction);
            # the destination tile itself is fine. Do not poison it in the world.
            dir_blocked = cur_map is not None and (
                cur_map.direction_blocked(cur[0], cur[1], direction)
                or cur_map.direction_blocked(tile[0], tile[1], OPPOSITE[direction]))
            if not dir_blocked and ctx.world is not None:
                ctx.world.note_blocked(st.map_name, (int(tile[0]), int(tile[1])))
            return "blocked", moved, 0, f"blocked walking {direction} to {tile} at ({st.x},{st.y})"
        moved += 1
    return "ok", moved, 0, f"walked {moved} tile(s)"


def _take_visible_fossil(ctx: SkillContext, st: GameStateV2) -> Optional[SkillOutcome]:
    """Take a live fossil object that is blocking navigation (Mt Moon B2F).

    The two fossils stand on the only corridor out of the fossil chamber, and the
    static pack keeps them in the object list rather than the collision grid, so
    paths plan straight through them, every walk returns BLOCKED, and
    ``note_blocked`` then poisons the corridor so the chamber loses all region
    edges (``no static route`` loops forever).  The real mechanic is to face the
    fossil and press A through the "Do you want the <name> FOSSIL?" prompt until
    the object disappears from RAM (its tile is then free).  Live
    ``visible_objects`` is the truth: the taken fossil leaves the list.

    Returns a running SkillOutcome (progress=True) when it walks to / takes a
    fossil, or None when there is no fossil object to take on this map.
    """
    fossils: List[Tuple[int, int]] = []
    for o in getattr(st, "visible_objects", None) or []:
        x = getattr(o, "x", None)
        y = getattr(o, "y", None)
        if x is None or y is None:
            continue
        if (str(getattr(o, "kind", "")).lower() == "fossil"
                or "fossil" in str(getattr(o, "script", "")).lower()):
            fossils.append((int(x), int(y)))
    if not fossils:
        return None
    cur = (int(st.x), int(st.y))
    map_name = st.map_name
    world = ctx.world

    def live_fossil_tiles(s: GameStateV2) -> Set[Tuple[int, int]]:
        out: Set[Tuple[int, int]] = set()
        for o in getattr(s, "visible_objects", None) or []:
            x, y = getattr(o, "x", None), getattr(o, "y", None)
            if x is None or y is None:
                continue
            if (str(getattr(o, "kind", "")).lower() == "fossil"
                    or "fossil" in str(getattr(o, "script", "")).lower()):
                out.add((int(x), int(y)))
        return out

    # Adjacent right now: face it and press A until the object disappears.
    for fx, fy in fossils:
        if abs(fx - cur[0]) + abs(fy - cur[1]) != 1:
            continue
        direction = _dir_between(cur, (fx, fy))
        if st.facing != direction:
            _, st = ctx.driver.press_and_wait([direction], hold_frames=10, release_frames=6, max_frames=24)
            ctx.state = st
            if st.in_battle or st.ui_screen != "OVERWORLD":
                return SkillOutcome("running", "interrupted while facing fossil",
                                    f"nav:fossil:{fx}:{fy}", progress=True, state=st)
        for _ in range(14):
            _, st = ctx.driver.tap_button("A", max_frames=90)
            ctx.state = st
            if st.in_battle:
                return SkillOutcome("running", "battle during fossil prompt",
                                    f"nav:fossil:{fx}:{fy}", progress=True, state=st)
            if (fx, fy) not in live_fossil_tiles(st):
                return SkillOutcome("running", f"took fossil at ({fx},{fy})",
                                    f"nav:fossil:{fx}:{fy}", progress=True, state=st)
        return SkillOutcome("running", f"fossil prompt at ({fx},{fy}) did not clear",
                            f"nav:fossil:{fx}:{fy}", state=st)

    # Not adjacent: walk to an adjacent tile of the nearest reachable fossil.
    avoid = _visible_object_avoid(st, world) - set(fossils)
    for fx, fy in sorted(fossils, key=lambda p: abs(p[0] - cur[0]) + abs(p[1] - cur[1])):
        adj = world.path_to_adjacent(map_name, cur, (fx, fy), avoid_warps=True,
                                     allow_distance_2=False, avoid=avoid)
        if adj is None or adj[0] is None:
            continue
        path = adj[0]
        if not path:
            return None
        out = _walk_tiles(ctx, path, limit=8)
        return SkillOutcome("running", f"walking to fossil ({fx},{fy}): {out[3]}",
                            f"nav:fossil:{fx}:{fy}",
                            progress=out[0] in ("ok", "map_changed"), state=ctx.state)
    return None


class NavigateSkill:
    name = "navigate"
    max_steps_budget = 600

    def __init__(self, target_map: str, target_xy: Optional[Tuple[int, int]] = None,
                 max_tiles_per_step: int = 8) -> None:
        self.target_map = target_map
        self.target_xy = target_xy
        self.max_tiles_per_step = max_tiles_per_step

    def step(self, ctx: SkillContext, _reroute_depth: int = 0) -> SkillOutcome:
        """Advance one navigation step toward the target map; postcondition: position or map advances along the static route, or the step is reported blocked."""
        st = ctx.state
        assert st is not None
        if not st.in_game:
            return SkillOutcome("blocked", "not in game", "nav:wait")
        if st.in_battle:
            return SkillOutcome("running", "battle interrupts navigation", f"nav:battle:{st.frame}", progress=True)
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", f"nav:ui:{st.ui_screen}")

        world = ctx.world
        cur_map = st.map_name
        if world.map(cur_map) is None:
            return SkillOutcome("failed", f"unknown map {cur_map!r} in static world", "nav:unknown")
        avoid = _visible_object_avoid(st, ctx.world)

        if cur_map == self.target_map:
            if self.target_xy is None or (st.x, st.y) == self.target_xy:
                return SkillOutcome("done", f"arrived at {cur_map}", "nav:arrived", done=True)
            path = _path_avoiding(world, cur_map, (st.x, st.y), self.target_xy, avoid,
                                  allow_goal_blocked=False, avoid_warps=True)
            if path is None and _clear_runtime_blocks(world, cur_map):
                avoid = _visible_object_avoid(st, ctx.world)
                path = _path_avoiding(world, cur_map, (st.x, st.y), self.target_xy, avoid,
                                      allow_goal_blocked=False, avoid_warps=True)
            if path is not None:
                return self._walk(ctx, path, f"walking to {self.target_xy}")
            # Target tile is in another region of this map (one-way ledges): fall through
            # to the region route, which may leave the map (e.g. Mt Moon cave) and come
            # back into the target's region.

        # Region-aware route: nodes are (map, tile region) so a one-way ledge wall or a
        # cave-linked map cannot produce a route the bot cannot walk (trace #6).
        route = world.find_region_route(cur_map, (st.x, st.y), self.target_map, self.target_xy)
        if route is None:
            rescue = _take_visible_fossil(ctx, st)
            if rescue is not None:
                return rescue
            if _clear_runtime_blocks(world, cur_map):
                avoid = _visible_object_avoid(st, ctx.world)
                route = world.find_region_route(cur_map, (st.x, st.y), self.target_map, self.target_xy)
            if route is None:
                return SkillOutcome("failed", f"no static route {cur_map} ({st.x},{st.y}) -> {self.target_map}",
                                    "nav:noroute", reason="no_route", required_state="route")
        if not route:
            rescue = _take_visible_fossil(ctx, st)
            if rescue is not None:
                return rescue
            return SkillOutcome("failed", f"no local path to {self.target_xy} on {cur_map}", "nav:nopath",
                                reason="no_local_path", required_state="route")
        edge = route[0]
        if edge.kind == "border":
            exits = []
            for ex in world.border_exits(cur_map, edge.direction):
                if world.region_of(cur_map, ex) != edge.from_region:
                    continue
                bd = world.border_dest(cur_map, edge.direction, ex)
                if bd is None or bd[0] != edge.to_map or world.region_of(bd[0], bd[1]) != edge.to_region:
                    continue
                exits.append(ex)
            if not exits:
                return SkillOutcome("failed", f"no passable {edge.direction} border on {cur_map}", "nav:noexit",
                                    reason="no_border_exit", required_state="route")
            best = self._nearest_exit(world, cur_map, (st.x, st.y), exits, avoid=avoid)
            if best is None and _clear_runtime_blocks(world, cur_map):
                avoid = _visible_object_avoid(st, ctx.world)
                best = self._nearest_exit(world, cur_map, (st.x, st.y), exits, avoid=avoid)
            if best is None:
                # Entering this border edge is sealed by map objects for the
                # live avoid set (every exit tile unreachable).  Reroute around
                # it when another region route exists; otherwise report fail.
                if _try_reroute_after_ban(world, edge, cur_map, st, self.target_map,
                                          self.target_xy, _reroute_depth):
                    return self.step(ctx, _reroute_depth + 1)
                rescue = _take_visible_fossil(ctx, st)
                if rescue is not None:
                    return rescue
                return SkillOutcome("failed", f"no path to {edge.direction} border tile on {cur_map}", "nav:noexitpath",
                                    reason="no_border_path", required_state="route")
            path, exit_xy = best
            if path:
                out = self._walk(ctx, path, f"walking to {edge.direction} exit {exit_xy}")
                if out.status != "done":
                    return out
                st = ctx.state
                assert st is not None
                if (st.x, st.y) != exit_xy:
                    return SkillOutcome("running", f"approaching exit {exit_xy}", f"nav:border:{cur_map}:{st.x}:{st.y}", progress=True, state=st)
            dx, dy = DIRS[edge.direction]
            from ..semantic_atlas import PathStep
            res = ctx.driver.walk_step(PathStep(edge.direction, (exit_xy[0] + dx, exit_xy[1] + dy)))
            ctx.state = res.state
            st2 = res.state
            if (st2.map_group, st2.map_num) != (st.map_group, st.map_num) or st2.map_name != cur_map:
                prog = st2.map_name == self.target_map
                return SkillOutcome("done" if prog and self.target_xy is None else "running",
                                    f"crossed {edge.direction} -> {st2.map_name}",
                                    f"nav:cross:{cur_map}:{edge.direction}", progress=True, state=st2,
                                    done=prog and self.target_xy is None)
            if res.reason == "BATTLE_STARTED" or st2.in_battle:
                return SkillOutcome("running", "battle started on border", "nav:borderbattle", progress=True, state=st2)
            return SkillOutcome("failed", f"border {edge.direction} blocked at {exit_xy} (reason {res.reason})",
                                f"nav:borderblocked:{cur_map}:{edge.direction}")

        if edge.kind == "warp":
            warp_xy = edge.warp_xy
            assert warp_xy is not None
            m = world.map(cur_map)
            assert m is not None
            if (st.x, st.y) == warp_xy:
                return self._trigger_warp(ctx, cur_map, warp_xy)
            warp_walkable = m.walkable(warp_xy[0], warp_xy[1])
            facing: Optional[str] = None

            def _warp_path() -> Optional[List[Tuple[int, int]]]:
                nonlocal facing
                if warp_walkable:
                    return _path_avoiding(world, cur_map, (st.x, st.y), warp_xy, avoid,
                                          allow_goal_blocked=True, avoid_warps=True)
                adj = world.path_to_adjacent(cur_map, (st.x, st.y), warp_xy, avoid_warps=True,
                                             allow_distance_2=False, avoid=avoid,
                                             fallback_without_avoid=False)
                facing = adj[1] if adj is not None else None
                return adj[0] if adj is not None else None

            path = _warp_path()
            if path is None and _clear_runtime_blocks(world, cur_map):
                avoid = _visible_object_avoid(st, ctx.world)
                path = _warp_path()
            if path is None:
                # The routed warp's local approach is sealed by map objects
                # (e.g. sleeping Snorlax + NPC in the only corridor).  If another
                # region route exists, ban this edge and take the detour; if
                # not, roll back and report the unreachable warp.
                if _try_reroute_after_ban(world, edge, cur_map, st, self.target_map,
                                          self.target_xy, _reroute_depth):
                    return self.step(ctx, _reroute_depth + 1)
                rescue = _take_visible_fossil(ctx, st)
                if rescue is not None:
                    return rescue
                return SkillOutcome("failed", f"warp {warp_xy} unreachable on {cur_map}", "nav:warpnopath",
                                    reason="no_warp_path", required_state="route")
            if path:
                out = self._walk(ctx, path, f"walking to warp {warp_xy} on {cur_map}")
                st2 = ctx.state
                assert st2 is not None
                if st2.map_name != cur_map:
                    prog = st2.map_name == self.target_map
                    return SkillOutcome("done" if prog and self.target_xy is None else "running",
                                        f"warp {warp_xy} -> {st2.map_name}", f"nav:warp:{cur_map}:{warp_xy}",
                                        progress=True, state=st2, done=prog and self.target_xy is None)
                if out.status == "failed":
                    return out
                if (st2.x, st2.y) != path[-1]:
                    return out
                st = st2
                if warp_walkable and (st.x, st.y) == warp_xy:
                    return self._trigger_warp(ctx, cur_map, warp_xy)
            if not warp_walkable:
                if facing and st.facing != facing:
                    _, s2 = ctx.driver.press_and_wait([facing], hold_frames=10, release_frames=6, max_frames=24)
                    ctx.state = s2
                    st = s2
                    if st.map_name != cur_map:
                        prog = st.map_name == self.target_map
                        return SkillOutcome("done" if prog and self.target_xy is None else "running",
                                            f"warp {warp_xy} -> {st.map_name}", f"nav:warp:{cur_map}:{warp_xy}",
                                            progress=True, state=st, done=prog and self.target_xy is None)
                # Step/press into the blocked door tile facing it.
                if facing:
                    from ..semantic_atlas import PathStep
                    res = ctx.driver.walk_step(PathStep(facing, warp_xy))
                    ctx.state = res.state
                    st = res.state
                    if st.map_name != cur_map:
                        prog = st.map_name == self.target_map
                        return SkillOutcome("done" if prog and self.target_xy is None else "running",
                                            f"warp {warp_xy} -> {st.map_name}", f"nav:warp:{cur_map}:{warp_xy}",
                                            progress=True, state=st, done=prog and self.target_xy is None)
                return self._trigger_warp(ctx, cur_map, warp_xy)
            return SkillOutcome("running", f"approaching warp {warp_xy}", f"nav:warp:{cur_map}:{st.x}:{st.y}",
                                progress=True, state=st)
        return SkillOutcome("failed", f"unsupported map edge {edge.kind}", "nav:badedge")

    def _nearest_exit(self, world: World, map_name: str, start: Tuple[int, int],
                      exits: List[Tuple[int, int]],
                      avoid: Optional[Set[Tuple[int, int]]] = None) -> Optional[Tuple[List[Tuple[int, int]], Tuple[int, int]]]:
        best: Optional[Tuple[int, List[Tuple[int, int]], Tuple[int, int]]] = None
        for ex in exits:
            p = _path_avoiding(world, map_name, start, ex, avoid or set())
            if p is None:
                continue
            if best is None or len(p) < best[0]:
                best = (len(p), p, ex)
        if best is None:
            return None
        return best[1], best[2]

    def _walk(self, ctx: SkillContext, path: List[Tuple[int, int]], label: str) -> SkillOutcome:
        st0 = ctx.state
        assert st0 is not None
        start_pos = (st0.x, st0.y)
        start_map = st0.map_name
        status, moved, _tiles, detail = _walk_tiles(ctx, path, limit=self.max_tiles_per_step)
        st = ctx.state
        assert st is not None
        rented = (st.map_name != start_map) or (st.x, st.y) != start_pos
        key = f"nav:{start_map}:{start_pos[0]}:{start_pos[1]}:{path[-1] if path else start_pos}"
        if status == "blocked":
            rescue = _take_visible_fossil(ctx, st)
            if rescue is not None:
                return rescue
            return SkillOutcome("failed", detail, key, progress=False, state=st)
        if status == "interrupt":
            return SkillOutcome("running", detail, key, progress=rented, state=st)
        if status in ("battle", "map_changed"):
            return SkillOutcome("running", detail, key, progress=True, state=st)
        # ok: either finished path or more to walk.
        last = path[-1] if path else start_pos
        if (st.x, st.y) == last:
            if self.target_map == st.map_name and (self.target_xy is None or (st.x, st.y) == self.target_xy):
                return SkillOutcome("done", f"arrived at {st.map_name}", key, progress=rented, done=True, state=st)
            return SkillOutcome("running", f"{label}: at {last}", key, progress=rented, state=st)
        return SkillOutcome("running", f"{label}: {moved} tile(s)", key, progress=rented, state=st)

    WARP_SETTLE_FRAMES = 90
    WARP_PRESS_SETTLE_FRAMES = 70

    @staticmethod
    def _warp_transitioning(s: GameStateV2) -> bool:
        """True once the screen left the stable overworld (fade, menu, dialogue, battle)."""
        return bool(s.in_battle) or s.ui_screen != "OVERWORLD" or bool(s.field_locked)

    def _warp_outcome(self, ctx: SkillContext, cur_map: str, warp_xy: Tuple[int, int],
                      st2: GameStateV2) -> SkillOutcome:
        ctx.state = st2
        prog = st2.map_name == self.target_map
        return SkillOutcome("done" if prog and self.target_xy is None else "running",
                            f"warped to {st2.map_name}", f"nav:warp:{cur_map}:{warp_xy}",
                            progress=True, state=st2, done=prog and self.target_xy is None)

    def _trigger_warp(self, ctx: SkillContext, cur_map: str, warp_xy: Tuple[int, int],
                      _depth: int = 1) -> SkillOutcome:
        """Walk-triggered warp settle: wait out the fade, never fail mid-transition.

        FRLG warp fades take ~60-90 frames; the old 30-frame wait declared ``warpfail``
        while the game was already fading (ui_screen OTHER_MENU), the next tick changed
        maps anyway, and the planner re-issued the same task forever (trace #6).
        """
        st = ctx.state
        assert st is not None
        before = (st.map_group, st.map_num)

        def _changed(s: GameStateV2) -> bool:
            return (s.map_group, s.map_num) != before or self._warp_transitioning(s)

        _, st2 = ctx.driver.wait_until(_changed, max_frames=self.WARP_SETTLE_FRAMES)
        if (st2.map_group, st2.map_num) != before:
            return self._warp_outcome(ctx, cur_map, warp_xy, st2)
        if self._warp_transitioning(st2):
            # Fade/menu/dialogue began: progress, and let the runner's overworld-screen
            # handler finish it; the map change is observed on a later tick.
            ctx.state = st2
            return SkillOutcome("running", f"warp transition on {cur_map} ({st2.ui_screen})",
                                f"nav:warpsettle:{cur_map}:{warp_xy}", progress=True, state=st2)
        # Standing on a warp tile that did not fire: the trigger is often the
        # direction the stairs/door is walked (e.g. PalletTown_PlayersHouse_2F stairs
        # at (10,2) only warp on DOWN; A and UP do nothing).  Try each button and
        # VERIFY the observed effect: map change / transition, or the player moved
        # off the tile (then re-approach from the observed position).
        before_xy = (st.x, st.y)
        m = ctx.world.map(cur_map) if ctx.world is not None else None

        def _check_press(st3: GameStateV2) -> Optional[SkillOutcome]:
            if (st3.map_group, st3.map_num) != before:
                return self._warp_outcome(ctx, cur_map, warp_xy, st3)
            if self._warp_transitioning(st3):
                ctx.state = st3
                return SkillOutcome("running", f"warp transition on {cur_map} ({st3.ui_screen})",
                                    f"nav:warpsettle:{cur_map}:{warp_xy}", progress=True, state=st3)
            if (st3.x, st3.y) != before_xy:
                # Moved off onto a neighbouring tile.  FRLG interiors list several
                # warp tiles for one doorway (PlayersHouse_1F (5,8) is plain floor;
                # (4,8) one step LEFT is the real exit).  If the tile we landed on
                # is itself a warp, try to trigger it here instead of handing back
                # to nav, which would just path back to the dead tile and ping-pong.
                new_xy = (st3.x, st3.y)
                if _depth > 0 and m is not None and m.warp_at(new_xy[0], new_xy[1]) is not None:
                    ctx.state = st3
                    return self._trigger_warp(ctx, cur_map, new_xy, _depth=_depth - 1)
                ctx.state = st3
                return SkillOutcome("running", f"moved off warp tile to ({st3.x},{st3.y}); re-approaching",
                                    f"nav:warpmove:{cur_map}:{warp_xy}", progress=True, state=st3)
            return None

        for btn in ("A", "DOWN", "UP", "LEFT", "RIGHT"):
            _, st3 = ctx.driver.tap_button(btn, predicate=_changed,
                                           max_frames=self.WARP_PRESS_SETTLE_FRAMES)
            out = _check_press(st3)
            if out is not None:
                return out

        # A 5-frame tap on a new facing only TURNS in FRLG; it does not step.  On the
        # fresh save facing east at PlayersHouse_1F (5,8), the tap loop above turned
        # through every direction and never reached the real exit warp at (4,8), so
        # the task reported warp_failed although the game was responsive (held DOWN
        # from (4,8) warps to PalletTown).  Re-try with a real walking hold, trying
        # the direction of an adjacent warp tile first.
        dirs = {"DOWN": (0, 1), "UP": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
        order = list(dirs)
        if m is not None:
            adj = [d for d in order if m.warp_at(st.x + dirs[d][0], st.y + dirs[d][1]) is not None]
            order = adj + [d for d in order if d not in adj]
        hold = getattr(ctx.driver.config, "walk_hold_frames", 12)
        rel = getattr(ctx.driver.config, "walk_release_frames", 4)
        for btn in order:
            _, st3 = ctx.driver.press_and_wait(
                [btn], predicate=_changed, hold_frames=hold, release_frames=rel,
                max_frames=self.WARP_PRESS_SETTLE_FRAMES,
            )
            out = _check_press(st3)
            if out is not None:
                return out
        return SkillOutcome("failed", f"warp at {warp_xy} did not transition", f"nav:warpfail:{cur_map}:{warp_xy}",
                            reason="warp_failed", required_state="route")


class BattleSkill:
    name = "battle"
    max_steps_budget = 400

    def __init__(self, intent: str = "fight", catch_species_id: Optional[int] = None,
                 allow_run: bool = False, trainee_slot: int = 0) -> None:
        self.intent = intent
        self.catch_species_id = catch_species_id
        self.allow_run = allow_run
        self.trainee_slot = int(trainee_slot or 0)
        self._trainee_attempted = False
        self._lead_split_done = False
        self.switches = 0
        self.switch_rejects: Set[int] = set()
        self.heal_fail = 0
        self.turns = 0
        self._last_heal_hp: Optional[int] = None
        self._steps = 0

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Execute one battle step; postcondition: advances RAM battle state or records heal/action failure."""
        st = ctx.state
        assert st is not None
        if not st.in_battle or st.battle is None:
            return SkillOutcome("done", "battle over", "battle:over", progress=True, done=True)
        self._steps += 1
        screen = st.ui_screen
        if screen in ("MOVE_LEARN_PROMPT", "MOVE_LEARN"):
            try:
                res = ctx.fsm("move_learn").decide("skip", None)
            except Exception as exc:
                return SkillOutcome("failed", f"move-learn skip failed: {exc}", f"battle:movelearn:{screen}")
            ctx.state = res.state
            return SkillOutcome("running", res.detail, f"battle:movelearn:{res.ok}", progress=res.ok, state=res.state)
        if screen == "NAMING":
            return SkillOutcome("running", "naming screen (runner handles)", "battle:naming")

        adv: Dict[str, Any] = {}
        if ctx.rom_ref is not None:
            try:
                from ..battle_advisor import FairPlayBattleAdvisor
                adv = FairPlayBattleAdvisor(ctx.rom_ref).build_advisory(st)
            except Exception:
                adv = {}

        # Decide intent for wild encounters: catch shiny/new/unowned species, flee others.
        intent = self.intent
        enemy = st.battle.visible_enemies[0] if st.battle.visible_enemies else None
        wild = st.battle.battle_type == "WILD"
        enemy_species = int(getattr(enemy, "species_id", 0) or 0) if enemy is not None else 0
        ledger = ctx.ledger
        balls = sum(b.qty for b in st.bag.poke_balls)
        has_balls = balls > 0
        party_room = len([p for p in st.party if not getattr(p, "is_egg", False)]) < 6
        owned = ledger.owned_species if ledger is not None else set()
        if wild and enemy is not None:
            if self.catch_species_id not in (None, 0) and enemy_species == int(self.catch_species_id):
                intent = "catch"
            elif enemy_species and enemy_species not in owned and has_balls and party_room:
                intent = "catch"          # new species discovered: catch it
            elif self.intent == "catch" and enemy_species in owned:
                intent = "flee" if self.allow_run else "fight"
            elif self.intent == "flee":
                intent = "flee"
        enemy_shiny = bool(ledger.enemy_shiny) if ledger is not None else False
        trainee_action: Optional[Dict[str, Any]] = None
        trainee_reason = ""
        active = self._active_mon(st)
        active_slot = int(getattr(active, "slot", 1) or 1) if active is not None else 1
        # Even-XP lead split (Barrett 2026-12-18): the weakest healthy mon leads
        # from the overworld; on the FIRST action of any battle switch to the
        # strongest healthy partner.  FRLG orders switch/item actions before all
        # moves (battle_main.c SetActionsAndBattlersTurnOrder), so the lead never
        # takes a hit, stays alive (Cmd_getexp skips HP==0 participants), and is
        # already in gSentPokesToOpponent -> it earns half the battle's EXP.
        if (screen == "BATTLE_ACTION" and not self._lead_split_done
                and self.turns == 0 and self.switches == 0 and intent != "flee"
                and active is not None and int(getattr(active, "hp", 0) or 0) > 0):
            strong = None
            active_level = int(getattr(active, "level", 0) or 0)
            for p in st.party:
                if getattr(p, "is_egg", False) or int(p.hp) <= 0:
                    continue
                if int(p.slot) == active_slot:
                    continue
                if int(p.level) <= active_level:
                    continue
                if strong is None or int(p.level) > int(strong.level):
                    strong = p
            if strong is not None and int(strong.level) >= active_level + 3:
                self._lead_split_done = True
                self._trainee_attempted = True
                trainee_action = {"tool": "battle_switch", "slot": int(strong.slot)}
                trainee_reason = (f"lead split: {active.species} L{active_level} -> "
                                  f"{strong.species} L{strong.level} (shared EXP)")
        if (trainee_action is None and self.trainee_slot and wild
                and not self._trainee_attempted and intent != "catch"
                and not enemy_shiny and enemy is not None
                and screen == "BATTLE_ACTION" and active_slot != self.trainee_slot):
            # Fallback when the overworld lead swap could not run: bring the
            # weakest healthy member in once the wild mon is chipped to <= 35% HP.
            enemy_hp = float(getattr(enemy, "hp_pct", 100) or 100)
            if enemy_hp <= 35.0:
                trainee = next((p for p in st.party if int(p.slot) == self.trainee_slot), None)
                # Only switch the weak trainee in when the wild is within the
                # low-level band (<= trainee+1): never drag a L5 Weedle into a
                # Route5/Route6/Diglett transit battle just because the lead
                # chipped the foe below 35%.
                enemy_level = int(getattr(enemy, "level", 0) or 0)
                if (trainee is not None and int(trainee.hp) > 0
                        and (enemy_level <= 0 or enemy_level <= int(trainee.level) + 1)):
                    trainee_action = {"tool": "battle_switch", "slot": self.trainee_slot}
                    trainee_reason = (f"even-train: switch in weakest {trainee.species} "
                                      f"L{trainee.level} for EXP")
        if trainee_action is not None:
            action, reason = trainee_action, trainee_reason
            self._trainee_attempted = True
        else:
            action, reason = choose_battle_action(
                st, adv, intent=intent,
                catch_species_id=self.catch_species_id,
                switch_count=self.switches,
                heal_item_blocked=self.heal_fail > 0,
                allow_run=self.allow_run or intent in ("flee",),
                enemy_shiny=enemy_shiny,
                excluded_slots=self.switch_rejects,
            )
        tool = action.get("tool", "")
        ok, detail = self._execute(ctx, st, action)
        new_state = ctx.state
        assert new_state is not None
        if tool == "battle_use_item":
            active = self._active_mon(new_state) or self._active_mon(st)
            hp = int(getattr(active, "hp", 0)) if active is not None else 0
            if not ok or (self._last_heal_hp is not None and hp <= self._last_heal_hp):
                self.heal_fail += 1
            else:
                self.heal_fail = 0
            self._last_heal_hp = hp
        if tool == "battle_switch":
            self.switches += 1
        if tool == "battle_move":
            self.turns += 1
        action_key = f"battle:{tool}:{action.get('slot', action.get('item_id', action.get('button', '')))}"
        return SkillOutcome("running" if new_state.in_battle else "done",
                            f"{tool}: {detail} ({reason})", action_key,
                            progress=ok, state=new_state, done=not new_state.in_battle)

    @staticmethod
    def _active_mon(st: GameStateV2):
        if not st.party:
            return None
        if st.battle and getattr(st.battle, "own_battlers", None):
            b0 = st.battle.own_battlers[0]
            if int(getattr(b0, "hp", -1)) <= 0:
                return b0
        slot = st.battle.active_own_slots[0] if (st.battle and st.battle.active_own_slots) else 1
        if 1 <= slot <= len(st.party):
            return st.party[slot - 1]
        return st.party[0]

    @staticmethod
    def _active_fainted(st: GameStateV2) -> bool:
        if st.battle and getattr(st.battle, "own_battlers", None):
            try:
                return int(st.battle.own_battlers[0].hp) <= 0
            except Exception:
                pass
        mon = BattleSkill._active_mon(st)
        return mon is None or int(getattr(mon, "hp", 0) or 0) <= 0

    def _execute(self, ctx: SkillContext, st: GameStateV2, action: Dict[str, Any]) -> Tuple[bool, str]:
        tool = action.get("tool")
        try:
            if tool == "battle_continue":
                prev = st.dialogue
                _, st2 = ctx.driver.tap_button("A", max_frames=45)
                ctx.state = st2
                # Compare screen/dialogue only: st2.frame always advanced, which made
                # every dry A look like progress and hid stuck battle text.
                return (st2.ui_screen != st.ui_screen or st2.dialogue != prev), "advanced battle text"
            bf = ctx.fsm("battle")
            if tool == "battle_move":
                res = bf.execute_move(int(action["slot"]), target_index=0)
            elif tool == "battle_struggle":
                res = bf.execute_struggle()
            elif tool == "battle_switch":
                slot = int(action["slot"])
                expected = st.party[slot - 1] if 1 <= slot <= len(st.party) else None
                res = bf.execute_switch(slot, expected_mon=expected)
                if getattr(res, "status", "") == "REJECTED":
                    # Remember the game's own refusal so the policy picks another slot
                    # instead of re-selecting this one for the rest of the battle.
                    self.switch_rejects.add(slot)
                    return False, str(res.detail)
            elif tool == "battle_run":
                res = bf.execute_run()
            elif tool == "cancel_switch":
                # A forced-switch menu ignores B: decide from the game's own party-menu
                # action byte (SEND_OUT) or battler HP BEFORE any B press. Optional menus
                # cancel with B; the predicate must require leaving PARTY_MENU.
                from ..menu_fsms import PartyMenuActuator
                forced_menu = PartyMenuActuator.is_forced_menu(st)
                if self._active_fainted(st) or forced_menu:
                    # The fainted active mon has hp 0, so hp>0 already excludes it; do not
                    # exclude active_own_slots (stale right after the game's faint swap).
                    cands = [p for p in st.party
                             if p.hp > 0 and not getattr(p, "is_egg", False)
                             and int(p.slot) not in self.switch_rejects]
                    if cands:
                        tgt = max(cands, key=lambda p: (p.level, p.hp, -p.slot))
                        res = bf.execute_switch(tgt.slot, expected_mon=tgt)
                        ctx.state = res.state
                        if getattr(res, "status", "") == "REJECTED":
                            self.switch_rejects.add(int(tgt.slot))
                            rest = [c for c in cands if int(c.slot) != int(tgt.slot)]
                            if rest:
                                tgt2 = max(rest, key=lambda p: (p.level, p.hp, -p.slot))
                                res = bf.execute_switch(tgt2.slot, expected_mon=tgt2)
                                ctx.state = res.state
                                return res.ok, f"forced switch to slot {tgt2.slot} ({tgt2.species})"
                            return False, str(res.detail)
                        return res.ok, f"forced switch to slot {tgt.slot} ({tgt.species})"
                    ctx.state = st
                    return False, "forced switch with no healthy bench mon (battle end)"
                _, s2 = ctx.driver.tap_button(
                    "B",
                    predicate=lambda s: s.ui_screen != "PARTY_MENU",
                    max_frames=90,
                )
                if s2.ui_screen == "PARTY_MENU":
                    ctx.state = s2
                    return False, "B did not leave PARTY_MENU"
                ctx.state = s2
                return True, "cancelled switch"
            elif tool == "battle_catch":
                bf.ensure_action_menu()
                res = ctx.fsm("bag").use_item("poke_balls", int(action["ball_item_id"]))
            elif tool == "battle_use_item":
                bf.ensure_action_menu()
                iid = int(action["item_id"])
                pocket = "berry_pouch" if any(it.item_id == iid for it in st.bag.berry_pouch) else "items"
                res = ctx.fsm("bag").use_item(pocket, iid, target_slot=int(action.get("target_slot", 1)))
            else:
                return False, f"unhandled battle action {tool!r}"
            ctx.state = res.state
            return bool(res.ok), str(res.detail)
        except Exception as exc:
            return False, f"battle action {tool} raised {type(exc).__name__}: {exc}"


class HealSkill:
    name = "heal"
    max_steps_budget = 400

    def __init__(self, heal_map: str = "") -> None:
        self.heal_map = heal_map
        self.attempts = 0
        self._nav: Optional[NavigateSkill] = None

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance the heal skill; postcondition: party HP and status restored in RAM, or blocked/failed with a reason."""
        st = ctx.state
        assert st is not None
        if not st.in_game or st.in_battle:
            return SkillOutcome("running", "waiting for overworld", "heal:wait")
        if not party_needs_healing(st, ctx.ledger):
            return SkillOutcome("done", "party healthy", "heal:done", progress=True, done=True)
        heal_map = self.heal_map or ctx.world.heal_map_for(st.map_name)
        if not heal_map:
            return SkillOutcome("failed", "no known heal map", "heal:none")
        if st.map_name != heal_map:
            if self._nav is None or self._nav.target_map != heal_map:
                self._nav = NavigateSkill(heal_map)
            return _nav_progress(self._nav.step(ctx))
        nurses = ctx.world.heal_npcs.get(heal_map, [])
        if not nurses:
            return SkillOutcome("failed", f"no nurse data for {heal_map}", "heal:nonurse")
        st = ctx.state
        assert st is not None
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "heal:ui")
        nurse = nurses[0]
        target = (int(nurse["x"]), int(nurse["y"]))
        if st.map_name != heal_map:
            return SkillOutcome("running", "navigating", "heal:nav")
        adj = ctx.world.path_to_adjacent(heal_map, (st.x, st.y), target, avoid_warps=True,
                                         avoid=_visible_object_avoid(st, ctx.world))
        if adj is None:
            return SkillOutcome("failed", f"nurse {target} unreachable on {heal_map}", "heal:nopath")
        path, face = adj
        if path:
            out = _walk_tiles(ctx, path, limit=8)
            if ctx.state is not None and ctx.state.in_battle:
                return SkillOutcome("running", "battle en route to healer", "heal:battle", progress=True, state=ctx.state)
            return SkillOutcome("running", f"walking to nurse: {out[3]}", f"heal:walk:{st.x}:{st.y}",
                                progress=out[0] in ("ok", "map_changed"), state=ctx.state)
        if st.facing != face:
            _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
            ctx.state = s2
        try:
            res, _ = ctx.fsm("heal").heal_facing_healer()
        except Exception as exc:
            return SkillOutcome("failed", f"heal FSM error: {exc}", "heal:fsm")
        ctx.state = res.state
        if res.ok:
            return SkillOutcome("done", res.detail, "heal:ok", progress=True, done=True, state=res.state)
        self.attempts += 1
        if self.attempts >= 2:
            return SkillOutcome("failed", f"heal failed twice: {res.detail}", f"heal:fail:{self.attempts}", state=res.state)
        return SkillOutcome("running", f"heal attempt failed: {res.detail}", f"heal:retry:{self.attempts}", state=res.state)


class ShopSkill:
    name = "shop"
    max_steps_budget = 300

    def __init__(self, map_name: str, purchases: Tuple[Tuple[int, int], ...]) -> None:
        self.map_name = map_name
        self.purchases = list(purchases)
        self._nav: Optional[NavigateSkill] = None
        self._done_items = 0

    @staticmethod
    def _item_price(ctx: SkillContext, item_id: int) -> int:
        price_info = getattr(ctx.rom_ref, "items", {}).get(item_id) if ctx.rom_ref is not None else None
        return int(getattr(price_info, "price", 0) or 0) if price_info is not None else 0

    def _exit_if_open(self, ctx: SkillContext, st: GameStateV2) -> GameStateV2:
        if st.ui_screen == "BUY_MENU":
            res = ctx.fsm("shop").exit_shop()
            ctx.state = res.state
            return res.state
        return st

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance the shop skill; postcondition: money decreases by price*qty and pocket item quantity increases, or refused."""
        st = ctx.state
        assert st is not None
        if st.in_battle:
            return SkillOutcome("running", "battle interrupts shopping", "shop:battle")
        if self._nav is None:
            self._nav = NavigateSkill(self.map_name)

        if self._done_items >= len(self.purchases):
            st = self._exit_if_open(ctx, st)
            if st.ui_screen == "OVERWORLD":
                return SkillOutcome("done", "purchases complete", "shop:done", progress=True, done=True, state=st)
            return SkillOutcome("running", f"leaving shop ({st.ui_screen})", "shop:exit", state=st)

        item_id, qty = self.purchases[self._done_items]
        price = self._item_price(ctx, item_id)
        money = int(st.progression.money)
        # Affordability is a precondition, not a purchase attempt: with $196 cash
        # and a $200 Poke Ball, qty=max(1, 196//200)=1 still entered the mart,
        # hit "You don't have enough money.", and the BUY_MENU stale dialogue
        # looped A forever.  Refuse cleanly before walking/opening the shop and
        # leave any already-open buy menu.
        if price > 0 and money < price:
            st = self._exit_if_open(ctx, st)
            return SkillOutcome(
                "failed",
                f"cannot afford item_id {item_id}: price {price}, money {money}",
                f"shop:insufficient:{item_id}",
                reason="insufficient_money", required_state="money", state=st,
            )

        if st.map_name != self.map_name:
            return _nav_progress(self._nav.step(ctx))
        if st.ui_screen != "BUY_MENU" and (st.ui_screen != "OVERWORLD" or st.field_locked):
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "shop:ui")
        m = ctx.world.map(self.map_name)
        clerks = [o for o in (m.objects if m else []) if "CLERK" in o.graphics.upper() or "clerk" in o.script.lower()]
        if not clerks:
            return SkillOutcome("failed", f"no clerk on {self.map_name}", "shop:noclerk")
        clerk = clerks[0]
        if st.ui_screen != "BUY_MENU":
            adj = ctx.world.path_to_adjacent(self.map_name, (st.x, st.y), (clerk.x, clerk.y), avoid_warps=True,
                                             avoid=_visible_object_avoid(st, ctx.world))
            if adj is None:
                return SkillOutcome("failed", f"clerk unreachable on {self.map_name}", "shop:nopath")
            path, face = adj
            if path:
                status, moved, _n, detail = _walk_tiles(ctx, path, limit=8)
                return SkillOutcome("running", f"walking to clerk: {detail}", f"shop:walk:{st.x}:{st.y}",
                                    progress=status in ("ok", "map_changed"), state=ctx.state)
            if st.facing != face:
                _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
                ctx.state = s2
                st = s2
            res = ctx.fsm("shop").open_buy_menu_facing_clerk()
            ctx.state = res.state
            s2 = res.state
            if not res.ok and s2.ui_screen != "OVERWORLD":
                return SkillOutcome("running", res.detail, "shop:open", progress=res.ok, state=s2)
            if s2.ui_screen != "BUY_MENU":
                return SkillOutcome("failed", f"could not open buy menu: {res.detail}", "shop:openfail", state=s2)
            return SkillOutcome("running", "BUY_MENU open", "shop:opened", progress=True, state=s2)

        st = ctx.driver.decoder.read_state()
        if price > 0:
            qty = min(qty, 10, int(st.progression.money) // price)
            if qty < 1:
                st = self._exit_if_open(ctx, st)
                return SkillOutcome("failed", f"cannot afford item_id {item_id}: price {price}, money {st.progression.money}",
                                    f"shop:insufficient:{item_id}", reason="insufficient_money",
                                    required_state="money", state=st)
        res = ctx.fsm("shop").buy_item(item_id, qty)
        ctx.state = res.state
        if res.ok:
            self._done_items += 1
            if self._done_items >= len(self.purchases):
                res2 = ctx.fsm("shop").exit_shop()
                ctx.state = res2.state
                return SkillOutcome("done", f"bought {item_id} x{qty}; {res2.detail}", "shop:bought",
                                    progress=True, done=True, state=res2.state)
            return SkillOutcome("running", f"bought {item_id} x{qty}", f"shop:bought:{self._done_items}",
                                progress=True, state=res.state)
        return SkillOutcome("failed", f"shop_buy {item_id} x{qty} failed: {res.detail}", f"shop:fail:{item_id}", state=res.state)


def party_knows_cut(state: Any) -> bool:
    """True when any party mon currently knows the move Cut."""
    try:
        for p in (getattr(state, "party", None) or []):
            for mv in (getattr(p, "moves", None) or []):
                if str(mv).strip().lower() == "cut":
                    return True
    except Exception:
        pass
    return False


def find_hm01(state: Any) -> Optional[Tuple[str, int]]:
    """Return (bag pocket, item_id) for HM01 Cut if held, else None."""
    try:
        bag = getattr(state, "bag", None)
        for pocket in ("tm_case", "items", "key_items", "poke_balls", "berry_pouch"):
            for it in (getattr(bag, pocket, None) or []):
                nm = str(getattr(it, "name", "") or "").strip().lower()
                if int(getattr(it, "qty", 0) or 0) > 0 and ("hm01" in nm or nm in ("hm01 cut", "cut hm", "hm cut")):
                    return pocket, int(getattr(it, "item_id", 0) or 0)
    except Exception:
        pass
    return None


class QuestSkill:
    """Small deterministic story-quest runner (currently Bill's S.S. Ticket).

    The Cerulean City map script parks the policeman on the House2 door approach
    (30,12) (and Slowbro/Lass on the south path) until FLAG_GOT_SS_TICKET is set,
    so Route5 is physically unreachable before Bill hands over the S.S. Ticket.
    Bill's scene is a fixed three-step interaction: talk to Clefairy Bill at Sea
    Cottage, run the PC while he is in the teleporter, then talk to Bill again.
    Live visible_objects gfx ids are the stage signal; the S.S. Ticket key item is
    the completion proof.
    """

    name = "quest"
    max_steps_budget = 2000
    COTTAGE = "Route25_SeaCottage"
    CLEFAIRY_GFX = 113
    BILL_GFX = 73
    COMPUTER_SIGN = (4, 5)
    COMPUTER_STAND = (4, 6)

    def __init__(self, quest_id: str) -> None:
        self.quest_id = str(quest_id)
        self._nav: Optional[NavigateSkill] = None

    @staticmethod
    def _has_ticket(st: GameStateV2) -> bool:
        try:
            return any("ticket" in str(getattr(it, "name", "")).lower()
                       for it in (st.bag.key_items or []))
        except Exception:
            return False

    def step(self, ctx: SkillContext) -> SkillOutcome:
        st = ctx.state
        assert st is not None
        if self.quest_id == "hm_cut":
            return self._step_hm_cut(ctx, st)
        if self.quest_id != "bill_ss_ticket":
            return SkillOutcome("failed", f"unknown quest {self.quest_id!r}", "quest:unknown")
        if self._has_ticket(st):
            return SkillOutcome("done", "S.S. Ticket obtained", "quest:bill:ticket", progress=True, done=True)
        if st.in_battle:
            return SkillOutcome("running", "battle interrupts quest", "quest:battle")
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "quest:ui")
        if st.map_name != self.COTTAGE:
            if self._nav is None or self._nav.target_map != self.COTTAGE:
                self._nav = NavigateSkill(self.COTTAGE)
            return _nav_progress(self._nav.step(ctx))

        avoid = _visible_object_avoid(st, ctx.world)
        bill = None
        for o in getattr(st, "visible_objects", None) or []:
            if int(getattr(o, "gfx_id", 0) or 0) in (self.CLEFAIRY_GFX, self.BILL_GFX):
                bill = o
                break
        if bill is not None:
            target = (int(bill.x), int(bill.y))
            st = ctx.state
            assert st is not None
            if abs(st.x - target[0]) + abs(st.y - target[1]) == 1:
                face = _dir_between((st.x, st.y), target)
                # The shared decoder's facing field can stay stale (DOWN) after
                # turns; trust a real directional press to turn toward the NPC
                # (the occupied tile blocks the step) then press A in one tick
                # keyed by the talk itself, not by the decoded facing equality.
                _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
                ctx.state = s2
                _, s3 = ctx.driver.tap_button("A", max_frames=45)
                ctx.state = s3
                return SkillOutcome("running", "talking to Bill", "quest:bill:talk",
                                    progress=True, state=s3)
            adj = ctx.world.path_to_adjacent(
                self.COTTAGE, (st.x, st.y), target, avoid_warps=True,
                avoid=avoid, fallback_without_avoid=False,
            )
            if adj is None:
                return SkillOutcome("failed", f"Bill at {target} unreachable on {self.COTTAGE}",
                                    "quest:bill:nopath")
            path, _face = adj
            status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
            return SkillOutcome("running", f"walking to Bill: {detail}",
                                f"quest:bill:walk:{st.x}:{st.y}",
                                progress=status in ("ok", "map_changed"), state=ctx.state)

        # No Bill/Clefairy visible: Bill is in the teleporter; use the PC sign.
        st = ctx.state
        assert st is not None
        stand = self.COMPUTER_STAND
        if (st.x, st.y) == stand:
            # Press UP (turns; the sign wall blocks stepping) then A; do not
            # wait on dec.facing, which can stay stale after a turn.
            _, s2 = ctx.driver.press_and_wait(["UP"], hold_frames=10, release_frames=6, max_frames=24)
            ctx.state = s2
            _, s3 = ctx.driver.tap_button("A", max_frames=45)
            ctx.state = s3
            return SkillOutcome("running", "using Bill's PC", "quest:pc:use", progress=True, state=s3)
        path = _path_avoiding(ctx.world, self.COTTAGE, (st.x, st.y), stand, avoid,
                              allow_goal_blocked=False, avoid_warps=True)
        if path is None:
            path = _path_avoiding(ctx.world, self.COTTAGE, (st.x, st.y), stand, set(),
                                  allow_goal_blocked=False, avoid_warps=True)
        if path is None:
            return SkillOutcome("failed", f"Bill's PC stand {stand} unreachable on {self.COTTAGE}",
                                "quest:pc:nopath")
        status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
        return SkillOutcome("running", f"walking to Bill's PC: {detail}",
                            f"quest:pc:walk:{st.x}:{st.y}",
                            progress=status in ("ok", "map_changed"), state=ctx.state)


    # ----- quest id=hm_cut: HM01 Cut from the S.S. Anne captain + teach it ----
    HM_CAPTAIN_MAP = "SSAnne_CaptainsOffice"
    HM_CAPTAIN = (5, 4)
    CUT_LEARN_PREF = ("raticate", "rattata", "beedrill", "pidgeotto", "pidgey",
                      "butterfree", "blastoise", "wartortle", "squirtle", "jigglypuff")
    WEAK_FORGET = (
        "tail whip", "string shot", "harden", "withdraw", "sand-attack",
        "defense curl", "sing", "disable", "growl", "leer", "focus energy",
        "bubble", "poison sting", "tackle", "quick attack",
    )

    def _pick_teach_slot(self, st: GameStateV2) -> Optional[int]:
        party = list(getattr(st, "party", None) or [])
        tried = getattr(self, "_cut_tried_slots", None)
        if tried is None:
            tried = self._cut_tried_slots = set()
        ranked = []
        for p in party:
            if getattr(p, "is_egg", False):
                continue
            sp = str(getattr(p, "species", "") or "").strip().lower()
            if sp in self.CUT_LEARN_PREF:
                rank = self.CUT_LEARN_PREF.index(sp)
            else:
                rank = len(self.CUT_LEARN_PREF) + 1
            slot = int(getattr(p, "slot", 0) or 0)
            if slot in tried:
                continue
            ranked.append((rank, slot))
        ranked.sort()
        return ranked[0][1] if ranked else None

    @classmethod
    def _forget_slot_for(cls, p: Any) -> Optional[int]:
        moves = [str(m) for m in (getattr(p, "moves", None) or [])]
        if len(moves) < 4:
            return None
        low = [m.strip().lower() for m in moves]
        for weak in cls.WEAK_FORGET:
            if weak in low:
                return low.index(weak) + 1
        return 1

    def _step_hm_cut(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        if party_knows_cut(st):
            return SkillOutcome("done", "HM Cut taught (party knows Cut)", "quest:cut:done",
                                progress=True, done=True, state=st)
        if st.in_battle:
            return SkillOutcome("running", "battle interrupts quest", "quest:cut:battle", state=st)
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "quest:cut:ui", state=st)
        hm = find_hm01(st)
        if hm is None:
            # Walk to the S.S. Anne captain and talk: he hands over HM01 Cut
            # (rival / ship events along the way are handled by the engine's
            # battle & modal handlers).
            if st.map_name != self.HM_CAPTAIN_MAP:
                if self._nav is None or self._nav.target_map != self.HM_CAPTAIN_MAP:
                    self._nav = NavigateSkill(self.HM_CAPTAIN_MAP)
                return _nav_progress(self._nav.step(ctx))
            target = self.HM_CAPTAIN
            if abs(int(st.x) - target[0]) + abs(int(st.y) - target[1]) == 1:
                face = _dir_between((int(st.x), int(st.y)), target)
                _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
                ctx.state = s2
                _, s3 = ctx.driver.tap_button("A", max_frames=45)
                ctx.state = s3
                return SkillOutcome("running", "talking to the S.S. Anne captain", "quest:cut:talk",
                                    progress=True, state=s3)
            avoid = _visible_object_avoid(st, ctx.world) - {target}
            adj = ctx.world.path_to_adjacent(
                self.HM_CAPTAIN_MAP, (int(st.x), int(st.y)), target,
                avoid_warps=True, avoid=avoid, fallback_without_avoid=True,
            )
            if adj is None:
                adj = ctx.world.path_to_adjacent(
                    self.HM_CAPTAIN_MAP, (int(st.x), int(st.y)), target, avoid_warps=True,
                )
            if adj is None:
                return SkillOutcome("failed", f"captain {target} unreachable on {self.HM_CAPTAIN_MAP}",
                                    "quest:cut:nopath", reason="no_local_path", required_state="route")
            path, _face = adj
            status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
            return SkillOutcome("running", f"walking to captain: {detail}",
                                f"quest:cut:walk:{st.x}:{st.y}",
                                progress=status in ("ok", "map_changed"), state=ctx.state)

        # HM01 held: teach it to a Cut learner (forgetting a weak status move if full)
        pocket, item_id = hm
        slot = self._pick_teach_slot(st)
        if slot is None:
            return SkillOutcome("failed", "no remaining party mon candidate can learn Cut",
                                "quest:cut:nolearn", reason="cut_learn", required_state="overworld")
        mon = next((p for p in (st.party or []) if int(getattr(p, "slot", 0) or 0) == slot), None)
        forget = self._forget_slot_for(mon) if mon is not None else None
        res = ctx.fsm("bag").use_item(pocket, int(item_id), target_slot=int(slot),
                                      replace_move_slot=forget)
        try:
            st2 = ctx.driver.decoder.read_state()
            ctx.state = st2
        except Exception:
            st2 = st
        if party_knows_cut(st2):
            return SkillOutcome("done", f"HM Cut taught to party slot {slot}", "quest:cut:done",
                                progress=True, done=True, state=st2)
        if res.ok and st2.ui_screen == "OVERWORLD" and not st2.field_locked:
            # The mon refused the HM (not compatible / no effect): try the next one.
            self._cut_tried_slots.add(slot)
            return SkillOutcome("running", f"HM Cut had no effect on party slot {slot}; trying another mon",
                                f"quest:cut:retry:{slot}", progress=True, state=st2)
        if not res.ok:
            return SkillOutcome("running", f"teaching Cut: {res.detail}", "quest:cut:teach",
                                state=st2)
        return SkillOutcome("running", "learning Cut (move UI)", "quest:cut:learn", state=st2)


class CutTreeSkill:
    """Use a Cut-knowing party mon on a pack CutTree object, then verify by
    stepping onto the freed tile and record it in World.cut_trees."""

    name = "cut_tree"
    max_steps_budget = 500

    def __init__(self, map_name: str, x: int, y: int) -> None:
        self.map_name = str(map_name)
        self.tree = (int(x), int(y))
        self._nav: Optional[NavigateSkill] = None
        self._talked = False

    def step(self, ctx: SkillContext) -> SkillOutcome:
        st = ctx.state
        assert st is not None
        world = ctx.world
        if not party_knows_cut(st):
            return SkillOutcome("failed", "no party mon knows Cut", "cut:nocut",
                                reason="cut_move", required_state="cut_move")
        if world.is_cut_tree(self.map_name, self.tree):
            return SkillOutcome("done", f"Cut tree {self.map_name}{self.tree} already gone",
                                "cut:done", progress=True, done=True, state=st)
        if st.in_battle:
            return SkillOutcome("running", "battle interrupts cutting", "cut:battle", state=st)
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "cut:ui", state=st)
        if st.map_name != self.map_name:
            # Navigate to an adjacent tile that is reachable from here (the
            # target map may span several regions split by one-way ledges or
            # cut trees); fall back to the bare map when none is found.
            approach = None
            m = world.map(self.map_name)
            if m is not None:
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    ax, ay = self.tree[0] + dx, self.tree[1] + dy
                    if not m.walkable(ax, ay):
                        continue
                    if world.find_region_route(st.map_name, (int(st.x), int(st.y)),
                                               self.map_name, (ax, ay)) is not None:
                        approach = (ax, ay)
                        break
            if (self._nav is None or self._nav.target_map != self.map_name
                    or getattr(self._nav, "target_xy", None) != approach):
                self._nav = NavigateSkill(self.map_name, target_xy=approach)
            return _nav_progress(self._nav.step(ctx))
        dist = abs(int(st.x) - self.tree[0]) + abs(int(st.y) - self.tree[1])
        if dist == 1:
            face = _dir_between((int(st.x), int(st.y)), self.tree)
            if not self._talked:
                _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
                ctx.state = s2
                _, s3 = ctx.driver.tap_button("A", max_frames=45)
                ctx.state = s3
                self._talked = True
                return SkillOutcome("running", "talking to the cuttable tree (YES + message)",
                                    "cut:talk", progress=True, state=s3)
            # Script finished (field unlocked): verify by stepping onto the tile.
            from ..semantic_atlas import PathStep
            res = ctx.driver.walk_step(PathStep(face, self.tree))
            ctx.state = res.state
            if (int(res.state.x), int(res.state.y)) == self.tree:
                world.mark_cut_tree(self.map_name, self.tree)
                return SkillOutcome("done", f"Cut tree at {self.map_name}{self.tree} removed",
                                    "cut:done", progress=True, done=True, state=res.state)
            self._talked = False
            return SkillOutcome("running", f"tree still blocks {self.tree}; asking Cut again",
                                "cut:retry", state=res.state)
        avoid = _visible_object_avoid(st, world)
        adj = world.path_to_adjacent(self.map_name, (int(st.x), int(st.y)), self.tree,
                                     avoid_warps=True, avoid=avoid, fallback_without_avoid=True)
        if adj is None:
            adj = world.path_to_adjacent(self.map_name, (int(st.x), int(st.y)), self.tree,
                                         avoid_warps=True)
        if adj is None:
            return SkillOutcome("failed", f"Cut tree {self.tree} unreachable on {self.map_name}",
                                "cut:nopath", reason="no_local_path", required_state="route")
        path, _face = adj
        status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
        return SkillOutcome("running", f"walking to Cut tree: {detail}",
                            f"cut:walk:{st.x}:{st.y}",
                            progress=status in ("ok", "map_changed"), state=ctx.state)


_VERMILION_CAN_TILES = {cid: (1 + 2 * ((cid - 1) % 5), 10 + 2 * ((cid - 1) // 5))
                        for cid in range(1, 16)}


def _vermilion_can_neighbors(cid: int) -> List[int]:
    """Grid neighbours (right, left, down, up) of trash can ``cid`` 1..15."""
    col, row = (cid - 1) % 5, (cid - 1) // 5
    out: List[int] = []
    for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c, r = col + dc, row + dr
        if 0 <= c < 5 and 0 <= r < 3:
            out.append(r * 5 + c + 1)
    return out


_VERMILION_CAN_NEIGHBORS = {cid: _vermilion_can_neighbors(cid) for cid in range(1, 16)}


def _classify_vermilion_can_message(text: str) -> str:
    """Classify the gym trash-can sign message (pret/pokefirered texts)."""
    t = (text or "").lower()
    if "second electric lock" in t:
        return "second"
    if "locks were reset" in t or "electric locks were reset" in t:
        return "reset"
    if "first electric lock" in t or "switch under the trash" in t:
        return "first"
    if "only trash here" in t:
        return "nope"
    return ""


class ChallengeSkill:
    name = "challenge"
    max_steps_budget = 500

    def __init__(self, trainer_id: int, map_name: str, kind: str = "gym", order: int = 0) -> None:
        self.trainer_id = int(trainer_id)
        self.map_name = map_name
        self.kind = kind
        self.order = order
        self._nav: Optional[NavigateSkill] = None
        self.talks = 0
        # Vermilion gym trash-can switch puzzle state (see _vermilion_puzzle).
        self._pz_phase: Optional[str] = None
        self._pz_queue: List[int] = []
        self._pz_first = 0
        self._pz_empty = 0
        self._pz_nopes = 0
        self._pz_rescans = 0
        self._pz_solved = False

    @staticmethod
    def open_beams_if_gym_cleared(world: Any, ledger: Any) -> bool:
        """Re-open the Vermilion gym beam tiles when the badge/puzzle is done.

        A process restart loads the static collision pack where the electric
        beams are on-state walls.  After the puzzle is solved (or Lt. Surge is
        beaten) the floor stays open in-game, so the router must match or the
        bot is sealed in the back room ("no static route ... -> outside").
        """
        try:
            badges = set(getattr(ledger, "badges", None) or [])
            cleared = "Thunder" in badges or bool(
                getattr(ledger, "trainer_defeated", lambda _i: False)(416))
        except Exception:
            cleared = False
        if cleared:
            ChallengeSkill._open_vermilion_beams(world)
        return cleared

    @staticmethod
    def _open_vermilion_beams(world: Any) -> None:
        """Treat the solved gym electric beams (row 6-7, x 3..7) as floor.

        The static map pack was built from the on-state metatiles; SetBeamsOff
        turns them into walkable floor tiles (collision 0).
        """
        m = world.maps.get("VermilionCity_Gym")
        if m is None:
            return
        changed = False
        for y in (6, 7):
            if y < len(m.collision):
                row = m.collision[y]
                if len(row) >= 8 and row[3:8] != "00000":
                    m.collision[y] = row[:3] + "00000" + row[8:]
                    changed = True
        if changed:
            world._invalidate_region_caches("VermilionCity_Gym")
            world._apply_cut_tree_caches()

    def _inspect_trash_can(self, ctx: SkillContext) -> Tuple[GameStateV2, str]:
        """Press A on a trash can and read every message box to the end."""
        _, s = ctx.driver.tap_button("A", max_frames=45)
        texts: List[str] = []
        for _ in range(8):
            d = str(s.dialogue or "").strip()
            if d and d not in texts:
                texts.append(d)
            if s.in_battle:
                break
            if s.ui_screen == "OVERWORLD" and not s.field_locked and not d:
                break
            if not d:
                # Script lock still settling / next page not printed: wait, no input.
                _, s = ctx.driver.wait_until(
                    lambda q: q.in_battle or bool(str(q.dialogue or "").strip())
                    or (q.ui_screen == "OVERWORLD" and not q.field_locked),
                    max_frames=45)
                d = str(s.dialogue or "").strip()
                if d and d not in texts:
                    texts.append(d)
                if s.in_battle:
                    break
                if s.ui_screen == "OVERWORLD" and not s.field_locked and not d:
                    break
            # Advance the current text page.
            _, s = ctx.driver.tap_button("A", max_frames=45)
            if s.in_battle:
                break
        ctx.state = s
        return s, " ".join(texts)

    def _vermilion_puzzle(self, ctx: SkillContext, st: GameStateV2) -> Optional[SkillOutcome]:
        """Lt. Surge gym double-lock: find switch 1 anywhere, then try its neighbours.

        pret/pokefirered: SetVermilionTrashCans picks can 1..15 randomly, the
        second switch is a grid neighbour of the first, a wrong second can resets
        both locks and rerolls.  Aim for trainer reachable -> None.
        """
        world = ctx.world
        if world.maps.get("VermilionCity_Gym") is None:
            return None
        if self._pz_phase is None:
            self._pz_phase = "scan"
            self._pz_queue = list(range(1, 16))
            self._pz_first = 0
            self._pz_empty = 0
            self._pz_nopes = 0
            self._pz_rescans = 0
        if not self._pz_queue:
            # Full scan saw only "Nope!": locks were already open (resume after solve).
            self._open_vermilion_beams(world)
            self._pz_solved = True
            return None
        can = self._pz_queue[0]
        cxy = _VERMILION_CAN_TILES[can]
        dist = abs(int(st.x) - cxy[0]) + abs(int(st.y) - cxy[1])
        if dist != 1:
            avoid = _visible_object_avoid(st, world)
            # Avoid known/runtime-blocked and NPC tiles first; only fall back to
            # the raw map when no avoiding path exists (fallback inside
            # path_to_adjacent prefers a shorter path that ignores `avoid`,
            # which walked straight into the remembered blocker at (6,13)).
            adj = world.path_to_adjacent("VermilionCity_Gym", (int(st.x), int(st.y)), cxy,
                                         avoid_warps=True, avoid=avoid,
                                         fallback_without_avoid=False)
            if adj is None:
                adj = world.path_to_adjacent("VermilionCity_Gym", (int(st.x), int(st.y)), cxy,
                                             avoid_warps=True)
            if adj is None:
                if self._pz_phase == "second" and len(self._pz_queue) > 1:
                    self._pz_queue.pop(0)
                    return SkillOutcome("running", f"switch can {can} unreachable; next",
                                        f"pz:skip:{can}", progress=False, state=st)
                return SkillOutcome("failed", f"trash can {can} at {cxy} unreachable on VermilionCity_Gym",
                                    "pz:nopath", reason="no_local_path", required_state="route")
            path, face = adj
            if path:
                status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
                return SkillOutcome("running", f"walking to trash can {can}: {detail}",
                                    f"pz:walk:{can}:{st.x}:{st.y}",
                                    progress=status in ("ok", "map_changed") or status == "blocked",
                                    state=ctx.state)
            if st.facing != face:
                _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
                ctx.state = s2
                return SkillOutcome("running", f"facing trash can {can}", f"pz:face:{can}",
                                    progress=True, state=s2)
            return SkillOutcome("running", f"at trash can {can}", f"pz:at:{can}", state=st)
        face = _dir_between((int(st.x), int(st.y)), cxy)
        if st.facing != face:
            _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
            ctx.state = s2
            return SkillOutcome("running", f"facing trash can {can}", f"pz:face:{can}",
                                progress=True, state=s2)
        s, text = self._inspect_trash_can(ctx)
        verdict = _classify_vermilion_can_message(text)
        if s.in_battle:
            return SkillOutcome("running", "battle started at gym puzzle", "pz:battle",
                                progress=True, state=s)
        if verdict == "second":
            self._open_vermilion_beams(world)
            self._pz_solved = True
            self._pz_phase = "done"
            self._pz_queue = []
            return SkillOutcome("running", "second electric lock opened; motorized door open",
                                "pz:solved", progress=True, state=s)
        if verdict == "reset":
            self._pz_phase = "scan"
            self._pz_queue = list(range(1, 16))
            self._pz_first = 0
            self._pz_nopes = 0
            return SkillOutcome("running", "wrong can: electric locks reset; rescanning all cans",
                                "pz:reset", progress=False, state=s)
        if verdict == "first":
            self._pz_first = can
            self._pz_phase = "second"
            self._pz_queue = list(_VERMILION_CAN_NEIGHBORS[can])
            self._pz_empty = 0
            return SkillOutcome("running",
                                f"first electric lock opened at can {can}; probing neighbors {self._pz_queue}",
                                "pz:first", progress=True, state=s)
        if verdict == "":
            self._pz_empty += 1
            if self._pz_empty <= 2:
                return SkillOutcome("running", f"trash can {can} gave no message; retrying",
                                    f"pz:empty:{can}", progress=False, state=s)
        if verdict == "nope":
            self._pz_nopes += 1
        self._pz_empty = 0
        self._pz_queue.pop(0)
        if not self._pz_queue:
            if self._pz_phase == "second":
                self._pz_phase = "scan"
                self._pz_queue = list(range(1, 16))
                self._pz_nopes = 0
            elif self._pz_nopes >= 15:
                # All 15 cans answered "Nope!": both locks were already open
                # (resumed after solving); beams are passable floor now.
                self._open_vermilion_beams(world)
                self._pz_solved = True
                return None
            else:
                # Missing/unreadable messages: verify with another clean scan
                # instead of pretending the door is open.
                self._pz_rescans += 1
                if self._pz_rescans > 2:
                    return SkillOutcome("failed", "gym trash cans gave no readable message after repeated scans",
                                        "pz:nomessage", reason="no_local_path", required_state="route")
                self._pz_phase = "scan"
                self._pz_queue = list(range(1, 16))
                self._pz_nopes = 0
                return SkillOutcome("running", "trash-can messages missed; rescanning all cans",
                                    "pz:rescan", progress=False, state=s)
        return SkillOutcome("running", f"trash can {can}: {verdict or 'no message'}; moving on",
                            f"pz:nope:{can}", progress=False, state=s)

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance the challenge skill; postcondition: a trainer battle starts (in_battle) or the dialogue advances."""
        st = ctx.state
        assert st is not None
        ledger = ctx.ledger
        if ledger is not None and ledger.trainer_defeated(self.trainer_id):
            return SkillOutcome("done", "trainer defeated", "challenge:done", progress=True, done=True)
        if ledger is not None and self.kind == "champion" and ledger.game_clear:
            return SkillOutcome("done", "champion defeated", "challenge:done", progress=True, done=True)
        if st.in_battle:
            return SkillOutcome("running", "battle in progress", "challenge:battle")
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "challenge:ui")
        if st.map_name != self.map_name:
            if self._nav is None or self._nav.target_map != self.map_name:
                self._nav = NavigateSkill(self.map_name)
            return _nav_progress(self._nav.step(ctx))
        trainer = ctx.world.major_trainer_by_id(self.trainer_id)
        npc = trainer.get("npc") if trainer else None
        if not npc:
            return SkillOutcome("failed", f"no NPC coordinates for trainer {self.trainer_id}", "challenge:nonpc")
        target = (int(npc["x"]), int(npc["y"]))
        adj = ctx.world.path_to_adjacent(self.map_name, (st.x, st.y), target, avoid_warps=True,
                                         avoid=_visible_object_avoid(st, ctx.world))
        if adj is None and self.map_name == "VermilionCity_Gym" and not self._pz_solved:
            out = self._vermilion_puzzle(ctx, st)
            if out is not None:
                return out
            st = ctx.state or st
            adj = ctx.world.path_to_adjacent(self.map_name, (st.x, st.y), target, avoid_warps=True,
                                             avoid=_visible_object_avoid(st, ctx.world))
        if adj is None:
            return SkillOutcome("failed", f"trainer at {target} unreachable on {self.map_name}", "challenge:nopath")
        path, face = adj
        if path:
            status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
            return SkillOutcome("running", f"walking to {trainer.get('name')}: {detail}",
                                f"challenge:walk:{st.x}:{st.y}", progress=status in ("ok", "map_changed"),
                                state=ctx.state)
        if st.facing != face:
            _, s2 = ctx.driver.press_and_wait([face], hold_frames=10, release_frames=6, max_frames=24)
            ctx.state = s2
            st = s2
        if self.talks >= 3 and not st.in_battle:
            return SkillOutcome("failed", f"talked to {trainer.get('name')} {self.talks}x without a battle",
                                "challenge:notalk")
        self.talks += 1
        _, s2 = ctx.driver.tap_button("A", max_frames=45)
        ctx.state = s2
        if s2.in_battle:
            return SkillOutcome("running", f"challenge battle started vs {trainer.get('name')}",
                                "challenge:talk", progress=True, state=s2)
        if s2.ui_screen != "OVERWORLD" or s2.field_locked or s2.dialogue:
            return SkillOutcome("running", "leader dialogue", f"challenge:talk:{self.talks}", progress=True, state=s2)
        return SkillOutcome("running", "talked to leader", f"challenge:talk:{self.talks}", progress=True, state=s2)


class ExploreSkill:
    name = "explore"
    max_steps_budget = 900

    def __init__(self, map_name: str) -> None:
        self.map_name = map_name
        self._nav = NavigateSkill(map_name)

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance exploration; postcondition: new map or frontier tiles visited (atlas grows), or reports blocked."""
        st = ctx.state
        assert st is not None
        if st.map_name == self.map_name and st.ui_screen == "OVERWORLD" and not st.in_battle:
            return SkillOutcome("done", f"visited {self.map_name}", "explore:done", progress=True, done=True)
        return _nav_progress(self._nav.step(ctx))


class TrainSkill:
    name = "train"
    max_steps_budget = 1500

    def __init__(self, level_target: int, evolve_for: int = 0,
                 even: bool = False, spread: int = 2) -> None:
        self.level_target = int(level_target)
        self.evolve_for = int(evolve_for)
        self.even = bool(even)
        self.spread = max(0, int(spread))
        self._nav: Optional[NavigateSkill] = None
        self._train_map: Optional[str] = None
        self._grass_ticks = 0
        self._prev_tile: Optional[Tuple[int, int]] = None
        self._last_dir: Optional[str] = None
        self._lead_swap_failed = False

    def _pick_map(self, ctx: SkillContext) -> Optional[str]:
        st = ctx.state
        assert st is not None
        world = ctx.world
        if self._train_map:
            return self._train_map
        cands = []
        for name, m in world.maps.items():
            if world.encounter_tiles(name) and m.encounters:
                if name == st.map_name:
                    self._train_map = name
                    return name
                route = world.find_map_route(st.map_name, name)
                if route is not None:
                    cands.append((len(route), name))
        if not cands:
            return None
        cands.sort()
        self._train_map = cands[0][1]
        return self._train_map

    @staticmethod
    def _enc_max_level(m: Any) -> int:
        # Only walking grass counts ("land_mons"); water/fishing slots carry
        # placeholder level ranges (5..40) that made every map look like L40 grass.
        lv = [int(e.get("max_level", 0) or 0) for e in (getattr(m, "encounters", []) or [])
              if str(e.get("slot", "land_mons")) == "land_mons"]
        return max(lv) if lv else 0

    def _pick_even_map(self, ctx: SkillContext, trainee_level: int) -> Optional[str]:
        """Pick the current grass map for swap training; else nearest grass map.

        Swap training (lead lowest-level mon, first-action switch to the strong
        carry for shared EXP) does not require low wild levels: the trainee
        switches out before taking a hit.  The operator belayed the return to
        Route1/Route2 and asked to proceed with swap training, so stay on the
        current encounter map; only navigate to the nearest reachable grass map
        when the current map has none.
        """
        st = ctx.state
        assert st is not None
        world = ctx.world
        cur = world.map(st.map_name)
        if (cur is not None and world.encounter_tiles(st.map_name) and cur.encounters):
            self._train_map = st.map_name
            return self._train_map
        visited = set(ctx.ledger.visited_maps) if ctx.ledger is not None else set()
        rows: List[Tuple[int, int, int, str]] = []
        for name, m in world.maps.items():
            if name == st.map_name:
                continue
            if not world.encounter_tiles(name) or not m.encounters:
                continue
            route = world.find_map_route(st.map_name, name)
            if route is None:
                continue
            rows.append((0 if (not visited or name in visited) else 1, len(route), 0, name))
        rows.sort()
        for vis_pen, dist, _z, name in rows[:40]:
            if not self._map_reachable(ctx, st, name):
                continue
            self._train_map = name
            return self._train_map
        return None

    def _map_reachable(self, ctx: SkillContext, st: "GameStateV2", name: str) -> bool:
        """Simulate the whole region route from (st.x, st.y) and confirm every hop is walkable.

        Map-level distance ignores one-way ledges and the region partition can put
        tiles in one region even when a directed ledge wall separates them (Route4
        east segment).  Walk the region-route edges in order: for each warp/border
        edge check a local tile path from the current tile to that edge's trigger,
        then continue from the actual arrival tile (warp destination / border
        entry) in the next map.  Cached per (map, x, y, target).
        """
        if name == st.map_name:
            return True
        cache = getattr(self, "_reach_cache", None)
        if cache is None:
            cache = {}
            self._reach_cache = cache
        key = (st.map_name, int(st.x), int(st.y), name)
        if key in cache:
            return cache[key]
        world = ctx.world
        ok = False
        try:
            route = world.find_region_route(st.map_name, (int(st.x), int(st.y)), name, None)
            if route is not None:
                if not route:
                    ok = True
                else:
                    ok = True
                    cur_map = st.map_name
                    cur_xy: Tuple[int, int] = (int(st.x), int(st.y))
                    for edge in route:
                        if edge.from_map != cur_map:
                            ok = False
                            break
                        if edge.kind == "warp" and edge.warp_xy is not None:
                            p_to = _path_avoiding(
                                world, cur_map, cur_xy, edge.warp_xy,
                                set(), allow_goal_blocked=True, avoid_warps=True,
                            )
                            if p_to is None:
                                ok = False
                                break
                            m_src = world.map(cur_map)
                            wsrc = m_src.warp_at(edge.warp_xy[0], edge.warp_xy[1]) if m_src else None
                            wd = world.warp_destination(cur_map, wsrc) if wsrc is not None else None
                            if wd is None or wd[1] is None:
                                ok = False
                                break
                            cur_map, cur_xy = wd[0], (int(wd[1][0]), int(wd[1][1]))
                        elif edge.kind == "border":
                            exits = [ex for ex in world.border_exits(cur_map, edge.direction)
                                     if world.region_of(cur_map, ex) == edge.from_region]
                            nxt: Optional[Tuple[str, Tuple[int, int]]] = None
                            for ex in exits:
                                if _path_avoiding(world, cur_map, cur_xy, ex, set(),
                                                  allow_goal_blocked=False, avoid_warps=True) is None:
                                    continue
                                bd = world.border_dest(cur_map, edge.direction, ex)
                                if bd is not None and bd[0] == edge.to_map and bd[1] is not None:
                                    nxt = (bd[0], (int(bd[1][0]), int(bd[1][1])))
                                    break
                            if nxt is None:
                                ok = False
                                break
                            cur_map, cur_xy = nxt
                        else:
                            ok = False
                            break
                        if cur_map != edge.to_map:
                            ok = False
                            break
        except Exception:
            ok = False
        cache[key] = ok
        return ok

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance training; postcondition: party EXP/level rises or the active battle takes over the step."""
        st = ctx.state
        assert st is not None
        if st.in_battle:
            return SkillOutcome("running", "training battle in progress", "train:battle")
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "train:ui")
        if party_needs_healing(st, ctx.ledger):
            return SkillOutcome("blocked", "party needs healing", "train:heal",
                                reason="party_needs_healing", required_state="heal")
        if self.evolve_for and ctx.ledger is not None and self.evolve_for in ctx.ledger.owned_species:
            return SkillOutcome("done", f"evolved/obtained {self.evolve_for}", "train:evolve", progress=True, done=True)
        levels = [int(p.level) for p in st.party if not getattr(p, "is_egg", False)]
        trainee_level: Optional[int] = None
        if self.even:
            from .ledger import even_party_state
            if len(levels) < 2:
                return SkillOutcome("done", "single-mon party: nothing to even out", "train:even",
                                    progress=True, done=True)
            even_done, ref_level, weak_level = even_party_state(levels, self.spread)
            if even_done:
                return SkillOutcome(
                    "done",
                    f"bench levels even (ref {ref_level}, weakest {weak_level}, spread {ref_level - weak_level} <= {self.spread})",
                    "train:even", progress=True, done=True,
                )
            healthy = [p for p in st.party if not getattr(p, "is_egg", False) and int(p.hp) > 0]
            if not healthy:
                return SkillOutcome("blocked", "all party members fainted", "train:even:fainted",
                                    reason="party_fainted", required_state="heal")
            # The weakest healthy member is the trainee and must LEAD: BattleSkill's
            # first-action lead split then switches to the strongest healthy mon so
            # both participants get half the wild EXP and the trainee never takes a
            # hit (switch actions resolve before moves).  The overworld party-menu
            # swap is RAM-verified by party[0].pid; if it fails once, fall back to
            # BattleSkill's low-HP switch-in without retrying the menu every tick.
            weak = min(healthy, key=lambda p: (int(p.level), int(p.slot)))
            trainee_level = int(weak.level)
            weak_slot = int(weak.slot)
            # Swap training: put the weakest healthy member in the lead so the
            # first-action split shares EXP with the strongest carry.
            if weak_slot != 1 and not self._lead_swap_failed:
                party_fsm = ctx.fsm("party")
                swap = getattr(party_fsm, "swap_party_lead", None)
                if callable(swap):
                    res = swap(weak_slot)
                    if getattr(res, "state", None) is not None:
                        ctx.state = res.state
                    if getattr(res, "ok", False):
                        return SkillOutcome("running",
                                            f"even-train: swapped {weak.species} L{trainee_level} into lead",
                                            f"train:lead:{weak.species}", progress=True,
                                            state=ctx.state)
                    self._lead_swap_failed = True
        if not self.even and not self.evolve_for and levels and max(levels) >= self.level_target:
            return SkillOutcome("done", f"max party level {max(levels)} >= {self.level_target}", "train:level",
                                progress=True, done=True)
        if self.even and trainee_level is not None:
            tmap = self._pick_even_map(ctx, trainee_level)
        else:
            tmap = self._pick_map(ctx)
        if not tmap:
            return SkillOutcome("failed", "no reachable wild-grass map", "train:nomap")
        if st.map_name != tmap:
            if self._nav is None or self._nav.target_map != tmap:
                self._nav = NavigateSkill(tmap)
            return _nav_progress(self._nav.step(ctx))
        enc_tiles = ctx.world.encounter_tiles(tmap)
        if not enc_tiles:
            return SkillOutcome("failed", f"{tmap} has no encounter tiles", "train:nograss",
                                reason="no_encounter_site", required_state="encounter_site")
        start = (st.x, st.y)
        avoid = _visible_object_avoid(st, ctx.world)
        target, path = ctx.world.pick_encounter_targets(tmap, start, avoid=avoid)
        if target is None or path is None:
            dest = min(enc_tiles, key=lambda t: (abs(t[0] - start[0]) + abs(t[1] - start[1]), t[1], t[0]))
            rr = ctx.world.find_region_route(tmap, start, tmap, dest)
            if rr is None or not rr:
                return SkillOutcome("failed", f"no reachable encounter tile on {tmap} from {start}", "train:nopath",
                                    reason="no_grass_route", required_state="route")
            if self._nav is None or self._nav.target_map != tmap or self._nav.target_xy != dest:
                self._nav = NavigateSkill(tmap, dest)
            return _nav_progress(self._nav.step(ctx))
        if not path:
            path, step_dir = _adjacent_encounter_step(
                start, set(enc_tiles), avoid, prev=self._prev_tile, last_dir=self._last_dir)
            if not path:
                # Count the stalled tick against the training budget and report
                # progress=False (it used to return progress=True before the
                # increment, so the 400-tick no-progress budget never advanced).
                self._grass_ticks += 1
                if self._grass_ticks > 400:
                    return SkillOutcome("failed", "no training progress", "train:budget")
                return SkillOutcome("running", f"training in encounter surface at {start}",
                                    f"train:grass:{start[0]}:{start[1]}", progress=False, state=st)
            self._prev_tile, self._last_dir = start, step_dir
        self._grass_ticks += 1
        if self._grass_ticks > 400:
            return SkillOutcome("failed", "no training progress", "train:budget")
        status, _moved, _n, detail = _walk_tiles(ctx, path, limit=6)
        return SkillOutcome("running", f"training walk: {detail}", f"train:walk:{start[0]}:{start[1]}",
                            progress=status in ("ok", "map_changed"), state=ctx.state)


def _adjacent_encounter_step(
    start: Tuple[int, int],
    enc_set: Set[Tuple[int, int]],
    avoid: Set[Tuple[int, int]],
    prev: Optional[Tuple[int, int]] = None,
    last_dir: Optional[str] = None,
) -> Tuple[List[Tuple[int, int]], Optional[str]]:
    """Pick a 1-tile step to an adjacent encounter tile, avoiding visible NPCs first.

    The old fixed DIRS order ping-ponged A->B->A->B on a 2-tile grass patch; the
    loop guard then killed the catch/train task as "repeated action ... on
    unchanged state" before an encounter could roll.  Prefer the previous
    direction (sweep the patch) and never step back onto ``prev`` when another
    adjacent encounter tile exists.
    """
    cands: List[Tuple[str, Tuple[int, int]]] = []
    for skip_avoid in (True, False):
        for d, (dx, dy) in DIRS.items():
            nb = (start[0] + dx, start[1] + dy)
            if nb in enc_set and (not skip_avoid or nb not in avoid):
                cands.append((d, nb))
        if cands:
            break
    if not cands:
        return [], None
    if prev is not None and len(cands) > 1:
        fresh = [(d, nb) for d, nb in cands if nb != prev]
        if fresh:
            cands = fresh
    if last_dir is not None:
        for d, nb in cands:
            if d == last_dir:
                return [nb], d
    d, nb = cands[0]
    return [nb], d


class CatchSkill:
    name = "catch"
    max_steps_budget = 1200

    def __init__(self, map_name: str, species_id: int = 0, balls_needed: int = 1) -> None:
        self.map_name = map_name
        self.species_id = int(species_id)
        self.balls_needed = int(balls_needed)
        self._nav: Optional[NavigateSkill] = None
        self._baseline_owned: Optional[set[int]] = None
        self._walk_ticks = 0
        self._prev_tile: Optional[Tuple[int, int]] = None
        self._last_dir: Optional[str] = None

    def _resolve_map(self, ctx: SkillContext) -> Optional[str]:
        if self.map_name:
            return self.map_name
        st = ctx.state
        assert st is not None
        cands = []
        for name, m in ctx.world.maps.items():
            if ctx.world.encounter_tiles(name) and m.encounters:
                route = ctx.world.find_map_route(st.map_name, name) if st.map_name in ctx.world.maps else None
                cost = len(route) if route is not None else 50
                cands.append((cost, name))
        if not cands:
            return None
        cands.sort()
        self.map_name = cands[0][1]
        return self.map_name

    def step(self, ctx: SkillContext) -> SkillOutcome:
        """Advance the catch skill; postcondition: target species owned in the ledger (catch verified) or failed/blocked."""
        st = ctx.state
        assert st is not None
        ledger = ctx.ledger
        if self._baseline_owned is None:
            self._baseline_owned = set(ledger.owned_species) if ledger is not None else set()
        if ledger is not None:
            if self.species_id and self.species_id in ledger.owned_species:
                return SkillOutcome("done", f"caught species {self.species_id}", "catch:done", progress=True, done=True)
            if not self.species_id and ledger.owned_species - self._baseline_owned:
                return SkillOutcome("done", "caught a new species", "catch:done", progress=True, done=True)
        if st.in_battle:
            return SkillOutcome("running", "wild catch battle in progress", "catch:battle")
        if st.ui_screen != "OVERWORLD" or st.field_locked:
            return SkillOutcome("running", f"waiting for overworld ({st.ui_screen})", "catch:ui")
        if not any(b.qty > 0 for b in st.bag.poke_balls):
            return SkillOutcome("blocked", "no Poke Balls", "catch:noballs",
                                reason="no_poke_balls", required_state="poke_balls")
        tmap = self._resolve_map(ctx)
        if not tmap:
            return SkillOutcome("failed", "no reachable grass map", "catch:nomap")
        if st.map_name != tmap:
            if self._nav is None or self._nav.target_map != tmap:
                self._nav = NavigateSkill(tmap)
            return _nav_progress(self._nav.step(ctx))
        enc_tiles = ctx.world.encounter_tiles(tmap)
        if not enc_tiles:
            return SkillOutcome("failed", f"{tmap} has no encounter tiles", "catch:nograss",
                                reason="no_encounter_site", required_state="encounter_site")
        self._walk_ticks += 1
        if self._walk_ticks > 300:
            return SkillOutcome("failed", f"no target encounter on {tmap}", "catch:budget")
        start = (st.x, st.y)
        avoid = _visible_object_avoid(st, ctx.world)
        target, path = ctx.world.pick_encounter_targets(tmap, start, avoid=avoid)
        if target is None or path is None:
            # No encounter tile reachable in this tile region (one-way ledges): leave the
            # region through the region graph (e.g. Route 4 west -> Mt Moon -> Route 4 east).
            dest = min(enc_tiles, key=lambda t: (abs(t[0] - start[0]) + abs(t[1] - start[1]), t[1], t[0]))
            rr = ctx.world.find_region_route(tmap, start, tmap, dest)
            if rr is None:
                return SkillOutcome("failed", f"no reachable encounter tile on {tmap} from {start}", "catch:nopath",
                                    reason="no_grass_route", required_state="route")
            if self._nav is None or self._nav.target_map != tmap or self._nav.target_xy != dest:
                self._nav = NavigateSkill(tmap, dest)
            return _nav_progress(self._nav.step(ctx))
        if not path:
            # Already on an encounter tile (grass or cave floor): step to an adjacent
            # encounter tile so the encounter roll keeps happening (sweep, no ping-pong).
            path, step_dir = _adjacent_encounter_step(
                start, set(enc_tiles), avoid, prev=self._prev_tile, last_dir=self._last_dir)
            if not path:
                return SkillOutcome("running", f"searching encounter surface at {start}",
                                    f"catch:grass:{start[0]}:{start[1]}", progress=True, state=st)
            self._prev_tile, self._last_dir = start, step_dir
        status, _moved, _n, detail = _walk_tiles(ctx, path, limit=6)
        return SkillOutcome("running", f"searching: {detail}", f"catch:walk:{start[0]}:{start[1]}",
                            progress=status in ("ok", "map_changed"), state=ctx.state)


class PCSkill:
    """Swap one boxed mon into the party through Bill's PC (FRLG controls).

    Verified flow (pokefirered sources):
      stand (11,2) faces UP -> A boots the PC.
      Intro textboxes (each needs one A): "Booted up the PC." -> "Which PC
      should be accessed?" script menu (Bill's PC is entry 0; A picks it) ->
      "Accessed BILL's PC." -> "POKéMON Storage System opened." -> the storage
      MAIN MENU task (Task_PCMainMenu) with entries WITHDRAW POKéMON (0),
      DEPOSIT POKéMON (1), MOVE POKéMON (2), MOVE ITEMS (3), SEE YA! (4);
      cursor starts at 0.  With a full party WITHDRAW is refused ("Your party
      is full."), so we press DOWN + A to pick DEPOSIT: EnterPokeStorage
      (OPTION_DEPOSIT) starts the cursor in the PARTY column; deposit() moves
      to the slot, A (STORE), A (confirm), A (confirm default box).  Leaving
      the box is B -> answer NO to "Continue box operations?" (OnBPressed) ->
      FieldTask_ReturnToPcMenu re-opens the MAIN MENU with the cursor on
      DEPOSIT (sPreviousBoxOption): UP + A picks WITHDRAW (now allowed).
      In OPTION_WITHDRAW the cursor starts at box slot 0; withdraw() moves UP
      to the BOX TITLE and scrolls boxes with LEFT/RIGHT (button mode HELP:
      L/R are Help), DOWN re-enters the box grid at position 2, navigates to
      the wanted slot, A (WITHDRAW menu) + A withdraws into the party.
      Exiting: B -> NO (returns to main menu), then B at the main menu is
      SEE YA and unlocks the field.
    """

    name = "pc"
    max_steps_budget = 1800
    PC_TILE = (11, 1)
    PC_STAND = (11, 2)
    _YES_NO_KEYS = ("DOWN", "RIGHT", "UP", "LEFT")

    def __init__(self, box: int, box_slot: int, mon: str = "", lvl: int = 0,
                 party_slot: int = 0) -> None:
        self.box = int(box)
        self.box_slot = int(box_slot)
        self.mon = str(mon or "")
        self.lvl = int(lvl or 0)
        self.party_slot = int(party_slot or 0)
        self._center: str = ""
        self._nav: Optional[NavigateSkill] = None
        self._deposited = False
        self._deposit_slot = 0
        self._withdrawn = False
        self._last_target: Any = None
        self._no_key: str = ""
        self._phase = "boot"
        self._resend = 0
        self._menu_tries = 0
        self._exit_tries = 0
        self._boot_tries = 0

    # ----- helpers -------------------------------------------------------
    @staticmethod
    def _party(st: GameStateV2) -> List[Any]:
        return [p for p in (getattr(st, "party", None) or [])
                if not getattr(p, "is_egg", False)]

    def _read(self, ctx: SkillContext) -> GameStateV2:
        st = ctx.driver.decoder.read_state()
        ctx.state = st
        return st

    def _wait(self, ctx: SkillContext, n: int) -> GameStateV2:
        ctx.driver.wait_until(lambda s: False, max_frames=max(1, int(n)))
        return self._read(ctx)

    def _tap(self, ctx: SkillContext, btn: str, max_frames: int = 45) -> GameStateV2:
        ctx.driver.tap_button(btn, max_frames=max_frames)
        return self._read(ctx)

    def _pick_center(self, ctx: SkillContext, st: GameStateV2) -> str:
        if st.map_name.endswith("_PokemonCenter_1F"):
            return st.map_name
        best: Optional[Tuple[int, str]] = None
        names = [n for n in getattr(ctx.world, "maps", {}).keys()
                 if n.endswith("_PokemonCenter_1F")]
        for name in names:
            try:
                route = ctx.world.find_region_route(st.map_name, (st.x, st.y), name, None)
            except Exception:
                route = None
            if route is None:
                continue
            cand = (len(route), name)
            if best is None or cand < best:
                best = cand
        return best[1] if best else ""

    def _target_box_mon(self, st: GameStateV2) -> Any:
        boxes = getattr(st, "pc_boxes", None) or {}
        mons = boxes.get(self.box) if isinstance(boxes, dict) else None
        for m in (mons or []):
            if int(getattr(m, "slot", 0) or 0) == self.box_slot:
                return m
        return None

    def _swap_party_slot(self, st: GameStateV2) -> int:
        # Use the mon's own slot number: renumbering by enumerate index after
        # dropping eggs shifts every slot behind an egg.
        party = [(int(getattr(p, "slot", 0) or i + 1), p)
                 for i, p in enumerate(getattr(st, "party", []) or [])
                 if not getattr(p, "is_egg", False)]
        if not party:
            return 1
        if 1 <= self.party_slot <= len(party):
            return self.party_slot
        # Default: weakest (lowest-level) party member, keep the carry.
        slot, _ = min(party, key=lambda t: (int(getattr(t[1], "level", 0) or 0), t[0]))
        return int(slot)

    def _enter_storage(self, ctx: SkillContext, how: str) -> Tuple[bool, GameStateV2]:
        """Press the storage MAIN MENU choice for `how` and wait for PC_STORAGE.

        how: "deposit" (cursor 0 -> DOWN + A), "withdraw" (cursor 0 -> A),
             "withdraw_return" (cursor on DEPOSIT=1 after FieldTask_ReturnToPcMenu
             -> UP + A).
        """
        if how == "deposit":
            self._tap(ctx, "DOWN", 24)
            self._wait(ctx, 10)
        elif how == "withdraw_return":
            self._tap(ctx, "UP", 24)
            self._wait(ctx, 10)
        self._tap(ctx, "A", 45)
        ok, st = ctx.driver.wait_until(lambda q: q.ui_screen == "PC_STORAGE", max_frames=450)
        ctx.state = st
        return (st.ui_screen == "PC_STORAGE"), st

    def _exit_storage_to_menu(self, ctx: SkillContext) -> Tuple[bool, GameStateV2, str]:
        """B -> answer NO to "Continue box operations?" (OnBPressed) -> main menu.

        The yes/no window cursor starts on YES (stays in the box).  The toggle
        key for NO is tried adaptively once and cached; a wrong trial picks YES
        and simply returns to the storage, so retrying is safe.
        """
        keys = self._YES_NO_KEYS
        if self._no_key:
            keys = (self._no_key,) + tuple(k for k in keys if k != self._no_key)
        for key in keys:
            st = self._read(ctx)
            if st.ui_screen != "PC_STORAGE":
                # Do not return a key that was never pressed: callers cache it
                # as the proven NO key (_no_key = DOWN after this early return).
                return True, st, ""
            self._tap(ctx, "B", 60)
            self._wait(ctx, 22)
            self._tap(ctx, key, 24)
            self._wait(ctx, 6)
            self._tap(ctx, "A", 60)
            ok, st = ctx.driver.wait_until(lambda q: q.ui_screen != "PC_STORAGE", max_frames=150)
            ctx.state = st
            if ok:
                return True, st, key
            # picked YES (continue in box): let the storage settle, try next key
            self._wait(ctx, 40)
        st = self._read(ctx)
        return False, st, ""

    def _finish(self, st: GameStateV2, detail_ok: str, action_key: str, ok: bool) -> SkillOutcome:
        return SkillOutcome(
            "done" if ok else "running",
            detail_ok if ok else "closing Bill's PC",
            action_key, progress=True, done=ok, state=st,
        )

    # ----- travelling to the PC -----------------------------------------
    def _travel(self, ctx: SkillContext, st: GameStateV2) -> Optional[SkillOutcome]:
        world = ctx.world
        if not self._center:
            self._center = self._pick_center(ctx, st)
            if not self._center:
                return SkillOutcome("failed", "no reachable Pokemon Center for PC swap",
                                    "pc:nocenter", reason="no_route", required_state="route")
        if st.map_name != self._center:
            if self._nav is None or self._nav.target_map != self._center:
                self._nav = NavigateSkill(self._center)
            return _nav_progress(self._nav.step(ctx))
        stand = self.PC_STAND
        if st.ui_screen == "OVERWORLD" and not getattr(st, "field_locked", False) and (st.x, st.y) != stand:
            avoid = _visible_object_avoid(st, world)
            path = _path_avoiding(world, st.map_name, (st.x, st.y), stand, avoid,
                                  allow_goal_blocked=True, avoid_warps=True)
            if path is None:
                path = _path_avoiding(world, st.map_name, (st.x, st.y), stand, set(),
                                      allow_goal_blocked=True, avoid_warps=True)
            if path is None:
                return SkillOutcome("failed", f"PC stand {stand} unreachable on {st.map_name}",
                                    "pc:nopath", reason="no_local_path", required_state="route")
            status, _m, _n, detail = _walk_tiles(ctx, path, limit=8)
            return SkillOutcome("running", f"walking to PC: {detail}",
                                f"pc:walk:{st.x}:{st.y}",
                                progress=status in ("ok", "map_changed"), state=ctx.state)
        return None

    # ----- phases ---------------------------------------------------------
    def step(self, ctx: SkillContext) -> SkillOutcome:
        st = ctx.state
        assert st is not None
        if not st.in_game or st.in_battle:
            return SkillOutcome("running", "waiting for overworld", "pc:wait")
        if st.ui_screen != "PC_STORAGE" and st.map_name != self._center:
            nav_out = self._travel(ctx, st)
            if nav_out is not None:
                return nav_out
            st = self._read(ctx)
        if self._phase == "boot":
            return self._phase_boot(ctx, st)
        if self._phase == "intro":
            return self._phase_intro(ctx, st)
        if self._phase == "choose":
            return self._phase_choose(ctx, st)
        if self._phase == "deposit":
            return self._phase_deposit(ctx, st)
        if self._phase == "leave_deposit":
            return self._phase_leave_deposit(ctx, st)
        if self._phase == "choose_withdraw_ret":
            return self._phase_choose_withdraw_ret(ctx, st)
        if self._phase == "withdraw":
            return self._phase_withdraw(ctx, st)
        if self._phase == "exit_storage":
            return self._phase_exit_storage(ctx, st)
        if self._phase == "exit_menu":
            return self._phase_exit_menu(ctx, st)
        self._phase = "boot"
        return SkillOutcome("running", "PC: restarting control flow", "pc:reinit")

    def _phase_boot(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        if st.map_name != self._center:
            return self._travel(ctx, st) or SkillOutcome("running", "walking to PC", "pc:walkto")
        if (st.x, st.y) != self.PC_STAND or st.ui_screen != "OVERWORLD" or getattr(st, "field_locked", False):
            if st.ui_screen != "OVERWORLD" or getattr(st, "field_locked", False):
                # leftover modal/dialogue at the stand: back out with B
                self._tap(ctx, "B", 60)
                return SkillOutcome("running", "clearing PC screen before boot", "pc:preclear", state=ctx.state)
            return self._travel(ctx, st) or SkillOutcome("running", "walking to PC", "pc:walkto")
        self._boot_tries += 1
        if self._boot_tries > 4:
            return SkillOutcome("failed", "PC did not boot after 4 tries", "pc:boot:fail",
                                reason="pc_ui", required_state="overworld")
        _, s2 = ctx.driver.press_and_wait(["UP"], hold_frames=10, release_frames=6, max_frames=24)
        _, s3 = ctx.driver.tap_button("A", max_frames=45)
        ctx.state = s3
        # wait for the boot message/script to begin (field locked or text present)
        ok, s4 = ctx.driver.wait_until(
            lambda q: bool(getattr(q, "field_locked", False)) or q.ui_screen != "OVERWORLD"
            or "pc" in (q.dialogue or "").lower(), max_frames=120)
        ctx.state = s4
        self._phase = "intro"
        self._resend = 0
        self._intro_dlg = str(s4.dialogue or "")
        return SkillOutcome("running", "opening Bill's PC", "pc:open", progress=True, state=s4)

    def _phase_intro(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        """Advance the four intro textboxes/scripts with A, verified by dialogue."""
        if st.ui_screen == "PC_STORAGE":
            self._phase = "deposit"
            return SkillOutcome("running", "PC storage already open", "pc:storage", progress=True, state=st)
        dlg = (st.dialogue or "")
        low = dlg.lower()
        if low.startswith("booted up the pc") or "booted" in low:
            self._wait(ctx, 18)
            self._tap(ctx, "A", 45)
            self._resend = 0
            self._last_dialogue = dlg
            # next: "Which PC should be accessed?" + script menu
            ok, s = ctx.driver.wait_until(lambda q: "which pc" in (q.dialogue or "").lower(), max_frames=120)
            ctx.state = s
            return SkillOutcome("running", "PC: advancing Booted -> Which PC", "pc:intro:1",
                                progress=True, state=s)
        if "which pc" in low or "access which" in low:
            # Give the multichoice script menu time to finish printing & appear,
            # then A selects the first entry (BILL'S PC - where the player is).
            self._wait(ctx, 55)
            ok = False
            s = st
            for _k in range(4):
                self._tap(ctx, "A", 45)
                ok, s = ctx.driver.wait_until(
                    lambda q: "which pc" not in (q.dialogue or "").lower()
                    or q.ui_screen != "OVERWORLD", max_frames=170)
                if ok:
                    break
            ctx.state = s
            if not ok:
                return SkillOutcome("failed", "PC: Which PC menu did not accept A", "pc:intro:2fail",
                                    reason="pc_ui", required_state="overworld")
            return SkillOutcome("running", "PC: advancing Which PC -> Accessed", "pc:intro:2",
                                progress=True, state=s)
        if "accessed" in low:
            self._wait(ctx, 18)
            self._tap(ctx, "A", 45)
            self._resend = 0
            ok, s = ctx.driver.wait_until(lambda q: "storage" in (q.dialogue or "").lower(), max_frames=140)
            ctx.state = s
            return SkillOutcome("running", "PC: advancing Accessed -> Storage opened", "pc:intro:3",
                                progress=True, state=s)
        if "storage" in low:
            self._wait(ctx, 18)
            self._tap(ctx, "A", 45)
            # A dismisses "POKeMON Storage System opened." -> ShowPokemonStorageSystemPC
            # creates Task_PCMainMenu (5-entry storage main menu).
            s = self._wait(ctx, 90)
            self._phase = "choose"
            self._menu_tries = 0
            return SkillOutcome("running", "PC: storage main menu ready", "pc:intro:4",
                                progress=True, state=s)
        # unrecognised text: press A cautiously, bounded
        self._resend += 1
        if self._resend > 6:
            return SkillOutcome("failed", f"PC intro text unrecognised: {dlg[:60]!r}", "pc:intro:unknown",
                                reason="pc_ui", required_state="overworld")
        self._tap(ctx, "A", 45)
        return SkillOutcome("running", "PC: advancing intro dialogue", "pc:intro:?", state=ctx.state)

    def _phase_choose(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        need_deposit = len(getattr(st, "party", None) or []) >= 6 and not self._deposited
        how = "deposit" if need_deposit else "withdraw"
        # The storage MAIN MENU only appears after the "Storage System opened."
        # msgbox is dismissed; an A that merely finishes text printing leaves us
        # a step earlier.  Re-issuing the same menu input is harmless in every
        # state: at the textbox DOWN is ignored and A dismisses it; at the
        # 5-entry menu DOWN(0->1)+A picks DEPOSIT; in the date "party is full"
        # error state DOWN moves the selection 0->1 and A picks DEPOSIT.
        ok = False
        s = st
        for _try in range(3):
            ok, s = self._enter_storage(ctx, how)
            if ok:
                break
            self._wait(ctx, 45)
        if not ok:
            return SkillOutcome("failed", f"PC storage main menu did not enter storage ({how}; ui={s.ui_screen})",
                                "pc:menu:fail", state=s)
        self._phase = "deposit" if need_deposit else "withdraw"
        return SkillOutcome("running", f"entered Bill's PC storage ({how})", "pc:entered",
                            progress=True, state=s)

    def _phase_deposit(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        fsm = ctx.fsm("pc")
        party = self._party(st)
        if len(party) >= 6:
            slot = self._swap_party_slot(st)
            res = fsm.deposit(slot)
            ctx.state = res.state
            if not res.ok:
                return SkillOutcome("failed", f"PC deposit slot {slot}: {res.detail}",
                                    "pc:deposit:fail", state=res.state)
            self._deposited = True
            self._deposit_slot = slot
            self._phase = "leave_deposit"
            return SkillOutcome("running", f"deposited party slot {slot}; leaving storage to pick WITHDRAW",
                                "pc:deposit:ok", progress=True, state=res.state)
        self._deposited = True
        self._phase = "leave_deposit"
        return SkillOutcome("running", "party already has room; leaving storage to pick WITHDRAW",
                            "pc:deposit:skip", progress=True, state=st)

    def _phase_leave_deposit(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        if st.ui_screen == "PC_STORAGE":
            ok, s, key = self._exit_storage_to_menu(ctx)
            ctx.state = s
            if not ok:
                return SkillOutcome("failed", "could not leave PC box after deposit",
                                    "pc:leave:fail", state=s)
            if key:
                self._no_key = key
            # wait for FieldTask_ReturnToPcMenu + fade-in of the 5-entry menu
            self._wait(ctx, 110)
        self._phase = "choose_withdraw_ret"
        return SkillOutcome("running", "deposit done; picking WITHDRAW at PC menu", "pc:menu:ret",
                            progress=True, state=ctx.state)

    def _phase_choose_withdraw_ret(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        # FieldTask_ReturnToPcMenu re-created the main menu with cursor on DEPOSIT
        # (sPreviousBoxOption).  UP -> 0 WITHDRAW, A picks it; wait out the fade.
        ok, s = self._enter_storage(ctx, "withdraw_return")
        if not ok:
            return SkillOutcome("failed", f"PC menu did not enter WITHDRAW storage (ui={s.ui_screen})",
                                "pc:menu:fail2", state=s)
        self._phase = "withdraw"
        return SkillOutcome("running", "entered Bill's PC storage (withdraw)", "pc:entered2",
                            progress=True, state=s)

    def _phase_withdraw(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        target = self._target_box_mon(st)
        if target is None:
            return SkillOutcome("failed", f"PC Box {self.box} slot {self.box_slot} has no mon",
                                "pc:nomon", state=st)
        fsm = ctx.fsm("pc")
        res = fsm.withdraw(self.box, self.box_slot)
        ctx.state = res.state
        if not res.ok:
            return SkillOutcome("failed", f"PC withdraw box {self.box} slot {self.box_slot}: {res.detail}",
                                "pc:withdraw:fail", state=res.state)
        self._withdrawn = True
        self._last_target = target
        self._phase = "exit_storage"
        return SkillOutcome("running", f"withdrew {self.mon or target.species}; closing Bill's PC",
                            "pc:withdraw:ok", progress=True, state=res.state)

    def _phase_exit_storage(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        if st.ui_screen == "PC_STORAGE":
            ok, s, key = self._exit_storage_to_menu(ctx)
            ctx.state = s
            if not ok:
                return SkillOutcome("failed", "could not leave PC box after withdraw",
                                    "pc:exit:fail", state=s)
            if key:
                self._no_key = key
            self._wait(ctx, 110)
        self._phase = "exit_menu"
        return SkillOutcome("running", "closing Bill's PC", "pc:close:menu", progress=True, state=ctx.state)

    def _phase_exit_menu(self, ctx: SkillContext, st: GameStateV2) -> SkillOutcome:
        if st.ui_screen == "OVERWORLD" and not getattr(st, "field_locked", False):
            target = self._last_target
            return SkillOutcome(
                "done",
                f"PC swap: deposited party slot {self._deposit_slot or '-'} and withdrew "
                f"{getattr(target, 'species', self.mon)} L{getattr(target, 'level', self.lvl)} "
                f"from Box {self.box} slot {self.box_slot}",
                "pc:swap:ok", progress=True, done=True, state=st,
            )
        self._exit_tries += 1
        if self._exit_tries > 4:
            return SkillOutcome("failed", f"could not close Bill's PC UI after {self._exit_tries} tries",
                                "pc:exit:stuck", state=st)
        if st.ui_screen == "PC_STORAGE":
            ok, s, key = self._exit_storage_to_menu(ctx)
            ctx.state = s
            if key:
                self._no_key = key
            self._wait(ctx, 110)
            return SkillOutcome("running", "closing Bill's PC", "pc:close:menu", progress=True, state=ctx.state)
        # 5-entry storage main menu: B = SEE YA -> back on the "Which PC should
        # be accessed?" script menu (EventScript_AccessPokemonStorage returns to
        # EventScript_PCMainMenu); B there = cancel -> TurnOffPC -> overworld.
        self._tap(ctx, "B", 60)
        ok, s = ctx.driver.wait_until(
            lambda q: q.ui_screen == "OVERWORLD" and not getattr(q, "field_locked", False), max_frames=150)
        ctx.state = s
        if ok:
            return self._phase_exit_menu(ctx, s)
        return SkillOutcome("running", "closing Bill's PC (second B: LOG OFF)", "pc:close:menu",
                            progress=True, state=s)


def build_skill(task: Task, state: GameStateV2, world: World, ledger: ProgressLedger) -> Any:
    """Turn a planner Task into the matching skill instance."""
    p = task.param_dict
    if task.kind == "heal":
        return HealSkill(str(p.get("map", "") or ""))
    if task.kind == "challenge":
        return ChallengeSkill(int(p["trainer_id"]), str(p["map"]), str(p.get("kind", "gym")), int(p.get("order", 0)))
    if task.kind == "explore":
        return ExploreSkill(str(p["map"]))
    if task.kind == "quest":
        return QuestSkill(str(p.get("id", "")))
    if task.kind == "cut_tree":
        return CutTreeSkill(str(p.get("map", "") or ""), int(p.get("x", 0) or 0), int(p.get("y", 0) or 0))
    if task.kind == "pc_swap":
        return PCSkill(int(p.get("box", 0)), int(p.get("slot", 0)),
                       mon=str(p.get("mon", "") or ""), lvl=int(p.get("lvl", 0) or 0),
                       party_slot=int(p.get("party_slot", 0) or 0))
    if task.kind == "train":
        return TrainSkill(int(p.get("level_target", 1)), int(p.get("evolve_for", 0) or 0),
                          even=bool(int(p.get("even", 0) or 0)),
                          spread=int(p.get("spread", 2) or 2))
    if task.kind == "catch":
        return CatchSkill(str(p.get("map", "") or ""), int(p.get("species_id", 0) or 0))
    if task.kind == "restock":
        return ShopSkill(str(p["map"]), tuple(tuple(x) for x in p.get("purchases", ())))
    if task.kind == "shop":
        return ShopSkill(str(p["map"]), tuple(tuple(x) for x in p.get("purchases", ())))
    raise ValueError(f"unknown task kind {task.kind!r}")
