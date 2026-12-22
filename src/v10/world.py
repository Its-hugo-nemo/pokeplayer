"""V10 static Kanto world model and route planning.

Data comes from ``data/v10_world.json`` (built by tools/v10_extract_world.py).  The
world model is read-only and deterministic: collision, connections, warps, NPCs,
encounters and major trainers all have one source of truth.
"""
from __future__ import annotations

import heapq
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    from ..semantic_atlas import PathStep

DIRS: Dict[str, Tuple[int, int]] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
CHAR_LEDGE_DIR: Dict[str, str] = {"N": "UP", "S": "DOWN", "W": "LEFT", "E": "RIGHT"}
# Directional metatile barriers (MB_IMPASSABLE_* 0x30-0x37): the tile is
# walkable, but leaving it in the listed direction is refused by the engine
# (e.g. MtMoon_B2F row 14 has MB_IMPASSABLE_NORTH so paths cannot step UP there).
IMPASSABLE_CHAR_DIRS: Dict[str, Tuple[str, ...]] = {
    "→": ("RIGHT",),
    "←": ("LEFT",),
    "↑": ("UP",),
    "↓": ("DOWN",),
    "↗": ("RIGHT", "UP"),
    "↖": ("LEFT", "UP"),
    "↘": ("RIGHT", "DOWN"),
    "↙": ("LEFT", "DOWN"),
}
DEFAULT_WORLD_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "v10_world.json"


def _normalize_ledges(ledges: Optional[Sequence[str]], width: int, height: int) -> Optional[List[str]]:
    """Align ledge rows to ``width`` x ``height``, treating missing entries as '.'."""
    if ledges is None or width <= 0 or height <= 0:
        return list(ledges) if ledges is not None else None
    out: List[str] = []
    for y in range(height):
        raw = ledges[y] if y < len(ledges) else ""
        if len(raw) < width:
            raw = raw + "." * (width - len(raw))
        elif len(raw) > width:
            raw = raw[:width]
        out.append(raw)
    return out


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Connection:
    direction: str
    map_name: str
    map_id: str
    offset: int


@dataclass(frozen=True)
class Warp:
    x: int
    y: int
    dest_map: str
    dest_warp_id: int


@dataclass(frozen=True)
class WorldObject:
    x: int
    y: int
    kind: str
    script: str
    graphics: str
    trainer_type: str = "TRAINER_TYPE_NONE"


@dataclass
class WorldMap:
    name: str
    map_id: str
    width: int
    height: int
    collision: List[str]
    tall_grass: Optional[List[str]]
    connections: List[Connection]
    warps: List[Warp]
    objects: List[WorldObject]
    signs: List[Tuple[int, int]]
    encounters: List[dict]
    map_type: str = ""
    region: str = ""
    ledges: Optional[List[str]] = None
    impassable: Optional[List[str]] = None
    elevation: Optional[List[str]] = None
    water: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if self.ledges is not None:
            self.ledges = _normalize_ledges(self.ledges, self.width, self.height)
        if self.impassable is not None:
            self.impassable = _normalize_ledges(self.impassable, self.width, self.height)
        if self.elevation is not None:
            self.elevation = _normalize_ledges(self.elevation, self.width, self.height)
        if self.water is not None:
            self.water = _normalize_ledges(self.water, self.width, self.height)

    # FRLG walking refuses a destination tile whose elevation differs from the
    # player's current elevation: IsElevationMismatchAt returns FALSE when the
    # player's elevation is 0 or the destination is 0/15, else it requires a
    # match (pret/pokefirered src/event_object_movement.c).  currentElevation
    # is the tile the player stands on (ObjectEventUpdateElevation).  Water is
    # elevation 1 with collision 0 (surfable), so collision alone routes walks
    # into ponds; ``water`` hard-blocks it and elevation catches the rest.
    WALK_ANY_ELEVATIONS = (0, 15)

    def elevation_at(self, x: int, y: int) -> int:
        """Tile elevation 0..15; 0 when the pack has no elevation grid."""
        if not self.elevation or not self.in_bounds(x, y):
            return 0
        if y >= len(self.elevation) or x >= len(self.elevation[y]):
            return 0
        try:
            return int(self.elevation[y][x], 16)
        except ValueError:
            return 0

    def elevation_compatible(self, from_xy: Tuple[int, int], to_xy: Tuple[int, int]) -> bool:
        """True when a walk from ``from_xy`` to ``to_xy`` passes the engine's elevation check.

        Source elevation 0 (a stair/ramp tile) never blocks; destination 0/15
        never blocks; otherwise the destination must equal the source.  Source
        15 is NOT a wildcard in the engine (it keeps the previous elevation) but
        no FRLG layout uses it.
        """
        ce = self.elevation_at(from_xy[0], from_xy[1])
        de = self.elevation_at(to_xy[0], to_xy[1])
        if ce == 0 or de in (0, 15):
            return True
        return ce == de

    def is_water(self, x: int, y: int) -> bool:
        """True on surfable water (collision 0 in the layout, not walkable on foot)."""
        if not self.water or not self.in_bounds(x, y):
            return False
        if y >= len(self.water) or x >= len(self.water[y]):
            return False
        return self.water[y][x] == "1"

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def blocked_dirs(self, x: int, y: int) -> Tuple[str, ...]:
        """Directions refused by the tile's MB_IMPASSABLE_* behavior."""
        if not self.impassable or not self.in_bounds(x, y):
            return ()
        if y >= len(self.impassable) or x >= len(self.impassable[y]):
            return ()
        return IMPASSABLE_CHAR_DIRS.get(self.impassable[y][x], ())

    def direction_blocked(self, x: int, y: int, direction: str) -> bool:
        return str(direction).upper() in self.blocked_dirs(x, y)

    def ledge_at(self, x: int, y: int) -> Optional[str]:
        """Return jump direction ('UP'|'DOWN'|'LEFT'|'RIGHT') if (x, y) is a one-way ledge, else None."""
        if not self.ledges or not self.in_bounds(x, y):
            return None
        return CHAR_LEDGE_DIR.get(self.ledges[y][x])

    def walkable(self, x: int, y: int) -> bool:
        """True iff (x, y) is in bounds, collision '0', not water, and not a ledge tile."""
        if not self.in_bounds(x, y):
            return False
        if y >= len(self.collision) or x >= len(self.collision[y]):
            return False
        return self.collision[y][x] == "0" and not self.is_water(x, y) and self.ledge_at(x, y) is None

    def is_grass(self, x: int, y: int) -> bool:
        return bool(self.tall_grass) and self.in_bounds(x, y) and self.tall_grass[y][x] == "1"

    def grass_tiles(self) -> List[Tuple[int, int]]:
        if not self.tall_grass:
            return []
        return [(x, y) for y, row in enumerate(self.tall_grass)
                for x, ch in enumerate(row) if ch == "1"]

    def warp_at(self, x: int, y: int) -> Optional[Warp]:
        for w in self.warps:
            if w.x == x and w.y == y:
                return w
        return None

    def connection(self, direction: str) -> Optional[Connection]:
        for c in self.connections:
            if c.direction == direction:
                return c
        return None

    def encounter_species_ids(self) -> Set[int]:
        return {int(e["species_id"]) for e in self.encounters if e.get("species_id")}

    def has_land_encounters(self) -> bool:
        """True iff this map defines any ``land_mons`` wild encounter slots."""
        return any(str(e.get("slot", "")) == "land_mons" for e in self.encounters)


@dataclass(frozen=True)
class RegionEdge:
    """Directed edge between tile regions of maps (border crossing or warp)."""

    from_map: str
    from_region: int
    to_map: str
    to_region: int
    kind: str  # border | warp
    direction: str = ""
    warp_xy: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class MapEdge:
    from_map: str
    to_map: str
    kind: str  # border | warp
    direction: str = ""  # for border hops
    warp_xy: Optional[Tuple[int, int]] = None
    entry_xy: Optional[Tuple[int, int]] = None  # known entry tile for warp edges


class World:
    """Static Kanto data pack + deterministic route planning."""

    # Runtime-blocking tiles are provisional, not permanent walls: a dropped press or
    # an NPC that later moves must not amputate a map's region graph forever (that
    # produced the "no static route ... (14,8)" trap only a service restart cleared).
    BLOCKED_TILE_TTL_SEC = 120.0
    # A tile that blocks again after its block expired is not a transient press
    # drop or a passing NPC: double its block TTL per strike (capped) so a
    # permanently refused tile is not re-tried every 2 minutes for hours.
    BLOCKED_TILE_MAX_TTL_SEC = 1800.0

    def __init__(self, pack: dict) -> None:
        self.pack = pack
        # Tiles that blocked a walk step at runtime: live NPCs / remaining objects
        # that the static pack cannot tell are present (e.g. the surviving Mt Moon
        # fossil in a 2-tile corridor). Paths avoid them until they expire.
        self.blocked_tiles: Dict[str, Set[Tuple[int, int]]] = {}
        # Routed region edges (warp/border) proven unreachable because live/map
        # objects block every local path to them (sleeping Snorlax, an NPC
        # sealing a 1-tile corridor).  Temporarily removed from the region
        # graph so the router picks another way round instead of failing the
        # same edge forever.
        self.banned_region_edges: Dict[Tuple, float] = {}
        # Maps the current game state cannot enter yet (story-locked gates).
        # Set from live RAM by the runner (set_state_locks): Saffron City's four
        # gate guards refuse entry until the player holds Tea, so the static
        # router must not pick its shortcut through Saffron (Route12 fix follow-on:
        # the bot bounced at Route6_NorthEntrance guard dialogue forever).
        self.locked_maps: Set[str] = set()
        # CutTree object tiles already removed with HM01 Cut (persisted in
        # <state_dir>/cut_trees.json by the engine so a restart keeps them open).
        self.cut_trees: Set[Tuple[str, int, int]] = set()
        self._cut_store: Optional[Path] = None
        self._cut_visit_map: Optional[str] = None
        self._blocked_at: Dict[str, Dict[Tuple[int, int], float]] = {}
        self._blocked_strikes: Dict[str, Dict[Tuple[int, int], int]] = {}
        self._clock = time.monotonic
        self.maps: Dict[str, WorldMap] = {}
        for name, m in pack.get("maps", {}).items():
            self.maps[name] = WorldMap(
                name=name,
                map_id=str(m.get("id", "")),
                width=int(m.get("layout_width", 0) or 0),
                height=int(m.get("layout_height", 0) or 0),
                collision=list(m.get("collision") or []),
                tall_grass=m.get("tall_grass"),
                connections=[
                    Connection(c.get("direction", ""), c.get("map_name", ""),
                               c.get("map_id", ""), int(c.get("offset", 0)))
                    for c in m.get("connections", [])
                ],
                warps=[
                    Warp(int(w.get("x", 0)), int(w.get("y", 0)), w.get("dest_map_name", ""),
                         _safe_int(w.get("dest_warp_id", 0), -1))
                    for w in m.get("warps", [])
                ],
                objects=[
                    WorldObject(int(o.get("x", 0)), int(o.get("y", 0)), o.get("kind", "npc"),
                                o.get("script", ""), o.get("graphics", ""),
                                o.get("trainer_type", "TRAINER_TYPE_NONE"))
                    for o in m.get("objects", [])
                ],
                signs=[(int(s["x"]), int(s["y"])) for s in m.get("signs", [])],
                encounters=list(m.get("encounters", [])),
                map_type=m.get("map_type", ""),
                region=m.get("region", ""),
                ledges=m.get("ledges"),
                impassable=m.get("impassable"),
                elevation=m.get("elevation"),
                water=m.get("water"),
            )
        self.major_trainers: List[dict] = list(pack.get("major_trainers", []))
        self.trainer_names: Dict[str, str] = dict(pack.get("trainer_names", {}))
        self.trainer_constants: Dict[str, int] = dict(pack.get("trainer_constants", {}))
        self.species_constants: Dict[str, int] = dict(pack.get("species_constants", {}))
        self.landmarks: List[str] = list(pack.get("landmarks", []))
        self.encounter_species: Set[int] = {int(x) for x in pack.get("encounter_species_leafgreen", [])}
        self.gift_species: Set[int] = {int(x) for x in pack.get("gift_species", [])}
        self.static_species: Set[int] = {int(x) for x in pack.get("static_species", [])}
        self.starter_species: Set[int] = {int(x) for x in pack.get("starter_species", [])}
        self.obtainable_species: Set[int] = {int(x) for x in pack.get("obtainable_species_single_cart", [])}
        self.heal_npcs: Dict[str, List[dict]] = dict(pack.get("heal_npcs", {}))
        self.evolutions: Dict[str, List[str]] = dict(pack.get("evolutions", {}))
        self._species_maps: Dict[int, List[dict]] = {}
        for m in self.maps.values():
            for e in m.encounters:
                sid = e.get("species_id")
                if sid:
                    self._species_maps.setdefault(int(sid), []).append({
                        "map": m.name,
                        "slot": e.get("slot", ""),
                        "min_level": int(e.get("min_level", 0) or 0),
                        "max_level": int(e.get("max_level", 0) or 0),
                    })
        self._edge_cache: Dict[str, List[MapEdge]] = {}
        self._route_graph_cache: Dict[str, Tuple[Dict[str, int], Dict[str, Tuple[str, MapEdge]]]] = {}
        self._region_cache: Dict[str, dict] = {}
        # Static map objects (cut trees, item balls, NPCs from the pack) are solid
        # tiles even when the collision byte says walkable; regions treat them as walls.
        self._static_object_cache: Dict[str, Set[Tuple[int, int]]] = {}
        self._region_graph_cache: Optional[Dict[Tuple[str, int], List[RegionEdge]]] = None
        self._region_route_cache: Dict[Tuple[Any, ...], Optional[List[RegionEdge]]] = {}

    # ----- loading ---------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[Path | str] = None) -> "World":
        p = Path(path) if path else DEFAULT_WORLD_PATH
        return cls(json.loads(Path(p).read_text()))

    # ----- queries ---------------------------------------------------------
    def map(self, name: str) -> Optional[WorldMap]:
        return self.maps.get(name)

    def border_dest(self, map_name: str, direction: str, xy: Tuple[int, int]) -> Optional[Tuple[str, Tuple[int, int]]]:
        """Destination map and tile when stepping off ``map_name``'s edge in ``direction``."""
        m = self.maps.get(map_name)
        if m is None:
            return None
        direction = direction.upper()
        x, y = xy
        conn = m.connection(direction)
        if conn is None:
            return None
        dest = self.maps.get(conn.map_name)
        if dest is None:
            return None
        if direction == "LEFT":
            if x != 0:
                return None
            dx, dy = dest.width - 1, y - conn.offset
        elif direction == "RIGHT":
            if x != m.width - 1:
                return None
            dx, dy = 0, y - conn.offset
        elif direction == "UP":
            if y != 0:
                return None
            dx, dy = x - conn.offset, dest.height - 1
        elif direction == "DOWN":
            if y != m.height - 1:
                return None
            dx, dy = x - conn.offset, 0
        else:
            return None
        if not dest.walkable(dx, dy):
            return None
        # Border crossing is a normal 1-tile walk: elevation must match across
        # the seam (source 0 / destination 0 or 15 are wildcards).
        src_elev = m.elevation_at(x, y)
        dst_elev = dest.elevation_at(dx, dy)
        if not (src_elev == 0 or dst_elev in (0, 15) or src_elev == dst_elev):
            return None
        return dest.name, (dx, dy)

    def border_exits(self, map_name: str, direction: str) -> List[Tuple[int, int]]:
        """Source edge tiles that actually cross into a walkable destination tile."""
        m = self.maps.get(map_name)
        if m is None:
            return []
        direction = direction.upper()
        if direction == "LEFT":
            edge = [(0, y) for y in range(m.height)]
        elif direction == "RIGHT":
            edge = [(m.width - 1, y) for y in range(m.height)]
        elif direction == "UP":
            edge = [(x, 0) for x in range(m.width)]
        elif direction == "DOWN":
            edge = [(x, m.height - 1) for x in range(m.width)]
        else:
            return []
        return [(x, y) for (x, y) in edge
                if m.walkable(x, y) and self.border_dest(map_name, direction, (x, y)) is not None]

    def warp_destination(self, map_name: str, warp: Warp) -> Optional[Tuple[str, Tuple[int, int]]]:
        dest = self.maps.get(warp.dest_map)
        if dest is None:
            return None
        if 0 <= warp.dest_warp_id < len(dest.warps):
            w = dest.warps[warp.dest_warp_id]
            return dest.name, (w.x, w.y)
        return dest.name, None

    def maps_with_species(self, species_id: int) -> List[dict]:
        return list(self._species_maps.get(int(species_id), []))

    def species_name_hint(self, species_id: int) -> str:
        # Display only; ledger uses ids.  Prefer the game's own species table when available.
        for m in self.maps.values():
            for e in m.encounters:
                if e.get("species_id") == species_id:
                    return str(e.get("species_key", "")).replace("SPECIES_", "").replace("_", " ").title()
        return f"#{species_id}"

    # ----- tile pathfinding ------------------------------------------------
    @staticmethod
    def _neighbors(
        m: WorldMap,
        pos: Tuple[int, int],
        *,
        avoid: Set[Tuple[int, int]],
        warp_tiles: Set[Tuple[int, int]],
        goal: Optional[Tuple[int, int]] = None,
        goal_ok: bool = False,
    ) -> Iterable[Tuple[int, int]]:
        """Yield reachable next tiles from ``pos`` (1-tile walks and 2-tile one-way ledge jumps)."""
        cx, cy = pos
        for d, (dx, dy) in DIRS.items():
            if m.direction_blocked(cx, cy, d):
                continue
            nx, ny = cx + dx, cy + dy
            # Engine rule (IsMetatileDirectionallyImpassable): the target tile also
            # refuses entry when its MB_IMPASSABLE_* flag names the OPPOSITE direction
            # (e.g. stepping DOWN onto a row-14 MB_IMPASSABLE_NORTH tile is blocked).
            target_refuses = m.direction_blocked(nx, ny, OPPOSITE[d])
            # Engine rule (IsElevationMismatchAt): the destination elevation must be
            # 0/15 or equal the tile the player walks from (water is elevation 1
            # with collision 0; walking onto it is refused although it is surfable).
            elev_ok = m.elevation_compatible(pos, (nx, ny))
            base_ok = (m.in_bounds(nx, ny) and (nx, ny) not in avoid
                       and (nx, ny) not in warp_tiles and not target_refuses and elev_ok)
            if base_ok:
                if (nx, ny) == goal:
                    if goal_ok:
                        yield (nx, ny)
                elif m.walkable(nx, ny):
                    yield (nx, ny)
            # Directed 2-tile ledge jump: (cx+dx, cy+dy) must be a ledge facing d,
            # and landing tile (cx+2dx, cy+2dy) must be walkable (or allowed goal).
            # ShouldJumpLedge is checked before collision/elevation, so a ledge
            # jump never needs an elevation match.
            if m.ledge_at(nx, ny) == d:
                tx, ty = cx + 2 * dx, cy + 2 * dy
                if (m.in_bounds(tx, ty) and (tx, ty) not in avoid and (tx, ty) not in warp_tiles):
                    if (tx, ty) == goal:
                        if goal_ok:
                            yield (tx, ty)
                    elif m.walkable(tx, ty):
                        yield (tx, ty)

    @staticmethod
    def step_between(
        a: Tuple[int, int],
        b: Tuple[int, int],
        world_map: Optional[WorldMap] = None,
    ) -> Tuple[str, bool]:
        """Return ``(direction, is_ledge)`` for a single tile-path step ``a -> b``."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        for d, (vx, vy) in DIRS.items():
            if (vx, vy) == (dx, dy):
                return d, False
            if (2 * vx, 2 * vy) == (dx, dy):
                if world_map is not None and world_map.ledge_at(a[0] + vx, a[1] + vy) != d:
                    raise ValueError(f"2-tile step without matching ledge: {a} -> {b}")
                return d, True
        raise ValueError(f"not adjacent or ledge jump: {a} -> {b}")

    def path_steps(
        self,
        map_name: str,
        start: Tuple[int, int],
        path: Sequence[Tuple[int, int]],
    ) -> List["PathStep"]:
        """Convert a tile path from ``start`` into ``PathStep`` objects with ``is_ledge`` set."""
        from ..semantic_atlas import PathStep
        m = self.maps.get(map_name)
        steps: List[PathStep] = []
        cur = start
        for nxt in path:
            direction, is_ledge = self.step_between(cur, nxt, m)
            steps.append(PathStep(direction=direction, target_xy=nxt, is_ledge=is_ledge))
            cur = nxt
        return steps

    def reachable_tiles_from(
        self,
        map_name: str,
        start: Tuple[int, int],
        *,
        avoid_warps: bool = False,
        avoid: Optional[Set[Tuple[int, int]]] = None,
    ) -> Set[Tuple[int, int]]:
        """BFS of all tiles reachable from ``start`` under walkable + directed ledge rules.

        Postcondition: returned set contains ``start`` (if in bounds) and every tile
        reachable via 1-tile walks and directed 2-tile ledge jumps.
        """
        m = self.maps.get(map_name)
        if m is None or not m.in_bounds(*start):
            return set()
        avoid_set = avoid or set()
        warp_tiles = {(w.x, w.y) for w in m.warps} if avoid_warps else set()
        visited: Set[Tuple[int, int]] = {start}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt in self._neighbors(m, cur, avoid=avoid_set, warp_tiles=warp_tiles):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        return visited

    def encounter_tiles(self, map_name: str) -> List[Tuple[int, int]]:
        """Walkable encounter surface for ``map_name`` (tall grass, or cave/indoor land floor).

        Postcondition: returns tall-grass coordinates when the map has any;
        otherwise, if the map defines ``land_mons`` encounters, returns all
        passable floor tiles (``walkable`` and not a warp, ledge, or static
        object tile); otherwise returns ``[]``.
        """
        cache = getattr(self, "_encounter_tiles_cache", None)
        if cache is None:
            cache = {}
            self._encounter_tiles_cache = cache
        if map_name in cache:
            return cache[map_name]
        m = self.maps.get(map_name)
        if m is None:
            return []
        grass = m.grass_tiles()
        if grass:
            cache[map_name] = grass
            return grass
        if not m.has_land_encounters():
            cache[map_name] = []
            return []
        warps = {(w.x, w.y) for w in m.warps}
        objs = {(o.x, o.y) for o in m.objects}
        tiles = [
            (x, y)
            for y in range(m.height)
            for x in range(m.width)
            if m.walkable(x, y) and (x, y) not in warps and (x, y) not in objs
        ]
        cache[map_name] = tiles
        return tiles

    def _nearest_reachable_in_set(
        self,
        map_name: str,
        start: Tuple[int, int],
        targets: Set[Tuple[int, int]],
        *,
        avoid: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[Optional[Tuple[int, int]], Optional[List[Tuple[int, int]]]]:
        """Directed BFS from ``start`` to the nearest tile in ``targets``."""
        m = self.maps.get(map_name)
        if m is None or not m.in_bounds(*start) or not targets:
            return None, None
        avoid_set = avoid or set()
        warp_tiles = {(w.x, w.y) for w in m.warps}
        visited: Set[Tuple[int, int]] = {start}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur in targets:
                path: List[Tuple[int, int]] = []
                node = cur
                while node != start:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return cur, path
            for nxt in self._neighbors(m, cur, avoid=avoid_set, warp_tiles=warp_tiles):
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = cur
                    q.append(nxt)
        return None, None

    def nearest_reachable_grass(
        self,
        map_name: str,
        start: Tuple[int, int],
    ) -> Tuple[Optional[Tuple[int, int]], Optional[List[Tuple[int, int]]]]:
        """Nearest tall-grass tile reachable from ``start`` via directed BFS.

        Postcondition: returns ``(target_xy, path)`` with minimum step cost
        (1-tile walks and 2-tile ledge jumps both cost 1), or ``(None, None)``
        if no grass tile is reachable.  No Manhattan candidate cap is applied.
        """
        m = self.maps.get(map_name)
        if m is None:
            return None, None
        return self._nearest_reachable_in_set(map_name, start, set(m.grass_tiles()))

    def pick_encounter_targets(
        self,
        map_name: str,
        start: Tuple[int, int],
        *,
        avoid: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[Optional[Tuple[int, int]], Optional[List[Tuple[int, int]]]]:
        """Nearest reachable encounter tile on ``map_name`` from ``start``.

        Postcondition: uses tall grass if present, else passable ``land_mons``
        cave/indoor floor tiles; respects directed reachability (ledges) and
        tries ``avoid`` (visible NPCs) before falling back to static tiles.
        """
        targets = set(self.encounter_tiles(map_name))
        if not targets:
            return None, None
        if avoid:
            res = self._nearest_reachable_in_set(map_name, start, targets, avoid=avoid)
            if res[0] is not None:
                return res
        return self._nearest_reachable_in_set(map_name, start, targets)

    def find_tile_path(
        self,
        map_name: str,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        *,
        allow_goal_blocked: bool = False,
        avoid_warps: bool = False,
        avoid: Optional[Set[Tuple[int, int]]] = None,
    ) -> Optional[List[Tuple[int, int]]]:
        """Directed A* over one map's collision + one-way ledge grid.

        Postcondition: returns landing coordinates ``start+1 .. goal`` where
        2-tile ledge jumps appear as a single step to the landing tile (never
        standing on a ledge tile), or ``None`` if unreachable.
        """
        m = self.maps.get(map_name)
        if m is None:
            return None
        sx, sy = start
        gx, gy = goal
        if not m.in_bounds(sx, sy) or not m.in_bounds(gx, gy):
            return None
        goal_ok = m.walkable(gx, gy) or (allow_goal_blocked and m.ledge_at(gx, gy) is None)
        if not goal_ok:
            return None
        avoid_set = avoid or set()
        warp_tiles = {(w.x, w.y) for w in m.warps} if avoid_warps else set()
        if (gx, gy) in warp_tiles:
            warp_tiles.discard((gx, gy))
        open_heap: List[Tuple[int, int, Tuple[int, int]]] = []
        g_score: Dict[Tuple[int, int], int] = {(sx, sy): 0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        heapq.heappush(open_heap, ((abs(gx - sx) + abs(gy - sy)) // 2, 0, (sx, sy)))
        while open_heap:
            _, dist, cur = heapq.heappop(open_heap)
            if cur == (gx, gy):
                path = []
                while cur != (sx, sy):
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            if dist != g_score.get(cur):
                continue
            for nxt in self._neighbors(
                m, cur, avoid=avoid_set, warp_tiles=warp_tiles, goal=(gx, gy), goal_ok=goal_ok
            ):
                nd = dist + 1
                if nd < g_score.get(nxt, 10 ** 9):
                    g_score[nxt] = nd
                    parent[nxt] = cur
                    h = (abs(gx - nxt[0]) + abs(gy - nxt[1])) // 2
                    heapq.heappush(open_heap, (nd + h, nd, nxt))
        return None

    def path_to_adjacent(self, map_name: str, start: Tuple[int, int], target: Tuple[int, int],
                         *, avoid_warps: bool = True,
                         allow_distance_2: bool = True,
                         avoid: Optional[Set[Tuple[int, int]]] = None,
                         fallback_without_avoid: bool = True) -> Optional[Tuple[List[Tuple[int, int]], str]]:
        """Path to a reachable tile next to ``target`` plus facing dir.

        Distance 2 is the fallback for counter NPCs (nurse, shop clerk).
        ``avoid`` tiles (visible NPC/object sprites from live RAM) are tried first;
        if that blocks every approach the search falls back to the static map
        unless ``fallback_without_avoid`` is False. Warp approaches must pass
        False: the fallback walks straight into a live NPC parked on the only
        approach tile (Cerulean City House2 door blocked by the policeman before
        the S.S. Ticket), producing a permanent ``blocked walking`` loop.
        """
        m = self.maps.get(map_name)
        if m is None:
            return None
        best: Optional[Tuple[int, int, List[Tuple[int, int]], str]] = None
        for dist in (1, 2):
            if dist == 2 and not allow_distance_2:
                break
            for d in ("UP", "DOWN", "LEFT", "RIGHT"):
                dx, dy = DIRS[d]
                ax, ay = target[0] + dx * dist, target[1] + dy * dist
                if not m.walkable(ax, ay):
                    continue
                p = None
                if avoid:
                    p = self.find_tile_path(map_name, start, (ax, ay), avoid_warps=avoid_warps, avoid=avoid)
                if p is None and (not avoid or fallback_without_avoid):
                    p = self.find_tile_path(map_name, start, (ax, ay), avoid_warps=avoid_warps)
                if p is None:
                    continue
                if best is None or (dist, len(p)) < (best[0], best[1]):
                    best = (dist, len(p), p, OPPOSITE[d])
        if best is None:
            return None
        return best[2], best[3]

    # ----- tile regions (directed reachability incl. one-way ledges) -------
    def note_blocked(self, map_name: str, xy: Tuple[int, int]) -> None:
        """Record a runtime-blocking tile and invalidate region/route caches.

        Region ids are recomputed with blocked tiles treated as walls, so a
        sealed corridor removes that warp edge from the region graph instead of
        re-selecting a warp the bot can no longer reach on foot.  Entries expire
        after ``BLOCKED_TILE_TTL_SEC`` because the obstacle may be transient (a
        dropped input press, an NPC that moves, a taken fossil).
        """
        self._prune_blocked()
        name = str(map_name)
        tile = (int(xy[0]), int(xy[1]))
        self.blocked_tiles.setdefault(name, set()).add(tile)
        self._blocked_at.setdefault(name, {})[tile] = float(self._clock())
        strikes = self._blocked_strikes.setdefault(name, {})
        strikes[tile] = int(strikes.get(tile, 0) or 0) + 1
        self._invalidate_region_caches(name)

    def _blocked_ttl(self, map_name: str, tile: Tuple[int, int]) -> float:
        strike = int(self._blocked_strikes.get(str(map_name), {}).get(tile, 1) or 1)
        return min(float(self.BLOCKED_TILE_TTL_SEC) * (2 ** min(max(strike - 1, 0), 5)),
                   float(self.BLOCKED_TILE_MAX_TTL_SEC))

    def _invalidate_region_caches(self, map_name: Optional[str] = None) -> None:
        if map_name is None:
            self._region_cache.clear()
        else:
            self._region_cache.pop(str(map_name), None)
        self._region_graph_cache = None
        self._region_route_cache.clear()
        # SCC region ids are renumbered when blocked tiles change; the internal
        # edge dict is keyed on those ids (mirrors _apply_cut_tree_caches).
        internal = getattr(self, "_internal_region_edge_cache", None)
        if isinstance(internal, dict):
            if map_name is None:
                internal.clear()
            else:
                internal.pop(str(map_name), None)

    def _prune_blocked(self) -> int:
        """Drop runtime-blocking tiles past their TTL (strike-scaled)."""
        now = float(self._clock())
        dropped = 0
        for name in list(self._blocked_at):
            stamps = self._blocked_at[name]
            stale = [t for t, ts in stamps.items()
                     if now - ts >= self._blocked_ttl(name, t)]
            for t in stale:
                stamps.pop(t, None)
                self.blocked_tiles.get(name, set()).discard(t)
                dropped += 1
            if not stamps:
                self._blocked_at.pop(name, None)
                self.blocked_tiles.pop(name, None)
        if dropped:
            self._invalidate_region_caches()
        return dropped

    def locked_maps_for(self, state: Any) -> Set[str]:
        """Story-locked maps for this live state (currently: Saffron before Tea).

        Saffron City's gate guards block all four entrances with a scripted
        "road's closed" dialogue until the player has the Tea key item, so
        routing through Saffron (or targeting its Mart/Center/Gym) is a dead end.
        """
        try:
            items = getattr(getattr(state, "bag", None), "key_items", None) or []
            has_tea = any(str(getattr(it, "name", "") or "").strip().lower() == "tea"
                          and int(getattr(it, "qty", 0) or 0) > 0 for it in items)
        except Exception:
            # Fail closed: without a readable bag keep Saffron locked (fail-open
            # set() routed the bot back into the guard-dialogue bounce loop).
            return {n for n in self.maps if n == "SaffronCity" or n.startswith("SaffronCity_")}
        if has_tea:
            return set()
        return {n for n in self.maps if n == "SaffronCity" or n.startswith("SaffronCity_")}

    def set_state_locks(self, state: Any) -> None:
        """Refresh locked_maps from state; invalidate map/region route caches on change."""
        new = self.locked_maps_for(state)
        if new == self.locked_maps:
            return
        self.locked_maps = set(new)
        self._route_graph_cache.clear()
        self._region_route_cache.clear()

    ROUTE_EDGE_BAN_TTL_SEC = 300.0

    def ban_region_edge(self, key: Tuple, ttl: Optional[float] = None) -> bool:
        """Temporarily remove a routed (warp/border) edge from region planning.

        Called when the local path to an edge is blocked by map objects (e.g.
        the sleeping Snorlax on Route12 + an NPC in the only corridor): the
        same edge would otherwise be chosen and fail forever.  Returns True if
        the edge was newly banned.
        """
        if key in self.banned_region_edges:
            return False
        ttl_s = float(self.ROUTE_EDGE_BAN_TTL_SEC if ttl is None else ttl)
        self.banned_region_edges[key] = float(self._clock()) + ttl_s
        self._invalidate_region_caches()
        return True

    def unban_region_edge(self, key: Tuple) -> bool:
        if self.banned_region_edges.pop(key, None) is not None:
            self._invalidate_region_caches()
            return True
        return False

    def _prune_banned_edges(self) -> int:
        if not self.banned_region_edges:
            return 0
        now = float(self._clock())
        dead = [k for k, exp in self.banned_region_edges.items() if exp <= now]
        for k in dead:
            self.banned_region_edges.pop(k, None)
        if dead:
            self._invalidate_region_caches()
        return len(dead)

    def runtime_blocked_tiles(self, map_name: str) -> Set[Tuple[int, int]]:
        """Current (unexpired) runtime-blocking tiles on ``map_name``."""
        self._prune_blocked()
        return set(self.blocked_tiles.get(str(map_name), set()))

    def clear_blocked(self, map_name: Optional[str] = None) -> int:
        """Forget runtime-blocking tiles (one map, or all maps); true count removed.

        Navigation calls this when a route disappears although the static pack
        has one: a provisional block must never strand the bot permanently.
        """
        if map_name is None:
            n = sum(len(v) for v in self.blocked_tiles.values())
            self.blocked_tiles.clear()
            self._blocked_at.clear()
            self._blocked_strikes.clear()
            target: Optional[str] = None
        else:
            target = str(map_name)
            n = len(self.blocked_tiles.pop(target, set()))
            self._blocked_at.pop(target, None)
            self._blocked_strikes.pop(target, None)
        if n:
            self._invalidate_region_caches(target)
        return n

    def static_object_tiles(self, map_name: str) -> Set[Tuple[int, int]]:
        """Tiles that static map objects seal until an item/event clears them.

        CutTree objects: the packed map marks their tile walkable, so the
        region graph used to route through a cuttable tree the game refuses to
        step onto (Route 2 (16,62)/(15,69) sealed both ways north; the route
        picked the tree-blocked gatehouse warp forever).
        Snorlax: Route 12's Snorlax at (14,70) seals the one-tile corridor to
        the north gatehouse; without treating it as a wall the router picked
        the blocked north warp while the live walk avoid correctly refused it,
        trapping the bot at the Route 11 border.  Trainers, other NPCs and
        item balls are NOT permanent walls (defeated trainers are passable;
        item balls are pickups), so they stay out of the region graph and are
        handled by ``note_blocked`` once a walk step learns the tile is solid.
        """
        cached = self._static_object_cache.get(str(map_name))
        if cached is not None:
            return cached
        m = self.maps.get(str(map_name))
        tiles: Set[Tuple[int, int]] = set()
        if m is not None:
            for o in getattr(m, "objects", []) or []:
                ox, oy = getattr(o, "x", None), getattr(o, "y", None)
                if ox is None or oy is None:
                    continue
                script = str(getattr(o, "script", "") or "")
                if "CutTree" in script or "Snorlax" in script:
                    if "CutTree" in script and (str(map_name), int(ox), int(oy)) in self.cut_trees:
                        continue
                    tiles.add((int(ox), int(oy)))
        self._static_object_cache[str(map_name)] = tiles
        return tiles

    def sync_cut_tree_visit(self, map_name: str) -> None:
        """Cut trees are temporary in FRLG: they regrow when the map reloads.

        Keep ``cut_trees`` only for the current map visit (cleared whenever the
        player enters another map).  Persisting cuts across visits made routing
        think a regrown tree was open forever (Route9 (2,8) blocked, Cerulean
        garden exit (26,32) sealed on reload — the bot idled with no tasks).
        """
        if getattr(self, "_cut_visit_map", None) == str(map_name):
            return
        self._cut_visit_map = str(map_name)
        if self.cut_trees:
            self.cut_trees.clear()
            self._apply_cut_tree_caches()

    def attach_cut_tree_store(self, path: Any) -> None:
        """Load persisted cut-tree tiles from JSON and persist future cuts there."""
        try:
            self._cut_store = Path(path)
            if self._cut_store.exists():
                import json as _json
                data = _json.loads(self._cut_store.read_text())
                for item in data or []:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        self.cut_trees.add((str(item[0]), int(item[1]), int(item[2])))
                if self.cut_trees:
                    self._apply_cut_tree_caches()
        except Exception:
            pass

    def _apply_cut_tree_caches(self) -> None:
        self._static_object_cache.clear()
        self._region_cache.clear()
        self._region_graph_cache = None
        self._region_route_cache.clear()
        self._route_graph_cache.clear()
        cache = getattr(self, "_internal_region_edge_cache", None)
        if isinstance(cache, dict):
            cache.clear()

    def mark_cut_tree(self, map_name: str, xy: Tuple[int, int]) -> None:
        """Record a CutTree removed in-game: tile becomes walkable for routing."""
        key = (str(map_name), int(xy[0]), int(xy[1]))
        if key not in self.cut_trees:
            self.cut_trees.add(key)
            self._apply_cut_tree_caches()

    def is_cut_tree(self, map_name: str, xy: Tuple[int, int]) -> bool:
        return (str(map_name), int(xy[0]), int(xy[1])) in self.cut_trees

    def regions(self, map_name: str) -> dict:
        """Connected tile regions of ``map_name`` under directed moves.

        Edges are 1-tile walks plus one-way 2-tile ledge jumps, so a ledge that
        cannot be climbed splits the map into separate regions (Route 4's west
        and east halves are different regions; the real path is through Mt Moon).
        Runtime-blocked tiles (``blocked_tiles``) act as walls.
        Returns ``{"tile_region": {(x, y): rid}, "region_tiles": {rid: [(x, y), ...]}}``.
        """
        cached = self._region_cache.get(map_name)
        if cached is not None:
            # Runtime blocks may have expired since this map was cached.
            self._prune_blocked()
            cached = self._region_cache.get(map_name)
            if cached is not None:
                return cached
        m = self.maps.get(map_name)
        if m is None:
            return {"tile_region": {}, "region_tiles": {}}
        blocked = self.runtime_blocked_tiles(map_name) | self.static_object_tiles(map_name)
        # Strongly connected components (Kosaraju), NOT a forward flood fill.
        # A flood fill from the first walkable tile absorbs every tile reachable
        # from it even when they cannot get back (Route 4's west->east ledge
        # slope merges the east pocket into the west region); the router then
        # claims the east pocket is in the same region as MtMoon's warp (32,5)
        # and plans an unreachable warp instead of the real loop.  SCC keeps
        # one-way tiles in separate regions so warp/border edges are valid.
        tiles: List[Tuple[int, int]] = []
        adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for y in range(m.height):
            if y >= len(m.collision):
                break
            for x in range(min(m.width, len(m.collision[y]))):
                xy = (x, y)
                if not m.walkable(x, y) or xy in blocked:
                    continue
                tiles.append(xy)
                adj[xy] = []
        for xy in tiles:
            for nxt in self._neighbors(m, xy, avoid=blocked, warp_tiles=set()):
                if nxt in adj:
                    adj[xy].append(nxt)
        radj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {xy: [] for xy in tiles}
        for xy, outs in adj.items():
            for nxt in outs:
                radj[nxt].append(xy)
        # iterative DFS for finishing order
        seen: Set[Tuple[int, int]] = set()
        order: List[Tuple[int, int]] = []
        for start in tiles:
            if start in seen:
                continue
            seen.add(start)
            stack: List[Tuple[Tuple[int, int], int]] = [(start, 0)]
            while stack:
                node, idx = stack[-1]
                outs = adj[node]
                if idx < len(outs):
                    stack[-1] = (node, idx + 1)
                    nxt = outs[idx]
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append((nxt, 0))
                else:
                    stack.pop()
                    order.append(node)
        tile_region: Dict[Tuple[int, int], int] = {}
        region_tiles: Dict[int, List[Tuple[int, int]]] = {}
        rid = 0
        for start in reversed(order):
            if start in tile_region:
                continue
            q = deque([start])
            tile_region[start] = rid
            cells = [start]
            while q:
                cur = q.popleft()
                for nxt in radj.get(cur, ()):
                    if nxt not in tile_region:
                        tile_region[nxt] = rid
                        cells.append(nxt)
                        q.append(nxt)
            region_tiles[rid] = cells
            rid += 1
        cached = {"tile_region": tile_region, "region_tiles": region_tiles}
        self._region_cache[map_name] = cached
        return cached

    def region_of(self, map_name: str, xy: Tuple[int, int]) -> Optional[int]:
        """Region id containing ``xy`` (warp/script tiles fall back to an adjacent walkable tile)."""
        m = self.maps.get(map_name)
        if m is None:
            return None
        xy = (int(xy[0]), int(xy[1]))
        r = self.regions(map_name)["tile_region"]
        if xy in r:
            return r[xy]
        best: Optional[Tuple[int, int]] = None
        for d, (dx, dy) in DIRS.items():
            for dist in (1, 2):
                t = (xy[0] + dx * dist, xy[1] + dy * dist)
                if t in r and (best is None or dist < best[0]):
                    best = (dist, r[t])
        return best[1] if best is not None else None

    def _internal_region_edges(self, map_name: str) -> Dict[int, List["RegionEdge"]]:
        """Directed intra-map edges between SCC regions (ledges / one-way steps).

        Called lazily when ``find_region_route`` expands a node, so large maps
        with one region pay nothing.  Internal hops are traversed by Dijkstra
        but omitted from the returned edge list: the tile A* handles the actual
        in-map movement between the existing warp/border hops.
        """
        cache = getattr(self, "_internal_region_edge_cache", None)
        if cache is None:
            cache = {}
            self._internal_region_edge_cache = cache
        if map_name in cache:
            return cache[map_name]
        out: Dict[int, List["RegionEdge"]] = {}
        m = self.maps.get(map_name)
        if m is None:
            cache[map_name] = out
            return out
        reg = self.regions(map_name)
        tr = reg["tile_region"]
        blocked = self.runtime_blocked_tiles(map_name) | self.static_object_tiles(map_name)
        seen: Set[Tuple[int, int]] = set()
        for xy, rid in tr.items():
            for nxt in self._neighbors(m, xy, avoid=blocked, warp_tiles=set()):
                nrid = tr.get(nxt)
                if nrid is None or nrid == rid or (rid, nrid) in seen:
                    continue
                seen.add((rid, nrid))
                out.setdefault(rid, []).append(
                    RegionEdge(map_name, rid, map_name, nrid, "internal"))
        cache[map_name] = out
        return out

    def _build_region_graph(self) -> Dict[Tuple[str, int], List[RegionEdge]]:
        if self._region_graph_cache is not None:
            return self._region_graph_cache
        graph: Dict[Tuple[str, int], List[RegionEdge]] = {}
        for map_name, m in self.maps.items():
            for c in m.connections:
                for ex in self.border_exits(map_name, c.direction):
                    src_r = self.region_of(map_name, ex)
                    if src_r is not None and (map_name, src_r, "border", c.direction) in self.banned_region_edges:
                        continue
                    bd = self.border_dest(map_name, c.direction, ex)
                    if src_r is None or bd is None:
                        continue
                    dst_r = self.region_of(bd[0], bd[1])
                    if dst_r is None:
                        continue
                    graph.setdefault((map_name, src_r), []).append(
                        RegionEdge(map_name, src_r, bd[0], dst_r, "border", direction=c.direction))
            for w in m.warps:
                if not w.dest_map:
                    continue
                src_r = self.region_of(map_name, (w.x, w.y))
                if src_r is None:
                    continue
                if (map_name, src_r, "warp", (w.x, w.y)) in self.banned_region_edges:
                    continue
                dest = self.warp_destination(map_name, w)
                if dest is None or dest[1] is None:
                    continue
                dmap, dxy = dest
                dst_r = self.region_of(dmap, dxy)
                if dst_r is None:
                    continue
                graph.setdefault((map_name, src_r), []).append(
                    RegionEdge(map_name, src_r, dmap, dst_r, "warp", warp_xy=(w.x, w.y)))
        self._region_graph_cache = graph
        return graph

    def reachable_region_nodes(self, from_map: str, from_xy: Optional[Tuple[int, int]]) -> Set[Tuple[str, int]]:
        """All (map, region) graph nodes reachable from a tile.

        Same traversal/filters as ``find_region_route`` (locked maps, banned
        region edges, internal SCC hops) but walks the whole reachable subgraph
        once.  Used by the planner to test whether cutting a tree opens
        anything new without rebuilding caches per candidate.
        """
        if from_map not in self.maps or from_xy is None:
            return set()
        self._prune_blocked()
        self._prune_banned_edges()
        start_r = self.region_of(from_map, from_xy)
        if start_r is None:
            return set()
        locked = frozenset(getattr(self, "locked_maps", set()) or ())
        start = (str(from_map), start_r)
        seen: Set[Tuple[str, int]] = {start}
        stack = [start]
        graph = self._build_region_graph()
        while stack:
            cur = stack.pop()
            cur_map, cur_rid = cur
            edges = list(graph.get(cur, []))
            edges.extend(self._internal_region_edges(cur_map).get(cur_rid, []))
            for e in edges:
                if e.to_map in locked and e.to_map != from_map:
                    continue
                nxt = (e.to_map, e.to_region)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def cut_tree_opens_route(self, map_name: str, xy: Tuple[int, int],
                             reachable: Optional[Set[Tuple[str, int]]] = None,
                             from_map: Optional[str] = None,
                             from_xy: Optional[Tuple[int, int]] = None) -> bool:
        """True when cutting the tree at ``xy`` opens a path toward another map.

        Cut trees regrow whenever the map reloads, so only cut one that
        actually gates progress: one adjacent tile must be reachable now, the
        opposite side's region must not be reachable, and that blocked side must
        connect onward (warp/border) to a different map.  Trees touching one
        region only, or opening a same-map dead-end pocket with no onward
        connection, return False.
        """
        mname = str(map_name)
        m = self.maps.get(mname)
        if m is None:
            return False
        if reachable is None:
            if from_map is None or from_xy is None:
                return False
            reachable = self.reachable_region_nodes(from_map, from_xy)
        tr = self.regions(mname)["tile_region"]
        x, y = int(xy[0]), int(xy[1])
        nbr_regs: Set[int] = set()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not m.walkable(nx, ny):
                continue
            r = tr.get((nx, ny))
            if r is not None:
                nbr_regs.add(r)
        if len(nbr_regs) < 2:
            return False
        reach_r = {r for r in nbr_regs if (mname, r) in reachable}
        unreach_r = nbr_regs - reach_r
        if not reach_r or not unreach_r:
            return False
        locked = frozenset(getattr(self, "locked_maps", set()) or ())
        base_map = str(from_map or map_name)
        graph = self._build_region_graph()
        stack = [(mname, r) for r in unreach_r]
        seen = set(stack)
        while stack:
            cur = stack.pop()
            cur_map, cur_rid = cur
            if cur_map != mname:
                return True
            edges = list(graph.get(cur, []))
            edges.extend(self._internal_region_edges(cur_map).get(cur_rid, []))
            for e in edges:
                if e.to_map in locked and e.to_map != base_map:
                    continue
                nxt = (e.to_map, e.to_region)
                if nxt in seen or nxt in reachable:
                    continue
                seen.add(nxt)
                stack.append(nxt)
        return False

    def find_region_route(
        self,
        from_map: str,
        from_xy: Optional[Tuple[int, int]],
        to_map: str,
        to_xy: Optional[Tuple[int, int]] = None,
    ) -> Optional[List[RegionEdge]]:
        """Route on (map, region) nodes from tile ``from_xy`` to ``to_map`` (or ``to_xy``).

        Returns [] when already in a target region, None when no directed route
        exists (e.g. Route 4 west cannot reach Route 4 east on foot).
        """
        if from_map not in self.maps or to_map not in self.maps:
            return None
        if from_xy is None:
            return None
        self._prune_blocked()
        self._prune_banned_edges()
        locked = frozenset(getattr(self, "locked_maps", set()) or ())
        if to_map in locked and to_map != from_map:
            return None
        key = (from_map, int(from_xy[0]), int(from_xy[1]), to_map,
               (int(to_xy[0]), int(to_xy[1])) if to_xy is not None else None,
               tuple(sorted(locked)))
        if key in self._region_route_cache:
            return self._region_route_cache[key]
        start_region = self.region_of(from_map, from_xy)
        if start_region is None:
            self._region_route_cache[key] = None
            return None
        targets: Set[Tuple[str, int]] = set()
        if to_xy is not None:
            tr = self.region_of(to_map, to_xy)
            if tr is None:
                self._region_route_cache[key] = None
                return None
            targets.add((to_map, tr))
        else:
            for rid in self.regions(to_map)["region_tiles"]:
                targets.add((to_map, rid))
        start = (from_map, start_region)
        if start in targets:
            self._region_route_cache[key] = []
            return []
        graph = self._build_region_graph()
        dist: Dict[Tuple[str, int], int] = {start: 0}
        prev: Dict[Tuple[str, int], Tuple[Tuple[str, int], RegionEdge]] = {}
        heap: List[Tuple[int, int, Tuple[str, int]]] = [(0, 0, start)]
        counter = 1
        result: Optional[List[RegionEdge]] = None
        while heap:
            d, _, cur = heapq.heappop(heap)
            if d != dist.get(cur):
                continue
            if cur in targets:
                hops: List[RegionEdge] = []
                while cur != start:
                    parent_node, e = prev[cur]
                    if e.kind != "internal":
                        hops.append(e)
                    cur = parent_node
                hops.reverse()
                result = hops
                break
            cur_map_name, cur_rid = cur
            expanded = list(graph.get(cur, []))
            expanded.extend(self._internal_region_edges(cur_map_name).get(cur_rid, []))
            for e in expanded:
                if e.to_map in locked and e.to_map != from_map:
                    continue
                nxt = (e.to_map, e.to_region)
                nd = d + (1 if e.kind in ("border", "internal") else 2)
                if nd < dist.get(nxt, 10 ** 9):
                    dist[nxt] = nd
                    prev[nxt] = (cur, e)
                    counter += 1
                    heapq.heappush(heap, (nd, counter, nxt))
        if len(self._region_route_cache) > 512:
            self._region_route_cache.clear()
        self._region_route_cache[key] = result
        return result

    # ----- map graph -------------------------------------------------------
    def _edges_from(self, map_name: str) -> List[MapEdge]:
        if map_name in self._edge_cache:
            return self._edge_cache[map_name]
        m = self.maps.get(map_name)
        edges: List[MapEdge] = []
        if m is not None:
            for c in m.connections:
                # Only keep a border edge if at least one exit tile is walkable.
                if self.border_exits(map_name, c.direction):
                    edges.append(MapEdge(map_name, c.map_name, "border", direction=c.direction))
            for w in m.warps:
                if w.dest_map and w.dest_map != map_name:
                    dest = self.warp_destination(map_name, w)
                    entry = dest[1] if dest else None
                    edges.append(MapEdge(map_name, w.dest_map, "warp",
                                         warp_xy=(w.x, w.y), entry_xy=entry))
        self._edge_cache[map_name] = edges
        return edges

    def _route_graph(self, start_map: str) -> Tuple[Dict[str, int], Dict[str, Tuple[str, MapEdge]]]:
        cached = self._route_graph_cache.get(start_map)
        if cached is not None:
            return cached
        dist: Dict[str, int] = {start_map: 0}
        prev: Dict[str, Tuple[str, MapEdge]] = {}
        heap: List[Tuple[int, int, str]] = [(0, 0, start_map)]
        counter = 1
        while heap:
            d, _, cur = heapq.heappop(heap)
            if d != dist.get(cur):
                continue
            for e in self._edges_from(cur):
                if e.to_map not in self.maps:
                    continue
                if e.to_map in getattr(self, "locked_maps", ()) and e.to_map != start_map:
                    continue
                nd = d + (1 if e.kind == "border" else 2)
                if nd < dist.get(e.to_map, 10 ** 9):
                    dist[e.to_map] = nd
                    prev[e.to_map] = (cur, e)
                    counter += 1
                    heapq.heappush(heap, (nd, counter, e.to_map))
        result = (dist, prev)
        if len(self._route_graph_cache) < 64:
            self._route_graph_cache[start_map] = result
        return result

    def map_distances(self, start_map: str) -> Dict[str, int]:
        if start_map not in self.maps:
            return {}
        return self._route_graph(start_map)[0]

    def find_map_route(self, start_map: str, goal_map: str) -> Optional[List[MapEdge]]:
        """Dijkstra over the map graph (cached per start map)."""
        if start_map == goal_map:
            return []
        if start_map not in self.maps or goal_map not in self.maps:
            return None
        dist, prev = self._route_graph(start_map)
        if goal_map not in dist:
            return None
        hops: List[MapEdge] = []
        cur = goal_map
        while cur != start_map:
            p, e = prev[cur]
            hops.append(e)
            cur = p
        hops.reverse()
        return hops

    # ----- encounters & major trainers ------------------------------------
    def where_to_find(self, species_id: int, from_map: Optional[str] = None) -> List[dict]:
        """Ranked places a species can be found, nearest map graph distance first."""
        cands = self.maps_with_species(species_id)
        if not cands:
            return []
        if from_map:
            scored = []
            for c in cands:
                route = self.find_map_route(from_map, c["map"]) if from_map in self.maps else None
                cost = len(route) if route is not None else 99 + len(scored)
                scored.append((cost, c))
            scored.sort(key=lambda t: t[0])
            return [c for _, c in scored]
        return cands

    def gym_for_badge(self, badge_index: int) -> Optional[dict]:
        for t in self.major_trainers:
            if t.get("kind") == "gym" and int(t.get("order", 0)) == badge_index:
                return t
        return None

    def major_trainer_by_id(self, trainer_id: int) -> Optional[dict]:
        for t in self.major_trainers:
            if int(t.get("trainer_id", -1)) == int(trainer_id):
                return t
        return None

    def heal_map_for(self, map_name: str) -> Optional[str]:
        """Nearest healing NPC map reachable from ``map_name`` (by map-graph hops)."""
        if map_name in self.heal_npcs:
            return map_name
        best: Optional[Tuple[int, str]] = None
        for hmap in self.heal_npcs:
            route = self.find_map_route(map_name, hmap)
            if route is None:
                continue
            if best is None or len(route) < best[0]:
                best = (len(route), hmap)
        return best[1] if best else None
