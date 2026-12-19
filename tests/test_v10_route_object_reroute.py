"""Region router: an edge proven unreachable (sealed by map objects) is skipped
when an alternative region route exists, and the ban is rolled back otherwise."""
from __future__ import annotations

from types import SimpleNamespace

from src.v10.skills import _ban_route_edge, _route_edge_key, _try_reroute_after_ban
from src.v10.world import World


def test_route12_pocket_escape_edge_is_open_and_warp_is_snorlax_sealed():
    """Live stall checkpoint: Route12 (0,70) behind sleeping Snorlax (14,70) +
    NPC Chip (9,40).  The (14,21) north-entrance warp cannot be approached with
    map objects avoided, while the region router's first edge out of the pocket
    is the OPEN west border to Route11 (the direction the bot must take)."""
    world = World.load()
    start = (0, 70)
    m = world.map("Route12")
    avoid = {(int(o.x), int(o.y)) for o in (m.objects or [])}
    assert (14, 70) in avoid  # Snorlax object in the pack

    # The north-entrance warp is object-sealed (no avoid path from the pocket).
    assert world.find_tile_path("Route12", start, (14, 21), allow_goal_blocked=True,
                                avoid_warps=True, avoid=avoid) is None
    route = world.find_region_route("Route12", start, "LavenderTown_PokemonCenter_1F", None)
    assert route and route[0].kind == "border" and route[0].direction == "LEFT"
    # ...and that west border exit IS reachable with objects avoided.
    exits = [ex for ex in world.border_exits("Route12", "LEFT")
             if world.region_of("Route12", ex) == route[0].from_region]
    assert exits
    assert any(world.find_tile_path("Route12", start, ex, allow_goal_blocked=True,
                                    avoid_warps=True, avoid=avoid) is not None for ex in exits)

    # Ban mechanics: the warp edge from the pocket region can be banned, is then
    # absent from a rebuilt region graph, re-ban is a no-op, and TTL expiry
    # restores it.
    from src.v10.world import RegionEdge
    src_r = world.region_of("Route12", (14, 21))
    edge = RegionEdge("Route12", src_r, "Route12_NorthEntrance_1F",
                      world.region_of("Route12_NorthEntrance_1F", (5, 1)) or 0,
                      "warp", warp_xy=(14, 21))
    key = _route_edge_key(edge)
    assert key == ("Route12", src_r, "warp", (14, 21))
    assert _ban_route_edge(world, edge) is True
    graph = world._build_region_graph()
    assert all(e.warp_xy != (14, 21) for e in graph.get(("Route12", src_r), []))
    assert world.ban_region_edge(key) is False
    now = world._clock()
    world._clock = lambda: now + world.ROUTE_EDGE_BAN_TTL_SEC + 1.0
    assert world._prune_banned_edges() == 1
    graph = world._build_region_graph()
    assert any(e.warp_xy == (14, 21) for e in graph.get(("Route12", src_r), []))


def test_try_reroute_bans_only_when_alternate_route_exists():
    """Occupied warp with no other route (Cerulean policeman case): no ban is
    kept, the world stays clean and the original fast-fail is reported."""
    edge = SimpleNamespace(kind="warp", from_map="M", from_region=1, warp_xy=(4, 5))
    st = SimpleNamespace(x=0, y=0)

    class FakeWorld:
        def __init__(self, alt):
            self.banned = set()
            self.alt = alt

        def ban_region_edge(self, key):
            if key in self.banned:
                return False
            self.banned.add(key)
            return True

        def unban_region_edge(self, key):
            self.banned.discard(key)
            return True

        def find_region_route(self, *_a, **_k):
            return self.alt

    w = FakeWorld(alt=None)  # no alternative -> roll back
    assert _try_reroute_after_ban(w, edge, "M", st, "T", None, 0) is False
    assert w.banned == set()

    w = FakeWorld(alt=[])  # alternative exists (empty route qualifies) -> keep ban
    assert _try_reroute_after_ban(w, edge, "M", st, "T", None, 0) is True
    assert w.banned == {("M", 1, "warp", (4, 5))}

    # Depth guard stops runaway rerouting.
    assert _try_reroute_after_ban(FakeWorld(alt=[]), edge, "M", st, "T", None, 12) is False


def test_ban_route_edge_keys_for_warp_and_border():
    calls = []

    class W:
        def ban_region_edge(self, key):
            calls.append(key)
            return True

    w = W()
    assert _ban_route_edge(w, SimpleNamespace(kind="warp", from_map="M", from_region=2,
                                              warp_xy=(14, 21)))
    assert _ban_route_edge(w, SimpleNamespace(kind="border", from_map="M", from_region=3,
                                              direction="UP", warp_xy=None))
    assert calls == [("M", 2, "warp", (14, 21)), ("M", 3, "border", "UP")]
    assert _ban_route_edge(w, SimpleNamespace(kind="internal", from_map="M", from_region=0)) is False
