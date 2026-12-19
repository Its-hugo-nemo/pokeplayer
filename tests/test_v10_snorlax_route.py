"""Route 12 Snorlax must split the region graph at its chokepoint."""
from src.v10.world import World

WORLD = World.load()


def test_route12_snorlax_blocks_north_gatehouse_warp():
    assert (14, 70) in WORLD.static_object_tiles("Route12")
    route = WORLD.find_region_route("Route12", (0, 70), "LavenderTown_PokemonCenter_1F", None)
    assert route is not None
    assert route[0].kind == "border" and route[0].direction == "LEFT"
    assert all(not (e.kind == "warp" and e.warp_xy == (14, 21)) for e in route)


def test_route12_can_still_route_back_to_vermilion_center():
    route = WORLD.find_region_route("Route12", (0, 70), "VermilionCity_PokemonCenter_1F", None)
    assert route is not None
    assert route[0].kind == "border" and route[0].direction == "LEFT"
    assert route[-1].kind == "warp"
    assert route[-1].to_map == "VermilionCity_PokemonCenter_1F"
