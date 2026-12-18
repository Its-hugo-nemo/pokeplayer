# Phase 1e: One-Way Ledges in World Pack, Directed A*, and Navigator

## Root Cause
- `data/v10_world.json` (version 1) recorded collision (`'0'`/`'1'`) and `tall_grass`, but did not extract one-way ledge metatile behaviors (`MB_JUMP_EAST=0x38`, `MB_JUMP_WEST=0x39`, `MB_JUMP_NORTH=0x3A`, `MB_JUMP_SOUTH=0x3B`).
- Because ledge tiles have collision `0` in `blockdata`, `WorldMap.walkable()` treated them as normal standable tiles, so A* routed onto and backwards across one-way ledges, or failed when ledges split a map (e.g., `Route4` from `(11, 19)` had no path to the `RIGHT` border, while `Route4` from `(32, 5)` required 2 southward ledge jumps to reach Cerulean).
- `World.nearest_reachable_grass()` previously capped candidates at the 96 nearest by Manhattan distance, which could miss reachable grass behind a ledge on maps with >96 closer unreachable grass tiles.
- `NavigateSkill` returned untyped `"failed"` outcomes without `required_state="route"` when border exits or warps were unreachable from the current tile.

## Changes Made
- **`tools/v10_extract_world.py`**:
  - Extracted per-map `ledges` rows (`'.'` none, `'E'`/`'W'`/`'N'`/`'S'` for `0x38`–`0x3B`) from `metatile_attributes.bin` alongside `tall_grass`.
  - Bumped pack `version` from `1` to `2` and regenerated `data/v10_world.json` (425 maps, 1,718,189 bytes). Confirmed `Route4` has `E: 9, W: 17, S: 161` ledges and `Route3` has `S: 42` ledges.
- **`src/v10/world.py`**:
  - Added `WorldMap.ledges` (normalized to `width` x `height` in `__post_init__`), `WorldMap.ledge_at(x, y)`, and updated `WorldMap.walkable(x, y)` to return `False` for any ledge tile.
  - Updated `World.find_tile_path` to use `World._neighbors` (1-tile walks + directed 2-tile ledge jumps at cost 1 with admissible `h // 2` heuristic; no reverse edges).
  - Added `World.step_between`, `World.path_steps` (emitting `PathStep(..., is_ledge=True)` for 2-tile jumps), and `World.reachable_tiles_from` (directed BFS).
  - Replaced `World.nearest_reachable_grass` 96-candidate Manhattan cap with uncapped directed multi-goal BFS from `start`.
- **`src/v10/skills.py`**:
  - Updated `_walk_tiles` to resolve `(direction, is_ledge)` via `World.step_between` and pass `is_ledge=is_ledge` to `PathStep` so Navigator, CatchSkill, and TrainSkill emit 1-press 2-tile ledge jumps.
  - Updated `NavigateSkill.step` unreachable border/warp/local-path failures to set `reason=...` and `required_state="route"`.

## Test Evidence
- Added `tests/test_v10_ledges.py` (6 tests):
  - `test_synthetic_one_way_ledge_row_and_non_standable`: north->south yields a single `is_ledge=True` `PathStep` landing 2 tiles away; south->north returns `None`; ledge tiles are never standable or suggested as goals.
  - `test_ledge_grid_alignment_short_rows`: short/missing ledge rows pad cleanly to collision grid dimensions.
  - `test_real_pack_route4_ledges_and_cerulean_route`: `Route4 (11, 19)` has 0/8 reachable `RIGHT` exits and `NavigateSkill("CeruleanCity")` fails with `required_state="route"`; `Route4 (32, 5)` reaches `RIGHT` border via >=1 ledge jump; `Route3 -> MtMoon_1F -> Route4 -> CeruleanCity` segments resolve cleanly.
  - `test_nearest_reachable_grass_beyond_96_manhattan_cap`: finds reachable grass at `(18, 18)` behind a ledge even when 121 closer grass tiles are unreachable.
  - `test_planner_and_catch_grass_reachable_only_via_ledge`: `reachable_tiles_from`, `Planner.catch_candidates`, and `CatchSkill` cross a ledge to reach the only grass patch.
  - `test_navigator_emits_is_ledge_pathstep`: `NavigateSkill` emits `PathStep(is_ledge=True)` on the fake driver.
- Full suite `/home/freegeek/work/venv/bin/python -m pytest -q`: **288 passed**.

## Open Risks
- **Map-level Dijkstra (`find_map_route`)**: `Route3 -> CeruleanCity` still sees a border edge `Route3 -> Route4 -> CeruleanCity` because `World._edges_from` checks `border_exits` at the map level rather than per-region connectivity; `NavigateSkill` now fails cleanly with `required_state="route"` when on the wrong side of `Route4`, but multi-region map-graph splitting (e.g., `Route4_West` vs `Route4_East`) is left for planner/route-graph follow-up.
- **Live emulator timing**: ledge jump execution in `FrameDriver.walk_step` (`is_ledge=True`) relies on `config.ledge_wait_frames`; verified against `FakeWorldDriver` here, not on a live LeafGreen ROM run.
