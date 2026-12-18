# Phase 1i: Cave Encounter Surface & Unlatched Task-Pause Recovery

## Live Failure Trace (Run 3, 2026-12-18 ~11:18 UTC)
- `[v10 step 449] catch map=MtMoon_B2F, species_id=35 -> running: task failed: MtMoon_B2F has no tall grass`
- Followed by `loop guard stopped task: repeated action catch:nograss on unchanged state (x3..x7964)`
- Followed by `[v10 step ...] -> stalled: task paused: repeated_action (needs unknown prerequisite)` every tick for ~240k ticks with no checkpoints written.

## Root Causes
1. **Tall-grass-only encounter search**: `CatchSkill` and `TrainSkill` checked `m.grass_tiles()` and `World.nearest_reachable_grass()` exclusively. Cave and indoor maps with `land_mons` encounters (such as `MtMoon_B2F`) have `0` tall-grass tiles, so every cave catch/train task failed with `catch:nograss` / `train:nograss`.
2. **Latched `_pending_failure` pause loop**: When `LoopGuard` exhausted retries on `catch:nograss` (or masked it with `repeated_action` before `failed` was handled), `EngineV10._pending_failure` was marked `paused=True` with no `required_state`. `Planner.prerequisite_task` returned `None`, and `EngineV10.tick` did not seed `blocked_keys` with the paused task or clear `_pending_failure` after emitting `stalled`, causing `stalled: task paused` to repeat every tick indefinitely.
3. **Checkpoint starvation**: The early returns for `chosen is None` (`stalled` and `idle`) and task-failure / loop-guard drops passed `extra_checkpoint=False`, so `maybe_checkpoint` never ran while paused.

## Changes Made
- **`src/v10/world.py`**:
  - Added `WorldMap.has_land_encounters()`, `World.encounter_tiles(map_name)` (tall grass if present, else passable `land_mons` floor tiles excluding warps, ledges, and static objects), and `World.pick_encounter_targets(map_name, start, avoid=...)` sharing `_nearest_reachable_in_set` directed BFS with `nearest_reachable_grass`.
- **`src/v10/skills.py`**:
  - Updated `CatchSkill` and `TrainSkill` (`_pick_map`, `_resolve_map`, `step`) to use `encounter_tiles`, `pick_encounter_targets`, and `_adjacent_encounter_step` (avoiding visible NPCs), emitting `required_state="encounter_site"` on `nograss` only when no encounter surface exists.
- **`src/v10/planner.py`**:
  - Added `Planner._encounter_site_reachable` and `_filter_catch_locs` so `catch_candidates` excludes maps with no encounter surface or only unreachable encounter regions, recording skip reasons in `Planner.last_skipped_candidates`.
  - Updated `Planner.prerequisite_task` to return `None` for `encounter_site` / `nograss` reasons.
- **`src/v10/runner.py`**:
  - Seeded `blocked` with `self._pending_failure["task"]` when paused so `Planner.next_task` skips to the next candidate and clears `_pending_failure`.
  - When no candidate exists, emits `stalled` once and clears `_pending_failure` so subsequent ticks wait out the guard cooldown as `idle` and re-arm afterward.
  - Enabled `extra_checkpoint=True` on stable-overworld `stalled`, `idle`, `failed/blocked`, and loop-guard ticks.
  - Moved `LoopGuard.check_action` after `done`/`failed`/`blocked` handling and called `forget_action` when `check_action` trips.

## Test Evidence
- Added `tests/test_v10_cave_catch.py` (5 tests):
  - `test_synthetic_cave_encounter_tiles_and_skills_walk_floor`
  - `test_mt_moon_b2f_real_pack_encounter_tiles_and_planner`
  - `test_planner_excludes_unreachable_grass_and_maps_nograss_prereq_none`
  - `test_paused_candidate_skips_to_next_candidate_and_clears_pending_failure`
  - `test_no_candidate_paused_emits_stalled_once_rearms_and_writes_checkpoint`
- Updated `tests/test_v10_catch_reachability.py::test_catch_candidates_exclude_water_only_species` to use `(12, 6)` on `Route4` (outside `Route4_PokemonCenter_1F`) instead of the 2-tile walled-off decorative alcove `(10, 1)`.
- Full suite `/home/freegeek/work/venv/bin/python -m pytest -q`: **311 passed**.
