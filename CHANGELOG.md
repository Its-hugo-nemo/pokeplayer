# Changelog

## Unreleased

### Fixed (V10 catch window — chip before throwing)
- **`src/v10/battle_policy.py`**: `intent == "catch"` threw a ball immediately at any enemy HP, burning Poke Balls on full-HP targets. The policy now throws only for a shiny or when `enemy.hp_pct <= CATCH_HP_THRESHOLD_PCT` (35), and otherwise chips with the best `safe_catch_chip` move (fallback: any damaging move whose worst-case band cannot KO) before throwing. It throws at once only when no move can chip without a KO. Tests: `tests/test_v10_core.py::test_battle_policy_chips_catch_target_before_throwing`.

### Added / Fixed (P2a — FRLG elevation+water nav, even-party EXP split)
- **Walkable grid now models the engine's elevation and water blocks (`tools/v10_extract_world.py`, `data/v10_world.json`, `src/v10/world.py`)**:
  - Extracted per-map `elevation` rows (bits 12-15 of each layout block) and `water` rows (surfable metatile behaviors 0x10-0x13/0x15/0x1A/0x1B/0x50-0x53).
  - `WorldMap.walkable` excludes water (collision 0 because Surf passes, but the bot has no Surf skill); `elevation_compatible` applies `IsElevationMismatchAt` (source 0 wildcard, destination 0/15 wildcard, else equal — source 15 is not a wildcard). Used in `_neighbors`, `border_dest`, and every route/region/reachability caller. Ledge jumps ignore elevation (ShouldJumpLedge precedes collision).
  - Root cause: live Route24 water tiles are collision 0 / elevation 1; the bot walked RIGHT into x=6 for hours (428 blocked-walk lines since the last restart) and the commander kept offering unreachable tasks.
  - `World.note_blocked` doubles a tile's block TTL per repeat strike (120s capped 1800s) so a permanently refused tile is not retried every 2 minutes.
- **Even-party training: lead swap + first-action EXP split (`src/menu_fsms.py`, `src/v10/skills.py`, `src/v10/runner.py`, `src/v10/ledger.py`, `src/v10/commander.py`)**:
  - Fixed `PartyMenuFSM.swap_party_lead`: the "Move to where?" prompt moves `gPartyMenu.slotId2`, not `slotId` (`PartyMenuActuator.navigate(use_slot2=True)`), the selection window is verified by its "Do what with this PKMN?" text, and the swap postcondition is `party[0].pid == target pid` polled through the slide animation without pressing B.
  - `TrainSkill` swaps the weakest healthy non-egg member into the lead during even training; `BattleSkill` switches on the first action of a battle from that weak lead to the strongest healthy partner. FRLG orders switch actions before all moves, so the trainee never takes a hit, stays alive, and gets half the battle's EXP (Cmd_getexp counts HP>0 participants only).
  - `train(even=1,spread=2)` is offered first whenever the bench is uneven, independent of `memory.goal_focus` (the commander had overwritten focus to beat_major_trainers and the bench stayed L4-8).
  - `ledger.even_party_state`: carry (highest level) excluded; bench is even when weakest is within 2 levels of the second-highest (2-mon party compares against its highest). Eggs excluded from `party_levels`.
- **Tests**: `tests/test_v10_elevation_nav.py` (Route24 replay of live blocked pairs, elevation decomp cases, Route4 water shortcut), `tests/test_v10_even_party.py` (lead swap, first-action split, focus-independent candidate), `tests/test_v10_blocked_self_heal.py` (strike TTL), updated `tests/test_menu_fsms.py` swap flow to the real slotId2 prompt.

### Added / Fixed (P1i — Cave Encounter Surface & Unlatched Task Pause)
- **Cave/indoor encounter surface (`src/v10/world.py`, `src/v10/skills.py`)**:
  - Added `WorldMap.has_land_encounters`, `World.encounter_tiles(map_name)`, and `World.pick_encounter_targets(map_name, start, avoid=...)` (tall grass when present, otherwise passable `land_mons` floor tiles excluding warps, ledges, and static objects, respecting directed ledge reachability and visible NPC avoidance).
  - Updated `CatchSkill` and `TrainSkill` to walk reachable encounter tiles via `pick_encounter_targets` and `_adjacent_encounter_step`, emitting typed `required_state="encounter_site"` only when no encounter surface exists.
- **Planner encounter-site reachability (`src/v10/planner.py`)**:
  - Filtered `Planner.catch_candidates` to maps with reachable encounter sites (including caves, excluding maps with no encounter surface or only unreachable grass) and recorded skip reasons in `Planner.last_skipped_candidates`.
  - Mapped `encounter_site` / `nograss` failures to `None` in `Planner.prerequisite_task` so the runner skips the candidate instead of freezing.
- **Unlatched task-pause & checkpoint safety (`src/v10/runner.py`)**:
  - Excluded paused `_pending_failure["task"]` in `EngineV10.tick` so `Planner.next_task` selects the next candidate and clears `_pending_failure`.
  - When no candidate exists, emits `stalled` once and clears `_pending_failure` so subsequent ticks wait out the guard cooldown as `idle` and re-arm afterward.
  - Enabled `extra_checkpoint=True` on stable-overworld `stalled`, `idle`, `failed/blocked`, and loop-guard ticks, and ran `LoopGuard.check_action` only after `done`/`failed`/`blocked` checks (with `forget_action` on trip).
- **Tests & Docs (`tests/test_v10_cave_catch.py`, `docs/phases/P1i-cave-catch.md`)**:
  - Added 5 tests covering synthetic cave floors, real-pack `MtMoon_B2F`, unreachable-grass exclusion, paused-candidate fallback, and single-stall + re-arm + checkpoint persistence.

### Added / Fixed (P1e — One-Way Ledges)
- **One-way ledge extraction & world model (`tools/v10_extract_world.py`, `data/v10_world.json`, `src/v10/world.py`)**:
  - Extracted per-map `ledges` rows (`'.'`, `'E'`, `'W'`, `'N'`, `'S'`) from metatile behaviors `0x38`–`0x3B` and bumped `data/v10_world.json` to `version: 2`.
  - Marked ledge tiles non-standable in `WorldMap.walkable`, added directed 2-tile ledge-jump edges in `World.find_tile_path`, added `World.reachable_tiles_from` and `World.path_steps`, and replaced the 96-candidate Manhattan cap in `World.nearest_reachable_grass` with uncapped directed multi-goal BFS.
- **Navigator & skill ledge jumps (`src/v10/skills.py`)**:
  - Updated `_walk_tiles` to emit `PathStep(direction, target_xy, is_ledge=True)` for 2-tile ledge jumps.
  - Updated `NavigateSkill.step` unreachable border/warp/local-path failures to return `required_state="route"`.
- **Tests & Docs (`tests/test_v10_ledges.py`, `docs/phases/P1e-ledges.md`)**:
  - Added 6 tests covering synthetic one-way ledges, grid alignment, real `Route4`/`Route3` pack routes, >96 Manhattan grass reachability, planner+catch across a ledge, and `PathStep(is_ledge=True)` emission.

### Fixed
- **V10 conservative choice-prompt classifier & unlatched choice stall (`src/v10/runner.py`, `src/v10/skills.py`)**:
  - Replaced `EngineV10._dialogue_is_choice` regex (`\?|yes|no\b`) so a bare `?` in NPC narration no longer triggers the `B`-cancel choice path; requires explicit choice/menu tokens AND either trailing `?` or a menu-pair prompt (keeping `"what will ... do?"` excluded).
  - Unlatched the choice-path stall escalation in `EngineV10._advance_overworld_screen`: emits `status="stalled"` once at `_stall_alerts >= 3`, resets `_stall_alerts = 0`, and arms a bounded `A`-advance probe on the next tick.
  - Updated `BattleSkill.step` (`src/v10/skills.py`) to increment `heal_fail` whenever `battle_use_item` returns `ok=False`, preventing repeated failed bag-open attempts.
- **V10 text-box A-advance unlatched for overworld speech and `BATTLE_TEXT` (`src/v10/runner.py`)**:
  - Removed `LoopGuard` gating and top-of-function `stalled` latch on `BATTLE_TEXT` (`battle_continue`) and locked non-choice overworld dialogue; `A` is always attempted, followed by a 75-frame post-tap `_settle_dialogue_change` check (immediate return if text already changed).
  - Added `EngineV10._record_textbox_dry_press` with `MAX_TEXTBOX_DRY_A = 8`: dry presses count only after the 75-frame settle fails to change `(ui_screen, dialogue)`, emit `stalled` once at 8, and reset the counter (re-arm) so subsequent ticks keep trying `A`.
  - Reset `_battle_escape_count`, `_battle_text_no_change_presses`, `_overworld_no_change_presses`, and `_stall_alerts` whenever `durable_fingerprint(ledger)`, `(ui_screen, dialogue)`, or `_state_fp` changes.
- **V10 screen-settle before battle and modal overworld dispatch (`src/v10/runner.py`)**:
  - Added `EngineV10._settle_screen` requiring `SETTLE_READS = 3` consecutive identical `(ui_screen, dialogue if BATTLE_TEXT else "")` signatures before dispatching battle or non-`OVERWORLD` modal screens; returns `TickResult(status="running", detail="settling screen...", action_key="settle:<screen>")` without pressing any button if unsettled within `SETTLE_MAX_FRAMES`.
  - Updated `EngineV10._unstick_battle` to wait up to 20 frames on `BATTLE_TEXT` before tapping `A`, keeping the 4-escape bound then `stalled`.
- **V10 locked non-choice overworld dialogue handling (`src/v10/runner.py`)**:
  - Added `EngineV10._settle_dialogue_change` to wait up to 20 frames after `A` for overworld narration text to finish printing.
  - Restricted `B`-cancel escalation strictly to choice prompts (`_dialogue_is_choice`); non-choice narration never presses `B` and stalls cleanly after `MAX_OVERWORLD_NO_CHANGE_A = 6` `A` presses with no screen/dialogue change.
  - Reset `_stall_alerts` and `_overworld_no_change_presses` when either `durable_fingerprint(ledger)` or `(ui_screen, dialogue)` changes.

### Tests
- Added `tests/test_v10_stalls.py` covering transient `BATTLE_TEXT`, unsettled screens, delayed `BATTLE_TEXT` updates, `_unstick_battle` wait+bound, locked non-choice dialogue advance and bounded stall, choice-prompt `B`-cancel path, and LoopGuard bounds.
