# Next-Version Notes (v8)

- **[2026-12-15 09:40 CST]** Fixed `OllamaClientV3.chat_structured()` missing `num_ctx` parameter after `8192/12288` split (`TypeError` caught during 10-min check-in at step 4270). Added `test_router_num_ctx_split` regression test (`34/34` passing).
  - *v8 idea*: Always unit-test `CognitiveRouterV3` methods against real `OllamaClientV3.chat_structured` (with mocked HTTP) so signature drift is caught before restart.

- **[2026-12-15 09:50 CST]** Check-in #2: `run_v7.py` (`PID 442207`) healthy at `step 25` (`PalletTown [2,10]`, `party: []`). Strategist latency dropped from `112.4s` to `36.9s` (`18.1 tok/s`) with `num_ctx=12288`; executor steady at `13.4-14.5s` (`num_ctx=8192`).
  - *Observed*: Executor `detail` repeated stale strategist `last_analysis` ("currently in Professor Oak's Lab") after exiting to `PalletTown` because strategist runs every 20 steps, not on map exit.
  - *v8 idea*: Clear or refresh `goals.last_analysis` on `map_changed` so executor never inherits stale room context.

- **[2026-12-15 10:00 CST]** Check-in #3: `run_v7.py` at `step 40` (`PalletTown_PlayersHouse_1F`, `party: []`). Found & fixed two issues:
  1. Overlapped strategist plan from Oak's Lab landed after exiting to `PalletTown`, leaving stale `last_analysis` ("currently in Professor Oak's Lab"). Fixed in `src/engine_v3.py` by clearing `goals.last_analysis` and cancelling stale `_strategist_overlap_future` on map change.
  2. `KANTO_NODES` `starter_and_pokedex` hint omitted exiting `PalletTown` NORTH toward Route 1 when Oak is absent from his Lab. Updated hint in `src/progression_dag.py` (`34/34` tests pass, restarted `run_v7.py`).
  - *v8 idea*: Tag overlapped strategist futures with `source_map_id` and discard on apply if `cur_mid != source_map_id`.

- **[2026-12-15 10:10 CST]** Check-in #4: `run_v7.py` (`PID 462605`) triggered Oak's northern PalletTown event (`step 13-16`) and is now in `PalletTown_ProfessorOaksLab (6,4)` advancing Oak's starter-selection cutscene (`step 17`). Zero errors.
  - *v8 idea*: Auto-drain non-choice overworld cutscenes (`field_locked` + non-empty `dialogue` without `?`/Yes-No) with `A` instead of spending LLM executor calls (`12-13s` each) per dialogue box.

- **[2026-12-15 11:15 CST]** Check-in #5: `run_v7.py` (`PID 462605`) healthy at `step 220` in `ViridianCity [36,31]` with `[1] Bulbasaur ("A") Lv.8 (53% HP, OK)`. Zero errors or loops.
  - *v8 idea*: When `unvisited` building doors are already visible in town (`ViridianCity`), prioritize checking nearby unvisited doors (`enter_door`) before walking far frontiers.

- **[2026-12-15 11:20 CST]** Check-in #6: `run_v7.py` (`PID 462605`) at `step 229` in `ViridianCity [36,20]` (near Viridian Mart). Zero errors.
  - *v8 idea*: Group adjacent indoor exit-mat warps (e.g., `(3,7)/(4,7)/(5,7)`) into one exit POI in `SemanticAtlas` to avoid testing non-transitioning edge mat tiles, and opportunistically heal when already inside `PokemonCenter_1F` below `85%` HP/PP.

- **[2026-12-15 11:30 CST]** Check-in #7: `run_v7.py` (`PID 462605`) at `step 245` (`ViridianCity`). Found & fixed Viridian Mart post-Parcel loop:
  - *Root cause*: Agent received `OAK'S PARCEL` at `step 234`, but Strategist confused receiving with delivering and kept calling `open_shop` inside `ViridianCity_Mart` (which refuses `BUY_MENU` until `has_pokedex` is true).
  - *Fix*: Gated `open_shop` in `ViridianCity_Mart` behind `has_pokedex` (`src/action_schema.py`) and clarified the `starter_and_pokedex` return-south hint (`src/progression_dag.py`). `34/34` tests pass; restarted `run_v7.py`.
  - *v8 idea*: Split `starter_and_pokedex` into 3 explicit sub-gates (`pick_starter`, `get_oaks_parcel`, `deliver_parcel_for_pokedex`) using `has_oaks_parcel` from `bag.key_items` so the LLM never confuses receiving vs. delivering.

- **[2026-12-15 11:40 CST]** Check-in #8: `run_v7.py` (`PID 527971`) still distracted in `ViridianCity` by poisoned notebook note `n24` ("Delivered Oak's Parcel to Viridian Mart").
  - *Fix*: Split `starter_and_pokedex` in `src/progression_dag.py` into 3 explicit gates (`pick_starter` -> `get_oaks_parcel` -> `starter_and_pokedex`), scrubbed false `n24`/`n26`/`n28` notes from `memory_v3.json`, cleared stale `tactical_advice` in `goal_stack.json`, and restarted `run_v7.py` (`34/34` tests pass).
  - *v8 idea*: Add a notebook sanity check (or immutable quest-state section) so LLM-written scratchpad notes cannot contradict live RAM (`has_pokedex=False` + `Oak's Parcel` in bag).

- **[2026-12-15 11:50 CST]** Check-in #9: `run_v7.py` (`PID 539310`) walked SOUTH out of `ViridianCity` onto `Route1 [6,28]`, obtained the free `POTION` (`step 17`), and Auto-Heal Guard cleanly pushed `L1_PREP (heal)` when `Bulbasaur` hit `30% HP` (`8/26`).
  - *v8 idea*: Do not let `CycleEngine` mask `border:<map>:<dir>` when `cross_border` made spatial progress or was interrupted by an NPC/wild encounter.

- **[2026-12-15 12:00 CST]** Check-in #10: `run_v7.py` (`PID 539310`) at `step 40` in `ViridianCity_PokemonCenter_1F [7,4]`. After whiteout on `Route1`, healed `Bulbasaur ("A") Lv.8` to `100% HP/PP` (`26/26`) and popped `L1_PREP (heal)` back to `L0_CAMPAIGN` (`Deliver Oak's Parcel`). Zero errors.
  - *v8 idea*: Clear `goals.tactical_advice` and reset `CycleEngine` on whiteout so pre-whiteout tactical advice does not linger.

- **[2026-12-15 12:10 CST]** Check-in #11: `run_v7.py` (`PID 539310`) at `step 70` on `Route1 [16,14]` (`Bulbasaur Lv.8`, `96% HP`). Caught & fixed two battle edge cases:
  1. `battle_run` was exposed on `BATTLE_TEXT` in `src/action_schema.py`, causing `Expected BATTLE_ACTION for Run, got BATTLE_TEXT` at `step 68`. Restricted `battle_run` to `("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET")`.
  2. `BattleDiffWatcher` fired `catch_hp_reached` on every turn even with `0` Poke Balls (`step 67-70`). Added `has_balls` check in `src/battle_plan.py`. `34/34` tests pass.

- **[2026-12-15 12:20 CST]** Check-in #12: `run_v7.py` (`PID 578797`) healthy at `step 17` on `Route1 [17,15]` (`Bulbasaur Lv.8`, `80% HP`). BattlePlan commits executing at `0 ms` LLM latency with zero `catch_hp_reached` or `BATTLE_TEXT` errors.
  - *v8 idea*: Prevent Strategist from pushing `recruit` / `Secure Poke Balls` `L1_PREP` goals while `has_pokedex` is `False` (since Poke Balls cannot be bought until Oak's Parcel is delivered).

- **[2026-12-15 13:10 CST]** Check-in #13/#14: `run_v7.py` (`PID 578797`) stalled on `Route1 [12,10]` (`step 149`) because `CycleEngine` masked `border:3:19:SOUTH` after `cross_border(SOUTH)` was interrupted mid-route by wild grass encounters.
  - *Fix*: Updated `CycleEngine.record_step()` in `src/cycle_engine.py` so `border:*` actions that made spatial progress (`(pre.x, pre.y) != (post.x, post.y)`) or hit a battle (`post.in_battle`) never increment cycle-mask counters. Added `test_cross_border_making_progress_not_masked` (`35/35` passing) and restarted `run_v7.py`.
  - *v8 idea*: Apply the same spatial-progress exemption to `navigate_to_map` and `explore_frontier` when interrupted by wild encounters on grass routes.
