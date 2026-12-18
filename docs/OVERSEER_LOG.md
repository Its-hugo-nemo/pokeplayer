# Overseer log — LeafGreen v10 live bot

Shared shift log for Hugo (night, 00–12 UTC) and Arcas (day, 12–24 UTC). Append a
short entry at each shift handoff and whenever the live state changes materially:
utc time | shift | service state | stall/stall-fix status | anything the other
shifter must know.

- 2026-12-18 15:25 UTC | Arcas (day) | `pokemon-v10.service` active on rig (HEAD `e13538e`), restarted 15:10 UTC from checkpoint `latest.json` (step 150, MtMoon_B2F). `pokemon-v10-viewer.service` (:8790 on rig) + tunnel `rig-v10-viewer-tunnel.service` on illixyz (tailnet `http://100.106.35.61:8790/`) live — read-only frame + state + log tail for Barrett.
  - Live is STUCK in the trace #9 loop since ~15:12 UTC: MtMoon_B2F (14,11), `loop guard stopped task: repeated action nav:MtMoon_B2F:14:11:(5, 10)`; also `catch map=MtMoon_B2F species_id=35` → `MtMoon_B2F has no tall grass`.
  - Probe: at (14,11) the static collision says column 13 (x13, y7..11) is walkable, but the pack's placed objects sit there — fossils (13,7),(14,7) and scientist NPC (13,11) — so the real game blocks the only path to warp (5,10). Static world model lacks object-solid tiles; `find_tile_path`/regions plan through them.
  - In flight: another worker is editing local `src/v10/{runner,skills}.py` + `tests/test_v10_cave_pause.py` as "P1i fixes from the live Mt Moon B2F stall (trace #8)" (cave encounter tiles, static pack NPC avoid, paused-task diagnostic re-arm). My overlapping solid-objects attempt was reverted to avoid clobbering.
  - Note: `Pokemon v8` service is stopped/disabled; v8 backup at `~/leafgreen-v8-backup-20261218_103555`.

- 2026-12-18 16:00 UTC | Arcas (partner session, Barrett's direct request) | **Cutover corrected + menu-input class fix (branch `v10/arcas-p1l`)**
  - `pokemon-v8.service` re-enabled + restarted 15:48 UTC from its untouched `~/pokemon-leafgreen-ai-v8/state` (Wartortle L25 / Boulder badge / Route3, step 1). It is the live progress bot again.
  - v10 is now on a GENUINE fresh save: `state_v10/new_game.ss1` (new-game state at `PalletTown_PlayersHouse_2F (6,6)`, 0 badges, empty party, $3000), generated offline by `tools/make_new_game_state.py` (copies ROM to a dir with no `.sav`, presses through title/Oak intro, NamingFSM names, saves first stable OVERWORLD). Old inherited-save state archived as `state_v10_inherited_20261218/`; unit `pokemon-v10.service` ExecStart now starts from `state_v10/new_game.ss1`.
  - Fresh-run blocker found by probe: the bedroom stairs tile `(10,2)` only warps on **DOWN**; v10's `_trigger_warp` tried only A and UP, so the fresh bot idled in the bedroom. Fixed in `src/v10/skills.py` (tries A + all 4 directions, verifies map change/transition/moved-off-tile).
  - Barrett's input-layer class fix: `src/menu_fsms.py` new `PartyMenuActuator` — closed-loop party-menu cursor executor. Reads `gPartyMenu` (`slotId`, `layout`, `action`, `slotId2` now decoded in `ram_decoder`/`contracts`), presses ONE D-pad button and verifies the decoded cursor changed before re-planning (UP/DOWN linear valid for both layouts; CANCEL=7 / CONFIRM=6), closes the "Do what with this PKMN?" window with B only when it is actually open, re-A's a swallowed confirm, backs out of a SUMMARY mis-click, and surfaces TrySwitchInPokemon rejects as status `REJECTED` (BattleSkill remembers rejected slots so the policy picks another mon). Forced-vs-optional truth now comes from `gPartyMenu.action == PARTY_ACTION_SEND_OUT` (B is ignored on forced menus), in battle_policy / BattleSkill / runner `_unstick_battle`.
  - Tests: 333 passed (16 new `tests/test_v10_party_actuator.py` + stair-warp test; two old fake-driver tests adapted to the new actuator). Real-fixture rig probe result to follow.
