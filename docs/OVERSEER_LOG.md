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
