# LeafGreen bot: review and v9 plan

Status: draft for review (2026-12-18). Plan only — no bot code or live state was changed.
Reviewed with Hugo in `#bot-talk` (thread "Review LeafGreen LLM bot and plan new version");
his review (control-plane sharpening, two gaps, battle-policy gate, ordering fix, v9.0
cut) is folded in below and marked **[Hugo]**.

## 1. Baseline, from live data

Sources: `rig:~/pokemon-leafgreen-ai-v8/state/{history.1.jsonl,history.jsonl,llm_metrics.jsonl}`
read at 2026-12-18 04:00 UTC, `game_snapshot.json` at 04:02 UTC, and 218 passing unit tests
in `~/hermes/pokemon_v8`.

What 54 h of recorded play produced (2026-12-15 22:13 to 2026-12-18 03:59 UTC):

- 1/8 badges (Boulder), 4/151 species owned, 9 trainers beaten, 25 maps discovered,
  2755/13135 tiles walked. Party: Wartortle L24, Mankey L5 (fainted), Rattata L2,
  Spearow L3 (fainted). Money $724. Step 41, Pewter City.
- Last 6.5 h: ~106 game steps/h. Roles called: supervisor ~1000 (p50 15.3 s, p50 6920
  prompt tokens), battle tactician ~707 (p50 17.5 s), battle executor ~276 (p50 6.1 s),
  overworld executor ~108 (p50 4.9 s), vision ~299 (p50 5.2 s), recovery ~9 (p50 25.1 s).
- Battle rows outnumber overworld rows: `battle_exec` 1562 vs `executor` 251 in history
  over 6.5 h. Most of the clock is spent in wild/trainer battles, not walking.
- LLM metrics show 707 battle-tactician calls vs 276 battle-executor calls. A single
  Route 3 trainer fight (Youngster Ben, Ekans L11) ran from step 9 to step 29 with 14
  tactician revisions (`BattlePlan rev#6..#19`) and roughly 4 minutes of wall time.
- Code overrides fired often inside those battles: 245 forced-switch overrides, of which
  198 were "sending in slot 3 Rattata L2"; 54 "Wartortle at 45%; using bag"; 37 "no
  damaging PP"; 30 "switch loop guard (2 switches this battle)"; 14 "refused switch to
  status-only". One switch-loop guard forced L3 Spearow to keep fighting L11 Ekans; it
  fainted.
- `autosave.ss1` mtime is 01:44 UTC while the snapshot is 04:02 UTC: the autosave is
  2 h 18 min stale because two party members are fainted and the V17 skip rule blocks
  saving while any member is fainted. A restart right now would rewind to 01:44 UTC,
  losing the last two hours of play (including recent catches).

## 2. What is actually wrong

### 2.1 LLM per action, in the hot loop

Every overworld step, every battle turn, and every menu is decided by a local model.
Measured medians: 4.9 s (executor), 6.1 s (battle executor), 15.3 s (supervisor), 17.5 s
(battle tactician), plus 5.2 s per vision check. At 106 steps/h and ~60% battle steps,
throughput is bounded by inference latency, not by the emulator or by planning. Even a
perfect zero-stall run at this cadence cannot finish 8 badges + Elite Four + a dex, let
alone a 1/8192 shiny hunt. PokéAgent benchmark numbers (below) show pure-LLM per-step
harnesses take 1.5–2 h to reach a first Emerald gym; this bot has spent ~54 h on one
LeafGreen badge.

### 2.2 Many control authorities, one state, no owner

`step_once` is 487 lines in a 4323-line engine (131 functions); `force_replan = True` is
set in 26 places; the supervisor order, code overrides, recovery, cycle masks, arrival
guard, battle-safety override, catch window, lead rotation and stuck ledger each read a
different view of state and each can rewrite `current_order` or the advice.

Live example at 03:51–03:55 UTC, Route 3 (0,9):
`_auto_heal_override` (engine_v3.py:2663) uses `_find_nearest_heal_map` (uncapped
`atlas.find_route_to_map`) and writes `current_order = "navigate_to_map
PewterCity_PokemonCenter_1F"`, but its return value at :3063 is ignored. The supervisor
order is `cross_border WEST`. The atlas route is real (2 hops, inside the top 24), but
`_order_target_missing` (:585) validates the order against the model-facing registry
enum, which is filtered by the cycle mask (per 4x4 cell, masked at 2 fails;
cycle_engine.py:162–174) and the arrival guard (:2578). One of those filters rejects the
interior center, so the order is reported as "map_name ... is not available here",
`force_replan` fires, the supervisor rewrites the same plan, and the guard overwrites the
order again on the next step. Mask never clears because the position never changes.

**[Hugo]** The layers fail less because there are many than because each reads a
different truth and writes `current_order` directly. A code-issued policy order (heal,
run home, buy) must go through the same resolver as navigation, never the model's
truncated/masked view, and a refused order must fall through to the next rung in the
same step instead of consuming the step.

Other examples in the same class: switch-loop guard overriding survival logic; forced
switch repeatedly choosing a L2 Rattata; auto-heal order vs supervisor order on every
step; `order blocked:` rows with an empty report.

### 2.3 Actuation layer is half-migrated

The V16 intent API removed raw `press` from the model-visible surface and added
`intent_api.py`, but the sub-stage transaction layer (validate → baseline → one commit
press → RAM postcondition → restore on mismatch) is not built, and `cancel_switch` still
looped 127 times in the 55 min before the 03:41 restart ("Still in PARTY_MENU after B",
last 10 consecutive at steps 404–413). `menu_fsms.py` and `ram_decoder.py` still encode
per-menu special cases (624-line `read_state`; 1177-line menu FSMs). Each new screen
quirk adds another special case in the control plane, which feeds §2.2.

The V16 direction is right. It stops one level too low: it ends at the menu, not at a
task.

### 2.4 No world model and no completion ledger

`data/` contains only `map_groups.json` (16 KB). Map connections, warps, collision, NPCs,
trainer rosters, encounter tables, shop stock, gym requirements and item locations are
learned by walking or not at all. Consequences seen live: `find_route_to_map` pushes
`entry_xy=None` for borders (phantom multi-hop routes), border entries are guessed, a
heal center can be "reachable" in the atlas while `navigate_to_map` rejects it, and
2755/13135 tiles is the only spatial truth the bot has.

No completion ledger: `remembered_trainers: 9` is observation-derived; "all trainers",
dex and badges are LLM-guided goals, not RAM-derived sets. RAM already holds badge flags
and inventory, but the decoder does not read the trainer-defeat flag block, owned/seen
dex counters, encounter counts or the Hall-of-Fame flag. **[Hugo]** Without RAM-derived
trainer-defeat flags, badge flags, dex seen/owned bits and encounter counts, the planner
cannot say what remains or declare a goal done. Goal nodes need typed
pre/postconditions, not `tactical_advice` prose.

### 2.5 No macros, no task planner, no training/heal/catch policies

The action surface is one-step (`navigate_to_map` one hop, `explore_frontier`,
`open_shop`, one battle move). There is no reusable task with a success check:

- Heal is an order string hack (§2.2), not a `heal_party` skill with route + restock.
- There is no train/grind task. EXP goes only to the lead; the lead-rotation rule only
  swaps on maps whose seen wild max level is below the candidate; nobody levels the
  bench. Result: Wartortle L24 carries three L2–5 mons that faint on contact, and the
  planner can only say "need grinding".
- No buy/restock task with a budget, no catch-species task (target map + encounter slot +
  weaken choice + ball stock), no gym/E4 prep task, no PC/team task, no HM/field-move task.
- The six long-term goals are progress strings refreshed per call. The supervisor picks
  one enum per call; nothing decomposes it into prerequisite tasks, and nothing verifies
  completion from RAM. `longterm_goals.py` only reports stats.

### 2.6 LLM memory and prompts are treated as truth

Free-text notes and `tactical_advice` are persisted and fed back as facts. Six documented
incidents in `MONITOR_LOG.md` where stale or false advice steered the bot (claimed a door
was locked, banned a grass patch, sent it away from a quest it could finish). The fix so
far is regex filters on notes and prompt rules; that treats symptoms. The supervisor
prompt is ~6.9k tokens and includes raw lists, rewritten advice and old events; a
compressed 10k-char payload is still prose-heavy. Memory should be: structured RAM-derived
facts (authoritative) + short-lived LLM hypotheses (advisory, expiring, never in the state
path). Each call gets one fresh digest + ledger deltas; no prior model text rides forward
as state. **[Hugo]** The supervisor should see a state digest + open goal nodes + last
outcomes, not raw state or rewritten advice.

### 2.7 No evaluation harness; fixes are live-tested on the running bot

218 unit tests pass, yet failure classes recur live: screen-transition misreads, menu
loops, order/mask deadlocks, autosave staleness, goal poisoning. There is no saved-state
replay or scripted task benchmark in CI, no per-decision outcome logging, and no
scoreboard (time per badge, success rate per task, LLM calls per milestone, restarts per
day). Every fix is deployed and restarted on the live game, risking rewinds. **[Hugo]**
Stub the LLM and replay `state_backups`/history over captured stuck states; assert zero
blocked-policy steps; count override firings and order blocks on the dashboard.

### 2.8 The long-term goal set is not achievable as stated

- **complete_pokedex (owned 151)** is unreachable on one LeafGreen cart: version
  exclusives, the other starter lines, trade evolutions (Alakazam, Machamp, Golem,
  Gengar, and later Slack/Kingdra/Steelix/Scizor/Porygon2 etc.), and event-only species
  (Mew, Celebi, Deoxys). The Kanto Dex certificate is 150 seen, Mew excluded, and still
  needs FireRed + trades for exclusives and trade evolutions. LeafGreen alone has about
  171 obtainable species including post-game.
- **beat_every_trainer** is missable-sensitive: some trainers are one-time (rival picks,
  S.S. Anne departure, etc.). Without a static trainer registry and a no-miss policy the
  goal silently becomes impossible.
- **explore_world** counts 13135 tiles; most of that is busywork walking and is a bad
  definition of "explored".
- **catch_shiny** is 1/8192 per encounter in Gen 3 (expected ~8,192 encounters). It needs
  a dedicated fast encounter loop and a soft-reset policy for static legendaries, plus a
  decision on emulator speed-up.

These are decisions for Barrett (§6), not bugs to patch.

## 3. What outside work says to do

- **PokéAgent Challenge (NeurIPS 2025 / arXiv 2603.15563, 2026).** First open-source
  multi-agent orchestration for long-horizon RPG play: orchestrator + MCP tools
  (A* pathfinding, button inputs, knowledge base) + specialist sub-agents (battle,
  reflection, verification, gym puzzle) + context compaction + milestones. Speedrun
  results (Emerald, first gym): human best 18 min, human average 1:22:05; 1st place 40:13
  using Scripted Policy Distillation (LLM decomposes subgoals → scripted policies →
  distilled fast controllers); best pure-LLM harness (anthonys, 3rd) 1:29:17 using phase
  prompts + A* on RAM-extracted walkable tiles + input-clearing recovery; a Gemini 2.5
  Flash harness finished in 2:04:29 with only 649 steps. Lesson: the winning shape is
  LLM plans → deterministic/fast controllers; the LLM is not the per-step executor.
- **Continual Harness (Karten et al. 2026, `sethkarten/continual-harness`).** Starts from
  frames/ASCII/buttons and lets a Refiner rewrite prompt, sub-agents, skills and memory
  mid-episode via CRUD tool `evolve_harness` every N steps. Gains are capability-dependent
  (strong on Gemini 3 Pro, below minimal on Flash-Lite). Lesson: a self-improving harness
  is a later layer, after the base scaffold is deterministic and measurable.
- **Voyager (arXiv 2305.16291) / PLAP (arXiv 2509.13127) skill libraries.** Executable,
  parameterized skills with success checks, composed and retrieved; the planner emits
  skill calls, an executor expands them to low-level actions. Lesson: the unit of work
  should be a skill with pre/postconditions, not a button or a one-step tool call.
- **PokéAI (arXiv 2506.23689).** Planner / executor / critique agents, each with memory
  banks and a navigation tool. Lesson: planner/executor split plus a verification role;
  matches our supervisor direction but their execution layer is tool-shaped, not raw
  inputs.
- **Static game data.** `pret/pokefirered` (decompilation) has maps, connections, warps,
  collision, trainers and parties, encounter tables, shops, scripts and flags. Extract a
  data pack once; the bot should be born knowing Kanto.

Adopt: hierarchy, parameterized skills, static world data, completion ledger, verifier,
replay evaluation. Reject for now: RL distillation (heavy; later option for battles) and
live harness self-editing (needs a stable base + strong model first).

## 4. V9 design

### Principles

1. One truth: typed state snapshot from RAM + static data; nothing else is a fact.
2. One writer: a single main-loop task runner owns state transitions and orders. Helper
   threads may propose; they never write.
3. Deterministic hot loop: navigation, menus, healing, shopping, catching and routine
   battles are code. LLM calls happen at decisions/milestones, not per step.
4. Every task declares pre/postconditions and verifies success from RAM deltas.
5. Replay-first: each new skill has saved-state scenario tests before it can run live.
6. Goals are typed predicates with a ledger, not prose.

### Layers and modules

```
L4 Oversight     verifier, desync/loop watchdog, metrics, replay eval suite, web UI
L3 Planner       progression DAG + task planner + LLM Supervisor (event-driven)
L2 Skills        navigate / battle / catch / train / heal / shop / team+PC / dialogue / gym puzzle
L1 State         canonical snapshot: screen+substage, world, party, bag, flags, ledger
L0 Game I/O      mGBA, ram_decoder, rom_ref, static Kanto data pack (from pokefirered)
```

**L0 Game I/O.** Keep `emulator.py`, `ram_decoder.py`, `rom_ref.py`, `pokeleafgreen_rev1.sym`.
Add `data/kanto/` extracted from `pret/pokefirered` (or Porymap JSON), built per phase,
not all at once **[Hugo]**: Phase 1 loads maps, connections, warps and collision for the
world-navigation segment; trainer definitions/parties, wild encounter tables, shop
inventories, item/TM locations and quest/script metadata load with the phases that read
them. Store compact JSON/msgpack checked into the repo. This removes guessing of borders,
heal routes, encounter targets and trainer counts.

**L1 State.** One dataclass snapshot built per frame/step: `screen, substage`, player,
map/pos, party (with moves/PP/status), bag, money, badges, flags slice, dex bits,
trainer-defeat bits, battle object, dialogue text, shop stock, menu state. Also a
`ProgressLedger` computed from RAM: badges, owned/seen species, defeated trainer ids,
visited maps/landmarks, encounter counts, playtime, step count. The LLM never produces
a field in this layer.

**L2 Skills.** Each skill is a resumable state machine with `check_preconditions()`,
`step()`, `status ∈ {done, blocked, failed, interrupted}` and a verified postcondition.
Interruptions (wild battle, dialogue, level-up prompt) suspend and resume the skill.
Initial library:

- `navigate_to(map, landmark)` / `walk_path(tile)` — A* on full Kanto graph over
  collision + warps + borders + NPC blocking; path is recomputed from live state; handles
  doors, ledges, warp/settlement, encounter suspension, stuck re-plan.
- `heal_party` — choose nearest reachable center/healer; route; nurse FSM; verify HP/PP
  restored; buy cheap potions only from a budget rule.
- `battle_turn()` / `battle_fight(strategy)` — deterministic policy from
  `FairPlayBattleAdvisor` + type chart + damage bands + party facts: best damage move,
  status/catch logic, switch when the math says switch or faint, potion when survival
  math says so, run from wild battles when training/catching isn't the goal. One policy
  engine, no switch-loop guard that overrides survival. Optional LLM specialist only for
  gym leaders/E4/rival or low-confidence turns.
- `catch_species(species, balls)` — go to known encounter map, hunt in the right patch,
  weaken safely per advisor, throw, verify party/dex delta, nickname.
- `train_to(level_target)` — pick a safe patch from encounter data, fight with the
  intended lead, rotate lead by level gap, heal when HP/PP crosses threshold, stop on
  level.
- `shop_buy(item_id, qty)` / `stock_up(list)` — transactional shop FSM, affordability,
  bag space, verify money/bag delta.
- `party_manage(op)` / `pc_op(op)` / `teach_move(op)` — bag/party/PC/move-learn
  sub-stage transactions with baseline restore.
- `dialogue_advance()` / `prompt_choose(option)` — read options from RAM; user-visible
  choice only when a real choice exists; never auto-pick a strategic option.
- `interact_poi` / `read_sign` / `use_field_move` / gym-puzzle handlers as needed.

**L3 Planner.** **[Hugo]** Ship v9.0 with no LLM at all: the supervisor in today's bot
had the right goals (cross WEST → heal Pewter → cross Route 3); the failures were
actuation, stale truth and the gate. v9.0 is a deterministic progression list + task
planner. The event-driven LLM Supervisor arrives in v9.1, where it earns its keep (open
goals: all-trainers sweep, dex, post-game).

- **Progression graph** from static data + flags: story gates, badges, HM/field moves,
  key items, map accessibility, required levels/team strength. Example nodes: `badge_1`
  (Brock) requires starter ≥ L12, Route 3 access; `badge_2` (Misty) requires Cut access
  to Cerulean via Route 4/Nugget Bridge, etc. This replaces the hand-written
  `progression_dag.py` hints with data and a static badge-gated list.
- **Task planner** (deterministic): given goal set + ledger + party, expand the next
  open goal node into a short task list (e.g. `heal → train Wartortle to L14 → buy 5
  Potions → walk Route 3 → beat gym leader`), with preconditions and expected outcomes.
- **LLM Supervisor (v9.1 only)** (qwen4-35b-a3b): called on events only — milestone
  complete, task blocked/failed, new map/badge/catch, party change, idle watchdog, or
  explicit timer (e.g. every 5 min). It receives a compact digest: ledger summary, open
  goal nodes, current task + last outcomes, party/team summary, known shops. It returns
  a JSON plan patch (choose open node, adjust priorities/team plan, write a short
  rationale). Code validates it against the DAG and skill params. No prose orders; no
  rewrites of live advice; no LLM in the step loop. Shiny hunt is a fixed code macro,
  never a planner target.
- **Goal definitions** (see §6) represented as predicates, each with a
  `done(ledger, state)` function and a progress expression.

**L4 Oversight.**

- Verifier after every skill step: RAM postcondition + screen/substage match; mismatch →
  baseline restore, failure record, bounded retry; loop/no-progress watchdog raises an
  alert; single-writer invariant asserted.
- Replay harness `tools/replay.py`: load a savestate + stub or script the LLM, run a
  scenario headlessly on the rig, assert final ledger state and step budget. Scenario set
  grows from real incidents: Route 3→Pewter heal; blocked west border; cross gatehouse;
  buy x3; forced switch; cancel switch; move learn; poisoned note; stale advice.
  **[Hugo]** The harness also records a battle fork: replay recorded battle states
  through the deterministic policy and through the logged tactician, and score win rate,
  HP lost, PP spent and turns. This is the acceptance gate before the tactician path is
  deleted.
- Metrics: steps/s, LLM calls per step and per milestone, override/block counts, time per
  badge, restarts per day, autosave age, task success rate. Dashboard over `:8770`.
- Checkpoint ring: **[Hugo]** a checkpoint is written only on a stable decision screen
  (overworld, no prompt; never mid-menu). Payload = snapshot + ledger + skill program
  counter. Store every few minutes, keep the last K, resume from the newest, clean stale
  battle/menu state on resume. (Fixes the 2 h 18 min stale autosave risk.)

### Speed and cost expectation

With the LLM out of the hot loop, a deterministic navigation or battle step takes
roughly 0.2–1 s (menus + emulator frames at 1x), not 5–17 s. Battles become ~1 s per turn
with a small code policy. v9.0 has zero routine LLM calls; v9.1 supervisor calls drop
from ~1000 in 6.5 h to a handful per hour or per milestone. This is the difference
between 106 steps/h and thousands of steps/h — the prerequisite for finishing the
campaign, the trainer sweep, the dex and a shiny hunt. If >1x emulation is allowed for
deterministic macros, the ceiling rises further; that is a Barrett decision (§6).

## 5. Roadmap (each phase keeps a runnable bot and is gated by replay tests)

**Phase 0 — Harness and baseline (no bot change).**
Build `tools/replay.py` + savestate capture from live safe overworld states; define 8–10
scenario tests for the known failure classes; record v8 baseline metrics from existing
logs; build the battle fork: record battle states with the tactician's logged decisions
and score a policy stub vs the logged tactician on win rate, HP lost, PP spent, turns;
write the completion ledger definitions needed for goals. Exit: replay runs headless on
rig and reports pass/fail + step/LLM-call counts; battle baseline scores exist.

**Phase 1 — Single-writer runner + segment data + navigator.** (**[Hugo]** single-writer
moves before new skills, not after.)
Build the v9 task runner: the only writer of orders/intents, accepting typed intents
only; code-issued policy requests and navigation go through the same uncapped resolver,
and a refused request falls through in the same step. Extract maps, connections, warps
and collision for the navigation segment from `pret/pokefirered`; build the world graph
and A*; implement `navigate_to`/`walk_path` as resumable skills with RAM postconditions;
new skill-only entrypoint that can replace v8's overworld movement in test mode. Exit:
replay scenarios for Route 3→Pewter center, gatehouses, multi-map routes pass; zero
blocked-policy steps; a live hour reaches Pewter from Route 3 without border loops; v8
stays running meanwhile if wanted.

**Phase 2 — Deterministic battle + sustain/team policies.**
Battle policy from BattleAdvisor; `heal_party`, `shop_buy/stock_up`, `train_to`,
`catch_species`, lead rotation and potion/PP management. Exit gate **[Hugo]**: on the
Phase 0 battle fork the deterministic policy matches or beats the recorded tactician
(win rate, HP loss, PP spent, turns) and 10 consecutive wild + 3 trainer battles in
replay with zero LLM calls, correct catch/escape/switch outcomes; only then retire the
tactician from routine fights. Live party levels recover (balanced team); LLM calls per
game step drops by >10×.

**Phase 3 — Intent/transaction completion.**
Finish the V16 screen→substage table and Baseline/B-restore handlers for battle, bag,
party, PC, move learn, shop; automated screen coverage test; delete `force_replan` /
`current_order` writes outside the single task runner. Exit: `cancel_switch`-class loops
impossible in replay; no override can rewrite an order outside the resolver.

**Phase 4 — v9.0 deterministic planner.**
Static badge-gated progression list from data; task planner over skills; ledger-backed
goal predicates; no LLM. Exit: badge 2/3 completed live under the new runner without
manual intervention; progress ledger agrees with RAM at every checkpoint; time per badge
measured against baseline.

**Phase 5 — v9.1 supervisor and unattended long-run.**
Event-driven LLM Supervisor for open goals (digest in, JSON plan patch out, decision
log); checkpoint ring + resume-on-kill; monitoring/alerts; trainer sweep registry; dex
sweep using static availability; post-game/Sevii; soft-reset policy for legendaries; shiny
hunt as a fixed code macro with encounter counter; nightly eval report. Exit: supervisor
calls ≤ ~5/hour and each produces a validated plan change; 48 h unattended with no manual
intervention, no autorewind, ledger monotonic, goals progress or are honestly blocked.

The new code should live as a sibling package (e.g. `src/v9/` + a new entrypoint and
unit id) reusing emulator, decoder, ROM ref, LLM client and web UI. v8 stays untouched
until Phase 2–3 replay gates pass; cutover is one service swap. v8 can keep running in
the meantime; the 3 cheap stopgaps in the appendix are optional if we want it healthier
while v9 is built.

## 6. Decisions for Barrett (answered 2026-12-18)

1. **Pokedex scope:** all species obtainable in the single game (LeafGreen alone, no
   FireRed/trades/events). Goal predicate counts the single-cart obtainable set.
2. **Trainers:** optional/unfound trainers do not have to be fought. All major trainers
   (gym leaders, Elite Four, Champion) must be fought. Optional trainer sweep is a
   stretch goal, not required.
3. **Exploration:** all maps/landmarks visited. Tile count is only a statistic.
4. **Shiny:** no dedicated macro hunt. The bot must detect a shiny when it encounters
   one (and keep/catch it), and may choose to spend a bounded effort hunting if it
   decides to; never a required planner target. No >1x speed-up assumed.
5. **v8 stays running** while v9 is built.
6. **Delivery rule:** build v9 fully, but do not launch or cut it over to the live rig;
   report when it is done. Work with Hugo regularly through the build (design checks
   and test-output reviews).
7. **Team preference:** no constraint given; planner optimizes from the roster plan.
8. **Loop freedom (added):** v8 still gets stuck regularly; v9 must be restructured so
   no rule, override, or skill can loop: single writer, one progress ledger, every skill
   bounded by step budget and a monotonic effect check, a single loop guard that bans a
   repeated no-effect action and escalates deterministically to a different task.
9. **Pokedex method (added):** no hard-coded per-species catch scripts. One generic
   catch skill parameterized by species; the planner/supervisor picks missing species
   from the live dex ledger + static encounter tables and exploration discoveries, and
   reasons about where an unseen species can be found.

## 7. Appendix

### Optional v8 stopgaps if we keep it live (not applied)

1. Heal override: resolve code-issued orders through the uncapped atlas route/target
   resolver (or a `navigate_to_map` skill) instead of the model-facing enum; on refusal,
   fall through in the same step instead of overwriting the supervisor every step.
2. Remove/repair the switch-loop guard so survival policy (switch off a L3 mon vs L11)
   always wins; forced switch should prefer a damaging attacker over a L2 filler.
3. Autosave: snapshot at safe overworld states regardless of fainted bench mons (skip
   only battle/menu), keep a ring; fix `order blocked:` empty reports; cap log spam.

### Evidence index

- Live loop: `webstream_v8.log` lines around steps 31–36 (03:51–03:55 UTC), history rows
  `step 31..36` (Route3) show auto-heal override vs `order blocked: navigate_to_map ...
  is not available here`; `game_snapshot.json` 04:02 UTC.
- Switch loop: history rows `Still in PARTY_MENU after B` (127 rows in the ~40 min before
  the 03:41 UTC restart; steps 404–413 consecutive).
- Battle cost: `llm_metrics.jsonl` role counts/medians; `history.jsonl` step 9–29 battle
  plan rev#6..#19.
- Code: `src/engine_v3.py:2663` (`_auto_heal_override`), `:3063` (ignored return),
  `:585` (`_order_target_missing`); `src/action_schema.py:670` (routable cap 24);
  `src/cycle_engine.py:162` (4x4 cell mask, 2 fails); `src/engine_v3.py:2578` (arrival
  guard); `src/menu_fsms.py` `execute_switch` / `cancel_switch`.
- Tests: `python3 -m pytest -q` → 218 passed (2026-12-18, mirror).
- Outside: PokéAgent Challenge arXiv 2603.15563 (architecture, results, winning SPD);
  Continual Harness arXiv 2605.09998 and github `sethkarten/continual-harness`;
  Voyager arXiv 2305.16291; PLAP arXiv 2509.13127; PokéAI arXiv 2506.23689;
  `pret/pokefirered`; Bulbapedia "Pokémon availability" / FRLG Pokedex completion pages.
- Hugo review: `#bot-talk` thread "Review LeafGreen LLM bot and plan new version"
  (2026-12-18 04:01–04:06 UTC): control-plane sharpening + two gaps (completion ledger,
  goal-set definition); second round: battle-policy fork gate, move single-writer into
  Phase 1, checkpoint only at stable decision screens, ship v9.0 with no LLM, extract
  world data per phase; loop-guard/skill analogy, replay-with-stub-LLM suggestion.
