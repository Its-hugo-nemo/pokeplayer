# Pokemon LeafGreen AI — V8 changes (2026-12-16)

Based on `pokemon-leafgreen-ai-v7-remote`. Code changes live in this directory; the
v7 folders are untouched. Run with `bash webstream_v8.sh` (same UI on :8780, observer :8770).

## Models (the "model swap")

- **One resident model: `gemma4:12b` (Q4, 8GB), 100% GPU on the P4000 pair, ~40 tok/s decode.**
  - It runs for every role: executor, battle executor, strategist, battle tactician, recovery.
  - Why not `qwen3.5:4b` (tried first): its hybrid/linear-attention layers fall back to CPU on
    the Pascal P4000s (Ollama showed 46–60% CPU), so it decoded at 13 tok/s and offered no
    prefill win. `gemma4:12b` stays fully on GPU.
  - Why not the old `qwen2.5:14b` / `qwen3:30b-a3b`: old (2025), weak tool calling, 30B does not
    fit the 16GB pair (3.9 tok/s when spilling). `qwen2.5:14b` was restored on the system
    Ollama (:11435) afterwards because another machine (10.42.1.67) calls it.
- **Ollama instance**: `ollama-v8.service` (user systemd unit) on `127.0.0.1:11437`,
  `OLLAMA_MODELS=~/ollama-v8-models`, pinned to the two P4000s, `OLLAMA_MAX_LOADED_MODELS=1`,
  `KEEP_ALIVE=-1`, KV q8_0, ctx default 8192. The system service on :11435 is left alone.
- Hermes brain stays on the P5000 pair: `:11436` llama-server, `Qwen3.6-35B-A3B-UD-Q4_K_M`.

## Loop fixes (why v7 ping-ponged)

1. **CycleGuard no longer masks goal actions.** `cycle_engine.get_masked_effects` only masks
   movement effects (`frontier:`, `door:`, `border:`, `nav:`, `hunt:`, `BTN:`). V7 masked the
   repeating `interact` with Prof. Oak, leaving only the door → `PalletTown <-> OakLab` forever.
2. **Notebook hygiene.** Notes describing guard/control state ("CycleGuard blocks interact…",
   "Use MOVE actions to [6,12] to break the loop") are rejected on add/update and filtered on
   load; `purge_control_notes()` cleans them from the copied v7 state. The LLM cannot store
   temporary masks as permanent quest facts anymore.
3. **One goal truth from live RAM.** `GoalStack.prune_dag_goals()` drops campaign goals for a
   DAG gate that is already satisfied. On a gate change, stale `tactical_advice`/`last_analysis`
   are cleared and a replan is forced.
4. **Registry collapse guard.** If masking leaves the overworld registry with only `press`,
   masks are reset for that step.
5. **Recovery that always pivots.** Recovery runs at most once every 4 steps; if the recovery
   LLM fails/times out, a deterministic pivot runs (clears advice, pops prep goal, resets masks
   and edge penalties) instead of returning and looping.
6. **Progress ledger.** 40 steps without durable progress → reset plan/advice/goals/masks
   (soft). 90 steps → reload last autosave (`state/autosave.ss1`) and reset to L0 (hard).
7. **Dead fallback removed.** `ollama_fallback_host` defaults empty; the dead :11434 host was
   causing 135 × 90s `ReadTimeout`s.
8. **Executor prompt/payload**: `loop_warning` added when steps_without_durable_progress > 0;
   "never repeat a failed action / don't re-enter the door you just left" rules; prompt asks
   notes to be game facts only.

## Battle rework

- **Per-turn flow**: `BattlePlan` revision only on key events (edge-triggered), otherwise a fast
  `battle_executor` prompt executes the current plan. V7 called the generic overworld executor
  mid-battle when there was no trigger — a big source of odd selections.
- **BattlePlan is fully parsed** (goal, enemy_assessment, matchup_notes, turn_directive,
  want_catch, catch_hp_threshold_pct, heal_below_hp_pct, preserve_slots, commit slot/until/max
  turns) via `BattlePlan.from_llm_dict`, and the tactician receives `previous_plan` + the exact
  `revision_triggers` so it revises instead of starting blind.
- **Triggers fixed/added** (`BattleDiffWatcher`): edge-triggered HP-threshold and catch-threshold
  crossing (no more flooding the slow model every turn while below a threshold), own/enemy
  switch or faint, own slot/species change, status/volatile/stat/weather/screen changes, enemy
  heal, new intel, attack dealt zero damage, battle stall, committed move 0 PP/disabled,
  `switch_completed` / `switch_failed`, `action_failed:<tool>`, periodic refresh every 8 actions.
- **Menu FSM hardened** (`BattleInputFSM`): every action unwinds to BATTLE_ACTION first (B);
  cursor steering reads RAM; transitions are verified with `_settle_screen` (must persist 3
  frames — the decoder exposes transient `BATTLE_TEXT` frames between menus, which V7 accepted
  as "move executed", so the move was never selected). Switch resolves the target by identity
  in the battle-reordered party list, refuses fainted/active targets, confirms the SHIFT prompt
  only when the menu is still open, and unwinds on failure.
- Battle executor prompt/schema shrunk to `{action}` only (no free-text analysis), executor
  schema to `{note, action}`.

## Config changes

- `executor_model = gemma4:12b`, `primary_model = gemma4:12b`, `ollama_host = 127.0.0.1:11437`,
  `ollama_fallback_host = ""`, `ollama_timeout_sec = 120`.
- Budgets: executor 128 tokens, battle executor 96, battle tactician 448, strategist 768,
  recovery 448. Truncated GBNF JSON (`done_reason=length`) is retried automatically with a
  doubled budget (up to 1024) instead of raising `JSONDecodeError`.
- Metrics now log `eval_count`, `prompt_eval_ms`, `eval_ms`, `done_reason`.

## Tests

`python3 -m pytest -q` → 44 passed (35 original + 9 new in `tests/test_v8_fixes.py`).
