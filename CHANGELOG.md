# Changelog

## Unreleased

### Fixed
- **V10 screen-settle before battle and modal overworld dispatch (`src/v10/runner.py`)**:
  - Added `EngineV10._settle_screen` requiring `SETTLE_READS = 3` consecutive identical `(ui_screen, dialogue if BATTLE_TEXT else "")` signatures before dispatching battle or non-`OVERWORLD` modal screens; returns `TickResult(status="running", detail="settling screen...", action_key="settle:<screen>")` without pressing any button if unsettled within `SETTLE_MAX_FRAMES`.
  - Updated `EngineV10._unstick_battle` to wait up to 20 frames on `BATTLE_TEXT` before tapping `A`, keeping the 4-escape bound then `stalled`.
- **V10 locked non-choice overworld dialogue handling (`src/v10/runner.py`)**:
  - Added `EngineV10._settle_dialogue_change` to wait up to 20 frames after `A` for overworld narration text to finish printing.
  - Restricted `B`-cancel escalation strictly to choice prompts (`_dialogue_is_choice`); non-choice narration never presses `B` and stalls cleanly after `MAX_OVERWORLD_NO_CHANGE_A = 6` `A` presses with no screen/dialogue change.
  - Reset `_stall_alerts` and `_overworld_no_change_presses` when either `durable_fingerprint(ledger)` or `(ui_screen, dialogue)` changes.

### Tests
- Added `tests/test_v10_stalls.py` covering transient `BATTLE_TEXT`, unsettled screens, delayed `BATTLE_TEXT` updates, `_unstick_battle` wait+bound, locked non-choice dialogue advance and bounded stall, choice-prompt `B`-cancel path, and LoopGuard bounds.
