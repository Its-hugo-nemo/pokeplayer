# Intent-only action API plan

Status: design reviewed with Hugo (2026-12-17). Verdict: go, conditional. Not built yet.

## Problem

Most remaining failures are actuation errors, not policy errors: the model chooses a
sensible plan, then a handler or raw `press` pushes a button at the wrong row or stale
screen. Live examples: wrong battle party row selected (display-order bug), switch target
mismatch, dropped confirm during menu animation, stuck context overlay, A on a fainted mon.
Shop already shows the better shape: model picks `shop_buy(item_id, qty)`; a script drives
the menu.

## Design

The model never emits GBA buttons, cursor moves, or positional list indexes. For the current
stable screen, code builds a closed list of semantic intents from live RAM. The model chooses
one intent by stable content-derived id. A deterministic handler drives the menu and verifies
both the selected row and the resulting game state.

### Per-screen spec table (single source of truth)

One table per `(screen, sub-stage)` lists: intent type, parameter bindings, preconditions,
cursor reset/navigate rule, semantic readback check, the single commit press, and the
postcondition. The same entry builds the model's `legal_actions` and supplies the handler's
navigation/validation. Two separate tables would drift; the `_battle_display_order` bug is
exactly that drift.

### Intent handler = small state machine

Unit is `(screen, sub-stage)`, not `ui_screen` alone. Flows such as bag item -> target
select, PC deposit -> quantity prompt, move-learn forget -> confirm, and shop quantity are
sub-stages of one screen.

Each handler:

1. Validates the intent against a fresh snapshot (stable screen, not animation/menu-open;
   otherwise `BUSY` and wait, never build options from a stale menu).
2. Resets cursor deterministically (jump to a known boundary, then exact steps), re-derives
   the displayed option list after each move, and checks the highlighted row through the same
   display-order function that built the list.
3. Sends one commit press per handler. Does not chain confirms that could land on the next
   screen; treats confirm as one transaction, re-reads once, and aborts on screen-id mismatch.
4. Verifies a RAM postcondition (money delta, item count, party HP, move list, lead slot,
   battle turn/HP) rather than "keys sent".
5. On mismatch before commit: press B / restore to a recorded baseline, re-observe, return
   `refused` or `aborted` with structured detail. Never blind-retry the same keys.

### Intent facts

Expose every fact a human would glance at; do not give a single pre-digested score as the
observation. Battle move intent: move id/name, type, power, current/max PP, known type
multiplier, status flag. Switch: target pid/slot, species, level, HP, status, active flag.
Item: item id/name, count, effect. Menus: option text from RAM where available.

Ids come from content (`attack:move_id`, `switch:pid_42`, `buy:item_id`), not list index,
because option order can change between observation and action.

### Strategic decisions stay visible

An intent ends at the next stable decision screen. A handler never resolves a nested
strategic choice itself. Examples:

- `use_item_on_party(item_id, target_pid)` walks bag -> confirm -> target; a rare candy that
  opens move learn stops there and returns fresh options; it does not pick a forgotten move.
- `teach_move(party_pid, move_id, replace_slot)` requires an explicit replace slot or `skip`.
- `pc_withdraw(box, slot, qty)` takes quantity as a parameter and checks space first.
- Multi-page prompts: read option count from RAM, advance until the cursor appears, then
  check highlighted text.
- Menus whose options cannot be derived from RAM (unknown prompts, game-eligibility refusals)
  do not expose choices to the model. They use a named composite intent (`nurse_heal`,
  `confirm_prompt`, etc.) with a RAM postcondition, or a private code-only bounded recovery;
  raw `press` is not in model-visible actions. Emit an explicit `unmapped_screen` event to
  the model, never a silent loop.

### Battle intents

Model sees one list: attacks (all legal moves with facts above), switches (alive non-active
targets), usable bag items (id/name/qty/effect + party targets), catch balls if wild, run only
in wild battles. Forced switch lists only legal party choices; trainer battles omit run.
Struggle appears only when no move is selectable.

### Irregular/error path

- Transient animations/text: `BUSY`; wait for stable screen.
- Unmapped screen: no model-visible button list; code-only bounded escalation ladder, with an
  `unmapped_screen` alert.
- Commit mismatch: restore baseline before returning failure; never leave the game stranded
  mid-submenu.

## Coverage

- Test iterates every `ui_screen` enum and sub-stage: each maps to a semantic spec or an
  explicit `NO_SEMANTIC_ACTIONS` recovery route. Coverage alone is not enough; also assert
  the option list is derivable from a snapshot fixture.
- Handler tests use recorded/simulated `(screen, sub-stage)` states for cursor navigation,
  readback, transaction mismatch, baseline restore, and postcondition deltas.
- Shop remains the reference implementation until migrated to the shared spec table.

## Migration order

1. Battle: attacks/switches/items/catch/run/forced switch; remove button-level tools from
   model-visible legal actions; enrich move/item facts.
2. Prompt and dialogue-choice intents; move-learn replace/skip; composite heal/confirm.
3. Bag/party/PC/start-menu intents where a strategic choice exists; auto-recovery for
   incidental menus opened by handlers.
4. Safari and remaining special screens.
5. Retire raw `press` and positional slot/button tools from model-visible action surfaces;
   keep the plumbing private to handlers and the fallback registry.

## Hugo review conditions (must hold before removing raw press)

- Baseline + B-restore resync path for failed handlers.
- Sub-stage handlers and cursor model; an intent ends at the next stable decision screen.
- One commit press transaction with single post-read and screen-id mismatch abort.
- Semantic readback through the same display-order function, not just "left menu".
- Derivable-options tests, not only coverage.
- Options expose full glanceable facts, not a pre-chewed effect score.
- Irreversibles verify by state delta.
- No multi-step handler that hides a strategic choice; never auto-pick slot 4.
