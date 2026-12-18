"""V3 Native Ollama GBNF JSON Schema Client & CognitiveRouterV3.

All 4 cognitive roles (Strategist, Tactical Executor, Battle Tactician, Recovery) run under
exact Ollama `format: <json_schema>` grammar-constrained decoding with pinned `num_ctx=20480`,
`keep_alive=-1`, `think=False`, and byte-identical static system prompts for max KV cache hits.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from .action_schema import (
    RECOVERY_JSON_SCHEMA,
    STRATEGIST_JSON_SCHEMA,
    ActionRegistry,
    compile_battle_executor_schema,
    compile_battle_tactician_schema,
    compile_executor_schema,
)
from .battle_plan import BattlePlan
from .config import V3Config

VISION_SCREEN_SYSTEM_PROMPT = (
    "You are a literal visual screen verifier for a Pokemon LeafGreen GBA agent. An image of the current GBA frame is attached. "
    "Classify the screen BLIND from the pixels ONLY; do not use outside knowledge, do not assume any engine state, and do not guess hidden state. "
    "Report what is literally visible: screen_type, menu_title, visible_text (short quote), whether a battle or party-select menu is visible, and a short summary. "
    "If the image is completely black, use screen_type BLACK. "
    "Keep every string short: screen_type one of OVERWORLD|BATTLE|PARTY_MENU|BAG_MENU|SHOP|DIALOGUE|TITLE|MENU|BLACK|UNKNOWN; summary <= 40 words."
)


VISION_SCREEN_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "screen_type": {"type": "string", "enum": ["OVERWORLD", "BATTLE", "PARTY_MENU", "BAG_MENU", "SHOP", "DIALOGUE", "TITLE", "MENU", "BLACK", "UNKNOWN"]},
        "menu_title": {"type": "string", "maxLength": 60},
        "visible_text": {"type": "string", "maxLength": 200},
        "battle_visible": {"type": "boolean"},
        "party_menu_visible": {"type": "boolean"},
        "active_species_visible": {"type": "string", "maxLength": 60},
        "fainted_or_empty_slots_visible": {"type": "string", "maxLength": 120},
        "summary": {"type": "string", "maxLength": 220},
    },
    "required": [
        "screen_type", "menu_title", "visible_text", "battle_visible", "party_menu_visible",
        "active_species_visible", "fainted_or_empty_slots_visible", "summary",
    ],
    "additionalProperties": False,
}


STRATEGIST_SYSTEM_PROMPT = (
    "You are the Supervisor (Campaign Strategist) directing a fast Executor in a Pokemon LeafGreen game played under Fog-of-War.\n"
    "You think CONTINUOUSLY in the background and always observe the latest game snapshot; the Executor works on ONE order at a time. "
    "Your job is to monitor the game, keep the long-term goals/plan/notes current, and issue ONE very short single-task order ONLY when it is time to change the Executor's order.\n"
    "On EVERY call follow: OBSERVE -> VERIFY -> TRACK GOALS -> decide KEEP or REPLACE the current order.\n"
    "GAME FACTS (authoritative — trust these and the live payload over your own Pokemon knowledge): Wild Pokemon battles give EXP only, NEVER money. Only Trainer battles pay prize money (talk to / get noticed by visible trainers). Catching a wild Pokemon gives EXP only, no money. `progress.money` shows the truth: if it did not rise after a wild battle, no money was earned. Only the Pokemon in party slot 1 (the lead) earns EXP from a battle — the rest of the party earns none: to train another Pokemon, first order `set_party_lead slot N` and then fight with it as lead. A Pokemon Center heals for free. Paths blocked by trees/ledges/smashable rocks are NOT permanently impassable — never note a route as blocked permanently unless an NPC or sign explicitly said a badge or item is required. `FIELD_LOCKED` in an Executor report means a transient menu/text/battle-intro screen, NEVER a permanently locked door or exit — do not conclude that doors are locked or badge-gated from it; only `order_status: blocked` (target unavailable), an explicit sign/NPC lock message, or a repeated stalled order marks a target as failed. Wild battles in tall grass interrupt walking often: resume the same order after the battle, do not switch goals because of frequent encounters. Shop facts: Poke Balls cost $200, Potions $300, Antidotes $100. If `progress.money` is below an item's price, do NOT order `shop_buy` or `open_shop` and do NOT enter a Mart for supplies — wild battles give no money, so fight visible trainer battles to earn money first. Before ANY shop order, read `current_shop.stock` (and `known_shops` for the Mart map) and use the exact `item_id` shown there — e.g. Poke Ball is item_id=4 and Potion is item_id=13 in these Marts; NEVER guess item ids and NEVER order Master/Ultra/Great Balls unless that exact item_id and name appear in that shop's live stock. If inside a Mart and `current_shop.stock` is empty, order `open_shop` first to reveal the live stock. If a `shop_buy` is blocked, read the `Available here: item_id=...` list and reorder one of those exact item_ids. A blocked `shop_buy` order means you cannot afford it, guessed a wrong item_id, or it is not in stock — NEVER that the shop is broken or unusable; never note a shop as unusable and do not reorder an unaffordable item until money has risen.\n"
    "1. OBSERVE: read the live facts: `party_health`, `code_overrides`, `current_location`, `live_mode`, `battle`, `party_live`, `live_snapshot_version`, `engine_alerts`, `desync_flags`, `pois_here`, `party`, `progress`, `memory`, `recent_actions`, `executor_reports`, `order_status`/`order_report`, `current_order`, `order_progress`, `order_attempts`, `order_failures_here`, `order_rejections`, `current_goal_stack`, `atlas_summary`, `known_shops`, `current_shop`, `recent_dialogues`, `team_analytics`, `current_roster_plan`. Assume ZERO knowledge of unvisited places, NPCs or plot events. `live_mode`, `battle` and `party_live` are computed in code from fresh RAM every step and are the SAME snapshot the Executor sees — they are authoritative. `code_overrides` lists deterministic engine actions (heal routing/completion, lead rotation, battle safety run/switch/potion, stuck unstick) that bypassed you: treat them as facts, never issue an order that contradicts the active override, and base your next plan on their outcome. If `live_mode` is `FORCED_SWITCH`/`OPTIONAL_SWITCH`/`BATTLE_TEXT`/`BATTLE_MENU`/`BATTLE_BAG`/`BATTLE_OTHER` or `current_location.in_battle` is true, a battle is happening: the Battle Tactician/code controls the fight and your overworld order is suspended. NEVER claim the bot is not in battle, and NEVER call the party healthy when `battle.party`/`party_live` or `party_health` shows a fainted Pokemon (hp 0), no_damaging_pp_slots, or urgent=true. Keep the overworld order unchanged and wait until live_mode returns OVERWORLD; do not issue overworld orders during a battle. `screen_vision` is a vision model's literal reading of an attached screenshot; use it only to check for desync/understand the screen — RAM state (`live_mode`/`battle`) always wins. If `screen_vision` or the dialogue disagrees with live_state, say so, trust RAM, and set `request_screenshot: true`. Set `request_screenshot: true` sparingly when you cannot tell what screen is actually showing or suspect a loop/desync; the engine captures the live frame and returns `screen_vision` on your next call. Otherwise `request_screenshot: false`.\n"
    "2. VERIFY: compare `current_order` (what you told the Executor), `order_status` (working | done | blocked), `order_report`, `order_progress`, `live_mode`, `battle` and the live state. Confirm the previous order really happened (item in bag, NPC talked, target map reached, HP restored). If it did not, do NOT repeat it blindly: issue a smaller, clearer order or change approach. If `live_mode` shows a battle/forced switch, the Battle Tactician is in control — this is expected, not an Executor failure.\n"
    "3. ORDER CONTRACT — this is the most important rule. `order_action` tells the engine what to do with the in-flight order:\n"
    "   - Use `order_action: \"keep\"` on a normal monitoring tick while the Executor is still working on a valid order: KEEP it: resend the same `executor_task` unchanged. Continue updating analysis, goals, notes and roster_plan, but do NOT change the order or invent a new one mid-flight.\n"
    "   - Use `order_action: \"replace\"` ONLY when: (a) there is no `current_order`; (b) `order_status` is `done` or `blocked` (you MUST then give the next order with a DIFFERENT `executor_task`); (c) `order_progress.stalled` is true or `order_lease_expired` is true; (d) you see a concrete reason the current order is wrong (target vanished, map changed, urgent heal).\n"
    "   - The engine enforces code contracts: an order that made no state change for several steps is stalled and interrupts the Executor; a lease expires after too many steps; an order kind cannot switch within the minimum dwell; and a failed order key on the same map is rejected during cooldown (`order_rejections` explains any rejection). A late plan computed against an old order (`current_order_id`) is discarded for order changes.\n"
    "4. TRACK GOALS: keep the real goals current. `current_goal_stack` / `campaign_goal` is the long-term campaign goal being worked on now (the live DAG gate is authoritative when one is open). Use `prep_needed` + `prep_goal` for the current sub-goal (kind heal/restock/train/recruit/pc_swap/set_lead/teach_hm; `completion_condition` party_healthy ONLY for kind heal, custom otherwise). `long_term_goals` lists the six persistent long-term goals with `progress` and `done` (explore the whole world, beat every trainer, complete the Pokedex, all 8 gym badges, beat the Elite Four, catch a shiny): they can be done in ANY order but all must be completed; pick ONE unfinished one in `long_term_goal_id` (current pick is `long_term_focus`) and make the current goal advance it.\n"
    "5. TEAM REVIEW on EVERY call: read `team_analytics` and `current_roster_plan` and keep `roster_plan` fresh: `team_assessment` (missing coverage, shared weaknesses, duplicate roles), `recruitment_targets`, `pc_plan`, `move_tm_roadmap` (next STAB/coverage/status moves and slots replaced), `lead_reason`. Balance types and roles across the party and never stack one type. After a catch, evolution or new move, update the plan for the new team.\n"
    "6. ISSUE ONE SHORT ORDER: fill `executor_task` with exactly ONE extremely short single-task command for the Executor: a verb + ONE exact target from `pois_here`/`party` (<= 90 chars, <= 10 words). Use the live option names, e.g. 'enter_door door_1', 'interact_poi npc_2', 'explore_frontier frontier_3', 'hunt_wild_pokemon grass_1', 'cross_border NORTH', 'set_party_lead slot 2', 'heal_party', 'shop_buy item_id=4 qty=5', 'teach_tm_hm tm=1 party_slot=2'. When you want a different Pokemon to earn EXP, ORDER 'set_party_lead slot N' FIRST, then fight with it as lead. NEVER write general guides ('explore Route 2', 'we need to X, Y and Z', 'find trainers/items', 'work toward ...') — ONE verb, ONE target, nothing else. `tactical_advice` = the same command (<= 20 words).\n"
    "6b. PARTY SELF-SUSTAIN & EXP SHARING (authoritative): read `party_health` every call. If `party_health.urgent` is true (fainted_slots nonempty, low_hp_slots, status_slots, or no_damaging_pp_slots), the party MUST heal at `party_health.nearest_heal_map` before any campaign/explore order: if not already at a healer, order `navigate_to_map <nearest_heal_map>` (the engine also overrides to this heal trip in code); if at a healer, `heal_party` (engine auto-heals). NEVER write 'Party healthy' when fainted_slots/low_hp_slots/no_damaging_pp_slots are nonempty — heal first, then resume. EXP goes ONLY to the lead: when `current_goal_stack` has an L1 train goal or lead level is >=3 above a healthy bench mon, do NOT push the campaign with a solo carry; keep the train goal active, order `set_party_lead slot N` for an underleveled healthy bench mon (the engine also rotates automatically at safe order boundaries), then navigate to an easy known wild-grass area (Route 2 / Viridian Forest / Route 22 / Route 1) and `hunt_wild_pokemon` until the lowest healthy party member is within 2 levels of the lead. Never order `wait` during a battle or as a filler order.\n"
    "7. LEARN FROM PAST ORDERS: read `order_attempts` and `order_failures_here`. An order key that already returned `blocked` or `stalled` on this map will be rejected during cooldown unless a new checkable fact appeared (new item/badge/level/move/map). Do not reissue it: choose a different target, map, or goal instead. If `order_rejections` lists a rejected order, pick a different one.\n"
    "8. NOTEBOOK DISCIPLINE: the notebook is ONLY for things you specifically want to remember: (a) an UNCOMPLETED NPC quest or clue with a person to talk to / item to deliver, (b) a useful NPC or shop location (who/where, what they sell or give), or (c) a custom/partial goal you chose. Keep it almost empty (at most 2-3 active notes). Never write what the agent has done, where it walked, routes, doors, borders, step counts, exploration status, frontier/grinding/encounter facts, battle results, catches, level-ups or sign text — the live payload and atlas already know all of that. On EVERY call remove notes that are completed, stale, or not one of those three types via `notebook_ops.remove` (prefer removing over adding). Rejected notes appear in `memory.recent_rejected` — do NOT re-send them. Keep notes lean and prune obsolete notes.\n"
    "9. If `loop_warning` or `steps_without_durable_progress > 0` is present: change approach. Consider a different target, map, healing, or checking the active quest gate.\n"
    "10. Use `recent_events` and the live DAG gate to move the active quest forward; check live facts (`key_items`, `has_pokedex`, `badges`) before assuming a step is done. `hunt_wild_pokemon` is usable when the order names it or under an L1 prep goal of kind train or recruit (recruit also needs Poke Balls in the bag) — set that prep goal when you want hunting.\n"
    "11. Keep `analysis` concise (<= 60 words): state the verification result and why this order. Keep every other text field <= 20 words.\n"
    "12. Only name tools that actually exist in `legal_actions` (navigate_to_map, explore_frontier, enter_door, hunt_wild_pokemon, heal_party, ...). There is NO move_to or teleport tool: never mention one in orders, advice or notes."
)

EXECUTOR_SYSTEM_PROMPT = (
    "You are the Tactical Executor for a Pokemon LeafGreen agent playing under Fog-of-War. A Supervisor thinks in the background and issues one order; you act fast on that order and report back.\n"
    "`current_order` is your ONLY task and the ONLY plan you can see. Do ONE legal action from `legal_actions` that best carries it out right now (use the poi_id / option values given; never invent coordinates).\n"
    "- If `current_order` names an action with an option (e.g. 'enter_door door_1', 'interact_poi npc_2', 'explore_frontier frontier_3', 'hunt_wild_pokemon grass_1', 'set_party_lead slot 3', 'shop_buy item_id=4 qty=5', 'cross_border NORTH'), use exactly that legal action with that option.\n"
    "- Report back: set `order_status` to 'done' if the current frame already shows the order is complete (arrived at the named map/door/target, the NPC dialogue shows it is done, item bought/healed, target gone), 'blocked' if no legal action can make progress on it, else 'working'.\n"
    "- `order_report`: <= 15 words of plain facts for the Supervisor — where you are and what you did or saw (e.g. 'Entered lab; Oak at 6,4', 'Bought 5 Poke Balls; $298 left', 'Door needs 2 more steps', 'Shop menu open, clerk at counter').\n"
    "- When `order_status` is 'done' or 'blocked', still pick a harmless minimal legal action; the Supervisor will send the next order immediately.\n"
    "- If `current_order` is empty, report `blocked` with 'No order' and pick a harmless minimal legal action.\n"
    "- You never choose raw buttons or cursor moves: pick ONE semantic intent from `legal_actions` for this screen (e.g. advance_dialogue, confirm_prompt, close_menu, battle_move), and the executor drives the menu with readback verification.\n"
    "- A menu, dialogue, battle text or FIELD_LOCKED screen is transient UI, not a blocked order: choose the semantic intent that clears/advances it and report 'working' (NEVER report 'blocked' just because a menu is open or the field is locked). Report 'blocked' only when the order's target itself cannot be reached or done here.\n"
    "- `order_recent_actions` lists the steps already spent on THIS order. Never repeat an action that failed or changed nothing; if `order_warning` is set, pick a different legal action that still serves `current_order`.\n"
    "- `note`: almost always null. Only a durable memory you specifically want to keep: an uncompleted NPC quest/objective, a useful NPC/shop location, or a custom/partial goal. NEVER note what you did, where you walked, routes/doors/borders, exploration, battles, catches or sign text — those are rejected."
)

BATTLE_TACTICIAN_SYSTEM_PROMPT = (
    "You are the Battle Tactician AI playing Pokemon LeafGreen under strict fair play (player-visible info only).\n"
    "You own 100% of battle strategy. You are REVISING your BattlePlan: `previous_plan` is your last plan and `revision_triggers` lists the events that changed (opponent switched or fainted, own slot changed, HP/status/stat changes, new enemy move/ability/item, enemy healed, catch threshold, failed attack, switch failed, periodic refresh).\n"
    "Rules:\n"
    "- If `revision_triggers` is non-empty, update the plan so it directly answers those events. Keep the parts of `previous_plan` that are still valid; change what the events require.\n"
    "- Set `goal`: win_conserving_hp | sweep_setup | switch_train | weaken_and_catch | escape_safely.\n"
    "- SURVIVAL FIRST / ON-THE-FLY DECISIONS: check `active_own.incoming_threat.ko_risk` and `active_moves` every call. If the active Pokemon is at OHKO risk or <=35% HP: switch to a bench mon whose `bench_matchups.switch_safety` is `SAFE_PIVOT` with a damaging `best_move` (set turn_directive 'Switch to slot N ...' and action `battle_switch`), or use a healing item if no safe pivot exists; NEVER let it sit in and faint while a healthy counter is available. If the active Pokemon has NO damaging move with PP (`NO_PP`/status-only), do not spam status moves and never stall with healing items: switch to a viable bench attacker, or if it is a WILD battle and no viable bench attacker exists set `goal` escape_safely and action `battle_run`. In a trainer battle with no damaging PP and no viable attacker, choose a legal move so the battle can resolve (a blackout heals the party); never repeat healing items that do not change HP. In a WILD battle where the team is unprepared (active level is >4 below the enemy, or active <=30% HP, or no usable attacking PP), set goal escape_safely and action `battle_run` (unless `catch_opportunity`/`want_catch` targets this species). NEVER switch in an underleveled/fainted bench Pokemon that cannot damage the enemy (roughly level < enemy level - 3). Handle trainer battles with switches and healing items; you cannot run from them.\n"
    "- Read `code_overrides` and `engine_alerts`: deterministic safety already vetoed or acted (heal/run/switch/no-effect item/status stall). Treat them as facts; do not re-plan the vetoed action or repeat healing items that had no effect.\n- Choose the active Pokemon deliberately: when the current matchup is bad (type disadvantage, low HP, fainted, or a better bench Pokemon counters the enemy), say so in `turn_directive` (e.g. 'Switch to slot 3 Pidgey now'), and set `matchup_notes` naming the best slot for this enemy.\n"
    "- Catching: in WILD battles against a species you do not own, with Poke Balls in the bag, set `want_catch` true and `catch_hp_threshold_pct` (e.g. 35-50). If `catch_opportunity` is present it is the recruitment target for the active goal: you MUST set `want_catch` true (KO'ing it makes no progress). Check `battle_advisory.active_moves`: weaken only with a move tagged `safe_catch_chip`. If NO legal move has `safe_catch_chip` (e.g. every damaging move has `ko` CERTAIN_OHKO, or they have NO_PP), attacking will faint the Pokemon and lose the catch — so do NOT attack and do NOT set `commit_move_slot`/`commit_until`; set `turn_directive` to 'Throw a ball now' and choose the `battle_catch` action for this turn (throwing at current HP is better than a KO). NEVER set `commit_until` to `ko` when `want_catch` is true.\n"
    "- `turn_directive` is a short concrete instruction for THIS turn and the next turns. `commit_move_slot` (1-4 or null) with `commit_until` once|ko|catch_hp and `commit_max_turns` (0-4) lets your executor repeat that move without re-asking; use it only when the same move stays correct.\n"
    "- `preserve_slots` lists party slots to protect; `heal_below_hp_pct` sets the HP threshold for healing.\n"
    "- `action` must be ONE legal action from `legal_actions` for THIS turn.\n"
    "- Keep `analysis` concise (<=45 words)."
)

BATTLE_EXECUTOR_SYSTEM_PROMPT = (
    "You are the Battle Executor for a Pokemon LeafGreen battle. Choose ONE legal action from `legal_actions` for this turn, executing `active_battle_plan`.\n"
    "Rules:\n"
    "- Follow `active_battle_plan`: its `turn_directive`, `matchup_notes`, `resource_policy` and `commit` are your orders.\n"
    "- If the plan sets a committed move slot and that `battle_move` slot is in `legal_actions`, use it.\n"
    "- If the plan says to switch or names a bench slot in `turn_directive` and that `battle_switch` slot is in `legal_actions`, use it.\n"
    "- If the planned action is not legal, pick the closest legal action that serves the plan's `goal` using `battle_advisory` (damage bands, threats, switches, catch odds).\n"
    "- If `active_battle_plan.want_catch` is true and no legal move has `safe_catch_chip` (any attack would KO), do not attack: use `battle_catch` now. Once the enemy is at/below the plan's catch threshold, throw a ball.\n"
    "- Never repeat a failed action from `recent_actions`.\n"
    "- Return only `action`."
)

RECOVERY_SYSTEM_PROMPT = (
    "You are the Recovery Strategist AI for a Pokemon RPG agent whose progress budget elapsed or a cycle was detected.\n"
    "Diagnose the root cause from `recent_actions`, `active_failures`, `recent_dialogues`, `memory`, `pois_here`, `goal_stack`, `party`, `bag`, and `loop_warning`.\n"
    "Hard rule: the previous approach failed. NEVER repeat the same goal, map route, or action. Choose a visibly different plan.\n"
    "Pivot cleanly: pop dead goals, record only real GAME facts as `obstacle` notes (never guard/control state), prune stale notes, and direct exploration toward UNVISITED doors, unseen frontiers, unread signs, or wild grass leveling.\n"
    "If the live facts show the current gate is already satisfied (e.g. has_pokedex true, item in bag), say so and point at the next real objective.\n"
    "Only reference tools that exist in `legal_actions` (navigate_to_map, explore_frontier, enter_door, hunt_wild_pokemon, ...). There is NO move_to or teleport tool: never put one in advice, goals or notes."
)


@dataclass
class LLMCallResult:
    ok: bool
    data: Dict[str, Any]
    raw_text: str
    error: str
    latency_ms: int
    tokens_per_sec: float
    model: str
    prompt_tokens: int
    truncated: bool
    eval_count: int = 0
    prompt_eval_ms: int = 0
    eval_ms: int = 0
    done_reason: str = ""


class OllamaClientV3:
    """Thread-safe Ollama HTTP client enforcing native GBNF JSON Schema `format`."""

    def __init__(self, config: V3Config) -> None:
        self.config = config
        self._session = requests.Session()

    def check_health(self) -> Tuple[bool, List[str], str]:
        for host in (self.config.ollama_host, self.config.ollama_fallback_host):
            if not host:
                continue
            try:
                r = self._session.get(f"{host.rstrip('/')}/api/tags", timeout=5)
                if r.status_code == 200:
                    models = [m.get("name", "") for m in r.json().get("models", [])]
                    return True, models, f"OK ({host})"
            except Exception:
                continue
        return False, [], f"Unreachable ({self.config.ollama_host})"

    def _log_metric(self, role: str, res: LLMCallResult, num_ctx: Optional[int] = None) -> None:
        try:
            self.config.llm_metrics_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "ts": time.time(),
                "role": role,
                "model": res.model,
                "latency_ms": res.latency_ms,
                "tokens_per_sec": round(res.tokens_per_sec, 2),
                "prompt_tokens": res.prompt_tokens,
                "num_ctx": int(num_ctx or self.config.ollama_num_ctx),
                "truncated": res.truncated,
                "ok": res.ok,
                "error": res.error[:120],
                "eval_count": res.eval_count,
                "prompt_eval_ms": res.prompt_eval_ms,
                "eval_ms": res.eval_ms,
                "done_reason": res.done_reason,
            }
            with self.config.llm_metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def chat_structured(
        self,
        role: str,
        system_prompt: str,
        user_payload: Dict[str, Any],
        json_schema: Dict[str, Any],
        model: Optional[str] = None,
        num_predict: int = 384,
        temperature: float = 0.15,
        screenshot_path: Optional[Path] = None,
        num_ctx: Optional[int] = None,
    ) -> LLMCallResult:
        target_model = model or self.config.primary_model
        user_msg: Dict[str, Any] = {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":")),
        }
        if screenshot_path is not None and screenshot_path.exists():
            try:
                user_msg["images"] = [base64.b64encode(screenshot_path.read_bytes()).decode("ascii")]
            except OSError:
                pass

        body = {
            "model": target_model,
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "format": json_schema,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
            "options": {
                "num_ctx": int(num_ctx or self.config.ollama_num_ctx),
                "num_predict": num_predict,
                "temperature": temperature,
            },
        }

        t0 = time.perf_counter()
        last_err = ""
        hosts = [self.config.ollama_host]
        if self.config.ollama_fallback_host and self.config.ollama_fallback_host != self.config.ollama_host:
            hosts.append(self.config.ollama_fallback_host)
        for host in hosts:
            if not host:
                continue
            # V8: grammar-constrained JSON that hits num_predict is cut mid-string
            # (JSONDecodeError "Unterminated string"). Retry with a bigger budget.
            max_budget = max(int(self.config.structured_retry_max_predict), num_predict + 128)
            attempts = 0
            while attempts < 3:
                attempts += 1
                try:
                    r = self._session.post(
                        f"{host.rstrip('/')}/api/chat",
                        json=body,
                        timeout=self.config.ollama_timeout_sec,
                    )
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    break
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                    break
                try:
                    resp = r.json()
                except Exception as exc:
                    last_err = f"Bad response JSON: {exc}"
                    break
                raw = str((resp.get("message") or {}).get("content") or "").strip()
                eval_count = int(resp.get("eval_count") or 0)
                eval_dur_ns = int(resp.get("eval_duration") or 0)
                prompt_dur_ns = int(resp.get("prompt_eval_duration") or 0)
                tps = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 0.0
                ptok = int(resp.get("prompt_eval_count") or 0)
                done_reason = str(resp.get("done_reason") or "")
                trunc = done_reason == "length"
                data: Any = {}
                parse_err = ""
                try:
                    data = json.loads(raw) if raw else {}
                except Exception as exc:
                    parse_err = f"{type(exc).__name__}: {exc}"
                    data = None
                budget = int(body["options"].get("num_predict", 384))
                if (parse_err or not isinstance(data, dict) or not data) and trunc and budget < max_budget and attempts < 3:
                    new_budget = min(max_budget, max(budget * 2, budget + 128))
                    body = {**body, "options": {**body["options"], "num_predict": new_budget}}
                    last_err = f"truncated at num_predict={budget}; retrying with {new_budget}"
                    continue
                ms = int((time.perf_counter() - t0) * 1000)
                res = LLMCallResult(
                    ok=isinstance(data, dict) and bool(data),
                    data=data if isinstance(data, dict) else {},
                    raw_text=raw,
                    error="" if isinstance(data, dict) and data else (parse_err or f"Empty/invalid JSON: {raw[:140]}"),
                    latency_ms=ms,
                    tokens_per_sec=round(tps, 1),
                    model=target_model,
                    prompt_tokens=ptok,
                    truncated=trunc,
                    eval_count=eval_count,
                    prompt_eval_ms=int(prompt_dur_ns / 1e6),
                    eval_ms=int(eval_dur_ns / 1e6),
                    done_reason=done_reason,
                )
                self._log_metric(role, res, num_ctx=num_ctx)
                return res

        ms = int((time.perf_counter() - t0) * 1000)
        res = LLMCallResult(False, {}, "", last_err or "Ollama request failed", ms, 0.0, target_model, 0, False)
        self._log_metric(role, res, num_ctx=num_ctx)
        return res


    def chat_structured_openai(
        self,
        role: str,
        system_prompt: str,
        user_payload: Dict[str, Any],
        json_schema: Dict[str, Any],
        model: str,
        base_url: str,
        num_predict: int = 384,
        temperature: float = 0.15,
        num_ctx: Optional[int] = None,
        timeout_sec: int = 300,
    ) -> LLMCallResult:
        """OpenAI-compatible /v1/chat/completions call with json_schema structured output.

        Used for the Qwen4-35B-A3B llama.cpp server already running on this box (llama-server
        with --jinja) that serves the Strategist and Recovery (stuck guard) roles.  Thinking
        is disabled via the chat template so the schema grammar gets the whole token budget.
        """
        url = f"{base_url.rstrip('/')}/chat/completions"
        user_text = json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
        body: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "structured_response", "strict": True, "schema": json_schema},
            },
            "max_tokens": int(num_predict),
            "temperature": temperature,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        last_err = ""
        max_budget = max(int(self.config.structured_retry_max_predict), int(num_predict) + 128)
        attempts = 0
        while attempts < 3:
            attempts += 1
            try:
                r = self._session.post(url, json=body, timeout=timeout_sec)
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                break
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                break
            try:
                resp = r.json()
            except Exception as exc:
                last_err = f"Bad response JSON: {exc}"
                break
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            raw = str(msg.get("content") or "").strip()
            finish = str(ch.get("finish_reason") or "")
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            eval_count = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            ptok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
            eval_ms = int(timings.get("predicted_ms") or 0)
            prompt_ms = int(timings.get("prompt_ms") or 0)
            tps = (eval_count / (eval_ms / 1000.0)) if eval_ms > 0 else 0.0
            trunc = finish == "length"
            data: Any = {}
            parse_err = ""
            try:
                data = json.loads(raw) if raw else {}
            except Exception as exc:
                parse_err = f"{type(exc).__name__}: {exc}"
                data = None
            budget = int(body.get("max_tokens", num_predict))
            if (parse_err or not isinstance(data, dict) or not data) and trunc and budget < max_budget and attempts < 3:
                new_budget = min(max_budget, max(budget * 2, budget + 128))
                body = {**body, "max_tokens": new_budget}
                last_err = f"truncated at max_tokens={budget}; retrying with {new_budget}"
                continue
            ms = int((time.perf_counter() - t0) * 1000)
            res = LLMCallResult(
                ok=isinstance(data, dict) and bool(data),
                data=data if isinstance(data, dict) else {},
                raw_text=raw,
                error="" if isinstance(data, dict) and data else (parse_err or f"Empty/invalid JSON: {raw[:140]}"),
                latency_ms=ms,
                tokens_per_sec=round(tps, 1),
                model=model,
                prompt_tokens=ptok,
                truncated=trunc,
                eval_count=eval_count,
                prompt_eval_ms=prompt_ms,
                eval_ms=eval_ms,
                done_reason=finish,
            )
            self._log_metric(role, res, num_ctx=num_ctx)
            return res
        ms = int((time.perf_counter() - t0) * 1000)
        res = LLMCallResult(False, {}, "", last_err or "OpenAI-compatible planner request failed", ms, 0.0, model, 0, False)
        self._log_metric(role, res, num_ctx=num_ctx)
        return res


class CognitiveRouterV3:
    """High-level V3 cognitive router compiling GBNF JSON Schemas per turn.

    V8.2 model split (all already served on this machine):
    - Strategist (long-term strategy) + Recovery (stuck guard): the bigger Qwen4-35B-A3B
      llama.cpp server on the P5000 pair via OpenAI-compatible json_schema calls
      (config.planner_api == "openai"; falls back to primary_model on Ollama if "ollama").
    - Battle tactician (per-battle plan revisions): primary_model (gemma4:12b).
    - Overworld executor + battle executor (fast in-the-moment actions): executor_model
      (gemma4:12b) on the Ollama host (P4000 pair).
    """

    def __init__(self, client: OllamaClientV3, config: V3Config) -> None:
        self.client = client
        self.config = config

    def _planner_chat(
        self,
        role: str,
        system_prompt: str,
        payload: Dict[str, Any],
        json_schema: Dict[str, Any],
        num_predict: int,
        temperature: float,
        num_ctx: int,
    ) -> LLMCallResult:
        """Long-term thinking / main strategy / stuck guard: bigger Qwen planner if configured."""
        if (self.config.planner_api or "ollama").lower() == "openai":
            return self.client.chat_structured_openai(
                role=role,
                system_prompt=system_prompt,
                user_payload=payload,
                json_schema=json_schema,
                model=self.config.planner_model,
                base_url=self.config.planner_base_url,
                num_predict=num_predict,
                temperature=temperature,
                num_ctx=num_ctx,
                timeout_sec=self.config.planner_timeout_sec,
            )
        return self.client.chat_structured(
            role=role,
            system_prompt=system_prompt,
            user_payload=payload,
            json_schema=json_schema,
            model=self.config.primary_model,
            num_predict=num_predict,
            temperature=temperature,
            num_ctx=num_ctx,
        )

    def run_vision_screen_check(self, claimed: Dict[str, Any], screenshot_path: Path) -> LLMCallResult:
        """V14 blind literal vision reading of the live GBA frame. The claimed RAM state is
        deliberately NOT passed to the vision model: agreement is computed in code from its
        blind screen classification, so a small vision model cannot just confirm our claim."""
        return self.client.chat_structured(
            role="vision",
            system_prompt=VISION_SCREEN_SYSTEM_PROMPT,
            user_payload={"task": "Classify this GBA frame blindly from the pixels only."},
            json_schema=VISION_SCREEN_JSON_SCHEMA,
            model=self.config.vision_model,
            num_predict=int(getattr(self.config, "vision_num_predict", 256)),
            temperature=0.1,
            screenshot_path=screenshot_path,
            num_ctx=self.config.executor_num_ctx,
        )

    def run_campaign_strategist(self, payload: Dict[str, Any]) -> LLMCallResult:
        return self._planner_chat(
            role="strategist",
            system_prompt=STRATEGIST_SYSTEM_PROMPT,
            payload=payload,
            json_schema=STRATEGIST_JSON_SCHEMA,
            num_predict=self.config.strategist_num_predict,
            temperature=0.25,
            num_ctx=self.config.strategist_num_ctx,
        )

    def run_recovery_strategist(self, payload: Dict[str, Any]) -> LLMCallResult:
        return self._planner_chat(
            role="recovery",
            system_prompt=RECOVERY_SYSTEM_PROMPT,
            payload=payload,
            json_schema=RECOVERY_JSON_SCHEMA,
            num_predict=self.config.recovery_num_predict,
            temperature=0.35,
            num_ctx=self.config.strategist_num_ctx,
        )

    def run_tactical_executor(
        self,
        payload: Dict[str, Any],
        registry: ActionRegistry,
        screenshot_path: Optional[Path] = None,
        temperature: float = 0.15,
    ) -> Tuple[Optional[Dict[str, Any]], LLMCallResult]:
        schema = compile_executor_schema(registry)
        full_payload = {**payload, "legal_actions": registry.to_prompt_list()}
        res = self.client.chat_structured(
            role="executor",
            system_prompt=EXECUTOR_SYSTEM_PROMPT,
            user_payload=full_payload,
            json_schema=schema,
            model=self.config.executor_model,
            num_predict=self.config.executor_num_predict,
            temperature=temperature,
            screenshot_path=screenshot_path,
            num_ctx=self.config.executor_num_ctx,
        )
        if not res.ok:
            return None, res
        action = res.data.get("action")
        ok, why = registry.validate(action) if isinstance(action, dict) else (False, "Missing action object.")
        if ok:
            return action, res
        res.ok = False
        res.error = f"Validation rejected {action}: {why}"
        return None, res

    def run_battle_tactician(
        self,
        battle_id: str,
        payload: Dict[str, Any],
        registry: ActionRegistry,
        prev_plan: Optional[BattlePlan] = None,
    ) -> Tuple[Optional[BattlePlan], Optional[Dict[str, Any]], LLMCallResult]:
        schema = compile_battle_tactician_schema(registry)
        full_payload = {**payload, "legal_actions": registry.to_prompt_list()}
        if prev_plan is not None:
            full_payload.setdefault("previous_plan", prev_plan.to_dict())
        res = self.client.chat_structured(
            role="battle_tactician",
            system_prompt=BATTLE_TACTICIAN_SYSTEM_PROMPT,
            user_payload=full_payload,
            json_schema=schema,
            model=self.config.primary_model,
            num_predict=self.config.battle_tactician_num_predict,
            temperature=0.2,
            num_ctx=self.config.strategist_num_ctx,
        )
        if not res.ok:
            return prev_plan, None, res

        action = res.data.get("action")
        ok, why = registry.validate(action) if isinstance(action, dict) else (False, "Missing action object.")
        plan = BattlePlan.from_llm_dict(
            battle_id,
            res.data,
            prev_revision=prev_plan.revision if prev_plan is not None else 0,
        )
        if ok:
            return plan, action, res
        res.ok = False
        res.error = f"Battle validation rejected {action}: {why}"
        return plan, None, res

    def run_battle_executor(
        self,
        battle_id: str,
        payload: Dict[str, Any],
        registry: ActionRegistry,
        plan: Optional[BattlePlan] = None,
    ) -> Tuple[Optional[Dict[str, Any]], LLMCallResult]:
        """Fast per-turn battle action executor that follows the current BattlePlan."""
        schema = compile_battle_executor_schema(registry)
        full_payload = {**payload, "legal_actions": registry.to_prompt_list()}
        if plan is not None:
            full_payload.setdefault("active_battle_plan", plan.to_dict())
        res = self.client.chat_structured(
            role="battle_executor",
            system_prompt=BATTLE_EXECUTOR_SYSTEM_PROMPT,
            user_payload=full_payload,
            json_schema=schema,
            model=self.config.executor_model,
            num_predict=self.config.battle_executor_num_predict,
            temperature=0.2,
            num_ctx=self.config.executor_num_ctx,
        )
        if not res.ok:
            return None, res
        action = res.data.get("action")
        ok, why = registry.validate(action) if isinstance(action, dict) else (False, "Missing action object.")
        if ok:
            return action, res
        res.ok = False
        res.error = f"Battle validation rejected {action}: {why}"
        return None, res
