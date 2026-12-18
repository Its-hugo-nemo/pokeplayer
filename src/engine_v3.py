"""V3 Autonomous LeafGreen AgentEngine.

Integrates all 7 V3 architectural pillars:
1. Native Ollama GBNF JSON Schema constrained decoding (ActionRegistry + CognitiveRouterV3).
2. Unified State-Graph Cycle & Progress Budget Engine (persistent per-state effect masking
   across menus/dialogues AND arbitrary-length overworld cycles).
3. Semantic POI WorldAtlas (symbolic door_1/frontier_1/sign_1/npc_1/grass_1 IDs, non-walkable
   animated outdoor building doors, first-class ConditionalBlocker auto-reopen on story progress).
4. 3-Tier Hierarchical Memory (auto-archiving scratchpad, open quests/obstacles, long-term
   shop stock, wild species sightings by route, fair-play Trainer rematch memory).
5. Autonomous catching, tall-grass grinding, party/PC curation, and zero-hardcode Battle Tactician.
6. Async overlap during battle intros, Nurse Joy heals, and long overworld walks.
7. 100% compatible with verbatim :8780 lobby display stream UI & :8770 read-only Observer UI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from .action_schema import (
    HEAL_LOC_KEYWORDS,
    ActionRegistry,
    _WILD_BATTLE_INTENT_RE,
    _party_needs_healing,
    build_action_registry,
    sanitize_tool_references,
)
from .battle_advisor import FairPlayBattleAdvisor
from .battle_plan import BattleDiffWatcher, BattlePlan, catch_window_action
from .config import V3Config
from .cycle_engine import CycleEngine
from .emulator import GBA_H, GBA_W, EmulatorBus
from .executor_v3 import ActionExecutorV3
from .frame_driver import FrameDriver
from .goal_stack import GoalItem, GoalStack, RosterPlan, build_team_analytics
from .llm_client import CognitiveRouterV3, LLMCallResult, OllamaClientV3
from .nicknames import pick_computer_nickname, used_names_from_state
from .longterm_goals import LONG_TERM_GOAL_IDS, evaluate_long_term_goals
from .memory_v3 import BattleIntelEvent, MemoryV3, TrainerIntel
from .progression_dag import KantoDAG, compute_readiness_telemetry
from .ram_decoder import FairPlayRAMDecoder, GameStateV2
from .rom_ref import RomSpeciesRef
from .semantic_atlas import SemanticAtlas, SemanticPOISet, map_id_of

_CHOICE_RE = re.compile(
    r"(\?|\b(?:yes|no|buy|sell|heal|deposit|withdraw|learn|forget|delete|nickname|switch|about to use|will you|which|choose)\b)",
    re.IGNORECASE,
)


# Advice written about a hurt party ("HP is low", "go heal at the Center") must not keep
# driving the bot once the party is fully restored — the heal-overlap and the walk to the
# Center leave the old text in tactical_advice and the executor followed it back to the Center.
_HURT_ADVICE_RE = re.compile(
    r"\b(hp is low|low hp|hp low|low on hp|at \d{1,3}% ?hp|\d{1,3}% ?hp|needs? healing|needs? a heal"
    r"|is (?:hurt|damaged|poisoned|paralyzed|burned|asleep|fainted)|low on pp|no pp)\b",
    re.IGNORECASE,
)


_EMBEDDED_JSON_KEY_RE = re.compile(
    r'\\?"\s*,\s*\\?"(?:preferred_lead_mode|preferred_lead_slot|lead_reason|recruitment_targets'
    r'|pc_plan|move_tm_roadmap|team_assessment|party_roles|analysis|tactical_advice|notebook_ops'
    r'|campaign_goal|prep_goal|prep_needed|prep_goal_text|root_cause|new_prep_goal)\s*\\?"\s*:'
)


def clean_model_text(text: Any) -> str:
    """Cut model text that spilled escaped JSON object keys into a string field.

    gemma4:12b occasionally emits a schema field like
    team_assessment = 'Missing coverage.\",\"recruitment_targets\":[\"Pidgey\"]...' instead of
    closing the string.  Keep the real sentence and drop the leaked JSON tail.
    """
    s = str(text or "")
    m = _EMBEDDED_JSON_KEY_RE.search(s)
    if m:
        s = s[:m.start()]
    return s.rstrip(' \t\n\\",:')


def _party_fully_healthy(state: GameStateV2) -> bool:
    party = [p for p in state.party if not p.is_egg]
    return bool(party) and all(p.hp == p.max_hp and p.status == 0 and p.all_pp_full for p in party)


def _prep_condition(kind: str, cond: str) -> str:
    """`party_healthy` is only a real completion signal for heal goals.

    The planner schema offers party_healthy for every prep kind and the LLM picks it for
    recruit/train/restock goals too; those goals are not done just because the party is
    at full HP (a fresh recruit goal was popped on the very next step, so the bot never
    restocked or caught and fell back to the campaign behavior of fleeing wild battles).
    """
    c = (cond or "custom").strip().lower()
    if c == "party_healthy" and kind.strip().lower() != "heal":
        return "custom"
    return c


def _wants_wild_battles(goals: GoalStack) -> bool:
    """True when the active goal/advice asks for hunting/training/recruiting/catching.

    Used to keep the battle fast-path from auto-fleeing a wild encounter the bot went
    into tall grass to fight (the L0 campaign text here says 'train/recruit coverage').
    """
    active = goals.active
    if active is not None and active.kind in ("train", "recruit"):
        return True
    text = " ".join(
        [
            active.objective if active is not None else "",
            goals.tactical_advice or "",
        ]
    )
    return bool(_WILD_BATTLE_INTENT_RE.search(text))


def is_choice_prompt(dialogue: str) -> bool:
    if not dialogue:
        return False
    low = dialogue.strip().lower()
    if low.startswith("what will ") and low.endswith("do?"):
        return False
    return bool(_CHOICE_RE.search(low))


@dataclass
class ChatLogEntry:
    id: int
    ts: float
    role: str
    summary: str
    detail: str = ""
    latency_ms: int = 0
    tokens_per_sec: float = 0.0
    model: str = ""
    prompt_tokens: int = 0
    num_ctx: int = 0
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "role": self.role,
            "summary": self.summary,
            "detail": self.detail,
            "latency_ms": self.latency_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "num_ctx": self.num_ctx,
            "truncated": self.truncated,
        }


LIVE_MODES: Tuple[str, ...] = (
    "BOOT_MENU", "FORCED_SWITCH", "OPTIONAL_SWITCH", "BATTLE_TEXT", "BATTLE_MENU",
    "BATTLE_BAG", "BATTLE_OTHER", "DIALOGUE", "OVERWORLD",
)


class AgentEngineV3:
    """From-scratch V3 autonomous LeafGreen controller."""

    def __init__(
        self,
        bus: EmulatorBus,
        config: V3Config,
        rom_ref: Optional[RomSpeciesRef] = None,
        router: Optional[CognitiveRouterV3] = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.rom_ref = rom_ref or RomSpeciesRef(
            rom_path=config.rom_path,
            map_groups_path=config.map_groups_path,
        )
        self.decoder = FairPlayRAMDecoder(bus, self.rom_ref, self.rom_ref.symbols, config)
        self.driver = FrameDriver(bus, self.decoder, config)
        self.atlas = SemanticAtlas(save_path=config.atlas_path)
        self.memory = MemoryV3(save_path=config.memory_path)
        self.goals = GoalStack(save_path=config.state_dir / "goal_stack.json")
        self.roster = RosterPlan.load(config.state_dir / "roster_plan.json")
        self.dag = KantoDAG()  # UI telemetry only — NEVER fed to LLM prompts!
        self.advisor = FairPlayBattleAdvisor(self.rom_ref)
        self.diff_watcher = BattleDiffWatcher()
        self.cycle = CycleEngine()
        self.executor = ActionExecutorV3(self.driver, self.atlas)
        self.router = router or CognitiveRouterV3(OllamaClientV3(config), config)

        self._lock = threading.RLock()
        self.paused: bool = False
        self.single_step_requested: bool = False
        self.step_count: int = 0
        self.force_replan: bool = False  # V8: do not burn a 30-90 s planner call at startup if a goal+advice already exist
        self.battle_plan: Optional[BattlePlan] = None
        self._active_trainer_intel: Optional[TrainerIntel] = None
        self._active_battle_id: str = ""
        self._battle_intro_future: Optional[Future] = None
        self._strategist_overlap_future: Optional[Future] = None
        self._last_battle_action_was_attack: bool = False
        self._prev_in_battle: bool = False
        self._prev_map_id: str = ""
        self._seen_map_ids: set[str] = set(self.atlas.maps.keys())
        self._prev_badges_count: int = 0
        self._prev_party_count: int = 0
        self._prev_team_sig: Optional[Tuple[Any, ...]] = None
        self.long_term_goals: List[Dict[str, Any]] = []
        self.long_term_focus: str = ""
        # V9 supervisor/worker: the Supervisor issues ONE short order; the Executor reports back.
        self.current_order: str = ""
        self.order_status: str = ""  # "" | new | requested | working | done | blocked
        self.order_report: str = ""
        self._last_order_step: int = 0
        self._order_reports: Deque[str] = deque(maxlen=8)
        self._consecutive_tool_failures: int = 0
        self._last_autosave_step: int = 0
        self._last_autosave_sig: str = ""
        self._recent_actions: Deque[str] = deque(maxlen=12)
        self._last_state: Optional[GameStateV2] = None
        # V8 loop-control state: deterministic progress ledger + recovery cooldown
        self._last_progress_step: int = 0
        self._last_recovery_step: int = -999
        self._stuck_soft_used: int = -1
        self._stuck_hard_used: int = -1
        self._auto_heal_failed_at: Dict[str, int] = {}
        self._auto_lead_failed_at: Dict[str, int] = {}
        self._party_level_gap_train: int = 3
        # V15 structural override visibility + bounded leases (Hugo review).
        self._code_overrides: Deque[Dict[str, Any]] = deque(maxlen=20)
        self._heal_trip_start_step: int = -1
        self._heal_trip_blocked_until: int = -1
        self._heal_override_report_step: int = -999
        self._last_lead_rotate_step: int = -999
        self._battle_run_attempts: int = 0
        self._battle_switch_count: int = 0
        self._battle_heal_fail_count: int = 0
        self._came_from_map: str = ""
        self._pending_came_from: str = ""
        self._recovery_failures: int = 0
        self._planner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-planner")
        self._last_strategist_request_step: int = -999
        # V10 continuous Supervisor/Executor split:
        # - order_id is a generation counter incremented on every order replace/clear. A
        #   supervisor result reasoned about an older order_id may update plan/notes but its
        #   order fields are discarded (no lost-update race against the Executor's boundary).
        # - the Supervisor runs in ONE background thread that always sees the latest published
        #   observation; triggers coalesce into _strategist_pending_trigger.
        # - code-side predicates (zero-delta stall, lease, cooldown, min dwell) decide when a
        #   replacement is allowed, instead of trusting an LLM claim of progress.
        self.order_id: int = 0
        self._order_actions: Deque[str] = deque(maxlen=6)
        self._order_zero_delta_steps: int = 0
        self._order_last_progress_step: int = 0
        self._order_stall_notified: bool = False
        self._order_lease_notified: bool = False
        self._order_rejections: Deque[str] = deque(maxlen=4)
        self._order_attempts: Deque[Dict[str, Any]] = deque(maxlen=80)
        self._order_attempts_path: Path = self.config.state_dir / "order_attempts.json"
        self._load_order_attempts()
        self._strategist_thread: Optional[threading.Thread] = None
        self._strategist_stop = threading.Event()
        self._strategist_cond = threading.Condition(self._lock)
        self._strategist_latest_payload: Optional[Dict[str, Any]] = None
        self._strategist_publish_step: int = -1
        self._strategist_pending_trigger: str = ""
        self._strategist_last_done_ts: float = 0.0
        self._order_keep_rejects: int = 0
        # V10 single-writer boundary commit (Hugo review): the background Supervisor thread only
        # runs inference and stages a proposal here. The main loop commits it at a step boundary
        # (top of step_once / inside _wait_for_new_order) so an order can never swap mid-action.
        self._pending_supervisor_result: Optional[Dict[str, Any]] = None
        # V14: one fresh live snapshot/mode per step (same truth for Supervisor + Executor),
        # code-level stuck/desync alerts, and on-suspicion/periodic Supervisor screenshots.
        self._latest_snapshot: Optional[Dict[str, Any]] = None
        self._last_live_mode: str = ""
        self._last_screen_sig: Optional[Tuple[Any, ...]] = None
        self._screen_stuck_steps: int = 0
        self._frame_stalled_steps: int = 0
        self._stuck_alert_sig: Optional[Tuple[Any, ...]] = None
        self._loop_alerts: Deque[Dict[str, Any]] = deque(maxlen=12)
        self._pending_screenshot: Optional[Dict[str, Any]] = None
        self._screenshot_requested: bool = False
        self._screenshot_seq: int = 0
        self._last_vision_report: Optional[Dict[str, Any]] = None
        self._vision_disagree_streak: int = 0
        self._last_screen_hash: str = ""
        self._last_frame_counter: int = -1
        self._last_durable_snapshot: Optional[Tuple[Any, ...]] = None
        self._chat_log: Deque[ChatLogEntry] = deque(maxlen=200)
        self._chat_seq: int = int(time.time() * 1000)
        self._history_path: Path = self.config.state_dir / "history.jsonl"
        self._history_log: Deque[Dict[str, Any]] = deque(maxlen=600)
        self._recent_step_logs: Deque[Dict[str, Any]] = deque(maxlen=200)
        self._recent_errors: Deque[str] = deque(maxlen=50)
        self._on_chat_callback: Optional[Any] = None
        self._load_history()

    @property
    def _stall_count(self) -> int:
        return self.cycle.stall_count

    @_stall_count.setter
    def _stall_count(self, value: int) -> None:
        self.cycle.stall_count = int(value)

    def _load_history(self) -> None:
        if not self._history_path.exists():
            return
        try:
            lines = self._history_path.read_text(encoding="utf-8", errors="replace").splitlines()[-600:]
            for ln in lines:
                if ln.strip():
                    row = json.loads(ln)
                    if isinstance(row, dict):
                        self._history_log.append(row)
        except Exception:
            pass

    def get_history(self, limit: int = 400) -> List[Dict[str, Any]]:
        with self._lock:
            n = max(1, min(600, int(limit)))
            return list(self._history_log)[-n:]

    def close(self) -> None:
        self._strategist_stop.set()
        try:
            with self._strategist_cond:
                self._strategist_cond.notify_all()
        except Exception:
            pass
        thr = self._strategist_thread
        if thr is not None and thr.is_alive():
            try:
                thr.join(timeout=3.0)
            except Exception:
                pass
        try:
            self._planner_pool.shutdown(wait=False)
        except Exception:
            pass
        self.executor.close()
        self.driver.close()
        self.persist_all()

    def persist_all(self) -> None:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        self.atlas.save()
        self.memory.save()
        self.goals.save()
        self.roster.save(self.config.state_dir / "roster_plan.json")
        self._save_order_attempts()

    def log_chat(
        self,
        role: str,
        summary: str,
        detail: str = "",
        ms: int = 0,
        tps: float = 0.0,
        model: str = "",
        prompt_tokens: int = 0,
        num_ctx: int = 0,
        truncated: bool = False,
    ) -> None:
        with self._lock:
            self._chat_seq += 1
            entry = ChatLogEntry(
                id=self._chat_seq,
                ts=time.time(),
                role=role,
                summary=summary[:400],
                detail=detail[:4000],
                latency_ms=ms,
                tokens_per_sec=tps,
                model=model,
                prompt_tokens=prompt_tokens,
                num_ctx=num_ctx or self.config.ollama_num_ctx,
                truncated=truncated,
            )
            self._chat_log.append(entry)
            cur_map = self._last_state.map_name if self._last_state else ""
            hist_row = {
                "id": entry.id,
                "ts": entry.ts,
                "step": self.step_count,
                "map": cur_map,
                "role": entry.role,
                "summary": entry.summary,
                "detail": entry.detail,
                "model": entry.model,
                "latency_ms": entry.latency_ms,
                "tokens_per_sec": entry.tokens_per_sec,
                "prompt_tokens": entry.prompt_tokens,
                "num_ctx": entry.num_ctx,
                "truncated": entry.truncated,
            }
            self._history_log.append(hist_row)
            if role == "error":
                self._recent_errors.append(f"[{time.strftime('%H:%M:%S')}] [ERR] {summary[:200]}")
            cb = self._on_chat_callback
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            if self._history_path.exists() and self._history_path.stat().st_size >= 5_000_000:
                os.replace(self._history_path, self._history_path.with_name("history.1.jsonl"))
            with self._history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(hist_row, ensure_ascii=False) + "\n")
        except OSError:
            pass
        if cb is not None:
            try:
                cb(entry)
            except Exception:
                pass

    def _capture_frame_bytes(self) -> Optional[bytes]:
        fn = getattr(self.bus, "copy_frame_bytes", None)
        if not callable(fn):
            return None
        try:
            raw = fn()
            if isinstance(raw, (bytes, bytearray)) and len(raw) == GBA_W * GBA_H * 4:
                return bytes(raw)
        except Exception:
            pass
        return None

    @staticmethod
    def _visual_changed_pixels(pre: Optional[bytes], post: Optional[bytes]) -> int:
        if not pre or not post or len(pre) != len(post) or pre == post:
            return 0
        try:
            from PIL import Image, ImageChops

            im1 = Image.frombytes("RGBA", (GBA_W, GBA_H), pre).convert("L")
            im2 = Image.frombytes("RGBA", (GBA_W, GBA_H), post).convert("L")
            return sum(ImageChops.difference(im1, im2).histogram()[8:])
        except Exception:
            return 0

    def _owned_species_set(self, state: GameStateV2) -> List[str]:
        s = {p.species for p in state.party if p.species}
        for mons in state.pc_boxes.values():
            for bm in mons:
                if bm.species:
                    s.add(bm.species)
        return sorted(s)

    # ------------------------------------------------------------------
    # V10 order telemetry, attempt log, code predicates and the continuous
    # background Supervisor thread.
    # ------------------------------------------------------------------

    def _load_order_attempts(self) -> None:
        try:
            p = self._order_attempts_path
            if not p.exists():
                return
            rows = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for r in rows[-80:]:
                    if isinstance(r, dict):
                        self._order_attempts.append(r)
        except Exception:
            pass

    def _save_order_attempts(self) -> None:
        try:
            self._order_attempts_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._order_attempts_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(self._order_attempts)[-80:], ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._order_attempts_path)
        except Exception:
            pass

    @staticmethod
    def _order_kind_target(order_text: str) -> Tuple[str, str]:
        txt = re.sub(r"\s+", " ", str(order_text or "").strip().lower())
        parts = txt.split(" ")
        if not parts or not parts[0]:
            return ("free", "")
        kind = re.sub(r"[^a-z0-9_]", "", parts[0]) or "free"
        target = ""
        for tok in parts[1:]:
            tok = re.sub(r"[^a-z0-9_=.:-]", "", tok)
            if tok:
                target = tok
                break
        return (kind, target)

    @staticmethod
    def _order_key(order_text: str) -> str:
        kind, target = AgentEngineV3._order_kind_target(order_text)
        return f"{kind}:{target}" if target else kind

    @staticmethod
    def _state_sig(state: Optional[GameStateV2]) -> str:
        """Checkable-fact signature: changes when a failed order deserves a retry."""
        if state is None:
            return ""
        try:
            parts: List[Any] = [
                state.map_group, state.map_num, state.map_name,
                state.progression.money, tuple(state.progression.badges),
                bool(state.progression.has_pokedex),
                [(p.species_id, p.level, tuple(p.moves)) for p in state.party],
                [(b.item_id, b.qty) for b in state.bag.poke_balls],
                [(b.item_id, b.qty) for b in state.bag.key_items],
                sorted(state.pc_boxes.keys()),
                sorted(s for s in state.progression.flags_raw[:32] if s),
            ]
            raw = json.dumps(parts, default=str, sort_keys=True)
            return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        except Exception:
            return ""

    def _record_order_attempt(
        self,
        status: str,
        report: str,
        state: Optional[GameStateV2] = None,
        order_text: Optional[str] = None,
        order_id: Optional[int] = None,
    ) -> None:
        order = str(order_text if order_text is not None else self.current_order or "")
        if not order:
            return
        kind, target = self._order_kind_target(order)
        map_name = state.map_name if state is not None else (self._last_state.map_name if self._last_state else "")
        age = max(0, self.step_count - self._last_order_step) if order_text is None else 0
        row = {
            "ts": round(time.time(), 3),
            "step": self.step_count,
            "map": map_name,
            "key": self._order_key(order),
            "kind": kind,
            "target": target,
            "order": order[:90],
            "order_id": self.order_id if order_id is None else int(order_id),
            "status": str(status or "").strip().lower() or "done",
            "steps": int(age),
            "report": str(report or "")[:140],
            "state_sig": self._state_sig(state if state is not None else self._last_state),
        }
        self._order_attempts.append(row)
        self._save_order_attempts()

    def _order_cooldown_active(self, order_text: str, map_name: str, state: Optional[GameStateV2]) -> str:
        """Hugo's key contract: block reissuing a failed (map_id, kind, target) key while
        no new checkable fact appeared and the cooldown window is open. Returns reason."""
        if not order_text:
            return ""
        key = self._order_key(order_text)
        sig = self._state_sig(state if state is not None else self._last_state)
        cooldown = max(1, int(getattr(self.config, "order_cooldown_steps", 30)))
        for r in reversed(list(self._order_attempts)):
            if r.get("map") != map_name or r.get("key") != key:
                continue
            if str(r.get("status") or "") not in ("blocked", "stalled"):
                continue
            age = self.step_count - int(r.get("step") or 0)
            if age >= cooldown:
                return ""
            if sig and str(r.get("state_sig") or "") != sig:
                return ""  # a checkable new fact appeared -> retry allowed
            return (
                f"rejected '{order_text[:50]}': key {key} already {r.get('status')} on {map_name} "
                f"at step {r.get('step')} with no new facts; pick a different target or map"
            )
        return ""

    def _order_target_missing(self, order_text: str, registry: ActionRegistry) -> str:
        """Code predicate: return a reason when the order names a tool+option that is not
        legal on this screen, else ''. Only single-option tools are checked; multi-param tools
        (shop_buy, teach_tm_hm) and free-text orders fall through to the Executor."""
        parts = re.sub(r"\s+", " ", str(order_text or "").strip()).split(" ")
        if len(parts) < 2:
            return ""
        tool = parts[0].strip("`'\"").lower()
        spec = registry.specs.get(tool)
        if spec is None:
            if tool in self._DETERMINISTIC_ORDER_TOOLS:
                return f"tool '{tool}' is not available here"
            return ""
        props = spec.json_schema.get("properties", {})
        req = [r for r in spec.json_schema.get("required", []) if r != "tool"]
        if len(req) != 1:
            return ""
        fld = req[0]
        enum = props.get(fld, {}).get("enum")
        if not isinstance(enum, list) or not enum:
            return ""
        tok = parts[1].strip("`'\"").rstrip(".,;")
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k.strip().lower() != fld.lower():
                return ""
            tok = v
        vals = {str(x).lower() for x in enum}
        if tok.lower() not in vals:
            return f"{tool} {fld} '{tok}' is not available here"
        return ""

    _DETERMINISTIC_ORDER_TOOLS = frozenset({
        "enter_door", "cross_border", "navigate_to_map", "explore_frontier",
        "hunt_wild_pokemon", "read_sign", "interact_poi", "open_shop",
    })

    @staticmethod
    def _norm_item_name(name: str) -> str:
        s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    def _resolve_item_id_by_name(self, name: str) -> Optional[int]:
        idx = getattr(self, "_rom_item_name_idx", None)
        if idx is None:
            idx = {}
            for iid, info in (getattr(self.rom_ref, "items", {}) or {}).items():
                key = self._norm_item_name(getattr(info, "name", ""))
                if key and key not in idx:
                    idx[key] = int(iid)
            self._rom_item_name_idx = idx
        return idx.get(self._norm_item_name(name))

    def _shop_catalog(self, map_name: str, state: Optional[GameStateV2] = None) -> List[Dict[str, Any]]:
        """V13: authoritative stock list with item_id + name + price for a shop map.
        Live BUY_MENU sShopData wins; otherwise the persisted catalog is resolved against the
        ROM item table (so old name-only saves still yield real item_ids)."""
        recs: List[Dict[str, Any]] = []
        if state is not None and state.ui_screen == "BUY_MENU" and getattr(state, "shop_items", None):
            for iid, nm in state.shop_items:
                info = self.rom_ref.items.get(iid)
                recs.append({
                    "item_id": int(iid),
                    "name": getattr(info, "name", nm) if info is not None else str(nm),
                    "price": int(getattr(info, "price", 0) or 0) if info is not None else 0,
                })
            return recs
        raw = self.memory.known_shops.get(map_name) or []
        for e in raw:
            if not isinstance(e, dict):
                continue
            nm = str(e.get("name") or "")
            iid = e.get("id", e.get("item_id"))
            if iid is None:
                iid = self._resolve_item_id_by_name(nm)
            info = self.rom_ref.items.get(iid) if iid is not None else None
            recs.append({
                "item_id": int(iid) if iid is not None else None,
                "name": getattr(info, "name", nm) if info is not None else nm,
                "price": int(getattr(info, "price", 0) or 0) if info is not None else int(e.get("price") or 0),
            })
        return recs

    def _known_shops_payload(self, state: GameStateV2) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for m in self.memory.known_shops:
            cat = self._shop_catalog(m, state if state.map_name == m else None)
            out[m] = [
                {"item_id": c["item_id"], "name": c["name"], "price": c["price"]}
                for c in cat if c.get("item_id") is not None
            ]
        return out

    def _current_shop_payload(self, state: GameStateV2) -> Optional[Dict[str, Any]]:
        if not state.in_game:
            return None
        mn = state.map_name
        low = str(mn or "").lower()
        if not (
            state.ui_screen == "BUY_MENU"
            or mn in self.memory.known_shops
            or any(k in low for k in ("mart", "shop", "store", "dept"))
        ):
            return None
        cat = self._shop_catalog(mn, state)
        money = int(state.progression.money)
        stock = []
        for c in cat:
            if c.get("item_id") is None:
                continue
            price = int(c.get("price") or 0)
            stock.append({
                "item_id": int(c["item_id"]),
                "name": c["name"],
                "price": price,
                "affordable": bool(price > 0 and price <= money),
            })
        out: Dict[str, Any] = {
            "map": mn,
            "open": state.ui_screen == "BUY_MENU",
            "money": money,
            "stock": stock,
            "affordable_item_ids": [s["item_id"] for s in stock if s["affordable"]],
        }
        if not stock:
            out["note"] = "Stock unknown — order open_shop to open the BUY_MENU and reveal live stock."
        return out

    # ------------------------------------------------------------------
    # V14 live snapshot / mode FSM / desync + screenshot plumbing
    # ------------------------------------------------------------------

    def _frame_counter(self) -> int:
        try:
            st = getattr(self.bus, "status", None)
            if callable(st):
                return int(st()[0])
        except Exception:
            pass
        return int(getattr(self.bus, "frame", -1) or -1)

    def _screen_hash(self) -> str:
        raw = self._capture_frame_bytes()
        if not raw:
            return ""
        return hashlib.sha1(raw).hexdigest()[:16]

    def _live_mode(self, state: GameStateV2) -> str:
        """Code-computed FSM mode from raw RAM predicates. LLMs never decide this."""
        if not state.in_game:
            return "BOOT_MENU"
        if state.in_battle:
            b = state.battle
            active_slots = set(int(s) for s in (getattr(b, "active_own_slots", []) or [])) if b is not None else set()
            if active_slots:
                active_alive = any(p.hp > 0 for p in state.party if p.slot in active_slots)
            else:
                active_alive = bool(state.party and state.party[0].hp > 0)
            if state.ui_screen == "PARTY_MENU":
                return "FORCED_SWITCH" if not active_alive else "OPTIONAL_SWITCH"
            if state.ui_screen == "BATTLE_TEXT":
                return "BATTLE_TEXT"
            if state.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET"):
                return "BATTLE_MENU"
            if state.ui_screen == "BAG_MENU":
                return "BATTLE_BAG"
            return "BATTLE_OTHER"
        if state.field_locked or state.ui_screen == "BATTLE_TEXT":
            return "DIALOGUE"
        if state.ui_screen == "OVERWORLD":
            return "OVERWORLD"
        return f"UI_{state.ui_screen}"

    def _battle_live_info(self, state: GameStateV2, mode: str) -> Dict[str, Any]:
        b = state.battle
        active_slots = []
        if b is not None:
            try:
                active_slots = [int(s) for s in (b.active_own_slots or [])]
            except Exception:
                active_slots = []
        party_live = []
        for p in state.party:
            party_live.append({
                "slot": p.slot,
                "species": p.species,
                "nickname": p.nickname,
                "level": p.level,
                "hp": p.hp,
                "max_hp": p.max_hp,
                "hp_pct": getattr(p, "hp_pct", 0),
                "status": getattr(p, "status_code", ""),
                "fainted": p.hp <= 0,
                "is_egg": bool(getattr(p, "is_egg", False)),
                "active": p.slot in active_slots if active_slots else p.slot == 1,
            })
        info: Dict[str, Any] = {
            "in_battle": bool(state.in_battle),
            "live_mode": mode,
            "ui_screen": state.ui_screen,
            "forced_switch": mode == "FORCED_SWITCH",
            "optional_switch": mode == "OPTIONAL_SWITCH",
            "active_slots": active_slots,
            "fainted_slots": [p["slot"] for p in party_live if p["fainted"] and not p["is_egg"]],
            "party": party_live,
        }
        if b is not None:
            info["battle_type"] = str(getattr(b, "battle_type", "") or "")
            try:
                info["enemies"] = [
                    {"species": e.species, "level": e.level, "hp_pct": e.hp_pct, "status": e.status_code}
                    for e in (b.visible_enemies or [])
                ]
            except Exception:
                info["enemies"] = []
        if mode == "FORCED_SWITCH":
            info["summary"] = (
                "FORCED SWITCH: the active Pokemon fainted and the game is waiting on the party "
                "menu to choose a healthy replacement. The code picks the highest-level healthy "
                "bench Pokemon automatically; this is not an overworld Executor task."
            )
        elif mode.startswith("BATTLE") or mode == "OPTIONAL_SWITCH":
            info["summary"] = f"Battle in progress ({mode}); tactician/code controls the fight."
        else:
            info["summary"] = f"No battle ({mode})."
        return info

    def _live_snapshot(self, state: GameStateV2, pois: Optional[SemanticPOISet] = None) -> Dict[str, Any]:
        """V14: ONE fresh snapshot object per step for every consumer (Hugo review)."""
        mode = self._live_mode(state)
        fc = self._frame_counter()
        sh = self._screen_hash()
        self._last_frame_counter = fc
        self._last_screen_hash = sh
        snap: Dict[str, Any] = {
            "version": {"step": self.step_count, "frame": fc, "screen_hash": sh},
            "live_mode": mode,
            "in_game": bool(state.in_game),
            "in_battle": bool(state.in_battle),
            "ui_screen": state.ui_screen,
            "map": state.map_name,
            "pos": [state.x, state.y],
            "field_locked": bool(state.field_locked),
            "dialogue": state.dialogue[:160],
            "battle": self._battle_live_info(state, mode),
            "party_live": [
                {"slot": p.slot, "species": p.species, "level": p.level, "hp": p.hp, "max_hp": p.max_hp,
                 "hp_pct": getattr(p, "hp_pct", 0), "status": getattr(p, "status_code", ""),
                 "fainted": p.hp <= 0}
                for p in state.party
            ],
            "money": int(state.progression.money),
        }
        self._latest_snapshot = snap
        return snap

    def _screen_sig(self, state: GameStateV2) -> Tuple[Any, ...]:
        b = state.battle
        bsig = None
        if b is not None:
            try:
                bsig = (
                    str(getattr(b, "battle_type", "")),
                    tuple(int(s) for s in (b.active_own_slots or [])),
                    tuple((e.species, e.level, e.hp_pct, e.status_code) for e in (b.visible_enemies or [])),
                )
            except Exception:
                bsig = None
        return (
            state.ui_screen, state.map_name, state.x, state.y,
            state.dialogue[:80], bool(state.field_locked),
            tuple((p.slot, p.species, p.level, p.hp, getattr(p, "status_code", "")) for p in state.party),
            bsig,
        )

    def _add_engine_alert(self, kind: str, detail: str) -> None:
        mode = self._last_live_mode or ""
        row = {"step": self.step_count, "kind": kind, "detail": detail[:200], "mode": mode}
        if not self._loop_alerts or (self._loop_alerts[-1].get("kind") != kind or self._loop_alerts[-1].get("detail") != row["detail"]):
            self._loop_alerts.append(row)
            self.log_chat("recovery", f"Engine alert [{kind}]: {detail[:160]}", detail=detail[:500])
        self._notify_strategist("desync")
        if self._pending_screenshot is None:
            self._capture_screenshot_for_supervisor(f"alert:{kind}", state=self._last_state)

    def _update_screen_progress(self, state: GameStateV2, action_applied: bool = True) -> int:
        sig = self._screen_sig(state)
        if action_applied and self._last_screen_sig is not None and sig == self._last_screen_sig:
            self._screen_stuck_steps += 1
        else:
            self._screen_stuck_steps = 0
        self._last_screen_sig = sig
        threshold = max(1, int(getattr(self.config, "battle_stuck_steps", 3)))
        if self._screen_stuck_steps >= threshold and self._stuck_alert_sig != sig:
            self._stuck_alert_sig = sig
            self._last_live_mode = self._live_mode(state)
            self._add_engine_alert(
                "stuck_screen",
                f"screen unchanged for {self._screen_stuck_steps} steps at {state.ui_screen} "
                f"(mode={self._last_live_mode}, map={state.map_name}); possible loop/desync",
            )
        # Hugo review: watchdog the emulator frame counter itself. Input dropped + frame frozen
        # must be flagged as an emulator problem, not blamed on the planner or stalled order.
        try:
            fc_now = int(self._frame_counter())
            if action_applied and fc_now > 0 and int(self._last_frame_counter) > 0 and fc_now == int(self._last_frame_counter):
                self._frame_stalled_steps += 1
            else:
                self._frame_stalled_steps = 0
            if self._frame_stalled_steps >= threshold and (not self._loop_alerts or self._loop_alerts[-1].get("kind") != "emulator_frame_stalled"):
                self._add_engine_alert(
                    "emulator_frame_stalled",
                    f"emulator frame_counter did not advance for {self._frame_stalled_steps} applied actions (frame={fc_now}); emulator may be paused/frozen",
                )
        except Exception:
            pass
        return self._screen_stuck_steps

    def _pick_forced_switch(self, state: GameStateV2) -> Optional[Any]:
        b = state.battle
        active_slots = set()
        if b is not None:
            try:
                active_slots = set(int(s) for s in (b.active_own_slots or []))
            except Exception:
                active_slots = set()
        alive = [p for p in state.party if p.hp > 0 and not getattr(p, "is_egg", False) and p.slot not in active_slots]
        if not alive:
            alive = [p for p in state.party if p.hp > 0 and not getattr(p, "is_egg", False)]
        if not alive:
            return None
        # Deterministic code policy: prefer a Pokemon that can actually deal damage
        # (damaging move PP left) over a status-only high-level mon, then level/HP.
        # Otherwise a status-only lead keeps being sent back in to spams Tail Whip.
        def _key(p: Any) -> Tuple[int, int, int, int]:
            known, damaging = self._mon_move_profile(p)
            can_damage = 0 if (known and not damaging) else 1
            return (can_damage, p.level, p.hp, -p.slot)

        return max(alive, key=_key)

    def _active_party_mon(self, state: GameStateV2) -> Optional[Any]:
        if not state.party:
            return None
        slot = 1
        b = state.battle
        if b is not None and getattr(b, "active_own_slots", None):
            try:
                slot = int(b.active_own_slots[0])
            except Exception:
                slot = 1
        if 1 <= slot <= len(state.party):
            return state.party[slot - 1]
        return None

    def _mon_move_profile(self, mon: Any) -> Tuple[bool, bool]:
        """Return (has_known_moves, has_damaging_move_with_pp)."""
        known = False
        damaging = False
        move_ids = list(getattr(mon, "move_ids", []) or [])
        pp = list(getattr(mon, "pp", []) or [])
        for idx, mid in enumerate(move_ids):
            if int(mid or 0) <= 0:
                continue
            if idx < len(pp) and int(pp[idx] or 0) <= 0:
                continue
            mv = self.rom_ref.move_info(int(mid))
            if mv is None:
                continue
            known = True
            if not bool(getattr(mv, "is_status", False)):
                damaging = True
        return known, damaging

    def _mon_damaging_pp(self, mon: Any) -> int:
        """Total remaining PP across damaging moves (0 = can only use status moves)."""
        total = 0
        move_ids = list(getattr(mon, "move_ids", []) or [])
        pp = list(getattr(mon, "pp", []) or [])
        for idx, mid in enumerate(move_ids):
            if int(mid or 0) <= 0 or idx >= len(pp):
                continue
            mv = self.rom_ref.move_info(int(mid))
            if mv is not None and not bool(getattr(mv, "is_status", False)):
                total += max(0, int(pp[idx] or 0))
        return total

    def _mon_damaging_pp_max(self, mon: Any) -> int:
        total = 0
        move_ids = list(getattr(mon, "move_ids", []) or [])
        max_pp = list(getattr(mon, "max_pp", []) or [])
        for idx, mid in enumerate(move_ids):
            if int(mid or 0) <= 0 or idx >= len(max_pp):
                continue
            mv = self.rom_ref.move_info(int(mid))
            if mv is not None and not bool(getattr(mv, "is_status", False)):
                total += max(0, int(max_pp[idx] or 0))
        return total

    def _mon_damaging_pp_low(self, mon: Any) -> bool:
        """Proactive PP warning: heal before the last damaging move hits 0 PP."""
        try:
            if not self._mon_has_known_damaging_move(mon):
                return False
            mx = self._mon_damaging_pp_max(mon)
            if mx <= 0:
                return False
            return self._mon_damaging_pp(mon) <= max(2, int(mx * 0.15))
        except Exception:
            return False

    def _mon_has_known_damaging_move(self, mon: Any) -> bool:
        for mid in list(getattr(mon, "move_ids", []) or []):
            if int(mid or 0) <= 0:
                continue
            mv = self.rom_ref.move_info(int(mid))
            if mv is not None and not bool(getattr(mv, "is_status", False)):
                return True
        return False

    def _party_heal_urgent(self, state: Optional[GameStateV2]) -> bool:
        """V15 structural healing trigger from live party facts, independent of any LLM goal.

        True when the party cannot safely continue adventuring: any fainted/egg-less mon,
        any healthy mon at <=35% HP or with a status condition, or a mon whose known
        damaging moves are all at 0 PP (the solo-carry PP exhaustion loop).
        """
        if state is None or not state.party:
            return False
        mons = [p for p in state.party if not getattr(p, "is_egg", False)]
        if not mons:
            return False
        healthy = [p for p in mons if p.hp > 0]
        if not healthy or len(healthy) < len(mons):
            return True
        if len(healthy) == 1 and len(mons) > 1:
            return True
        for p in healthy:
            try:
                if int(getattr(p, "hp_pct", 100)) <= 35:
                    return True
                if int(getattr(p, "status", 0)) != 0:
                    return True
                if self._mon_has_known_damaging_move(p) and (
                    self._mon_damaging_pp(p) <= 0 or self._mon_damaging_pp_low(p)
                ):
                    return True
            except Exception:
                continue
        return False

    def _party_healthy_count(self, state: GameStateV2) -> int:
        return sum(1 for p in state.party if not getattr(p, "is_egg", False) and p.hp > 0)

    def _training_needed(self, state: Optional[GameStateV2]) -> bool:
        """True when the lead is hogging EXP and healthy bench mons are underleveled."""
        if state is None or not state.party:
            return False
        mons = [p for p in state.party if not getattr(p, "is_egg", False) and p.hp > 0]
        if len(mons) < 2:
            return False
        lead = state.party[0] if state.party and state.party[0].hp > 0 and not state.party[0].is_egg else mons[0]
        weakest = min(mons, key=lambda p: (p.level, p.hp, p.slot))
        return (lead.slot != weakest.slot) and (lead.level - weakest.level >= int(self._party_level_gap_train))

    def _record_code_override(self, kind: str, reason: str, **extra: Any) -> None:
        """V15 (Hugo review): every code bypass of the planner is visible to the Supervisor."""
        row: Dict[str, Any] = {
            "step": self.step_count, "kind": kind, "reason": str(reason)[:200],
            "mode": self._last_live_mode or "",
        }
        if self.current_order:
            row["order"] = self.current_order[:80]
        row.update({k: v for k, v in extra.items() if v is not None})
        self._code_overrides.append(row)

    def _find_nearest_heal_map(self, state: GameStateV2, exclude: Optional[set] = None) -> str:
        """Nearest known healing location reachable from the current map via the atlas."""
        if any(k in state.map_name.lower() for k in HEAL_LOC_KEYWORDS) and not exclude:
            return state.map_name
        ex = {str(x).strip().lower() for x in (exclude or set())}
        best: Optional[Tuple[int, str]] = None
        try:
            can_surf = bool(
                state.is_surfing
                or ("Soul" in state.progression.badges and any(m.strip().lower() == "surf" for p in state.party for m in p.moves))
            )
        except Exception:
            can_surf = False
        for mid, ma in self.atlas.maps.items():
            mlow = (ma.map_name or "").lower()
            if not any(k in mlow for k in HEAL_LOC_KEYWORDS):
                continue
            if mlow in ex or mid.lower() in ex:
                continue
            try:
                route = self.atlas.find_route_to_map(
                    state.map_group, state.map_num, (state.x, state.y), mid,
                    can_surf=can_surf, can_fly=False,
                    unlocked_fly_towns=getattr(state.progression, "fly_towns_unlocked", []),
                )
            except Exception:
                route = None
            if route is None:
                continue
            hops = len(route) + (0 if "pokemoncenter" in mlow else 50)
            if best is None or hops < best[0]:
                best = (hops, ma.map_name)
        return best[1] if best else ""

    def _ensure_heal_goal(self, state: GameStateV2, heal_map: str = "") -> None:
        active = self.goals.active
        if active is not None and active.kind == "heal" and (not heal_map or active.target_map == heal_map):
            return
        self.goals.set_level(
            GoalItem(
                level="L1_PREP",
                kind="heal",
                objective=f"Restore party HP/PP at {heal_map or 'nearest Pokemon Center'}.",
                target_map=heal_map or "",
                completion_condition="party_healthy",
                created_step=self.step_count,
                ttl_steps=180,
            )
        )
        self.goals.tactical_advice = ""
        self.goals.last_analysis = ""
        self.force_replan = True
        self.log_chat("goals", f"Auto-Heal Guard pushed L1_PREP (heal -> {heal_map or 'nearest center'}).")

    def _pick_bench_with_damaging(self, state: GameStateV2) -> Optional[Any]:
        b = state.battle
        active_slots = set()
        if b is not None:
            try:
                active_slots = set(int(s) for s in (b.active_own_slots or []))
            except Exception:
                active_slots = set()
        cands = []
        for p in state.party:
            if p.slot in active_slots or p.hp <= 0 or getattr(p, "is_egg", False):
                continue
            known, damaging = self._mon_move_profile(p)
            if known and damaging:
                cands.append(p)
        if not cands:
            return None
        return max(cands, key=lambda p: (p.level, p.hp, -p.slot))

    def _code_action_for_mode(self, state: GameStateV2, registry: ActionRegistry, mode: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Deterministic safe code action for EVERY live_mode (Hugo review: modal table).
        This is the last-resort handler when the LLM path is unavailable/looping: every mode
        has at least one legal action, verified by tests/test_v14_battle_truth.py."""
        mode = mode or self._live_mode(state)
        specs = registry.specs

        def first_legal(cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            for c in cands:
                ok, _why = registry.validate(c)
                if ok:
                    return c
            return None

        press_a = {"tool": "press", "button": "A"}
        press_b = {"tool": "press", "button": "B"}
        if mode == "FORCED_SWITCH":
            tgt = self._pick_forced_switch(state)
            cands: List[Dict[str, Any]] = []
            if tgt is not None:
                cands.append({"tool": "battle_switch", "slot": tgt.slot})
            cands += [press_a, press_b]
            return first_legal(cands)
        if mode == "OPTIONAL_SWITCH":
            return first_legal([{"tool": "cancel_switch"}, press_b, press_a])
        if mode == "BATTLE_TEXT":
            return first_legal([press_a, press_b])
        if mode == "BATTLE_BAG":
            return first_legal([press_b, press_a])
        if mode == "BATTLE_MENU":
            if state.ui_screen in ("BATTLE_MOVE", "BATTLE_TARGET"):
                return first_legal([press_b, press_a])
            cands = []
            spec = specs.get("battle_move")
            if spec is not None:
                enum = (spec.json_schema.get("properties", {}).get("slot", {}) or {}).get("enum") or []
                for s in enum[:1]:
                    cands.append({"tool": "battle_move", "slot": int(s)})
            cands += [{"tool": "battle_struggle"}, {"tool": "battle_run"}, press_a, press_b]
            return first_legal(cands)
        if mode == "BATTLE_OTHER":
            return first_legal([press_a, press_b])
        if mode == "DIALOGUE":
            return first_legal([press_a, press_b])
        if mode == "BOOT_MENU":
            cands = [press_a]
            if "press" in specs:
                cands.append({"tool": "press", "button": "START"})
            return first_legal(cands)
        if mode == "OVERWORLD":
            return first_legal([press_a, press_b])
        # Generic UI_* screens (shop/start/pc/other menus): back out first, then nudge.
        return first_legal([press_b, press_a])

    def _battle_unstick_action(self, state: GameStateV2, registry: ActionRegistry) -> Optional[Dict[str, Any]]:
        # A party menu that stays open while B is retried is a forced-switch menu misread
        # as optional (or a stuck switch prompt). Escalate to selecting a healthy bench mon.
        if state.ui_screen == "PARTY_MENU":
            tgt = self._pick_forced_switch(state)
            if tgt is not None:
                cand = {"tool": "battle_switch", "slot": int(tgt.slot)}
                if registry.validate(cand)[0]:
                    return cand
            cand = {"tool": "cancel_switch"}
            if registry.validate(cand)[0]:
                return cand
        return self._code_action_for_mode(state, registry)

    def _capture_screenshot_for_supervisor(self, reason: str, requested_by_supervisor: bool = False,
                                           state: Optional[GameStateV2] = None) -> bool:
        try:
            self._screenshot_seq += 1
            path = self.config.state_dir / f"supervisor_frame_{self._screenshot_seq}.png"
            ok = False
            shot = getattr(self.bus, "screenshot", None)
            if callable(shot):
                try:
                    ok = bool(shot(str(path))) and path.exists()
                except Exception:
                    ok = False
            if not ok:
                raw = self._capture_frame_bytes()
                if raw:
                    from PIL import Image  # local import: only on screenshot path
                    img = Image.frombytes("RGBA", (GBA_W, GBA_H), raw).convert("RGB")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    img.save(path)
                    ok = path.exists()
            if not ok:
                return False
            # Hugo review: a black frame is a legitimate state (reset/warp fade/battle transition).
            # Tag it and never fire a desync alert from it; the worker skips the vision call.
            frame_black = False
            try:
                from PIL import Image as _VisionImage
                _im = _VisionImage.open(path).convert("RGB")
                _ext = _im.getextrema()
                frame_black = all(int(hi) <= 2 for _lo, hi in _ext)
            except Exception:
                frame_black = path.stat().st_size < 400
            mode = self._live_mode(state) if state is not None else (self._last_live_mode or "")
            self._pending_screenshot = {
                "path": str(path),
                "reason": reason,
                "requested": bool(requested_by_supervisor),
                "step": self.step_count,
                "frame": self._frame_counter(),
                "screen_hash": self._screen_hash(),
                "frame_black": bool(frame_black),
                "mode": mode,
                "version": dict(self._latest_snapshot.get("version") or {}) if self._latest_snapshot else {},
            }
            # Keep only the last 4 supervisor screenshots.
            try:
                files = sorted(self.config.state_dir.glob("supervisor_frame_*.png"))
                for old in files[:-4]:
                    old.unlink(missing_ok=True)
            except Exception:
                pass
            return True
        except Exception:
            return False

    def _maybe_capture_supervisor_screenshot(self, state: GameStateV2) -> None:
        """Periodic, boundary, alert or Supervisor-requested screenshot capture."""
        mode = self._live_mode(state)
        prev_mode = self._last_live_mode
        if self._pending_screenshot is None:
            reason = ""
            requested = False
            if self._screenshot_requested:
                reason = "supervisor_request"
                requested = True
                self._screenshot_requested = False
            elif mode == "FORCED_SWITCH" and prev_mode != "FORCED_SWITCH":
                reason = "forced_switch_enter"
            else:
                every = max(0, int(getattr(self.config, "strategist_screenshot_every_steps", 30)))
                if every and self.step_count > 0 and self.step_count % every == 0:
                    reason = "periodic"
                elif self._loop_alerts and int(self._loop_alerts[-1].get("step") or -1) >= self.step_count - 1:
                    reason = "loop_alert"
            if reason:
                self._capture_screenshot_for_supervisor(reason, requested_by_supervisor=requested, state=state)
        self._last_live_mode = mode

    def _desync_flags(self, state: Optional[GameStateV2] = None) -> List[str]:
        flags: List[str] = []
        st = state or self._last_state
        if st is None:
            return flags
        mode = self._live_mode(st)
        if st.in_battle and self._last_vision_report:
            vr = self._last_vision_report.get("vision") or {}
            if isinstance(vr, dict) and vr.get("screen_type") in ("OVERWORLD", "SHOP", "DIALOGUE") and not vr.get("battle_visible") and not vr.get("agrees_with_claimed_state", True):
                flags.append(f"vision saw {vr.get('screen_type')} while RAM says in_battle ({mode})")
        if st.in_battle and st.battle is not None:
            try:
                active_slots = set(int(s) for s in (st.battle.active_own_slots or []))
                if active_slots and st.ui_screen == "PARTY_MENU" and not any(p.hp > 0 for p in st.party if p.slot in active_slots):
                    flags.append("forced_switch: active Pokemon fainted; party menu requires a replacement")
            except Exception:
                pass
        if self._screen_stuck_steps >= max(1, int(getattr(self.config, "battle_stuck_steps", 3))):
            flags.append(f"screen_stuck_steps={self._screen_stuck_steps}")
        return flags

    def _order_shop_problem(self, order_text: str, state: GameStateV2) -> str:
        """V12 code predicate: reject shop orders that cannot possibly succeed because the
        wallet is too small (or the item is not in this shop's stock). Prevents entering the
        BUY_MENU with no money, where only exit_shop is legal and the order loops until the
        recovery system wrongly declares the shop broken."""
        parts = re.sub(r"\s+", " ", str(order_text or "").strip()).split(" ")
        if not parts:
            return ""
        tool = parts[0].strip("`'\"").lower()
        money = int(getattr(state.progression, "money", 0))
        if tool == "open_shop":
            if money < 100:
                return (
                    f"not enough money to buy anything (${money}; Poke Ball $200, Potion $300). "
                    "Earn money in trainer battles first (wild battles give no money)."
                )
            return ""
        if tool != "shop_buy":
            return ""
        txt = " ".join(parts[1:])
        m_iid = re.search(r"\bitem_id\s*[=:]?\s*(\d+)", txt)
        m_qty = re.search(r"\bqty\s*[=:]?\s*(\d+)", txt)
        item_id = int(m_iid.group(1)) if m_iid else None
        qty = int(m_qty.group(1)) if m_qty else 1
        if item_id is None:
            # V13: accept an item name too (e.g. 'shop_buy Poke Ball qty=2') by resolving
            # against this shop's live/known stock instead of guessing numeric ids. Do this
            # BEFORE positional-number fallback so 'qty=2' is never mistaken for item_id=2.
            norm_txt = self._norm_item_name(txt)
            for c in self._shop_catalog(state.map_name, state):
                cname = self._norm_item_name(str(c.get("name") or ""))
                if cname and cname in norm_txt and c.get("item_id") is not None:
                    item_id = int(c["item_id"])
                    break
        if item_id is None:
            bare_nums = re.findall(r"\d+", " ".join(t for t in parts[1:] if "=" not in t and not re.search(r"[a-zA-Z]", t)))
            if bare_nums:
                item_id = int(bare_nums[0])
                if len(bare_nums) > 1 and not m_qty:
                    qty = int(bare_nums[1])
        if item_id is None or qty <= 0:
            return (
                "shop_buy needs an item_id from current_shop.stock "
                "(for example 'shop_buy item_id=4 qty=2'); do not guess item ids"
            )
        info = self.rom_ref.items.get(item_id)
        catalog = [c for c in self._shop_catalog(state.map_name, state) if c.get("item_id") is not None]
        avail_txt = ", ".join(f"item_id={c['item_id']} {c['name']} (${c['price']})" for c in catalog[:12])
        if info is None:
            return (
                f"unknown shop item_id {item_id}"
                + (f"; available here: {avail_txt}" if avail_txt else "; use an item_id from current_shop.stock")
            )
        price = int(getattr(info, "price", 0) or 0)
        if price <= 0:
            return f"{info.name} (item_id={item_id}) is not purchasable; it is not sold in shops. " + (
                f"Available here: {avail_txt}" if avail_txt else "Use an item_id from current_shop.stock."
            )
        if catalog:
            stock_ids = {int(c["item_id"]) for c in catalog}
            if item_id not in stock_ids:
                return (
                    f"{info.name} (item_id={item_id}) is not in {state.map_name} stock. "
                    f"Available here: {avail_txt}. Pick one of those item_ids."
                )
        if state.ui_screen == "BUY_MENU" and state.shop_items:
            stock_ids = {iid for iid, _nm in state.shop_items}
            if item_id not in stock_ids:
                return f"{info.name} is not in this shop's stock"
        if price > 0 and money < price * qty:
            return (
                f"cannot afford {info.name} x{qty} (${price * qty}); you have ${money}. "
                "Earn money in trainer battles first (wild battles give no money)."
            )
        return ""

    def _order_to_action(self, order_text: str, registry: ActionRegistry) -> Optional[Dict[str, Any]]:
        """Parse a short order like 'enter_door door_5_9' into the exact legal action.

        Deterministic order-following: for these spatial tools the Executor LLM was observed
        to ignore a valid order and pick navigate_to_map/another door instead. Parsing the
        immediate command directly means the worker can only act on that one command.
        """
        toks = re.sub(r"\s+", " ", str(order_text or "").strip()).split(" ")
        if not toks or not toks[0]:
            return None
        tool = toks[0].strip("`'\"").lower()
        if tool == "shop_buy":
            # V13 deterministic shop purchase when the live BUY_MENU exposes shop_buy.
            spec = registry.specs.get("shop_buy")
            if spec is None:
                return None
            txt = " ".join(toks[1:])
            m_iid = re.search(r"\bitem_id\s*[=:]?\s*(\d+)", txt)
            m_qty = re.search(r"\bqty\s*[=:]?\s*(\d+)", txt)
            if not m_iid:
                return None
            item_id = int(m_iid.group(1))
            qty = int(m_qty.group(1)) if m_qty else 1
            act = {"tool": "shop_buy", "item_id": item_id, "qty": max(1, qty)}
            ok, _why = registry.validate(act)
            return act if ok else None
        if tool not in self._DETERMINISTIC_ORDER_TOOLS:
            return None
        spec = registry.specs.get(tool)
        if spec is None:
            return None
        props = spec.json_schema.get("properties", {})
        req = [r for r in spec.json_schema.get("required", []) if r != "tool"]
        if not req:
            act = {"tool": tool}
            return act if registry.validate(act)[0] else None
        kv: Dict[str, str] = {}
        positional: List[str] = []
        for t in toks[1:]:
            t = t.strip("`'\",;")
            if not t:
                continue
            if "=" in t:
                k, v = t.split("=", 1)
                kv[k.strip().lower()] = v.strip("`'\"")
            else:
                positional.append(t)
        vals: Dict[str, str] = dict(kv)
        if not kv and len(positional) == 2 and positional[0].lower() == req[0].lower():
            vals[req[0]] = positional[1]
        elif len(positional) == len(req):
            for fld, val in zip(req, positional):
                vals.setdefault(fld, val)
        elif len(req) == 1 and len(positional) == 1:
            vals[req[0]] = positional[0]
        if any(r not in vals for r in req):
            return None
        act: Dict[str, Any] = {"tool": tool}
        for fld in req:
            ps = props.get(fld, {})
            raw = vals[fld]
            if isinstance(ps.get("enum"), list):
                match = next((e for e in ps["enum"] if str(e).lower() == str(raw).lower()), None)
                if match is None:
                    return None
                act[fld] = match
            elif ps.get("type") == "integer":
                try:
                    act[fld] = int(raw)
                except (TypeError, ValueError):
                    return None
            else:
                act[fld] = raw
        ok, _why = registry.validate(act)
        return act if ok else None

    @staticmethod
    def _deterministic_order_result(action: Dict[str, Any], outcome: Any) -> Tuple[str, str]:
        """Return (order_status, report) for a deterministically followed order outcome."""
        tool = str(action.get("tool") or "")
        summary = str(getattr(outcome, "summary", "") or "")
        s_low = summary.lower()
        ok = bool(getattr(outcome, "ok", False))
        if not ok and any(k in s_low for k in ("unreachable", "no longer visible", "no known route", "did not transition", "cannot reach", "unknown door", "unknown poi")):
            return ("blocked", summary[:140])
        if tool == "enter_door" and ok and ("entered door" in s_low or "triggered door" in s_low):
            return ("done", summary[:140])
        if tool == "cross_border" and ok and "crossed " in s_low:
            return ("done", summary[:140])
        if tool == "navigate_to_map" and ok and ("arrived in" in s_low or "already in" in s_low):
            return ("done", summary[:140])
        if tool == "read_sign" and ok and ("read sign" in s_low or "inspected sign" in s_low):
            return ("done", summary[:140])
        if tool == "interact_poi" and ok and bool(getattr(outcome, "dialogue_seen", "")):
            return ("done", summary[:140])
        if tool == "shop_buy":
            if ok and ("bought" in s_low or "purchased" in s_low):
                return ("done", summary[:140])
            if not ok and any(k in s_low for k in ("not in live", "enough money", "insufficient", "not in this shop", "not in stock")):
                return ("blocked", summary[:140])
            return ("working", summary[:140])
        # V10: never hand the Supervisor the misleading raw "FIELD_LOCKED" summary for a
        # working spatial order; describe what is actually happening.
        if "field_locked" in s_low:
            st_o = getattr(outcome, "state", None)
            if bool(getattr(st_o, "in_battle", False)):
                return ("working", "Battle started en route; order resumes after the battle.")
            return ("working", "Transient menu/text cleared; continuing order.")
        return ("working", summary[:140])

    def _order_failures_here(self, map_name: str, state: Optional[GameStateV2]) -> List[Dict[str, Any]]:
        agg: Dict[str, Dict[str, Any]] = {}
        cooldown = max(1, int(getattr(self.config, "order_cooldown_steps", 30)))
        sig = self._state_sig(state if state is not None else self._last_state)
        for r in reversed(list(self._order_attempts)):
            if r.get("map") != map_name:
                continue
            if str(r.get("status") or "") not in ("blocked", "stalled", "expired"):
                continue
            key = str(r.get("key") or "")
            if not key:
                continue
            cur = agg.get(key)
            if cur is None:
                age = self.step_count - int(r.get("step") or 0)
                blocked = age < cooldown and (sig and str(r.get("state_sig") or "") == sig)
                cur = {
                    "key": key,
                    "order": str(r.get("order") or "")[:60],
                    "count": 0,
                    "last_status": str(r.get("status") or ""),
                    "last_report": str(r.get("report") or "")[:90],
                    "last_step": int(r.get("step") or 0),
                    "retry_allowed": not bool(blocked),
                }
                agg[key] = cur
            cur["count"] = int(cur.get("count") or 0) + 1
        return list(agg.values())[-8:]

    def _order_attempts_view(self, map_name: str, state: Optional[GameStateV2]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        sig = self._state_sig(state if state is not None else self._last_state)
        for r in list(self._order_attempts)[-14:]:
            if r.get("map") != map_name:
                continue
            out.append({
                "step": r.get("step"),
                "order": r.get("order"),
                "key": r.get("key"),
                "status": r.get("status"),
                "steps": r.get("steps"),
                "report": r.get("report"),
                "new_facts_since": bool(sig and r.get("state_sig") and r.get("state_sig") != sig),
            })
        return out[-8:]

    def _order_is_stalled(self) -> bool:
        if not self.current_order or self.order_status in ("", "done", "blocked"):
            return False
        stall = max(1, int(getattr(self.config, "order_stall_steps", 4)))
        return (self.step_count - self._order_last_progress_step) >= stall

    def _order_lease_expired(self) -> bool:
        if not self.current_order or self.order_status in ("", "done", "blocked"):
            return False
        lease = max(1, int(getattr(self.config, "order_lease_steps", 12)))
        return (self.step_count - self._last_order_step) >= lease

    def _mark_order_progress(self) -> None:
        self._order_zero_delta_steps = 0
        self._order_last_progress_step = self.step_count
        self._order_stall_notified = False

    def _note_order_step_progress(self, local_progress: bool) -> None:
        if not self.current_order:
            return
        if local_progress:
            self._mark_order_progress()
            return
        if self.order_status in ("", "done", "blocked"):
            return
        self._order_zero_delta_steps += 1
        stall = max(1, int(getattr(self.config, "order_stall_steps", 4)))
        if self._order_zero_delta_steps >= stall and not self._order_stall_notified:
            self._order_stall_notified = True
            self._notify_strategist("order_stalled")
        if self._order_lease_expired() and not self._order_lease_notified:
            self._order_lease_notified = True
            self._notify_strategist("order_lease")

    def _on_game_state_reloaded(self) -> None:
        """Clear bot-side order/cooldown/stuck state invalidated by a game load_state rewind."""
        with self._lock:
            self.current_order = ""
            self.order_status = ""
            self.order_report = ""
            self.order_id += 1
            self._last_order_step = self.step_count
            self._order_zero_delta_steps = 0
            self._order_last_progress_step = self.step_count
            self._order_stall_notified = False
            self._order_lease_notified = False
            self._order_actions.clear()
            self._order_keep_rejects = 0
            self._order_attempts.clear()
            self._order_rejections.clear()
            self._screen_stuck_steps = 0
            self._frame_stalled_steps = 0
            self._stuck_alert_sig = None
            self._last_screen_sig = None
            self.force_replan = True
            self._save_order_attempts()
            self._strategist_cond.notify_all()

    def _clear_order(self, reason: str = "cleared", state: Optional[GameStateV2] = None) -> None:
        with self._lock:
            if self.current_order and self.order_status in ("new", "working", ""):
                self._record_order_attempt(reason, "", state=state)
            self.current_order = ""
            self.order_status = ""
            self.order_report = ""
            self.order_id += 1
            self._last_order_step = self.step_count
            self._order_zero_delta_steps = 0
            self._order_last_progress_step = self.step_count
            self._order_stall_notified = False
            self._order_lease_notified = False
            self._order_actions.clear()
            self._order_keep_rejects = 0
            self.force_replan = True
            self._strategist_cond.notify_all()

    def start_background(self) -> None:
        """Start the continuous Supervisor thread (called by run_v8.py, not by unit tests)."""
        if not getattr(self.config, "strategist_continuous", True):
            return
        thr = self._strategist_thread
        if thr is not None and thr.is_alive():
            return
        self._strategist_stop.clear()
        self._strategist_thread = threading.Thread(
            target=self._strategist_loop, daemon=True, name="v10-supervisor"
        )
        self._strategist_thread.start()
        self._notify_strategist("startup")

    def _notify_strategist(self, trigger: str = "monitor") -> None:
        prio = {
            "monitor": 0,
            "startup": 1,
            "monitor_tick": 1,
            "event": 2,
            "force_replan": 2,
            "battle": 2,
            "recovery": 5,
            "order_lease": 6,
            "order_stalled": 7,
            "order_done": 8,
            "order_blocked": 8,
        }
        with self._strategist_cond:
            cur = self._strategist_pending_trigger
            if not cur or prio.get(trigger, 0) >= prio.get(cur, 0):
                self._strategist_pending_trigger = trigger
            self._strategist_cond.notify_all()

    def _publish_strategist_observation(self, state: GameStateV2, pois: SemanticPOISet, trigger: Optional[str] = None) -> None:
        """Publish the newest snapshot for the background Supervisor (cheap; no LLM call)."""
        try:
            payload = self._build_strategist_payload(state, pois, trigger or "monitor")
        except Exception:
            return
        with self._lock:
            self._strategist_latest_payload = payload
            self._strategist_publish_step = self.step_count
        if trigger:
            self._notify_strategist(trigger)

    def _refresh_strategist_payload_locked(self, payload: Dict[str, Any], trigger: str) -> None:
        """Refresh order + live telemetry on a copied payload while holding the condition lock."""
        payload["trigger"] = trigger
        payload["step"] = self.step_count
        snap = self._latest_snapshot or {}
        if snap:
            payload["live_snapshot_version"] = dict(snap.get("version") or {})
            payload["live_mode"] = snap.get("live_mode") or payload.get("live_mode")
            if isinstance(snap.get("battle"), dict):
                payload["battle"] = snap["battle"]
            if isinstance(snap.get("party_live"), list):
                payload["party_live"] = snap["party_live"]
            loc = dict(payload.get("current_location") or {})
            loc.update({
                "in_battle": bool(snap.get("in_battle")),
                "field_locked": bool(snap.get("field_locked")),
                "live_mode": snap.get("live_mode") or loc.get("live_mode"),
                "ui_screen": snap.get("ui_screen") or loc.get("ui_screen"),
                "dialogue": snap.get("dialogue") or loc.get("dialogue"),
                "map": snap.get("map") or loc.get("map"),
            })
            payload["current_location"] = loc
        payload["engine_alerts"] = list(self._loop_alerts)[-5:]
        payload["desync_flags"] = self._desync_flags(self._last_state)
        payload["current_order_id"] = self.order_id
        payload["current_order"] = self.current_order
        payload["order_status"] = self.order_status
        payload["order_report"] = self.order_report
        age = (self.step_count - self._last_order_step) if self.current_order else 0
        payload["order_age_steps"] = age
        st_opt = self._last_state
        map_name = str((payload.get("current_location") or {}).get("map") or (st_opt.map_name if st_opt else ""))
        payload["order_progress"] = {
            "zero_delta_steps": self._order_zero_delta_steps,
            "stall_steps": int(getattr(self.config, "order_stall_steps", 4)),
            "lease_steps": int(getattr(self.config, "order_lease_steps", 12)),
            "age_steps": age,
            "stalled": self._order_is_stalled(),
            "lease_expired": self._order_lease_expired(),
        }
        payload["order_stalled"] = self._order_is_stalled()
        payload["order_lease_expired"] = self._order_lease_expired()
        payload["order_attempts"] = self._order_attempts_view(map_name, st_opt)
        payload["order_failures_here"] = self._order_failures_here(map_name, st_opt)
        payload["order_rejections"] = list(self._order_rejections)
        payload["executor_reports"] = list(self._order_reports)[-6:]
        payload["recent_actions"] = list(self._recent_actions)[-8:]
        payload["steps_without_durable_progress"] = self.cycle.steps_without_durable_progress
        if self.current_order:
            payload["current_order"] = self.current_order

    def _stage_supervisor_result(self, data: Dict[str, Any], map_name: str, trigger: str, reasoned_order_id: int, res: Any) -> None:
        """Called by the Supervisor thread (never touches order/plan state itself)."""
        self._pending_supervisor_result = {
            "data": data,
            "map_name": map_name,
            "trigger": trigger,
            "reasoned_order_id": reasoned_order_id,
            "latency_ms": getattr(res, "latency_ms", 0),
            "tokens_per_sec": getattr(res, "tokens_per_sec", 0.0),
            "model": getattr(res, "model", ""),
            "prompt_tokens": getattr(res, "prompt_tokens", 0),
            "truncated": getattr(res, "truncated", False),
        }

    def _commit_pending_supervisor_locked(self) -> bool:
        """Main-loop boundary commit of the staged Supervisor proposal (must hold _lock)."""
        prop = self._pending_supervisor_result
        if not prop:
            return False
        self._pending_supervisor_result = None
        data = prop.get("data") or {}
        # Snapshot-mismatch guard: a proposal computed on the previous map must not issue an
        # order for the new map (after a door/border the old map's POIs/doors are gone).
        prop_map = str(prop.get("map_name") or "")
        cur_map = self._last_state.map_name if self._last_state is not None else ""
        if prop_map and cur_map and prop_map != cur_map:
            self._pending_supervisor_result = None
            self._order_rejections.append(
                f"discarded stale Supervisor plan computed on {prop_map} (now {cur_map})"
            )
            self._strategist_cond.notify_all()
            return True
        try:
            self._apply_strategist_result(
                data,
                map_name=str(prop.get("map_name") or ""),
                trigger=str(prop.get("trigger") or ""),
                reasoned_order_id=prop.get("reasoned_order_id"),
            )
            self.log_chat(
                "strategist",
                f"Plan updated: {self.goals.active.objective[:120] if self.goals.active else 'ok'}",
                detail=str(data.get("analysis") or ""),
                ms=int(prop.get("latency_ms") or 0),
                tps=float(prop.get("tokens_per_sec") or 0.0),
                model=str(prop.get("model") or ""),
                prompt_tokens=int(prop.get("prompt_tokens") or 0),
                truncated=bool(prop.get("truncated")),
            )
        except Exception as exc:
            self.log_chat("error", f"Supervisor commit failed: {type(exc).__name__}: {exc}")
        self._strategist_cond.notify_all()
        return True

    def _commit_pending_supervisor(self) -> bool:
        with self._strategist_cond:
            return self._commit_pending_supervisor_locked()

    def _strategist_loop(self) -> None:
        """Inference only: one call at a time; triggers coalesce; result is staged for the
        main thread to commit at a step boundary (never mutates order state directly)."""
        last_step_seen = -1
        last_call_ts = 0.0
        while not self._strategist_stop.is_set():
            with self._strategist_cond:
                while not self._strategist_stop.is_set():
                    if self._pending_supervisor_result is not None:
                        # Main loop has not committed the last proposal yet; wait for it so a
                        # newer inference can never overwrite an uncommitted one.
                        self._strategist_cond.wait(timeout=0.25)
                        continue
                    if self._strategist_latest_payload is None:
                        self._strategist_cond.wait(timeout=1.0)
                        continue
                    trig = self._strategist_pending_trigger
                    if trig:
                        self._strategist_pending_trigger = ""
                        break
                    now = time.time()
                    new_obs = self._strategist_publish_step > last_step_seen
                    elapsed = now - last_call_ts
                    if new_obs and elapsed >= 0.5:
                        trig = "monitor"
                        break
                    if elapsed >= float(getattr(self.config, "strategist_tick_sec", 4.0)):
                        trig = "monitor_tick"
                        break
                    self._strategist_cond.wait(timeout=0.25)
                if self._strategist_stop.is_set():
                    break
                payload = dict(self._strategist_latest_payload or {})
                seen_step = self._strategist_publish_step
                reasoned_order_id = self.order_id
                self._refresh_strategist_payload_locked(payload, trig)
                map_name = str((payload.get("current_location") or {}).get("map") or "")
                shot_meta = self._pending_screenshot
                self._pending_screenshot = None
                worker_snapshot_version = dict(self._latest_snapshot.get("version") or {}) if self._latest_snapshot else {}
            if shot_meta is not None:
                try:
                    if bool(shot_meta.get("frame_black")):
                        # Black transition frame: log it, skip the vision model, never fire desync.
                        payload["screenshot"] = shot_meta
                        payload["screen_vision"] = {
                            "screen_type": "BLACK", "frame_transition": True,
                            "agrees_with_claimed_state": True, "discrepancy": "",
                            "summary": "Black transition frame; vision check skipped.",
                        }
                        self.log_chat(
                            "vision",
                            "Screen vision: BLACK transition frame; skipped check.",
                            detail=json.dumps(shot_meta, ensure_ascii=False)[:500],
                        )
                    else:
                        claimed = {
                            "live_mode": payload.get("live_mode"),
                            "ui_screen": (payload.get("current_location") or {}).get("ui_screen"),
                            "map": (payload.get("current_location") or {}).get("map"),
                            "in_battle": (payload.get("battle") or {}).get("in_battle"),
                            "forced_switch": (payload.get("battle") or {}).get("forced_switch"),
                            "fainted_slots": (payload.get("battle") or {}).get("fainted_slots"),
                            "dialogue": (payload.get("current_location") or {}).get("dialogue"),
                            "current_order": payload.get("current_order"),
                        }
                        vres = self.router.run_vision_screen_check(claimed, Path(shot_meta["path"]))
                        if vres.ok and vres.data:
                            shot_meta["version_mismatch"] = bool(shot_meta.get("version") != worker_snapshot_version)
                            vdata = dict(vres.data)
                            raw_agree = self._vision_agrees(
                                str(shot_meta.get("mode") or payload.get("live_mode") or ""),
                                str((payload.get("current_location") or {}).get("ui_screen") or ""),
                                vdata,
                            )
                            with self._lock:
                                if raw_agree:
                                    self._vision_disagree_streak = 0
                                else:
                                    self._vision_disagree_streak += 1
                                streak = self._vision_disagree_streak
                            # A single vision mismatch is weak evidence (vision is the weaker
                            # observer); only a repeated mismatch becomes a desync flag.
                            agree = bool(raw_agree or streak < 2)
                            vdata["agrees_with_claimed_state"] = bool(agree)
                            vdata["raw_vision_agrees"] = bool(raw_agree)
                            vdata["disagreement_streak"] = streak
                            vdata["agreement_computed_by"] = "code_blind_vision_vs_ram_fsm"
                            if raw_agree:
                                vdata["discrepancy"] = ""
                            elif streak < 2:
                                vdata["discrepancy"] = (
                                    f"single-sample mismatch (waiting for confirmation): RAM mode "
                                    f"{shot_meta.get('mode') or payload.get('live_mode')} vs vision saw {vdata.get('screen_type')}"
                                )
                            else:
                                vdata["discrepancy"] = (
                                    f"RAM mode {shot_meta.get('mode') or payload.get('live_mode')} vs vision saw {vdata.get('screen_type')}"
                                )
                            payload["screenshot"] = shot_meta
                            payload["screen_vision"] = vdata
                            if not agree:
                                df = list(payload.get("desync_flags") or [])
                                msg = f"screen_vision disagrees with RAM: saw {vdata.get('screen_type')} ({vdata.get('summary','')[:80]})"
                                if msg not in df:
                                    df.append(msg)
                                payload["desync_flags"] = df
                            with self._lock:
                                self._last_vision_report = {"step": self.step_count, "vision": vdata, "meta": shot_meta}
                            self.log_chat(
                                "vision",
                                f"Screen vision: {vdata.get('screen_type')} agrees={agree}",
                                detail=json.dumps(vdata, ensure_ascii=False)[:1000],
                                ms=vres.latency_ms, tps=vres.tokens_per_sec, model=vres.model,
                                prompt_tokens=vres.prompt_tokens,
                            )
                        else:
                            payload["screenshot"] = {**shot_meta, "vision_error": (vres.error or "vision failed")[:120]}
                except Exception as exc:
                    payload["screenshot"] = {**shot_meta, "vision_error": f"{type(exc).__name__}: {exc}"[:120]}
            res = None
            err = ""
            try:
                res = self.router.run_campaign_strategist(payload)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            with self._strategist_cond:
                last_call_ts = time.time()
                last_step_seen = max(last_step_seen, seen_step)
                if res is not None and res.ok and res.data:
                    self._stage_supervisor_result(res.data, map_name, trig, reasoned_order_id, res)
                else:
                    msg = err or (getattr(res, "error", "") if res is not None else "") or "no data"
                    self.log_chat("error", f"Strategist failed: {str(msg)[:140]}")
                self._strategist_last_done_ts = time.time()
                self._strategist_cond.notify_all()
            if res is None or not res.ok:
                self._strategist_stop.wait(1.5)

    def _wait_for_new_order(self, timeout: Optional[float] = None) -> bool:
        """Block the Executor at an order boundary until the Supervisor commits a fresh order.
        This runs on the main loop thread, which is also the only place a proposal is committed."""
        if timeout is None:
            timeout = float(getattr(self.config, "strategist_wait_timeout_sec", 90))
        thr = self._strategist_thread
        if thr is None or not thr.is_alive():
            return bool(self.current_order) and self.order_status not in ("done", "blocked", "")
        deadline = time.time() + max(0.1, timeout)
        with self._strategist_cond:
            while not self._strategist_stop.is_set() and time.time() < deadline:
                self._commit_pending_supervisor_locked()
                if self.current_order and self.order_status in ("new", "working"):
                    return True
                self._strategist_cond.wait(timeout=min(0.25, max(0.05, deadline - time.time())))
        return bool(self.current_order) and self.order_status in ("new", "working")

    def _party_health_payload(self, state: Optional[GameStateV2]) -> Dict[str, Any]:
        """Code-computed party health summary for the Supervisor (never trust prose)."""
        if state is None or not state.party:
            return {"needs_healing": False, "urgent": False, "fainted_slots": [], "low_hp_slots": [],
                    "status_slots": [], "no_damaging_pp_slots": [], "low_damaging_pp_slots": [], "at_healer": False,
                    "nearest_heal_map": "", "alive_count": 0}
        fainted, low_hp, status, no_pp, low_pp = [], [], [], [], []
        alive = 0
        for p in state.party:
            if getattr(p, "is_egg", False):
                continue
            if p.hp <= 0:
                fainted.append(p.slot)
                continue
            alive += 1
            if int(getattr(p, "hp_pct", 100)) <= 35:
                low_hp.append(p.slot)
            if int(getattr(p, "status", 0)) != 0:
                status.append(p.slot)
            if self._mon_has_known_damaging_move(p) and self._mon_damaging_pp(p) <= 0:
                no_pp.append(p.slot)
            elif self._mon_damaging_pp_low(p):
                low_pp.append(p.slot)
        at_healer = any(k in (state.map_name or "").lower() for k in HEAL_LOC_KEYWORDS)
        nearest = state.map_name if at_healer else (self._find_nearest_heal_map(state) if state.in_game and not state.in_battle else "")
        return {
            "needs_healing": _party_needs_healing(state),
            "urgent": self._party_heal_urgent(state),
            "fainted_slots": fainted,
            "low_hp_slots": low_hp,
            "status_slots": status,
            "no_damaging_pp_slots": no_pp,
            "low_damaging_pp_slots": low_pp,
            "at_healer": at_healer,
            "nearest_heal_map": nearest,
            "alive_count": alive,
        }

    def _build_strategist_payload(self, state: GameStateV2, pois: SemanticPOISet, trigger: str) -> Dict[str, Any]:
        readiness = compute_readiness_telemetry(state, self.atlas, self.memory)
        cur_mid = map_id_of(state.map_group, state.map_num) if state.in_game else ""
        ma = self.atlas.maps.get(cur_mid)
        discovered_maps = []
        for mid, m_obj in list(self.atlas.maps.items())[-6:]:
            st_m = self.atlas.map_exploration_status(mid)
            discovered_maps.append({
                "map": m_obj.map_name,
                "fully_explored": st_m["fully_explored"],
                "unseen_frontiers": st_m["unseen_frontiers"],
                "unvisited_warps": st_m["unvisited_warps"],
                "uncrossed_borders": st_m["uncrossed_borders"],
            })
        payload: Dict[str, Any] = {
            "trigger": trigger,
            "step": self.step_count,
            "live_mode": self._live_mode(state),
            "battle": self._battle_live_info(state, self._live_mode(state)),
            "party_live": [
                {"slot": p.slot, "species": p.species, "level": p.level, "hp": p.hp, "max_hp": p.max_hp,
                 "hp_pct": getattr(p, "hp_pct", 0), "status": getattr(p, "status_code", ""), "fainted": p.hp <= 0}
                for p in state.party
            ],
            "live_snapshot_version": (self._latest_snapshot or {}).get("version", {}),
            "party_health": self._party_health_payload(state),
            "code_overrides": list(self._code_overrides)[-8:],
            "engine_alerts": list(self._loop_alerts)[-5:],
            "desync_flags": self._desync_flags(state),
            "current_location": {
                "in_game": state.in_game,
                "in_battle": bool(state.in_battle),
                "field_locked": bool(state.field_locked),
                "live_mode": self._live_mode(state),
                "map": state.map_name,
                "indoors": state.is_indoors,
                "ui_screen": state.ui_screen,
                "dialogue": state.dialogue[:160],
                "exploration": self.atlas.map_exploration_status(cur_mid) if state.in_game else {},
            },
            "progress": {
                "badges": state.progression.badges,
                "party_count": len(state.party),
                "owned_species": self._owned_species_set(state),
                "has_pokedex": state.progression.has_pokedex,
                "money": state.progression.money,
                "poke_balls": {it.name: it.qty for it in state.bag.poke_balls if it.qty > 0},
                "key_items": [it.name for it in state.bag.key_items if it.qty > 0],
                "tms_hms": [it.name for it in state.bag.tm_case if it.qty > 0],
            },
            "readiness": readiness,
            "memory": self.memory.notebook.to_prompt_dict(state.map_name),
            "known_shops": self._known_shops_payload(state),
            "current_shop": self._current_shop_payload(state),
            "seen_wild_by_map": self.memory.seen_wild_by_map,
            "recent_dialogues": self.memory.recent_dialogues[-4:],
            "current_goal_stack": self.goals.to_dict(),
            "pois_here": pois.to_prompt_dict(),
            "blockers_here": dict(ma.scripted_blockers) if ma else {},
            "atlas_summary": {"discovered_maps_count": len(self.atlas.maps), "maps": discovered_maps},
            "steps_without_durable_progress": self.cycle.steps_without_durable_progress,
            "recent_events": self.memory.recent_events[-6:],
            "active_failures": self.memory.active_failures(self.step_count, limit=5),
            "current_order_id": self.order_id,
            "current_order": self.current_order,
            "order_status": self.order_status,
            "order_report": self.order_report,
            "order_age_steps": (self.step_count - self._last_order_step) if self.current_order else 0,
            "order_progress": {
                "zero_delta_steps": self._order_zero_delta_steps,
                "stall_steps": int(getattr(self.config, "order_stall_steps", 4)),
                "lease_steps": int(getattr(self.config, "order_lease_steps", 12)),
                "age_steps": (self.step_count - self._last_order_step) if self.current_order else 0,
                "stalled": self._order_is_stalled(),
                "lease_expired": self._order_lease_expired(),
            },
            "order_stalled": self._order_is_stalled(),
            "order_lease_expired": self._order_lease_expired(),
            "order_attempts": self._order_attempts_view(state.map_name, state),
            "order_failures_here": self._order_failures_here(state.map_name, state),
            "order_rejections": list(self._order_rejections),
            "executor_reports": list(self._order_reports)[-6:],
            "recent_actions": list(self._recent_actions)[-8:],
        }
        # Persistent long-term goals: refreshed on every planner call, always keep one focus open.
        try:
            self.long_term_goals = evaluate_long_term_goals(state, self.atlas, self.memory, self.rom_ref)
        except Exception:
            pass
        if not any(g.get("id") == self.long_term_focus and not g.get("done") for g in self.long_term_goals):
            nxt = next((g for g in self.long_term_goals if not g.get("done")), None)
            if nxt is not None:
                self.long_term_focus = str(nxt.get("id") or "")
        payload["long_term_goals"] = self.long_term_goals
        payload["long_term_focus"] = self.long_term_focus
        if state.party:
            ta = build_team_analytics(state, self.rom_ref)
            # V8: trim planner payload for prefill speed (keep cards + coverage, drop long extras)
            ta["party"] = [
                {k: c[k] for k in ("slot", "mon", "types", "hp", "status", "moves") if k in c}
                for c in ta.get("party", [])
            ]
            ta["pc_candidates"] = ta.get("pc_candidates", [])[:8]
            payload["team_analytics"] = ta
            payload["current_roster_plan"] = self.roster.to_dict()
        payload = self._compact_strategist_payload(payload)
        return payload

    @staticmethod
    def _payload_chars(payload: Dict[str, Any]) -> int:
        return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    def _compact_strategist_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Bound the single-turn Qwen planner payload so context cannot grow forever.

        Qwen never receives chat history; this trims accumulated observation fields (old
        events, seen-wild maps, long shop/atlas lists, long strings) and finally drops
        low-priority logs if a pathological state exceeds the hard character cap.
        """
        cap = max(4000, int(getattr(self.config, "strategist_payload_max_chars", 12000)))
        p = dict(payload)
        original_chars = self._payload_chars(p)
        dropped: List[str] = []
        shrunk = False
        try:
            for k, n in (
                ("recent_actions", 8), ("recent_events", 6), ("recent_dialogues", 4),
                ("executor_reports", 6), ("active_failures", 5), ("order_attempts", 8),
            ):
                if isinstance(p.get(k), list):
                    p[k] = list(p[k])[-n:]
            if isinstance(p.get("seen_wild_by_map"), dict):
                sw = p["seen_wild_by_map"]
                cur = str((p.get("current_location") or {}).get("map") or "")
                keys = ([cur] if cur in sw else []) + [k for k in list(sw.keys())[-8:] if k != cur]
                p["seen_wild_by_map"] = {k: list(sw.get(k, []))[-8:] for k in keys}
            if isinstance(p.get("atlas_summary"), dict):
                am = p["atlas_summary"].get("maps")
                if isinstance(am, list):
                    p["atlas_summary"] = {**p["atlas_summary"], "maps": am[-4:]}
            if isinstance(p.get("known_shops"), dict):
                ks = p["known_shops"]
                if len(ks) > 6:
                    p["known_shops"] = dict(list(ks.items())[-6:])
            # Shrink oversized strings/lists recursively before any dropping.
            def _shrink(obj: Any, slen: int, llen: int) -> Any:
                if isinstance(obj, str):
                    return obj if len(obj) <= slen else obj[:slen] + "…"
                if isinstance(obj, list):
                    return [_shrink(x, slen, llen) for x in obj[-llen:]]
                if isinstance(obj, dict):
                    return {str(k): _shrink(v, slen, llen) for k, v in obj.items()}
                return obj
            if self._payload_chars(p) > cap:
                p = _shrink(p, 500, 10)
                shrunk = True
            if self._payload_chars(p) > cap:
                p = _shrink(p, 280, 6)
                shrunk = True
            if self._payload_chars(p) > cap:
                p = _shrink(p, 180, 4)
                shrunk = True
            for k in ("recent_events", "known_shops", "seen_wild_by_map", "order_attempts",
                      "order_failures_here", "executor_reports", "active_failures"):
                if self._payload_chars(p) <= cap:
                    break
                if k in p:
                    p[k] = [] if isinstance(p.get(k), list) else ({} if isinstance(p.get(k), dict) else p[k])
                    dropped.append(k)
            for k in ("team_analytics", "current_roster_plan", "long_term_goals", "current_goal_stack",
                      "pois_here", "memory"):
                if self._payload_chars(p) <= cap:
                    break
                if k in p:
                    p[k] = {"_omitted": "context cap"} if isinstance(p.get(k), dict) else ([] if isinstance(p.get(k), list) else p[k])
                    dropped.append(k)
        except Exception:
            pass
        if original_chars > cap or dropped or shrunk:
            _meta = {
                "cap_chars": cap,
                "original_chars": original_chars,
                "final_chars": 0,
                "trimmed": bool(shrunk),
                "dropped_fields": dropped,
                "note": "rendering trim only; handlers verify against full canonical RAM snapshot",
            }
            p["context_compaction"] = _meta
            if self._payload_chars(p) > cap:
                p = _shrink(p, 140, 3)
            _meta["final_chars"] = self._payload_chars(p)
            p["context_compaction"] = _meta
        return p

    def _clean_advice(self, text: str) -> str:
        """Strip planner sentences that reference tools which do not exist (e.g. 'move_to')."""
        maps = {m.map_name for m in self.atlas.maps.values()}
        return sanitize_tool_references(clean_model_text(text), extra_allowed=maps)

    def _vision_agrees(self, mode: str, ui_screen: str, vision: Dict[str, Any]) -> bool:
        """Code-side agreement: compare a BLIND vision screen classification to the RAM FSM.
        Vision is the weaker observer; DIALOGUE/MENU/UNKNOWN frames are treated as non-contradictory
        transitions so a small vision model cannot fire false desync alarms."""
        st = str(vision.get("screen_type") or "UNKNOWN").upper()
        if st in ("BLACK", "UNKNOWN") or bool(vision.get("frame_black")):
            return True
        if mode in ("FORCED_SWITCH", "OPTIONAL_SWITCH"):
            return st in ("PARTY_MENU", "DIALOGUE", "MENU", "BATTLE") or bool(vision.get("party_menu_visible")) or bool(vision.get("battle_visible"))
        if mode in ("BATTLE_TEXT", "BATTLE_MENU", "BATTLE_BAG", "BATTLE_OTHER"):
            return st in ("BATTLE", "BAG_MENU", "MENU", "DIALOGUE", "PARTY_MENU") or bool(vision.get("battle_visible"))
        if mode == "OVERWORLD":
            return st in ("OVERWORLD", "DIALOGUE", "SHOP", "MENU") and not bool(vision.get("party_menu_visible"))
        if mode == "DIALOGUE":
            return st in ("DIALOGUE", "OVERWORLD", "MENU", "SHOP")
        if mode == "BOOT_MENU":
            return st in ("TITLE", "MENU", "BLACK")
        return True

    def _apply_strategist_result(
        self,
        data: Dict[str, Any],
        map_name: str = "",
        trigger: str = "",
        reasoned_order_id: Optional[int] = None,
    ) -> None:
        """Apply a Supervisor result under the V10 order contract.

        The Supervisor now thinks continuously in the background. Its plan/analysis/goals/
        notes/roster updates always apply, but the in-flight Executor order is only changed
        when a code contract allows it: no current order, executor report done/blocked,
        explicit `order_action:"replace"` plus stall/lease/min-dwell checks, and never for a
        failed (map, kind, target) key still inside its cooldown unless new facts appeared.
        """
        with self._lock:
            self.goals.last_analysis = clean_model_text(data.get("analysis"))[:2000]
            self._screenshot_requested = bool(data.get("request_screenshot"))
            raw_advice = str(data.get("tactical_advice") or self.goals.tactical_advice)
            decision = str(data.get("order_action") or "").strip().lower()
            task = clean_model_text(data.get("executor_task"))[:90].strip()
            if not task:
                task = self._clean_advice(str(data.get("tactical_advice") or ""))[:90].strip()
            stale_order = reasoned_order_id is not None and reasoned_order_id != self.order_id
            state_opt = self._last_state
            cur_map = map_name or (state_opt.map_name if state_opt else "")

            # Legacy results without order_action: behave as before only when there is no
            # order yet; otherwise infer keep when the task is unchanged.
            if decision not in ("keep", "replace"):
                if not self.current_order:
                    decision = "replace"
                elif task and task != self.current_order:
                    decision = "replace"
                else:
                    decision = "keep"

            if stale_order:
                # The Executor's order changed while this Supervisor call was in flight.
                # Keep the fresh plan/notes but discard the stale order decision.
                decision = "keep"
                self._order_rejections.append(
                    f"stale supervisor result (order_id {reasoned_order_id} != {self.order_id}) ignored for order change"
                )

            if decision == "replace" and state_opt is not None:
                # Hugo review: orders are suspended in code during battle modal screens, not by
                # convention — a Supervisor replace cannot land mid-battle/forced-switch (even
                # when no order exists yet, so a battle cannot create a stray "wait" order).
                if self._live_mode(state_opt) in (
                    "FORCED_SWITCH", "OPTIONAL_SWITCH", "BATTLE_TEXT", "BATTLE_MENU", "BATTLE_BAG", "BATTLE_OTHER",
                ):
                    decision = "keep"
                    self._order_rejections.append(
                        f"battle modal ({self._live_mode(state_opt)}) active; overworld order change suspended until OVERWORLD"
                    )
                elif self._party_heal_urgent(state_opt) and self.current_order and not task.lower().startswith("navigate_to_map"):
                    decision = "keep"
                    self._order_rejections.append("urgent heal active; overworld order change suspended until the party is restored")

            if decision == "replace" and task:
                reject_reason = ""
                cur_status = self.order_status
                cur_kind, _ = self._order_kind_target(self.current_order)
                new_kind, _ = self._order_kind_target(task)
                age = self.step_count - self._last_order_step if self.current_order else 999
                if self.current_order and cur_status in ("done", "blocked"):
                    if task == self.current_order:
                        # Finished order re-issued: nothing would change for the Executor.
                        self._order_keep_rejects += 1
                        if self._order_keep_rejects >= 2 or cur_status == "blocked":
                            self._clear_order("stalled", state_opt)
                            self._order_rejections.append(
                                f"finished order '{task[:40]}' repeated; order cleared for a fresh one"
                            )
                        else:
                            self._order_rejections.append(
                                f"order '{task[:40]}' just finished ({cur_status}); give the NEXT order"
                            )
                        reject_reason = "finished_order_repeat"
                    elif state_opt:
                        cd = self._order_cooldown_active(task, cur_map, state_opt)
                        if cd:
                            reject_reason = cd
                    # no state -> accept below
                elif self.current_order and cur_status in ("new", "working"):
                    if self._order_is_stalled():
                        pass  # stalled contract -> hand-back allowed
                    elif age < int(getattr(self.config, "order_min_dwell_steps", 2)) and new_kind != cur_kind:
                        reject_reason = (
                            f"min dwell: order '{self.current_order[:40]}' is {age} step(s) old; keep it "
                            f"or act after {int(getattr(self.config, 'order_min_dwell_steps', 2))} steps"
                        )
                    cd = self._order_cooldown_active(task, cur_map, state_opt)
                    if not reject_reason and cd:
                        reject_reason = cd

                if reject_reason and reject_reason not in ("finished_order_repeat",):
                    self._order_rejections.append(reject_reason)
                if not reject_reason:
                    # Close out the previous in-flight order in the attempt log.
                    if self.current_order and cur_status in ("new", "working", ""):
                        if self._order_is_stalled():
                            prev_status = "stalled"
                        elif self._order_lease_expired():
                            prev_status = "expired"
                        else:
                            prev_status = "superseded"
                        self._record_order_attempt(
                            prev_status, self.order_report, state=state_opt,
                            order_text=self.current_order, order_id=self.order_id,
                        )
                    changed = task != self.current_order or cur_status in ("done", "blocked", "")
                    self.current_order = task
                    self._last_order_step = self.step_count
                    self._order_last_progress_step = self.step_count
                    self._order_zero_delta_steps = 0
                    self._order_stall_notified = False
                    self._order_lease_notified = False
                    self._order_actions.clear()
                    self._order_keep_rejects = 0
                    if changed:
                        self.order_id += 1
                        self.order_status = "new"
                        self.order_report = ""
                        self.log_chat("goals", f"Order -> {task}")
                    self._strategist_cond.notify_all()
            elif decision == "keep":
                if self.current_order and self.order_status in ("done", "blocked"):
                    # A finished order cannot be kept forever; give the Supervisor two ticks
                    # to issue a next order, then clear the order so the next call must replace.
                    self._order_keep_rejects += 1
                    if self._order_keep_rejects >= 2:
                        self._order_rejections.append(
                            f"supervisor kept finished order '{self.current_order[:40]}'; cleared for a fresh one"
                        )
                        self._clear_order("stalled", state_opt)
                elif self.current_order:
                    # Keep the in-flight order untouched (status/report/age preserved).
                    self._order_keep_rejects = 0

            # tactical_advice mirrors the live order so executor-hidden state stays coherent.
            if self.current_order:
                self.goals.tactical_advice = self.current_order[:400]
            else:
                self.goals.tactical_advice = self._clean_advice(raw_advice)[:400]

            dag_open = (
                self.dag.evaluate(self._last_state, self.atlas).get("open_gates", [])
                if self._last_state is not None
                else []
            )
            cg = data.get("campaign_goal")
            if not dag_open and isinstance(cg, dict) and cg.get("objective"):
                obj_txt = self._clean_advice(str(cg["objective"]))[:220]
                tgt_map = str(cg.get("target_map") or "")
                has_party = bool(self._last_state and len(self._last_state.party) > 0)
                if has_party and (
                    "secure a starter" in obj_txt.lower()
                    or tgt_map in ("PalletTown_PlayersHouse_2F", "PalletTown_PlayersHouse_1F")
                ):
                    obj_txt = f"Explore beyond {map_name or 'current route'}, train party, and advance toward the next town."
                    tgt_map = ""
                self.goals.set_level(
                    GoalItem(
                        level="L0_CAMPAIGN",
                        kind="campaign",
                        objective=obj_txt,
                        target_map=tgt_map,
                        created_step=self.step_count,
                    )
                )
            pg = data.get("prep_goal")
            if data.get("prep_needed") and isinstance(pg, dict) and pg.get("objective"):
                self.goals.set_level(
                    GoalItem(
                        level="L1_PREP",
                        kind=str(pg.get("kind") or "prep"),
                        objective=self._clean_advice(str(pg["objective"]))[:220],
                        target_map=str(pg.get("target_map") or ""),
                        completion_condition=_prep_condition(str(pg.get("kind") or "prep"), str(pg.get("completion_condition") or "custom")),
                        created_step=self.step_count,
                    )
                )
            elif data.get("prep_needed") is False:
                self.goals.clear_prep_and_below()
            lt = str(data.get("long_term_goal_id") or "").strip()
            if lt in LONG_TERM_GOAL_IDS:
                done_ids = {g.get("id") for g in self.long_term_goals if g.get("done")}
                if lt not in done_ids and lt != self.long_term_focus:
                    self.long_term_focus = lt
                    ttl = next((g.get("title") for g in self.long_term_goals if g.get("id") == lt), lt)
                    self.log_chat("goals", f"Long-term goal focus -> {ttl}")
            rp = data.get("roster_plan")
            if isinstance(rp, dict):
                rp = dict(rp)
                for k in ("lead_reason", "pc_plan", "move_tm_roadmap", "team_assessment"):
                    if isinstance(rp.get(k), str):
                        rp[k] = clean_model_text(rp[k])
                if isinstance(rp.get("recruitment_targets"), list):
                    rp["recruitment_targets"] = [clean_model_text(x) for x in rp["recruitment_targets"]]
                self.roster = RosterPlan.from_dict({**self.roster.to_dict(), **rp, "updated_at": time.time()})
            nops = data.get("notebook_ops")
            if isinstance(nops, dict):
                changes = self.memory.notebook.apply_ops(nops, location=map_name, step=self.step_count)
                if changes:
                    self.log_chat("memory", f"Notes: {', '.join(changes[:4])}")
            self.force_replan = False

    def _build_executor_payload(self, state: GameStateV2, pois: SemanticPOISet) -> Dict[str, Any]:
        """V10: strict worker envelope. The Executor sees ONLY its immediate single-task order
        plus local screen/party facts it needs to act. No long-term goals, tactical advice,
        notebook notes, global recent actions or global progress counters leak into it (Barrett:
        'the executor itself should only be able to see what immediate command it was given,
        and it should only work towards completing that one command')."""
        order_text = self.current_order
        if not order_text and not state.in_game:
            # Boot/title/intro has no Supervisor order yet; give the Executor one immediate
            # bootstrap command instead of a global plan (it still only sees one command).
            order_text = "Advance the title and intro screens to start the game."
        payload: Dict[str, Any] = {
            "ui_screen": state.ui_screen,
            "map": state.map_name,
            "pos": [state.x, state.y],
            "field_locked": state.field_locked,
            "dialogue": state.dialogue[:160],
            "current_order": order_text,
            "order_age_steps": (self.step_count - self._last_order_step) if self.current_order else 0,
            "order_recent_actions": list(self._order_actions)[-4:],
            "party": [
                f"[{p.slot}] {p.nickname}({p.species}) L{p.level} {p.hp}/{p.max_hp} {p.status_code} "
                f"moves={[f'{m}({pp})' for m, pp in zip(p.moves, p.pp) if m != '-']}"
                for p in state.party
            ],
        }
        hall = list(self._order_actions)
        repeated = len(hall) >= 2 and hall[-1] == hall[-2]
        if self.current_order and (self._order_zero_delta_steps >= 1 or repeated):
            payload["order_warning"] = (
                "Your order made no progress in the last step "
                + ("and you repeated the same action. " if repeated else ". ")
                + "Do not repeat a step listed in order_recent_actions; pick a different legal action "
                "that still serves current_order, or report order_status blocked if none can."
            )
        return payload

    def _build_battle_payload(self, state: GameStateV2, triggers: List[str], compact: bool = False) -> Dict[str, Any]:
        adv = self.advisor.build_advisory(state, trainer_intel=self._active_trainer_intel)
        payload: Dict[str, Any] = {
            "ui_screen": state.ui_screen,
            "dialogue": state.dialogue[:160],
            "battle_advisory": adv,
            "poke_balls": {it.item_id: f"{it.name} x{it.qty}" for it in state.bag.poke_balls if it.qty > 0},
            "recent_actions": list(self._recent_actions)[-4:],
            "code_overrides": list(self._code_overrides)[-8:],
            "engine_alerts": list(self._loop_alerts)[-5:],
        }
        if not compact:
            payload.update({
                "revision_triggers": triggers,
                "owned_species": self._owned_species_set(state),
                "roster_plan": self.roster.to_dict(),
                "active_goal": self.goals.active.to_dict() if self.goals.active else None,
                "bag_items": {it.item_id: f"{it.name} x{it.qty}" for it in list(state.bag.items) + list(state.bag.berry_pouch) if it.qty > 0},
                "switches_this_enemy": list(self.diff_watcher.switches_this_enemy),
            })
            if self._is_recruit_catch_target(state):
                e0 = state.battle.visible_enemies[0]
                payload["catch_opportunity"] = (
                    f"unowned wild {e0.species} L{e0.level} is the recruitment target for the active "
                    f"recruit goal and you hold {sum(it.qty for it in state.bag.poke_balls if it.qty > 0)} Poke Ball(s): "
                    "set want_catch true; never KO an unowned species while recruiting."
                )
        return payload

    def _handle_battle_start_overlap(self, state: GameStateV2) -> GameStateV2:
        b = state.battle
        assert b is not None
        self.diff_watcher.reset()
        self.battle_plan = None
        self._last_battle_action_was_attack = False
        self._active_battle_id = f"b_{self.step_count}_{int(time.time())}"
        self._battle_run_attempts = 0
        self._battle_switch_count = 0
        self._battle_heal_fail_count = 0

        if b.visible_enemies:
            lead_e = b.visible_enemies[0]
            if b.battle_type in ("WILD", "DOUBLE_WILD"):
                if self.memory.record_wild_sighting(state.map_name, lead_e.species, lead_e.level):
                    self.log_chat("memory", f"Wild sighting on {state.map_name}: {lead_e.species}")
                self._active_trainer_intel = None
            elif b.battle_type in ("TRAINER", "DOUBLE_TRAINER"):
                self._active_trainer_intel = self.memory.start_trainer_encounter(
                    state.map_name, lead_e.species, lead_e.level, b.enemy_hud.total_balls
                )
            else:
                self._active_trainer_intel = None

        overlap_fn = None
        if b.visible_enemies and state.ui_screen == "BATTLE_TEXT":
            empty_pois = SemanticPOISet(map_id="", map_name=state.map_name)
            reg_preview = build_action_registry(state, self.atlas, empty_pois, self.rom_ref)
            payload_preview = self._build_battle_payload(state, ["battle_start_overlapped"])
            bid = self._active_battle_id
            overlap_fn = lambda: self.router.run_battle_tactician(bid, payload_preview, reg_preview, prev_plan=None)

        _, settled, fut = self.driver.drain_animation_with_overlap(
            stop_predicate=lambda s: (
                not s.in_battle
                or s.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "PARTY_MENU", "MOVE_LEARN", "MOVE_LEARN_PROMPT", "EVOLUTION")
                or is_choice_prompt(s.dialogue)
            ),
            tap_a=True,
            max_frames=360,
            overlap_fn=overlap_fn,
        )
        self._battle_intro_future = fut
        return settled

    def _handle_battle_end(self, state: GameStateV2) -> None:
        all_fainted = bool(state.party) and all(p.hp <= 0 for p in state.party if not p.is_egg)
        if all_fainted:
            self.memory.record_event(f"Whiteout on {state.map_name}; respawned and continuing (no state reload).")
            self.log_chat("recovery", "Party whited out — continuing from natural respawn/heal (no state reload).")
            self._last_progress_step = self.step_count
            self.force_replan = True
        if self._active_trainer_intel is not None:
            in_center_respawn = "pokemoncenter" in state.map_name.lower() and (
                self._active_trainer_intel.map_name.lower() != state.map_name.lower()
            )
            lost = all_fainted or in_center_respawn
            summary = self.battle_plan.thought_summary if self.battle_plan else ""
            self.memory.finish_trainer_encounter(self._active_trainer_intel, won=not lost, summary=summary)
            if lost:
                self.force_replan = True
                self.log_chat("memory", f"Saved After-Action Loss Report for {self._active_trainer_intel.map_name}.")
            self._active_trainer_intel = None
        self.battle_plan = None
        self._battle_intro_future = None
        self.diff_watcher.reset()
        self._battle_run_attempts = 0
        self._battle_switch_count = 0
        self._battle_heal_fail_count = 0
        self._last_progress_step = self.step_count

    def _drain_pure_text(self, state: GameStateV2) -> Tuple[GameStateV2, List[BattleIntelEvent]]:
        intel_events: List[BattleIntelEvent] = []
        if state.ui_screen == "BATTLE_TEXT" and not is_choice_prompt(state.dialogue) and "what will" not in (state.dialogue or "").lower():
            last_dlg = ""
            for _ in range(32):
                if state.dialogue and state.dialogue != last_dlg:
                    last_dlg = state.dialogue
                    if state.battle and state.battle.visible_enemies:
                        e0 = state.battle.visible_enemies[0]
                        intel_events.extend(
                            self.memory.ingest_battle_observation(
                                self._active_trainer_intel, e0.species, e0.level, state.dialogue
                            )
                        )
                if not state.in_battle or state.ui_screen != "BATTLE_TEXT" or is_choice_prompt(state.dialogue) or "what will" in (state.dialogue or "").lower():
                    break
                _, state = self.driver.tap_button("A", max_frames=24)
            return state, intel_events

        if state.ui_screen == "OAK_INTRO" and state.dialogue and not is_choice_prompt(state.dialogue):
            for _ in range(8):
                if state.ui_screen != "OAK_INTRO" or is_choice_prompt(state.dialogue):
                    break
                _, state = self.driver.tap_button("A", max_frames=24)
            return state, intel_events

        if state.ui_screen == "OVERWORLD" and state.field_locked and state.dialogue and not is_choice_prompt(state.dialogue):
            for _ in range(16):
                if state.dialogue:
                    if self.memory.record_dialogue(state.map_name, state.dialogue, pos=(state.x, state.y)):
                        self.log_chat("memory", f"Dialogue ({state.x},{state.y}): {state.dialogue[:130]}")
                if not state.field_locked or state.in_battle or state.ui_screen != "OVERWORLD" or is_choice_prompt(state.dialogue):
                    break
                _, state = self.driver.tap_button("A", max_frames=24)
        return state, intel_events

    def _maybe_autosave(self, state: GameStateV2, force: bool = False) -> None:
        if not self.config.autosave_path or not state.in_game:
            return
        # Skip dangerous snapshots (battle/menu/field-lock/hurt or no usable moves), but do
        # NOT block autosave merely because a wild battle spent some PP -- otherwise the
        # autosave goes stale for hours and a process restart rewinds real progress.
        if state.in_battle or state.ui_screen != "OVERWORLD" or state.field_locked:
            return
        mons = [p for p in state.party if not getattr(p, "is_egg", False)]
        for p in mons:
            if p.hp <= 0 or int(getattr(p, "hp_pct", 100)) <= 35 or int(getattr(p, "status", 0)) != 0:
                return
            if self._mon_has_known_damaging_move(p) and self._mon_damaging_pp(p) <= 0:
                return
        sig = f"{state.map_group}:{state.map_num}:{len(state.progression.badges)}:{len(state.party)}:{sum(p.level for p in state.party)}"
        if force or sig != self._last_autosave_sig or (self.step_count - self._last_autosave_step) >= 15:
            self.bus.save_state(str(self.config.autosave_path))
            self._last_autosave_step = self.step_count
            self._last_autosave_sig = sig

    def _with_arrival_guard(self, state: GameStateV2, pois: SemanticPOISet, masked_effects) -> set:
        """One-step anti-backtrack: don't offer returning straight to the map just left.

        The executor LLM ping-ponged adjacent maps (ViridianForest <-> Route2 and
        ViridianForest <-> SouthEntrance), each step choosing the map it had just come
        from, while Recovery then blessed the "pivot". Mask only the navigate target and
        door destinations that point back at the previous map, and only for the first
        step after arriving: one step later they return, so a real dead end is not trapped.
        """
        came = (self._came_from_map or "").strip()
        out = set(masked_effects)
        if not came or state.in_battle or state.ui_screen != "OVERWORLD":
            return out
        out.add(f"nav:{came}")
        cur_mid = map_id_of(state.map_group, state.map_num)
        came_low = came.lower()
        for d in pois.doors.values():
            if (d.dest or "").strip().lower() == came_low:
                out.add(f"door:{cur_mid}:{d.x},{d.y}")
        # Borders too: Route2 <-> ViridianCity ping-ponged SOUTH/NORTH every step because the
        # map change counted as durable progress and only doors/nav were guarded on arrival.
        for dname, b in pois.borders.items():
            if str((b or {}).get("dest") or "").strip().lower() == came_low:
                out.add(f"border:{cur_mid}:{dname}")
        return out

    def _heal_goal_protected(self, state: GameStateV2) -> bool:
        """True while healing must be honored (urgent code-detected need or active heal goal)."""
        active = self.goals.active
        return bool(self._party_heal_urgent(state) or (active is not None and active.kind == "heal" and _party_needs_healing(state)))

    def _auto_heal_step(
        self, state: GameStateV2, pois: SemanticPOISet, story_sig: str
    ) -> Optional[Dict[str, Any]]:
        """Deterministic heal_party at a healer when the party needs it (V15 code policy).

        V14 only ran this with an active L1 heal goal, so the Supervisor saying "Party healthy"
        while 3/4 mons were fainted left the bot in a Tail-Whip-until-faint loop. Now an urgent
        party (fainted/low HP/status/no damaging PP) always triggers the deterministic heal at
        any healing map, regardless of LLM plan. Talking to the healer is a deterministic FSM
        action, so run it directly instead of spending an executor call that can be talked out
        of healing. Returns the step result when attempted successfully; None otherwise.
        """
        if not (state.in_game and state.party and not state.in_battle):
            return None
        if state.ui_screen != "OVERWORLD" or state.field_locked:
            return None
        at_healer = any(k in state.map_name.lower() for k in HEAL_LOC_KEYWORDS)
        if not at_healer:
            return None
        active = self.goals.active
        urgent = self._party_heal_urgent(state)
        goal_heal = active is not None and active.kind == "heal"
        if not (urgent or goal_heal):
            return None
        if not _party_needs_healing(state):
            return None
        # If the current map merely matches a healing keyword but has no real healer, throttle.
        mid = map_id_of(state.map_group, state.map_num)
        if (self.step_count - self._auto_heal_failed_at.get(mid, -999)) < 10:
            return None
        outcome = self.executor.execute({"tool": "heal_party"}, state, pois, story_sig)
        self._last_state = outcome.state
        self._recent_actions.append(f"{outcome.tool}: {outcome.summary.replace('FIELD_LOCKED', 'transient-ui')[:65]}")
        self.log_chat("executor", f"{outcome.tool} -> {outcome.summary}")
        if not outcome.ok:
            self._auto_heal_failed_at[mid] = self.step_count
            return None
        self._auto_heal_failed_at.pop(mid, None)
        # Fresh start after a real heal: don't let the trip to the counter's old
        # no-progress streak trigger Recovery on the very next step.
        self.cycle.on_recovery_pivot()
        self._last_progress_step = self.step_count
        self._heal_trip_start_step = -1
        self.goals.auto_pop_satisfied(outcome.state, current_step=self.step_count)
        if self.current_order:
            self._clear_order("healed", outcome.state)
        self.force_replan = True
        self._record_code_override("heal_done", f"healed at {state.map_name}; party restored", map=state.map_name)
        if self._strategist_thread is not None and self._strategist_thread.is_alive():
            self._notify_strategist("event")
        self._maybe_autosave(outcome.state, force=True)
        self._write_snapshot()
        return {"step": self.step_count, "tool": outcome.tool, "summary": outcome.summary, "ok": True}

    def _heal_state_can_surf(self, state: GameStateV2) -> bool:
        try:
            return bool(
                state.is_surfing
                or ("Soul" in state.progression.badges and any(
                    str(m).strip().lower() == "surf" for p in state.party for m in p.moves
                ))
            )
        except Exception:
            return False

    def _heal_route_orders(
        self,
        state: GameStateV2,
        heal_map: str,
        registry: Optional[ActionRegistry],
        pois: Optional[SemanticPOISet],
    ) -> List[str]:
        """Legal orders that move toward heal_map, most direct first.

        A city Pokemon Center is an indoor map reached through its door. Ordering
        `navigate_to_map <Center_1F>` is not always offered (the registry caps and masks
        nav targets), and re-issuing that blocked order every step pinned the bot forever.
        When the direct nav is unavailable, order the explicit legal first hop instead
        (`enter_door door_{x}_{y}` / `cross_border DIR`).
        """
        cands: List[str] = []
        nav_order = f"navigate_to_map {heal_map}"
        if registry is None or not self._order_target_missing(nav_order, registry):
            cands.append(nav_order)
        try:
            route = self.atlas.find_route_to_map(
                state.map_group, state.map_num, (state.x, state.y), heal_map,
                can_surf=self._heal_state_can_surf(state), can_fly=False,
                unlocked_fly_towns=getattr(state.progression, "fly_towns_unlocked", []),
            )
        except Exception:
            route = None
        if route:
            hop = route[0]
            kind = str(getattr(hop, "edge_kind", "") or "")
            if kind == "warp" and getattr(hop, "via_xy", None) is not None:
                wx, wy = hop.via_xy
                did = f"door_{int(wx)}_{int(wy)}"
                if pois is None or did in getattr(pois, "doors", {}):
                    door_order = f"enter_door {did}"
                    if registry is None or not self._order_target_missing(door_order, registry):
                        cands.append(door_order)
            elif kind == "border" and getattr(hop, "direction", None):
                border_order = f"cross_border {hop.direction}"
                if registry is None or not self._order_target_missing(border_order, registry):
                    cands.append(border_order)
        return cands

    def _choose_heal_order(
        self,
        state: GameStateV2,
        heal_map: str,
        registry: Optional[ActionRegistry],
        pois: Optional[SemanticPOISet],
    ) -> Tuple[str, str]:
        """Pick the current order if it is a legal heal step, else the first legal,
        non-cooldown-blocked route order. Returns (order, explanation)."""
        cands = self._heal_route_orders(state, heal_map, registry, pois)
        if not cands:
            return "", "no legal executable order toward the healer"
        cur = (self.current_order or "").strip()
        cur_status = (self.order_status or "").strip().lower()
        ordered = ([cur] if cur in cands else []) + [c for c in cands if c != cur]
        for cand in ordered:
            if cand == cur and cur_status not in ("blocked", "stalled"):
                return cand, ""
            if self._order_cooldown_active(cand, state.map_name, state):
                continue
            return cand, ""
        return "", "every heal order was recently blocked on this map with no new facts"

    def _commit_heal_order(self, order: str, state: GameStateV2, heal_map: str, reason: str, label: str) -> None:
        self._ensure_heal_goal(state, heal_map)
        if (self.current_order or "").strip() == order and self.order_status not in ("blocked", "done", ""):
            return
        self.current_order = order
        self.order_status = "new"
        self.order_report = ""
        self.order_id += 1
        self._last_order_step = self.step_count
        self._order_zero_delta_steps = 0
        self._order_last_progress_step = self.step_count
        self._order_stall_notified = False
        self._order_lease_notified = False
        self._order_actions.clear()
        self._order_keep_rejects = 0
        self.force_replan = True
        self._record_code_override(reason, f"{label} -> {heal_map}", to_map=heal_map)
        self.log_chat("goals", f"Auto-Heal: {label} -> {order}")
        if self._strategist_thread is not None and self._strategist_thread.is_alive():
            self._notify_strategist("event")

    def _auto_heal_override(
        self,
        state: GameStateV2,
        registry: Optional[ActionRegistry] = None,
        pois: Optional[SemanticPOISet] = None,
    ) -> Optional[str]:
        """V15: when the party is in danger anywhere, code routes to the nearest healer.

        Works with zero LLM goals/advice and survives a fresh save: the live party is the
        only input. At a healing map `_auto_heal_step` performs the heal; elsewhere this
        overrides the overworld order to navigate to the nearest known healing map and
        protects the L1 heal goal from recovery/Supervisor churn.

        V18: the override only ever issues an order that is legal on the current screen
        and not in failed-order cooldown. Without this it overwrote the Supervisor's
        valid order every step with an unavailable `navigate_to_map <indoor_center>`,
        producing an infinite order-blocked loop.
        """
        if not state.in_game or state.in_battle:
            return None
        if state.ui_screen != "OVERWORLD" or state.field_locked or not state.party:
            return None
        if not self._party_heal_urgent(state):
            self._heal_trip_start_step = -1
            self._heal_trip_blocked_until = -1
            self._heal_override_report_step = -999
            return None
        if self.step_count < self._heal_trip_blocked_until:
            return None
        at_healer = any(k in state.map_name.lower() for k in HEAL_LOC_KEYWORDS)
        if at_healer:
            self._ensure_heal_goal(state, state.map_name)
            self._heal_trip_start_step = -1
            mid = map_id_of(state.map_group, state.map_num)
            if (self.step_count - self._auto_heal_failed_at.get(mid, -999)) < 10:
                alt = self._find_nearest_heal_map(state, exclude={state.map_name, mid})
                if alt:
                    target_order, why = self._choose_heal_order(state, alt, registry, pois)
                    if target_order:
                        self._commit_heal_order(
                            target_order, state, alt, "heal_reroute",
                            f"healer on {state.map_name} failed; routing to {alt}",
                        )
                        return target_order
                    if self._heal_override_report_step != self.step_count:
                        self._heal_override_report_step = self.step_count
                        self._record_code_override(
                            "heal_route_blocked", f"healer failed and no legal reroute: {why}", to_map=alt
                        )
            return None
        heal_map = self._find_nearest_heal_map(state)
        if not heal_map:
            self._record_code_override("heal_no_route", "urgent party but no known reachable healing map")
            return None
        if self._heal_trip_start_step < 0:
            self._heal_trip_start_step = self.step_count
        # Bounded lease (Hugo review): never let an unreachable heal order hang forever.
        lease = int(getattr(self.config, "heal_route_lease_steps", 25))
        if (self.step_count - self._heal_trip_start_step) > lease:
            self._record_code_override("heal_trip_expired", f"heal trip exceeded {lease} steps; releasing override to normal policy", to_map=heal_map)
            self._add_engine_alert("heal_trip_expired", f"heal trip to {heal_map} exceeded {lease} steps; releasing heal order override")
            self._heal_trip_start_step = -1
            self._heal_trip_blocked_until = self.step_count + 60
            return None
        target_order, why = self._choose_heal_order(state, heal_map, registry, pois)
        if not target_order:
            # Never spin on an impossible/cooldown-blocked order: release the override so
            # the Supervisor's own legal order can run, and retry after a short backoff.
            if self._heal_override_report_step != self.step_count:
                self._heal_override_report_step = self.step_count
                self._record_code_override("heal_route_blocked", f"urgent party; {why}", to_map=heal_map)
            self._heal_trip_blocked_until = self.step_count + 10
            return None
        # A legitimate heal walk must not trip the step-count stuck detector.
        self._last_progress_step = self.step_count
        self._commit_heal_order(target_order, state, heal_map, "heal_route", f"urgent party state (heal -> {heal_map})")
        return target_order

    def _auto_lead_rotation_step(
        self, state: GameStateV2, pois: SemanticPOISet, story_sig: str
    ) -> Optional[Dict[str, Any]]:
        """V15 structural EXP sharing: rotate an overleveled lead out for an underleveled one.

        LeafGreen gives EXP only to the lead; the Supervisor prompt asking for
        set_party_lead was never acted on, leaving Wartortle L24 carrying L2-5 bench mons.
        This deterministic policy runs at safe overworld order boundaries and swaps the
        lead to the lowest healthy bench mon whenever the lead is >=3 levels ahead.
        """
        if not (state.in_game and state.party and not state.in_battle):
            return None
        if state.ui_screen != "OVERWORLD" or state.field_locked:
            return None
        if self._party_heal_urgent(state):
            return None
        healthy = [p for p in state.party if not getattr(p, "is_egg", False) and p.hp > 0]
        if len(healthy) < 2:
            return None
        if self.current_order and self.order_status not in ("done", "blocked", ""):
            return None
        # V15 (Hugo review): only rotate on maps where we have OBSERVED wild levels and the
        # candidate is at least as high as the local wild ceiling; unknown map = no rotation.
        # Prevents feeding a fresh L2 mon to Route 3 wilds/trainers.
        ceiling = int(self.memory.seen_wild_max_level_by_map.get(state.map_name, 0) or 0)
        if ceiling <= 0:
            return None
        if (self.step_count - self._last_lead_rotate_step) < 25:
            return None
        lead = state.party[0]
        if lead.hp <= 0 or getattr(lead, "is_egg", False):
            return None
        bench = [
            p for p in state.party[1:]
            if p.hp > 0 and not getattr(p, "is_egg", False)
            and getattr(p, "hp_pct", 100) >= 40 and p.level >= ceiling
        ]
        if not bench:
            return None
        target = min(bench, key=lambda p: (p.level, p.hp, -p.slot))
        if lead.level - target.level < int(self._party_level_gap_train):
            return None
        mid = map_id_of(state.map_group, state.map_num)
        if (self.step_count - self._auto_lead_failed_at.get(mid, -999)) < 15:
            return None
        outcome = self.executor.execute({"tool": "set_party_lead", "slot": target.slot}, state, pois, story_sig)
        self._last_state = outcome.state
        self._recent_actions.append(f"{outcome.tool}: {outcome.summary[:65]}")
        self.log_chat("executor", f"{outcome.tool} -> {outcome.summary}")
        if not outcome.ok:
            self._auto_lead_failed_at[mid] = self.step_count
            return None
        self._auto_lead_failed_at.pop(mid, None)
        self._last_lead_rotate_step = self.step_count
        self.goals.tactical_advice = ""
        self.goals.last_analysis = ""
        self.force_replan = True
        self._record_code_override(
            "lead_rotation",
            f"lead {lead.species} L{lead.level} -> slot {target.slot} {target.species} L{target.level} (EXP sharing; map wild ceiling L{ceiling})",
            slot=target.slot,
        )
        self.log_chat(
            "goals",
            f"Auto-Training: lead {lead.species} L{lead.level} -> slot {target.slot} {target.species} L{target.level} (EXP sharing).",
        )
        if self._strategist_thread is not None and self._strategist_thread.is_alive():
            self._notify_strategist("event")
        self._maybe_autosave(outcome.state)
        self._write_snapshot()
        return {"step": self.step_count, "tool": outcome.tool, "summary": outcome.summary, "ok": True}

    def _note_team_change(self, state: GameStateV2) -> bool:
        """Mark force_replan when party species or movesets changed since last step."""
        team_sig = tuple((p.species_id, tuple(p.move_ids)) for p in state.party)
        changed = self._prev_team_sig is not None and team_sig != self._prev_team_sig
        self._prev_team_sig = team_sig
        if changed:
            self.force_replan = True
        return changed

    def _auto_nickname_step(
        self, state: GameStateV2, pois: SemanticPOISet, story_sig: str
    ) -> Optional[Dict[str, Any]]:
        """Name every caught Pokemon with a real computer-related word (Barrett's rule).

        The naming screen is a deterministic FSM action, so pick the next unused computer
        word ourselves instead of asking the executor LLM (which could type anything or
        accept the species default). Returns the step result when naming executed; None
        lets the normal path handle everything else (including a failed FSM attempt).
        """
        if not (state.in_game and state.ui_screen == "NAMING"):
            return None
        if state.naming_screen_type != "POKEMON":
            return None
        name = pick_computer_nickname(used_names_from_state(state), seed=self.step_count)
        outcome = self.executor.execute({"tool": "enter_name", "name": name}, state, pois, story_sig)
        self._last_state = outcome.state
        if not outcome.ok:
            self.log_chat("executor", f"enter_name '{name}' failed: {outcome.summary[:120]}")
            return None
        self._recent_actions.append(f"enter_name: {name}")
        self.log_chat("executor", f"Nicknamed Pokemon '{name}' (computer theme).")
        self._maybe_autosave(outcome.state)
        self._write_snapshot()
        return {"step": self.step_count, "tool": "enter_name", "summary": f"Nicknamed Pokemon '{name}'.", "ok": True}

    def _sync_v7_campaign_and_guard(self, state: GameStateV2) -> None:
        if not state.in_game:
            return
        dag_eval = self.dag.evaluate(state, self.atlas)
        open_gates = dag_eval.get("open_gates", [])
        open_ids = {g["id"] for g in open_gates}
        # V8: live RAM is the only truth. Drop campaign goals pinned to a gate that is now done.
        for stale in self.goals.prune_dag_goals(open_ids):
            self.force_replan = True
            self.log_chat("goals", f"Cleared stale gate goal: {stale}")
        if open_gates:
            g = open_gates[0]
            if self.goals.sync_dag_campaign(g["id"], g["title"], g["hint"], self.step_count):
                # New gate: old advice/analysis described the old gate, discard it.
                self.goals.tactical_advice = ""
                self.goals.last_analysis = ""
                self.force_replan = True
                self.log_chat("goals", f"DAG Gate -> [{g['id']}] {g['title']}")
        popped = self.goals.auto_pop_satisfied(state, current_step=self.step_count)
        for msg in popped:
            self.memory.record_event(msg)
            self.log_chat("goals", msg)
        if popped:
            # The prep goal the advice was written for is done: drop the old advice and
            # replan. Stale "HP is low / go heal at the Center" advice otherwise keeps
            # steering the executor back to the Center with a fully healed party.
            self.goals.tactical_advice = ""
            self.goals.last_analysis = ""
            self.force_replan = True
        if (
            self.goals.tactical_advice
            and _party_fully_healthy(state)
            and _HURT_ADVICE_RE.search(self.goals.tactical_advice)
        ):
            self.goals.tactical_advice = ""
            self.goals.last_analysis = ""
            self.force_replan = True
            self.log_chat("goals", "Cleared stale tactical advice: party is fully healthy.")
        if not state.in_battle and state.ui_screen == "OVERWORLD" and state.party:
            active = self.goals.active
            urgent_heal = self._party_heal_urgent(state)
            has_heal_spot = any(
                any(k in (ma.map_name or "").lower() for k in HEAL_LOC_KEYWORDS)
                for ma in self.atlas.maps.values()
            )
            if urgent_heal and has_heal_spot:
                if active is None or active.kind != "heal":
                    self._ensure_heal_goal(state, active.target_map if active is not None and active.kind == "heal" else "")
            elif (active is None or active.kind not in ("heal", "train")) and self._training_needed(state):
                mons = [p for p in state.party if not p.is_egg and p.hp > 0]
                lead = state.party[0] if state.party and state.party[0].hp > 0 else mons[0]
                weakest = min(mons, key=lambda p: (p.level, p.hp, p.slot))
                self.goals.set_level(
                    GoalItem(
                        level="L1_PREP",
                        kind="train",
                        objective=(
                            f"Train underleveled party: {lead.species} L{lead.level} is ahead of "
                            f"{weakest.species} L{weakest.level}; share EXP and level the bench."
                        ),
                        completion_condition="custom",
                        created_step=self.step_count,
                        ttl_steps=120,
                    )
                )
                self.force_replan = True
                self.log_chat("goals", "Auto-Training Guard pushed L1_PREP (train): lead EXP hogging detected.")
            elif active is not None and active.kind == "train" and not self._training_needed(state):
                self.goals.pop()
                self.goals.tactical_advice = ""
                self.goals.last_analysis = ""
                self.force_replan = True
                self.log_chat("goals", "Auto-Training goal complete: party levels are balanced.")

    def step_once(self) -> Dict[str, Any]:
        """Run one full V3 autonomous cognitive + execution tick."""
        # V10 main-thread boundary: commit any staged Supervisor proposal here, before reading
        # state or issuing an action. The Supervisor thread itself never writes order state.
        self._commit_pending_supervisor()
        self.step_count += 1
        state = self.decoder.read_state()
        if self._check_stuck_ledger(state):
            state = self.decoder.read_state()
        self._last_state = state
        self._came_from_map = ""  # one-step anti-backtrack guard, set only on a map change below
        # V14: ONE fresh code-computed snapshot/mode per step for every consumer (Supervisor +
        # Executor). Also auto-capture a screenshot on forced-switch entry/periodic/alerts and
        # honor a Supervisor request_screenshot from the previous committed plan.
        self._live_snapshot(state)
        self._maybe_capture_supervisor_screenshot(state)

        # 1. Harvest legacy futures (none in V10; order boundary waits happen in the
        # overworld path after the fresh observation is published to the Supervisor).

        # 2. Battle transitions & wild sightings
        intel_events: List[BattleIntelEvent] = []
        if state.in_battle and not self._prev_in_battle:
            self._prev_in_battle = True
            state = self._handle_battle_start_overlap(state)
        elif not state.in_battle and self._prev_in_battle:
            self._prev_in_battle = False
            self._handle_battle_end(state)

        # 3. Drain pure non-choice narration frames
        state, drained_intel = self._drain_pure_text(state)
        intel_events.extend(drained_intel)

        # 4. Record shop inventory if in BUY_MENU (V13: keep item_id + price, not just names)
        if state.ui_screen == "BUY_MENU" and state.shop_items:
            stock_rows: List[Tuple[int, str, int]] = []
            for iid, nm in state.shop_items:
                info = self.rom_ref.items.get(iid)
                stock_rows.append((int(iid), str(nm), int(getattr(info, "price", 0) or 0) if info is not None else 0))
            self.memory.record_shop_stock(state.map_name, stock_rows)

        # 5. Permanent Fog-of-War observation + story blocker reconciliation + auto-archival
        cur_mid = map_id_of(state.map_group, state.map_num) if state.in_game else ""
        story_sig = self.cycle.story_signature(state) if state.in_game else ""
        if state.in_game and not state.in_battle:
            self.atlas.observe(state)
            cleared_b = self.atlas.reconcile_story_progress(story_sig)
            if cleared_b > 0:
                self.log_chat("memory", f"Story progress reopened {cleared_b} gated roadblock(s).")
            if cur_mid != self._prev_map_id and self._prev_map_id:
                self.cycle.on_map_change()
                prev_ma = self.atlas.maps.get(self._prev_map_id)
                self._came_from_map = prev_ma.map_name if prev_ma is not None else ""
                if self._pending_came_from:
                    # Multi-hop navigate_to_map arrived from the FINAL hop origin (e.g.
                    # Route22 -> ViridianCity -> Route2 means the way back is ViridianCity,
                    # not Route22); masking only the step-start map left the border back
                    # open and the bot immediately reversed the whole trip.
                    self._came_from_map = self._pending_came_from
                self._pending_came_from = ""
                self.goals.last_analysis = ""
                # Tactical advice is written for one map ("current map is a transition
                # zone; enter ViridianForest"). Carried across a map change it kept the
                # executor trying to enter the forest it was already standing in (or
                # leaving it), so drop it on every transition.
                self.goals.tactical_advice = ""
                if self._strategist_thread is not None and self._strategist_thread.is_alive():
                    self._notify_strategist("event")
                if cur_mid not in self._seen_map_ids:
                    self._seen_map_ids.add(cur_mid)
                    self.memory.record_event(f"Discovered {state.map_name}")
                    self.force_replan = True
                self.memory.notebook.archive_stale_scratchpad(state.map_name, self.step_count)
            elif cur_mid and cur_mid not in self._seen_map_ids:
                self._seen_map_ids.add(cur_mid)
            self._prev_map_id = cur_mid
            if len(state.progression.badges) > self._prev_badges_count:
                self._prev_badges_count = len(state.progression.badges)
                self.memory.record_event(f"Earned badge: {state.progression.badges[-1]}")
                self.force_replan = True
            if len(state.party) > self._prev_party_count:
                was_zero = self._prev_party_count == 0
                self._prev_party_count = len(state.party)
                if was_zero:
                    self.memory.record_event(f"Acquired starter: {state.party[0].species}")
                    self.force_replan = True
                    if self.goals.stack and "starter" in self.goals.stack[0].objective.lower():
                        self.goals.stack.clear()
            # Team composition / movesets changed (new catch, evolution, learned or replaced
            # move): re-run the strategist so roster_plan, recruitment targets and the
            # move/TM roadmap stay current instead of waiting for the periodic tick.
            self._note_team_change(state)
        if self.force_replan and self._strategist_thread is not None and self._strategist_thread.is_alive():
            self._notify_strategist("force_replan")
        self._sync_v7_campaign_and_guard(state)

        # 6. Build SemanticPOISet + CycleEngine masked effects + GBNF ActionRegistry
        can_surf = (
            state.is_surfing
            or ("Soul" in state.progression.badges and any(m.strip().lower() == "surf" for p in state.party for m in p.moves))
        )
        pois = self.atlas.build_semantic_pois(state, can_surf=can_surf) if (state.in_game and not state.in_battle) else SemanticPOISet(map_id=cur_mid, map_name=state.map_name)
        masked_effects = self._with_arrival_guard(state, pois, self.cycle.get_masked_effects(state))
        active_gkind = self.goals.active.kind if self.goals.active else "campaign"
        active_gtext = (
            f"{self.goals.active.objective} {self.goals.tactical_advice}"
            if self.goals.active else self.goals.tactical_advice
        )
        total_balls = sum(b.qty for b in state.bag.poke_balls)
        registry = build_action_registry(
            state,
            self.atlas,
            pois,
            self.rom_ref,
            masked_effects=masked_effects,
            active_goal_kind=active_gkind,
            total_poke_balls=total_balls,
            active_goal_objective=active_gtext,
            current_order=self.current_order,
        )

        # 7. Evolution protection (no LLM needed)
        if state.ui_screen == "EVOLUTION":
            outcome = self.executor.execute({"tool": "wait_evolution"}, state, pois, story_sig)
            self._last_state = outcome.state
            self._maybe_autosave(outcome.state)
            self._write_snapshot()
            return {"step": self.step_count, "tool": "wait_evolution", "summary": outcome.summary, "ok": outcome.ok}

        # 7a. Incidental menus opened by a failed/partial handler are closed by code, never
        # exposed as a raw button menu to the LLM.
        if state.in_game and state.ui_screen in ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN"):
            prev_screen = state.ui_screen
            outcome = self.executor.execute({"tool": "close_menu"}, state, pois, story_sig)
            self.log_chat("battle_plan" if state.in_battle else "memory", f"Menu recovery (code): {outcome.summary}")
            self._record_code_override("menu_recovery", f"auto-closed incidental {prev_screen} -> {outcome.state.ui_screen}")
            self._last_state = outcome.state
            self._maybe_autosave(outcome.state)
            self._write_snapshot()
            return {"step": self.step_count, "tool": "close_menu", "summary": outcome.summary, "ok": outcome.ok}

        # 7b. V15 deterministic party sustain/training when overworld is safe
        self._auto_heal_override(state, registry, pois)
        healed = self._auto_heal_step(state, pois, story_sig)
        if healed is not None:
            return healed

        # 7c. Deterministic computer-themed nickname for any newly caught Pokemon
        nicknamed = self._auto_nickname_step(state, pois, story_sig)
        if nicknamed is not None:
            return nicknamed

        # 7d. V15 deterministic lead rotation so EXP is shared with underleveled party members
        rotated = self._auto_lead_rotation_step(state, pois, story_sig)
        if rotated is not None:
            return rotated

        # 8. Battle Cognitive Path (zero hardcoded battle triggers)
        if state.in_battle and state.battle is not None:
            # V14: publish the battle snapshot to the Supervisor every battle step. The payload's
            # `live_mode`/`battle`/`party_live` fields are authoritative; pois_here is empty during
            # battles and the Supervisor prompt says not to issue overworld orders in battle.
            # (V10 skipped publishing battles, which is why the Supervisor thought the bot was
            # not in battle while the Executor/Tactician were stuck on a forced-switch menu.)
            if self._strategist_thread is not None and self._strategist_thread.is_alive():
                self._publish_strategist_observation(state, pois)
            return self._step_battle(state, pois, registry, intel_events, story_sig)

        # 9. Overworld Strategist / Recovery / Executor
        is_menu_or_locked = (not state.in_game) or state.ui_screen != "OVERWORLD" or state.field_locked
        if state.in_game and not is_menu_or_locked:
            recovery_due = (
                self.cycle.stall_count >= 3
                or self.cycle.steps_without_durable_progress >= self.cycle.RECOVERY_BUDGET
            )
            if recovery_due:
                # V8: recovery runs at most once per cooldown window; without the cooldown a stuck
                # state re-entered recovery on every single step (43 s median per failed call).
                # An active heal goal is never overridden by a recovery pivot: the walk to the
                # center raises the no-progress streak, and the pivot used to talk the bot back
                # out with every attacking move at 0 PP (heal goal replaced by "recruit").
                if (self.step_count - self._last_recovery_step) >= self.config.recovery_cooldown_steps and not self._heal_goal_protected(state):
                    self._run_recovery(state, pois)
                # Rebuild registry after recovery pivot
                masked_effects = self._with_arrival_guard(state, pois, self.cycle.get_masked_effects(state))
                active_gkind = self.goals.active.kind if self.goals.active else "campaign"
                registry = build_action_registry(
                    state, self.atlas, pois, self.rom_ref,
                    masked_effects=masked_effects,
                    active_goal_kind=active_gkind,
                    total_poke_balls=total_balls,
                    active_goal_objective=active_gtext,
                    current_order=self.current_order,
                )

        # V8: never let CycleGuard masking collapse the action set to a single no-op press.
        if (
            state.in_game and not state.in_battle and state.ui_screen == "OVERWORLD"
            and not state.field_locked and set(registry.specs.keys()) <= {"press"}
        ):
            masked_effects = set()
            registry = build_action_registry(
                state, self.atlas, pois, self.rom_ref,
                masked_effects=masked_effects,
                active_goal_kind=self.goals.active.kind if self.goals.active else "campaign",
                total_poke_balls=total_balls,
                active_goal_objective=active_gtext,
                current_order=self.current_order,
            )
            self.log_chat("memory", "All progress actions were masked; masks reset for this step.")

        # V10: publish the latest observation for the continuous background Supervisor. It
        # decides keep/replace inside _apply_strategist_result; the Executor never calls the
        # planner and is never slowed down by a planner round-trip in the middle of an order.
        if state.in_game and self._strategist_thread is not None and self._strategist_thread.is_alive():
            self._publish_strategist_observation(state, pois)
            if not state.in_battle and (not self.current_order or self.order_status in ("done", "blocked")):
                # Order boundary: wait for the Supervisor's fresh single-task order.
                self.force_replan = True
                self._notify_strategist("force_replan")
                if not self._wait_for_new_order():
                    self._write_snapshot()
                    return {"step": self.step_count, "tool": "await_order", "summary": "Waiting for Supervisor order", "ok": True}

        # V10/V12 code contract: block an order that cannot possibly work here (unaffordable
        # shop order, missing tool/option, etc.) deterministically instead of letting the
        # Executor loop until recovery mislabels the shop/target as broken.
        if (
            state.in_game and not state.in_battle and self.current_order
            and self.order_status not in ("done", "blocked")
        ):
            block_reason = self._order_shop_problem(self.current_order, state)
            if (
                not block_reason
                and state.ui_screen == "OVERWORLD" and not state.field_locked
            ):
                block_reason = self._order_target_missing(self.current_order, registry)
            if block_reason:
                self.order_status = "blocked"
                self.order_report = block_reason[:140]
                self._record_order_attempt("blocked", self.order_report, state=state)
                self.log_chat("executor", f"order blocked: {self.order_report}", detail=self.order_report)
                self.force_replan = True
                self._notify_strategist("order_blocked")
                if self._strategist_thread is not None and self._strategist_thread.is_alive():
                    self._wait_for_new_order()
                self._write_snapshot()
                return {"step": self.step_count, "tool": "order_report", "summary": f"order blocked: {self.order_report}", "ok": True}

        exec_payload = self._build_executor_payload(state, pois)
        shot_path: Optional[Path] = None
        if is_menu_or_locked or is_choice_prompt(state.dialogue) or self.cycle.stall_count >= 2:
            cand_shot = self.config.state_dir / "vision_frame.png"
            try:
                if self.bus.screenshot(str(cand_shot)) and cand_shot.exists():
                    shot_path = cand_shot
            except Exception:
                shot_path = None

        exec_order_id = self.order_id
        exec_temp = 0.45 if self.cycle.stall_count >= 3 else (0.3 if self.cycle.stall_count >= 2 else 0.15)
        fast_action = None
        if self.current_order and not state.field_locked:
            low_order = self.current_order.lower()
            if state.ui_screen == "OVERWORLD":
                if low_order.startswith("shop_buy ") and "open_shop" in registry.specs:
                    # Deterministic shop entry: a shop_buy order inside a Mart first opens the
                    # BUY_MENU, then the next step buys the exact item_id deterministically.
                    fast_action = {"tool": "open_shop"}
                else:
                    fast_action = self._order_to_action(self.current_order, registry)
            elif state.ui_screen == "BUY_MENU" and low_order.startswith("shop_buy "):
                fast_action = self._order_to_action(self.current_order, registry)
        fast_path = fast_action is not None
        if fast_path:
            action = fast_action
            res = LLMCallResult(
                ok=True,
                data={"order_status": "working", "order_report": f"Executing {self.current_order}."},
                raw_text="", error="", latency_ms=0, tokens_per_sec=0.0,
                model="deterministic", prompt_tokens=0, truncated=False,
            )
        else:
            action, res = self.router.run_tactical_executor(exec_payload, registry, screenshot_path=shot_path, temperature=exec_temp)
        if action is None:
            self.cycle.stall_count += 1
            err_msg = res.error or "No valid action returned by Executor."
            self.memory.record_failure(self.step_count, state.map_name, "executor", err_msg)
            self.log_chat("error", f"Executor failed: {err_msg}", ms=res.latency_ms)
            return {"step": self.step_count, "error": err_msg}
        if self.order_id != exec_order_id:
            # The Supervisor replaced the order while the Executor was thinking; the action
            # was chosen for the old order, so discard it and act on the new order next step.
            self.log_chat("executor", "Order changed mid-step; stale action discarded.",
                          detail=str((res.data or {}).get("order_report") or ""))
            return {"step": self.step_count, "tool": "order_replaced", "summary": "Order changed mid-step; stale action discarded", "ok": True}

        # V9/V10: the Executor reports back on the Supervisor's order (done / working / blocked).
        order_status = self._record_order_report(res.data if isinstance(res.data, dict) else {})
        if order_status == "blocked" and (state.ui_screen != "OVERWORLD" or state.field_locked):
            # A menu/dialogue/FIELD_LOCKED screen is transient UI, never a failed order.
            # Downgrading here stops post-battle text or a popup from aborting a valid order
            # and making the Supervisor churn to a different target.
            order_status = "working"
            self.order_status = "working"
            if "transient" not in self.order_report.lower():
                self.order_report = (self.order_report + " [transient menu/field lock]")[:140]
        order_report_txt = self.order_report
        if order_status in ("done", "blocked"):
            # Order finished or stuck: record the attempt for the Supervisor's attempt log,
            # notify the continuous Supervisor and block until a fresh order is committed.
            self._record_order_attempt(order_status, self.order_report, state=state)
            self.force_replan = True
            self._notify_strategist(f"order_{order_status}")
            self.log_chat(
                "executor",
                f"order {order_status}: {self.order_report}",
                detail=self.order_report,
                ms=res.latency_ms,
                tps=res.tokens_per_sec,
                model=res.model,
                prompt_tokens=res.prompt_tokens,
                num_ctx=self.config.ollama_num_ctx,
                truncated=res.truncated,
            )
            if self._strategist_thread is not None and self._strategist_thread.is_alive():
                self._wait_for_new_order()
            self._write_snapshot()
            return {"step": self.step_count, "tool": "order_report", "summary": f"order {order_status}: {self.order_report}", "ok": True}

        exec_note = res.data.get("note")
        if isinstance(exec_note, dict) and exec_note.get("text"):
            added = self.memory.notebook.add_note(
                category=str(exec_note.get("category") or "discovery"),
                text=str(exec_note["text"]),
                location=state.map_name,
                step=self.step_count,
            )
            if added is not None:
                self.log_chat("memory", f"Note {added.id} [{added.category}]: {added.text}")

        # V10: the continuous background Supervisor owns planning; no per-action overlap
        # planner calls are spawned here (that was the source of duplicate/thrashing plans).
        heal_overlap = None
        walk_overlap = None

        pre_d = self.cycle.durable_progress_vector(state, self.atlas, self.memory)
        pre_frame = self._capture_frame_bytes() if is_menu_or_locked else None
        effect_key = registry.effect_key_for(action)

        outcome = self.executor.execute(
            action, state, pois, story_sig=story_sig, post_heal_overlap=heal_overlap, walk_overlap_fn=walk_overlap
        )
        if outcome.came_from_map and (outcome.state.map_group, outcome.state.map_num) != (state.map_group, state.map_num):
            self._pending_came_from = outcome.came_from_map
        # V10: order overlap hooks were removed; the background Supervisor handles planning.

        if outcome.dialogue_seen:
            if self.memory.record_dialogue(outcome.state.map_name or state.map_name, outcome.dialogue_seen, pos=(outcome.state.x, outcome.state.y)):
                self.log_chat("memory", f"NPC/Sign ({outcome.state.x},{outcome.state.y}): {outcome.dialogue_seen[:130]}")

        post_d = self.cycle.durable_progress_vector(outcome.state, self.atlas, self.memory)
        post_frame = self._capture_frame_bytes() if is_menu_or_locked else None
        visual_changed = self._visual_changed_pixels(pre_frame, post_frame) >= 40 if is_menu_or_locked else False

        rep = self.cycle.record_step(
            pre_state=state,
            post_state=outcome.state,
            effect_key=effect_key,
            pre_d=pre_d,
            post_d=post_d,
            visual_changed=visual_changed,
            action_ok=outcome.ok,
        )
        if rep.durable_progress:
            self._last_progress_step = self.step_count
            self._stuck_soft_used = -1
            self._stuck_hard_used = -1
            self._recovery_failures = 0
            if self._last_durable_snapshot is not None and len(self._last_durable_snapshot) == len(post_d):
                diffs = [i for i, (a, b) in enumerate(zip(self._last_durable_snapshot, post_d)) if a != b]
                if diffs:
                    extra = ""
                    if 7 in diffs:
                        fa, fb = state.progression.flags_raw, outcome.state.progression.flags_raw
                        bits = []
                        for bi in range(min(len(fa), len(fb))):
                            x = fa[bi] ^ fb[bi]
                            if x:
                                for k in range(8):
                                    if x & (1 << k):
                                        bits.append(bi * 8 + k)
                        extra = f" flags={bits[:12]}"
                    self.log_chat("progress", f"durable delta idx={diffs}{extra}")
        self._last_durable_snapshot = post_d

        # V10 code-side order progress predicate: local state delta + durable progress.
        local_progress = bool(
            rep.durable_progress
            or (outcome.state.map_group, outcome.state.map_num) != (state.map_group, state.map_num)
            or (outcome.state.x, outcome.state.y) != (state.x, state.y)
            or outcome.state.dialogue != state.dialogue
            or outcome.state.ui_screen != state.ui_screen
        )
        if self.order_id == exec_order_id:
            self._order_actions.append(f"{outcome.tool} {effect_key} -> {outcome.summary[:45]}")
            self._note_order_step_progress(local_progress)
        self._update_screen_progress(outcome.state, action_applied=True)
        if self.order_id == exec_order_id:
            if fast_path:
                st_det, rep_det = self._deterministic_order_result(action, outcome)
                self.order_report = rep_det
                self.order_status = st_det
                if st_det in ("done", "blocked"):
                    self._record_order_attempt(st_det, rep_det, state=outcome.state)
                    self.force_replan = True
                    self._notify_strategist(f"order_{st_det}")

        if outcome.tool == "interact_poi" and outcome.target_object_id is not None and state.in_game:
            self.atlas.record_npc_talk(
                state.map_group, state.map_num, outcome.target_object_id, outcome.dialogue_seen,
                caused_state_change=rep.durable_progress, pos=outcome.target_xy,
            )
        if outcome.failed_edge_key:
            f_mid = map_id_of(state.map_group, state.map_num)
            if "did not transition" in outcome.summary and self.atlas.mark_dead_warp(f_mid, outcome.failed_edge_key):
                pass
            else:
                self.atlas.add_edge_penalty(f_mid, outcome.failed_edge_key, 25.0)
        if rep.cycle_detected:
            self.memory.record_failure(
                self.step_count,
                outcome.state.map_name or state.map_name,
                outcome.tool,
                f"CycleGuard (len={rep.cycle_len}): masked {effect_key} after zero durable progress.",
            )
        elif not outcome.ok:
            self.memory.record_failure(self.step_count, state.map_name, outcome.tool, outcome.summary)

        self._recent_actions.append(f"{outcome.tool}: {outcome.summary.replace('FIELD_LOCKED', 'transient-ui')[:65]}")
        self.log_chat(
            "executor",
            f"{outcome.tool} -> {outcome.summary}",
            detail=(self.order_report if fast_path else order_report_txt) or str(res.data.get("analysis") or ""),
            ms=res.latency_ms,
            tps=res.tokens_per_sec,
            model=res.model,
            prompt_tokens=res.prompt_tokens,
            num_ctx=self.config.ollama_num_ctx,
            truncated=res.truncated,
        )
        with self._lock:
            mid_post = map_id_of(outcome.state.map_group, outcome.state.map_num)
            self._recent_step_logs.append({
                "step": self.step_count,
                "map": outcome.state.map_name,
                "pos": [outcome.state.x, outcome.state.y],
                "explored_pct": len(self.atlas.maps[mid_post].tiles) if mid_post in self.atlas.maps else 0,
                "action": action,
                "summary": outcome.summary,
            })

        if outcome.ok:
            self._consecutive_tool_failures = 0
        else:
            self._consecutive_tool_failures += 1
            if self._consecutive_tool_failures >= 3:
                if len(self.goals.stack) > 1:
                    popped = self.goals.pop()
                    if popped:
                        self.log_chat("goals", f"Watchdog popped failed goal: {popped.objective}")
                self.atlas.clear_working_edge_penalties()
                self.force_replan = True
                self._consecutive_tool_failures = 0

        if self.step_count % 10 == 0:
            self.atlas.decay_penalties()
            pruned_notes = self.memory.notebook.prune_unnecessary_notes(self.step_count, max_age_steps=120)
            if pruned_notes:
                detail = "; ".join(self.memory.notebook.last_pruned[-5:])
                self.log_chat("memory", f"Notebook cleanup: removed {pruned_notes} stale/unnecessary note(s).", detail=detail)
            self.persist_all()
        self._maybe_autosave(outcome.state)

        self._last_state = outcome.state
        self._maybe_autosave(outcome.state)
        self._write_snapshot()
        return {"step": self.step_count, "tool": outcome.tool, "summary": outcome.summary, "ok": outcome.ok}

    def _viable_bench_attackers(self, state: GameStateV2, enemy: Any) -> List[Any]:
        """Healthy bench mons that can actually damage this enemy (avoid feeding L2 mons)."""
        b = state.battle
        active_slots = set()
        if b is not None:
            try:
                active_slots = {int(s) for s in (b.active_own_slots or [])}
            except Exception:
                active_slots = set()
        enemy_level = int(getattr(enemy, "level", 1) or 1)
        out = []
        for p in state.party:
            if p.hp <= 0 or getattr(p, "is_egg", False) or p.slot in active_slots:
                continue
            known, damaging = self._mon_move_profile(p)
            if known and damaging and int(getattr(p, "hp_pct", 0)) >= 30 and p.level >= max(1, enemy_level - 3):
                out.append(p)
        out.sort(key=lambda p: (p.level, p.hp, -p.slot), reverse=True)
        return out

    def _battle_heal_item(self, state: GameStateV2, active: Any) -> Tuple[Optional[int], int]:
        """Best bag HP-healing item for the active Pokemon: (item_id, heal_amount)."""
        if active is None or active.hp >= active.max_hp:
            return None, 0
        best: Optional[Tuple[int, int]] = None  # (heal_amount, item_id)
        for it in list(state.bag.items) + list(state.bag.berry_pouch):
            if int(getattr(it, "qty", 0)) <= 0:
                continue
            nm = str(getattr(it, "name", "") or "").lower()
            amt = 0
            if "max potion" in nm:
                amt = 999
            elif "hyper potion" in nm:
                amt = 200
            elif "super potion" in nm:
                amt = 50
            elif "potion" in nm:
                amt = 20
            elif "fresh water" in nm:
                amt = 50
            elif "soda pop" in nm:
                amt = 60
            elif "lemonade" in nm:
                amt = 80
            elif "moomoo milk" in nm:
                amt = 100
            elif "berry" in nm:
                amt = 10
            if amt > 0 and (best is None or amt > best[0]):
                best = (amt, int(getattr(it, "item_id", 0)))
        if best is None:
            return None, 0
        return best[1], best[0]

    @staticmethod
    def _is_hp_heal_item_name(name: str) -> bool:
        nm = str(name or "").lower()
        return any(k in nm for k in (
            "potion", "fresh water", "soda pop", "lemonade", "moomoo", "oran berry", "sitrus berry",
        ))

    def _is_hp_heal_item_id(self, state: GameStateV2, item_id: Any) -> bool:
        try:
            iid = int(item_id)
        except Exception:
            return False
        for it in list(state.bag.items) + list(state.bag.berry_pouch):
            if int(getattr(it, "item_id", 0) or 0) == iid:
                return self._is_hp_heal_item_name(str(getattr(it, "name", "") or ""))
        return True  # unknown item: treat as HP item conservatively

    def _battle_heal_action(self, state: GameStateV2, registry: ActionRegistry, active: Any) -> Optional[Dict[str, Any]]:
        """Code-selected healing item action for the active Pokemon if the bag has one."""
        if "battle_use_item" not in registry.specs or active is None:
            return None
        iid, _amt = self._battle_heal_item(state, active)
        if iid is None:
            return None
        cand = {"tool": "battle_use_item", "item_id": int(iid), "target_slot": int(active.slot)}
        return cand if registry.validate(cand)[0] else None

    def _fallback_battle_move(self, state: GameStateV2, registry: ActionRegistry) -> Optional[Dict[str, Any]]:
        """First legal non-empty-PP battle move (used to avoid stall/potion loops)."""
        active = self._active_party_mon(state)
        if active is not None:
            for slot in range(1, 5):
                try:
                    if slot > len(active.moves) or active.moves[slot - 1] == "-":
                        continue
                    if slot > len(active.pp) or int(active.pp[slot - 1] or 0) <= 0:
                        continue
                except Exception:
                    continue
                cand = {"tool": "battle_move", "slot": slot}
                if registry.validate(cand)[0]:
                    return cand
        cand = {"tool": "battle_struggle"}
        return cand if registry.validate(cand)[0] else None

    def _battle_safety_override(self, state: GameStateV2, registry: ActionRegistry) -> Optional[Dict[str, Any]]:
        """V15 code-level battle survival policy (works with zero LLM consensus).

        Negative checks (Hugo review): only wild battles may run (never trainers/Safari),
        run attempts are bounded, switch targets must be viable (level >= enemy-3 + damaging
        PP + HP>=30%), potions require a survival estimate and a real bag count.
        """
        if state.ui_screen != "BATTLE_ACTION" or state.battle is None:
            return None
        b = state.battle
        if not b.visible_enemies:
            return None
        enemy = b.visible_enemies[0]
        active = self._active_party_mon(state)
        if active is None:
            return None

        def legal(a: Optional[Dict[str, Any]]) -> bool:
            return bool(a) and registry.validate(a)[0]

        def act(tool: str, **kw: Any) -> Dict[str, Any]:
            return {"tool": tool, **kw}

        try:
            adv = self.advisor.build_advisory(state, trainer_intel=self._active_trainer_intel) or {}
        except Exception:
            adv = {}
        incoming = (adv.get("active_own") or {}).get("incoming_threat") or {}
        ko_risk = str(incoming.get("ko_risk") or "")
        worst_incoming = int(incoming.get("worst_est_dmg_pct") or 0)
        bench_raw = adv.get("bench_matchups") or []
        known, damaging = self._mon_move_profile(active)
        viable = self._viable_bench_attackers(state, enemy)
        any_att = [
            p for p in state.party
            if p.hp > 0 and not getattr(p, "is_egg", False)
            and p.slot not in (b.active_own_slots or [])
            and self._mon_move_profile(p)[1]
        ]
        any_att.sort(key=lambda p: (p.level, p.hp, -p.slot), reverse=True)
        wild = b.battle_type in ("WILD", "DOUBLE_WILD")
        catch_target = False
        try:
            catch_target = bool(self._is_recruit_catch_target(state)) or bool(
                self.battle_plan is not None and getattr(self.battle_plan, "want_catch", False)
            )
        except Exception:
            catch_target = False
        hp_pct = int(getattr(active, "hp_pct", 100))
        enemy_level = int(getattr(enemy, "level", 1) or 1)
        max_hp = max(1, int(getattr(active, "max_hp", 1) or 1))

        def log(kind: str, msg: str) -> None:
            self.log_chat("battle_plan", f"Battle safety (code): {msg}")
            self._record_code_override(kind, msg)

        def run_allowed() -> bool:
            return bool(wild and not catch_target and self._battle_run_attempts < 2 and legal(act("battle_run")))

        def do_run(msg: str) -> Dict[str, Any]:
            self._battle_run_attempts += 1
            log("battle_run", msg)
            return act("battle_run")

        # 1. No damaging moves with PP left: don't spam status moves until faint.
        if known and not damaging:
            switch = act("battle_switch", slot=int(viable[0].slot)) if viable else None
            if legal(switch) and not catch_target:
                log("battle_switch", f"{active.species} has no damaging PP; switching to viable {viable[0].species} L{viable[0].level}.")
                return switch
            if run_allowed():
                return do_run(f"{active.species} has no damaging PP and no viable bench attacker; fleeing wild battle.")
            if any_att and not catch_target and legal(act("battle_switch", slot=int(any_att[0].slot))):
                log("battle_switch", f"{active.species} has no damaging PP; switching to the only damaging bench attacker {any_att[0].species} L{any_att[0].level}.")
                return act("battle_switch", slot=int(any_att[0].slot))
            # Trainer battle with no damaging PP and no viable attacker: there is no path to
            # win, and healing items only stall the blackout forever. Use a legal non-heal
            # move (status/Struggle) and let the battle resolve naturally.
            if not catch_target and not wild:
                fallback = self._fallback_battle_move(state, registry)
                if fallback is not None:
                    log("battle_no_damage_stall", f"{active.species} has no damaging PP and no viable attacker; using a status move instead of stalling with items.")
                    return fallback
            # Catch target / no bench attacker: let the catch window/tactician act; never feed a
            # fainted mon.

        # 2. Wild battle flee when outmatched or the active mon is about to drop.
        if run_allowed():
            outmatched = active.level + 4 < enemy_level
            low_hp = hp_pct <= 30
            ohko_soon = ko_risk == "OHKO_RISK" and hp_pct <= 70
            if outmatched or low_hp or ohko_soon:
                why = "outmatched level" if outmatched else ("low HP" if low_hp else "OHKO risk")
                return do_run(f"fleeing wild battle ({why}: {active.species} L{active.level} {hp_pct}% vs {enemy.species} L{enemy_level}).")

        # 3. Active at KO risk / low HP: viable SAFE_PIVOT -> surviving potion -> wild flee.
        at_risk = (ko_risk == "OHKO_RISK" and hp_pct <= 70) or hp_pct <= 35
        if at_risk:
            viable_slots = {int(p.slot) for p in viable}
            safe_slots = set()
            for e in bench_raw:
                try:
                    if str(e.get("switch_safety", "")) == "SAFE_PIVOT" and str(e.get("best_move", "no_damage_move")) != "no_damage_move":
                        safe_slots.add(int(e.get("slot")))
                except Exception:
                    continue
            pivots = [p for p in viable if p.slot in safe_slots]
            if pivots and not catch_target and legal(act("battle_switch", slot=int(pivots[0].slot))):
                log("battle_switch", f"{active.species} at {hp_pct}% ({ko_risk or 'risk'}); switching to SAFE_PIVOT {pivots[0].species} L{pivots[0].level}.")
                return act("battle_switch", slot=int(pivots[0].slot))
            heal = self._battle_heal_action(state, registry, active) if self._battle_heal_fail_count == 0 else None
            _iid, heal_amt = self._battle_heal_item(state, active)
            heal_pct = (heal_amt / max_hp) * 100.0 if heal_amt else 0.0
            survives = worst_incoming <= 0 or (hp_pct + heal_pct) > worst_incoming + 2
            if heal is not None and survives and hp_pct <= 60:
                log("battle_potion", f"{active.species} at {hp_pct}% ({ko_risk or 'risk'}); using bag healing item (+{int(heal_pct)}% est).")
                return heal
            if run_allowed():
                return do_run(f"{active.species} at {hp_pct}% with no safe pivot/potion; fleeing wild battle.")

        # 4. Proactive potion use at low-ish HP when not at immediate OHKO risk.
        if hp_pct <= 45 and ko_risk != "OHKO_RISK" and self._battle_heal_fail_count == 0:
            heal = self._battle_heal_action(state, registry, active)
            _iid, heal_amt = self._battle_heal_item(state, active)
            heal_pct = (heal_amt / max_hp) * 100.0 if heal_amt else 0.0
            survives = worst_incoming <= 0 or (hp_pct + heal_pct) > worst_incoming + 2
            if heal is not None and survives:
                log("battle_potion", f"{active.species} at {hp_pct}%; using bag healing item proactively.")
                return heal
        return None

    def _best_damaging_move_slot(self, mon: Any, own_battler: Any = None) -> Optional[int]:
        for idx, mid in enumerate(list(getattr(mon, "move_ids", []) or [])):
            if int(mid or 0) <= 0 or idx >= len(getattr(mon, "pp", []) or []):
                continue
            if int(mon.pp[idx] or 0) <= 0:
                continue
            if own_battler is not None:
                try:
                    if int(getattr(own_battler, "disabled_move_id", 0) or 0) == int(mid):
                        continue
                    enc = int(getattr(own_battler, "encored_move_id", 0) or 0)
                    if enc > 0 and enc != int(mid):
                        continue
                except Exception:
                    pass
            mv = self.rom_ref.move_info(int(mid))
            if mv is not None and not bool(getattr(mv, "is_status", False)):
                return idx + 1
        return None

    def _sanitize_battle_action(self, state: GameStateV2, action: Dict[str, Any]) -> Dict[str, Any]:
        """V15: reject tactician switches to a status-only mon while the active mon can attack.

        Live loop: Wartortle (all damaging PP 0) was switched out to Mankey; the tactician
        then switched back to 'safe pivot' Wartortle (can't damage), the code safety switched
        to Mankey again -> ping-pong. A status-only mon is never a useful pivot for offense.
        """
        if not isinstance(action, dict) or not state.in_battle or state.battle is None:
            return action
        if action.get("tool") != "battle_switch":
            if (
                action.get("tool") == "battle_use_item"
                and self._battle_heal_fail_count > 0
                and self._is_hp_heal_item_id(state, action.get("item_id"))
            ):
                fallback = self._fallback_battle_move(
                    state,
                    type("_Reg", (), {"specs": {"battle_move": 1, "battle_struggle": 1},
                                      "validate": lambda self, a: (True, "")})(),
                )
                if fallback is not None:
                    msg = f"previous HP healing item had no effect; using {fallback.get('tool')} instead of repeating it."
                    self.log_chat("battle_plan", f"Battle safety (code): {msg}")
                    self._record_code_override("battle_heal_no_effect", msg)
                    return fallback
            return action
        try:
            slot = int(action.get("slot"))
            tgt = state.party[slot - 1] if 1 <= slot <= len(state.party) else None
        except Exception:
            return action
        if tgt is None:
            return action
        tk, tdmg = self._mon_move_profile(tgt)
        active = self._active_party_mon(state)
        if active is None or active.hp <= 0:
            return action
        ak, admg = self._mon_move_profile(active)
        own_b = state.battle.own_battlers[0] if (state.battle and state.battle.own_battlers) else None
        # Loop break: switching repeatedly inside one battle (pivot ping-pong) never makes
        # progress; after 2 tactical switches, attack/use a move with the active mon instead.
        if self._battle_switch_count >= 2:
            move_slot = self._best_damaging_move_slot(active, own_b)
            if move_slot is None:
                move_slot = next((i + 1 for i, m in enumerate(active.moves) if m != "-" and i < len(active.pp) and active.pp[i] > 0), None)
            if move_slot is not None:
                msg = f"switch loop guard ({self._battle_switch_count} switches this battle): using {active.species} move slot {move_slot} instead of switching."
                self.log_chat("battle_plan", f"Battle safety (code): {msg}")
                self._record_code_override("battle_switch_loop_break", msg)
                return {"tool": "battle_move", "slot": move_slot}
            return action
        if not (tk and not tdmg):
            return action
        if not (ak and admg):
            return action
        move_slot = self._best_damaging_move_slot(active, own_b)
        if move_slot is None:
            return action
        msg = f"refused switch to status-only {tgt.species} (no damaging PP); using {active.species} damaging move slot {move_slot}."
        self.log_chat("battle_plan", f"Battle safety (code): {msg}")
        self._record_code_override("battle_no_status_switch", msg)
        return {"tool": "battle_move", "slot": move_slot}

    def _step_battle(
        self,
        state: GameStateV2,
        pois: SemanticPOISet,
        registry: ActionRegistry,
        intel_events: List[BattleIntelEvent],
        story_sig: str,
    ) -> Dict[str, Any]:
        # Being in a battle is activity; the stuck ledger and the order stall contract must
        # not count battle turns as stuck (a hunt order may legitimately fight a long battle).
        self._last_progress_step = self.step_count
        if self.current_order:
            self._mark_order_progress()

        # V14 modal battle sub-loop: a fainted active Pokemon waiting on the party menu is
        # resolved deterministically in code (highest-level healthy bench mon), never by
        # asking the LLM or leaving an overworld order in control. Zero planner/executor calls.
        mode = self._live_mode(state)
        if mode == "FORCED_SWITCH":
            target = self._pick_forced_switch(state)
            if target is not None:
                self.log_chat(
                    "battle_plan",
                    f"Forced switch (code): sending in slot {target.slot} {target.species} "
                    f"L{target.level} {target.hp}/{target.max_hp}.",
                )
                return self._finish_battle_action(
                    state, pois, {"tool": "battle_switch", "slot": target.slot}, story_sig, 0, 0.0
                )
            if not any(a.get("kind") == "blackout_no_healthy_bench" for a in self._loop_alerts):
                self._add_engine_alert(
                    "blackout_no_healthy_bench",
                    f"FORCED_SWITCH with zero healthy party Pokemon on {state.map_name}; pressing A to resolve blackout",
                )
            for cand in ({"tool": "press", "button": "A"}, {"tool": "press", "button": "B"}):
                if cand["tool"] in registry.specs and registry.validate(cand)[0]:
                    return self._finish_battle_action(state, pois, cand, story_sig, 0, 0.0)

        # V14 generic loop breaker: if the battle screen state has not changed for K steps while
        # actions were applied, force a safe deterministic unstick action for this modal screen.
        threshold = max(1, int(getattr(self.config, "battle_stuck_steps", 3)))
        if self._screen_stuck_steps >= threshold:
            unstick = self._battle_unstick_action(state, registry)
            if unstick is not None:
                self._add_engine_alert(
                    "battle_stuck_unstick",
                    f"screen unchanged {self._screen_stuck_steps} steps in {mode} ({state.ui_screen}); forcing {unstick}",
                )
                self._screen_stuck_steps = 0
                self._stuck_alert_sig = None
                return self._finish_battle_action(state, pois, unstick, story_sig, 0, 0.0)

        # V15 code-level battle survival policy (run/safe switch/potion/no-damaging-PP guard).
        safety = self._battle_safety_override(state, registry)
        if safety is not None:
            return self._finish_battle_action(state, pois, safety, story_sig, 0, 0.0)

        if self._battle_intro_future is not None:
            try:
                plan_ov, act_ov, res_ov = self._battle_intro_future.result(timeout=self.config.ollama_timeout_sec)
                self._battle_intro_future = None
                if plan_ov is not None:
                    self.battle_plan = plan_ov
                    self.diff_watcher.on_plan_revised()
                    self.log_chat("battle_tactician", f"BattlePlan rev#{plan_ov.revision} ({plan_ov.goal}) [overlapped]", detail=plan_ov.thought_summary, ms=res_ov.latency_ms, tps=res_ov.tokens_per_sec, model=res_ov.model, prompt_tokens=res_ov.prompt_tokens)
                    cw = self._catch_window_step(state, pois, registry, story_sig)
                    if cw is not None:
                        return cw
                if act_ov is not None and registry.validate(act_ov)[0]:
                    return self._finish_battle_action(state, pois, act_ov, story_sig, res_ov.latency_ms, res_ov.tokens_per_sec)
            except Exception:
                self._battle_intro_future = None

        # A plan from a previous battle must never leak into a new one.
        if self.battle_plan is not None and self.battle_plan.battle_id != (self._active_battle_id or ""):
            self.battle_plan = None

        # V3.5 Fast-path: zero-choice single-action battle screens & non-choice fainting/EXP text
        if len(registry.specs) == 1:
            sole_tool = next(iter(registry.specs.keys()))
            if sole_tool in ("cancel_switch", "battle_struggle"):
                return self._finish_battle_action(state, pois, {"tool": sole_tool}, story_sig, 0, 0.0)
        if (
            state.ui_screen == "BATTLE_TEXT"
            and "press" in registry.specs
            and not is_choice_prompt(state.dialogue)
            and "what will" not in (state.dialogue or "").lower()
        ):
            return self._finish_battle_action(state, pois, {"tool": "press", "button": "A"}, story_sig, 0, 0.0)

        # V7 Fast-Path: Trivial wild encounters skip LLM when transiting or overleveled
        if (
            state.battle is not None
            and state.battle.battle_type in ("WILD", "DOUBLE_WILD")
            and state.ui_screen == "BATTLE_ACTION"
            and state.battle.visible_enemies
            and state.party
        ):
            aslot = state.battle.active_own_slots[0] if state.battle.active_own_slots else 1
            lead = state.party[max(0, min(len(state.party) - 1, aslot - 1))]
            enemy_lv = state.battle.visible_enemies[0].level
            lv_diff = lead.level - enemy_lv
            gkind = self.goals.active.kind if self.goals.active else "campaign"
            if (
                gkind not in ("train", "recruit")
                and not _wants_wild_battles(self.goals)
                and lv_diff >= 3
                and "battle_run" in registry.specs
            ):
                return self._finish_battle_action(state, pois, {"tool": "battle_run"}, story_sig, 0, 0.0)
            if gkind == "train" and lv_diff >= 4 and "battle_move" in registry.specs:
                best_slot = None
                best_pp = 0
                for idx, mid in enumerate(lead.move_ids):
                    if mid <= 0 or idx >= len(lead.pp) or lead.pp[idx] <= 0:
                        continue
                    mv = self.rom_ref.move_info(mid)
                    if mv and not mv.is_status and lead.pp[idx] > best_pp:
                        best_pp = lead.pp[idx]
                        best_slot = idx + 1
                if best_slot is not None:
                    return self._finish_battle_action(state, pois, {"tool": "battle_move", "slot": best_slot}, story_sig, 0, 0.0)

        # V8: edge-triggered plan revision on KEY EVENTS (switch/faint/HP/status/heal/threshold/failure).
        triggers = self.diff_watcher.check_revision_triggers(
            state, self.battle_plan, intel_events, last_action_was_attack=self._last_battle_action_was_attack
        )
        if triggers or self.battle_plan is None:
            payload = self._build_battle_payload(state, triggers)
            new_plan, action, res = self.router.run_battle_tactician(
                self._active_battle_id or f"b_{self.step_count}", payload, registry, prev_plan=self.battle_plan
            )
            if new_plan is not None:
                self.battle_plan = new_plan
                self.diff_watcher.on_plan_revised()
                self.log_chat("battle_tactician", f"BattlePlan rev#{new_plan.revision} ({new_plan.goal})", detail=new_plan.thought_summary, ms=res.latency_ms, tps=res.tokens_per_sec, model=res.model, prompt_tokens=res.prompt_tokens)
            cw = self._catch_window_step(state, pois, registry, story_sig)
            if cw is not None:
                return cw
            if action is None:
                # Tactician produced no valid action: try the fast executor against whatever plan exists.
                if res.error:
                    self.log_chat("error", f"Battle tactician: {res.error[:140]}", ms=res.latency_ms)
                if self.battle_plan is not None:
                    payload2 = self._build_battle_payload(state, [], compact=True)
                    action2, res2 = self.router.run_battle_executor(
                        self._active_battle_id or f"b_{self.step_count}", payload2, registry, self.battle_plan
                    )
                    if action2 is not None:
                        return self._finish_battle_action(state, pois, action2, story_sig, res2.latency_ms, res2.tokens_per_sec)
                err = res.error or "Battle Tactician returned no legal action."
                return {"step": self.step_count, "error": err}
            return self._finish_battle_action(state, pois, action, story_sig, res.latency_ms, res.tokens_per_sec)

        bp = self.battle_plan
        assert bp is not None

        # Catch window: plan wants this wild Pokemon caught and live facts say any attack
        # would faint it (no safe chip move), or it is already at/below the catch threshold
        # -> throw the ball now instead of honoring a KO move / asking the executor.
        cw = self._catch_window_step(state, pois, registry, story_sig)
        if cw is not None:
            return cw

        # Honour a multi-turn move commitment only while it is still legal.
        if bp.committed_move_slot is not None and bp.commit_until in ("ko", "catch_hp") and bp.commit_turns_left > 0:
            cand = {"tool": "battle_move", "slot": bp.committed_move_slot}
            if registry.validate(cand)[0]:
                bp.commit_turns_left -= 1
                self.log_chat("battle_plan", f"Executing BattlePlan commit: battle_move({bp.committed_move_slot}).")
                return self._finish_battle_action(state, pois, cand, story_sig, 0, 0.0)
            bp.committed_move_slot = None
            bp.commit_turns_left = 0

        # No key event: fast model executes the current plan (V7 used the generic overworld
        # executor prompt here, which is why it kept selecting odd actions mid-battle).
        payload = self._build_battle_payload(state, [], compact=True)
        action, res = self.router.run_battle_executor(
            self._active_battle_id or f"b_{self.step_count}", payload, registry, bp
        )
        if action is None:
            # Executor failed: drop the plan so the next step re-plans with the tactician.
            self.battle_plan = None
            err = res.error or "Battle Executor returned no legal action."
            self.log_chat("error", err, ms=res.latency_ms)
            return {"step": self.step_count, "error": err}
        return self._finish_battle_action(state, pois, action, story_sig, res.latency_ms, res.tokens_per_sec)

    def _catch_window_step(
        self,
        state: GameStateV2,
        pois: SemanticPOISet,
        registry: ActionRegistry,
        story_sig: str,
    ) -> Optional[Dict[str, Any]]:
        """Deterministic bridge from a want_catch plan to a ball throw, from live facts.

        The tactician's turn-1 action is validated against a preview registry at battle
        intro and is often dropped (only its plan/commit survives) — and a plan written as
        want_catch with an OHKO move otherwise attacks until the wild Pokemon faints, so a
        catch never happens. When no legal move can chip the target safely
        (`safe_catch_chip`) or the enemy is already at/below the plan's catch threshold,
        the plan's own intent is to throw a ball now.
        """
        if "battle_catch" not in registry.specs or state.battle is None:
            return None
        self._apply_catch_intent(state)
        ball_ids = [it.item_id for it in state.bag.poke_balls if it.qty > 0]
        if not ball_ids:
            return None
        adv = self.advisor.build_advisory(state, trainer_intel=self._active_trainer_intel)
        act = catch_window_action(self.battle_plan, adv, ball_ids)
        if act is None or not registry.validate(act)[0]:
            return None
        self.log_chat(
            "battle_plan",
            "Catch window: no safe weakening move for this wild Pokemon -> throwing a Poke Ball.",
        )
        return self._finish_battle_action(state, pois, act, story_sig, 0, 0.0)

    def _is_recruit_catch_target(self, state: GameStateV2) -> bool:
        """True when this wild unowned species is a live recruitment opportunity."""
        active = self.goals.active
        if active is None or active.kind != "recruit":
            return False
        b = state.battle
        if b is None or b.battle_type not in ("WILD", "DOUBLE_WILD") or len(b.visible_enemies) != 1:
            return False
        if not any(it.qty > 0 for it in state.bag.poke_balls):
            return False
        sp = b.visible_enemies[0].species
        return bool(sp) and sp not in set(self._owned_species_set(state))

    def _apply_catch_intent(self, state: GameStateV2) -> None:
        """The active recruit prep goal exists to catch a new party member.

        A wild unowned species during a recruiting run is that opportunity. If the
        tactician wrote a non-catch plan ('KO it to clear the path'), the plan is
        self-defeating: make its catch intent explicit so the catch-window bridge throws
        the ball instead of KO'ing the only chance at the recruitment target.
        """
        bp = self.battle_plan
        if bp is None or bp.want_catch or not self._is_recruit_catch_target(state):
            return
        bp.want_catch = True
        if bp.goal in ("win_conserving_hp", "sweep_setup"):
            bp.goal = "weaken_and_catch"
        sp = state.battle.visible_enemies[0].species if state.battle and state.battle.visible_enemies else "?"
        self.log_chat("battle_plan", f"Recruit goal: unowned wild {sp} -> setting want_catch.")

    def _catch_window_action(
        self,
        state: GameStateV2,
        registry: ActionRegistry,
    ) -> Optional[Dict[str, Any]]:
        """The live-fact catch decision (pure): see `_catch_window_step`."""
        if "battle_catch" not in registry.specs or state.battle is None:
            return None
        ball_ids = [it.item_id for it in state.bag.poke_balls if it.qty > 0]
        if not ball_ids:
            return None
        adv = self.advisor.build_advisory(state, trainer_intel=self._active_trainer_intel)
        act = catch_window_action(self.battle_plan, adv, ball_ids)
        if act is None or not registry.validate(act)[0]:
            return None
        return act

    def _finish_battle_action(
        self,
        state: GameStateV2,
        pois: SemanticPOISet,
        action: Dict[str, Any],
        story_sig: str,
        ms: int,
        tps: float,
    ) -> Dict[str, Any]:
        action = self._sanitize_battle_action(state, action)
        self.diff_watcher.update_baseline(state)
        tool = str(action.get("tool") or "")
        if tool == "battle_switch":
            _act = self._active_party_mon(state)
            if _act is not None and _act.hp > 0:
                self._battle_switch_count += 1
        self._last_battle_action_was_attack = False
        if tool == "battle_move" and state.party and state.battle:
            slot = int(action["slot"])
            aslot = state.battle.active_own_slots[0] if state.battle.active_own_slots else 1
            mon = state.party[max(0, min(len(state.party) - 1, aslot - 1))]
            if 1 <= slot <= len(mon.move_ids):
                mv = self.rom_ref.move_info(mon.move_ids[slot - 1])
                self._last_battle_action_was_attack = bool(mv and not mv.is_status)
        if tool == "battle_switch":
            slot = int(action.get("slot") or 1)
            expected = state.party[slot - 1] if 1 <= slot <= len(state.party) else None
            if expected is not None:
                # Watcher verifies on the next battle step that the active species really changed.
                self.diff_watcher.expect_switch(expected.species_id)
            self.diff_watcher.switches_this_enemy.append(slot)

        pre_d = self.cycle.durable_progress_vector(state, self.atlas, self.memory)
        _pre_heal_active = self._active_party_mon(state)
        _pre_heal_hp = int(getattr(_pre_heal_active, "hp", 0) or 0) if _pre_heal_active is not None else 0
        _pre_heal_iid = int(action.get("item_id") or 0) if tool == "battle_use_item" else 0
        def _item_qty(st: GameStateV2, iid: int) -> int:
            try:
                return sum(int(getattr(it, "qty", 0) or 0)
                           for it in list(st.bag.items) + list(st.bag.berry_pouch)
                           if int(getattr(it, "item_id", 0) or 0) == iid)
            except Exception:
                return 0
        _pre_heal_qty = _item_qty(state, _pre_heal_iid) if tool == "battle_use_item" else 0
        outcome = self.executor.execute(action, state, pois, story_sig)
        if tool == "battle_use_item" and _pre_heal_active is not None:
            try:
                post_hp = int(getattr(self._active_party_mon(outcome.state) or _pre_heal_active, "hp", 0) or 0)
                post_qty = _item_qty(outcome.state, _pre_heal_iid)
                consumed = post_qty < _pre_heal_qty
                # Success = the item was actually consumed or active HP rose. Checking
                # consumption avoids a false failure if the enemy's turn lowered HP in the
                # same step. Only HP-heal items feed this counter; status cures are exempt.
                if self._is_hp_heal_item_id(state, _pre_heal_iid) and not consumed and post_hp <= _pre_heal_hp:
                    self._battle_heal_fail_count += 1
                    self.log_chat("battle_plan", f"Battle safety (code): healing item had no effect (HP {_pre_heal_hp}->{post_hp}, qty {_pre_heal_qty}->{post_qty}); no repeat.")
                    self._record_code_override("battle_heal_no_effect", f"healing item no effect (HP {_pre_heal_hp}->{post_hp})")
                elif consumed or post_hp > _pre_heal_hp:
                    self._battle_heal_fail_count = 0
            except Exception:
                self._battle_heal_fail_count += 1
        if tool == "battle_switch" and outcome.ok:
            # Reset only after a successful switch that actually changes the active mon.
            _post_sw = self._active_party_mon(outcome.state)
            if _post_sw is not None and _pre_heal_active is not None and _post_sw.species_id != _pre_heal_active.species_id:
                self._battle_heal_fail_count = 0
        if not outcome.ok:
            self.memory.record_failure(self.step_count, state.map_name, tool, outcome.summary)
            self.diff_watcher.note_action_failure(tool, outcome.summary)
        # Battle turns used to be invisible to the CycleEngine: only the overworld path called
        # record_step. Walking to grass raised steps_without_durable_progress, then a won battle
        # (EXP/money, post_state.in_battle) never reset it, so the very next overworld action hit
        # RECOVERY_BUDGET and Recovery fired claiming the grass "produced no encounters" —
        # pivoting the bot back off the route it had just completed. Feed battle progress in
        # with a non-maskable effect prefix so the battle budget can never mask battle actions.
        post_d = self.cycle.durable_progress_vector(outcome.state, self.atlas, self.memory)
        rep = self.cycle.record_step(
            pre_state=state,
            post_state=outcome.state,
            effect_key=f"battle:{tool}",
            pre_d=pre_d,
            post_d=post_d,
            action_ok=outcome.ok,
        )
        if rep.durable_progress:
            self._stuck_soft_used = -1
            self._stuck_hard_used = -1
            self._recovery_failures = 0
        self._last_progress_step = self.step_count
        self._recent_actions.append(f"{outcome.tool}: {outcome.summary[:60]}")
        self.log_chat("battle_exec", f"{outcome.tool} -> {outcome.summary}", ms=ms, tps=tps)
        self._update_screen_progress(outcome.state, action_applied=True)
        self._last_state = outcome.state
        self._write_snapshot()
        return {"step": self.step_count, "tool": outcome.tool, "summary": outcome.summary, "ok": outcome.ok}

    def _strategist_due(self) -> bool:
        """V9: Supervisor runs much more often: periodic cycle, plus immediately after an order
        is reported done/blocked, on events (force_replan), or when there is no current order."""
        if self.force_replan or self.goals.active is None or not self.current_order:
            return True
        if self.order_status in ("done", "blocked"):
            return True
        every = max(1, int(self.config.strategist_every_steps))
        if every <= 1:
            return True
        return self.step_count % every == 0

    def _record_order_report(self, data: Dict[str, Any]) -> str:
        """Store the Executor's report on the Supervisor's current order; return the status."""
        status = str(data.get("order_status") or "").strip().lower()
        if status not in ("done", "working", "blocked"):
            status = "working"
        report = clean_model_text(data.get("order_report")).strip()[:140]
        self.order_status = status
        self.order_report = report
        if report:
            self._order_reports.append(f"step {self.step_count}: {status} — {report}")
        return status

    def _request_strategist_async(self, state: GameStateV2, pois: SemanticPOISet, trigger: str) -> None:
        """Legacy V9 hook: now just wakes the continuous V10 Supervisor thread."""
        self._publish_strategist_observation(state, pois)
        self._notify_strategist(trigger)

    def _run_strategist(self, state: GameStateV2, pois: SemanticPOISet, trigger: str) -> None:
        payload = self._build_strategist_payload(state, pois, trigger)
        res = self.router.run_campaign_strategist(payload)
        if not res.ok or not res.data:
            self.log_chat("error", f"Strategist failed: {(res.error or 'no data')[:140]}", ms=res.latency_ms)
            return
        if res.ok and res.data:
            self._apply_strategist_result(res.data, map_name=state.map_name)
            self.log_chat(
                "strategist",
                f"Goal: {self.goals.active.objective if self.goals.active else 'updated'}",
                detail=self.goals.last_analysis,
                ms=res.latency_ms,
                tps=res.tokens_per_sec,
                model=res.model,
                prompt_tokens=res.prompt_tokens,
                num_ctx=self.config.ollama_num_ctx,
                truncated=res.truncated,
            )

    def _run_recovery(self, state: GameStateV2, pois: SemanticPOISet) -> bool:
        payload = self._build_strategist_payload(state, pois, trigger="v3_cycle_or_budget_recovery")
        payload["recent_actions"] = list(self._recent_actions)
        if self.cycle.steps_without_durable_progress >= 1:
            payload["loop_warning"] = (
                f"{self.cycle.steps_without_durable_progress} actions without durable progress; the previous approach failed."
            )
        res = self.router.run_recovery_strategist(payload)
        self._last_recovery_step = self.step_count
        heal_protected = self._heal_goal_protected(state)
        if res.ok and res.data:
            if res.data.get("pop_top_goal") and len(self.goals.stack) > 1:
                # Never let a Recovery pivot pop a heal goal while the party still needs healing:
                # the walk to the center itself trips the no-progress streak, and the pivot then
                # sent the bot back out with every attacking move at 0 PP.
                if not heal_protected:
                    self.goals.pop()
            npg = res.data.get("new_prep_goal")
            if isinstance(npg, dict) and npg.get("objective") and not heal_protected:
                self.goals.set_level(
                    GoalItem(
                        level="L1_PREP",
                        kind=str(npg.get("kind") or "explore"),
                        objective=self._clean_advice(str(npg["objective"]))[:220],
                        target_map=str(npg.get("target_map") or ""),
                        completion_condition=_prep_condition(str(npg.get("kind") or "explore"), str(npg.get("completion_condition") or "custom")),
                        created_step=self.step_count,
                        ttl_steps=35,
                    )
                )
            if res.data.get("tactical_advice"):
                self.goals.tactical_advice = self._clean_advice(str(res.data["tactical_advice"]))[:400]
            nops = res.data.get("notebook_ops")
            if isinstance(nops, dict):
                changes = self.memory.notebook.apply_ops(nops, location=state.map_name, step=self.step_count)
                if changes:
                    self.log_chat("memory", f"Notes: {', '.join(changes[:4])}")
            self.memory.notebook.purge_control_notes()
            self.cycle.on_recovery_pivot()
            self.atlas.clear_working_edge_penalties()
            self._clear_order("stalled", state)
            self._notify_strategist("recovery")
            self._recovery_failures = 0
            self.log_chat(
                "recovery",
                f"Recovery pivot: {res.data.get('root_cause', '')}",
                res.data.get("analysis", ""),
                res.latency_ms,
                res.tokens_per_sec,
                model=res.model,
                prompt_tokens=res.prompt_tokens,
                num_ctx=self.config.ollama_num_ctx,
                truncated=res.truncated,
            )
            return True

        # V8: recovery LLM down/timed out. V7 just returned without changing anything, so the
        # same masked state re-entered recovery every step forever. Pivot deterministically.
        self.cycle.on_recovery_pivot()
        self.atlas.clear_working_edge_penalties()
        self.goals.tactical_advice = ""
        self.goals.last_analysis = ""
        if len(self.goals.stack) > 1:
            self.goals.pop()
        self.memory.notebook.purge_control_notes()
        self._clear_order("stalled", state)
        self._notify_strategist("recovery")
        self._recovery_failures += 1
        self.log_chat(
            "recovery",
            f"Recovery LLM unavailable ({(res.error or 'no data')[:120]}); deterministic pivot applied.",
            ms=res.latency_ms,
        )
        return False

    def _check_stuck_ledger(self, state: GameStateV2) -> bool:
        """V8 progress ledger. Two levels, both live-state driven:
        soft: N steps without durable progress -> drop stale plan/advice/masks and force replan.
        hard: still stuck -> reload the autosave snapshot (rollback) and clear the goal stack to L0.
        Returns True when the emulator state was rolled back."""
        if not state.in_game or self.step_count <= 0:
            return False
        # Whiteout is a legitimate recovery (respawn at Center + heal): never count it stuck.
        if state.party and all(p.hp <= 0 for p in state.party if not getattr(p, "is_egg", False)):
            self._last_progress_step = self.step_count
            return False
        stuck = self.step_count - self._last_progress_step
        if stuck >= self.config.stuck_soft_steps and self._stuck_soft_used != self._last_progress_step:
            self._stuck_soft_used = self._last_progress_step
            self.goals.tactical_advice = ""
            self.goals.last_analysis = ""
            if len(self.goals.stack) > 1 and not self._heal_goal_protected(state):
                self.goals.pop()
            self.memory.notebook.purge_control_notes()
            self.cycle.on_recovery_pivot()
            self.atlas.clear_working_edge_penalties()
            self._clear_order("stalled", state)
            self._notify_strategist("recovery")
            self.log_chat("recovery", f"Progress ledger: {stuck} steps without durable progress; plan, goals and masks reset.")
        if stuck >= self.config.stuck_hard_steps and self._stuck_hard_used != self._last_progress_step:
            self._stuck_hard_used = self._last_progress_step
            if bool(getattr(self.config, "stuck_hard_rollback", False)):
                ok = False
                save_path = self.config.autosave_path
                try:
                    if save_path and save_path.exists():
                        ok = bool(self.bus.load_state(str(save_path)))
                except Exception:
                    ok = False
                if ok:
                    self.cycle.on_recovery_pivot()
                    self.goals.clear_prep_and_below()
                    self.goals.tactical_advice = ""
                    self.goals.last_analysis = ""
                    self.memory.notebook.purge_control_notes()
                    self._on_game_state_reloaded()
                    self.force_replan = True
                    self._recovery_failures = 0
                    self._last_progress_step = self.step_count
                    self.log_chat("recovery", f"Progress ledger: {stuck} steps stuck; rolled back to last autosave.")
                    return True
            # V15 structural policy: a hard-stuck ledger must NEVER reload the game save.
            # Reloading rolled back progress/pre-battle state and recreated death loops
            # (it also replaced a natural whiteout-respawn-and-heal). Instead reset the
            # bot's plan/order ledgers and keep playing the live game; urgent healing is
            # handled by `_party_heal_urgent`/`_auto_heal_override` from live RAM.
            self.cycle.on_recovery_pivot()
            self.atlas.clear_working_edge_penalties()
            self.goals.clear_prep_and_below()
            self.goals.tactical_advice = ""
            self.goals.last_analysis = ""
            self.memory.notebook.purge_control_notes()
            self._on_game_state_reloaded()
            self.force_replan = True
            self._recovery_failures = 0
            self._last_progress_step = self.step_count
            self.log_chat("recovery", f"Progress ledger: {stuck} steps stuck; reset plan/order without reloading the game (no rollback).")
        return False

    def _write_snapshot(self) -> None:
        try:
            self.config.state_dir.mkdir(parents=True, exist_ok=True)
            out = self.config.state_dir / "game_snapshot.json"
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.get_live_state(), indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, out)
        except OSError:
            pass

    def get_live_state(self) -> Dict[str, Any]:
        with self._lock:
            st = self._last_state
            return {
                "step": self.step_count,
                "paused": self.paused,
                "in_game": st.in_game if st else False,
                "in_battle": st.in_battle if st else False,
                "ui_screen": st.ui_screen if st else "BOOT",
                "map_name": st.map_name if st else "",
                "pos": [st.x, st.y] if st else [0, 0],
                "badges": st.progression.badges if st else [],
                "money": st.progression.money if st else 0,
                "party": [
                    {
                        "slot": p.slot,
                        "species_id": p.species_id,
                        "species": p.species,
                        "nickname": p.nickname,
                        "level": p.level,
                        "hp": p.hp,
                        "max_hp": p.max_hp,
                        "hp_pct": p.hp_pct,
                        "status": p.status_code,
                        "moves": [f"{m}({pp}/{mp})" for m, pp, mp in zip(p.moves, p.pp, p.max_pp) if m != "-"],
                    }
                    for p in (st.party if st else [])
                ],
                "goal_stack": self.goals.to_dict(),
                "roster_plan": self.roster.to_dict(),
                "long_term_goals": list(self.long_term_goals),
                "long_term_focus": self.long_term_focus,
                "current_order": self.current_order,
                "order_status": self.order_status,
                "order_report": self.order_report,
                "battle_plan": self.battle_plan.to_dict() if self.battle_plan else None,
                "atlas_maps_discovered": len(self.atlas.maps),
                "remembered_trainers": len(self.memory.trainers),
                "recent_losses": self.memory.recent_losses(3),
                "chat": [c.to_dict() for c in list(self._chat_log)[-30:]],
            }
