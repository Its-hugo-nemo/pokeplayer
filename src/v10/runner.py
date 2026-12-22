"""V10 single-writer task runner.

The runner is the only object that reads RAM, picks a task, executes a skill
step and writes persistent state.  It has no supervisor thread, no override
methods and no LLM calls in the hot loop: one state, one ledger, one task.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .ledger import ProgressLedger, V10MemoryReader
from .loopguard import GuardDecision, LoopGuard, durable_fingerprint
from .memory import GOAL_IDS, ModelMemory, commander_digest, goal_for_task
from .planner import Planner, Task, party_needs_healing
from .skills import BattleSkill, SkillContext, SkillOutcome, build_skill
from .world import World

_CLOSE_MENU_SCREENS = ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN")
# Stale gStringVar4 text the FRLG PC leaves on screen while its menu/box UI is
# open (diagnosis: live step ~67590 "Which PC should be accessed?" / "Accessed
# BILL's PC." / "POKeMON Storage System opened." with the storage main menu up).
_PC_SCREEN_TEXT_RE = re.compile(
    r"(booted up the pc|which pc should be accessed|accessed .{0,24}'?s pc"
    r"|storage system opened|continue box operations|exit from the box)",
    re.IGNORECASE,
)
# Goal rotation: at the 30-minute cap the model chooses its own next goal
# (canonical or custom) from the remaining candidates; there is no fixed order.
# Maintenance tasks are not dropped and do not consume/progress a goal.
_GOAL_ROTATION_NEUTRAL_KINDS = {"heal", "restock", "shop", "quest"}
_CHOICE_TOKEN_RE = re.compile(
    r"\b(?:yes|no|buy|sell|learn|forget|delete|withdraw|deposit|nickname|switch|choose|which|about to use|will you)\b",
    re.IGNORECASE,
)
_CHOICE_MENU_RE = re.compile(
    r"(?:\byes\b.*\bno\b|\bbuy\b.*\bsell\b|\bwithdraw\b.*\bdeposit\b)",
    re.IGNORECASE | re.DOTALL,
)
SETTLE_READS = 3
SETTLE_MAX_FRAMES = 20
TEXTBOX_SETTLE_MAX_FRAMES = 75
MAX_TEXTBOX_DRY_A = 8


def _screen_settle_sig(state: GameStateV2) -> Tuple[str, str]:
    """Return the screen-settle signature; includes dialogue for BATTLE_TEXT."""
    if state.ui_screen == "BATTLE_TEXT":
        return (state.ui_screen, state.dialogue or "")
    return (state.ui_screen, "")


@dataclass
class TickResult:
    step: int
    status: str
    detail: str = ""
    task: Optional[str] = None
    skill: Optional[str] = None
    action_key: str = ""
    stalled: bool = False
    ledger: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step, "status": self.status, "detail": self.detail,
            "task": self.task, "skill": self.skill, "action_key": self.action_key,
            "stalled": self.stalled, "ledger": self.ledger,
        }


class EngineV10:
    def __init__(
        self,
        bus: Any,
        decoder: Any = None,
        driver: Any = None,
        world: Optional[World] = None,
        planner: Optional[Planner] = None,
        rom_ref: Any = None,
        symbols: Any = None,
        state_dir: Optional[Path | str] = None,
        checkpoint_every: int = 100,
        max_same_action: int = 2,
        max_no_progress_steps: int = 8,
        commander: Any = None,
        memory: Optional[ModelMemory] = None,
        commander_threaded: bool = False,
        commander_wait_sec: float = 120.0,
        commander_publish_every: int = 10,
    ) -> None:
        from ..config import V2Config, V3Config
        from ..frame_driver import FrameDriver
        from ..ram_decoder import FairPlayRAMDecoder

        self.bus = bus
        self.rom_ref = rom_ref if rom_ref is not None else getattr(decoder, "rom_ref", None)
        if decoder is None:
            if symbols is None:
                from ..symbols import SymbolRegistry
                cfg_sym = V3Config().sym_path
                symbols = SymbolRegistry(cfg_sym if cfg_sym.exists() else None)
            if self.rom_ref is None:
                cfg = V3Config()
                from ..rom_ref import RomSpeciesRef
                self.rom_ref = RomSpeciesRef(rom_path=cfg.rom_path,
                                             map_groups_path=cfg.map_groups_path,
                                             symbols=symbols)
            decoder = FairPlayRAMDecoder(bus, self.rom_ref, symbols=symbols)
        self.decoder = decoder
        self.symbols = symbols or getattr(decoder, "symbols", None)
        self.driver = driver if driver is not None else FrameDriver(bus, decoder, V2Config())
        self.world = world or World.load()
        self.planner = planner or Planner(self.world)
        self.memory_reader = V10MemoryReader(bus, self.symbols) if self.symbols is not None else None
        self.guard = LoopGuard(max_same_action=max_same_action, max_no_progress_steps=max_no_progress_steps)
        self.ctx = SkillContext(self.driver, self.world, self.rom_ref, self.guard)
        self.state_dir = Path(state_dir) if state_dir else None
        self.checkpoint_every = int(checkpoint_every)

        self.step_count = 0
        self.ledger: Optional[ProgressLedger] = None
        self.active_task: Optional[Task] = None
        self.active_skill: Any = None
        self.active_battle: Optional[BattleSkill] = None
        self.recent_outcomes: Deque[Dict[str, Any]] = deque(maxlen=64)
        self._prev_in_battle = False
        self._prev_ledger_fp: Any = None
        self._prev_screen_sig: Optional[Tuple[str, str]] = None
        self._prev_state_fp: Optional[str] = None
        self._last_checkpoint_step = -10 ** 9
        self._stall_alerts = 0
        self._choice_probe_a = False
        self._overworld_no_change_presses = 0
        self._battle_text_no_change_presses = 0
        self._battle_escape_count = 0
        self._textbox_stall_rounds = 0
        self._other_menu_ticks = 0
        self._pending_failure: Optional[Dict[str, Any]] = None
        self._loaded_ledger_persist: Optional[Dict[str, Any]] = None
        # Idle recovery: when retry cooldown + macro gate block every candidate the
        # engine used to idle "no runnable task" forever (MtMoon_B2F 0 Poke Balls
        # dead end, 19:21 local).  Each idle pass lifts the gates on ONE blocked
        # candidate, rotating through them, so the bot always has something to try.
        self._recovery_cursor = 0
        self._recovery_left = self.RECOVERY_BUDGET
        self._recovery_pick = False
        self._last_raw_candidates: List[Task] = []

        # Commander: the local model is the ONLY chooser of the next order.
        # `memory` holds the validated plan layer + code-owned macro tracker; the
        # commander object (src/v10/commander.py) turns a digest into a Proposal.
        self.commander = commander
        self.memory: ModelMemory = memory if memory is not None else ModelMemory.load(self.state_dir)
        self._commander_threaded = bool(commander_threaded and commander is not None)
        self._commander_wait_sec = float(commander_wait_sec)
        self._commander_publish_every = max(1, int(commander_publish_every))
        self._decision_seq = 0                 # monotonic context version (per committed order)
        self._last_committed_key = ""
        self._commander_notes: List[str] = []  # patch errors fed back to the model
        try:
            if hasattr(self.memory, "ensure_goal_focus_clock") and self.memory.ensure_goal_focus_clock():
                self.memory.save(self.state_dir)
        except Exception:
            pass
        self.commander_state: Dict[str, Any] = {}
        self.commander_history: Deque[Dict[str, Any]] = deque(maxlen=48)
        self._cmd_lock = threading.Lock()
        self._cmd_digest: Optional[Dict[str, Any]] = None
        self._cmd_request_sig: Any = None
        self._cmd_request_epoch = 0
        self._cmd_done_sig: Any = None
        self._cmd_last_published_sig: Any = None
        self._cmd_proposal: Optional[Dict[str, Any]] = None
        self._cmd_stop = threading.Event()
        self._cmd_thread: Optional[threading.Thread] = None
        # Global stuck watchdog: detects repeated normalized tick signatures over a
        # rolling window (periodic A-mash loops alternate running/stalled details, so
        # consecutive-only counters miss them), forces a safe B-out and drops the
        # stuck order, then lets the model choose a different executable candidate.
        self._recent_tick_sigs: Deque[Tuple[Any, ...]] = deque(maxlen=32)
        self._watchdog_cooldown_until = 0
        self._watchdog_events = 0
        self._watchdog_progress_fp: Any = None
        # 30-minute wide snapshot: durable-state fingerprint over wall clock, so a
        # loop that keeps changing its tick signatures (or idles between orders of
        # alternating shapes) still shows "no durable progress for N minutes".
        self._wide_snap_next_ts = 0.0
        self._wide_snap_history: List[Dict[str, Any]] = []
        self._wide_loop_streak = 0
        if self.state_dir:
            lp = self.state_dir / "v10_ledger.json"
            if lp.exists():
                try:
                    self._loaded_ledger_persist = json.loads(lp.read_text())
                except Exception:
                    self._loaded_ledger_persist = None
            # The step clock must continue across a restart: persisted macro
            # cooldowns and lesson expiry are measured in steps, and a reset to 0
            # gates every candidate for thousands of idle ticks (route2 idle at
            # 18:04 UTC: "no runnable task" for minutes after resume).
            if isinstance(self._loaded_ledger_persist, dict):
                try:
                    self.step_count = max(self.step_count, int(self._loaded_ledger_persist.get("saved_step", 0) or 0))
                except (TypeError, ValueError):
                    pass
            try:
                self.memory.rebase_step_clock(self.step_count)
            except Exception:
                pass
            self._restore_checkpoint_counters()

    def _restore_checkpoint_counters(self) -> None:
        """Restore guard retry/step counters saved with the last checkpoint.

        A resume that loses the skill program counter restarts the same task
        and re-fails in the same way. The ledger savestate is authoritative
        for game facts; this restores only the runner's own counters.
        """
        if not self.state_dir:
            return
        latest = self.state_dir / "checkpoints" / "latest.json"
        if not latest.exists():
            return
        try:
            meta = json.loads(latest.read_text())
        except Exception:
            return
        if not isinstance(meta, dict):
            return
        self.guard.restore(meta.get("guard") or {})
        self._pending_failure = meta.get("pending_failure")

    # ----- state -----------------------------------------------------------
    def _read_extra(self, state: GameStateV2) -> Dict[str, Any]:
        extra: Dict[str, Any] = {}
        if self.memory_reader is not None:
            try:
                extra = self.memory_reader.read()
            except Exception:
                extra = {}
        encounter_started = bool(
            state.in_battle and state.battle is not None
            and state.battle.battle_type == "WILD" and not self._prev_in_battle
        )
        extra["encounter_started"] = encounter_started
        return extra

    def _state_fp(self, state: GameStateV2, ledger: ProgressLedger) -> str:
        party = tuple((p.species_id, p.level, p.hp, p.max_hp, p.status_code, tuple(p.pp)) for p in state.party)
        enemy = ""
        if state.battle is not None and state.battle.visible_enemies:
            e = state.battle.visible_enemies[0]
            enemy = f"{e.species_id}:{e.level}:{e.hp_pct}:{e.status_code}"
        return "|".join([
            state.ui_screen, state.map_name, f"{state.x},{state.y}", str(state.field_locked),
            (state.dialogue or "")[:80], str(party)[:400], enemy,
            str(len(ledger.badges)), str(ledger.money), str(len(ledger.defeated_trainers)),
            str(len(ledger.owned_species)),
        ])

    def _observe(self) -> Tuple[GameStateV2, ProgressLedger]:
        state = self.decoder.read_state()
        extra = self._read_extra(state)
        prev = self.ledger
        ledger = ProgressLedger.from_state(state, self.world, extra=extra, previous=prev)
        if self._loaded_ledger_persist is not None and prev is None:
            ledger.restore_persist(self._loaded_ledger_persist)
        ledger.step = self.step_count
        # Track last wild species for reporting.
        if state.in_battle and state.battle is not None and state.battle.battle_type == "WILD" and state.battle.visible_enemies:
            ledger.last_wild_species = int(state.battle.visible_enemies[0].species_id)
        return state, ledger

    # ----- helpers ---------------------------------------------------------
    def _drop_task(self, reason: str, fail: bool = True, required_state: str = "",
                   failure_reason: str = "", state_fp: str = "") -> GuardDecision:
        """End the active task.

        On failure this records a typed failure ``{reason, required_state}``
        keyed on the current state fingerprint; it never bans the task. The
        planner inserts the prerequisite and may retry the task later. Returns
        the guard decision so callers can emit the paused diagnostic.
        """
        decision = GuardDecision(True)
        if self.active_task is not None:
            if fail:
                decision = self.guard.record_task_failure(
                    self.active_task.key,
                    reason=failure_reason or reason,
                    required_state=required_state,
                    condition_fp=state_fp,
                )
                self._pending_failure = {
                    "task": self.active_task.key,
                    "reason": failure_reason or reason,
                    "required_state": required_state,
                    "detail": reason,
                    "paused": not decision.allow,
                }
                if not decision.allow:
                    self.record_outcome({
                        "event": "task_paused", "task": self.active_task.label,
                        "reason": reason, "required_state": required_state,
                        "diagnostic": True,
                    })
            else:
                self.guard.clear_task_failure(self.active_task.key)
            self.record_outcome({"event": "task_end", "task": self.active_task.label, "reason": reason, "ok": not fail})
            if self.memory is not None and self.ledger is not None:
                try:
                    key = self.active_task.key
                    outcome = "ok" if not fail else (failure_reason or reason or "failed")[:48]
                    self.memory.record_attempt(key, self.ledger, self.step_count,
                                               outcome=outcome, reason=str(reason)[:80])
                    self.memory.save(self.state_dir)
                except Exception:
                    pass
        self.active_task = None
        self.active_skill = None
        self.active_battle = None
        self.guard.reset_for_new_task()
        return decision

    def record_outcome(self, row: Dict[str, Any]) -> None:
        row.setdefault("step", self.step_count)
        row.setdefault("ts", __import__("time").time())
        self.recent_outcomes.append(row)

    def save_persist(self) -> None:
        if not self.state_dir or self.ledger is None:
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        out = self.ledger.persist_dict()
        out["saved_step"] = self.step_count
        out["guard"] = self.guard.snapshot()
        (self.state_dir / "v10_ledger.json").write_text(json.dumps(out, indent=1))

    def maybe_checkpoint(self, state: GameStateV2) -> Optional[str]:
        """Checkpoint only on a stable overworld screen; payload = ledger + task."""
        if not self.state_dir:
            return None
        if not (state.in_game and state.ui_screen == "OVERWORLD" and not state.field_locked and not state.in_battle):
            return None
        if self.step_count - self._last_checkpoint_step < self.checkpoint_every:
            return None
        self._last_checkpoint_step = self.step_count
        ck_dir = self.state_dir / "checkpoints"
        ck_dir.mkdir(parents=True, exist_ok=True)
        ss_path = ck_dir / f"v10_{self.step_count}.ss1"
        saved = False
        try:
            saved = bool(self.bus.save_state(str(ss_path)))
        except Exception:
            saved = False
        meta = {
            "step": self.step_count,
            "savestate": str(ss_path) if saved else None,
            "screen": state.ui_screen,
            "map": state.map_name,
            "pos": [state.x, state.y],
            "ledger": self.ledger.persist_dict() if self.ledger else {},
            "task": self.active_task.key if self.active_task else None,
            "skill": type(self.active_skill).__name__ if self.active_skill else None,
            # Program counter + retry counters: a resume that loses them
            # restarts the same task instead of continuing its program.
            "program_counter": self.guard.task_steps,
            "guard": self.guard.snapshot(),
            "pending_failure": self._pending_failure,
        }
        (ck_dir / "latest.json").write_text(json.dumps(meta, indent=1))
        # Keep the newest 5 checkpoints.
        files = sorted(ck_dir.glob("v10_*.ss1"), key=lambda p: p.stat().st_mtime)
        for old in files[:-5]:
            try:
                old.unlink()
            except OSError:
                pass
        self.save_persist()
        return str(ck_dir / "latest.json")

    def _settle_screen(
        self, state: GameStateV2, max_frames: int = SETTLE_MAX_FRAMES
    ) -> Tuple[bool, GameStateV2]:
        """Wait for ui_screen (and dialogue on BATTLE_TEXT) to persist for SETTLE_READS reads.

        Why: the RAM decoder can emit transient BATTLE_TEXT or transitional menu
        frames while a menu opens or closes over several frames. Acting on a
        1-frame blip sends A into the next menu or stalls LoopGuard.

        RAM postcondition / observable: ``SETTLE_READS`` (3) consecutive
        ``read_state()`` calls separated by frame advances yield the same
        ``(ui_screen, dialogue if BATTLE_TEXT else "")`` signature without
        pressing any button.
        """
        last_sig: Optional[Tuple[str, str]] = None
        streak = 0
        reads = 0

        def _is_settled(st: GameStateV2) -> bool:
            nonlocal last_sig, streak, reads
            reads += 1
            sig = _screen_settle_sig(st)
            if sig == last_sig:
                streak += 1
            else:
                last_sig = sig
                streak = 1
            return streak >= SETTLE_READS

        ok, settled_state = self.driver.wait_until(_is_settled, max_frames=max_frames, poll_every_frames=1)
        # Fallback for minimal test stubs whose wait_until invokes the predicate
        # only once without stepping frames.
        if not ok and reads == 1:
            for _ in range(SETTLE_READS - 1):
                settled_state = self.decoder.read_state()
                ok = _is_settled(settled_state)
                if ok:
                    break
        return ok, settled_state

    def _settle_dialogue_change(
        self, st: GameStateV2, before: Tuple[str, str], max_frames: int = TEXTBOX_SETTLE_MAX_FRAMES
    ) -> Tuple[bool, GameStateV2]:
        """Allow text-box dialogue to finish printing after an A press.

        Why: in Gen 3, pressing A on overworld narration or BATTLE_TEXT can take
        60-90 frames before the text buffer or ui_screen updates; checking only
        the immediate frame causes false dry-press counts and LoopGuard stalls.

        RAM postcondition / observable: ``(ui_screen, dialogue) != before`` on
        the initial post-tap state or within ``max_frames`` of ``wait_until``.
        """
        if (st.ui_screen, st.dialogue or "") != before:
            return True, st
        ok, st2 = self.driver.wait_until(
            lambda s: (s.ui_screen, s.dialogue or "") != before,
            max_frames=max_frames,
            poll_every_frames=1,
        )
        return ok, st2

    def _record_textbox_dry_press(
        self,
        counter_attr: str,
        st: GameStateV2,
        screen: str,
        skill_name: str,
        action_key: str,
        *,
        stalled_action_key: str,
        stalled_detail_prefix: str,
        running_detail_prefix: str,
        task: Optional[str] = None,
    ) -> TickResult:
        """Increment a text-box dry-press counter and stall once (then re-arm) at MAX_TEXTBOX_DRY_A.

        Why: a text box that ignores A for MAX_TEXTBOX_DRY_A consecutive long
        settles should surface one ``stalled`` tick and immediately reset the
        counter so the next tick can attempt A again instead of latching.

        RAM postcondition / observable: counter increments when
        ``(ui_screen, dialogue)`` is unchanged after ``TEXTBOX_SETTLE_MAX_FRAMES``,
        resets to 0 at ``MAX_TEXTBOX_DRY_A``, and emits ``status="stalled"`` once.
        """
        count = getattr(self, counter_attr) + 1
        if count >= MAX_TEXTBOX_DRY_A:
            setattr(self, counter_attr, 0)
            rounds = self._textbox_stall_rounds + 1
            if rounds >= self.MAX_TEXTBOX_STALL_ROUNDS:
                # Bounded: a text box that ignores A must not re-arm forever.
                # Three full rounds -> drop the task and press B once.
                self._textbox_stall_rounds = 0
                if self.active_task is not None:
                    try:
                        self._drop_task(
                            f"textbox unresponsive after {rounds * count} A presses ({screen})",
                            fail=True, failure_reason="watchdog_stuck",
                            state_fp=self._state_fp(st, self.ledger) if self.ledger else "")
                    except Exception:
                        pass
                try:
                    _, st = self.driver.tap_button("B", max_frames=45)
                except Exception:
                    pass
                return self._tick_tail(
                    st, "stalled",
                    f"{stalled_detail_prefix} after {rounds * count} A presses ({screen}); task dropped",
                    skill_name, action_key=stalled_action_key, progress=False,
                    extra_checkpoint=True, task=task,
                )
            self._textbox_stall_rounds = rounds
            return self._tick_tail(
                st, "stalled",
                f"{stalled_detail_prefix} after {count} A presses ({screen})",
                skill_name, action_key=stalled_action_key, progress=False,
                extra_checkpoint=False, task=task,
            )
        setattr(self, counter_attr, count)
        return self._tick_tail(
            st, "running",
            f"{running_detail_prefix} ({count}/{MAX_TEXTBOX_DRY_A})",
            skill_name, action_key=action_key, progress=False,
            extra_checkpoint=False, task=task,
        )

    @staticmethod
    def _dialogue_is_choice(text: str) -> bool:
        """Return True only for explicit choice/menu prompts (read-only RAM dialogue check).

        A bare '?' in rhetorical NPC narration must not classify as a choice prompt;
        requires an explicit choice token AND either a trailing '?' or an explicit
        menu-pair prompt, excluding battle move prompts ('what will ... do?').
        """
        low = (text or "").strip().lower()
        if not low or "what will" in low:
            return False
        if not _CHOICE_TOKEN_RE.search(low):
            return False
        return low.endswith("?") or bool(_CHOICE_MENU_RE.search(low))

    def _handle_naming(self, state: GameStateV2) -> TickResult:
        """Drive the Gen 3 naming keyboard to a computer-chosen name (also reached mid-battle:
        the caught-mon nickname prompt keeps the in-battle flag set)."""
        try:
            if getattr(state, "naming_screen_type", "") == "POKEMON":
                from ..nicknames import pick_computer_nickname, used_names_from_state
                name = pick_computer_nickname(used_names_from_state(state), self.step_count)
            else:
                name = "RED" if getattr(state, "naming_screen_type", "") == "PLAYER" else "BLUE"
            res = self.ctx.fsm("naming").enter_name(name)
        except Exception as exc:
            return TickResult(self.step_count, "failed", f"naming error: {exc}", skill="naming")
        return self._tick_tail(res.state, "done" if res.ok else "failed", res.detail, "naming",
                               action_key=f"naming:{name}", progress=res.ok, extra_checkpoint=False)

    def _escape_stray_menu(self, state: GameStateV2, max_taps: int = 10) -> Tuple[GameStateV2, bool]:
        """Back out stray overworld menus (party, TM Case, bag) to unlocked OVERWORLD.

        Each B tap is followed by a settle wait. Raw B taps at 60-frame spacing
        bounced OTHER_MENU -> BAG_MENU -> OTHER_MENU without converging, so the old
        party-menu branch stopped at OTHER_MENU and the next tick's A re-opened the
        party menu (live wedge: field TM Case open after teaching HM01 Cut).
        """
        st = state
        for _ in range(max_taps):
            if st.ui_screen == "OVERWORLD" and not st.field_locked and not st.in_battle:
                return st, True
            before = (st.ui_screen, st.dialogue or "", bool(st.field_locked))
            _, st = self.driver.tap_button("B", max_frames=60)
            try:
                _, st = self.driver.wait_until(
                    lambda s, b=before: (s.ui_screen, s.dialogue or "", bool(s.field_locked)) != b,
                    max_frames=45,
                )
            except Exception:
                try:
                    st = self.driver.decoder.read_state()
                except Exception:
                    pass
        ok = st.ui_screen == "OVERWORLD" and not st.field_locked
        return st, ok

    def _advance_overworld_screen(self, state: GameStateV2, ledger: ProgressLedger, state_fp: str) -> TickResult:
        """Deterministic handling for non-battle modal screens; postcondition: advances RAM screen/dialogue or emits bounded stall."""
        if state.ui_screen != "OTHER_MENU":
            self._other_menu_ticks = 0
        if state.ui_screen == "EVOLUTION":
            ok, st = self.driver.wait_until(lambda s: s.ui_screen != "EVOLUTION", max_frames=240)
            for _ in range(8):
                if ok:
                    break
                ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "EVOLUTION", max_frames=45)
            return self._tick_tail(st, "done" if ok else "running", "evolution", "evolution", action_key="evolution",
                                   progress=ok, extra_checkpoint=False)
        if state.ui_screen == "NAMING":
            return self._handle_naming(state)
        if state.ui_screen == "BUY_MENU":
            # No shop skill owns the menu (e.g. order dropped mid-purchase):
            # BUY_MENU has no text box prompt; B backs out to the overworld.
            st = state
            for _ in range(6):
                if st.ui_screen == "OVERWORLD" and not st.field_locked:
                    break
                _, st = self.driver.tap_button("B", max_frames=60)
            ok = st.ui_screen == "OVERWORLD" and not st.field_locked
            return self._tick_tail(st, "done" if ok else "failed",
                                   f"left stray buy menu -> {st.ui_screen}", "menu",
                                   action_key="close:BUY_MENU", progress=ok,
                                   extra_checkpoint=False)
        if state.ui_screen in _CLOSE_MENU_SCREENS:
            guard = self.guard.check_action(f"close:{state.ui_screen}", state_fp, "menu")
            if not guard.allow:
                return TickResult(self.step_count, "running", f"menu close suppressed: {guard.reason}", skill="menu")
            st = state
            for _ in range(4):
                if st.ui_screen not in _CLOSE_MENU_SCREENS:
                    break
                _, st = self.driver.tap_button("B", max_frames=60)
            ok = st.ui_screen not in _CLOSE_MENU_SCREENS
            return self._tick_tail(st, "done" if ok else "failed", f"closed {state.ui_screen} -> {st.ui_screen}",
                                   "menu", action_key=f"close:{state.ui_screen}", progress=ok, extra_checkpoint=False)
        # A stray Pokémon party menu in the overworld (e.g. resumed save state
        # after an HM/TM item-use flow, prompt "Teach which POKéMON?"): no
        # skill owns it between ticks, and mashing A just opens submenus /
        # re-selects the mon forever.  B always backs out of the party menu.
        if state.ui_screen == "PARTY_MENU" and not state.in_battle:
            dlg = (state.dialogue or "").lower()
            if any(k in dlg for k in ("want", "learn the move", "four moves", "should a move be deleted", "which move should be forgotten")):
                # Leftover overworld TM/HM learn YES/NO prompt from a resumed save:
                # A accepts YES / advances the message toward the forget screen.
                _, st = self.driver.tap_button("A", max_frames=35)
                changed = (st.ui_screen, (st.dialogue or "")) != (state.ui_screen, (state.dialogue or ""))
                return self._tick_tail(st, "done" if changed else "running",
                                       f"learn prompt -> {st.ui_screen}", "overworld_screen",
                                       action_key="learn:party_prompt", progress=changed,
                                       extra_checkpoint=False)
            if "stop trying to teach" in dlg:
                _, st = self.driver.tap_button("B", max_frames=45)
                changed = (st.ui_screen, (st.dialogue or "")) != (state.ui_screen, (state.dialogue or ""))
                return self._tick_tail(st, "done" if changed else "running",
                                       f"stop-learn prompt -> {st.ui_screen}", "overworld_screen",
                                       action_key="learn:stop_prompt", progress=changed,
                                       extra_checkpoint=False)
            st, ok = self._escape_stray_menu(state)
            return self._tick_tail(st, "done" if ok else "running",
                                   f"left stray party menu -> {st.ui_screen}", "menu",
                                   action_key="close:PARTY_MENU", progress=ok,
                                   extra_checkpoint=False)
        if state.ui_screen == "OTHER_MENU" and not state.in_battle and not state.dialogue:
            # Unknown menu callback outside the classified list (the field TM
            # Case list left open after teaching HM01 Cut: CB2 is neither
            # Overworld nor Bag, so it decodes OTHER_MENU).  A here re-opens
            # the context/party menu, so only B is safe.  Warp/menu fades read
            # OTHER_MENU briefly too, so require the same map to persist first.
            if state.map_name != getattr(self, "_other_menu_map", None):
                self._other_menu_ticks = 0
            self._other_menu_map = state.map_name
            self._other_menu_ticks += 1
            if self._other_menu_ticks < 3:
                try:
                    _, st0 = self.driver.wait_until(
                        lambda s: s.ui_screen != "OTHER_MENU", max_frames=40)
                except Exception:
                    st0 = self.driver.decoder.read_state()
                return self._tick_tail(st0, "running",
                                       f"unknown menu settling ({self._other_menu_ticks}/3)",
                                       "menu", action_key="settle:OTHER_MENU",
                                       progress=False, extra_checkpoint=False)
            self._other_menu_ticks = 0
            st, ok = self._escape_stray_menu(state)
            return self._tick_tail(st, "done" if ok else "running",
                                   f"left stray menu -> {st.ui_screen}", "menu",
                                   action_key="close:OTHER_MENU", progress=ok,
                                   extra_checkpoint=False)
        if state.ui_screen in ("MOVE_LEARN", "MOVE_LEARN_PROMPT") and not state.in_battle:
            # Stray overworld TM/HM forget screen (resumed mid item use): replace
            # slot 1 with the waited move, then B/A out until the overworld unlocks.
            from ..menu_fsms import MoveLearnFSM
            res = MoveLearnFSM(self.driver).decide("replace", 1)
            st = res.state
            for _ in range(50):
                st = self.driver.decoder.read_state()
                if (st.ui_screen == "OVERWORLD" and not st.field_locked) or st.ui_screen == "EVOLUTION":
                    break
                if st.ui_screen in ("MOVE_LEARN", "MOVE_LEARN_PROMPT"):
                    _, st = self.driver.tap_button("A", max_frames=45) if st.ui_screen == "MOVE_LEARN_PROMPT" else self.driver.tap_button("B", max_frames=45)
                    continue
                if st.ui_screen == "PARTY_MENU" and not st.dialogue:
                    _, st = self.driver.tap_button("B", max_frames=60)
                elif st.dialogue or (st.ui_screen == "OVERWORLD" and st.field_locked):
                    _, st = self.driver.tap_button("A", max_frames=45)
                else:
                    _, st = self.driver.tap_button("B", max_frames=45)
                try:
                    self.driver.wait_until(lambda s: s.ui_screen == "OVERWORLD" and not s.field_locked, max_frames=45)
                except Exception:
                    pass
            ok = st.ui_screen == "OVERWORLD" and not st.field_locked
            return self._tick_tail(st, "done" if (res.ok or ok) else "running",
                                   f"forget move screen -> {st.ui_screen}", "overworld_screen",
                                   action_key="learn:forget_screen", progress=ok,
                                   extra_checkpoint=False)
        # Field locked / dialogue / prompt screens in the overworld.
        if state.ui_screen != "OVERWORLD" or state.field_locked:
            # A leftover Bill's PC menu/text with no PC skill owning it (e.g.
            # the swap task failed or was dropped mid-PC): B backs out of the
            # storage main menu (SEE YA), its yes/no prompts and the box UI.
            # Mashing A there only re-selected WITHDRAW on a full party.
            if self.active_skill is None and _PC_SCREEN_TEXT_RE.search(state.dialogue or ""):
                # B backs out of the storage main menu (SEE YA), the Which-PC
                # menu (cancel -> TurnOffPC) and yes/no prompts; on a plain
                # textbox B does nothing, so alternate A (advance text) after a
                # B that changed nothing.  Never mash A at the 5-entry menu
                # (its default is WITHDRAW, which fails on a full party).
                before_pc = (state.ui_screen, state.dialogue or "",
                             bool(getattr(state, "field_locked", True)))
                if getattr(self, "_pc_escape_a", False):
                    self._pc_escape_a = False
                    _, s2 = self.driver.tap_button("A", max_frames=45)
                    tag = "A"
                else:
                    _, s2 = self.driver.tap_button("B", max_frames=60)
                    tag = "B"
                changed_pc = (s2.ui_screen, s2.dialogue or "",
                              bool(getattr(s2, "field_locked", True))) != before_pc
                if not changed_pc and tag == "B":
                    self._pc_escape_a = True
                if changed_pc:
                    self._pc_escape_a = False
                return self._tick_tail(s2, "done" if changed_pc else "running",
                                       f"PC screen: {tag} -> {s2.ui_screen}", "overworld_screen",
                                       action_key="pc:escape", progress=changed_pc,
                                       extra_checkpoint=False)
            is_choice = self._dialogue_is_choice(state.dialogue)
            before = (state.ui_screen, state.dialogue or "")
            key = f"overworld_screen:{state.ui_screen}:{(state.dialogue or '')[:40]}"

            probe_a = is_choice and self._choice_probe_a
            if probe_a:
                self._choice_probe_a = False

            if not is_choice or probe_a:
                # Non-choice text box (or bounded A-probe after choice stall):
                # never gated by LoopGuard and never presses B.
                # Tap A, then wait up to TEXTBOX_SETTLE_MAX_FRAMES for (ui_screen, dialogue)
                # to change before counting a dry press.
                _, st = self.driver.tap_button("A", max_frames=45)
                changed, st = self._settle_dialogue_change(st, before, max_frames=TEXTBOX_SETTLE_MAX_FRAMES)
                if changed:
                    self._stall_alerts = 0
                    self._overworld_no_change_presses = 0
                    self._textbox_stall_rounds = 0
                    return self._tick_tail(
                        st, "done",
                        f"advanced {state.ui_screen} -> {st.ui_screen}",
                        "overworld_screen",
                        action_key=key,
                        progress=True,
                        extra_checkpoint=False,
                    )
                return self._record_textbox_dry_press(
                    "_overworld_no_change_presses",
                    st,
                    state.ui_screen,
                    "overworld_screen",
                    key,
                    stalled_action_key=f"stalled:{state.ui_screen}",
                    stalled_detail_prefix="non-choice dialogue unresponsive",
                    running_detail_prefix="dialogue unchanged after A",
                )

            guard = self.guard.check_action(key, state_fp, "overworld_screen")
            if not guard.allow:
                self._stall_alerts += 1
                # Escalate with a DIFFERENT input first (B cancels prompts), then wait
                # frames, then stop sending input entirely rather than looping.
                if self._stall_alerts == 1:
                    _, s2 = self.driver.tap_button("B", max_frames=45)
                    return self._tick_tail(s2, "running", "screen unchanged: B pressed once",
                                           "overworld_screen", action_key=f"screen_b:{state.ui_screen}",
                                           progress=True, extra_checkpoint=False)
                if self._stall_alerts == 2:
                    try:
                        self.driver.wait_until(lambda s: False, max_frames=30)
                    except Exception:
                        pass
                    return TickResult(self.step_count, "running", "waiting out unresponsive screen",
                                      skill="overworld_screen")
                # Emit stalled once, reset _stall_alerts, and arm a bounded A-advance
                # probe on the next tick so the choice path never latches stalled.
                self._stall_alerts = 0
                self._choice_probe_a = True
                return TickResult(self.step_count, "stalled",
                                  f"unresponsive screen {state.ui_screen}: {guard.reason}", stalled=True)

            self._stall_alerts = 0
            btn = "B" if "yes" in (state.dialogue or "").lower() and "no" not in (state.dialogue or "").lower() else "A"
            _, st = self.driver.tap_button(btn, max_frames=45)
            changed = (st.ui_screen, st.dialogue or "") != before
            if changed:
                self._overworld_no_change_presses = 0
                self._textbox_stall_rounds = 0
            return self._tick_tail(st, "done" if changed else "running",
                                   f"advanced {state.ui_screen} -> {st.ui_screen}", "overworld_screen",
                                   action_key=key, progress=changed, extra_checkpoint=False)
        return TickResult(self.step_count, "running", "unhandled screen")

    # ----- battle ----------------------------------------------------------
    def _even_trainee_slot(self, state: GameStateV2) -> int:
        """Slot of the weakest healthy party member while an even-party train task runs."""
        t = self.active_task
        if t is None or t.kind != "train":
            return 0
        try:
            if not int(t.param_dict.get("even", 0) or 0):
                return 0
        except Exception:
            return 0
        healthy = [p for p in state.party
                   if not getattr(p, "is_egg", False) and int(p.hp) > 0]
        if len(healthy) < 2:
            return 0
        weak = min(healthy, key=lambda p: (int(p.level), int(p.slot)))
        return int(weak.slot)

    def _battle_intent(self) -> Tuple[str, Optional[int], bool]:
        t = self.active_task
        if t is not None and t.kind == "catch":
            p = t.param_dict
            return "catch", int(p.get("species_id", 0) or 0) or None, True
        return "fight", None, False

    def _unstick_battle(self, state: GameStateV2) -> None:
        """Deterministic last-resort for a repeated battle action (never repeats it).

        Why: when LoopGuard blocks a repeated battle action, tapping A immediately
        on a lingering BATTLE_TEXT frame can land in the next menu. Waiting ~20
        frames first lets animated text/menus finish before falling back to A.

        RAM postcondition / observable: for BATTLE_TEXT, either ``ui_screen`` or
        ``dialogue`` changes within 20 frames, or a single ``A`` tap is sent.
        """
        try:
            bf = self.ctx.fsm("battle")
            if state.ui_screen == "BATTLE_TEXT":
                before_dialogue = state.dialogue
                ok, _ = self.driver.wait_until(
                    lambda s: s.ui_screen != "BATTLE_TEXT" or s.dialogue != before_dialogue,
                    max_frames=20,
                    poll_every_frames=1,
                )
                if not ok:
                    self.driver.tap_button("A", max_frames=45)
                return
            if state.ui_screen == "PARTY_MENU":
                from ..menu_fsms import PartyMenuActuator
                if state.battle and state.battle.active_own_slots:
                    active_slot = int(state.battle.active_own_slots[0])
                    active = state.party[active_slot - 1] if 1 <= active_slot <= len(state.party) else None
                else:
                    active_slot, active = 1, None
                active_fainted = active is None or active.hp <= 0
                if state.battle and getattr(state.battle, "own_battlers", None):
                    try:
                        active_fainted = active_fainted or int(state.battle.own_battlers[0].hp) <= 0
                    except Exception:
                        pass
                # The game's own action byte (SEND_OUT) beats any stale HP decode: B
                # is ignored on a forced menu, so never fall through to B there.
                if active_fainted or PartyMenuActuator.is_forced_menu(state):
                    # A fainted active mon has hp 0 anyway; do not exclude the reported
                    # active slot (it can be stale right after the game's party swap).
                    cands = [p for p in state.party
                             if p.hp > 0 and not getattr(p, "is_egg", False)]
                    if cands:
                        tgt = max(cands, key=lambda p: (p.level, p.hp, -p.slot))
                        bf.execute_switch(tgt.slot, expected_mon=tgt)
                        return
                self.driver.tap_button("B", max_frames=90)
                return
            if state.battle is not None and state.battle.battle_type == "WILD":
                bf.execute_run()
                return
            active = BattleSkill._active_mon(state)
            if active is None and state.party:
                active = state.party[0]
            for slot, (pp, mname) in enumerate(zip(
                    getattr(active, "pp", []) if active else [],
                    getattr(active, "moves", []) if active else []), start=1):
                if int(pp or 0) > 0 and mname != "-":
                    bf.execute_move(slot)
                    return
            bf.execute_struggle()
        except Exception:
            pass

    def _step_battle(self, state: GameStateV2, ledger: ProgressLedger, state_fp: str) -> TickResult:
        if state.ui_screen == "EVOLUTION":
            # Post-battle evolution screen can appear while the battle flag is
            # still set; BattleSkill expects BATTLE_MOVE and loops forever.
            ok, st = self.driver.wait_until(lambda s: s.ui_screen != "EVOLUTION", max_frames=240)
            for _ in range(8):
                if ok:
                    break
                ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "EVOLUTION", max_frames=45)
            return self._tick_tail(st, "done" if ok else "running", "evolution", "battle",
                                   action_key="evolution", progress=ok, extra_checkpoint=False)
        if state.ui_screen == "NAMING":
            # A successful catch opens the nickname keyboard while in_battle stays
            # set: BattleSkill only returned "naming screen (runner handles)" and the
            # battle branch never handled it (17:25 fix run: 30+ steps naming loop,
            # loop guard "repeated action battle:naming", then stalled).
            return self._handle_naming(state)
        intent, target_species, allow_run = self._battle_intent()
        if ledger.enemy_shiny:
            intent, allow_run = "catch", True
        if self.active_battle is None:
            self.active_battle = BattleSkill(intent=intent, catch_species_id=target_species, allow_run=allow_run, trainee_slot=self._even_trainee_slot(state))
            self.guard.set_task(self.active_task.key if self.active_task else "battle")
        skill = self.active_battle
        before_fp = state_fp
        before_screen_sig = (state.ui_screen, state.dialogue or "")
        pre_task = self.active_task.label if self.active_task else None
        out = skill.step(self.ctx)
        st = self.ctx.state or self.decoder.read_state()
        if not st.in_battle:
            self.record_outcome({"event": "battle_end", "detail": out.detail, "turns": skill.turns})
            self.active_battle = None
            self._battle_escape_count = 0
            self._battle_text_no_change_presses = 0
            return self._tick_tail(st, "done", out.detail, "battle", action_key=out.action_key,
                                   progress=True, extra_checkpoint=False, task=pre_task)
        if state.ui_screen == "BATTLE_TEXT" and out.action_key == "battle:battle_continue:":
            # BATTLE_TEXT A-advance is never treated as a repeated action by LoopGuard.
            # Wait up to TEXTBOX_SETTLE_MAX_FRAMES after A for (ui_screen, dialogue)
            # to change before counting a dry press.
            changed, st = self._settle_dialogue_change(st, before_screen_sig, max_frames=TEXTBOX_SETTLE_MAX_FRAMES)
            if not st.in_battle:
                self.record_outcome({"event": "battle_end", "detail": out.detail, "turns": skill.turns})
                self.active_battle = None
                self._battle_escape_count = 0
                self._battle_text_no_change_presses = 0
                return self._tick_tail(st, "done", out.detail, "battle", action_key=out.action_key,
                                       progress=True, extra_checkpoint=False, task=pre_task)
            if changed:
                self._battle_text_no_change_presses = 0
                self._textbox_stall_rounds = 0
                self._battle_escape_count = 0
                return self._tick_tail(st, "running", out.detail, "battle", action_key=out.action_key,
                                       progress=True, extra_checkpoint=False, task=pre_task)
            return self._record_textbox_dry_press(
                "_battle_text_no_change_presses",
                st,
                state.ui_screen,
                "battle",
                out.action_key,
                stalled_action_key="battle:stalled",
                stalled_detail_prefix="battle text unresponsive",
                running_detail_prefix="battle text unchanged after A",
                task=pre_task,
            )
        decision = self.guard.check_action(out.action_key, before_fp, self.active_task.key if self.active_task else "battle")
        if not decision.allow:
            self._battle_escape_count += 1
            self.record_outcome({"event": "battle_loop_escape", "task": pre_task,
                                 "reason": decision.reason, "n": self._battle_escape_count})
            if self._battle_escape_count > 4:
                # Emit ``stalled`` once, then re-arm: drop the repeat count for this action
                # and reset the escape counter so the next tick tries again instead of
                # latching ``stalled`` forever on an unchanged state (never a permanent bound).
                self.record_outcome({"event": "battle_stall_rearm", "task": pre_task,
                                     "reason": decision.reason, "n": self._battle_escape_count})
                self.guard.forget_action(out.action_key, before_fp,
                                         self.active_task.key if self.active_task else "battle")
                escapes = self._battle_escape_count
                self._battle_escape_count = 0
                return self._tick_tail(st, "stalled", f"battle unresponsive after {escapes} escapes",
                                       "battle", action_key="battle:stalled", progress=True,
                                       extra_checkpoint=False, task=pre_task)
            self._unstick_battle(st)
            try:
                st2 = self.decoder.read_state()
            except Exception:
                st2 = st
            prev_skill = self.active_battle
            if prev_skill is not None:
                # Keep per-battle state across loop escapes (switch_rejects, heal_fail,
                # turns, switches, _lead_split_done, _trainee_attempted).  Recreating
                # BattleSkill here let the rejected slot be retried and re-armed the
                # lead-split switch on every escape.
                prev_skill.intent = intent
                prev_skill.catch_species_id = target_species
                prev_skill.allow_run = True
                prev_skill.trainee_slot = self._even_trainee_slot(st2)
                self.active_battle = prev_skill
            else:
                self.active_battle = BattleSkill(intent=intent, catch_species_id=target_species, allow_run=True, trainee_slot=self._even_trainee_slot(st2))
            return self._tick_tail(st2, "running", f"loop escape: {decision.reason}", "battle",
                                   action_key=f"battle:unstick:{self._battle_escape_count}", progress=True,
                                   extra_checkpoint=False, task=pre_task)
        return self._tick_tail(st, "running", out.detail, "battle", action_key=out.action_key,
                               progress=out.progress, extra_checkpoint=False, task=pre_task)

    # ----- tick ------------------------------------------------------------
    def _tick_tail(self, st: GameStateV2, status: str, detail: str, skill: str, *,
                   action_key: str = "", progress: bool = False, extra_checkpoint: bool = True,
                   task: Optional[str] = None) -> TickResult:
        self._prev_in_battle = bool(st.in_battle)
        if progress:
            self.guard.note_progress()
        else:
            self.guard.note_step_without_progress()
        res = TickResult(
            self.step_count, status, detail, task=task or (self.active_task.label if self.active_task else None),
            skill=skill, action_key=action_key, stalled=(status == "stalled"),
            ledger={"goals": {k: v["done"] for k, v in self.ledger.goals(self.world).items()}} if self.ledger else None,
        )
        if extra_checkpoint:
            self.maybe_checkpoint(st)
        return res

    # A genuine multi-page/identical-text dialogue can repeat the same normalized
    # signature 7+ times (see test_v10_stalls test_overworld_speech_same_text...), so
    # the watchdog must fire only past that: 12 identical signatures in the 32-tick
    # window (~a handful of attempts), never at 4.
    WATCHDOG_MIN_REPEATS = 12
    MAX_TEXTBOX_STALL_ROUNDS = 3
    # How many blocked candidates an idle engine may retry before it accepts the
    # idle tick (budget refills on any state/screen/ledger change or normal pick).
    RECOVERY_BUDGET = 4

    WATCHDOG_CYCLE_MAX_DISTINCT = 4
    WATCHDOG_WINDOW = 32
    WIDE_SNAPSHOT_SECONDS = 1800
    WIDE_LOOP_ALERT_SNAPSHOTS = 2

    def _maybe_wide_snapshot(self) -> None:
        """30-minute durable-state snapshot: catches wide loops that keep changing tick signatures."""
        now = time.time()
        if now < self._wide_snap_next_ts:
            return
        self._wide_snap_next_ts = now + self.WIDE_SNAPSHOT_SECONDS
        try:
            st = self.ctx.state or self.decoder.read_state()
        except Exception:
            st = None
        ledger = self.ledger
        fp = durable_fingerprint(ledger) if ledger is not None else ()
        snap: Dict[str, Any] = {
            "ts": now,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "step": self.step_count,
            "durable": [str(x) for x in fp],
            "badges": sorted(getattr(ledger, "badges", []) or []) if ledger is not None else [],
            "dex_owned": len(getattr(ledger, "owned_species", []) or []) if ledger is not None else 0,
            "visited_maps": len(getattr(ledger, "visited_maps", []) or []) if ledger is not None else 0,
            "party": [[str(s), int(l)] for s, l in zip(getattr(ledger, "party_species", []) or [],
                                                        getattr(ledger, "party_levels", []) or [])]
                     if ledger is not None else [],
            "money": int(getattr(ledger, "money", 0) or 0) if ledger is not None else 0,
            "map": getattr(st, "map_name", ""), "x": int(getattr(st, "x", 0) or 0),
            "y": int(getattr(st, "y", 0) or 0), "ui": getattr(st, "ui_screen", ""),
            "task": self.active_task.key if self.active_task is not None else "",
        }
        prev = self._wide_snap_history[-1] if self._wide_snap_history else None
        snap["changed"] = prev is None or snap["durable"] != prev.get("durable")
        self._wide_snap_history.append(snap)
        del self._wide_snap_history[:-24]
        if snap["changed"]:
            self._wide_loop_streak = 0
        else:
            self._wide_loop_streak += 1
            mins = (self._wide_loop_streak + 1) * self.WIDE_SNAPSHOT_SECONDS // 60
            self.record_outcome({
                "event": "wide_loop_suspect",
                "detail": (f"no durable progress for {mins} min (step {self.step_count}, "
                           f"{snap['map']} {snap['x']},{snap['y']} {snap['ui']})"),
            })
            if self._wide_loop_streak >= self.WIDE_LOOP_ALERT_SNAPSHOTS:
                self._wide_loop_streak = 0
                self._watchdog_events += 1
                detail = (f"wide loop alert: no durable progress for {mins} min "
                          f"(badges {snap.get('badges')}, dex {snap.get('dex_owned')}, "
                          f"maps {snap.get('visited_maps')}, money {snap.get('money')})")
                self.record_outcome({"event": "wide_loop_alert", "detail": detail,
                                     "map": snap.get("map"), "task": snap.get("task", "")})
                if self.state_dir:
                    try:
                        (Path(self.state_dir) / "WIDE_LOOP_ALERT.json").write_text(json.dumps({
                            "ts": now, "step": self.step_count, "detail": detail,
                            "map": snap.get("map"), "x": snap.get("x"), "y": snap.get("y"),
                            "ui": snap.get("ui"), "task": snap.get("task", ""),
                        }, indent=1))
                    except Exception:
                        pass
                if self.active_task is not None:
                    try:
                        self._drop_task(detail, fail=True, failure_reason="wide_loop",
                                        state_fp=self._state_fp(st, ledger) if ledger is not None else "")
                    except Exception:
                        pass
        if self.state_dir:
            try:
                (Path(self.state_dir) / "v10_wide_snapshot.json").write_text(json.dumps(
                    {"latest": snap, "history": self._wide_snap_history}, indent=1))
            except Exception:
                pass

    def tick(self) -> TickResult:
        """Public tick: run one engine step under the global stuck watchdog."""
        res = self._tick_once()
        try:
            self._maybe_wide_snapshot()
            st = self.ctx.state or self.decoder.read_state()
            if st.in_battle:
                return res  # battle loop escape/_unstick_battle owns battle screens
            task_key = self.active_task.key if self.active_task is not None else ""
            norm_detail = re.sub(r"\d+", "#", str(res.detail or ""))[:80]
            norm_key = re.sub(r"\d+", "#", str(res.action_key or ""))
            sig = (res.status, norm_key, norm_detail, st.map_name, int(st.x), int(st.y),
                   st.ui_screen, bool(st.field_locked), task_key)
            # Durable progress re-arms the window; only progress clears it. A tick
            # shape never clears the window (the old clear() on overworld_screen
            # text ticks let an alternating OTHER_MENU<->PARTY_MENU cycle run 2 days).
            fp_now = durable_fingerprint(self.ledger) if self.ledger is not None else ()
            if fp_now != self._watchdog_progress_fp:
                self._watchdog_progress_fp = fp_now
                self._recent_tick_sigs.clear()
            # Text-box ticks are still bounded by _record_textbox_dry_press (3 rounds
            # of MAX_TEXTBOX_DRY_A, then drop task + B), so they stay out of the
            # signature deque while a task is active (a dropped task clears the flag
            # next tick and the watchdog then owns the unresponsive text box).
            textbox_tick = (res.skill == "overworld_screen"
                            and st.ui_screen in ("OVERWORLD", "OTHER_MENU", "DIALOGUE")
                            and self.active_task is not None)
            if not textbox_tick:
                self._recent_tick_sigs.append(sig)
            sigs = list(self._recent_tick_sigs)
            repeated = sigs.count(sig) >= self.WATCHDOG_MIN_REPEATS
            # Changing signatures evade the repeat count: a full window that cycles
            # through a handful of distinct signatures with no durable progress is
            # the same stuck loop.
            cycle = (len(sigs) >= self.WATCHDOG_WINDOW
                     and len(set(sigs)) <= self.WATCHDOG_CYCLE_MAX_DISTINCT)
            if (repeated or cycle) and self.step_count >= self._watchdog_cooldown_until:
                why = (f"repeat x{sigs.count(sig)}" if repeated
                       else f"small cycle {len(set(sigs))} sigs over {len(sigs)} ticks")
                self._watchdog_cooldown_until = self.step_count + 16
                self._recent_tick_sigs.clear()
                self._watchdog_events += 1
                detail = (f"watchdog aborted stuck order x{self._watchdog_events}: "
                          f"{res.action_key} | {str(res.detail)[:100]} [{why}]")
                self.record_outcome({"event": "watchdog_stuck", "task": task_key,
                                     "detail": detail, "screen": st.ui_screen,
                                     "map": st.map_name, "action_key": res.action_key})
                s = st
                # B-first escape from any menu/dialogue (shop BuyMenu, stale text,
                # overlays); fall back to A to clear plain dialogue, then stop.
                for _ in range(8):
                    if s.ui_screen == "OVERWORLD" and not s.field_locked:
                        break
                    _, s = self.driver.tap_button("B", max_frames=60)
                    s = self.decoder.read_state()
                if not (s.ui_screen == "OVERWORLD" and not s.field_locked):
                    # Settle after each B: raw back-to-back taps bounced
                    # OTHER_MENU -> BAG_MENU -> OTHER_MENU without converging.
                    try:
                        s, _esc_ok = self._escape_stray_menu(s, max_taps=6)
                    except Exception:
                        pass
                if not (s.ui_screen == "OVERWORLD" and not s.field_locked):
                    for _ in range(4):
                        _, s = self.driver.tap_button("A", max_frames=45)
                        s = self.decoder.read_state()
                        if s.ui_screen == "OVERWORLD" and not s.field_locked:
                            break
                self.ctx.state = s
                # A runtime-blocked tile may be a stale false positive that split the
                # region graph (the "no static route" trap).  Recovery is the moment to
                # forget provisional blocks so the next order can route again.
                try:
                    self.world.clear_blocked()
                except Exception:
                    pass
                if self.active_task is not None:
                    self._drop_task(detail, fail=True, failure_reason="watchdog_stuck",
                                    state_fp=self._state_fp(st, self.ledger) if self.ledger else "")
                if self.state_dir:
                    try:
                        (Path(self.state_dir) / "STUCK_ALERT.json").write_text(json.dumps({
                            "ts": time.time(), "step": self.step_count, "task": task_key,
                            "detail": detail, "screen": st.ui_screen, "map": st.map_name,
                            "action_key": res.action_key,
                        }, indent=1))
                    except Exception:
                        pass
                return TickResult(self.step_count, "stalled", detail,
                                  task=task_key or None, skill="watchdog",
                                  action_key="watchdog:recover", stalled=True)
        except Exception:
            pass
        return res

    def _tick_once(self) -> TickResult:
        self.step_count += 1
        self._recovery_pick = False
        self.guard.begin_step()
        state, ledger = self._observe()
        self.ledger = ledger
        self.ctx.state = state
        try:
            self.world.set_state_locks(state)
            try:
                self.world.sync_cut_tree_visit(str(getattr(state, 'map_name', '') or ''))
            except Exception:
                pass
        except Exception:
            pass
        self.ctx.ledger = ledger
        self.guard.observe_ledger(ledger)
        fp_durable = durable_fingerprint(ledger)
        screen_sig = (state.ui_screen, state.dialogue or "")
        state_fp = self._state_fp(state, ledger)
        if (
            (self._prev_ledger_fp is not None and fp_durable != self._prev_ledger_fp)
            or (self._prev_screen_sig is not None and screen_sig != self._prev_screen_sig)
            or (self._prev_state_fp is not None and state_fp != self._prev_state_fp)
        ):
            self._stall_alerts = 0
            self._choice_probe_a = False
            self._overworld_no_change_presses = 0
            self._battle_text_no_change_presses = 0
            self._battle_escape_count = 0
            self._textbox_stall_rounds = 0
            self._recovery_left = self.RECOVERY_BUDGET
        self._prev_ledger_fp = fp_durable
        self._prev_screen_sig = screen_sig
        self._prev_state_fp = state_fp

        if not state.in_game:
            self._prev_in_battle = False
            return TickResult(self.step_count, "blocked", f"not in game ({state.ui_screen})", skill="idle")

        # While a committed order executes, keep publishing fresh digests so the
        # commander can pre-think the next decision (single background worker,
        # at most one inference in flight).  Never changes the active order.
        if (self.commander is not None and self._commander_threaded and self.active_task is not None
                and self.step_count % self._commander_publish_every == 0):
            try:
                _cands, _blocked = self._build_decision_candidates(state, ledger, state_fp)
                if _cands:
                    _digest = self._build_commander_digest(state, ledger, _cands, _blocked, int(self._decision_seq))
                    self._publish_commander_digest(_digest, int(self._decision_seq), _cands)
            except Exception:
                pass

        # 1. Active battle (forced switch, moves, catch/flee, continue).
        if state.in_battle and state.battle is not None:
            settled, st = self._settle_screen(state)
            if not settled:
                return self._tick_tail(st, "running", "settling screen...", "battle",
                                       action_key=f"settle:{st.ui_screen}", progress=False, extra_checkpoint=False)
            if not st.in_game:
                self._prev_in_battle = False
                return TickResult(self.step_count, "blocked", f"not in game ({st.ui_screen})", skill="idle")
            if st.in_battle and st.battle is not None:
                self.ctx.state = st
                return self._step_battle(st, ledger, self._state_fp(st, ledger))
            state = st
            self.ctx.state = state
            state_fp = self._state_fp(state, ledger)

        # 2. Modal overworld screens (evolution, naming, menus, dialogue, prompts).
        # BUY_MENU is owned by the active ShopSkill transaction: when it is the
        # active skill, let step() drive the buy UI instead of the generic
        # dialogue A-handler (which treated stale "You don't have enough money."
        # dialogue as a textbox and mashed A on the shop menu forever).
        skip_modal_for_shop = (
            state.ui_screen == "BUY_MENU"
            and self.active_skill is not None
            and getattr(self.active_skill, "name", "") == "shop"
        )
        # PCSkill owns the whole Bill's PC interaction while a PC swap task is
        # active: the intro textboxes, the storage MAIN MENU (WITHDRAW/DEPOSIT/
        # MOVE/SEE YA), the PC_STORAGE box UI and the exit menus.  The generic
        # dialogue/prompt handler (A-mash, choice B-escalation, close-B) must
        # not touch any of those screens mid-swap: in particular the storage
        # main menu shows stale dialogue and default WITHDRAW, which the
        # generic handler mashed into a "party is full" loop.
        skip_modal_for_pc = (
            self.active_skill is not None
            and getattr(self.active_skill, "name", "") == "pc"
        )
        if (state.ui_screen != "OVERWORLD" or state.field_locked) and not skip_modal_for_shop and not skip_modal_for_pc:
            if state.ui_screen != "OVERWORLD":
                settled, st = self._settle_screen(state)
                if not settled:
                    return self._tick_tail(st, "running", "settling screen...", "overworld_screen",
                                           action_key=f"settle:{st.ui_screen}", progress=False, extra_checkpoint=False)
                state = st
                self.ctx.state = state
                state_fp = self._state_fp(state, ledger)
            if state.ui_screen != "OVERWORLD" or state.field_locked:
                return self._advance_overworld_screen(state, ledger, state_fp)

        # 2b. Hard 30-minute cap on the active goal.  Drop running non-maintenance
        # work under the expired goal, then let the commander pick whatever it
        # wants next (canonical or custom) from the remaining candidates.
        if self.active_task is not None and self.memory is not None:
            try:
                now = time.time()
                old_goal = str(getattr(self.memory, "goal_focus", "") or "")
                if (
                    old_goal
                    and self.memory.goal_rotation_due(now)
                    and self.active_task.kind not in _GOAL_ROTATION_NEUTRAL_KINDS
                ):
                    alt_cands, _alt_blocked = self._build_decision_candidates(state, ledger, state_fp)
                    alt_work = [t for t in alt_cands if t.kind not in _GOAL_ROTATION_NEUTRAL_KINDS]
                    if alt_work:
                        self.record_outcome({
                            "event": "goal_rotation",
                            "from": old_goal,
                            "detail": f"30m goal cap reached on {old_goal}; model chooses next goal",
                        })
                        try:
                            self._commander_log(
                                f"[v10 goal] 30m cap reached on {old_goal}; dropping "
                                f"{self.active_task.key} (fail=False), model chooses next")
                        except Exception:
                            pass
                        self._drop_task(f"30m goal cap on {old_goal}", fail=False)
            except Exception:
                pass

        # 3. Stable overworld: task + skill step, single writer.
        if self.active_task is None or self.active_skill is None:
            chosen: Optional[Task] = None
            if self.commander is not None:
                # The local model chooses the next order from executable candidates.
                sel = self._commander_select(state, ledger, state_fp)
                chosen = sel.get("task")
                if chosen is None and sel.get("wait"):
                    return self._tick_tail(
                        state, "idle",
                        f"commander waiting: {sel.get('error') or 'no usable decision yet'}",
                        "commander", action_key="commander:wait", progress=False,
                        extra_checkpoint=False)
            else:
                blocked: Set[str] = set()
                if self._pending_failure and self._pending_failure.get("paused"):
                    paused_key = str(self._pending_failure.get("task") or "")
                    if paused_key:
                        blocked.add(paused_key)
                # A typed failure from the previous task: insert its prerequisite
                # first (heal, restock, train). The failed task itself stays
                # selectable — retries are bounded by the guard, not banned.
                prereq = self.planner.prerequisite_task(state, ledger, self._pending_failure)
                if prereq is not None and self.guard.task_retry_allowed(prereq.key, state_fp):
                    chosen = prereq
                    self._pending_failure = None
                while chosen is None:
                    cand = self.planner.next_task(state, ledger, blocked_keys=blocked)
                    if cand is None:
                        break
                    if not self.guard.task_retry_allowed(cand.key, state_fp):
                        blocked.add(cand.key)
                        continue
                    chosen = cand
                    self._pending_failure = None
            if chosen is None:
                if self._pending_failure and self._pending_failure.get("paused"):
                    pf = self._pending_failure
                    # Emit stalled ONCE for this paused condition, then clear
                    # _pending_failure so subsequent ticks wait out the guard
                    # cooldown as idle (and re-arm when cooldown expires) instead
                    # of emitting an identical stalled line indefinitely.
                    self._pending_failure = None
                    return self._tick_tail(
                        state, "stalled",
                        f"task paused: {pf.get('reason')} "
                        f"(needs {pf.get('required_state') or 'unknown prerequisite'})",
                        "planner", action_key="planner:paused", progress=False,
                        extra_checkpoint=True)
                # Nothing executable: gates (retry cooldown / macro progress) have
                # frozen every candidate.  Lift one gate per pass instead of idling
                # forever; bounded by RECOVERY_BUDGET per no-progress window.
                chosen = self._idle_recovery_candidate(state, ledger, state_fp)
            if chosen is None:
                # Runtime-blocked tiles can be stale false positives that split the
                # region graph ("no static route" trap); forget them before idling so
                # the next plan can route again.
                try:
                    self.world.clear_blocked()
                except Exception:
                    pass
                return self._tick_tail(state, "idle", "no runnable task (goals done or all candidates waiting)",
                                       "planner", action_key="idle", progress=True, extra_checkpoint=True)
            self.active_task = chosen
            self.active_skill = build_skill(chosen, state, self.world, ledger)
            self._battle_escape_count = 0
            self._textbox_stall_rounds = 0
            self._battle_text_no_change_presses = 0
            self.guard.set_task(chosen.key)
            self.guard.reset_for_new_task()
            if self.commander is not None:
                # next decision context gets a fresh monotonic version; proposals
                # staged while this order runs are for the NEXT choice.
                self._decision_seq += 1
                self._last_committed_key = chosen.key
                self._pending_failure = None
            self.record_outcome({"event": "task_start", "task": chosen.label})

        task = self.active_task
        skill = self.active_skill
        assert task is not None and skill is not None
        before_fp = state_fp
        out: SkillOutcome = skill.step(self.ctx)
        st = self.ctx.state or state

        if out.status == "done" or out.done:
            self.record_outcome({"event": "task_done", "task": task.label, "detail": out.detail})
            self._drop_task(out.detail, fail=False)
            self._pending_failure = None
            return self._tick_tail(st, "done", out.detail, task.kind, action_key=out.action_key,
                                   progress=True, extra_checkpoint=False, task=task.label)
        if out.status in ("failed", "blocked"):
            self.record_outcome({"event": "task_fail", "task": task.label, "detail": out.detail,
                                 "status": out.status, "reason": out.reason,
                                 "required_state": out.required_state})
            # A missing route (one-way ledges, multi-region maps: trace #6) is a property
            # of the current map region, not of the exact tile: key the retry budget on
            # the map so walking in place cannot reset it and re-issue the same task.
            fail_condition_fp = (
                f"map:{st.map_name}" if out.required_state == "route" else state_fp
            )
            guard_dec = self._drop_task(
                f"{out.status}: {out.detail}", fail=True,
                required_state=out.required_state,
                failure_reason=out.reason or out.action_key or out.status,
                state_fp=fail_condition_fp,
            )
            return self._tick_tail(
                st, "running" if guard_dec.allow else "stalled",
                f"task {out.status}: {out.detail}" + ("" if guard_dec.allow else " (paused, retries exhausted)"),
                task.kind, action_key=out.action_key, progress=False,
                extra_checkpoint=True, task=task.label)

        decision = self.guard.check_action(out.action_key, before_fp, task.key)
        if not decision.allow:
            self._drop_task(f"loop guard: {decision.reason}", fail=True,
                            failure_reason="repeated_action", state_fp=state_fp)
            self.guard.forget_action(out.action_key, before_fp, task.key)
            return self._tick_tail(st, "running", f"loop guard stopped task: {decision.reason}", task.kind,
                                   action_key=out.action_key, progress=False, extra_checkpoint=True,
                                   task=task.label)

        if not out.progress:
            self.guard.note_step_without_progress()
            if self.guard.no_progress_exceeded():
                self._drop_task(f"no progress for {self.guard.no_progress_steps} steps", fail=True,
                                failure_reason="no_progress", state_fp=state_fp)
                return self._tick_tail(st, "running", "no-progress budget exceeded; task failed",
                                       task.kind, action_key=out.action_key, progress=False, extra_checkpoint=False,
                                       task=task.label)
        else:
            self.guard.note_progress()

        budget = int(getattr(skill, "max_steps_budget", 400))
        if self.guard.task_step_bound(budget):
            self._drop_task(f"step budget {budget} exceeded", fail=True,
                            failure_reason="step_budget", state_fp=state_fp)
            return self._tick_tail(st, "running", f"task step budget {budget} exceeded",
                                   task.kind, action_key=out.action_key, progress=False, extra_checkpoint=False,
                                   task=task.label)

        self.maybe_checkpoint(st)
        return TickResult(
            self.step_count, "running", out.detail, task=task.label, skill=task.kind,
            action_key=out.action_key,
            ledger={"goals": {k: v["done"] for k, v in ledger.goals(self.world).items()}},
        )

    # ----- commander: local model is the only chooser of the next order ------
    def start_commander(self) -> None:
        """Start the single background inference worker (one propose in flight)."""
        if self.commander is None or self._cmd_thread is not None:
            return
        self._cmd_thread = threading.Thread(target=self._commander_worker, name="v10-commander", daemon=True)
        self._cmd_thread.start()

    def stop_commander(self) -> None:
        self._cmd_stop.set()

    @staticmethod
    def _commander_log(line: str) -> None:
        try:
            print(line, flush=True)
        except Exception:
            pass

    def _commander_worker(self) -> None:
        """One inference at a time; always works on the newest published digest."""
        while not self._cmd_stop.is_set():
            with self._cmd_lock:
                digest = self._cmd_digest
                sig = self._cmd_request_sig
                epoch = self._cmd_request_epoch
                done = self._cmd_done_sig
            if digest is None or sig is None or sig == done:
                time.sleep(0.05)
                continue
            try:
                proposal = self.commander.propose(digest, context_version=epoch)
            except Exception as exc:
                proposal = None
                class _Failed:
                    ok = False
                    order = ""
                    why = ""
                    team = ""
                    loss_review = ""
                    memory_patch: Dict[str, Any] = {}
                    model = ""
                    latency_ms = 0
                proposal = _Failed()
                proposal.error = f"{type(exc).__name__}: {exc}"
            with self._cmd_lock:
                self._cmd_proposal = {"epoch": epoch, "sig": sig, "proposal": proposal}
                self._cmd_done_sig = sig
            if not bool(getattr(proposal, "ok", False)):
                # visible retry; never fall back to the deterministic priority list
                time.sleep(0.5)
                with self._cmd_lock:
                    if self._cmd_request_sig == sig and self._cmd_done_sig == sig:
                        self._cmd_done_sig = None

    def _custom_goal_for_task(self, task: Task) -> str:
        """Short human goal label when a due-rotation pick has no canonical map."""
        try:
            p = task.param_dict
            kind = str(getattr(task, "kind", "") or "")
            if kind == "pc_swap":
                mon = str(p.get("mon", "") or "boxed mon")
                lvl = int(p.get("lvl", 0) or 0)
                return f"Bring {mon}{f' L{lvl}' if lvl else ''} into the party via PC"[:64]
            if kind == "train":
                who = str(p.get("trainer", "") or "")
                if who:
                    return f"Train the party for {who}"[:64]
                return f"Train party (level {p.get('level_target', '?')})"[:64]
            return str(getattr(task, "label", "") or getattr(task, "key", "") or "Next goal")[:64]
        except Exception:
            return "Next goal"

    def _build_decision_candidates(self, state: GameStateV2, ledger: ProgressLedger,
                                   state_fp: str) -> Tuple[List[Task], Dict[str, str]]:
        """Executable task candidates + reasons for anything currently gated.

        The model picks ONE key from this list (schema enum).  Code only filters
        what is executable right now: guard retry cooldown, macro progress gate,
        duplicate keys.  A typed-failure prerequisite is offered as a normal
        candidate — the model decides whether to take it.
        """
        blocked: Dict[str, str] = {}
        seen: Set[str] = set()
        out: List[Task] = []
        cands: List[Task] = []
        # PC boxes are RAM-resident; read them once per candidate build so the
        # commander sees Bill's PC contents even outside a Pokemon Center.
        try:
            if not getattr(state, "pc_boxes", None):
                snap = self.decoder.read_state(read_all_pc_boxes=True)
                state.pc_boxes = getattr(snap, "pc_boxes", None) or {}
        except Exception:
            pass
        if self._pending_failure:
            try:
                pre = self.planner.prerequisite_task(state, ledger, self._pending_failure)
                if pre is not None:
                    cands.append(pre)
            except Exception:
                pass
        if not party_needs_healing(state, ledger):
            # Even-party training is a standing Barrett order (2026-12-18): while the
            # bench is not even (weakest more than 2 below the second-highest, carry
            # excluded), the even-train order is always offered first.  It must NOT
            # depend on memory.goal_focus: the commander overwrote goal_focus back to
            # beat_major_trainers and the weakest mons sat at L4-8 all session.
            # Exception: before Bill's S.S. Ticket, Cerulean's south exit is script-
            # blocked and low-level west Kanto is unreachable; offer the ticket quest
            # instead of training on high-level Route4.
            try:
                from .planner import needs_bill_ss_ticket, needs_hm_cut
                if needs_bill_ss_ticket(state):
                    cands.append(Task("quest", (("id", "bill_ss_ticket"),)))
                elif not needs_hm_cut(state):
                    from .ledger import even_party_state
                    lv = [int(p.level) for p in state.party if not getattr(p, "is_egg", False)]
                    if len(lv) >= 2 and not even_party_state(lv)[0]:
                        cands.append(Task("train", (("even", 1), ("spread", 2))))
            except Exception:
                pass
        try:
            cands.extend(self.planner.candidate_tasks(state, ledger))
            # The old unconditional strip of the even-train candidate whenever an
            # hm_cut quest was merely OFFERED removed it before guard/macro
            # filtering; the unlock-priority filter below now hides grinding only
            # when an unlock candidate is actually executable.
        except Exception:
            pass
        self._last_raw_candidates = list(cands)
        for t in cands:
            if t.key in seen:
                continue
            if not self.guard.task_retry_allowed(t.key, state_fp):
                blocked[t.key] = "retry cooldown after failures"
                continue
            if self.memory is not None:
                gate = self.memory.macro_gate(t.key, ledger, self.step_count)
                if gate:
                    blocked[t.key] = gate
                    continue
            seen.add(t.key)
            out.append(t)
        if self.memory is not None and self.memory.goal_rotation_due():
            old_goal = str(getattr(self.memory, "goal_focus", "") or "")
            if old_goal:
                # Hide orders that remap to the expired canonical goal; every
                # other candidate stays so the model chooses what to work on
                # now (including a custom goal it defines via goal_focus).
                kept: List[Task] = []
                for t in out:
                    if goal_for_task(t) == old_goal:
                        blocked[t.key] = f"30m goal cap on {old_goal}; pick a different goal"
                    else:
                        kept.append(t)
                out = kept
        # Progression-unlock ordering (after guard/cooldown filtering): when an
        # HM Cut quest or a cut_tree that has not already been cleared is
        # executable now, list it first.  Do NOT hide the other candidates:
        # cut trees regrow on every map reload, so a tree whose macro outcome is
        # already "ok" is traversal maintenance, not an unlock.  Treating any
        # offered cut_tree as an exclusive unlock hid every goal candidate and
        # looped the bot between the same respawned trees for days.
        def _is_unlock(t: Task) -> bool:
            if t.kind == "quest" and t.param_dict.get("id") == "hm_cut":
                return True
            if t.kind != "cut_tree":
                return False
            row = None
            if self.memory is not None:
                row = self.memory.macro.get(t.key)
            return str((row or {}).get("outcome") or "") != "ok"

        unlock = [t for t in out if _is_unlock(t)]
        if unlock:
            rest = [t for t in out if t not in unlock]
            out = unlock + rest
        # A cut tree whose macro outcome is already "ok" was cut before and
        # regrew on map reload.  Offer it only when cutting it actually opens a
        # route to a target that is unreachable right now (next major fight,
        # nearest unvisited landmark, heal map).  Otherwise the decider keeps
        # re-picking respawned trees and leaves the map before the opened path
        # is used, so the trees respawn and the loop never ends.
        self._needed_cuts: List[Task] = []
        if self.memory is not None:
            targets = self._cut_targets(state, ledger)
            unreachable = [m for m in targets
                           if m != (state.map_name or "")
                           and self.world.find_region_route(state.map_name or "", (state.x, state.y), m) is None]
            kept: List[Task] = []
            for t in out:
                if t.kind != "cut_tree":
                    kept.append(t)
                    continue
                row = self.memory.macro.get(t.key) or {}
                if str(row.get("outcome") or "") != "ok":
                    kept.append(t)
                    continue
                opened = self._cut_opens_target(t, state, unreachable) if unreachable else None
                if opened is not None:
                    kept.append(t)
                    self._needed_cuts.append((targets.index(opened), t))
                else:
                    blocked[t.key] = "tree already cut; regrows on reload (opens nothing new now)"
            out = kept
            self._needed_cuts.sort(key=lambda pair: pair[0])
            self._needed_cuts = [t for _, t in self._needed_cuts]
        return out, blocked

    def _cut_targets(self, state: GameStateV2, ledger: ProgressLedger) -> List[str]:
        """Maps the bot currently wants to reach (for cut-tree need checks)."""
        out: List[str] = []
        try:
            nxt = self.planner.next_major_fight(ledger)
            if nxt and nxt.get("map"):
                out.append(str(nxt["map"]))
        except Exception:
            pass
        try:
            tm = self.planner.nearest_unvisited_landmark(ledger)
            if tm:
                out.append(str(tm))
        except Exception:
            pass
        try:
            hm = self.world.heal_map_for(state.map_name or ledger.map_name)
            if hm:
                out.append(str(hm))
        except Exception:
            pass
        seen: Set[str] = set()
        return [m for m in out if not (m in seen or seen.add(m))]

    def _cut_opens_target(self, t: Task, state: GameStateV2,
                          unreachable: List[str]) -> Optional[str]:
        """Return the first unreachable target this cut makes reachable, else None."""
        mname = str(t.param_dict.get("map") or "")
        xy = (int(t.param_dict.get("x") or 0), int(t.param_dict.get("y") or 0))
        if not mname or mname not in self.world.maps:
            return None
        key = (mname, xy[0], xy[1])
        was = key in self.world.cut_trees
        self.world.mark_cut_tree(mname, xy)
        try:
            for target in unreachable:
                if target == (state.map_name or ""):
                    continue
                if self.world.find_region_route(state.map_name or "", (state.x, state.y), target) is not None:
                    return target
        finally:
            if not was:
                self.world.cut_trees.discard(key)
                self.world._apply_cut_tree_caches()
        return None

    def _loss_review_needed(self) -> bool:
        for row in list(self.recent_outcomes)[-8:]:
            blob = f"{row.get('detail', '')} {row.get('reason', '')} {row.get('outcome', '')}".lower()
            if any(k in blob for k in ("whiteout", "blacked out", "lost the battle", "loss")):
                return True
        return False

    def _build_commander_digest(self, state: GameStateV2, ledger: ProgressLedger,
                                candidates: List[Task], blocked: Dict[str, str], epoch: int) -> Dict[str, Any]:
        cur_order = self.active_task.label if self.active_task is not None else ""
        order_status = ""
        if self._pending_failure:
            order_status = f"last failed: {self._pending_failure.get('reason', '')}"
        try:
            age = int(getattr(self.guard, "_task_steps", 0))
        except Exception:
            age = 0
        return commander_digest(
            state, ledger, self.world, self.memory,
            context_version=epoch,
            candidates=candidates,
            current_order=cur_order,
            order_status=order_status,
            order_age_steps=age,
            recent_outcomes=list(self.recent_outcomes)[-8:],
            extra={
                "step": self.step_count,
                "blocked_reasons": dict(blocked),
                "loss_review_needed": self._loss_review_needed(),
                "notes": list(self._commander_notes)[:5],
            },
        )

    def _publish_commander_digest(self, digest: Dict[str, Any], epoch: int, candidates: List[Task]) -> None:
        try:
            sig: Any = (int(epoch), tuple(sorted(c.key for c in candidates)),
                        int(self.step_count) // self._commander_publish_every)
        except Exception:
            sig = (int(epoch), int(self.step_count))
        with self._cmd_lock:
            if sig == self._cmd_last_published_sig:
                return
            self._cmd_last_published_sig = sig
            self._cmd_digest = digest
            self._cmd_request_sig = sig
            self._cmd_request_epoch = int(epoch)
            self._cmd_done_sig = None

    def _wait_commander_proposal(self, epoch: int, valid_keys: Set[str]) -> Any:
        deadline = time.time() + self._commander_wait_sec
        last_any: Any = None
        while time.time() < deadline:
            with self._cmd_lock:
                rec = self._cmd_proposal
            if rec is not None and int(rec.get("epoch", -1)) == int(epoch):
                prop = rec.get("proposal")
                last_any = prop
                order = str(getattr(prop, "order", "") or "")
                if bool(getattr(prop, "ok", False)) and order in valid_keys:
                    return prop
            time.sleep(0.15)
        with self._cmd_lock:
            rec = self._cmd_proposal
        if rec is not None and int(rec.get("epoch", -1)) == int(epoch):
            return rec.get("proposal")
        return last_any

    def _commit_commander_decision(self, prop: Any, chosen: Task, *,
                                   held: bool, error: str,
                                   state: GameStateV2, ledger: ProgressLedger) -> None:
        patch_applied: Dict[str, Any] = {}
        patch_errors: List[str] = []
        now = time.time()
        rotation_due = bool(self.memory is not None and self.memory.goal_rotation_due(now))
        old_focus = str(getattr(self.memory, "goal_focus", "") or "")
        if (not held) and self.memory is not None and isinstance(getattr(prop, "memory_patch", None), dict) and prop.memory_patch:
            try:
                patch_applied, patch_errors = self.memory.apply_patch(
                    prop.memory_patch, state=state, ledger=ledger, world=self.world,
                    step=self.step_count, now=now)
            except Exception as exc:
                patch_errors = [f"apply_patch error: {type(exc).__name__}: {exc}"]
            if patch_errors:
                self._commander_notes = [f"memory_patch rejected: {e}"[:160] for e in patch_errors][:5]
            else:
                self._commander_notes = []
                try:
                    self.memory.save(self.state_dir)
                except Exception:
                    pass
        if (not held) and self.memory is not None:
            # Goal focus must describe current work.  Explicit model goal_focus
            # wins.  Otherwise canonical goals auto-follow the chosen task;
            # custom goal strings persist until the model changes them or the
            # 30-minute cap rotates the goal.  When the cap is due the model's
            # own new goal (canonical or custom) is used, else the chosen
            # task's mapped goal or a derived custom label; there is no fixed
            # rotation order.
            try:
                mapped = goal_for_task(chosen)
                done = False
                if mapped:
                    try:
                        done = bool(ledger.goals(self.world).get(mapped, {}).get("done"))
                    except Exception:
                        pass
                current_goal = str(getattr(self.memory, "goal_focus", "") or "")
                if rotation_due:
                    new_goal = ""
                    patch_focus = str(patch_applied.get("goal_focus") or "").strip()
                    if patch_focus and patch_focus != old_focus:
                        new_goal = patch_focus
                    elif mapped and mapped != old_focus and not done:
                        new_goal = mapped
                    elif chosen.kind not in _GOAL_ROTATION_NEUTRAL_KINDS:
                        new_goal = self._custom_goal_for_task(chosen)
                    if new_goal and new_goal != current_goal:
                        if self.memory.set_goal_focus(new_goal, step=int(self.step_count or 0), now=now):
                            try:
                                self.memory.save(self.state_dir)
                            except Exception:
                                pass
                else:
                    set_from_task = bool(
                        mapped
                        and mapped != current_goal
                        and not done
                        and "goal_focus" not in patch_applied
                        and current_goal in GOAL_IDS
                    )
                    if set_from_task:
                        if self.memory.set_goal_focus(mapped, step=int(self.step_count or 0), now=now):
                            try:
                                self.memory.save(self.state_dir)
                            except Exception:
                                pass
            except Exception:
                pass
        self._last_committed_key = chosen.key
        try:
            from .commander import decision_line
            if held:
                self._commander_log(f"[v10 commander] hold {chosen.key} (err: {str(error)[:120]})")
            else:
                self._commander_log(decision_line(prop))
        except Exception:
            pass
        self.commander_state = {
            "order": chosen.key,
            "chosen_label": chosen.label,
            "why": str(getattr(prop, "why", "") or ""),
            "team": str(getattr(prop, "team", "") or ""),
            "loss_review": str(getattr(prop, "loss_review", "") or ""),
            "ok": bool(getattr(prop, "ok", False)) and not held,
            "held": bool(held),
            "error": str(error or "")[:200],
            "model": str(getattr(prop, "model", "") or ""),
            "latency_ms": int(getattr(prop, "latency_ms", 0) or 0),
            "context_version": int(self._decision_seq),
            "step": int(self.step_count),
            "patch_applied": bool(patch_applied),
            "patch_errors": list(patch_errors)[:3],
            "goal_focus": getattr(self.memory, "goal_focus", "") if self.memory is not None else "",
            "plan_version": int(getattr(self.memory, "plan_version", 0) or 0) if self.memory is not None else 0,
        }
        try:
            hist_row = dict(self.commander_state)
            hist_row["ts"] = time.time()
            self.commander_history.append(hist_row)
        except Exception:
            pass
        self.record_outcome({"event": "commander_decision", "order": chosen.key,
                             "why": str(getattr(prop, "why", "") or "")[:100],
                             "held": bool(held)})

    def _idle_recovery_candidate(self, state: GameStateV2, ledger: ProgressLedger,
                                 state_fp: str) -> Optional[Task]:
        """Pick ONE blocked candidate to retry when nothing is executable.

        Every candidate is either on a retry cooldown (guard) or macro-gated for
        repeated no-progress attempts.  With no executable candidate the engine
        idles forever and the watchdog only logs "aborted stuck order xN" (MtMoon_B2F
        with 0 Poke Balls, 19:21 local: x84 aborts, 0 progress).  Nothing makes
        progress while idle, so expire the gates of one blocked candidate per pass,
        rotating through the list, and let the normal skill/loop guard bound the try.
        """
        try:
            cands, blocked = self._build_decision_candidates(state, ledger, state_fp)
        except Exception:
            return None
        # Guard retry cooldowns ("retry cooldown after failures") are intentionally
        # NOT lifted here: tests require a repeatedly failing task to stay paused
        # (max_task_retries), and only macro-gated "repeated" candidates rotate.
        pool = [t for t in (self._last_raw_candidates or [])
                if t.key in blocked and str(blocked.get(t.key, "")).startswith("repeated")]
        if not pool or self._recovery_left <= 0:
            return None
        self._recovery_left -= 1
        self._recovery_pick = True
        pick = pool[self._recovery_cursor % len(pool)]
        self._recovery_cursor += 1
        was = str(blocked.get(pick.key, ""))
        try:
            self.guard.clear_task_failure(pick.key)
        except Exception:
            pass
        if self.memory is not None:
            try:
                self.memory.lift_macro_gate(pick.key, int(self.step_count))
            except Exception:
                pass
        self.record_outcome({"event": "idle_recovery", "order": pick.key,
                             "reason": was[:140]})
        return pick

    def _commander_select(self, state: GameStateV2, ledger: ProgressLedger, state_fp: str) -> Dict[str, Any]:
        """Ask the local model for the next order; commit only a live candidate."""
        cands, blocked = self._build_decision_candidates(state, ledger, state_fp)
        if not cands:
            return {"task": None, "wait": False, "error": ""}
        by_key = {t.key: t for t in cands}
        needed = [t for t in getattr(self, "_needed_cuts", []) if t.key in by_key]
        if needed:
            # Geometric prerequisite the decider cannot infer: the target is
            # blocked by a respawned tree and cutting this one opens the route.
            # The model kept choosing explore/catch/pc_swap that failed with
            # "no static route" while this cut sat in the candidate list.
            from types import SimpleNamespace
            pick = needed[0]
            prop = SimpleNamespace(
                ok=True, order=pick.key,
                why=f"route to the current target is blocked; cutting {pick.label} opens it",
                team="", loss_review="", model="harness", latency_ms=0,
                memory_patch={})
            self._commit_commander_decision(prop, pick, held=False, error="",
                                            state=state, ledger=ledger)
            return {"task": pick, "wait": False, "error": ""}
        epoch = int(self._decision_seq)
        digest = self._build_commander_digest(state, ledger, cands, blocked, epoch)
        if self._commander_threaded:
            self._publish_commander_digest(digest, epoch, cands)
            prop = self._wait_commander_proposal(epoch, set(by_key.keys()))
        else:
            try:
                prop = self.commander.propose(digest, context_version=epoch)
            except Exception as exc:
                return self._commander_fail(state, ledger, by_key, None,
                                            f"{type(exc).__name__}: {exc}")
            if prop is None:
                return self._commander_fail(state, ledger, by_key, None, "no proposal returned")
        ok = bool(getattr(prop, "ok", False))
        order = str(getattr(prop, "order", "") or "")
        if ok and order in by_key:
            chosen = by_key[order]
            self._commit_commander_decision(prop, chosen, held=False, error="",
                                            state=state, ledger=ledger)
            return {"task": chosen, "wait": False, "error": ""}
        err = str(getattr(prop, "error", "") or "") or (
            f"order {order!r} is not a live candidate" if order else "proposal not usable")
        return self._commander_fail(state, ledger, by_key, prop, err)

    def _commander_fail(self, state: GameStateV2, ledger: ProgressLedger, by_key: Dict[str, Task],
                        prop: Any, error: str) -> Dict[str, Any]:
        """No valid decision: hold the last committed order if still live, else wait."""
        try:
            from .commander import decision_line
            if prop is not None and hasattr(prop, "ok"):
                self._commander_log(decision_line(prop))
            self._commander_log(f"[v10 commander] no decision ({str(error)[:160]}); "
                                f"last order {self._last_committed_key or '-'}")
        except Exception:
            pass
        if self._last_committed_key and self._last_committed_key in by_key:
            chosen = by_key[self._last_committed_key]
            self._commit_commander_decision(prop, chosen, held=True, error=error,
                                            state=state, ledger=ledger)
            return {"task": chosen, "wait": False, "error": error}
        self.commander_state = {
            "order": "", "chosen_label": "", "why": "", "team": "",
            "loss_review": str(getattr(prop, "loss_review", "") or ""),
            "ok": False, "held": False, "error": str(error)[:200],
            "model": str(getattr(prop, "model", "") or ""),
            "latency_ms": int(getattr(prop, "latency_ms", 0) or 0),
            "context_version": int(self._decision_seq), "step": int(self.step_count),
            "patch_applied": False, "patch_errors": [],
            "goal_focus": getattr(self.memory, "goal_focus", "") if self.memory is not None else "",
            "plan_version": int(getattr(self.memory, "plan_version", 0) or 0) if self.memory is not None else 0,
        }
        try:
            hist_row = dict(self.commander_state)
            hist_row["ts"] = time.time()
            self.commander_history.append(hist_row)
        except Exception:
            pass
        return {"task": None, "wait": True, "error": error}

    def close(self) -> None:
        self.stop_commander()
        try:
            self.driver.close()
        except Exception:
            pass
