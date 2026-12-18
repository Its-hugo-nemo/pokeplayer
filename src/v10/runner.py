"""V10 single-writer task runner.

The runner is the only object that reads RAM, picks a task, executes a skill
step and writes persistent state.  It has no supervisor thread, no override
methods and no LLM calls in the hot loop: one state, one ledger, one task.
"""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .ledger import ProgressLedger, V10MemoryReader
from .loopguard import GuardDecision, LoopGuard, durable_fingerprint
from .planner import Planner, Task, party_needs_healing
from .skills import (
    BattleSkill, ChallengeSkill, HealSkill, NavigateSkill, SkillContext, SkillOutcome,
    ShopSkill, build_skill,
)
from .world import World

_CLOSE_MENU_SCREENS = ("START_MENU", "BAG_MENU", "PC_STORAGE", "SUMMARY_SCREEN")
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
        self.recent_outcomes: Deque[Dict[str, Any]] = deque(maxlen=16)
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
        self._pending_failure: Optional[Dict[str, Any]] = None
        self._loaded_ledger_persist: Optional[Dict[str, Any]] = None
        if self.state_dir:
            lp = self.state_dir / "v10_ledger.json"
            if lp.exists():
                try:
                    self._loaded_ledger_persist = json.loads(lp.read_text())
                except Exception:
                    self._loaded_ledger_persist = None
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

    def _advance_overworld_screen(self, state: GameStateV2, ledger: ProgressLedger, state_fp: str) -> TickResult:
        """Deterministic handling for non-battle modal screens; postcondition: advances RAM screen/dialogue or emits bounded stall."""
        if state.ui_screen == "EVOLUTION":
            ok, st = self.driver.wait_until(lambda s: s.ui_screen != "EVOLUTION", max_frames=240)
            for _ in range(8):
                if ok:
                    break
                ok, st = self.driver.tap_button("A", predicate=lambda s: s.ui_screen != "EVOLUTION", max_frames=45)
            return self._tick_tail(st, "done" if ok else "running", "evolution", "evolution", action_key="evolution",
                                   progress=ok, extra_checkpoint=False)
        if state.ui_screen == "NAMING":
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
        # Field locked / dialogue / prompt screens in the overworld.
        if state.ui_screen != "OVERWORLD" or state.field_locked:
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
            return self._tick_tail(st, "done" if changed else "running",
                                   f"advanced {state.ui_screen} -> {st.ui_screen}", "overworld_screen",
                                   action_key=key, progress=changed, extra_checkpoint=False)
        return TickResult(self.step_count, "running", "unhandled screen")

    # ----- battle ----------------------------------------------------------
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
            for slot, (pp, mname) in enumerate(zip(state.party[0].pp if state.party else [], state.party[0].moves if state.party else []), start=1):
                if int(pp or 0) > 0 and mname != "-":
                    bf.execute_move(slot)
                    return
            bf.execute_struggle()
        except Exception:
            pass

    def _step_battle(self, state: GameStateV2, ledger: ProgressLedger, state_fp: str) -> TickResult:
        intent, target_species, allow_run = self._battle_intent()
        if ledger.enemy_shiny:
            intent, allow_run = "catch", True
        if self.active_battle is None:
            self.active_battle = BattleSkill(intent=intent, catch_species_id=target_species, allow_run=allow_run)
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
            self.active_battle = BattleSkill(intent=intent, catch_species_id=target_species, allow_run=True)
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

    def tick(self) -> TickResult:
        self.step_count += 1
        self.guard.begin_step()
        state, ledger = self._observe()
        self.ledger = ledger
        self.ctx.state = state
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
        self._prev_ledger_fp = fp_durable
        self._prev_screen_sig = screen_sig
        self._prev_state_fp = state_fp

        if not state.in_game:
            self._prev_in_battle = False
            return TickResult(self.step_count, "blocked", f"not in game ({state.ui_screen})", skill="idle")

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
        if state.ui_screen != "OVERWORLD" or state.field_locked:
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

        # 3. Stable overworld: task + skill step, single writer.
        if self.active_task is None or self.active_skill is None:
            blocked: Set[str] = set()
            if self._pending_failure and self._pending_failure.get("paused"):
                paused_key = str(self._pending_failure.get("task") or "")
                if paused_key:
                    blocked.add(paused_key)
            chosen: Optional[Task] = None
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
                return self._tick_tail(state, "idle", "no runnable task (goals done or all candidates waiting)",
                                       "planner", action_key="idle", progress=True, extra_checkpoint=True)
            self.active_task = chosen
            self.active_skill = build_skill(chosen, state, self.world, ledger)
            self._battle_escape_count = 0
            self._battle_text_no_change_presses = 0
            self.guard.set_task(chosen.key)
            self.guard.reset_for_new_task()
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

    def close(self) -> None:
        try:
            self.driver.close()
        except Exception:
            pass
