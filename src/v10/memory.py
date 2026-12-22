"""V10 model memory: authoritative facts + validated plan layer + decision digest.

Layering (agreed with Hugo, 2026-12-18):
  * FACTS  — read-only.  Computed from RAM / the RAM-derived ProgressLedger and the
             static world pack on every call (`commander_digest`).  The model never
             writes them; there is no prose store that can steer state.
  * PLAN   — model-written ONLY through `ModelMemory.apply_patch(...)`: a strict,
             atomic, schema-validated patch (goal focus, team plan, lessons).  Every
             lesson carries an evidence step and a deterministic auto-eviction rule
             (TTL + bound condition), lessons are capped, and loop/control talk is
             rejected.  Plan patches contradicting facts (unknown species/map, bad
             level/badge, done goal) are rejected.
  * MACRO  — code-owned progress tracker per task key `(kind, params)`: attempts,
             no-progress streak against a ledger-derived progress signature, and a
             cooldown gate.  Kills multi-task oscillation (challenge -> lose -> heal ->
             train -> challenge ...) that a per-step loop guard cannot see.  The digest
             carries a compact summary so the model reasons from measured repeats.

`commander_digest(...)` is the contract consumed by `src/v10/commander.py` (Hugo's
model layer) and the runner wiring.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

GOAL_IDS: Tuple[str, ...] = (
    "explore_world",
    "beat_major_trainers",
    "all_gym_badges",
    "beat_elite_four",
    "complete_pokedex",
    "even_party",
    "shiny",
)

GOAL_FOCUS_MAX_SECONDS = 30 * 60  # hard cap: rotate the active goal every <=30 min
GOAL_FOCUS_MAX_LEN = 64          # canonical IDs or a model-invented custom goal

MAX_LESSONS = 8
MAX_TEAM_TARGETS = 4
LESSON_TEXT_MAX = 160
EVIDENCE_WINDOW_STEPS = 200      # evidence_step must be within this many steps of now
DEFAULT_TTL_STEPS = 200
MIN_TTL_STEPS = 10
MAX_TTL_STEPS = 600
MACRO_MAX_NO_PROGRESS = 4        # gate after this many no-progress attempts
MACRO_COOLDOWN_STEPS = 40
MACRO_MAX_ROWS = 8

# Control/loop talk must never enter the plan (same class as the v8 note filters):
# it steers the next decision away from tasks that are merely hard or slow.
_CONTROL_RE = re.compile(
    r"cycle|loop|soft[- ]?lock|stalled|stalling|unresponsive|break the loop|"
    r"avoid (press|enter|cross|re-enter|attempt|navigat|mov|go)|"
    r"do not (enter|go|attempt|cross|re-enter|use|try|press|return)|"
    r"never (go|enter|attempt|try|return)|non[- ]productive|blocked path|"
    r"pivot to|masked by|masked after|hard[- ]blocked|grind money|money from wild|"
    r"wild .* give money|no encounters during|yielded zero encounters|"
    r"do not re[- ]patrol",
    re.IGNORECASE,
)


def is_forbidden_plan_text(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return True
    if _CONTROL_RE.search(t):
        return True
    try:
        from ..memory_v3 import is_control_note
        if is_control_note(t):
            return True
    except Exception:
        pass
    return False


def _clean_text(v: Any, max_len: int) -> str:
    """Strip embedded JSON-key garbage the model sometimes leaks; clamp length."""
    s = str(v or "").strip()
    s = re.sub(r'",\s*"[A-Za-z_]+"\s*:', " ", s)
    s = re.sub(r"\s+", " ", s)
    return s[:max_len].strip()


def progress_signature(ledger: Any) -> str:
    """Monotonic-ish durable progress fingerprint used by the macro tracker."""
    try:
        return ":".join(str(x) for x in (
            len(ledger.badges),
            len(ledger.owned_species),
            max(ledger.party_levels) if ledger.party_levels else 0,
            len(ledger.visited_maps),
            int(ledger.money) // 100,
            len(ledger.defeated_trainers),
            len(ledger.shiny_owned),
            1 if getattr(ledger, "has_pokedex", False) else 0,
        ))
    except Exception:
        return "?"


@dataclass
class ModelMemory:
    """Plan layer + macro progress tracker.  Facts are always computed fresh."""

    goal_focus: str = ""
    team_plan: Dict[str, Any] = field(default_factory=lambda: {
        "summary": "", "lead_slot": 0, "targets": [],
    })
    lessons: List[Dict[str, Any]] = field(default_factory=list)
    plan_version: int = 0
    updated_step: int = 0
    goal_focus_step: int = 0
    goal_focus_since: int = 0
    # code-owned macro progress tracker: task_key -> counters
    macro: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _next_lesson_id: int = 1

    # ----- persistence -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_focus": self.goal_focus,
            "team_plan": self.team_plan,
            "lessons": self.lessons,
            "plan_version": self.plan_version,
            "updated_step": self.updated_step,
            "goal_focus_step": self.goal_focus_step,
            "goal_focus_since": self.goal_focus_since,
            "macro": self.macro,
            "next_lesson_id": self._next_lesson_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelMemory":
        mem = cls(
            goal_focus=str(d.get("goal_focus") or ""),
            team_plan=dict(d.get("team_plan") or {"summary": "", "lead_slot": 0, "targets": []}),
            lessons=list(d.get("lessons") or []),
            plan_version=int(d.get("plan_version") or 0),
            updated_step=int(d.get("updated_step") or 0),
            goal_focus_step=int(d.get("goal_focus_step") or d.get("updated_step") or 0),
            goal_focus_since=int(d.get("goal_focus_since") or 0),
            macro=dict(d.get("macro") or {}),
            _next_lesson_id=int(d.get("next_lesson_id") or 1),
        )
        return mem

    def save(self, state_dir: Optional[Path | str]) -> None:
        if not state_dir:
            return
        p = Path(state_dir) / "v10_plan.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(p)

    @classmethod
    def load(cls, state_dir: Optional[Path | str]) -> "ModelMemory":
        if not state_dir:
            return cls()
        p = Path(state_dir) / "v10_plan.json"
        if not p.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(p.read_text()))
        except Exception:
            return cls()

    def set_goal_focus(self, focus: str, *, step: int = 0,
                       now: Optional[float] = None) -> bool:
        """Set the active goal, starting the 30-minute clock on a real change."""
        focus = str(focus or "").strip()
        if focus == self.goal_focus:
            return False
        self.goal_focus = focus
        self.goal_focus_step = int(step or 0)
        self.goal_focus_since = int(now if now is not None else time.time())
        return True

    def ensure_goal_focus_clock(self, now: Optional[float] = None) -> bool:
        """Initialize the clock for a legacy plan that predates goal_focus_since."""
        if self.goal_focus and not self.goal_focus_since:
            self.goal_focus_since = int(now if now is not None else time.time())
            return True
        return False

    def goal_age_seconds(self, now: Optional[float] = None) -> int:
        if not self.goal_focus or not self.goal_focus_since:
            return 0
        t = float(now if now is not None else time.time())
        return max(0, int(t - int(self.goal_focus_since)))

    def goal_rotation_due(self, now: Optional[float] = None) -> bool:
        return bool(self.goal_focus) and self.goal_age_seconds(now) >= GOAL_FOCUS_MAX_SECONDS

    # ----- lessons: eviction / pruning ------------------------------------
    def _lesson_evicted(self, lesson: Dict[str, Any], ledger: Any, step: int) -> bool:
        try:
            if int(lesson.get("expires_step", 0) or 0) <= int(step):
                return True
            kind = str(lesson.get("bind_kind") or "")
            val = lesson.get("bind_value", "")
            if kind == "map":
                return str(getattr(ledger, "map_name", "")) != str(val)
            if kind == "battle":
                return str(getattr(ledger, "map_name", "")) != str(val)
            if kind == "level":
                return (max(ledger.party_levels) if ledger.party_levels else 0) >= int(val)
            if kind == "badge":
                return len(ledger.badges) != int(val)
        except Exception:
            return True
        return False

    def prune(self, ledger: Any, step: int) -> List[int]:
        """Drop expired / fact-invalidated lessons; return removed ids."""
        removed: List[int] = []
        kept: List[Dict[str, Any]] = []
        for les in self.lessons:
            if self._lesson_evicted(les, ledger, step):
                removed.append(int(les.get("id", 0) or 0))
            else:
                kept.append(les)
        self.lessons = kept
        return removed

    # ----- plan patch: strict, atomic, fact-validated ---------------------
    def apply_patch(
        self,
        patch: Any,
        *,
        state: Any = None,
        ledger: Any = None,
        world: Any = None,
        step: int = 0,
        now: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Validate + apply a model `memory_patch`.  Atomic: any error rejects all.

        Allowed keys: goal_focus (str), team_plan (dict), lessons_add (list),
        lessons_remove (list of int ids).  Returns (applied_patch_or_empty, errors).
        """
        if not isinstance(patch, dict) or not patch:
            return {}, []
        errors: List[str] = []
        allowed = {"goal_focus", "team_plan", "lessons_add", "lessons_remove"}
        unknown = set(patch) - allowed
        if unknown:
            errors.append(f"unknown patch keys: {sorted(unknown)}")

        new_focus = None
        if "goal_focus" in patch:
            gf = _clean_text(patch.get("goal_focus", ""), GOAL_FOCUS_MAX_LEN + 1)
            if len(gf) > GOAL_FOCUS_MAX_LEN:
                errors.append(f"goal_focus longer than {GOAL_FOCUS_MAX_LEN} chars")
            elif gf and is_forbidden_plan_text(gf):
                errors.append("goal_focus contains control/loop talk")
            elif gf and gf in GOAL_IDS and ledger is not None and world is not None:
                try:
                    if ledger.goals(world).get(gf, {}).get("done"):
                        errors.append(f"goal_focus {gf!r} is already done")
                except Exception:
                    pass
            # Any other short text is a custom goal the model defined (e.g.
            # "Catch Drowzee" or "Make Abra battle-ready"); only canonical IDs
            # are checked against ledger progress/done.
            new_focus = gf

        new_team = None
        if "team_plan" in patch:
            tp = patch.get("team_plan")
            if not isinstance(tp, dict):
                errors.append("team_plan must be an object")
            else:
                extra = set(tp) - {"summary", "lead_slot", "targets"}
                if extra:
                    errors.append(f"team_plan unknown keys: {sorted(extra)}")
                summary = _clean_text(tp.get("summary", ""), 220)
                if summary and is_forbidden_plan_text(summary):
                    errors.append("team_plan.summary contains control/loop talk")
                try:
                    lead = int(tp.get("lead_slot", 0) or 0)
                except Exception:
                    lead = -1
                if not (0 <= lead <= 6):
                    errors.append("team_plan.lead_slot must be 0..6")
                targets = tp.get("targets", [])
                if not isinstance(targets, list) or len(targets) > MAX_TEAM_TARGETS:
                    errors.append(f"team_plan.targets must be a list of <= {MAX_TEAM_TARGETS}")
                    targets = []
                clean_targets: List[Dict[str, Any]] = []
                for t in targets:
                    if not isinstance(t, dict):
                        errors.append("team_plan target must be an object")
                        continue
                    try:
                        sid = int(t.get("species_id", 0) or 0)
                    except Exception:
                        sid = 0
                    role = _clean_text(t.get("role", ""), 48)
                    if sid <= 0:
                        errors.append("team_plan target needs species_id")
                        continue
                    known = False
                    if world is not None:
                        try:
                            known = sid in set(world.obtainable_species)
                        except Exception:
                            known = False
                    if ledger is not None:
                        try:
                            known = known or sid in set(ledger.owned_species)
                        except Exception:
                            pass
                    if world is not None and ledger is not None and not known:
                        errors.append(f"team_plan target species_id {sid} is not obtainable/owned")
                        continue
                    if role and is_forbidden_plan_text(role):
                        errors.append("team_plan target role contains control/loop talk")
                        continue
                    clean_targets.append({"species_id": sid, "role": role})
                new_team = {"summary": summary, "lead_slot": lead if 0 <= lead <= 6 else 0,
                            "targets": clean_targets}

        remove_ids: List[int] = []
        if "lessons_remove" in patch:
            lr = patch.get("lessons_remove") or []
            if not isinstance(lr, list):
                errors.append("lessons_remove must be a list of lesson ids")
            else:
                try:
                    remove_ids = [int(x) for x in lr]
                except Exception:
                    errors.append("lessons_remove must contain integer ids")

        add_lessons: List[Dict[str, Any]] = []
        if "lessons_add" in patch:
            la = patch.get("lessons_add") or []
            if not isinstance(la, list):
                errors.append("lessons_add must be a list")
                la = []
            max_level = max(ledger.party_levels) if (ledger is not None and ledger.party_levels) else 0
            for raw in la:
                if not isinstance(raw, dict):
                    errors.append("lesson must be an object")
                    continue
                text = _clean_text(raw.get("text", ""), LESSON_TEXT_MAX)
                if len(text) < 3:
                    errors.append("lesson.text too short")
                    continue
                if is_forbidden_plan_text(text):
                    errors.append(f"lesson rejected (control/loop talk): {text[:40]!r}")
                    continue
                try:
                    ev = int(raw.get("evidence_step", 0) or 0)
                except Exception:
                    ev = 0
                if ev <= 0:
                    errors.append("lesson requires evidence_step")
                    continue
                if step and ev > step + 5:
                    errors.append(f"lesson evidence_step {ev} is in the future (step {step})")
                    continue
                if step:
                    ev = min(ev, int(step))
                kind = str(raw.get("bind_kind") or "").strip().lower()
                if kind not in ("", "map", "battle", "level", "badge"):
                    errors.append(f"lesson bind_kind {kind!r} invalid")
                    continue
                val: Any = raw.get("bind_value", "")
                if kind in ("map", "battle"):
                    val = str(val or "").strip()
                    if not val:
                        # An empty map/battle bind is evicted by the very next prune
                        # (ledger.map_name != "") — reject it at add time instead.
                        errors.append(f"lesson bind_kind {kind!r} requires a non-empty bind_value")
                        continue
                    if world is not None and val not in getattr(world, "maps", {}):
                        errors.append(f"lesson bind map {val!r} unknown")
                        continue
                elif kind == "level":
                    try:
                        val = int(val)
                    except Exception:
                        errors.append("lesson bind_value must be a level int")
                        continue
                    if not (1 <= val <= 100):
                        errors.append("lesson bind level out of range")
                        continue
                    if val <= max_level:
                        errors.append("lesson bind level already reached")
                        continue
                elif kind == "badge":
                    # bind_value = the badge count at lesson time; the lesson is
                    # evicted once the badge count changes (e.g. "beat Brock next").
                    try:
                        val = int(val)
                    except Exception:
                        errors.append("lesson bind badge must be an int")
                        continue
                    if ledger is not None and val != len(ledger.badges):
                        errors.append("lesson bind badge must equal the current badge count")
                        continue
                else:
                    val = ""
                try:
                    ttl = int(raw.get("ttl_steps", DEFAULT_TTL_STEPS) or DEFAULT_TTL_STEPS)
                except Exception:
                    ttl = DEFAULT_TTL_STEPS
                ttl = max(MIN_TTL_STEPS, min(MAX_TTL_STEPS, ttl))
                add_lessons.append({
                    "text": text,
                    "evidence_step": ev,
                    "created_step": int(step),
                    "expires_step": int(step) + ttl,
                    "bind_kind": kind,
                    "bind_value": val,
                })

        if errors:
            return {}, errors

        applied: Dict[str, Any] = {}
        if new_focus is not None:
            self.set_goal_focus(new_focus, step=int(step or 0), now=now)
            applied["goal_focus"] = new_focus
        if new_team is not None:
            self.team_plan = new_team
            applied["team_plan"] = new_team
        if remove_ids:
            before = self.lessons
            before_ids = {int(l.get("id", 0)) for l in before}
            self.lessons = [l for l in before if int(l.get("id", 0)) not in set(remove_ids)]
            # Report ids actually removed, not a prefix of the requested list.
            removed_ids = [int(i) for i in remove_ids if int(i) in before_ids]
            applied["lessons_remove"] = removed_ids
        if add_lessons:
            if ledger is not None:
                self.prune(ledger, step)
            added_ids: List[int] = []
            for les in add_lessons:
                if len(self.lessons) >= MAX_LESSONS:
                    break
                les = dict(les)
                les["id"] = self._next_lesson_id
                self._next_lesson_id += 1
                self.lessons.append(les)
                added_ids.append(les["id"])
            applied["lessons_add"] = added_ids
        self.plan_version += 1
        self.updated_step = int(step)
        return applied, []

    # ----- code-owned macro progress tracker ------------------------------
    def record_attempt(self, task_key: str, ledger: Any, step: int,
                       outcome: str = "", reason: str = "") -> Dict[str, Any]:
        """Record one task attempt (called by the runner at a task boundary)."""
        key = str(task_key or "")
        if not key:
            return {}
        sig = progress_signature(ledger)
        row = self.macro.get(key) or {
            "attempts": 0, "no_progress": 0, "first_step": int(step),
            "last_step": int(step), "progress_sig": sig,
            "outcome": "", "reason": "", "retry_after_step": 0,
        }
        if row.get("progress_sig") != sig:
            row["no_progress"] = 0
            row["retry_after_step"] = 0
            row["progress_sig"] = sig
        row["attempts"] = int(row.get("attempts", 0)) + 1
        row["no_progress"] = int(row.get("no_progress", 0)) + 1
        row["last_step"] = int(step)
        row["outcome"] = str(outcome or "")[:60]
        row["reason"] = str(reason or "")[:60]
        if row["no_progress"] >= MACRO_MAX_NO_PROGRESS:
            row["retry_after_step"] = int(step) + MACRO_COOLDOWN_STEPS
        self.macro[key] = row
        if len(self.macro) > 64:
            # keep the most recently attempted rows
            keep = sorted(self.macro.items(), key=lambda kv: kv[1].get("last_step", 0), reverse=True)[:48]
            self.macro = dict(keep)
        return row

    def macro_gate(self, task_key: str, ledger: Any, step: int) -> Optional[str]:
        """Return a short reason when a task is macro-gated, else None."""
        row = self.macro.get(str(task_key or ""))
        if not row:
            return None
        sig = progress_signature(ledger)
        if row.get("progress_sig") != sig:
            return None
        if int(row.get("no_progress", 0)) < MACRO_MAX_NO_PROGRESS:
            return None
        if int(step) < int(row.get("retry_after_step", 0) or 0):
            left = int(row.get("retry_after_step", 0)) - int(step)
            return (f"repeated {row.get('no_progress')}x without progress "
                    f"(last: {row.get('outcome') or 'attempt'}; retry in {left} steps; "
                    f"a progress change lifts this gate)")
        return None

    def lift_macro_gate(self, task_key: str, step: int) -> bool:
        """Expire a pending macro cooldown so the runner can test one blocked order.

        Used by the runner's idle recovery: when every candidate is macro-gated the
        engine has nothing left to try and idles forever, so it lifts the cooldown
        of one blocked candidate per idle pass.  The row keeps its no_progress count,
        so one more failed attempt re-arms the cooldown (record_attempt).
        """
        row = self.macro.get(str(task_key or ""))
        if not row:
            return False
        if (int(row.get("no_progress", 0)) >= MACRO_MAX_NO_PROGRESS
                and int(step) < int(row.get("retry_after_step", 0) or 0)):
            row["retry_after_step"] = int(step)
            return True
        return False

    def rebase_step_clock(self, step: int) -> int:
        """Re-base macro rows persisted by an earlier run whose step clock restarted.

        A cooldown measured in the old run's steps (retry_after_step=2036) would
        never lift when the new run starts counting at 0/481: with every
        candidate macro-gated the engine idles "no runnable task" for minutes
        (Route2 18:04 UTC right after resume).  Rows from the future clock lose
        their pending cooldown; the no-progress streak is kept so the task
        re-gates after one more attempt.
        """
        n = 0
        now = int(step)
        for row in self.macro.values():
            try:
                if int(row.get("last_step", 0) or 0) > now:
                    row["last_step"] = now
                    row["retry_after_step"] = min(int(row.get("retry_after_step", 0) or 0), now)
                    n += 1
            except (TypeError, ValueError):
                continue
        return n

    def macro_summary(self, max_rows: int = MACRO_MAX_ROWS) -> List[Dict[str, Any]]:
        rows = sorted(self.macro.items(), key=lambda kv: kv[1].get("last_step", 0), reverse=True)
        out: List[Dict[str, Any]] = []
        for key, r in rows[:max_rows]:
            if int(r.get("no_progress", 0)) < 2 and int(r.get("attempts", 0)) < 2:
                continue
            out.append({
                "task_key": key,
                "attempts": int(r.get("attempts", 0)),
                "no_progress": int(r.get("no_progress", 0)),
                "last_step": int(r.get("last_step", 0)),
                "retry_after_step": int(r.get("retry_after_step", 0) or 0),
                "outcome": r.get("outcome", ""),
                "reason": r.get("reason", ""),
            })
        return out


# ----- digest (facts read-only + plan + candidates + outcomes) -----------------

def _party_rows(state: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in (getattr(state, "party", None) or []):
        rows.append({
            "slot": int(getattr(p, "slot", 0) or 0),
            "species": str(getattr(p, "species", "") or ""),
            "species_id": int(getattr(p, "species_id", 0) or 0),
            "level": int(getattr(p, "level", 0) or 0),
            "hp": int(getattr(p, "hp", 0) or 0),
            "max_hp": int(getattr(p, "max_hp", 0) or 0),
            "hp_pct": int(getattr(p, "hp_pct", 0) or 0),
            "status": str(getattr(p, "status_code", "OK") or "OK"),
            "moves": [str(m) for m in (getattr(p, "moves", None) or [])][:4],
        })
    return rows


def _pc_box_rows(state: Any, limit: int = 24) -> Tuple[List[Dict[str, Any]], int]:
    """Compact Bill's PC summary: box, slot, species, level; highest level first."""
    raw: List[Dict[str, Any]] = []
    boxes = getattr(state, "pc_boxes", None) or {}
    try:
        iterable = boxes.items() if isinstance(boxes, dict) else enumerate(boxes, start=1)
        for box_no, mons in iterable:
            for m in (mons or []):
                if getattr(m, "is_egg", False):
                    continue
                raw.append({
                    "box": int(getattr(m, "box", box_no) or box_no or 0),
                    "slot": int(getattr(m, "slot", 0) or 0),
                    "species": str(getattr(m, "species", "") or ""),
                    "species_id": int(getattr(m, "species_id", 0) or 0),
                    "level": int(getattr(m, "level", 0) or 0),
                    "nickname": str(getattr(m, "nickname", "") or ""),
                })
    except Exception:
        return [], 0
    total = len(raw)
    raw.sort(key=lambda r: (-r["level"], r["box"], r["slot"]))
    return raw[:limit], total


def goal_for_task(task: Any) -> str:
    """Map an executable task to the active goal its work advances."""
    if task is None:
        return ""
    kind = str(getattr(task, "kind", "") or "")
    try:
        p = dict(getattr(task, "param_dict", {}) or {})
    except Exception:
        p = {}
    if kind == "catch":
        return "complete_pokedex"
    if kind == "explore":
        return "explore_world"
    if kind == "train":
        if int(p.get("even", 0) or 0):
            return "even_party"
        if int(p.get("evolve_for", 0) or 0):
            return "complete_pokedex"
    if kind == "challenge":
        ck = str(p.get("kind", "gym") or "gym").lower()
        if ck == "gym":
            return "all_gym_badges"
        if ck in ("elite_four", "elite", "champion"):
            return "beat_elite_four"
        return "beat_major_trainers"
    return ""


def commander_digest(
    state: Any,
    ledger: Any,
    world: Any,
    memory: ModelMemory,
    *,
    context_version: int = 0,
    candidates: Optional[Iterable[Any]] = None,
    current_order: Optional[str] = None,
    order_status: str = "",
    order_age_steps: int = 0,
    recent_outcomes: Optional[Iterable[Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the compact, JSON-serializable digest the commander model receives.

    FACTS are recomputed from RAM/ledger; PLAN comes from `memory` after pruning
    fact-invalidated lessons; CANDIDATES are the executable task keys; OUTCOMES are
    the recent structured rows (never free-form notes).
    """
    step = int(getattr(state, "frame", 0) or 0)
    try:
        step = int(getattr(ledger, "step", 0) or 0) or step
    except Exception:
        pass
    step_for_prune = int((extra or {}).get("step", 0) or 0) or int(getattr(ledger, "step", 0) or 0) or int(getattr(memory, "updated_step", 0) or 0)
    if step_for_prune:
        memory.prune(ledger, step_for_prune)

    facts: Dict[str, Any] = {}
    try:
        facts["map"] = str(getattr(state, "map_name", "") or getattr(ledger, "map_name", "") or "")
        pos = (int(getattr(state, "x", 0) or 0), int(getattr(state, "y", 0) or 0))
        facts["pos"] = [pos[0], pos[1]]
    except Exception:
        facts["map"] = str(getattr(ledger, "map_name", "") or "")
    try:
        facts["money"] = int(getattr(ledger, "money", 0) or 0)
        facts["badges"] = list(getattr(ledger, "badges", []) or [])
        facts["party"] = _party_rows(state)
        facts["owned_species_count"] = len(getattr(ledger, "owned_species", set()) or set())
        facts["obtainable_count"] = len(getattr(world, "obtainable_species", set()) or set())
        facts["visited_maps_count"] = len(getattr(ledger, "visited_maps", set()) or set())
        facts["landmark_count"] = len(getattr(world, "landmarks", []) or [])
        facts["trainers_beaten"] = len(getattr(ledger, "defeated_trainers", set()) or set())
        facts["has_pokedex"] = bool(getattr(ledger, "has_pokedex", False))
        facts["in_battle"] = bool(getattr(state, "in_battle", False))
        facts["missing_species_count"] = max(0, facts["obtainable_count"] - facts["owned_species_count"])
    except Exception:
        pass
    try:
        balls = sum(int(b.qty) for b in (state.bag.poke_balls or []))
        facts["poke_balls"] = balls
    except Exception:
        pass
    try:
        pc = len([p for p in (getattr(state, "party", None) or []) if not getattr(p, "is_egg", False)])
        facts["party_count"] = pc
        facts["party_full"] = pc >= 6
        facts["full_party_catches_go_to_pc"] = True
    except Exception:
        pass
    try:
        box_rows, box_total = _pc_box_rows(state)
        facts["pc_box_count"] = int(box_total)
        facts["pc_boxes"] = box_rows
        facts["pc_boxes_truncated"] = bool(box_total > len(box_rows))
    except Exception:
        pass
    try:
        ticket = any("ticket" in str(getattr(it, "name", "")).lower()
                     for it in (getattr(state.bag, "key_items", None) or []))
        facts["has_ss_ticket"] = ticket
        if not ticket and "Cascade" in (getattr(getattr(state, "progression", None), "badges", None) or []):
            facts["cerulean_south_exit"] = (
                "Blocked by policeman until S.S. Ticket from Bill at Route25 Sea Cottage; "
                "pick quest id=bill_ss_ticket to unlock Route5/Vermilion."
            )
    except Exception:
        pass

    goals: Dict[str, Any] = {}
    try:
        for gid, g in (ledger.goals(world) or {}).items():
            goals[gid] = {"done": bool(g.get("done")), "progress": str(g.get("progress", ""))[:120]}
            if g.get("remaining"):
                goals[gid]["remaining"] = [str(x) for x in g["remaining"][:6]]
    except Exception:
        pass

    cand_rows: List[Dict[str, str]] = []
    for c in (candidates or []):
        if isinstance(c, dict):
            cand_rows.append({"key": str(c.get("key", "")), "label": str(c.get("label", ""))[:80],
                              "kind": str(c.get("kind", ""))})
        else:
            cand_rows.append({"key": str(getattr(c, "key", c)), "label": str(getattr(c, "label", str(c)))[:80],
                              "kind": str(getattr(c, "kind", ""))})

    outcomes_rows: List[Dict[str, Any]] = []
    for row in list(recent_outcomes or [])[-8:]:
        if isinstance(row, dict):
            outcomes_rows.append({
                "step": int(row.get("step", 0) or 0),
                "event": str(row.get("event", "") or "")[:24],
                "detail": str(row.get("detail", "") or "")[:140],
                "outcome": str(row.get("outcome", "") or row.get("status", "") or "")[:40],
            })

    plan = {
        "goal_focus": memory.goal_focus,
        "goal_focus_step": int(getattr(memory, "goal_focus_step", 0) or 0),
        "goal_focus_age_steps": max(0, int(step) - int(getattr(memory, "goal_focus_step", 0) or 0)) if step else 0,
        "goal_focus_age_seconds": memory.goal_age_seconds(),
        "goal_focus_max_seconds": GOAL_FOCUS_MAX_SECONDS,
        "goal_rotation_due": memory.goal_rotation_due(),
        "team_plan": memory.team_plan,
        "lessons": [
            {"id": int(l.get("id", 0) or 0), "text": str(l.get("text", ""))[:LESSON_TEXT_MAX],
             "evidence_step": int(l.get("evidence_step", 0) or 0),
             "bind_kind": l.get("bind_kind", ""), "bind_value": l.get("bind_value", "")}
            for l in memory.lessons
        ],
        "plan_version": int(memory.plan_version),
    }

    digest: Dict[str, Any] = {
        "step": step,
        "context_version": int(context_version),
        "facts": facts,
        "goals": goals,
        "plan": plan,
        "candidates": cand_rows,
        "current": {
            "order": current_order or "",
            "status": order_status or "",
            "age_steps": int(order_age_steps or 0),
        },
        "outcomes": outcomes_rows,
        "macro_progress": memory.macro_summary(),
    }
    if extra:
        for k in ("loss_review_needed", "battle", "blocked_reasons", "notes"):
            if k in extra:
                digest[k] = extra[k]
    return digest
