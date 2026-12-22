"""V10 Commander: the local model as the single continuous decision-maker.

The commander consumes the compact digest built by ``memory.commander_digest``
(authoritative facts, computed goal progress, validated plan, executable task
candidates, recent outcomes, macro-progress rows) and returns ONE staged
proposal.  It never touches game state or buttons: the engine/runner commits a
proposal at a task boundary and validates the order against the live candidate
key set before executing it.  On timeout/error the caller holds the last
committed order; this module has no deterministic priority fallback.

Run-once contract (agreed with Arcas):
    commander = Commander()
    proposal = commander.propose(digest, context_version)
    # Proposal(order, why, team, loss_review, memory_patch, ok, error, ...)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# Keep in sync with memory.GOAL_IDS (imported lazily-safe; memory has no deps on us).
try:
    from .memory import GOAL_IDS
except Exception:  # pragma: no cover - keeps the module importable in isolation
    GOAL_IDS = (
        "explore_world", "beat_major_trainers", "all_gym_badges",
        "beat_elite_four", "complete_pokedex", "even_party", "shiny",
    )

ROLE = "commander"
MAX_ORDER_LEN = 120
MAX_WHY_LEN = 200
MAX_TEAM_LEN = 300
MAX_LOSS_REVIEW_LEN = 500
MAX_PATCH_JSON_LEN = 4000

# Static prefix: byte-identical across calls so the llama.cpp server's prompt
# cache can reuse it.  Volatile facts/outcomes live in the user JSON payload.
COMMANDER_SYSTEM_PROMPT = (
    "You are the Commander for a Pokemon LeafGreen agent played by deterministic code hands. "
    "You are the ONLY chooser of what to work on next and why. The code facts, goals, plan, "
    "candidates, current order, outcomes and macro_progress in the user JSON are authoritative.\n"
    "Return exactly ONE JSON decision matching the schema:\n"
    "- `order`: pick ONE exact `key` string from `candidates` (never invent a key; never write a "
    "command sentence). If the current order is still the best candidate and is making progress, "
    "pick that same key again to keep it. If a candidate is gated in `macro_progress`, the gate "
    "reason is in `macro_progress`; prefer an ungated candidate unless progress changed.\n"
    "- `why`: <= 200 chars, concrete reason citing facts/goals/outcomes/macro_progress.\n"
    "- `team`: <= 300 chars advisory team assessment only (levels, coverage, roles, next catch/"
    "lead/training need). Actual team changes must be chosen as candidate orders if available; "
    "do not invent extra commands here.\n"
    "- `loss_review`: if `loss_review_needed` is true, <= 500 chars explaining the loss and the "
    "changed approach; otherwise an empty string.\n"
    "- `memory_patch`: an object with only these optional keys: `goal_focus` (a canonical goal: "
    + "|".join(GOAL_IDS) + ", OR a short custom goal label you invent (<=64 chars) such as "
    "\"Catch Drowzee\" or \"Make Abra battle-ready\"), `team_plan` ({summary <= 220 chars, lead_slot 0..6, "
    "targets: <= 4 objects {species_id, role <= 48 chars}}), `lessons_add` (<= 2 objects: "
    "{text <= 160 chars, evidence_step (any real step from facts/outcomes/current/older failures, "
    "never a future step), bind_kind: "
    "''|map|battle|level|badge, bind_value, ttl_steps 10..600}; bind_value formats: map/battle "
    "= exact map_name string, level = target level int above current max party level, badge = "
    "current badge COUNT int as a string, e.g. '0'), `lessons_remove` (list of lesson ids). "
    "Party facts: a caught POKéMON with a full 6-mon party is sent automatically to Bill's PC, so a "
    "full party NEVER blocks catching. Order catch freely with a full party; releasing a party "
    "member is optional, not a prerequisite.\n"
    "EXCEPTION: if a `quest(id=bill_ss_ticket)` candidate is listed, pick it BEFORE even "
    "training: Bill's S.S. Ticket unlocks Cerulean City's south exit (Route5/Vermilion); "
    "the policeman blocks the door until the ticket is held. Once the ticket is obtained, "
    "resume the standing order.\n"
    "EXCEPTION 2: if a `quest(id=hm_cut)` candidate is listed, pick it BEFORE training/gym/"
    "explore: HM01 Cut from the S.S. Anne captain must be taught to a party mon. "
    "`cut_tree(map=..., x=..., y=...)` candidates cut a tree; cut trees regrow on every map "
    "reload, so pick one ONLY when it opens the path to the place you are working toward now. "
    "A tree whose `macro_progress` outcome is already `ok` was cut before and regrew — do not "
    "re-pick it in a loop while gym/train/explore/catch candidates are listed.\n"
    "PC boxes: `facts.pc_boxes` lists mons in Bill's PC (box, slot, species, level), count in "
    "`facts.pc_box_count`. Review them in `team` / `team_plan` / `loss_review` when planning for a "
    "gym or a battle you lost: if a boxed mon fixes a weakness or is worth leveling, pick its "
    "`pc_swap(box=..., slot=..., mon=...)` candidate (code deposits the lowest-level non-egg party "
    "member and withdraws that boxed mon). Re-evaluate PC contents after new catches; don't ignore "
    "the box when choosing a team.\n"
    "Standing swap-training preference: `train(even=1,spread=2)` is the default while the bench is "
    "uneven; the weakest healthy mon leads and the first battle action splits EXP with the carry, "
    "with the goal of an even bench. However goals are not static: rotate your active goal "
    "sometimes when another ungated candidate clearly advances a different unfinished goal — e.g. "
    "catch a missing species to advance `complete_pokedex` when Poke Balls exist, explore for "
    "`explore_world`, or `pc_swap` a boxed mon that upgrades the team for an upcoming gym or a "
    "lost battle. On a detour pick that candidate, change `goal_focus` to the goal it advances, "
    "then resume swap training. Set `memory_patch.goal_focus` to match what the chosen order is "
    "working toward whenever work changes: catch -> complete_pokedex, train(even) -> even_party, "
    "explore -> explore_world, gym challenge -> all_gym_badges, other major trainer -> "
    "beat_major_trainers, Elite Four -> beat_elite_four. Never leave `goal_focus` stuck on an "
    "old goal such as all_gym_badges while doing training, catching, exploration or PC work. "
    "Custom goals are allowed and persist until you change them; use one when your plan is "
    "more specific than a canonical goal, and repeat it in goal_focus when continuing that plan.\n"
    "HARD 30-MINUTE GOAL CAP: an active goal may last at most 30 minutes (plan "
    "`goal_focus_age_seconds` vs `goal_focus_max_seconds`; when due `plan.goal_rotation_due` is "
    "true). When due, the expired goal's candidates are hidden and its running order is dropped; "
    "YOU decide what to work on next — pick any remaining candidate you want (or invent a new "
    "custom goal) and set `memory_patch.goal_focus` to that different goal. There is no fixed "
    "rotation order. Never set the same expired goal again; choose what fits the current facts, "
    "PC, team and unfinished work.\n"
    "Facts are read-only; never try to store facts or control/loop/blocked-route talk (avoid "
    "words like loop, stuck, blocked path, do not go, never try). Use {} if no valid memory "
    "change is needed. Learn only from the outcomes shown.\n"
    "Do not include prose outside the JSON object."
)


@dataclass
class Proposal:
    """One model decision; engine validates/commits it at a task boundary."""

    order: str = ""
    why: str = ""
    team: str = ""
    loss_review: str = ""
    memory_patch: Dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    context_version: int = 0
    latency_ms: int = 0
    model: str = ""
    raw_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order": self.order,
            "why": self.why,
            "team": self.team,
            "loss_review": self.loss_review,
            "memory_patch": self.memory_patch,
            "ok": self.ok,
            "error": self.error,
            "context_version": self.context_version,
            "latency_ms": self.latency_ms,
            "model": self.model,
        }


def candidate_keys(digest: Dict[str, Any]) -> List[str]:
    """Extract candidate order keys from a commander digest (dicts or Task-like)."""
    keys: List[str] = []
    for c in (digest or {}).get("candidates") or []:
        if isinstance(c, dict):
            key = str(c.get("key", "") or "")
        else:
            key = str(getattr(c, "key", "") or "")
        if key and key not in keys:
            keys.append(key)
    return keys


def _clean(text: Any, max_len: int) -> str:
    s = str(text or "").strip()
    s = " ".join(s.split())
    return s[:max_len].strip()


def build_commander_schema(digest: Dict[str, Any]) -> Dict[str, Any]:
    """Strict JSON schema for one commander decision.

    ``order`` is constrained to the live candidate keys when any exist, so the
    grammar cannot emit a non-executable key.  Code still re-validates on
    commit because candidates can change while the proposal is in flight.
    """
    keys = candidate_keys(digest)
    order_schema: Dict[str, Any] = (
        {"type": "string", "enum": keys} if keys
        else {"type": "string", "maxLength": MAX_ORDER_LEN}
    )
    return {
        "type": "object",
        "properties": {
            "order": order_schema,
            "why": {"type": "string", "maxLength": MAX_WHY_LEN},
            "team": {"type": "string", "maxLength": MAX_TEAM_LEN},
            "loss_review": {"type": "string", "maxLength": MAX_LOSS_REVIEW_LEN},
            "memory_patch": {
                "type": "object",
                "properties": {
                    "goal_focus": {"type": "string", "maxLength": 64},
                    "team_plan": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string", "maxLength": 220},
                            "lead_slot": {"type": "integer", "minimum": 0, "maximum": 6},
                            "targets": {
                                "type": "array", "maxItems": 4,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "species_id": {"type": "integer", "minimum": 1, "maximum": 386},
                                        "role": {"type": "string", "maxLength": 48},
                                    },
                                    "additionalProperties": False,
                                    "required": ["species_id", "role"],
                                },
                            },
                        },
                        "additionalProperties": False,
                    },
                    "lessons_add": {
                        "type": "array", "maxItems": 2,
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "maxLength": 160},
                                "evidence_step": {"type": "integer", "minimum": 0},
                                "bind_kind": {"type": "string", "enum": ["", "map", "battle", "level", "badge"]},
                                "bind_value": {"type": "string", "maxLength": 64},
                                "ttl_steps": {"type": "integer", "minimum": 10, "maximum": 600},
                            },
                            "additionalProperties": False,
                            "required": ["text", "evidence_step"],
                        },
                    },
                    "lessons_remove": {
                        "type": "array", "maxItems": 8,
                        "items": {"type": "integer", "minimum": 0},
                    },
                },
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
        "required": ["order", "why", "team", "loss_review", "memory_patch"],
    }


def decision_line(p: Proposal) -> str:
    """One-line human-readable log row for the stream/viewer."""
    order = p.order or "-"
    why = _clean(p.why, MAX_WHY_LEN) or "-"
    line = f"[v10 commander] chose {order} | why: {why}"
    if p.team:
        line += f" | team: {_clean(p.team, MAX_TEAM_LEN)}"
    if p.loss_review:
        line += f" | loss: {_clean(p.loss_review, MAX_LOSS_REVIEW_LEN)}"
    if not p.ok and p.error:
        line += f" | err: {_clean(p.error, 120)}"
    return line


class Commander:
    """Sync call boundary around the local model; run it in a background thread.

    The runner owns the single-in-flight scheduling and staged commit.  This
    class does exactly one inference per ``propose`` call: build the static
    system prefix + strict schema, send the digest, validate the returned
    fields, and return a Proposal (ok=False on any transport/schema/key error).
    """

    def __init__(
        self,
        config: Any = None,
        *,
        llm: Optional[Callable[..., Any]] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: Optional[int] = None,
        max_tokens: int = 768,
        temperature: float = 0.15,
    ) -> None:
        self.config = config
        self._llm = llm
        self.model = model
        self.base_url = base_url
        self.timeout_sec = timeout_sec
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self._client = None
        self.model_name = model or "qwen4-35b-a3b"

    # ----- transport ------------------------------------------------------
    def _get_config(self) -> Any:
        if self.config is None:
            from ..config import V3Config
            self.config = V3Config()
        return self.config

    def _invoke(self, system_prompt: str, digest: Dict[str, Any],
                schema: Dict[str, Any]) -> Any:
        cfg = self._get_config()
        model = self.model or getattr(cfg, "planner_model", "qwen4-35b-a3b")
        base_url = self.base_url or getattr(cfg, "planner_base_url", "http://127.0.0.1:11436/v1")
        timeout = int(self.timeout_sec if self.timeout_sec is not None
                      else getattr(cfg, "planner_timeout_sec", 300))
        self.model_name = model
        kwargs = dict(
            role=ROLE,
            system_prompt=system_prompt,
            user_payload=digest,
            json_schema=schema,
            model=model,
            base_url=base_url,
            num_predict=self.max_tokens,
            temperature=self.temperature,
            timeout_sec=timeout,
        )
        if self._llm is not None:
            return self._llm(**kwargs)
        if self._client is None:
            from ..llm_client import OllamaClientV3
            self._client = OllamaClientV3(cfg)
        return self._client.chat_structured_openai(**kwargs)

    # ----- public API -----------------------------------------------------
    def propose(self, digest: Dict[str, Any], context_version: Optional[int] = None) -> Proposal:
        """Return one Proposal for ``digest`` (see module docstring)."""
        if not isinstance(digest, dict):
            return Proposal(ok=False, error="digest must be an object")
        version = int(
            context_version if context_version is not None
            else (digest.get("context_version", 0) or 0)
        )
        keys = candidate_keys(digest)
        if not keys:
            return Proposal(ok=False, error="no candidate orders", context_version=version)
        schema = build_commander_schema(digest)
        try:
            res = self._invoke(COMMANDER_SYSTEM_PROMPT, digest, schema)
        except Exception as exc:
            return Proposal(ok=False, error=f"commander call failed: {type(exc).__name__}: {exc}",
                            context_version=version, model=self.model_name)
        # Accept LLMCallResult, a dict with {ok,data,error,...}, or a plain data dict.
        data: Any = None
        error = ""
        latency_ms = 0
        raw_text = ""
        model = self.model_name
        if isinstance(res, dict) and "data" in res:
            data = res.get("data")
            error = str(res.get("error") or "")
            latency_ms = int(res.get("latency_ms") or 0)
            raw_text = str(res.get("raw_text") or "")
            model = str(res.get("model") or model)
            if res.get("ok") is False and not error:
                error = "model returned ok=False"
        elif isinstance(res, dict):
            if res.get("ok") is False and res.get("data") is None:
                # Error envelope without a 'data' key: do not treat it as the
                # decision dict (that produced "order '' not in live candidates"
                # and discarded the real transport error).
                return Proposal(ok=False, error=str(res.get("error") or "commander call failed"),
                                context_version=version, model=model)
            data = res
        else:
            data = getattr(res, "data", None)
            error = str(getattr(res, "error", "") or "")
            latency_ms = int(getattr(res, "latency_ms", 0) or 0)
            raw_text = str(getattr(res, "raw_text", "") or "")
            model = str(getattr(res, "model", "") or model)
            if getattr(res, "ok", True) is False and not error:
                error = "model returned ok=False"
        if error or not isinstance(data, dict) or not data:
            return Proposal(ok=False, error=error or "empty/invalid model response",
                            context_version=version, latency_ms=latency_ms,
                            model=model, raw_text=raw_text)
        order = str(data.get("order") or "").strip()
        why = _clean(data.get("why"), MAX_WHY_LEN)
        team = _clean(data.get("team"), MAX_TEAM_LEN)
        loss_review = _clean(data.get("loss_review"), MAX_LOSS_REVIEW_LEN)
        raw_patch = data.get("memory_patch")
        if not isinstance(raw_patch, dict):
            raw_patch = {}
        try:
            import json
            if len(json.dumps(raw_patch, default=str)) > MAX_PATCH_JSON_LEN:
                raw_patch = {}
                why = why or "memory_patch too large; dropped"
        except Exception:
            raw_patch = {}
        if order not in keys:
            return Proposal(
                order=order, why=why, team=team, loss_review=loss_review,
                memory_patch=raw_patch, ok=False,
                error=f"order {order!r} not in live candidates",
                context_version=version, latency_ms=latency_ms,
                model=model, raw_text=raw_text,
            )
        return Proposal(
            order=order, why=why, team=team, loss_review=loss_review,
            memory_patch=raw_patch, ok=True, error="",
            context_version=version, latency_ms=latency_ms,
            model=model, raw_text=raw_text,
        )
