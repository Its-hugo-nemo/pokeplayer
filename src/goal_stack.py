"""4-Level Hierarchical GoalStack, LLM-owned RosterPlan, and ROM-grounded Team Analytics."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .ram_decoder import GameStateV2
from .rom_ref import RomSpeciesRef, TYPE_NAMES
from .semantic_atlas import SemanticAtlas as WorldAtlas


@dataclass
class GoalItem:
    level: str  # L0_CAMPAIGN | L1_PREP | L2_NAV_PUZZLE | L3_EXECUTION
    kind: str   # campaign | heal | restock | train | recruit | pc_swap | set_lead | teach_hm | explore | navigate | boss
    objective: str
    target_map: str = ""
    checklist: List[Dict[str, Any]] = field(default_factory=list)
    completion_condition: str = ""  # party_healthy | reached_target_map | lead_set | custom
    created_step: int = 0
    attempts: int = 0
    ttl_steps: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "kind": self.kind,
            "objective": self.objective,
            "target_map": self.target_map,
            "checklist": list(self.checklist),
            "completion_condition": self.completion_condition,
            "created_step": self.created_step,
            "attempts": self.attempts,
            "ttl_steps": self.ttl_steps,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GoalItem":
        return cls(
            level=str(d.get("level", "L0_CAMPAIGN")),
            kind=str(d.get("kind", "campaign")),
            objective=str(d.get("objective", "")),
            target_map=str(d.get("target_map", "")),
            checklist=list(d.get("checklist", [])),
            completion_condition=str(d.get("completion_condition", "")),
            created_step=int(d.get("created_step", 0)),
            attempts=int(d.get("attempts", 0)),
            ttl_steps=int(d.get("ttl_steps", 0)),
        )


class GoalStack:
    """Hierarchical goal stack allowing Prep goals (Heal/Shop/Train/PC) to push and cleanly pop back."""

    LEVEL_ORDER = {"L0_CAMPAIGN": 0, "L1_PREP": 1, "L2_NAV_PUZZLE": 2, "L3_EXECUTION": 3}

    def __init__(self, save_path: Optional[Path] = None) -> None:
        self.save_path = save_path
        self.stack: List[GoalItem] = []
        self.tactical_advice: str = ""
        self.last_analysis: str = ""
        self.updated_at: float = 0.0
        if save_path and save_path.exists():
            self.load(save_path)

    @property
    def active(self) -> Optional[GoalItem]:
        return self.stack[-1] if self.stack else None

    def push(self, goal: GoalItem) -> None:
        # Replace same level if already at top to avoid duplicate stacking
        if self.stack and self.stack[-1].level == goal.level:
            self.stack[-1] = goal
        else:
            self.stack.append(goal)
            self.stack.sort(key=lambda g: self.LEVEL_ORDER.get(g.level, 9))
        self.updated_at = time.time()

    def set_level(self, goal: GoalItem) -> None:
        self.stack = [g for g in self.stack if g.level != goal.level]
        self.stack.append(goal)
        self.stack.sort(key=lambda g: self.LEVEL_ORDER.get(g.level, 9))
        self.updated_at = time.time()

    def pop(self) -> Optional[GoalItem]:
        if not self.stack:
            return None
        popped = self.stack.pop()
        self.updated_at = time.time()
        return popped

    def clear_prep_and_below(self) -> None:
        self.stack = [g for g in self.stack if g.level == "L0_CAMPAIGN"]
        self.updated_at = time.time()

    def sync_dag_campaign(self, gate_id: str, title: str, hint: str, step: int) -> bool:
        """Keep L0_CAMPAIGN strictly anchored to the active ProgressionDAG gate."""
        desired = f"[{gate_id}] {title} — {hint}"[:220]
        l0 = next((g for g in self.stack if g.level == "L0_CAMPAIGN"), None)
        if l0 is not None and l0.objective.startswith(f"[{gate_id}]"):
            return False
        self.set_level(
            GoalItem(
                level="L0_CAMPAIGN",
                kind="campaign",
                objective=desired,
                created_step=step,
            )
        )
        return True

    def prune_dag_goals(self, open_gate_ids: Set[str]) -> List[str]:
        """Drop campaign goals whose DAG gate is no longer open (live RAM is the only truth)."""
        removed: List[str] = []
        keep: List[GoalItem] = []
        for g in self.stack:
            if g.level == "L0_CAMPAIGN" and g.objective.startswith("[") and "]" in g.objective:
                gid = g.objective[1 : g.objective.index("]")]
                if gid and gid not in open_gate_ids:
                    removed.append(f"{gid}: {g.objective[:60]}")
                    continue
            keep.append(g)
        if removed:
            self.stack = keep
            self.updated_at = time.time()
        return removed

    def auto_pop_satisfied(self, state: GameStateV2, current_step: int = 0) -> List[str]:
        """Automatically pop satisfied or TTL-expired Prep/Nav goals back to Campaign."""
        popped_msgs: List[str] = []
        while self.stack and self.stack[-1].level != "L0_CAMPAIGN":
            top = self.stack[-1]
            cond = top.completion_condition.strip().lower()
            done = False
            reason = "Completed"
            # Only a heal goal is satisfied by a healthy party. The strategist's schema
            # offers `party_healthy` for every prep kind and it frequently picks it for
            # recruit/train/restock goals ("buy Poke Balls", "catch a Pidgey"); treating
            # that as done popped the goal on the very next step, so the bot never
            # restocked or caught anything and kept hunting/fleeing under the L0 campaign.
            if top.kind == "heal":
                party = [p for p in state.party if not p.is_egg]
                if party and all(p.hp == p.max_hp and p.status == 0 and p.all_pp_full for p in party):
                    done = True
            elif cond == "reached_target_map" and top.target_map:
                if top.target_map.strip().lower() == state.map_name.strip().lower():
                    done = True
            elif top.ttl_steps > 0 and current_step > 0 and (current_step - top.created_step) >= top.ttl_steps:
                done = True
                reason = "Expired TTL"
            if done:
                self.stack.pop()
                popped_msgs.append(f"{reason} {top.level} ({top.kind}): {top.objective}")
            else:
                break
        return popped_msgs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stack": [g.to_dict() for g in self.stack],
            "tactical_advice": self.tactical_advice,
            "last_analysis": self.last_analysis,
            "updated_at": self.updated_at,
        }

    def save(self, path: Optional[Path] = None) -> None:
        out = path or self.save_path
        if out is None:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)

    def load(self, path: Optional[Path] = None) -> None:
        src = path or self.save_path
        if src is None or not src.exists():
            return
        d = json.loads(src.read_text(encoding="utf-8"))
        self.stack = [GoalItem.from_dict(g) for g in d.get("stack", [])]
        self.tactical_advice = str(d.get("tactical_advice", ""))
        self.last_analysis = str(d.get("last_analysis", ""))
        self.updated_at = float(d.get("updated_at", 0.0))


@dataclass
class RosterPlan:
    """Strategist-owned team composition, lead selection, catching, PC curation, and move/TM plan."""

    preferred_lead_mode: str = "combat"  # combat | training
    preferred_lead_slot: int = 1
    lead_reason: str = ""
    recruitment_targets: List[str] = field(default_factory=list)  # active even when party == 6!
    pc_plan: str = ""
    move_tm_roadmap: str = ""
    team_assessment: str = ""  # one-line balance review: gaps, shared weaknesses, roles
    party_roles: Dict[str, str] = field(default_factory=dict)
    updated_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preferred_lead_mode": self.preferred_lead_mode,
            "preferred_lead_slot": self.preferred_lead_slot,
            "lead_reason": self.lead_reason,
            "recruitment_targets": list(self.recruitment_targets),
            "pc_plan": self.pc_plan,
            "move_tm_roadmap": self.move_tm_roadmap,
            "team_assessment": self.team_assessment,
            "party_roles": dict(self.party_roles),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RosterPlan":
        return cls(
            preferred_lead_mode=str(d.get("preferred_lead_mode", "combat")),
            preferred_lead_slot=int(d.get("preferred_lead_slot", 1) or 1),
            lead_reason=str(d.get("lead_reason", "")),
            recruitment_targets=[str(x) for x in (d.get("recruitment_targets") or [])][:6],
            pc_plan=str(d.get("pc_plan", ""))[:220],
            move_tm_roadmap=str(d.get("move_tm_roadmap", ""))[:220],
            team_assessment=str(d.get("team_assessment", ""))[:200],
            party_roles={str(k): str(v) for k, v in (d.get("party_roles") or {}).items()},
            updated_at=float(d.get("updated_at", 0.0)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "RosterPlan":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def build_team_analytics(state: GameStateV2, rom_ref: RomSpeciesRef) -> Dict[str, Any]:
    """Compute ROM-grounded offensive coverage, shared weaknesses, upcoming moves/evolutions, and 14-box PC summary."""
    party_cards: List[Dict[str, Any]] = []
    offensive_se_types: Set[str] = set()
    weakness_counts: Dict[str, int] = {}

    for p in state.party:
        sp = rom_ref.species.get(p.species_id)
        types = list(sp.types) if sp else []
        # Offensive super-effective coverage from known damaging moves
        for mid, mname in zip(p.move_ids, p.moves):
            mv = rom_ref.move_info(mid) or rom_ref.move_info(mname)
            if mv is None or mv.is_status:
                continue
            for tid, tname in TYPE_NAMES.items():
                if tid == 9:
                    continue
                if rom_ref.effectiveness(mv.type_id, tid, tid) >= 2.0:
                    offensive_se_types.add(tname)

        # Defensive weaknesses of this Pokemon
        if sp is not None:
            for tid, tname in TYPE_NAMES.items():
                if tid == 9:
                    continue
                if rom_ref.effectiveness(tid, sp.type1, sp.type2) >= 2.0:
                    weakness_counts[tname] = weakness_counts.get(tname, 0) + 1

        up_moves = rom_ref.upcoming_moves(p.species_id, p.level, window=5)
        evos = rom_ref.evolutions.get(p.species_id, [])
        evo_hints = [
            f"-> {rom_ref.species_name(e.target_species_id)} (m{e.method}:p{e.param})"
            for e in evos[:2]
        ]

        party_cards.append({
            "slot": p.slot,
            "mon": f"{p.nickname} ({p.species}) L{p.level}",
            "types": types,
            "hp": f"{p.hp}/{p.max_hp} ({p.hp_pct}%)",
            "status": p.status_code,
            "exp_to_next": p.exp_to_next,
            "held_item": p.held_item,
            "moves": [f"{m}({pp}/{mp})" for m, pp, mp in zip(p.moves, p.pp, p.max_pp) if m != "-"],
            "upcoming_moves": [f"L{lv}:{mn}" for lv, mn in up_moves[:3]],
            "evolutions": evo_hints,
        })

    shared_weaknesses = {t: cnt for t, cnt in sorted(weakness_counts.items(), key=lambda kv: -kv[1]) if cnt >= 2}

    # All 14 PC Boxes compact summary
    pc_summary: List[Dict[str, Any]] = []
    for box_num, mons in sorted(state.pc_boxes.items()):
        for bm in mons:
            sp = rom_ref.species.get(bm.species_id)
            pc_summary.append({
                "box": box_num,
                "slot": bm.slot,
                "mon": f"{bm.species} L{bm.level}",
                "types": list(sp.types) if sp else [],
                "moves": [m for m in bm.moves if m != "-"],
            })

    return {
        "party": party_cards,
        "offensive_se_coverage": sorted(offensive_se_types),
        "shared_weaknesses": shared_weaknesses,
        "tm_hm_bag": [f"{it.name} x{it.qty}" for it in state.bag.tm_case[:16]],
        "pc_boxes_total": len(pc_summary),
        "pc_candidates": pc_summary[:24],
    }
