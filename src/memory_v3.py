"""V3 3-Tier Hierarchical Memory & Fair-Play Trainer Rematch Intelligence.

Architecture:
- Tier 1 — Active Tactical Scratchpad (max 5 notes): short-lived local reminders; auto-archived
  when leaving the local region so stale Pallet Town notes never crowd Viridian/Pewter context.
- Tier 2 — Open Quests & Roadblocks (max 8 notes): persistent quest clues and NPC/door obstacles
  linked to locations; deduplicated by Jaccard/substring similarity and auto-resolved on clear.
- Tier 3 — Long-Term World Knowledge Base:
  - known_shops: Mart stock & prices recorded automatically when BUY_MENU opens.
  - seen_wild_by_map: Wild species encountered on each route/cave (powers hunting & team building!).
  - trainers & after_action_reports: Strictly fair-play observed enemy moves/items/abilities/leads.
  - archived_notes: Regional notes archived off active context and retrievable by map name.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

_MOVE_USED_RE = re.compile(r"(?:Foe|Wild)\s+([A-Za-z0-9'\-\.\s]+?)\s+used\s+([A-Za-z0-9'\-\.\s]+?)[!.]", re.IGNORECASE)
_HEAL_ITEM_RE = re.compile(r"used\s+(Full Restore|Hyper Potion|Super Potion|Max Potion|Potion|Full Heal)", re.IGNORECASE)
_ABILITY_RE = re.compile(
    r"(?:Foe|Wild)\s+([A-Za-z0-9'\-\.\s]+?)'s\s+(Intimidate|Levitate|Water Absorb|Volt Absorb|Flash Fire|Static|Flame Body|Poison Point|Sturdy|Wonder Guard|Thick Fat|Pressure|Drizzle|Drought|Sand Stream)",
    re.IGNORECASE,
)
_HELD_ITEM_RE = re.compile(
    r"(?:Foe|Wild)\s+([A-Za-z0-9'\-\\.\s]+?)\s+(?:restored|ate|held)\s+(?:a little HP using its\s+)?([A-Za-z0-9'\-\s]+?)[!.]",
    re.IGNORECASE,
)

# V8: the notebook holds GAME facts only. V7 let the executor/strategist write the
# CycleGuard's temporary mask into memory ("'press' and 'interact' are HARD-BLOCKED ...
# move to [6,12] to break the loop") and then read it back every step forever.
_CONTROL_NOTE_RE = re.compile(
    r"cycleguard|cycle\s*guard|hard[-\s]?blocked|avoid\s+['\"]?(?:press|interact)"
    r"|only\s+move\s+actions|break\s+(?:the\s+)?(?:cycle|loop)|masked\s+(?:by|after)"
    r"|door\s+loop|stuck\s+in\s+(?:a\s+)?loop|\blooping\b"
    # V8.1: the strategist also wrote its own control/strategy-state panic notes
    # ("soft-locked/cycling; avoid re-entry", "DO NOT enter door (16,13)", "delivery stalled;
    # pivot to exploration"). They are not game facts and scared the agent away from the lab.
    r"|soft[-\s]?lock|interaction\s+loop|loop\s+persists|\bcycling\b|\bstalled\b"
    r"|pivot\s+(?:to|cleanly)|do\s+not\s+(?:enter|attempt|cross|re-?enter)"
    # Notes that order the agent off a tool/action are also control state, not game
    # facts ("DO NOT use 'enter_door' at (5,51) ... triggers a cycle"): they kept
    # banning the only correct door and pushed the policy onto bogus detours.
    r"|do\s+not\s+(?:use|try|pick|choose)|triggers?\s+(?:a\s+)?(?:cycle|loop)|\bcycles?\b"
    r"|avoid\s+(?:re-?entry|until|re-?entering)|unresponsive|refresh\s+(?:world\s+)?state"
    r"|state\s+refresh|clear\s+(?:the\s+)?cycle|non[-\s]?productive|until\s+state\s+(?:change|refresh)"
    # V8.2: recovery wrote fresh movement-ban notes on every false stall ("Avoid navigating
    # SOUTH on Route 22", "repeatedly attempting to navigate to a blocked area").
    r"|avoid\s+(?:navigating|moving|travell?ing|patrolling|repeating|oscillating)"
    r"|repeatedly\s+attempt|blocked\s+area|clear\s+the\s+path\s+for\s+recruitment"
    # V8.3: recovery turned stale CycleGuard masks into permanent content bans ("Route 2
    # grass_1 is unproductive", "Avoid grass_1 ... flagged as unproductive", "Transition
    # zone loop ... Do not 'explore_frontier' here"). A wild patch is never a game fact
    # that it yields nothing; reject these strategy-state notes at add time.
    r"|unproductive|transition\s+zone|do\s+not\s+['\"`]\w+|\bgateway\b"
    # V9.1: false game claims / stale patrol conclusions written as "facts":
    # wild Pokemon battles never give money, and one empty patrol does not mean avoid a patch.
    r"|grind(?:ing)?\s+money|farm(?:ing)?\s+money|money\s+from\s+wild|wild\s+\w+\s+give\s+money"
    r"|do\s+not\s+re-?patrol|yielded\s+zero\s+encounters|no\s+encounters\s+(?:during|in)\s+(?:a\s+)?patrol",
    re.IGNORECASE,
)


def is_control_note(text: str) -> bool:
    """True when a note describes agent control state (CycleGuard/masking) instead of the game."""
    return bool(_CONTROL_NOTE_RE.search(text or ""))


# V11 notebook discipline (Barrett 2026-12-17): the notebook is ONLY for things the bot
# specifically wants to remember: an uncompleted NPC quest/objective, a useful NPC or shop
# location, or a custom/partial goal. It must never log what the agent already did or any
# pathing/exploration/battle fact (the atlas and live state already hold those).
_ALLOW_NOTE_RE = re.compile(
    r"\b(?:quest|objective|goal|deliver|bring|fetch|find|talk\s+to|speak\s+to|ask|return\s+to"
    r"|report\s+to|train|catch|defeat|challenge|beat|buy|purchase|save|rescue|escort|unlock"
    r"|shop|mart|store|market|clerk|vendor|seller|nurse|pokemon\s+center|pokecenter|gym|leader"
    r"|professor|npc|sells?|stock|price|cost|located|location|remembers?|remember)\b",
    re.IGNORECASE,
)
_CLUTTER_NOTE_RE = re.compile(
    r"\b(?:connects?|path|paths|pathing|way\s+to|route\s+to|border|borders|doors?|entrance|exit"
    r"|frontiers?|unseen|fully\s+explored|explored|steps?|grinding|encounters?|exp|level\s+up"
    r"|entered|visited|approached|crossed|inspected|bought|caught|defeated|healed|obtained"
    r"|received|found|read\s+sign|sign\s+text|message|says|saying|all\s+(?:six|6|\d+)\s+doors?"
    r"|ideal\s+(?:grinding|spot)|wild\s+encounter|impassable|blocked|blocks?|roadblock|gate"
    r"|do\s+not\s+(?:return|enter|go)|don't\s+(?:return|enter|go)|stop\s+all|avoid|unusable|broken"
    r"|stalled|stalling|blocked\s+from|cannot\s+afford|too\s+(?:low|little|poor)|not\s+worth"
    r"|requires?\s+(?:a\s+)?(?:badge|item|hm)|leads?\s+to|door_\d+)\b|→|->",
    re.IGNORECASE,
)


def is_unnecessary_note(text: str, category: str = "") -> bool:
    """True when a notebook entry is control state, a log of completed actions/pathing, or
    not one of the three things the notebook is allowed to hold (uncompleted NPC quest,
    useful NPC/shop location, custom/partial goal)."""
    t = " ".join((text or "").split())
    if not t:
        return True
    if is_control_note(t):
        return True
    if _CLUTTER_NOTE_RE.search(t):
        return True
    if not _ALLOW_NOTE_RE.search(t):
        return True
    return False


@dataclass
class BattleIntelEvent:
    kind: str  # NEW_MOVE | NEW_ABILITY | NEW_ITEM | ENEMY_HEAL
    species: str
    detail: str


from .contracts import ObservedEnemyMon, TrainerIntel
from .action_schema import sanitize_tool_references


@dataclass
class MemoryNote:
    id: str
    tier: str  # scratchpad | quest
    category: str  # discovery | clue | todo | reminder | obstacle | team | quest
    text: str
    location: str = ""
    step: int = 0
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "tier": self.tier,
            "category": self.category,
            "text": self.text,
            "location": self.location,
            "step": self.step,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MemoryNote":
        return cls(
            id=str(d.get("id") or "n1"),
            tier=str(d.get("tier") or "quest"),
            category=str(d.get("category") or "discovery"),
            text=str(d.get("text") or "")[:110],
            location=str(d.get("location") or ""),
            step=int(d.get("step") or 0),
            updated_at=float(d.get("updated_at") or time.time()),
        )


class HierarchicalNotebookAdapter:
    """Adapter exposing Tier 1 (scratchpad) + Tier 2 (quests) to :8770 UI & Strategist."""

    MAX_SCRATCHPAD = 5
    MAX_QUESTS = 8
    MAX_NOTES = MAX_SCRATCHPAD + MAX_QUESTS
    MAX_TEXT_LEN = 110
    VALID_CATEGORIES = ("discovery", "clue", "todo", "reminder", "obstacle", "team", "quest")
    QUEST_CATEGORIES = frozenset({"quest", "obstacle", "clue", "team"})

    def __init__(self) -> None:
        self.scratchpad: List[MemoryNote] = []
        self.quests: List[MemoryNote] = []
        self.archived_notes: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._seq: int = 0
        # V11: rejected/pruned notes stay visible to the Supervisor so it does not re-derive
        # and re-emit the same low-value note every call (Hugo: reject-at-add loop).
        self.recent_rejected: Deque[Dict[str, str]] = deque(maxlen=8)
        self.last_pruned: List[str] = []

    @staticmethod
    def _clean(text: str) -> str:
        flat = " ".join((text or "").strip().split())
        return sanitize_tool_references(flat)[:110]

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}

    @classmethod
    def _is_similar(cls, a: str, b: str) -> bool:
        al, bl = a.lower().strip(), b.lower().strip()
        if not al or not bl:
            return False
        if al == bl or al in bl or bl in al:
            return True
        ta, tb = cls._tokens(al), cls._tokens(bl)
        if not ta or not tb:
            return False
        return len(ta & tb) / max(1, len(ta | tb)) >= 0.72

    def _all_active(self) -> List[MemoryNote]:
        return list(self.quests) + list(self.scratchpad)

    def add_note(self, category: str, text: str, location: str = "", step: int = 0) -> Optional[MemoryNote]:
        clean = self._clean(text)
        if len(clean) < 4:
            return None
        if is_control_note(clean) or is_unnecessary_note(clean):
            # Never store guard/masking state or logs of actions/pathing in the notebook.
            # Remember the rejection so the Supervisor sees why and stops re-emitting it.
            reason = "control/loop state" if is_control_note(clean) else "notebook allows only uncompleted quest, NPC/shop location, or goal; no action/pathing logs"
            if not any(r.get("text") == clean for r in self.recent_rejected):
                self.recent_rejected.append({"text": clean, "reason": reason})
            return None
        cat = category.strip().lower() if category else "discovery"
        if cat not in self.VALID_CATEGORIES:
            cat = "discovery"
        tier = "quest" if cat in self.QUEST_CATEGORIES else "scratchpad"
        bucket = self.quests if tier == "quest" else self.scratchpad
        cap = self.MAX_QUESTS if tier == "quest" else self.MAX_SCRATCHPAD

        for existing in self._all_active():
            if self._is_similar(existing.text, clean):
                if len(clean) > len(existing.text):
                    existing.text = clean
                existing.step = step or existing.step
                existing.updated_at = time.time()
                return existing

        self._seq += 1
        note = MemoryNote(
            id=f"n{self._seq}",
            tier=tier,
            category=cat,
            text=clean,
            location=location,
            step=step,
        )
        if len(bucket) >= cap:
            evicted = bucket.pop(0)
            self.archived_notes.append(evicted.to_dict())
        bucket.append(note)
        return note

    def purge_control_notes(self) -> int:
        """Drop notes that only describe guard/masking state; returns how many were removed."""
        removed = 0
        for attr in ("scratchpad", "quests"):
            kept: List[MemoryNote] = []
            for n in getattr(self, attr):
                if is_control_note(n.text):
                    removed += 1
                else:
                    kept.append(n)
            setattr(self, attr, kept)
        return removed

    def prune_unnecessary_notes(self, current_step: int = 0, max_age_steps: int = 120) -> int:
        """Regular notebook cleanup: drop control/action/pathing clutter, old scratchpad
        reminders and stale archived copies. Returns how many entries were removed."""
        removed = 0
        self.last_pruned = []
        for attr in ("scratchpad", "quests"):
            kept: List[MemoryNote] = []
            for n in getattr(self, attr):
                if is_unnecessary_note(n.text):
                    removed += 1
                    self.last_pruned.append(n.text[:90])
                    continue
                if attr == "scratchpad" and current_step and n.step and (current_step - n.step) >= max_age_steps:
                    removed += 1
                    self.last_pruned.append(n.text[:90])
                    continue
                kept.append(n)
            setattr(self, attr, kept)
        keep_arch = [a for a in self.archived_notes if not is_unnecessary_note(str(a.get("text", "")))]
        removed += len(self.archived_notes) - len(keep_arch)
        self.archived_notes = deque(keep_arch, maxlen=60)
        return removed

    def update_note(self, note_id: str, text: str, step: int = 0) -> bool:
        clean = self._clean(text)
        if len(clean) < 4 or is_control_note(clean) or is_unnecessary_note(clean):
            return False
        for n in self._all_active():
            if n.id == note_id:
                n.text = clean
                if step:
                    n.step = step
                n.updated_at = time.time()
                return True
        return False

    def remove_note(self, note_id: str) -> bool:
        for bucket in (self.scratchpad, self.quests):
            for i, n in enumerate(bucket):
                if n.id == note_id:
                    self.archived_notes.append(bucket.pop(i).to_dict())
                    return True
        return False

    def archive_stale_scratchpad(self, current_map: str, current_step: int, max_age_steps: int = 45) -> int:
        """Auto-archive scratchpad notes from other maps once stale so active context stays lean."""
        cur_low = (current_map or "").lower()
        cur_prefix = cur_low.split("_", 1)[0]
        archived = 0
        kept: List[MemoryNote] = []
        for n in self.scratchpad:
            n_low = (n.location or "").lower()
            n_prefix = n_low.split("_", 1)[0]
            same_region = (not n_prefix) or (n_prefix == cur_prefix)
            if not same_region and (current_step - n.step) >= max_age_steps:
                self.archived_notes.append(n.to_dict())
                archived += 1
            else:
                kept.append(n)
        self.scratchpad = kept
        return archived

    def apply_ops(self, ops: Optional[Dict[str, Any]], location: str = "", step: int = 0) -> List[str]:
        if not isinstance(ops, dict):
            return []
        changes: List[str] = []
        for rid in (ops.get("remove") or [])[:6]:
            if isinstance(rid, str) and self.remove_note(rid.strip()):
                changes.append(f"-{rid.strip()}")
        for upd in (ops.get("update") or [])[:4]:
            if isinstance(upd, dict) and upd.get("id") and upd.get("text"):
                if self.update_note(str(upd["id"]).strip(), str(upd["text"]), step=step):
                    changes.append(f"~{str(upd['id']).strip()}")
        for add in (ops.get("add") or [])[:4]:
            if isinstance(add, dict) and add.get("text"):
                n = self.add_note(str(add.get("category") or "discovery"), str(add["text"]), location=location, step=step)
                if n is not None:
                    changes.append(f"+{n.id}:{n.text[:40]}")
        return changes

    def to_list(self) -> List[Dict[str, Any]]:
        return [n.to_dict() for n in self._all_active()]

    def to_prompt_dict(self, current_map: str = "") -> Dict[str, Any]:
        cur_low = (current_map or "").lower()
        recalled = [
            {"category": a.get("category"), "text": a.get("text"), "loc": a.get("location")}
            for a in self.archived_notes
            if cur_low and str(a.get("location", "")).lower() == cur_low
        ][-3:]
        return {
            "scratchpad": [{"id": n.id, "cat": n.category, "loc": n.location, "text": sanitize_tool_references(n.text)} for n in self.scratchpad],
            "open_quests_and_blockers": [{"id": n.id, "cat": n.category, "loc": n.location, "text": sanitize_tool_references(n.text)} for n in self.quests],
            "recalled_here": [{**r, "text": sanitize_tool_references(str(r.get("text", "")))} for r in recalled],
            "recent_rejected": list(self.recent_rejected)[-4:],
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self._seq,
            "scratchpad": [n.to_dict() for n in self.scratchpad],
            "quests": [n.to_dict() for n in self.quests],
            "archived_notes": list(self.archived_notes),
        }

    def load_dict(self, d: Dict[str, Any]) -> None:
        self._seq = int(d.get("seq", 0))
        self.scratchpad = [
            n for n in (MemoryNote.from_dict(x) for x in d.get("scratchpad", [])[: self.MAX_SCRATCHPAD])
            if not is_unnecessary_note(n.text)
        ]
        self.quests = [
            n for n in (MemoryNote.from_dict(x) for x in d.get("quests", [])[: self.MAX_QUESTS])
            if not is_unnecessary_note(n.text)
        ]
        self.archived_notes = deque(
            [a for a in list(d.get("archived_notes", []))[-60:] if not is_unnecessary_note(str(a.get("text", "")))],
            maxlen=60,
        )


class MemoryV3:
    """Persistent V3 3-tier memory + world knowledge base + fair-play trainer rematch memory."""

    def __init__(self, save_path: Optional[Path] = None) -> None:
        self.save_path = save_path
        self.notebook = HierarchicalNotebookAdapter()
        self.trainers: Dict[str, TrainerIntel] = {}
        self.after_action_reports: List[Dict[str, Any]] = []
        self.recent_events: List[str] = []
        self.recent_dialogues: List[Dict[str, Any]] = []
        self.failures: List[Dict[str, Any]] = []
        # V13: structured shop catalog: {map_name: [{"id": int, "name": str, "price": int}]}.
        # Old saves stored just a list of names; load() upgrades them with id=None so the
        # engine can resolve ids from the ROM item table.
        self.known_shops: Dict[str, List[Dict[str, Any]]] = {}
        self.seen_wild_by_map: Dict[str, List[str]] = {}
        # V15: highest wild enemy level observed per map (safe lead-rotation / flee estimates).
        self.seen_wild_max_level_by_map: Dict[str, int] = {}
        if save_path is not None and save_path.exists():
            self.load(save_path)

    @staticmethod
    def trainer_key_for(map_name: str, lead_species: str, lead_level: int, total_balls: int) -> str:
        return f"{map_name.strip().lower()}|{lead_species.strip().lower()}|L{lead_level}|B{total_balls}"

    def start_trainer_encounter(self, map_name: str, lead_species: str, lead_level: int, total_balls: int) -> TrainerIntel:
        key = self.trainer_key_for(map_name, lead_species, lead_level, total_balls)
        intel = self.trainers.get(key)
        if intel is None:
            intel = TrainerIntel(trainer_key=key, map_name=map_name, total_balls_seen=max(1, total_balls))
            self.trainers[key] = intel
        intel.total_balls_seen = max(intel.total_balls_seen, total_balls)
        intel.get_or_add_mon(lead_species, lead_level)
        intel.attempts += 1
        intel.last_seen_ts = time.time()
        return intel

    def record_wild_sighting(self, map_name: str, species: str, level: int = 0) -> bool:
        if not map_name or not species:
            return False
        if int(level or 0) > int(self.seen_wild_max_level_by_map.get(map_name, 0)):
            self.seen_wild_max_level_by_map[map_name] = int(level)
        lst = self.seen_wild_by_map.setdefault(map_name, [])
        if species not in lst:
            lst.append(species)
            return True
        return False

    def record_shop_stock(self, map_name: str, items: List[Tuple[Any, ...]]) -> None:
        if not map_name or not items:
            return
        recs: List[Dict[str, Any]] = []
        for it in items[:16]:
            if isinstance(it, dict):
                iid, nm, price = it.get("id", it.get("item_id")), it.get("name", ""), it.get("price", 0)
            elif len(it) >= 3:
                iid, nm, price = it[0], it[1], it[2]
            else:
                iid, nm, price = it[0], it[1], 0
            if nm is None or str(nm).strip() == "":
                continue
            try:
                iid_int = int(iid) if iid is not None else None
            except (TypeError, ValueError):
                iid_int = None
            recs.append({"id": iid_int, "name": str(nm), "price": int(price or 0)})
        self.known_shops[map_name] = recs

    def ingest_battle_observation(
        self,
        trainer_intel: Optional[TrainerIntel],
        active_enemy_species: str,
        active_enemy_level: int,
        battle_text: str,
    ) -> List[BattleIntelEvent]:
        events: List[BattleIntelEvent] = []
        if not battle_text:
            return events
        mon = trainer_intel.get_or_add_mon(active_enemy_species, active_enemy_level) if trainer_intel else None

        m_move = _MOVE_USED_RE.search(battle_text)
        if m_move:
            move_name = m_move.group(2).strip()
            if mon is not None and move_name and move_name not in mon.moves_observed:
                mon.moves_observed.append(move_name)
                events.append(BattleIntelEvent("NEW_MOVE", active_enemy_species, move_name))

        m_heal = _HEAL_ITEM_RE.search(battle_text)
        if m_heal and trainer_intel is not None:
            item_name = m_heal.group(1).strip()
            if item_name not in trainer_intel.trainer_items_used:
                trainer_intel.trainer_items_used.append(item_name)
            events.append(BattleIntelEvent("ENEMY_HEAL", active_enemy_species, item_name))

        m_ab = _ABILITY_RE.search(battle_text)
        if m_ab and mon is not None:
            ab = m_ab.group(2).strip()
            if mon.ability_observed != ab:
                mon.ability_observed = ab
                events.append(BattleIntelEvent("NEW_ABILITY", active_enemy_species, ab))

        m_item = _HELD_ITEM_RE.search(battle_text)
        if m_item and mon is not None:
            it = m_item.group(2).strip()
            if it and mon.held_item_observed != it:
                mon.held_item_observed = it
                events.append(BattleIntelEvent("NEW_ITEM", active_enemy_species, it))

        return events

    def finish_trainer_encounter(self, trainer_intel: TrainerIntel, won: bool, summary: str = "") -> None:
        trainer_intel.last_outcome = "WIN" if won else "LOSS"
        if won:
            trainer_intel.wins += 1
        else:
            trainer_intel.losses += 1
            trainer_intel.last_loss_summary = summary[:240]
            self.after_action_reports.append({
                "ts": time.time(),
                "trainer_key": trainer_intel.trainer_key,
                "map_name": trainer_intel.map_name,
                "observed_party": [m.to_dict() for m in trainer_intel.observed_party],
                "trainer_items_used": list(trainer_intel.trainer_items_used),
                "summary": summary[:240],
            })
            self.after_action_reports = self.after_action_reports[-16:]

    def record_event(self, text: str) -> None:
        self.recent_events.append(text[:160])
        self.recent_events = self.recent_events[-25:]

    def record_dialogue(self, map_name: str, text: str, pos: Optional[Tuple[int, int]] = None) -> bool:
        clean = " ".join((text or "").strip().split())
        if len(clean) < 4:
            return False
        for prev in self.recent_dialogues[-6:]:
            if prev.get("text") == clean[:180]:
                return False
        entry: Dict[str, Any] = {"map": map_name, "text": clean[:180]}
        if pos is not None:
            entry["pos"] = [int(pos[0]), int(pos[1])]
        self.recent_dialogues.append(entry)
        self.recent_dialogues = self.recent_dialogues[-16:]
        return True

    def record_failure(self, step: int, map_name: str, tool: str, reason: str) -> None:
        self.failures.append({"step": step, "map": map_name, "tool": tool, "reason": reason[:160]})
        self.failures = self.failures[-20:]

    def active_failures(self, current_step: int, max_age_steps: int = 12, limit: int = 5) -> List[Dict[str, Any]]:
        # Step numbers reset on every service restart while self.failures persists. Old entries
        # whose step is larger than current_step gave a NEGATIVE age and stayed "active"
        # forever, feeding pre-restart CycleGuard masks (e.g. masked hunt:grass_1) to the
        # recovery prompt, which then wrote permanent "avoid grass_1" notes into the notebook.
        return [
            f for f in self.failures
            if 0 <= (current_step - int(f.get("step", 0))) <= max_age_steps
        ][-limit:]

    def recent_losses(self, limit: int = 3) -> List[Dict[str, Any]]:
        return list(self.after_action_reports[-limit:])

    def undefeated_trainers_in_map(self, map_name: str) -> List[Dict[str, Any]]:
        mlow = (map_name or "").strip().lower()
        if not mlow:
            return []
        return [
            t.to_dict()
            for t in self.trainers.values()
            if t.map_name.strip().lower() == mlow and t.wins == 0 and t.losses > 0
        ]

    def save(self, path: Optional[Path] = None) -> None:
        out = path or self.save_path
        if out is None:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 3,
            "notebook": self.notebook.to_dict(),
            "trainers": {k: v.to_dict() for k, v in self.trainers.items()},
            "after_action_reports": self.after_action_reports,
            "recent_events": self.recent_events,
            "recent_dialogues": self.recent_dialogues,
            "failures": self.failures,
            "known_shops": self.known_shops,
            "seen_wild_by_map": self.seen_wild_by_map,
            "seen_wild_max_level_by_map": self.seen_wild_max_level_by_map,
        }
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)

    def load(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data.get("notebook"), dict):
            self.notebook.load_dict(data["notebook"])
        self.trainers = {k: TrainerIntel.from_dict(v) for k, v in data.get("trainers", {}).items()}
        self.after_action_reports = list(data.get("after_action_reports", []))[-16:]
        self.recent_events = list(data.get("recent_events", []))[-25:]
        self.recent_dialogues = list(data.get("recent_dialogues", []))[-16:]
        # Active failure windows are per-process: the step counter resets to 1 on every
        # restart, so pre-restart entries (even low-step ones) would replay as "current"
        # failures and poison recovery/planner prompts. Start every session with none.
        self.failures = []
        shops: Dict[str, List[Dict[str, Any]]] = {}
        raw_shops = data.get("known_shops", {})
        for sk, sv in (raw_shops.items() if isinstance(raw_shops, dict) else []):
            recs: List[Dict[str, Any]] = []
            for e in (sv if isinstance(sv, list) else []):
                if isinstance(e, dict):
                    try:
                        iid = int(e.get("id", e.get("item_id"))) if e.get("id", e.get("item_id")) is not None else None
                    except (TypeError, ValueError):
                        iid = None
                    nm = str(e.get("name") or "").strip()
                    if nm:
                        recs.append({"id": iid, "name": nm, "price": int(e.get("price") or 0)})
                elif isinstance(e, str) and e.strip():
                    recs.append({"id": None, "name": e.strip(), "price": 0})
            shops[str(sk)] = recs
        self.known_shops = shops
        self.seen_wild_by_map = {str(k): list(v) for k, v in data.get("seen_wild_by_map", {}).items()}
        self.seen_wild_max_level_by_map = {
            str(k): int(v) for k, v in data.get("seen_wild_max_level_by_map", {}).items()
        }
