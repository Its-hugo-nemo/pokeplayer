"""Living BattlePlan state object and BattleDiffWatcher invalidation detector (V8).

Strictly zero hardcoded battle overrides: BattleDiffWatcher NEVER selects a move or forces
an action. It solely detects meaningful tactical state changes (key events) so the Battle
Tactician LLM updates its BattlePlan when new information arrives or assumptions break.

V8 changes vs V7:
- BattlePlan carries the full plan authored by the tactician (matchup notes, catch
  threshold, heal threshold, preserve list) and is revised, never rebuilt from scratch blind.
- The watcher detects the key events V7 missed or mis-timed: enemy switch/faint, own
  switch/faint, HP threshold crossing, status/volatile/stage changes, enemy heal, new
  enemy intel, catch threshold crossing, failed attacks, failed switches, and a periodic
  refresh every N actions so a stale plan cannot run the fight on autopilot.
- Triggers are edge-triggered (a threshold fires when crossed, not on every turn while
  below it) so a stuck battle cannot flood the slow strategist model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .memory_v3 import BattleIntelEvent
from .ram_decoder import GameStateV2


@dataclass
class BattlePlan:
    """Explicit LLM-authored battle strategy updated dynamically as the fight unfolds."""

    battle_id: str
    revision: int = 1
    thought_summary: str = ""
    goal: str = "win_conserving_hp"  # win_conserving_hp | sweep_setup | switch_train | weaken_and_catch | escape_safely
    enemy_assessment: str = ""
    matchup_notes: str = ""
    heal_below_hp_pct: int = 35
    cure_status_or_confusion: bool = True
    preserve_slots: List[int] = field(default_factory=list)
    want_catch: bool = False
    catch_hp_threshold_pct: int = 40
    turn_directive: str = ""
    # Optional LLM-declared commitment (ONLY set when LLM explicitly chooses it; never forced)
    committed_move_slot: Optional[int] = None
    commit_until: str = "once"  # once | ko | catch_hp
    commit_turns_left: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "battle_id": self.battle_id,
            "revision": self.revision,
            "thought_summary": self.thought_summary,
            "goal": self.goal,
            "enemy_assessment": self.enemy_assessment,
            "matchup_notes": self.matchup_notes,
            "resource_policy": {
                "heal_below_hp_pct": self.heal_below_hp_pct,
                "cure_status_or_confusion": self.cure_status_or_confusion,
                "preserve_slots": list(self.preserve_slots),
            },
            "catch_policy": {
                "want_catch": self.want_catch,
                "catch_hp_threshold_pct": self.catch_hp_threshold_pct,
            },
            "turn_directive": self.turn_directive,
            "commit": {
                "move_slot": self.committed_move_slot,
                "until": self.commit_until,
                "turns_left": self.commit_turns_left,
            },
        }

    @classmethod
    def from_llm_dict(cls, battle_id: str, data: Dict[str, Any], prev_revision: int = 0) -> "BattlePlan":
        """Build a plan from either the V8 flat tactician schema or the legacy nested dict."""
        rp = data.get("resource_policy") or {}
        cp = data.get("catch_policy") or {}
        cm = data.get("commit") or {}

        raw_slot = data.get("commit_move_slot", cm.get("move_slot"))
        slot: Optional[int] = None
        if isinstance(raw_slot, int) and 1 <= raw_slot <= 4:
            slot = raw_slot
        elif isinstance(raw_slot, str) and raw_slot.strip().isdigit() and 1 <= int(raw_slot) <= 4:
            slot = int(raw_slot)

        until = str(data.get("commit_until", cm.get("until", "once")) or "once")
        if until not in ("once", "ko", "catch_hp"):
            until = "once"
        if bool(data.get("want_catch", cp.get("want_catch", False))) and until == "ko":
            # "Fight with this move until the enemy faints" is self-defeating on a mon
            # you intend to catch (the catch only exists while it is alive). Treat the
            # commitment as a chip-until-catch-window order instead of a KO order.
            until = "catch_hp"

        raw_max = data.get("commit_max_turns", cm.get("max_turns", 0))
        try:
            max_turns = int(raw_max or 0)
        except (TypeError, ValueError):
            max_turns = 0
        max_turns = max(0, min(4, max_turns))

        want_catch = data.get("want_catch", cp.get("want_catch", False))
        raw_catch_thr = data.get("catch_hp_threshold_pct", cp.get("catch_hp_threshold_pct", 40))
        raw_heal = data.get("heal_below_hp_pct", rp.get("heal_below_hp_pct", 35))
        try:
            catch_thr = max(5, min(80, int(raw_catch_thr if raw_catch_thr is not None else 40)))
        except (TypeError, ValueError):
            catch_thr = 40
        try:
            heal_thr = max(10, min(80, int(raw_heal if raw_heal is not None else 35)))
        except (TypeError, ValueError):
            heal_thr = 35

        preserve = data.get("preserve_slots", rp.get("preserve_slots", [])) or []
        preserve_slots = [int(s) for s in preserve if isinstance(s, int) and 1 <= int(s) <= 6]

        return cls(
            battle_id=battle_id,
            revision=prev_revision + 1,
            thought_summary=str(data.get("analysis") or data.get("thought_summary") or "")[:360],
            goal=str(data.get("goal") or "win_conserving_hp"),
            enemy_assessment=str(data.get("enemy_assessment") or "")[:240],
            matchup_notes=str(data.get("matchup_notes") or "")[:240],
            heal_below_hp_pct=heal_thr,
            cure_status_or_confusion=bool(rp.get("cure_status_or_confusion", True)),
            preserve_slots=preserve_slots,
            want_catch=bool(want_catch),
            catch_hp_threshold_pct=catch_thr,
            turn_directive=str(data.get("turn_directive") or "")[:260],
            committed_move_slot=slot,
            commit_until=until,
            # A "once" commitment is just this turn's action, never a persisted repeat.
            commit_turns_left=max_turns if (slot is not None and until != "once") else 0,
        )


@dataclass
class _TurnBaseline:
    enemy_sig: Tuple[Tuple[int, int], ...]
    enemy_hp_pcts: Tuple[int, ...]
    enemy_statuses: Tuple[str, ...]
    enemy_stages: Dict[str, int]
    enemy_volatiles: Tuple[str, ...]
    own_slot: int
    own_species_id: int
    own_hp_pct: int
    own_status: str
    own_stages: Dict[str, int]
    own_volatiles: Tuple[str, ...]
    weather: str
    own_screens: Tuple[str, ...]
    enemy_screens: Tuple[str, ...]
    enemy_alive_balls: int


class BattleDiffWatcher:
    """Detects tactical deltas requiring Battle Tactician plan revision (zero forced actions)."""

    PERIODIC_REFRESH_ACTIONS = 8

    def __init__(self) -> None:
        self._baseline: Optional[_TurnBaseline] = None
        self.turns_without_enemy_progress: int = 0
        self.switches_this_enemy: List[int] = []
        self.actions_since_plan_revision: int = 0
        self._pending_triggers: List[str] = []
        self._pending_switch_species_id: Optional[int] = None

    def reset(self) -> None:
        self._baseline = None
        self.turns_without_enemy_progress = 0
        self.switches_this_enemy = []
        self.actions_since_plan_revision = 0
        self._pending_triggers = []
        self._pending_switch_species_id = None

    def on_plan_revised(self) -> None:
        self.actions_since_plan_revision = 0

    def expect_switch(self, species_id: int) -> None:
        """Record that the player asked to switch to this species; verified next check."""
        self._pending_switch_species_id = int(species_id)

    def note_action_failure(self, tool: str, detail: str = "") -> None:
        """An executed battle action failed at the menu/FSM level; force a tactical revision."""
        self._pending_triggers.append(f"action_failed:{tool}")

    def _snapshot(self, state: GameStateV2) -> Optional[_TurnBaseline]:
        if not state.in_battle or state.battle is None or not state.battle.visible_enemies or not state.party:
            return None
        b = state.battle
        own_slot = b.active_own_slots[0] if b.active_own_slots else 1
        own_mon = state.party[max(0, min(len(state.party) - 1, own_slot - 1))]
        live_own = b.own_battlers[0] if b.own_battlers else None
        e0 = b.visible_enemies[0]
        return _TurnBaseline(
            enemy_sig=tuple((e.species_id, e.level) for e in b.visible_enemies),
            enemy_hp_pcts=tuple(e.hp_pct for e in b.visible_enemies),
            enemy_statuses=tuple(e.status_code for e in b.visible_enemies),
            enemy_stages=dict(e0.visible_stat_stages),
            enemy_volatiles=tuple(sorted(e0.visible_volatiles)),
            own_slot=own_slot,
            own_species_id=own_mon.species_id,
            own_hp_pct=own_mon.hp_pct,
            own_status=own_mon.status_code,
            own_stages=dict(live_own.stat_stages) if live_own else {},
            own_volatiles=tuple(sorted(live_own.volatiles)) if live_own else (),
            weather=b.weather,
            own_screens=tuple(sorted(b.own_side_screens)),
            enemy_screens=tuple(sorted(b.enemy_side_screens)),
            enemy_alive_balls=b.enemy_hud.alive_balls,
        )

    def check_revision_triggers(
        self,
        state: GameStateV2,
        plan: Optional[BattlePlan],
        intel_events: List[BattleIntelEvent],
        last_action_was_attack: bool = False,
    ) -> List[str]:
        """Return list of factual reasons the BattlePlan must be created or revised."""
        triggers: List[str] = []
        if plan is None:
            triggers.append("battle_start_no_plan")
        if self._pending_triggers:
            triggers.extend(self._pending_triggers)
            self._pending_triggers.clear()

        cur = self._snapshot(state)
        if cur is None:
            return list(dict.fromkeys(triggers))

        if state.ui_screen == "PARTY_MENU":
            triggers.append("party_menu_switch_decision")
        elif state.ui_screen in ("MOVE_LEARN", "MOVE_LEARN_PROMPT"):
            triggers.append("move_learn_decision")

        # Newly observed opponent moves, abilities, items, or Trainer Potions
        for ev in intel_events:
            triggers.append(f"new_intel:{ev.kind}:{ev.species}:{ev.detail}")

        # A switch we ordered either landed or silently failed.
        if self._pending_switch_species_id is not None:
            if cur.own_species_id == self._pending_switch_species_id:
                triggers.append("switch_completed")
                self._pending_switch_species_id = None
            elif state.ui_screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET"):
                triggers.append(f"switch_failed:active_still_{cur.own_species_id}")
                self._pending_switch_species_id = None

        prev = self._baseline
        if prev is not None:
            if cur.enemy_sig != prev.enemy_sig or cur.enemy_alive_balls != prev.enemy_alive_balls:
                triggers.append("opponent_switched_or_fainted")
                self.turns_without_enemy_progress = 0
                self.switches_this_enemy = []

            if cur.own_slot != prev.own_slot or cur.own_species_id != prev.own_species_id:
                triggers.append("own_active_slot_changed")
            if cur.own_hp_pct <= 0:
                triggers.append("own_active_fainted")
            elif prev.own_hp_pct - cur.own_hp_pct >= 30:
                triggers.append(f"unexpected_heavy_damage:{prev.own_hp_pct}%->{cur.own_hp_pct}%")
            if plan is not None and cur.own_hp_pct <= plan.heal_below_hp_pct < prev.own_hp_pct:
                triggers.append(f"hp_below_plan_threshold:{cur.own_hp_pct}%<={plan.heal_below_hp_pct}%")

            if cur.own_status != prev.own_status and cur.own_status != "OK":
                triggers.append(f"own_new_status:{cur.own_status}")
            new_own_vol = set(cur.own_volatiles) - set(prev.own_volatiles)
            if new_own_vol:
                triggers.append(f"own_new_volatile:{','.join(sorted(new_own_vol))}")

            if cur.own_stages != prev.own_stages:
                triggers.append("own_stat_stage_changed")
            if cur.enemy_stages != prev.enemy_stages:
                triggers.append("enemy_stat_stage_changed")
            if cur.enemy_volatiles != prev.enemy_volatiles:
                triggers.append("enemy_volatile_changed")
            if cur.weather != prev.weather:
                triggers.append(f"weather_changed:{cur.weather}")
            if cur.own_screens != prev.own_screens or cur.enemy_screens != prev.enemy_screens:
                triggers.append("screens_changed")

            # Enemy healed (Hyper Potion / Full Restore / Recover)
            if len(cur.enemy_hp_pcts) == len(prev.enemy_hp_pcts):
                if any(c > p + 5 for c, p in zip(cur.enemy_hp_pcts, prev.enemy_hp_pcts)):
                    triggers.append("enemy_healed")

                enemy_hp_dropped = any(c < p for c, p in zip(cur.enemy_hp_pcts, prev.enemy_hp_pcts))
                enemy_status_added = cur.enemy_statuses != prev.enemy_statuses
                if enemy_hp_dropped or enemy_status_added:
                    self.turns_without_enemy_progress = 0
                else:
                    self.turns_without_enemy_progress += 1
                    if last_action_was_attack:
                        triggers.append("attack_dealt_zero_damage")
                    if self.turns_without_enemy_progress >= 4 and self.turns_without_enemy_progress % 4 == 0:
                        # Edge-triggered in 4-turn bands: appending on EVERY stagnant turn
                        # re-ran the 13 s tactician each step for hours on a stuck screen.
                        triggers.append(f"battle_stall:{self.turns_without_enemy_progress}_turns_no_progress")

                # Catch threshold crossing (edge-triggered, not every turn below threshold)
                has_balls = any(it.qty > 0 for it in state.bag.poke_balls)
                if plan is not None and plan.want_catch and has_balls and cur.enemy_hp_pcts:
                    was_above = (not prev.enemy_hp_pcts) or prev.enemy_hp_pcts[0] > plan.catch_hp_threshold_pct
                    if cur.enemy_hp_pcts[0] <= plan.catch_hp_threshold_pct and was_above:
                        triggers.append(f"catch_hp_reached:{cur.enemy_hp_pcts[0]}%")

        # Check active mon 0 PP / disabled on committed move
        if plan is not None and plan.committed_move_slot is not None and state.party:
            mon = state.party[max(0, min(len(state.party) - 1, cur.own_slot - 1))]
            idx = plan.committed_move_slot - 1
            if idx >= len(mon.pp) or mon.pp[idx] <= 0:
                triggers.append("committed_move_out_of_pp")
            live = state.battle.own_battlers[0] if state.battle and state.battle.own_battlers else None
            if live and idx < len(mon.move_ids) and live.disabled_move_id == mon.move_ids[idx]:
                triggers.append("committed_move_disabled")

        # Periodic refresh so a stale plan cannot run the whole fight on autopilot.
        if plan is not None and self.actions_since_plan_revision >= self.PERIODIC_REFRESH_ACTIONS:
            triggers.append(f"periodic_plan_refresh:{self.actions_since_plan_revision}_actions")

        return list(dict.fromkeys(triggers))

    def update_baseline(self, state: GameStateV2) -> None:
        self._baseline = self._snapshot(state)
        self.actions_since_plan_revision += 1


def catch_window_action(
    plan: Optional["BattlePlan"],
    advisory: Dict[str, Any],
    ball_ids: List[int],
) -> Optional[Dict[str, Any]]:
    """Deterministic catch-window rule: throw a ball when attacking would KO the catch target.

    A `want_catch` plan is a live intent to catch this wild Pokemon. If no usable damaging
    move can chip it safely (`safe_catch_chip`, computed by the battle advisor from type,
    stats and live enemy HP), any attack whose damage reaches the enemy's remaining HP
    faints it and the catch is lost for good. In that situation the only plan-consistent
    action is to throw a ball now. Likewise, once the enemy is at/below the plan's catch
    threshold, throwing now is what the plan asked for. Returns None while the planned
    weaken-then-catch sequence is still viable (safe chip move available and enemy above
    threshold), so the LLM keeps choosing the chip move / item.
    """
    if plan is None or not plan.want_catch or not ball_ids:
        return None
    if (advisory or {}).get("battle_type") not in ("WILD", "DOUBLE_WILD"):
        return None
    enemy = (advisory or {}).get("active_enemy") or {}
    hp_pct = enemy.get("hp_pct")
    if hp_pct is None:
        return None
    moves = advisory.get("active_moves") or []
    if float(hp_pct) > plan.catch_hp_threshold_pct and any(m.get("safe_catch_chip") for m in moves):
        return None
    return {"tool": "battle_catch", "ball_item_id": int(ball_ids[0])}
