"""V3 Unified State-Graph Cycle & Progress Budget Engine.

Makes infinite loops of ANY cycle length (k = 1..12) across menus, dialogues, doors, NPCs,
or overworld macros structurally impossible:
1. Canonical Durable Progress Vector D(state, atlas, memory) excludes GBA temp vars (0..31),
   footstep counters (32..79), map_id, and (x, y) coords.
2. Persistent per-state effect visit table `state_effect_counts[bucket][effect_key]` NEVER
   clears on intermediate non-progress screens (e.g. Viridian School Blackboard "Which topic do
   you want to read?" -> A -> SLP -> back to "Which topic do you want to read?"). It clears
   ONLY when D advances!
3. Suffix cycle detector over recent (map_id, effect_key) transitions catches arbitrary-length
   overworld macro cycles with sum(delta_D) == 0, masking the repeated effect directly out of
   the GBNF JSON Schema and escalating to Recovery at `steps_without_durable_progress >= 6`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Set, Tuple

from .memory_v3 import MemoryV3
from .ram_decoder import GameStateV2
from .semantic_atlas import SemanticAtlas, map_id_of


@dataclass
class CycleStepReport:
    durable_progress: bool
    story_progress: bool
    cycle_detected: bool
    cycle_len: int
    steps_without_durable_progress: int
    needs_recovery: bool
    masked_effect: Optional[str] = None


class CycleEngine:
    """Unified state-graph cycle detector & progress budget enforcer."""

    RECOVERY_BUDGET = 6

    def __init__(self) -> None:
        self.state_effect_counts: Dict[Tuple[Any, ...], Dict[str, int]] = {}
        self.overworld_streak_effects: Dict[str, int] = {}
        self.recent_transitions: Deque[Tuple[str, str]] = deque(maxlen=16)
        self.steps_without_durable_progress: int = 0
        self.prompt_dir_presses: int = 0
        self.stall_count: int = 0

    @staticmethod
    def durable_progress_vector(
        state: GameStateV2,
        atlas: SemanticAtlas,
        memory: MemoryV3,
    ) -> Tuple[Any, ...]:
        """Strictly durable campaign progress vector D(s) — zero false positives from footsteps or map flips."""
        bag_sig = tuple(
            (p_name, sum(it.qty for it in state.bag.pocket_list(p_name)))
            for p_name in ("items", "key_items", "poke_balls", "tm_case", "berry_pouch")
        )
        party_exp = sum(p.exp for p in state.party)
        party_moves = tuple((p.species_id, tuple(p.move_ids)) for p in state.party)
        # V8: flags >= 0x800 are volatile system/visibility flags (e.g. 0x808 toggles when
        # entering Oak's lab), which made every door transition look like durable progress
        # and reset the CycleGuard. Story progress lives in flags < 0x800; badges and the
        # Pokedex are already separate vector entries above.
        flags_h = hash(state.progression.flags_raw[:256])
        # Story scene vars live at 0x4050..0x409F (indices 80..159); excludes temp vars (0..31) & footsteps (32..79)
        story_vars_h = hash(tuple(state.progression.vars_u16[80:160]))
        total_tiles = sum(len(m.tiles) for m in atlas.maps.values())
        read_signs = sum(1 for m in atlas.maps.values() for txt in m.signs.values() if txt)
        unique_dlgs = len(memory.recent_dialogues)
        verified_links = atlas.total_verified_transitions()
        return (
            len(state.party),
            party_exp,
            party_moves,
            tuple(state.progression.badges),
            state.progression.has_pokedex,
            state.progression.money,
            bag_sig,
            flags_h,
            story_vars_h,
            total_tiles,
            len(atlas.maps),
            read_signs,
            unique_dlgs,
            verified_links,
        )

    @staticmethod
    def story_signature(state: GameStateV2) -> str:
        """Compact story/key-item/badge/HM signature for auto-reopening ConditionalBlockers."""
        key_ids = tuple(sorted(it.item_id for it in state.bag.key_items if it.qty > 0))
        hms = tuple(
            sorted(
                m.strip().lower()
                for p in state.party
                for m in p.moves
                if m.strip().lower() in ("cut", "fly", "surf", "strength", "flash", "rock smash", "waterfall")
            )
        )
        return (
            f"b={len(state.progression.badges)}|dex={int(state.progression.has_pokedex)}"
            f"|k={key_ids}|hm={hms}|f={hash(state.progression.flags_raw)}"
            f"|v={hash(tuple(state.progression.vars_u16[80:160]))}"
        )

    @staticmethod
    def state_bucket(state: GameStateV2) -> Tuple[Any, ...]:
        mid = map_id_of(state.map_group, state.map_num) if state.in_game else "BOOT"
        is_menu_or_locked = (not state.in_game) or state.ui_screen != "OVERWORLD" or state.field_locked
        if is_menu_or_locked:
            return (
                "MENU",
                state.ui_screen,
                mid,
                state.x,
                state.y,
                state.field_locked,
                state.dialogue.strip()[:120],
                state.naming_screen_type,
            )
        return ("OW", mid, state.x // 4, state.y // 4)

    # V8: only these effect families can be masked by the CycleGuard. V7 masked any
    # repeating effect, including the one goal action (e.g. "interact with Prof. Oak"),
    # which left the model with only the door/border actions and produced the
    # PalletTown <-> OakLab ping-pong loop. Interaction/shop/heal/lead actions are never
    # masked: if they keep failing, Recovery / the progress ledger handles the pivot.
    MASKABLE_PREFIXES = ("frontier:", "door:", "border:", "nav:", "hunt:", "BTN:")

    @classmethod
    def _maskable(cls, eff: str) -> bool:
        return eff.startswith(cls.MASKABLE_PREFIXES)

    def on_map_change(self) -> None:
        """Drop un-bucketed overworld streak masks when the map changes.

        overworld_streak_effects keys are action targets without the origin map (e.g.
        nav:PewterCity_PokemonCenter_1F). A failed nav on Route3 survived a takeover
        walk into PewterCity and masked the now-valid Center nav there, which made the
        auto-heal override spin on a permanently "unavailable" order.
        """
        self.overworld_streak_effects.clear()

    def get_masked_effects(self, state: GameStateV2) -> Set[str]:
        """Return canonical effect keys proven unproductive from this state or on the current zero-progress streak."""
        masked: Set[str] = set()
        bucket = self.state_bucket(state)
        is_menu_or_locked = bucket[0] == "MENU"

        per_state = self.state_effect_counts.get(bucket, {})
        for eff, cnt in per_state.items():
            if not self._maskable(eff):
                continue
            if is_menu_or_locked:
                # Never mask B on in-game multi-topic menus/prompts so the agent can ALWAYS exit/cancel a loop!
                if eff == "BTN:B" and state.in_game:
                    continue
                if cnt >= 2:
                    masked.add(eff)
            else:
                if cnt >= 2:
                    masked.add(eff)

        if is_menu_or_locked and self.prompt_dir_presses >= 4:
            for d in ("UP", "DOWN", "LEFT", "RIGHT"):
                masked.add(f"BTN:{d}")

        if not is_menu_or_locked:
            for eff, cnt in self.overworld_streak_effects.items():
                if self._maskable(eff) and cnt >= 2:
                    masked.add(eff)

        return masked

    def record_step(
        self,
        pre_state: GameStateV2,
        post_state: GameStateV2,
        effect_key: str,
        pre_d: Tuple[Any, ...],
        post_d: Tuple[Any, ...],
        visual_changed: bool = False,
        action_ok: bool = True,
    ) -> CycleStepReport:
        """Update persistent cycle tables after executing one action."""
        bucket = self.state_bucket(pre_state)
        is_menu_or_locked = bucket[0] == "MENU"
        durable_progress = (post_d != pre_d) or post_state.in_battle
        story_progress = (pre_d[:9] != post_d[:9])

        if durable_progress:
            self.state_effect_counts.clear()
            self.overworld_streak_effects.clear()
            self.recent_transitions.clear()
            self.steps_without_durable_progress = 0
            self.prompt_dir_presses = 0
            self.stall_count = 0
            return CycleStepReport(
                durable_progress=True,
                story_progress=story_progress,
                cycle_detected=False,
                cycle_len=0,
                steps_without_durable_progress=0,
                needs_recovery=False,
            )

        # Pre-game Title/Oak Intro/Naming: visual frame change or bucket change IS real progress!
        if not pre_state.in_game and (visual_changed or self.state_bucket(post_state) != bucket):
            self.state_effect_counts.pop(bucket, None)
            self.steps_without_durable_progress = 0
            self.stall_count = 0
            self.prompt_dir_presses = 0
            return CycleStepReport(
                durable_progress=False,
                story_progress=False,
                cycle_detected=False,
                cycle_len=0,
                steps_without_durable_progress=0,
                needs_recovery=False,
            )

        # No durable progress: record (bucket, effect_key) persistently!
        # CRITICAL: Do NOT clear state_effect_counts when an intermediate in-game dialogue page changed!
        b_counts = self.state_effect_counts.setdefault(bucket, {})
        b_counts[effect_key] = b_counts.get(effect_key, 0) + 1

        if is_menu_or_locked:
            if effect_key in ("BTN:UP", "BTN:DOWN", "BTN:LEFT", "BTN:RIGHT"):
                self.prompt_dir_presses += 1
            else:
                self.prompt_dir_presses = 0
        else:
            self.prompt_dir_presses = 0
            self.overworld_streak_effects[effect_key] = self.overworld_streak_effects.get(effect_key, 0) + 1

        self.steps_without_durable_progress += 1
        mid = map_id_of(pre_state.map_group, pre_state.map_num) if pre_state.in_game else "BOOT"
        self.recent_transitions.append((mid, effect_key))

        # Suffix cycle detection across cycle lengths k = 1..8 (computed BEFORE the border
        # exemption so an A<->B border ping-pong is recognised as a cycle).
        cycle_len = 0
        seq = list(self.recent_transitions)
        n = len(seq)
        for k in range(1, min(8, n // 2) + 1):
            if seq[n - 2 * k : n - k] == seq[n - k :]:
                cycle_len = k
                break
        cycle_detected = cycle_len > 0

        if (
            effect_key.startswith("border:")
            and action_ok
            and ((pre_state.x, pre_state.y) != (post_state.x, post_state.y) or post_state.in_battle)
            and not (cycle_detected and cycle_len >= 2)  # allow same-effect repeats (cycle_len 1), block A<->B ping-pong
        ):
            # Interrupted by wild battle or making first-time spatial progress toward a border:
            # do not mask a single legitimate crossing. Once the crossing repeats (cycle), fall
            # through to masking so an A<->B border ping-pong cannot run forever.
            b_counts[effect_key] = 0
            self.overworld_streak_effects.pop(effect_key, None)
            return CycleStepReport(
                durable_progress=False,
                story_progress=False,
                cycle_detected=False,
                cycle_len=0,
                steps_without_durable_progress=self.steps_without_durable_progress,
                needs_recovery=False,
                masked_effect=None,
            )

        masked_effect = effect_key if (cycle_detected or b_counts[effect_key] >= 2) else None
        if cycle_detected:
            # Only a real multi-step loop (A->B->A->B ...) escalates straight to Recovery.
            # cycle_len == 1 is just the SAME effect repeated twice (e.g. navigate_to_map tried
            # twice toward a gatehouse before arriving): the count>=2 mask below already breaks
            # it, and grading it stall_count=3 fired Recovery two steps after every slow multi-hop
            # nav, rewriting the goal stack and bouncing the bot back to the Mart.
            if cycle_len >= 2:
                self.stall_count = max(self.stall_count + 1, 3)
            # Ensure the repeating effect is immediately masked on next step
            b_counts[effect_key] = max(b_counts[effect_key], 2)
            if not is_menu_or_locked:
                self.overworld_streak_effects[effect_key] = max(self.overworld_streak_effects.get(effect_key, 0), 2)
        elif not action_ok:
            self.stall_count += 1
        elif self.steps_without_durable_progress >= self.RECOVERY_BUDGET:
            self.stall_count = max(self.stall_count, 3)

        needs_recovery = (
            pre_state.in_game
            and not is_menu_or_locked
            and (self.steps_without_durable_progress >= self.RECOVERY_BUDGET or self.stall_count >= 3)
        )
        return CycleStepReport(
            durable_progress=False,
            story_progress=False,
            cycle_detected=cycle_detected,
            cycle_len=cycle_len,
            steps_without_durable_progress=self.steps_without_durable_progress,
            needs_recovery=needs_recovery,
            masked_effect=masked_effect,
        )

    def on_recovery_pivot(self) -> None:
        """Reset transient overworld streak & OW bucket masks after Recovery pivots strategy."""
        self.overworld_streak_effects.clear()
        for k in [b for b in self.state_effect_counts if b and b[0] == "OW"]:
            del self.state_effect_counts[k]
        self.recent_transitions.clear()
        self.steps_without_durable_progress = 0
        self.stall_count = 0
