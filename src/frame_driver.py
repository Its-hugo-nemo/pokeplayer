"""1x condition-driven FrameDriver with exact Gen 3 walking, 1-press ledges, and animation overlap."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .config import V2Config
from .emulator import EmulatorBus
from .ram_decoder import FairPlayRAMDecoder, GameStateV2
from .semantic_atlas import PathStep


@dataclass
class WalkResult:
    reached: bool
    reason: str  # ARRIVED | MAP_CHANGED | BATTLE_STARTED | FIELD_LOCKED | BLOCKED | TIMEOUT
    state: GameStateV2
    steps_completed: int = 0


class FrameDriver:
    """Replaces blind sleeps with predicate-verified 1x frame stepping."""

    def __init__(
        self,
        bus: EmulatorBus,
        decoder: FairPlayRAMDecoder,
        config: Optional[V2Config] = None,
    ) -> None:
        self.bus = bus
        self.decoder = decoder
        self.config = config or V2Config()
        self._overlap_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v2-overlap")
        # Live runner sets this so headless tick_frames is throttled to the GBA's
        # 60 fps.  Without it tick_frames(1) runs as fast as the CPU allows
        # (several hundred fps), which made the streamed game look sped up.
        self.pace_1x = False

    def close(self) -> None:
        self._overlap_pool.shutdown(wait=False)

    def _advance_one_frame(self) -> None:
        """Advance 1 frame synchronously in headless mode, or sleep ~16ms when Qt 60 FPS timer owns ticking."""
        if getattr(self.bus, "external_ticker", False):
            time.sleep(1.0 / max(1, self.config.target_fps))
        else:
            t0 = time.perf_counter()
            self.bus.tick_frames(1)
            if getattr(self, "pace_1x", False):
                rem = (1.0 / max(1, self.config.target_fps)) - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

    def wait_for_input_drain(self, max_frames: int = 90) -> GameStateV2:
        for _ in range(max_frames):
            _, busy, _ = self.bus.status()
            if not busy:
                break
            self._advance_one_frame()
        return self.decoder.read_state()

    def wait_until(
        self,
        predicate: Callable[[GameStateV2], bool],
        max_frames: int = 300,
        poll_every_frames: int = 1,
    ) -> Tuple[bool, GameStateV2]:
        """Step/poll at 1x until `predicate(state)` becomes True or `max_frames` elapses."""
        step_n = max(1, poll_every_frames)
        elapsed = 0
        state = self.decoder.read_state()
        if predicate(state):
            return True, state
        while elapsed < max_frames:
            for _ in range(step_n):
                self._advance_one_frame()
                elapsed += 1
                if elapsed >= max_frames:
                    break
            state = self.decoder.read_state()
            if predicate(state):
                return True, state
        return False, state

    def press_and_wait(
        self,
        keys: List[str],
        predicate: Optional[Callable[[GameStateV2], bool]] = None,
        hold_frames: Optional[int] = None,
        release_frames: Optional[int] = None,
        max_frames: int = 120,
    ) -> Tuple[bool, GameStateV2]:
        """Send key press and settle until input drains AND `predicate(state)` holds."""
        h = self.config.tap_hold_frames if hold_frames is None else hold_frames
        r = self.config.tap_release_frames if release_frames is None else release_frames
        self.bus.press_keys(keys, hold_frames=h, release_frames=r)
        self.wait_for_input_drain(max_frames=max(h + r + 10, 30))
        if predicate is None:
            return True, self.decoder.read_state()
        return self.wait_until(predicate, max_frames=max_frames)

    def tap_button(
        self,
        button: str,
        predicate: Optional[Callable[[GameStateV2], bool]] = None,
        max_frames: int = 90,
    ) -> Tuple[bool, GameStateV2]:
        return self.press_and_wait([button], predicate=predicate, max_frames=max_frames)

    def walk_step(self, step: PathStep) -> WalkResult:
        """Execute one exact A* step (16-frame 1-tile walk OR 1-press 2-tile ledge jump)."""
        before = self.decoder.read_state()
        if not before.in_game or before.in_battle:
            return WalkResult(False, "BATTLE_STARTED" if before.in_battle else "FIELD_LOCKED", before)
        if before.field_locked:
            return WalkResult(False, "FIELD_LOCKED", before)

        start_map = (before.map_group, before.map_num)
        start_xy = (before.x, before.y)

        # Gen 3 walking: strictly run=False, 12 hold + 4 release = 16 frames = exact 1 tile.
        # Ledge jump: SINGLE press of 10 hold + 6 release, then wait for 2-tile landing (~32 frames).
        def _settled(s: GameStateV2) -> bool:
            if s.in_battle:
                return True
            if (s.map_group, s.map_num) != start_map:
                return True
            if (s.x, s.y) == step.target_xy:
                return True
            if s.field_locked and (s.x, s.y) == start_xy:
                return True
            return False

        def _press_and_settle() -> GameStateV2:
            if step.is_ledge:
                self.bus.press_button(step.direction, hold_frames=10, release_frames=6, run=False)
                max_wait = self.config.ledge_wait_frames
            else:
                self.bus.press_button(
                    step.direction,
                    hold_frames=self.config.walk_hold_frames,
                    release_frames=self.config.walk_release_frames,
                    run=False,
                )
                max_wait = 24
            self.wait_for_input_drain(max_frames=24)
            _, settled = self.wait_until(_settled, max_frames=max_wait)
            return settled

        after = _press_and_settle()
        if (not after.in_battle and (after.map_group, after.map_num) == start_map
                and (after.x, after.y) != step.target_xy and not after.field_locked):
            # A dropped press or frame hiccup looked exactly like a wall.  Confirm the
            # block with ONE retry before reporting BLOCKED: callers record a BLOCKED
            # tile as impassable, and a false one at a choke point used to disconnect
            # the map's region graph ("no static route ..." until service restart).
            after = _press_and_settle()

        if after.in_battle:
            return WalkResult(False, "BATTLE_STARTED", after)
        if (after.map_group, after.map_num) != start_map:
            # Settle warp fade-out cleanly
            _, settled = self.wait_for_warp_settlement(start_map[0], start_map[1])
            if settled.in_battle:
                # A wild battle starting mid-warp ends the settle wait; report it
                # as BATTLE_STARTED instead of a successful warp arrival.
                return WalkResult(False, "BATTLE_STARTED", settled)
            return WalkResult(True, "MAP_CHANGED", settled, steps_completed=1)
        if after.field_locked:
            moved = 1 if (after.x, after.y) == step.target_xy else 0
            return WalkResult(False, "FIELD_LOCKED", after, steps_completed=moved)
        if (after.x, after.y) == step.target_xy:
            return WalkResult(True, "ARRIVED", after, steps_completed=1)
        return WalkResult(False, "BLOCKED", after)

    def walk_path(self, steps: List[PathStep]) -> WalkResult:
        """Execute a multi-step A* sequence at 1x, stopping cleanly on arrival, map change, battle, or blocker."""
        cur_state = self.decoder.read_state()
        done = 0
        for st in steps:
            res = self.walk_step(st)
            cur_state = res.state
            done += res.steps_completed
            if res.reason in ("MAP_CHANGED", "BATTLE_STARTED", "FIELD_LOCKED", "BLOCKED", "TIMEOUT"):
                return WalkResult(res.reached, res.reason, cur_state, steps_completed=done)
        return WalkResult(True, "ARRIVED", cur_state, steps_completed=done)

    def wait_for_warp_settlement(
        self,
        prev_map_group: int,
        prev_map_num: int,
        max_frames: int = 180,
    ) -> Tuple[bool, GameStateV2]:
        """Wait for full map change (checking BOTH map_group AND map_num) and field unlock."""
        return self.wait_until(
            lambda s: (
                s.in_battle
                or (
                    (s.map_group != prev_map_group or s.map_num != prev_map_num)
                    and not s.field_locked
                    and s.ui_screen == "OVERWORLD"
                )
            ),
            max_frames=max_frames,
        )

    def start_overlapped_task(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        """Launch an async Ollama inference task while GBA continues playing a 1x animation."""
        return self._overlap_pool.submit(fn, *args, **kwargs)

    def drain_animation_with_overlap(
        self,
        stop_predicate: Callable[[GameStateV2], bool],
        tap_a: bool = True,
        max_frames: int = 420,
        overlap_fn: Optional[Callable[[], Any]] = None,
    ) -> Tuple[bool, GameStateV2, Optional[Future]]:
        """Advance a 1x non-choice animation (battle intro, heal jingle) while optionally overlapping inference."""
        fut = self.start_overlapped_task(overlap_fn) if overlap_fn is not None else None
        elapsed = 0
        state = self.decoder.read_state()
        while elapsed < max_frames and not stop_predicate(state):
            if tap_a and state.ui_screen != "EVOLUTION":
                self.bus.press_keys(["A"], hold_frames=4, release_frames=8)
                self.wait_for_input_drain(max_frames=18)
                elapsed += 12
            else:
                for _ in range(4):
                    self._advance_one_frame()
                    elapsed += 1
            state = self.decoder.read_state()
        return stop_predicate(state), state, fut
