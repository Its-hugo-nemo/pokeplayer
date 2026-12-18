"""Tests for V10 screen-settle and locked overworld dialogue stall fixes."""
from __future__ import annotations

from typing import Callable, List, Optional

from src.contracts import GameStateV2
from src.menu_fsms import MenuResult
from src.v10.runner import EngineV10
from src.v10.world import World
from tests.v10_fixtures import make_battle_state, make_mon, make_state

WORLD = World.load()


class ScriptedDriver:
    """Fake driver where decoder.read_state() yields a configurable state sequence."""

    def __init__(
        self,
        states: List[GameStateV2],
        on_tap: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        assert states, "states must be non-empty"
        self._states = list(states)
        self._idx = 0
        self._on_tap = on_tap
        self.taps: List[str] = []
        self.frames_advanced = 0
        self.bus = None

        class _Dec:
            def __init__(self, outer: ScriptedDriver) -> None:
                self.outer = outer

            def read_state(self, *a, **k) -> GameStateV2:
                return self.outer._next_state()

        self.decoder = _Dec(self)

    def _current_state(self) -> GameStateV2:
        return self._states[min(self._idx, len(self._states) - 1)]

    def _next_state(self) -> GameStateV2:
        st = self._current_state()
        if self._idx < len(self._states) - 1:
            self._idx += 1
        return st

    def wait_until(self, predicate, max_frames: int = 300, poll_every_frames: int = 1):
        step_n = max(1, poll_every_frames)
        elapsed = 0
        state = self.decoder.read_state()
        if predicate(state):
            return True, state
        while elapsed < max_frames:
            for _ in range(step_n):
                self.frames_advanced += 1
                elapsed += 1
                if elapsed >= max_frames:
                    break
            state = self.decoder.read_state()
            if predicate(state):
                return True, state
        return False, state

    def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
        self.taps.append(button)
        if self._on_tap is not None:
            self._on_tap(button, self._idx)
        if predicate is not None:
            return self.wait_until(predicate, max_frames=max_frames)
        st = self.decoder.read_state()
        return True, st

    def press_and_wait(self, keys, predicate=None, hold_frames=None, release_frames=None, max_frames: int = 120):
        for k in keys:
            self.taps.append(k)
        if predicate is not None:
            return self.wait_until(predicate, max_frames=max_frames)
        return True, self.decoder.read_state()

    def wait_for_input_drain(self, max_frames: int = 90):
        return self.decoder.read_state()

    def close(self):
        pass


class _FakeBattleFSM:
    def __init__(self, driver: ScriptedDriver) -> None:
        self.driver = driver
        self.actions: List[str] = []

    def execute_move(self, slot: int, target_index: int = 0) -> MenuResult:
        self.actions.append(f"move:{slot}")
        return MenuResult(True, "OK", f"used move {slot}", self.driver._current_state())

    def execute_run(self) -> MenuResult:
        self.actions.append("run")
        return MenuResult(True, "OK", "ran", self.driver._current_state())

    def execute_struggle(self) -> MenuResult:
        self.actions.append("struggle")
        return MenuResult(True, "OK", "struggle", self.driver._current_state())


def test_transient_battle_text_settles_without_pressing_a():
    """Test 1: Transient BATTLE_TEXT for 2 reads between BATTLE_ACTION reads must not tap A."""
    b_text1 = make_battle_state(ui_screen="BATTLE_TEXT")
    b_text1.dialogue = "Transitioning..."
    b_text2 = make_battle_state(ui_screen="BATTLE_TEXT")
    b_text2.dialogue = "Transitioning..."
    b_action = make_battle_state(ui_screen="BATTLE_ACTION")

    # _observe() consumes 1 BATTLE_TEXT; settle reads 1 more BATTLE_TEXT then 3 BATTLE_ACTION.
    driver = ScriptedDriver([b_text1, b_text2, b_action, b_action, b_action, b_action])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    bf = _FakeBattleFSM(driver)
    eng.ctx._fsms["battle"] = bf

    res = eng.tick()
    assert res.status == "running"
    assert "A" not in driver.taps, f"Must not press A during transient BATTLE_TEXT, got {driver.taps}"
    assert bf.actions, "Engine should have acted on the settled BATTLE_ACTION screen"
    assert res.action_key != "battle:battle_continue:"


def test_unsettled_screen_returns_settling_without_button_press():
    """If screen cannot settle within the frame budget, return settling TickResult with no taps."""
    states = []
    for i in range(40):
        s = make_battle_state(ui_screen="BATTLE_TEXT" if i % 2 == 0 else "BATTLE_ACTION")
        s.dialogue = f"blip {i}"
        states.append(s)

    driver = ScriptedDriver(states)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)
    res = eng.tick()
    assert res.status == "running"
    assert res.detail == "settling screen..."
    assert res.action_key.startswith("settle:")
    assert driver.taps == []


def test_stable_battle_text_changes_after_4_frames_not_flagged_by_loop_guard():
    """Test 2: Stable BATTLE_TEXT whose text changes after 4 frames advances without loop guard block."""
    t1 = make_battle_state(ui_screen="BATTLE_TEXT")
    t1.dialogue = "Wild RATTATA appeared!"
    t2 = make_battle_state(ui_screen="BATTLE_TEXT")
    t2.dialogue = "Go! WARTORTLE!"

    # Tick 1: _observe (t1), settle (t1, t1, t1), tap_button("A") -> t1 (text hasn't updated yet)
    # Tick 2: _observe (t1), settle (t1, t1, t1, t1, t2, t2, t2) -> settles on t2 after 4 frames!
    seq = (
        [t1] * 5  # tick 1: observe + 3 settle + tap_button read
        + [t1] * 4  # tick 2: observe + 3 frames before text changes
        + [t2] * 6  # tick 2: settles on t2 and taps A
    )
    driver = ScriptedDriver(seq)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    r1 = eng.tick()
    r2 = eng.tick()
    assert r1.action_key == "battle:battle_continue:"
    assert r2.action_key == "battle:battle_continue:"
    assert not any(o.get("event") == "battle_loop_escape" for o in eng.recent_outcomes)
    assert driver.taps == ["A", "A"]


def test_unstick_battle_waits_before_tapping_a_and_bounds_escapes():
    """_unstick_battle waits ~20 frames on BATTLE_TEXT before tapping A and stalls after 4 escapes."""
    stuck = make_battle_state(ui_screen="BATTLE_TEXT")
    stuck.dialogue = "Stuck battle text"
    driver = ScriptedDriver([stuck])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=1)

    results = [eng.tick() for _ in range(7)]
    # Tick 1: normal battle_continue. Ticks 2..5: 4 unstick escapes. Tick 6: stalled.
    assert any(r.action_key == "battle:unstick:1" for r in results)
    assert any(r.status == "stalled" and r.stalled for r in results)
    assert driver.frames_advanced >= 20


def test_locked_non_choice_dialogue_advances_after_frames_without_b():
    """Test 3a: Non-choice dialogue advances after several frames following A; no B press; not stalled."""
    d1 = make_state(ui_screen="DIALOGUE", dialogue="OAK: Hello there!")
    d1.field_locked = True
    d2 = make_state(ui_screen="OVERWORLD", dialogue="")
    d2.field_locked = False

    # _observe(d1), settle(d1, d1, d1), tap A -> d1, wait_until: d1, d1, d1, d1, d2 (advances after 4 frames)
    seq = [d1] * 9 + [d2]
    driver = ScriptedDriver(seq)
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD)

    res = eng.tick()
    assert res.status == "done"
    assert res.stalled is False
    assert "B" not in driver.taps
    assert driver.taps == ["A"]


def test_locked_non_choice_dialogue_permanent_non_advance_stalls_bounded():
    """Test 3b: Permanent non-advance ends in status stalled after bounded attempts, no B, no infinite loop."""
    stuck = make_state(ui_screen="DIALOGUE", dialogue="OAK: Welcome to the world of POKEMON!")
    stuck.field_locked = True
    driver = ScriptedDriver([stuck])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    results = [eng.tick() for _ in range(15)]
    stalled_ticks = [r for r in results if r.status == "stalled"]
    assert stalled_ticks, f"Expected stalled status, got {[r.status for r in results]}"
    assert stalled_ticks[0].stalled is True
    assert "B" not in driver.taps, f"Non-choice narration must never press B, got {driver.taps}"
    assert driver.taps.count("A") == 6


def test_choice_prompt_still_takes_b_cancel_path():
    """Test 4: Choice prompt still escalates via B cancel path when A does not advance it."""
    choice = make_state(ui_screen="DIALOGUE", dialogue="Would you like to save the game? YES / NO")
    choice.field_locked = True
    driver = ScriptedDriver([choice])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    results = [eng.tick() for _ in range(5)]
    assert "B" in driver.taps, f"Expected B cancel on choice prompt, got {driver.taps}"
    assert any(r.action_key == "screen_b:DIALOGUE" for r in results)
    assert any(r.status == "stalled" for r in results)


def test_loop_guard_still_stops_repeating_action_on_stable_screen(monkeypatch):
    """Test 5: LoopGuard still stops a genuinely repeating action on a stable overworld screen."""
    state = make_state(map_name="Route3", x=10, y=9, party=[make_mon(level=5)])
    driver = ScriptedDriver([state])

    class StuckSkill:
        name = "stuck"
        max_steps_budget = 50

        def step(self, ctx):
            from src.v10.skills import SkillOutcome
            return SkillOutcome("running", "stuck", "stuck:repeat", progress=False, state=state)

    import src.v10.runner as runner_mod
    monkeypatch.setattr(runner_mod, "build_skill", lambda *a, **k: StuckSkill())

    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)
    results = [eng.tick() for _ in range(120)]
    assert any("loop guard stopped task" in r.detail for r in results)
    assert results[-1].status in ("stalled", "idle")
