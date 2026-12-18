"""Tests for V10 screen-settle and locked overworld dialogue stall fixes."""
from __future__ import annotations

from typing import Callable, List, Optional

from src.contracts import GameStateV2
from src.menu_fsms import MenuResult
from src.v10.runner import EngineV10
from src.v10.world import World
from tests.v10_fixtures import make_battle_state, make_mon, make_state

WORLD = World.load()


class _DriverConfig:
    """Minimal V3Config surface read by skills (held-direction warp retry)."""
    walk_hold_frames = 12
    walk_release_frames = 4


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
        self.config = _DriverConfig()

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
    """LoopGuard + _unstick_battle bounds escapes on stuck BATTLE_ACTION and stalls after 4 escapes."""
    stuck = make_battle_state(ui_screen="BATTLE_ACTION")
    driver = ScriptedDriver([stuck])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=1)
    eng.ctx._fsms["battle"] = _FakeBattleFSM(driver)

    results = [eng.tick() for _ in range(7)]
    # Tick 1: normal battle_move. Ticks 2..5: 4 unstick escapes. Tick 6: stalled.
    assert any(r.action_key == "battle:unstick:1" for r in results)
    assert any(r.status == "stalled" and r.stalled for r in results)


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
    """Test 3b: Permanent non-advance emits stalled once at bound (8) then re-arms, never pressing B."""
    stuck = make_state(ui_screen="DIALOGUE", dialogue="OAK: Welcome to the world of POKEMON!")
    stuck.field_locked = True
    driver = ScriptedDriver([stuck])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    eng._watchdog_cooldown_until = 10 ** 9  # park global watchdog: this test covers the text-box bound
    results = [eng.tick() for _ in range(15)]
    stalled_ticks = [r for r in results if r.status == "stalled"]
    assert len(stalled_ticks) == 1, f"Expected single stalled tick at bound=8, got {[r.status for r in results]}"
    assert results[7].status == "stalled" and results[7].stalled is True
    assert results[8].status == "running" and results[8].stalled is False
    assert "B" not in driver.taps, f"Non-choice narration must never press B, got {driver.taps}"
    assert driver.taps.count("A") == 15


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


def test_overworld_speech_same_text_for_7_presses_then_starts_battle():
    """Bug A: Locked non-choice OVERWORLD speech with identical dialogue for 6+ A presses advances into battle."""
    speech = make_state(
        map_name="Route3", x=17, y=5,
        ui_screen="OVERWORLD",
        dialogue="Hi! I like shorts! They're delightfully comfy and easy to wear!",
    )
    speech.field_locked = True
    battle_start = make_battle_state(ui_screen="BATTLE_TEXT")
    battle_start.dialogue = "YOUNGSTER BEN would like to battle!"

    # Stay on `speech` for the first 6 A taps (and their 75-frame settles),
    # then transition to `battle_start` on the 7th A tap.
    tap_count = 0

    class _SpeechDriver(ScriptedDriver):
        def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
            nonlocal tap_count
            tap_count += 1
            if tap_count >= 7:
                self._states = [battle_start]
                self._idx = 0
            return super().tap_button(button, predicate=predicate, max_frames=max_frames, **_k)

    driver = _SpeechDriver([speech])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    eng._watchdog_cooldown_until = 10 ** 9  # park global watchdog: this test covers the text-box bound
    results = [eng.tick() for _ in range(7)]
    assert all(r.status != "stalled" for r in results), f"Must not latch stalled: {[r.status for r in results]}"
    assert driver.taps == ["A"] * 7
    assert "B" not in driver.taps
    assert results[-1].status == "done"
    assert "BATTLE_TEXT" in results[-1].detail
    assert driver._current_state().in_battle is True


def test_battle_text_identical_across_6_presses_then_changes_without_escape_latch():
    """Bug B: BATTLE_TEXT with identical typewriter text across 5+ A presses advances without loop-escape latch."""
    bt1 = make_battle_state(ui_screen="BATTLE_TEXT")
    bt1.dialogue = "YOUNGSTER BEN would like to battle!"
    bt2 = make_battle_state(ui_screen="BATTLE_TEXT")
    bt2.dialogue = "Go! WARTORTLE!"

    tap_count = 0

    class _BattleTextDriver(ScriptedDriver):
        def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
            nonlocal tap_count
            tap_count += 1
            if tap_count >= 6:
                self._states = [bt2]
                self._idx = 0
            return super().tap_button(button, predicate=predicate, max_frames=max_frames, **_k)

    driver = _BattleTextDriver([bt1])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)
    eng._battle_escape_count = 3  # Pre-seed to verify dialogue change resets it too.

    results = [eng.tick() for _ in range(6)]
    assert all(r.status != "stalled" for r in results), f"Must not stall on 6 A presses: {[r.status for r in results]}"
    assert driver.taps == ["A"] * 6
    assert not any(o.get("event") == "battle_loop_escape" for o in eng.recent_outcomes)
    assert eng._battle_escape_count == 0
    assert eng._battle_text_no_change_presses == 0


def test_textbox_dry_press_bound_rearms_after_stalled_tick():
    """After hitting MAX_TEXTBOX_DRY_A (8), the next tick still sends A (re-arm) on both overworld and BATTLE_TEXT."""
    # 1. Battle BATTLE_TEXT re-arm
    stuck_bt = make_battle_state(ui_screen="BATTLE_TEXT")
    stuck_bt.dialogue = "Stuck battle text"
    bt_driver = ScriptedDriver([stuck_bt])
    bt_eng = EngineV10(bus=None, decoder=bt_driver.decoder, driver=bt_driver, world=WORLD, max_same_action=2)

    bt_eng._watchdog_cooldown_until = 10 ** 9
    bt_results = [bt_eng.tick() for _ in range(10)]
    assert bt_results[7].status == "stalled" and bt_results[7].stalled is True
    assert bt_results[8].status == "running" and bt_results[8].stalled is False
    assert bt_driver.taps == ["A"] * 10

    # 2. Overworld locked non-choice re-arm
    stuck_ow = make_state(map_name="Route3", x=17, y=5, ui_screen="OVERWORLD", dialogue="Hi! I like shorts!")
    stuck_ow.field_locked = True
    ow_driver = ScriptedDriver([stuck_ow])
    ow_eng = EngineV10(bus=None, decoder=ow_driver.decoder, driver=ow_driver, world=WORLD, max_same_action=2)

    ow_eng._watchdog_cooldown_until = 10 ** 9
    ow_results = [ow_eng.tick() for _ in range(10)]
    assert ow_results[7].status == "stalled" and ow_results[7].stalled is True
    assert ow_results[8].status == "running" and ow_results[8].stalled is False
    assert ow_driver.taps == ["A"] * 10


def test_battle_escape_count_resets_when_screen_or_state_fp_changes():
    """_battle_escape_count resets when (ui_screen, dialogue) or state_fp changes, not only on battle end."""
    b_act = make_battle_state(ui_screen="BATTLE_ACTION")
    b_move = make_battle_state(ui_screen="BATTLE_MOVE")
    driver = ScriptedDriver([b_act, b_move])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)
    eng.ctx._fsms["battle"] = _FakeBattleFSM(driver)

    eng.tick()
    eng._battle_escape_count = 4
    # Next tick observes b_move (different screen/state_fp), which must reset _battle_escape_count.
    eng.tick()
    assert eng._battle_escape_count == 0


def test_rhetorical_question_in_npc_speech_is_not_choice_and_advances_with_a():
    """Rhetorical '?' in Route3 trainer speech is not a choice prompt and advances with A."""
    speech = make_state(
        map_name="Route3", x=25, y=5,
        ui_screen="OVERWORLD",
        dialogue="Are you a TRAINER? Let's get with it right away!",
    )
    speech.field_locked = True
    battle_start = make_battle_state(ui_screen="BATTLE_TEXT")
    battle_start.dialogue = "LASS JANICE would like to battle!"

    assert EngineV10._dialogue_is_choice(speech.dialogue) is False

    tap_count = 0

    class _SpeechDriver(ScriptedDriver):
        def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
            nonlocal tap_count
            tap_count += 1
            if tap_count >= 2:
                self._states = [battle_start]
                self._idx = 0
            return super().tap_button(button, predicate=predicate, max_frames=max_frames, **_k)

    driver = _SpeechDriver([speech])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    r1 = eng.tick()
    r2 = eng.tick()
    assert r1.status == "running"
    assert r2.status == "done"
    assert driver.taps == ["A", "A"]
    assert "B" not in driver.taps


def test_dialogue_is_choice_classifier_boundaries():
    """_dialogue_is_choice rejects bare '?' and rhetorical words, accepts genuine menus/prompts."""
    assert EngineV10._dialogue_is_choice("Are you a TRAINER? Let's get with it right away!") is False
    assert EngineV10._dialogue_is_choice("Are you a TRAINER?") is False
    assert EngineV10._dialogue_is_choice("What will MANKEY do?") is False
    assert EngineV10._dialogue_is_choice("No! Don't go in the tall grass!") is False
    assert EngineV10._dialogue_is_choice("Would you like to save the game? YES / NO") is True
    assert EngineV10._dialogue_is_choice("Do you want to give a nickname to MANKEY?") is True
    assert EngineV10._dialogue_is_choice("Forget a move to learn KARATE CHOP?") is True
    assert EngineV10._dialogue_is_choice("LASS is about to use PIDGEY. Will you switch POKeMON?") is True


def test_choice_path_stall_rearms_and_attempts_a_probe():
    """Repeated choice-path stall emits stalled once, resets _stall_alerts, and probes A on next tick."""
    choice = make_state(ui_screen="DIALOGUE", dialogue="Would you like to save the game? YES / NO")
    choice.field_locked = True
    driver = ScriptedDriver([choice])
    eng = EngineV10(bus=None, decoder=driver.decoder, driver=driver, world=WORLD, max_same_action=2)

    # max_same_action=2:
    # tick 0..1: choice normal A presses; tick 2: stall_alert=1 (B); tick 3: stall_alert=2 (wait);
    # tick 4: stall_alert=3 -> stalled once & reset; tick 5: bounded A-probe; tick 6: re-armed B.
    results = [eng.tick() for _ in range(7)]
    stalled_indices = [i for i, r in enumerate(results) if r.status == "stalled"]
    assert stalled_indices == [4], f"Expected single stalled tick at index 4, got {[r.status for r in results]}"
    assert eng._stall_alerts == 1  # re-armed on tick 6
    assert results[5].status == "running" and results[5].stalled is False
    assert driver.taps == ["A", "A", "B", "A", "B"]


def test_battle_use_item_failure_blocks_heal_and_falls_back_to_move(monkeypatch):
    """When battle_use_item fails (e.g. Failed to open battle bag), BattleSkill blocks healing and uses a move."""
    from src.battle_advisor import FairPlayBattleAdvisor
    from src.v10.skills import BattleSkill, SkillContext

    monkeypatch.setattr(
        FairPlayBattleAdvisor,
        "build_advisory",
        lambda self, st: {
            "active_moves": [{"slot": 1, "name": "Karate Chop", "pp": "25/25", "dmg_pct_band": "40-50%", "eff": "1x", "category": "physical"}]
        },
    )

    st = make_battle_state(
        species_id=56,  # Mankey
        hp=10, max_hp=48,  # ~21% HP -> policy tries battle_use_item first
        bag_items=[(13, "Potion", 2)],
        battle_type="TRAINER",
    )
    driver = ScriptedDriver([st])
    bf = _FakeBattleFSM(driver)
    bf.ensure_action_menu = lambda: MenuResult(True, "OK", "action menu", st)

    class _FailBagFSM:
        def __init__(self) -> None:
            self.calls = 0

        def use_item(self, pocket: str, item_id: int, target_slot: int = 1) -> MenuResult:
            self.calls += 1
            raise RuntimeError("Failed to open battle bag")

    bag_fsm = _FailBagFSM()
    ctx = SkillContext(driver=driver, world=WORLD, rom_ref=object(), guard=None)
    ctx.state = st
    ctx._fsms["battle"] = bf
    ctx._fsms["bag"] = bag_fsm

    skill = BattleSkill()
    o1 = skill.step(ctx)
    assert o1.action_key.startswith("battle:battle_use_item:")
    assert o1.progress is False
    assert skill.heal_fail == 1
    assert bag_fsm.calls == 1

    o2 = skill.step(ctx)
    assert o2.action_key.startswith("battle:battle_move:")
    assert o2.progress is True
    assert bf.actions and bf.actions[0].startswith("move:")
    assert bag_fsm.calls == 1
