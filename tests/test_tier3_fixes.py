"""Tier-3 fixes: loopguard flags, policy heal ranking, memory ids, ledger alignment."""
from __future__ import annotations

from src.contracts import BagPocketItem
from src.v10.battle_policy import _heal_item
from src.v10.ledger import ProgressLedger
from src.v10.loopguard import LoopGuard
from src.v10.memory import ModelMemory
from src.v10.skills import BattleSkill, SkillContext
from src.v10.world import World
from tests.v10_fixtures import FakeWorldDriver, make_mon, make_state

WORLD = World.load()


def test_reset_for_new_task_keeps_no_progress_budget():
    g = LoopGuard(max_no_progress_steps=5)
    g.note_step_without_progress()
    g.note_step_without_progress()
    g.reset_for_new_task()
    assert g.no_progress_steps == 2


def test_task_retry_allowed_clears_row_when_fingerprint_changes_from_empty():
    g = LoopGuard(max_task_retries=1)
    g.begin_step()
    g.record_task_failure("t", "blocked", "route", "")
    g.record_task_failure("t", "blocked", "route", "")
    assert not g.task_retry_allowed("t", "")
    assert g.task_retry_allowed("t", "fp-new")  # empty fp -> non-empty = changed condition


def test_heal_item_ranks_potion_above_super_potion():
    st = make_state()
    st.bag.items = [
        BagPocketItem(item_id=10, name="Super Potion", qty=1),
        BagPocketItem(item_id=11, name="Potion", qty=1),
        BagPocketItem(item_id=12, name="Max Potion", qty=1),
    ]
    assert _heal_item(st) == 11


def test_lessons_remove_reports_only_existing_ids():
    mem = ModelMemory()
    mem.lessons = [{"id": 1, "text": "kept", "expires_step": 10 ** 9},
                   {"id": 2, "text": "gone", "expires_step": 10 ** 9}]
    applied, _ = mem.apply_patch({"lessons_remove": [99, 2]}, ledger=ProgressLedger(), world=WORLD, step=1)
    assert applied["lessons_remove"] == [2]
    assert [l["id"] for l in mem.lessons] == [1]


def test_party_species_and_levels_stay_aligned_with_eggs():
    egg = make_mon(slot=1, species_id=172, species="Pichu", level=5)
    egg.is_egg = True
    real = make_mon(slot=2, species_id=8, species="Wartortle", level=24)
    st = make_state(party=[egg, real])
    led = ProgressLedger.from_state(st, WORLD, extra={})
    assert led.party_species == [8] and led.party_levels == [24]
    assert list(zip(led.party_species, led.party_levels)) == [(8, 24)]


def test_battle_continue_dry_press_is_not_progress():
    st = make_state(ui_screen="BATTLE_TEXT", dialogue="same text")
    class _Drv:
        def __init__(self):
            self.decoder = self
        def read_state(self):
            return st
        def tap_button(self, btn, **k):
            st.frame += 10
            return True, st
    drv = _Drv()
    ctx = SkillContext(drv, WORLD)
    ctx.state = st
    ok, _ = BattleSkill()._execute(ctx, st, {"tool": "battle_continue"})
    assert ok is False
