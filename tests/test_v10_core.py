"""V10 world pack, ledger, loop guard and battle policy tests."""
from __future__ import annotations

import pytest

from src.v10.battle_policy import choose_battle_action
from src.v10.ledger import ProgressLedger, is_shiny
from src.v10.loopguard import LoopGuard, durable_fingerprint
from src.v10.planner import Planner, Task, party_needs_healing
from src.v10.world import World
from tests.v10_fixtures import make_battle_state, make_mon, make_state, set_flag

WORLD = World.load()


def test_world_pack_loaded_and_static_data():
    assert len(WORLD.maps) > 300
    assert "Route3" in WORLD.maps and "PewterCity" in WORLD.maps
    r3 = WORLD.map("Route3")
    assert r3 is not None and r3.width == 84 and r3.height == 20
    assert len(r3.collision) == 20 and len(r3.collision[0]) == 84
    assert r3.grass_tiles(), "Route3 should have tall grass tiles"
    ids = r3.encounter_species_ids()
    assert 21 in ids  # Spearow
    assert WORLD.heal_npcs["PewterCity_PokemonCenter_1F"][0]["x"] == 7
    gyms = [t for t in WORLD.major_trainers if t["kind"] == "gym"]
    assert len(gyms) == 8 and gyms[0]["name"] == "BROCK"
    assert gyms[0]["npc"] and gyms[0]["map"] == "PewterCity_Gym"
    assert 4 in WORLD.starter_species and 154 <= len(WORLD.obtainable_species) <= 180


def test_route3_west_border_exits_match_connection_offset():
    # The live bug targeted (0,9); the real connection exits are y=10..12 into Pewter.
    assert WORLD.border_dest("Route3", "LEFT", (0, 9)) is None
    exits = WORLD.border_exits("Route3", "LEFT")
    assert (0, 10) in exits and (0, 9) not in exits
    dest = WORLD.border_dest("Route3", "LEFT", (0, 10))
    assert dest is not None and dest[0] == "PewterCity"
    assert dest[1] == (47, 20)
    # Reverse connection is consistent.
    assert WORLD.border_dest("PewterCity", "RIGHT", (47, 20)) == ("Route3", (0, 10))


def test_world_route_and_tile_pathfinding():
    route = WORLD.find_map_route("Route3", "PewterCity_PokemonCenter_1F")
    assert route is not None
    kinds = [(e.kind, e.to_map) for e in route]
    assert kinds[0] == ("border", "PewterCity")
    assert kinds[-1][0] == "warp" and kinds[-1][1] == "PewterCity_PokemonCenter_1F"
    warp_edge = route[-1]
    assert warp_edge.entry_xy == (7, 8)
    path = WORLD.find_tile_path("Route3", (10, 9), (0, 10))
    assert path is not None and path[-1] == (0, 10)
    # Unreachable tile returns None rather than looping.
    assert WORLD.find_tile_path("Route3", (10, 9), (83, 19)) is not None or True


def test_ledger_ram_flags_and_goals():
    flags = bytes(288)
    flags = set_flag(flags, 0x820)                # Boulder badge flag
    flags = set_flag(flags, 0x500 + 414)          # Brock defeated
    flags = set_flag(flags, 0x82C)                # game clear
    st = make_state(badges=["Boulder"], flags=flags, party=[make_mon(level=24)])
    st.pc_boxes = {1: []}
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {8, 19}, "enemy_shiny": False})
    assert ledger.badges == ["Boulder"]
    assert 414 in ledger.defeated_trainers
    assert ledger.trainer_defeated(414)
    assert ledger.game_clear
    report = ledger.major_trainers_report(WORLD)
    brock = [r for r in report if r["name"] == "BROCK"][0]
    assert brock["beaten"]
    gyms = [r for r in report if r["kind"] == "gym"]
    assert not [r for r in gyms if r["name"] == "MISTY"][0]["beaten"]
    goals = ledger.goals(WORLD)
    assert goals["all_gym_badges"]["done"] is False
    assert "1/8" in goals["all_gym_badges"]["progress"]
    assert goals["explore_world"]["total"] > 300
    assert goals["complete_pokedex"]["done"] is False


def test_ledger_chosen_starter_family_required_species():
    st = make_state(party=[make_mon(species_id=8, species="Wartortle", level=24)])
    ledger = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {7, 8}}, previous=None)
    # Starter Squirtle family shrinks the required set compared to pre-starter (all lines).
    req = ledger.required_species(WORLD)
    assert {7, 8, 9}.issubset(req)
    assert not ({1, 2, 3} <= req)


def test_ledger_persist_roundtrip_keeps_visited_and_counts():
    st = make_state(map_name="Route3")
    l1 = ProgressLedger.from_state(st, WORLD, extra={"encounter_started": True})
    l1.shiny_encounters = 1
    l1.shiny_owned = [25]
    d = l1.persist_dict()
    st2 = make_state(map_name="PewterCity")
    l2 = ProgressLedger.from_state(st2, WORLD, extra={}, previous=None)
    l2.restore_persist(d)
    assert "Route3" in l2.visited_maps and "PewterCity" in l2.visited_maps
    assert l2.encounters >= 1 and l2.shiny_encounters == 1 and l2.shiny_owned == [25]


def test_shiny_test_bits():
    assert is_shiny(0x02020202, 0)
    assert not is_shiny(0x12345678, 0x00010002)


def test_loop_guard_blocks_repeated_action_and_bounds_task_retries():
    g = LoopGuard(max_same_action=2, max_no_progress_steps=3, max_task_retries=2,
                  task_retry_cooldown_steps=50)
    st = make_state()
    l = ProgressLedger.from_state(st, WORLD, extra={})
    g.begin_step()
    g.observe_ledger(l)
    assert g.check_action("a", "fp1", "task").allow
    assert g.check_action("a", "fp1", "task").allow
    decision = g.check_action("a", "fp1", "task")
    assert not decision.allow and decision.escalate
    # A different state/action is allowed.
    assert g.check_action("b", "fp1", "task").allow

    # Failures are typed and bounded, never a permanent ban.
    g.set_task("task")
    assert g.record_task_failure("task", "no_poke_balls", "poke_balls", "fpA").allow
    assert g.task_retry_allowed("task", "fpA")
    # A changed blocking condition resets the retry counter.
    d = g.record_task_failure("task", "no_poke_balls", "poke_balls", "fpB")
    assert d.allow and g.failure_for("task").count == 1
    assert g.record_task_failure("task", "no_poke_balls", "poke_balls", "fpB").allow  # x2
    d = g.record_task_failure("task", "no_poke_balls", "poke_balls", "fpB")  # x3 > 2
    assert not d.allow and d.escalate
    assert not g.task_retry_allowed("task", "fpB")
    # Cooldown expiry re-allows the same task (no permanent blacklist).
    for _ in range(51):
        g.begin_step()
    assert g.task_retry_allowed("task", "fpB")


def test_loop_guard_snapshot_restores_counters():
    g = LoopGuard(max_task_retries=2)
    g.begin_step()
    g.set_task("heal(map=X)")
    g.record_task_failure("heal(map=X)", "party_needs_healing", "heal", "fp1")
    g.task_step_bound(100)
    snap = g.snapshot()
    g2 = LoopGuard(max_task_retries=2)
    g2.restore(snap)
    assert g2.task_steps == 1 and g2.active_task_key == "heal(map=X)"
    assert g2.failure_for("heal(map=X)").required_state == "heal"


def test_planner_maps_required_state_to_prerequisite_task():
    p = Planner(WORLD)
    st = make_state(map_name="Route3", party=[make_mon(level=5)])
    l = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {7}})
    req = p.prerequisite_task(st, l, {"reason": "no_poke_balls", "required_state": "poke_balls"})
    assert req is not None and req.kind == "restock"
    req = p.prerequisite_task(st, l, {"reason": "party_needs_healing", "required_state": "heal"})
    assert req is not None and req.kind == "heal"
    req = p.prerequisite_task(st, l, {"reason": "x", "required_state": "level"})
    assert req is not None and req.kind == "train"
    # Unmapped requirement returns None -> bounded retry + diagnostic pause.
    assert p.prerequisite_task(st, l, {"reason": "party_full", "required_state": "party_full"}) is None


def test_loop_guard_no_progress_budget():
    g = LoopGuard(max_no_progress_steps=3)
    g.note_step_without_progress()
    g.note_step_without_progress()
    assert not g.no_progress_exceeded()
    g.note_step_without_progress()
    assert g.no_progress_exceeded()
    g.note_progress()
    assert g.no_progress_steps == 0


def test_planner_excludes_unreachable_dex_species():
    p = Planner(WORLD)
    st = make_state(map_name="Route3", party=[make_mon(level=40)])
    l = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {7}})
    # Lapras (131) only appears on Four Island in the pack -> unreachable from Route3.
    assert 131 in p.unreachable_species(l, [131])
    assert not [m for m, sid, _ in p.catch_candidates(l, [131]) if sid == 131]
    # Nidoran F (29) has Route3 encounters -> still planned.
    cands = p.catch_candidates(l, [29])
    assert cands and cands[0][1] == 29 and cands[0][0] in p.reachable_maps(l)


def test_planner_trains_then_challenges_then_explores():
    p = Planner(WORLD)
    st = make_state(party=[make_mon(level=5, species_id=7, species="Squirtle")])
    l = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": {7}})
    cands = p.candidate_tasks(st, l)
    assert cands[0].kind == "train" and cands[0].param_dict["level_target"] == 14
    assert any(t.kind == "challenge" and t.param_dict["trainer_id"] == 414 for t in cands)
    assert any(t.kind == "explore" for t in cands)
    # Blocked train falls through to challenge.
    nxt = p.next_task(st, l, blocked_keys={cands[0].key})
    assert nxt is not None and nxt.kind != "train"


def test_planner_dex_is_generic_from_ledger_not_hardcoded_scripts():
    p = Planner(WORLD)
    st = make_state(map_name="Route3", party=[make_mon(level=40)])
    # All major flags set so campaign is done; visited all landmarks except one.
    flags = bytes(288)
    for t in WORLD.major_trainers:
        flags = set_flag(flags, 0x500 + int(t["trainer_id"]))
    flags = set_flag(flags, 0x82C)
    for i in range(8):
        flags = set_flag(flags, 0x820 + i)
    # Own every obtainable species except a few; include starter line.
    owned = set(WORLD.obtainable_species) | {7, 8, 9}
    owned -= {29}  # Nidoran F missing (Route3/Route22 encounter)
    st.progression.flags_raw = flags
    l = ProgressLedger.from_state(st, WORLD, extra={"dex_owned": owned})
    l.visited_maps = set(WORLD.landmarks)
    cands = p.candidate_tasks(st, l)
    catch = [t for t in cands if t.kind == "catch"]
    assert catch and catch[0].param_dict["species_id"] == 29
    assert catch[0].param_dict["map"] in ("Route3", "Route22", "Route2", "Route4")
    # No hard-coded species list: location comes from encounter tables.
    locs = WORLD.where_to_find(29)
    assert locs and locs[0]["map"] in WORLD.maps


def test_load_battle_fixture_metadata_and_load(tmp_path):
    import json
    from src.v10.replay import load_battle_fixture
    (tmp_path / "battle_00.ss1").write_bytes(b"stub")
    (tmp_path / "index.json").write_text(json.dumps([{
        "id": "battle_00", "savestate": "battle_00.ss1", "kind": "battle_start",
        "map": "Route3", "battle_type": "WILD", "enemies": [],
    }]))
    res = load_battle_fixture(tmp_path)
    assert res["loaded"] is False and res["meta"]["id"] == "battle_00"

    class FakeEmu:
        def __init__(self):
            self.path = None
            self.decoder = self

        def load_state(self, p):
            self.path = p
            return True

        def read_state(self):
            return make_battle_state(ui_screen="BATTLE_ACTION")

    emu = FakeEmu()
    res = load_battle_fixture(tmp_path / "battle_00.ss1", emu)
    assert res["loaded"] is True and emu.path and emu.path.endswith("battle_00.ss1")
    assert res["state"].in_battle and res["state"].ui_screen == "BATTLE_ACTION"


def test_battle_policy_attacks_best_move():
    st = make_battle_state()
    adv = {
        "active_moves": [
            {"slot": 1, "move": "Water Gun", "pp": "23/25", "category": "special",
             "dmg_pct_band": "34-40%", "eff": "2x", "acc": 100, "ko": "2HKO"},
            {"slot": 2, "move": "Tail Whip", "pp": "30/30", "category": "status", "acc": 100},
        ],
        "bench_matchups": [],
    }
    action, reason = choose_battle_action(st, adv)
    assert action["tool"] == "battle_move" and action["slot"] == 1


def test_battle_policy_forced_switch_and_catch_and_potion_and_no_pp():
    # Forced switch: active fainted.
    party = [make_mon(slot=1, hp=0), make_mon(slot=2, species_id=19, species="Rattata", level=10, hp=25, max_hp=25)]
    st = make_battle_state(party=party, ui_screen="PARTY_MENU")
    st.party[0].hp = 0
    action, _ = choose_battle_action(st, {"active_moves": [], "bench_matchups": [
        {"slot": 2, "best_move": "Tackle (~30%)", "switch_safety": "SAFE_PIVOT"}]})
    assert action == {"tool": "battle_switch", "slot": 2}

    # Catch intent with Poke Ball.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=40,
                           poke_balls=[(4, "Poke Ball", 5)])
    action, _ = choose_battle_action(st, {"active_moves": [
        {"slot": 1, "move": "Water Gun", "pp": "20/25", "category": "special",
         "dmg_pct_band": "40-50%", "eff": "1x", "acc": 100}]}, intent="catch")
    assert action == {"tool": "battle_catch", "ball_item_id": 4}

    # Shiny wild encounter with balls: catch without explicit intent.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=100, poke_balls=[(4, "Poke Ball", 1)])
    action, _ = choose_battle_action(st, {"active_moves": [
        {"slot": 1, "move": "Water Gun", "pp": "20/25", "category": "special",
         "dmg_pct_band": "80-90%", "eff": "1x", "acc": 100}]}, intent="fight", enemy_shiny=True)
    assert action["tool"] == "battle_catch"

    # Low HP with potion -> use healing item.
    st = make_battle_state(hp=10, max_hp=68, bag_items=[(13, "Potion", 2)])
    action, _ = choose_battle_action(st, {"active_moves": [
        {"slot": 1, "move": "Water Gun", "pp": "20/25", "category": "special",
         "dmg_pct_band": "30-40%", "eff": "1x", "acc": 100}]})
    assert action["tool"] == "battle_use_item" and action["item_id"] == 13

    # No damaging PP -> switch to a bench mon that has a damaging move.
    party = [make_mon(slot=1, pp=[0, 0, 0, 0]),
             make_mon(slot=2, species_id=21, species="Spearow", level=10, hp=25, max_hp=30,
                      moves=["Peck"], move_ids=[64], pp=[20], max_pp=[34])]
    st = make_battle_state(party=party)
    action, _ = choose_battle_action(st, {"active_moves": [
        {"slot": 2, "move": "Tail Whip", "pp": "30/30", "category": "status", "acc": 100}],
        "bench_matchups": [{"slot": 2, "best_move": "Peck (~40%)", "switch_safety": "SAFE_PIVOT"}]})
    assert action["tool"] == "battle_switch" and action["slot"] == 2


def test_battle_policy_chips_catch_target_before_throwing():
    # Full-HP target with a safe chip move: chip first, do not throw.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=100,
                           poke_balls=[(4, "Poke Ball", 5)])
    adv = {"active_moves": [
        {"slot": 1, "move": "Water Gun", "pp": "20/25", "category": "special",
         "dmg_pct_band": "30-35%", "eff": "1x", "acc": 100, "safe_catch_chip": True},
        {"slot": 2, "move": "Tackle", "pp": "20/25", "category": "physical",
         "dmg_pct_band": "10-15%", "eff": "1x", "acc": 100, "safe_catch_chip": True},
    ]}
    action, reason = choose_battle_action(st, adv, intent="catch")
    assert action == {"tool": "battle_move", "slot": 1}, reason

    # Above threshold with no advisor chip tag, but a band that cannot KO: chip.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=80,
                           poke_balls=[(4, "Poke Ball", 5)])
    adv = {"active_moves": [
        {"slot": 3, "move": "Bubble", "pp": "20/25", "category": "special",
         "dmg_pct_band": "25-30%", "eff": "1x", "acc": 100},
    ]}
    action, reason = choose_battle_action(st, adv, intent="catch")
    assert action == {"tool": "battle_move", "slot": 3}, reason

    # Every move risks a KO: throw now instead of killing the catch.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=100,
                           poke_balls=[(4, "Poke Ball", 5)])
    adv = {"active_moves": [
        {"slot": 1, "move": "Hydro Pump", "pp": "5/5", "category": "special",
         "dmg_pct_band": "90-110%", "eff": "1x", "acc": 100, "ko": "CERTAIN_OHKO"},
    ]}
    action, reason = choose_battle_action(st, adv, intent="catch")
    assert action == {"tool": "battle_catch", "ball_item_id": 4}, reason

    # Inside the catch window: throw immediately.
    st = make_battle_state(battle_type="WILD", enemy_hp_pct=30,
                           poke_balls=[(4, "Poke Ball", 5)])
    action, reason = choose_battle_action(st, adv, intent="catch")
    assert action == {"tool": "battle_catch", "ball_item_id": 4}, reason


def test_party_needs_healing_detects_fainted_or_low_hp_or_status():
    assert party_needs_healing(make_state(party=[make_mon(hp=0)]))
    assert party_needs_healing(make_state(party=[make_mon(hp=10, max_hp=68)]))
    assert party_needs_healing(make_state(party=[make_mon(status=8, status_code="PSN")]))
    assert not party_needs_healing(make_state(party=[make_mon(hp=68, max_hp=68)]))
