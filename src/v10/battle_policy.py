"""V10 deterministic battle policy (no LLM in routine battles).

Takes the fair-play advisory produced by ``FairPlayBattleAdvisor`` and returns
one executable action dict for ``ActionExecutorV3.execute``.  Gym leaders and
the Elite Four use the same policy; an LLM specialist can be layered on top
later only for low-confidence turns.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from ..contracts import GameStateV2
from .ledger import is_shiny

HEAL_ITEM_NAMES = ("Potion", "Super Potion", "Hyper Potion", "Max Potion", "Full Restore",
                   "Fresh Water", "Soda Pop", "Lemonade")

# Throw a ball only at or below this enemy HP percent.  Above it the policy
# chips first: a Gen 3 Poke Ball at full HP is a near-guaranteed waste.
CATCH_HP_THRESHOLD_PCT = 35.0


def _band_mid(text: Any) -> float:
    try:
        s = str(text).replace("%", "").strip()
        lo, _, hi = s.partition("-")
        if hi:
            return (float(lo) + float(hi)) / 2.0
        return float(lo)
    except Exception:
        return 0.0


def _band_max(text: Any) -> float:
    try:
        s = str(text).replace("%", "").strip()
        lo, _, hi = s.partition("-")
        return float(hi) if hi else float(lo)
    except Exception:
        return 0.0


def _eff_value(text: Any) -> float:
    try:
        return float(str(text).lower().rstrip("x"))
    except Exception:
        return 1.0


def _active_slot(state: GameStateV2) -> int:
    if state.battle and state.battle.active_own_slots:
        return int(state.battle.active_own_slots[0])
    return 1


def _active_mon(state: GameStateV2):
    slot = _active_slot(state)
    if 1 <= slot <= len(state.party):
        return state.party[slot - 1]
    return state.party[0] if state.party else None


def _active_fainted(state: GameStateV2) -> bool:
    """True when the deployed mon has 0 HP.

    Prefer the battler struct (gBattleMons[0]) HP: right after a faint the game
    reorders gPlayerParty before gBattlerPartyIndexes is updated, so a party
    lookup alone can point at a healthy bench mon and misread a forced-switch
    menu as an optional one.
    """
    b = state.battle
    if b is not None and getattr(b, "own_battlers", None):
        try:
            return int(b.own_battlers[0].hp) <= 0
        except Exception:
            pass
    active = _active_mon(state)
    return active is None or int(getattr(active, "hp", 0) or 0) <= 0


def _forced_switch_menu(state: GameStateV2) -> bool:
    """The game's own forced-vs-optional truth for an open party menu.

    FRLG opens the party menu for a faint/Baton Pass replacement with
    PARTY_ACTION_SEND_OUT (1); the player-initiated switch uses CHOOSE_MON (0).
    That byte is authoritative: B is ignored on SEND_OUT and cancels on
    CHOOSE_MON (pret/pokefirered src/party_menu.c HandleChooseMonCancel).
    """
    try:
        return int(getattr(state, "party_menu_action", 0) or 0) == 1
    except Exception:
        return False


def _bench_candidates(state: GameStateV2, excluded_slots: Optional[Set[int]] = None) -> List[Any]:
    active = _active_slot(state)
    forced = _active_fainted(state) or (state.ui_screen == "PARTY_MENU" and _forced_switch_menu(state))
    ex = excluded_slots or set()
    return [p for p in state.party
            if p.hp > 0 and not getattr(p, "is_egg", False)
            and int(p.slot) not in ex and (forced or p.slot != active)]


def _heal_item(state: GameStateV2) -> Optional[int]:
    # Choose the least wasteful available healing item for a top-up.
    order = {name: i for i, name in enumerate(HEAL_ITEM_NAMES)}
    cands = []
    for it in state.bag.items:
        if it.qty <= 0:
            continue
        for name in HEAL_ITEM_NAMES:
            # Exact name match: substring matching collapsed every * Potion to
            # rank 0 ("Potion" inside "Super/Hyper/Max Potion").
            if name.lower() == it.name.lower():
                cands.append((order.get(name, 99), int(it.item_id)))
                break
    if not cands:
        return None
    cands.sort()
    return cands[0][1]


def _ball_id(state: GameStateV2) -> Optional[int]:
    # Prefer Poke Ball, then Great Ball, then Ultra Ball, then anything in the pocket.
    balls = [b for b in state.bag.poke_balls if b.qty > 0]
    if not balls:
        return None
    for name in ("Poke Ball", "Great Ball", "Ultra Ball"):
        for b in balls:
            if b.name.lower() == name.lower():
                return int(b.item_id)
    return int(balls[0].item_id)


def _move_entries(advisory: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for m in advisory.get("active_moves") or []:
        note = str(m.get("note", ""))
        if note in ("NO_PP", "DISABLED", "IMMUNE(0x)", "unknown"):
            continue
        try:
            if int(str(m.get("pp", "1/1")).split("/")[0]) <= 0:
                continue
        except Exception:
            pass
        out.append(m)
    return out


def _best_damaging(advisory: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    best = None
    best_score = -1.0
    for m in _move_entries(advisory):
        if str(m.get("category", "")) == "status":
            continue
        dmg = _band_mid(m.get("dmg_pct_band", ""))
        acc = float(m.get("acc", 100) or 100) / 100.0
        score = dmg * max(0.05, acc)
        if m.get("ko") == "CERTAIN_OHKO":
            score += 1000.0
        elif m.get("ko") == "POSSIBLE_OHKO":
            score += 100.0
        if score > best_score:
            best_score = score
            best = m
    return best


def _best_bench_switch(state: GameStateV2, advisory: Dict[str, Any],
                       excluded_slots: Optional[Set[int]] = None) -> Optional[Any]:
    bench = {p.slot: p for p in _bench_candidates(state, excluded_slots)}
    if not bench:
        return None
    scores: Dict[int, float] = {s: 0.0 for s in bench}
    for bm in advisory.get("bench_matchups") or []:
        try:
            slot = int(bm.get("slot"))
        except Exception:
            continue
        if slot not in scores:
            continue
        best_move = str(bm.get("best_move", ""))
        dmg = 0.0
        if "~" in best_move:
            dmg = _band_mid(best_move.split("~", 1)[1].rstrip(")"))
        safe = 1.0 if bm.get("switch_safety") == "SAFE_PIVOT" else 0.0
        scores[slot] = dmg + safe * 15.0
    if all(v == 0.0 for v in scores.values()):
        # No advisory bench data: prefer the highest level healthy mon.
        return max(bench.values(), key=lambda p: (p.level, p.hp_pct, -p.slot))
    return bench[max(scores, key=lambda s: (scores[s], bench[s].level, bench[s].hp))]


def _has_damaging_move(mon: Any) -> bool:
    for idx, mid in enumerate(getattr(mon, "move_ids", []) or []):
        if int(mid or 0) <= 0:
            continue
        if idx < len(getattr(mon, "pp", []) or []) and int(mon.pp[idx] or 0) > 0:
            # Status moves are filtered by the advisory; without an advisory be conservative.
            return True
    return False


def choose_battle_action(
    state: GameStateV2,
    advisory: Optional[Dict[str, Any]] = None,
    *,
    intent: str = "fight",  # fight | catch | flee
    catch_species_id: Optional[int] = None,
    switch_count: int = 0,
    heal_item_blocked: bool = False,
    allow_run: bool = True,
    enemy_shiny: bool = False,
    excluded_slots: Optional[Set[int]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Return (executor action, reason).  Deterministic for identical inputs.

    ``excluded_slots`` holds party slots already rejected by the game (they may
    stay rejected for the rest of the battle: a slot rejected as "already in
    battle" during a stale swap can otherwise be chosen again forever).
    """
    if not state.in_battle or state.battle is None:
        return {"tool": "wait"}, "not in battle"
    adv = advisory or {}
    b = state.battle
    screen = state.ui_screen

    if screen == "BATTLE_TEXT":
        return {"tool": "battle_continue"}, "advance battle text"

    active = _active_mon(state)
    # Forced switch: active party mon is fainted (battler struct is the truth).
    forced = _active_fainted(state)
    if screen == "PARTY_MENU":
        # gPartyMenu.action == SEND_OUT is the game's own forced-switch signal; it
        # beats any stale HP/slot decode (B is ignored on that menu).
        if forced or _forced_switch_menu(state):
            tgt = _best_bench_switch(state, adv, excluded_slots)
            if tgt is not None:
                return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"forced switch -> {tgt.species}"
            return {"tool": "battle_continue"}, "forced switch with no healthy bench"
        return {"tool": "cancel_switch"}, "cancel optional party menu"
    if forced:
        tgt = _best_bench_switch(state, adv, excluded_slots)
        if tgt is not None and screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "FORCED_SWITCH"):
            return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"forced switch -> {tgt.species}"
        return {"tool": "battle_continue"}, "fainted active: advancing battle text"

    enemy = b.visible_enemies[0] if b.visible_enemies else None
    wild = b.battle_type == "WILD" or b.battle_type == "SAFARI"
    own_slot = active.slot

    # 1. Catch decision: explicit catch intent, shiny seen, or recruit policy target.
    #    Unless the target is shiny, chip it into the catch window first: throwing
    #    at full/near-full HP burns balls for a much lower catch rate.
    if wild and enemy is not None and (intent == "catch" or enemy_shiny):
        ball = _ball_id(state)
        if ball is not None:
            enemy_hp = float(getattr(enemy, "hp_pct", 100) or 100)
            if enemy_shiny or enemy_hp <= CATCH_HP_THRESHOLD_PCT:
                return {"tool": "battle_catch", "ball_item_id": ball}, "throw ball at catch target"
            # Prefer the advisor's safe chip moves; fall back to any damaging
            # move whose worst-case band cannot KO the target.
            chip = [m for m in _move_entries(adv) if m.get("safe_catch_chip")]
            if not chip:
                chip = [m for m in _move_entries(adv)
                        if str(m.get("category", "")) != "status"
                        and m.get("ko") not in ("CERTAIN_OHKO", "POSSIBLE_OHKO")
                        and 0.0 < _band_max(m.get("dmg_pct_band", "")) < enemy_hp]
            if chip:
                best_chip = max(
                    chip,
                    key=lambda m: _band_mid(m.get("dmg_pct_band", ""))
                    * max(0.05, float(m.get("acc", 100) or 100) / 100.0),
                )
                return {"tool": "battle_move", "slot": int(best_chip["slot"])}, \
                    f"chip {best_chip.get('move', 'move')} to catch window (enemy {enemy_hp:g}%)"
            # Nothing that can chip without a KO: throwing now beats a KO.
            # With no advisory at all (advisor raised / rom_ref missing) we cannot
            # tell a safe chip from a KO: fall through to the move chooser rather
            # than throwing at full HP (or Struggling).
            if adv:
                return {"tool": "battle_catch", "ball_item_id": ball}, "no safe chip: throw ball now"

    # 2. Flee from wild battles when the task says flee.
    if wild and intent == "flee" and allow_run:
        return {"tool": "battle_run"}, "flee wild battle"

    # 3. Low HP potion.
    hp_pct = int(getattr(active, "hp_pct", 0))
    if hp_pct <= 35 and not heal_item_blocked:
        iid = _heal_item(state)
        if iid is not None:
            return {"tool": "battle_use_item", "item_id": iid, "target_slot": int(own_slot)}, \
                f"{active.species} at {hp_pct}%: use healing item {iid}"

    # 4. Pick a damaging move.
    best = _best_damaging(adv)
    if best is None:
        # No usable damaging move in advisory (status-only or all out of PP).
        tgt = _best_bench_switch(state, adv, excluded_slots)
        if tgt is not None and _has_damaging_move(tgt):
            return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"no damaging PP: switch to {tgt.species}"
        for m in _move_entries(adv):
            return {"tool": "battle_move", "slot": int(m["slot"])}, "no damaging move: use status move"
        if not adv:
            # Advisor unavailable: choose the first move slot that still has PP
            # instead of Struggling.
            for idx, mid in enumerate(getattr(active, "move_ids", []) or []):
                pps = getattr(active, "pp", []) or []
                if int(mid or 0) > 0 and idx < len(pps) and int(pps[idx] or 0) > 0:
                    return {"tool": "battle_move", "slot": idx + 1}, "advisor unavailable: move with PP"
        return {"tool": "battle_struggle"}, "no usable moves: struggle"

    # 5. Bad matchup: switch once if a bench mon is clearly better and safe.
    if switch_count < 1 and not wild and best is not None:
        active_eff = _eff_value(best.get("eff", "1x"))
        dmg = _band_mid(best.get("dmg_pct_band", ""))
        if active_eff <= 0.5 or dmg <= 5.0:
            tgt = _best_bench_switch(state, adv, excluded_slots)
            if tgt is not None and _has_damaging_move(tgt):
                # Only switch if the bench is actually stronger per advisory.
                for bm in adv.get("bench_matchups") or []:
                    if int(bm.get("slot", -1)) == int(tgt.slot):
                        bd = _band_mid(str(bm.get("best_move", "")).split("~", 1)[-1].rstrip(")")) if "~" in str(bm.get("best_move", "")) else 0.0
                        if bd > dmg * 1.5:
                            return {"tool": "battle_switch", "slot": int(tgt.slot)}, \
                                f"bad matchup ({active_eff:g}x, ~{dmg:.0f}%): switch to {tgt.species}"
    return {"tool": "battle_move", "slot": int(best["slot"])}, \
        f"use {best.get('move', 'move')} (slot {best['slot']}, {best.get('ko', best.get('dmg_pct_band', ''))})"
