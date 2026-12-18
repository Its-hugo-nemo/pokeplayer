"""V10 deterministic battle policy (no LLM in routine battles).

Takes the fair-play advisory produced by ``FairPlayBattleAdvisor`` and returns
one executable action dict for ``ActionExecutorV3.execute``.  Gym leaders and
the Elite Four use the same policy; an LLM specialist can be layered on top
later only for low-confidence turns.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..contracts import GameStateV2
from .ledger import is_shiny

HEAL_ITEM_NAMES = ("Potion", "Super Potion", "Hyper Potion", "Full Restore", "Fresh Water", "Soda Pop", "Lemonade")


def _band_mid(text: Any) -> float:
    try:
        s = str(text).replace("%", "").strip()
        lo, _, hi = s.partition("-")
        if hi:
            return (float(lo) + float(hi)) / 2.0
        return float(lo)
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


def _bench_candidates(state: GameStateV2) -> List[Any]:
    active = _active_slot(state)
    forced = _active_fainted(state)
    return [p for p in state.party
            if p.hp > 0 and not getattr(p, "is_egg", False) and (forced or p.slot != active)]


def _heal_item(state: GameStateV2) -> Optional[int]:
    # Choose the least wasteful available healing item for a top-up.
    order = {name: i for i, name in enumerate(HEAL_ITEM_NAMES)}
    cands = []
    for it in state.bag.items:
        if it.qty <= 0:
            continue
        for name in HEAL_ITEM_NAMES:
            if name.lower() in it.name.lower():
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


def _best_bench_switch(state: GameStateV2, advisory: Dict[str, Any]) -> Optional[Any]:
    bench = {p.slot: p for p in _bench_candidates(state)}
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
) -> Tuple[Dict[str, Any], str]:
    """Return (executor action, reason).  Deterministic for identical inputs."""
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
        if forced:
            tgt = _best_bench_switch(state, adv)
            if tgt is not None:
                return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"forced switch -> {tgt.species}"
            return {"tool": "battle_continue"}, "forced switch with no healthy bench"
        return {"tool": "cancel_switch"}, "cancel optional party menu"
    if forced:
        tgt = _best_bench_switch(state, adv)
        if tgt is not None and screen in ("BATTLE_ACTION", "BATTLE_MOVE", "BATTLE_TARGET", "FORCED_SWITCH"):
            return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"forced switch -> {tgt.species}"
        return {"tool": "battle_continue"}, "fainted active: advancing battle text"

    enemy = b.visible_enemies[0] if b.visible_enemies else None
    wild = b.battle_type == "WILD" or b.battle_type == "SAFARI"
    own_slot = active.slot

    # 1. Catch decision: explicit catch intent, shiny seen, or recruit policy target.
    if wild and enemy is not None and (intent == "catch" or enemy_shiny):
        ball = _ball_id(state)
        if ball is not None:
            if intent == "catch" or enemy_shiny or enemy.hp_pct <= 35:
                return {"tool": "battle_catch", "ball_item_id": ball}, "throw ball at catch target"
            chip = [m for m in _move_entries(adv) if m.get("safe_catch_chip")]
            if not chip and _best_damaging(adv) is not None:
                # Nothing safe to chip with: throwing now beats a KO.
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
        tgt = _best_bench_switch(state, adv)
        if tgt is not None and _has_damaging_move(tgt):
            return {"tool": "battle_switch", "slot": int(tgt.slot)}, f"no damaging PP: switch to {tgt.species}"
        for m in _move_entries(adv):
            return {"tool": "battle_move", "slot": int(m["slot"])}, "no damaging move: use status move"
        return {"tool": "battle_struggle"}, "no usable moves: struggle"

    # 5. Bad matchup: switch once if a bench mon is clearly better and safe.
    if switch_count < 1 and not wild and best is not None:
        active_eff = _eff_value(best.get("eff", "1x"))
        dmg = _band_mid(best.get("dmg_pct_band", ""))
        if active_eff <= 0.5 or dmg <= 5.0:
            tgt = _best_bench_switch(state, adv)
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
