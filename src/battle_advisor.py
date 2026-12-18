"""Fair-play Gen 3 Battle Advisor (purely informational — NEVER forces or overrides LLM choices).

Computes two-way combat math strictly from player-visible state:
- Own live stats, types, stat stages, abilities, held items, status, screens, weather
- Enemy fair-play stat estimates from species base stats + level + visible stages + observed moves/abilities
- Outbound damage % bands, KO turns, semantic tags for status/setup/recovery moves
- Turn order / speed comparison band
- Incoming threat & safe bench switch-in evaluation
- Exact Gen 3 catch probabilities per available Poke Ball tier & safe chip guidance
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .contracts import ObservedEnemyMon, TrainerIntel
from .ram_decoder import GameStateV2, LiveOwnBattler, OwnPokemon, VisibleEnemyBattler
from .rom_ref import MoveInfo, RomSpeciesRef, SPECIAL_TYPES, SpeciesInfo, TYPE_NAMES

FIXED_DAMAGE_EFFECTS: Dict[int, int] = {
    41: 40,   # Dragon Rage
    87: -1,   # Seismic Toss / Night Shade (= attacker level)
    130: 20,  # SonicBoom
}

MULTI_HIT_AVG: Dict[int, float] = {
    29: 3.0,  # 2-5 hits
    44: 2.0,  # Double Kick / Bonemerang
    77: 2.0,  # Twineedle
    104: 2.5, # Triple Kick
}

# Rich semantic tags for Gen 3 non-damaging & utility move effects (replaces flat "status")
MOVE_EFFECT_SEMANTICS: Dict[int, str] = {
    1: "sleep_inducer",
    2: "poison_chance",
    3: "drain_50pct",
    7: "self_ko_high_dmg",
    10: "setup_atk+1",
    11: "setup_def+1",
    13: "setup_spa+1",
    16: "evasion+1",
    18: "debuff_atk-1",
    19: "debuff_def-1",
    20: "debuff_spe-1",
    23: "debuff_acc-1",
    25: "haze_reset_stages",
    26: "bide_2t_counter",
    28: "force_switch_phaze",
    32: "heal_50pct",
    33: "badly_poison_toxic",
    35: "light_screen_5t",
    37: "rest_full_heal_sleep",
    38: "ohko_30pct",
    42: "trap_bind_4_5t",
    43: "high_crit",
    48: "recoil_dmg",
    49: "confuse_target",
    50: "setup_atk+2",
    51: "setup_def+2",
    52: "setup_spe+2",
    53: "setup_spa+2",
    54: "setup_spd+2",
    58: "debuff_atk-2",
    59: "debuff_def-2",
    60: "debuff_spe-2",
    65: "reflect_5t",
    66: "poison_inducer",
    67: "paralyze_inducer",
    79: "substitute_25pct",
    84: "leech_seed",
    86: "disable_last_move",
    89: "counter_physical_2x",
    90: "encore_lock_target",
    97: "sleep_talk",
    102: "heal_party_status",
    106: "mean_look_trap",
    111: "protect_block_turn",
    115: "weather_sandstorm",
    118: "swagger_confuse_atk+2",
    120: "attract_infatuate",
    124: "safeguard_5t",
    127: "baton_pass_pivot",
    136: "weather_rain",
    137: "weather_sun",
    144: "mirror_coat_special_2x",
    151: "2t_semi_invuln",
    155: "2t_semi_invuln",
    164: "weather_hail",
    167: "burn_will_o_wisp",
    175: "taunt_blocks_status",
    187: "yawn_delayed_sleep",
    208: "setup_atk_def+1",
    211: "setup_spa_spd+1",
    212: "setup_atk_spe+1",
}

BALL_MULTIPLIERS: Dict[str, float] = {
    "master ball": 255.0,
    "ultra ball": 2.0,
    "great ball": 1.5,
    "poke ball": 1.0,
    "safari ball": 1.5,
    "premier ball": 1.0,
    "net ball": 3.0,  # Water/Bug only (adjusted dynamically)
}

# Ability IDs that grant type immunities or major damage modifiers in Gen 3
ABILITY_IMMUNITY: Dict[str, int] = {
    "levitate": 4,      # Ground
    "flash fire": 10,   # Fire
    "water absorb": 11, # Water
    "volt absorb": 13,  # Electric
}
ABILITY_ID_TO_NAME: Dict[int, str] = {
    9: "Static",
    22: "Intimidate",
    25: "Wonder Guard",
    26: "Levitate",
    18: "Flash Fire",
    11: "Water Absorb",
    10: "Volt Absorb",
    47: "Thick Fat",
    65: "Overgrow",
    66: "Blaze",
    67: "Torrent",
    68: "Swarm",
}


def stage_mult(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (2.0 + s) / 2.0 if s >= 0 else 2.0 / (2.0 - s)


def estimate_stat_band(base: int, level: int, is_hp: bool = False) -> Tuple[float, float]:
    """Fair-play enemy stat band (min: IV 0 neutral/hindering, max: IV 31 beneficial/trained)."""
    lv = max(1, int(level))
    if is_hp:
        lo = ((2 * base + 0) * lv) / 100.0 + lv + 10.0
        hi = ((2 * base + 31) * lv) / 100.0 + lv + 10.0
        return lo, hi
    lo = (((2 * base + 0) * lv) / 100.0 + 5.0) * 0.9
    hi = (((2 * base + 31) * lv) / 100.0 + 5.0) * 1.1
    return lo, hi


class FairPlayBattleAdvisor:
    """Informational Gen 3 battle calculator strictly obeying player-visible fair play."""

    def __init__(self, rom_ref: RomSpeciesRef) -> None:
        self.rom_ref = rom_ref

    def _effective_type_mult(
        self,
        atk_type: int,
        def_sp: Optional[SpeciesInfo],
        observed_abilities: List[str],
    ) -> float:
        if def_sp is None:
            return 1.0
        for ab in observed_abilities:
            if ABILITY_IMMUNITY.get(ab.lower()) == atk_type:
                return 0.0
        eff = self.rom_ref.effectiveness(atk_type, def_sp.type1, def_sp.type2)
        if any(ab.lower() == "wonder guard" for ab in observed_abilities) and eff < 2.0:
            return 0.0
        return eff

    def _weather_mult(self, move_type: int, weather: str) -> float:
        if weather == "RAIN":
            return 1.5 if move_type == 11 else (0.5 if move_type == 10 else 1.0)
        if weather == "SUN":
            return 1.5 if move_type == 10 else (0.5 if move_type == 11 else 1.0)
        return 1.0

    def _own_attack_damage_band(
        self,
        mon: OwnPokemon,
        live: Optional[LiveOwnBattler],
        mv: MoveInfo,
        enemy: VisibleEnemyBattler,
        enemy_obs: Optional[ObservedEnemyMon],
        weather: str,
        enemy_screens: List[str],
    ) -> Tuple[float, float, float]:
        """Return (min_pct_of_enemy_max_hp, max_pct_of_enemy_max_hp, type_effectiveness)."""
        def_sp = self.rom_ref.species.get(enemy.species_id)
        obs_abs = [enemy_obs.ability_observed] if (enemy_obs and enemy_obs.ability_observed) else []
        eff = self._effective_type_mult(mv.type_id, def_sp, obs_abs)
        if eff == 0.0:
            return 0.0, 0.0, 0.0

        def_hp_lo, def_hp_hi = estimate_stat_band(def_sp.hp if def_sp else 55, enemy.level, is_hp=True)

        if mv.effect in FIXED_DAMAGE_EFFECTS:
            fixed = mon.level if FIXED_DAMAGE_EFFECTS[mv.effect] < 0 else FIXED_DAMAGE_EFFECTS[mv.effect]
            return (fixed / def_hp_hi) * 100.0, (fixed / def_hp_lo) * 100.0, eff

        if mv.power <= 0:
            return 0.0, 0.0, eff

        is_spec = mv.type_id in SPECIAL_TYPES
        if live is not None:
            atk_base = live.spa if is_spec else live.atk
            atk_st = stage_mult(live.stat_stages.get("spa" if is_spec else "atk", 0))
            own_types = (live.type1, live.type2)
            ab_name = ABILITY_ID_TO_NAME.get(live.ability_id, "").lower()
        else:
            atk_base = mon.spa if is_spec else mon.atk
            atk_st = 1.0
            sp_own = self.rom_ref.species.get(mon.species_id)
            own_types = (sp_own.type1, sp_own.type2) if sp_own else (0, 0)
            ab_name = ABILITY_ID_TO_NAME.get(mon.ability_id, "").lower()

        atk_stat = max(1.0, atk_base * atk_st)
        if not is_spec and mon.status_code == "BRN":
            atk_stat *= 0.5  # Gen 3 Burn halves physical Attack

        # Starter pinch abilities (Overgrow/Blaze/Torrent/Swarm at <= 33% HP)
        pinch_mult = 1.0
        if mon.hp_pct <= 33:
            if (ab_name == "overgrow" and mv.type_id == 12) or (ab_name == "blaze" and mv.type_id == 10) or (
                ab_name == "torrent" and mv.type_id == 11
            ) or (ab_name == "swarm" and mv.type_id == 6):
                pinch_mult = 1.5

        def_base_stat = (def_sp.spd if is_spec else def_sp.defn) if def_sp else 55
        def_lo, def_hi = estimate_stat_band(def_base_stat, enemy.level, is_hp=False)
        def_stage = stage_mult(enemy.visible_stat_stages.get("spd" if is_spec else "def", 0))
        def_lo *= def_stage
        def_hi *= def_stage

        stab = 1.5 if mv.type_id in own_types else 1.0
        wmult = self._weather_mult(mv.type_id, weather)
        screen_mult = 0.5 if ((is_spec and "LIGHT_SCREEN" in enemy_screens) or (not is_spec and "REFLECT" in enemy_screens)) else 1.0
        hit_mult = MULTI_HIT_AVG.get(mv.effect, 1.0)
        thick_fat = 0.5 if (any(a.lower() == "thick fat" for a in obs_abs) and mv.type_id in (10, 15)) else 1.0

        def _calc(d_stat: float, roll: float) -> float:
            core = (((2.0 * mon.level / 5.0 + 2.0) * mv.power * (atk_stat / max(1.0, d_stat))) / 50.0 + 2.0)
            return core * stab * eff * wmult * screen_mult * pinch_mult * thick_fat * hit_mult * roll

        dmg_min = _calc(def_hi, 0.85)
        dmg_max = _calc(def_lo, 1.00)
        return (dmg_min / def_hp_hi) * 100.0, (dmg_max / def_hp_lo) * 100.0, eff

    def _estimate_incoming_threat(
        self,
        defender: OwnPokemon,
        live_def: Optional[LiveOwnBattler],
        enemy: VisibleEnemyBattler,
        enemy_obs: Optional[ObservedEnemyMon],
        weather: str,
        own_screens: List[str],
    ) -> Dict[str, Any]:
        """Estimate worst-case incoming threat using observed enemy moves first, then fair-play STAB."""
        enemy_sp = self.rom_ref.species.get(enemy.species_id)
        def_sp = self.rom_ref.species.get(defender.species_id)
        own_ab = ABILITY_ID_TO_NAME.get(live_def.ability_id if live_def else defender.ability_id, "")
        own_abs = [own_ab] if own_ab else []

        candidate_attacks: List[Tuple[str, int, int]] = []  # (label, power, type_id)
        if enemy_obs and enemy_obs.moves_observed:
            for mname in enemy_obs.moves_observed:
                mi = self.rom_ref.move_info(mname)
                if mi is not None and mi.power > 0:
                    candidate_attacks.append((f"seen:{mi.name}", mi.power, mi.type_id))
        # Always include plausible STAB baseline for unrevealed move slots
        if enemy_sp is not None:
            est_pwr = 40 if enemy.level < 15 else (60 if enemy.level < 30 else 80)
            for t_id in {enemy_sp.type1, enemy_sp.type2}:
                candidate_attacks.append((f"est_stab:{TYPE_NAMES.get(t_id, '?')}", est_pwr, t_id))

        worst_pct = 0.0
        worst_source = "none"
        worst_eff = 1.0

        for label, pwr, t_id in candidate_attacks:
            eff = self._effective_type_mult(t_id, def_sp, own_abs)
            if eff == 0.0:
                continue
            is_spec = t_id in SPECIAL_TYPES
            e_base = (enemy_sp.spa if is_spec else enemy_sp.atk) if enemy_sp else 55
            _, e_hi = estimate_stat_band(e_base, enemy.level, is_hp=False)
            e_stage = stage_mult(enemy.visible_stat_stages.get("spa" if is_spec else "atk", 0))
            atk_stat = e_hi * e_stage
            if not is_spec and enemy.status_code == "BRN":
                atk_stat *= 0.5

            if live_def is not None:
                d_stat = (live_def.spd if is_spec else live_def.defn) * stage_mult(
                    live_def.stat_stages.get("spd" if is_spec else "def", 0)
                )
            else:
                d_stat = float(defender.spd if is_spec else defender.defn)

            stab = 1.5 if (enemy_sp and t_id in (enemy_sp.type1, enemy_sp.type2)) else 1.0
            wmult = self._weather_mult(t_id, weather)
            sc = 0.5 if ((is_spec and "LIGHT_SCREEN" in own_screens) or (not is_spec and "REFLECT" in own_screens)) else 1.0
            raw = (((2.0 * enemy.level / 5.0 + 2.0) * pwr * (atk_stat / max(1.0, d_stat))) / 50.0 + 2.0) * stab * eff * wmult * sc
            pct = (raw / max(1, defender.max_hp)) * 100.0
            if pct > worst_pct:
                worst_pct = pct
                worst_source = label
                worst_eff = eff

        cur_hp_pct = defender.hp_pct
        ko_risk = "OHKO_RISK" if worst_pct >= cur_hp_pct else ("2HKO_RISK" if worst_pct * 2 >= cur_hp_pct else "LOW_RISK")
        return {
            "worst_est_dmg_pct": int(min(999, round(worst_pct))),
            "threat_source": worst_source,
            "threat_eff": f"{worst_eff:g}x",
            "ko_risk": ko_risk,
        }

    def _speed_relation(
        self,
        mon: OwnPokemon,
        live: Optional[LiveOwnBattler],
        enemy: VisibleEnemyBattler,
    ) -> str:
        own_spe = float(live.spe if live else mon.spe)
        if live:
            own_spe *= stage_mult(live.stat_stages.get("spe", 0))
        if mon.status_code == "PAR":
            own_spe *= 0.25  # Gen 3 Paralysis quarters Speed

        enemy_sp = self.rom_ref.species.get(enemy.species_id)
        e_lo, e_hi = estimate_stat_band(enemy_sp.spe if enemy_sp else 55, enemy.level, is_hp=False)
        e_st = stage_mult(enemy.visible_stat_stages.get("spe", 0))
        e_lo *= e_st
        e_hi *= e_st
        if enemy.status_code == "PAR":
            e_lo *= 0.25
            e_hi *= 0.25

        if own_spe > e_hi:
            return "CERTAIN_FASTER"
        if own_spe < e_lo:
            return "CERTAIN_SLOWER"
        if own_spe >= (e_lo + e_hi) * 0.55:
            return "LIKELY_FASTER"
        if own_spe <= (e_lo + e_hi) * 0.45:
            return "LIKELY_SLOWER"
        return "SPEED_TIE_RISK"

    def _catch_probabilities(self, state: GameStateV2, enemy: VisibleEnemyBattler) -> Dict[str, Any]:
        """Exact Gen 3 catch rate estimate per owned Poke Ball tier using enemy's visible HP% & status."""
        sp = self.rom_ref.species.get(enemy.species_id)
        catch_rate = sp.catch_rate if sp else 45
        hp_frac = max(0.01, enemy.hp_pct / 100.0)
        # Gen 3 formula: a = ((3*M - 2*H) * rate * ball_mult) / (3*M) * status_bonus
        hp_factor = (3.0 - 2.0 * hp_frac) / 3.0
        st_bonus = 2.0 if enemy.status_code in ("SLP", "FRZ") else (1.5 if enemy.status_code in ("PAR", "PSN", "BRN", "TOX") else 1.0)

        out: Dict[str, Any] = {}
        for ball in state.bag.poke_balls:
            if ball.qty <= 0:
                continue
            low = ball.name.lower()
            if "master" in low:
                prob = 100
            else:
                bmult = BALL_MULTIPLIERS.get(low, 1.0)
                if "net" in low and sp is not None and not ({sp.type1, sp.type2} & {6, 11}):
                    bmult = 1.0
                a = min(255.0, hp_factor * catch_rate * bmult * st_bonus)
                if a >= 255.0:
                    prob = 100
                else:
                    b_shake = 1048560.0 / (((16711680.0 / max(1.0, a)) ** 0.25))
                    prob = int(round(min(1.0, (b_shake / 65536.0) ** 4) * 100))
            out[ball.name] = {"item_id": ball.item_id, "qty": ball.qty, "est_catch_pct": prob}
        return out

    def build_advisory(
        self,
        state: GameStateV2,
        trainer_intel: Optional[TrainerIntel] = None,
    ) -> Dict[str, Any]:
        """Build comprehensive fair-play battle advisory JSON for the Battle Tactician & Executor."""
        if not state.in_battle or state.battle is None or not state.party or not state.battle.visible_enemies:
            return {}

        b = state.battle
        active_slot = b.active_own_slots[0] if b.active_own_slots else 1
        active_mon = state.party[max(0, min(len(state.party) - 1, active_slot - 1))]
        live_own = b.own_battlers[0] if b.own_battlers else None
        primary_enemy = b.visible_enemies[0]
        enemy_obs = trainer_intel.find_mon(primary_enemy.species) if trainer_intel else None

        # 1. Active moves breakdown (offense + rich semantic tags + safe chip tag for catching)
        active_moves: List[Dict[str, Any]] = []
        for idx, (mname, mid, pp, max_pp) in enumerate(
            zip(active_mon.moves, active_mon.move_ids, active_mon.pp, active_mon.max_pp), start=1
        ):
            if mname == "-" or mid == 0:
                continue
            mv = self.rom_ref.move_info(mid) or self.rom_ref.move_info(mname)
            entry: Dict[str, Any] = {"slot": idx, "move": mname, "pp": f"{pp}/{max_pp}"}
            if pp <= 0:
                entry["note"] = "NO_PP"
                active_moves.append(entry)
                continue
            if live_own and live_own.disabled_move_id == mid:
                entry["note"] = "DISABLED"
                active_moves.append(entry)
                continue
            if mv is None:
                entry["note"] = "unknown"
                active_moves.append(entry)
                continue

            entry["type"] = mv.type_name
            entry["category"] = "status" if mv.is_status else ("special" if mv.is_special else "physical")
            if mv.priority != 0:
                entry["priority"] = mv.priority

            if mv.is_status:
                sem = MOVE_EFFECT_SEMANTICS.get(mv.effect, "utility_status")
                entry["effect"] = sem
                entry["acc"] = 100 if mv.accuracy == 0 else mv.accuracy
            else:
                dmin, dmax, eff = self._own_attack_damage_band(
                    active_mon, live_own, mv, primary_enemy, enemy_obs, b.weather, b.enemy_side_screens
                )
                if eff == 0.0:
                    entry["note"] = "IMMUNE(0x)"
                else:
                    entry["eff"] = f"{eff:g}x"
                    entry["dmg_pct_band"] = f"{int(round(dmin))}-{int(round(dmax))}%"
                    if dmin >= primary_enemy.hp_pct:
                        entry["ko"] = "CERTAIN_OHKO"
                    elif dmax >= primary_enemy.hp_pct:
                        entry["ko"] = "POSSIBLE_OHKO"
                    elif dmin * 2 >= primary_enemy.hp_pct:
                        entry["ko"] = "2HKO"
                    if b.battle_type == "WILD" and dmax < primary_enemy.hp_pct * 0.90 and dmin >= 10:
                        entry["safe_catch_chip"] = True
                    if mv.effect in MOVE_EFFECT_SEMANTICS:
                        entry["secondary"] = MOVE_EFFECT_SEMANTICS[mv.effect]
                    entry["acc"] = 100 if mv.accuracy == 0 else mv.accuracy
            active_moves.append(entry)

        # 2. Active speed & incoming threat
        active_speed = self._speed_relation(active_mon, live_own, primary_enemy)
        active_threat = self._estimate_incoming_threat(
            active_mon, live_own, primary_enemy, enemy_obs, b.weather, b.own_side_screens
        )

        # 3. Two-way bench matchup evaluation (switch-in safety + outbound retaliation + speed)
        bench_eval: List[Dict[str, Any]] = []
        for p in state.party:
            if p.slot == active_slot or p.hp <= 0 or p.is_egg:
                continue
            best_dmax = 0.0
            best_mv_name = "none"
            best_eff = 1.0
            for mname, mid, pp in zip(p.moves, p.move_ids, p.pp):
                if mname == "-" or mid == 0 or pp <= 0:
                    continue
                mv = self.rom_ref.move_info(mid) or self.rom_ref.move_info(mname)
                if mv is None or mv.is_status:
                    continue
                _, dmax, eff = self._own_attack_damage_band(
                    p, None, mv, primary_enemy, enemy_obs, b.weather, b.enemy_side_screens
                )
                if dmax > best_dmax:
                    best_dmax = dmax
                    best_mv_name = mname
                    best_eff = eff
            inc = self._estimate_incoming_threat(p, None, primary_enemy, enemy_obs, b.weather, b.own_side_screens)
            spd = self._speed_relation(p, None, primary_enemy)
            safe_switch = inc["worst_est_dmg_pct"] < p.hp_pct * 0.70
            bench_eval.append({
                "slot": p.slot,
                "mon": f"{p.species} L{p.level} {p.hp}/{p.max_hp} ({p.hp_pct}%) {p.status_code}",
                "best_move": f"{best_mv_name} ({best_eff:g}x ~{int(round(best_dmax))}%)" if best_dmax > 0 else "no_damage_move",
                "switch_in_threat": inc,
                "speed_vs_enemy": spd,
                "switch_safety": "SAFE_PIVOT" if safe_switch else "RISKY_SWITCH",
            })
        bench_eval.sort(
            key=lambda item: (
                0 if item["switch_safety"] == "SAFE_PIVOT" else 1,
                -int(item["best_move"].split("~")[-1].rstrip("%)")) if "~" in item["best_move"] else 0,
            )
        )

        advisory: Dict[str, Any] = {
            "battle_type": b.battle_type,
            "weather": b.weather,
            "own_screens": b.own_side_screens,
            "enemy_screens": b.enemy_side_screens,
            "enemy_hud": {
                "total": b.enemy_hud.total_balls,
                "alive": b.enemy_hud.alive_balls,
                "fainted": b.enemy_hud.fainted_balls,
            },
            "active_enemy": {
                "species": primary_enemy.species,
                "level": primary_enemy.level,
                "types": list(self.rom_ref.species[primary_enemy.species_id].types)
                if primary_enemy.species_id in self.rom_ref.species
                else [],
                "hp_pct": primary_enemy.hp_pct,
                "status": primary_enemy.status_code,
                "visible_stages": primary_enemy.visible_stat_stages,
                "visible_volatiles": primary_enemy.visible_volatiles,
                "observed_moves": list(enemy_obs.moves_observed) if enemy_obs else [],
                "observed_abilities": [enemy_obs.ability_observed] if (enemy_obs and enemy_obs.ability_observed) else [],
            },
            "active_own": {
                "slot": active_slot,
                "mon": f"{active_mon.species} L{active_mon.level} {active_mon.hp}/{active_mon.max_hp} ({active_mon.hp_pct}%) {active_mon.status_code}",
                "stages": live_own.stat_stages if live_own else {},
                "volatiles": live_own.volatiles if live_own else [],
                "speed_vs_enemy": active_speed,
                "incoming_threat": active_threat,
            },
            "active_moves": active_moves,
            "bench_matchups": bench_eval,
            "fainted_slots": [p.slot for p in state.party if p.hp <= 0 and not p.is_egg],
        }

        if trainer_intel is not None and trainer_intel.observed_party:
            advisory["remembered_trainer_intel"] = {
                "attempts": trainer_intel.attempts,
                "observed_mons": [m.to_dict() for m in trainer_intel.observed_party],
                "trainer_items_used": trainer_intel.trainer_items_used,
            }

        if b.battle_type in ("WILD", "DOUBLE_WILD", "SAFARI") and state.bag.poke_balls:
            advisory["catch_odds"] = self._catch_probabilities(state, primary_enemy)

        return advisory
