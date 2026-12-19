"""Shared fixtures for v10 tests (synthetic states, fake driver)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.contracts import (
    BagPocketItem, BagState, BoxPokemon, GameStateV2, LiveBattleState, OwnPokemon,
    ProgressionState, VisibleEnemyBattler, VisibleEnemyTeamHUD, ViewportTile,
)
from src.semantic_atlas import PathStep
from src.v10.world import DIRS, World


def make_mon(slot: int = 1, species_id: int = 8, species: str = "Wartortle", level: int = 24,
             hp: Optional[int] = None, max_hp: int = 68,
             moves: Optional[List[str]] = None, move_ids: Optional[List[int]] = None,
             pp: Optional[List[int]] = None, max_pp: Optional[List[int]] = None,
             status: int = 0, status_code: str = "OK", pid: int = 0x12345678,
             otid: int = 0x00010002) -> OwnPokemon:
    moves = moves or ["Water Gun", "Tail Whip", "Bubble", "Withdraw"]
    move_ids = move_ids or [55, 39, 145, 110]
    pp = pp or [23, 30, 30, 40]
    max_pp = max_pp or [25, 30, 30, 40]
    return OwnPokemon(
        slot=slot, species_id=species_id, species=species, nickname=species,
        level=level, hp=max_hp if hp is None else hp, max_hp=max_hp,
        atk=40, defn=40, spe=40, spa=40, spd=40,
        status=status, status_code=status_code, moves=moves, move_ids=move_ids,
        pp=pp, max_pp=max_pp, pid=pid, otid=otid,
    )


def make_state(map_name: str = "Route3", x: int = 10, y: int = 9,
               party: Optional[List[OwnPokemon]] = None, money: int = 724,
               badges: Optional[List[str]] = None, flags: Optional[bytes] = None,
               ui_screen: str = "OVERWORLD", in_battle: bool = False,
               dialogue: str = "") -> GameStateV2:
    flags_raw = bytearray(288) if flags is None else bytearray(flags)
    prog = ProgressionState(
        badges=list(badges or []), has_pokedex=False, money=money,
        flags_raw=bytes(flags_raw), vars_u16=[0] * 256,
    )
    party = party if party is not None else [make_mon()]
    return GameStateV2(
        frame=100, in_game=True, ui_screen=ui_screen, cb2_ptr=0, field_locked=False,
        map_group=3, map_num=21, map_name=map_name, map_w=84, map_h=20,
        x=x, y=y, facing="LEFT", progression=prog, party=party,
        bag=BagState(), battle=None, visible_objects=[], visible_warps=[],
        dialogue=dialogue,
    )


def set_flag(flags: bytes, flag_id: int, value: bool = True) -> bytes:
    buf = bytearray(flags)
    idx = flag_id >> 3
    bit = 1 << (flag_id & 7)
    if 0 <= idx < len(buf):
        if value:
            buf[idx] |= bit
        else:
            buf[idx] &= ~bit
    return bytes(buf)


def make_battle_state(species_id: int = 8, moves=None, move_ids=None, pp=None,
                      hp: int = 60, max_hp: int = 68, enemy_species: int = 19, enemy_level: int = 11,
                      enemy_hp_pct: int = 100, battle_type: str = "TRAINER",
                      ui_screen: str = "BATTLE_ACTION", bag_items=None,
                      poke_balls=None, party=None) -> GameStateV2:
    st = make_state(party=party or [make_mon(hp=hp, max_hp=max_hp, moves=moves, move_ids=move_ids, pp=pp)])
    st.ui_screen = ui_screen
    st.battle = LiveBattleState(
        battle_type=battle_type, is_double=False, active_own_slots=[1], own_battlers=[],
        visible_enemies=[VisibleEnemyBattler(
            battler_idx=1, species_id=enemy_species, species="Rattata",
            level=enemy_level, hp_pct=enemy_hp_pct, status_code="OK",
        )],
        enemy_hud=VisibleEnemyTeamHUD(total_balls=1, healthy_balls=1),
    )
    if bag_items:
        st.bag.items = [BagPocketItem(item_id=i, name=n, qty=q) for i, n, q in bag_items]
    if poke_balls:
        st.bag.poke_balls = [BagPocketItem(item_id=i, name=n, qty=q) for i, n, q in poke_balls]
    return st


class FakeWorldDriver:
    """Simulates walking on the static world pack (collision, borders, warps)."""

    def __init__(self, world: World, state: GameStateV2) -> None:
        self.world = world
        self.state = state
        self.actions: List[str] = []

        class _Dec:
            def __init__(self, outer):
                self.outer = outer

            def read_state(self, *a, **k):
                return self.outer.state

        self.decoder = _Dec(self)

    def _walk(self, direction: str) -> Tuple[bool, str]:
        st = self.state
        m = self.world.map(st.map_name)
        if m is None:
            return False, "BLOCKED"
        dx, dy = DIRS[direction]
        nx, ny = st.x + dx, st.y + dy
        # Off-edge: border transition via static connection.
        if not m.in_bounds(nx, ny):
            dest = self.world.border_dest(st.map_name, direction, (st.x, st.y))
            if dest is None:
                return False, "BLOCKED"
            name, (ex, ey) = dest
            st.map_name, st.x, st.y = name, ex, ey
            st.frame += 16
            return True, "MAP_CHANGED"
        if not m.walkable(nx, ny):
            return False, "BLOCKED"
        if not m.elevation_compatible((st.x, st.y), (nx, ny)):
            return False, "BLOCKED"
        # Warp tile triggers a map transition.
        w = m.warp_at(nx, ny)
        if w is not None:
            wd = self.world.warp_destination(st.map_name, w)
            st.x, st.y = nx, ny
            st.frame += 16
            if wd is not None and wd[1] is not None:
                st.map_name, (st.x, st.y) = wd[0], wd[1]
                return True, "MAP_CHANGED"
            return True, "ARRIVED"
        st.x, st.y = nx, ny
        st.frame += 16
        return True, "ARRIVED"

    def walk_step(self, step: PathStep):
        from src.frame_driver import WalkResult
        self.actions.append(f"walk:{step.direction}")
        ok, reason = self._walk(step.direction)
        return WalkResult(ok, reason, self.state, steps_completed=1 if ok else 0)

    def _try_front_warp(self, direction: str) -> bool:
        st = self.state
        m = self.world.map(st.map_name)
        if m is None:
            return False
        dx, dy = DIRS.get(direction, (0, 0))
        nx, ny = st.x + dx, st.y + dy
        w = m.warp_at(nx, ny)
        if w is None:
            return False
        wd = self.world.warp_destination(st.map_name, w)
        if wd is None or wd[1] is None:
            return False
        st.map_name, (st.x, st.y) = wd[0], wd[1]
        st.frame += 16
        return True

    def tap_button(self, button: str, predicate=None, max_frames: int = 90, **_k):
        self.actions.append(f"tap:{button}")
        if button.upper() == "A":
            self._try_front_warp(self.state.facing)
        if predicate is not None and predicate(self.state):
            return True, self.state
        return False, self.state

    def press_and_wait(self, keys, predicate=None, hold_frames=None, release_frames=None, max_frames: int = 120):
        for k in keys:
            self.actions.append(f"press:{k}")
        self.state.facing = keys[0] if keys else self.state.facing
        if keys and keys[0] in DIRS:
            self._try_front_warp(keys[0])
        if predicate is not None:
            return bool(predicate(self.state)), self.state
        return True, self.state

    def wait_until(self, predicate, max_frames: int = 300, poll_every_frames: int = 1):
        ok = bool(predicate(self.state))
        return ok, self.state

    def wait_for_warp_settlement(self, prev_mg: int, prev_mn: int, max_frames: int = 180):
        changed = (self.state.map_group, self.state.map_num) != (prev_mg, prev_mn)
        return changed, self.state

    def wait_for_input_drain(self, max_frames: int = 90):
        return self.state

    def close(self):
        pass
