#!/usr/bin/env python3
"""Bootstrap a genuinely fresh LeafGreen NEW GAME through the opening prologue.

Starts from the raw new-game savestate (player's bedroom, right after the naming
screens) and plays the deterministic opening the way a new player would:
  - walk out of the house and trigger Oak's "don't go out" scene,
  - take Squirtle from the lab table, fight the rival battle outside,
  - walk to Viridian City's Mart for Oak's Parcel, bring it back to Oak,
  - talk to Oak to receive the Pokedex + 5 Poke Balls,
  - save the first stable OVERWORLD savestate.
Everything in this tool is one-time setup, like the name entry in
make_new_game_state.py.  The live bot starts from the saved fresh new game:
starter + Pokedex + 5 balls + zero badges + a clean memory/ledger.

Usage (on the box with libmgba, e.g. rig):
    python3 tools/run_prologue.py --rom roms/leafgreen.gba \
        --sym pokeleafgreen_rev1.sym \
        --seed state_v10/new_game_raw.ss1 --out state_v10/new_game_new.ss1
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import V3Config  # noqa: E402
from src.emulator import EmbeddedMGBAClient  # noqa: E402
from src.frame_driver import FrameDriver  # noqa: E402
from src.ram_decoder import FairPlayRAMDecoder  # noqa: E402
from src.rom_ref import RomSpeciesRef  # noqa: E402
from src.symbols import SymbolRegistry  # noqa: E402
from src.v10.ledger import ProgressLedger  # noqa: E402
from src.v10.loopguard import LoopGuard  # noqa: E402
from src.v10.skills import BattleSkill, NavigateSkill, SkillContext  # noqa: E402
from src.v10.world import World  # noqa: E402

DIRS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


class Prologue:
    def __init__(self, emu, decoder, driver, world, rom_ref):
        self.emu = emu
        self.decoder = decoder
        self.driver = driver
        self.world = world
        self.rom_ref = rom_ref
        self.ctx = SkillContext(driver, world, rom_ref, LoopGuard())
        self.actions = 0
        self.t0 = time.time()

    # -- low level -----------------------------------------------------------
    def read(self):
        return self.decoder.read_state()

    def _fact(self, st):
        party = list(getattr(st, "party", []) or [])
        try:
            led = ProgressLedger.from_state(st, self.world, extra={})
            has_dex = bool(getattr(led, "has_pokedex", False))
            badges = list(getattr(led, "badges", []) or [])
        except Exception:
            has_dex, badges = False, []
        balls = 0
        try:
            balls = sum(int(b.qty) for b in (st.bag.poke_balls or []))
        except Exception:
            balls = 0
        return party, has_dex, badges, balls

    def log(self, tag: str, st) -> None:
        party, has_dex, badges, balls = self._fact(st)
        p = ",".join(f"{getattr(x, 'species', '?')}:L{getattr(x, 'level', 0)}" for x in party)
        print(f"[prologue {self.actions}] {tag} ui={st.ui_screen} map={st.map_name!r} "
              f"pos=({st.x},{st.y}) locked={st.field_locked} in_battle={st.in_battle} "
              f"dlg={(st.dialogue or '')[:44]!r} party=[{p}] dex={has_dex} balls={balls} badges={badges}",
              flush=True)

    def press_dir(self, d: str, hold: int = 12):
        self.actions += 1
        _, st = self.driver.press_and_wait([d], hold_frames=hold, release_frames=8, max_frames=70)
        return st if st is not None else self.read()

    def _name_screen(self, st):
        """Drive the FRLG naming keyboard with the verified NamingFSM (closed loop).

        The old prologue just tapped A through the naming screen: A on the initial
        cursor key typed ten A's, so the starter was literally named AAAAAAAAAA.
        """
        kind = str(getattr(st, "naming_screen_type", "") or "")
        try:
            from src.nicknames import pick_computer_nickname, used_names_from_state
            if kind == "POKEMON":
                name = pick_computer_nickname(used_names_from_state(st), st.frame)
            elif kind == "RIVAL":
                name = "Blue"
            else:
                name = "Red"
            res = self.ctx.fsm("naming").enter_name(name)
            print(f"[prologue] naming screen {kind}: entered {name!r} ok={res.ok} {res.detail}", flush=True)
        except Exception as exc:
            print(f"[prologue] naming error {type(exc).__name__}: {exc}", flush=True)
        return self.read()

    def tap(self, btn: str = "A", max_frames: int = 45):
        cur = self.read()
        if btn.upper() == "A" and cur.ui_screen == "NAMING":
            return self._name_screen(cur)
        self.actions += 1
        _, st = self.driver.tap_button(btn, max_frames=max_frames)
        return st if st is not None else self.read()

    # -- dialogue / menus ----------------------------------------------------
    def _quiet(self, st) -> bool:
        return (st.ui_screen == "OVERWORLD" and not st.field_locked
                and not (st.dialogue or "").strip() and not st.in_battle)

    def clear_dialogues(self, max_presses: int = 120):
        st = self.read()
        for _ in range(max_presses):
            if st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                return st
            if self._quiet(st):
                return st
            st = self.tap("A")
        return st

    def fight_battle(self, label: str = "battle"):
        skill = BattleSkill(intent="fight")
        for i in range(500):
            st = self.read()
            if not st.in_battle and not str(st.ui_screen).startswith("BATTLE"):
                self.log(f"{label}: over", st)
                return st
            self.ctx.state = st
            try:
                self.ctx.ledger = ProgressLedger.from_state(st, self.world, extra={})
            except Exception:
                self.ctx.ledger = None
            try:
                out = skill.step(self.ctx)
            except Exception as exc:
                out = None
                if i % 20 == 0:
                    print(f"[prologue] {label} skill error: {type(exc).__name__}: {exc}", flush=True)
            self.actions += 1
            st2 = self.ctx.state or self.read()
            if not getattr(st2, "in_battle", False) and not str(getattr(st2, "ui_screen", "")).startswith("BATTLE"):
                st3 = self.read()
                if not st3.in_battle and not str(st3.ui_screen).startswith("BATTLE"):
                    self.log(f"{label}: over", st3)
                    return st3
            if i % 10 == 0:
                self.log(f"{label}#{i} ({(getattr(out, 'detail', '') or '')[:26]})", self.read())
            if out is not None and getattr(out, "status", "") in ("failed", "stalled"):
                self.tap("A")
        return self.read()

    # -- walking -------------------------------------------------------------
    def _plan(self, mapdata, start: Tuple[int, int], goal: Tuple[int, int],
              dyn_blocked: Set[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        W, H = int(mapdata.width), int(mapdata.height)
        coll = mapdata.collision

        def ok(x: int, y: int) -> bool:
            if (x, y) == start:
                return True
            if not (0 <= x < W and 0 <= y < H):
                return False
            if coll[y][x] == "1":
                return False
            return (x, y) not in dyn_blocked

        if not ok(goal[0], goal[1]):
            return None
        q = deque([start])
        prev = {start: None}
        while q:
            cur = q.popleft()
            if cur == goal:
                path = []
                while cur != start:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cur[0] + dx, cur[1] + dy
                if (nx, ny) in prev or not ok(nx, ny):
                    continue
                prev[(nx, ny)] = cur
                q.append((nx, ny))
        return None

    def walk_to(self, tx: int, ty: int, max_actions: int = 220):
        st = self.read()
        map0 = st.map_name
        dyn: Set[Tuple[int, int]] = set()
        for _ in range(max_actions):
            st = self.read()
            if st.map_name != map0 or st.in_battle:
                return st
            if st.field_locked or (st.dialogue or "").strip() or st.ui_screen != "OVERWORLD":
                st = self.clear_dialogues(max_presses=12)
                continue
            cur = (int(st.x), int(st.y))
            if cur == (tx, ty):
                return st
            mapdata = self.world.maps.get(map0)
            if mapdata is None:
                return st
            path = self._plan(mapdata, cur, (tx, ty), dyn)
            if not path:
                path = self._plan(mapdata, cur, (tx, ty), set())
            if not path:
                print(f"[prologue] no path {map0} {cur} -> {(tx, ty)}", flush=True)
                return st
            nx, ny = path[0]
            d = "UP" if ny < cur[1] else "DOWN" if ny > cur[1] else "LEFT" if nx < cur[0] else "RIGHT"
            st2 = self.press_dir(d, hold=12)
            if st2.map_name != map0 or st2.in_battle:
                return st2
            if st2.field_locked or (st2.dialogue or "").strip():
                continue
            if (int(st2.x), int(st2.y)) == cur:
                dyn.add((nx, ny))
        return self.read()

    def trigger_warp(self, tx: int, ty: int, label: str, tries: int = 25):
        """Walk to a doorway warp tile and press buttons until the map changes."""
        st = self.read()
        start_map = st.map_name
        cur = (tx, ty)
        md0 = self.world.maps.get(start_map)
        if md0 is not None and not md0.walkable(tx, ty):
            for ax, ay in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                if md0.walkable(tx + ax, ty + ay):
                    cur = (tx + ax, ty + ay)
                    break

        def is_warp(x: int, y: int) -> bool:
            md = self.world.maps.get(start_map)
            if md is None:
                return False
            try:
                return md.warp_at(x, y) is not None
            except Exception:
                return False

        for _ in range(tries):
            st = self.read()
            if st.map_name != start_map:
                return st
            st = self.clear_dialogues(max_presses=16)
            if st.map_name != start_map:
                return st
            st = self.walk_to(cur[0], cur[1])
            if st.map_name != start_map:
                return st
            progressed = False
            for d in ("DOWN", "RIGHT", "UP", "LEFT"):
                st0 = self.read()
                if (int(st0.x), int(st0.y)) != cur or st0.map_name != start_map:
                    break
                st = self.press_dir(d, hold=10)
                if st.map_name != start_map:
                    return st
                if st.field_locked or (st.dialogue or "").strip():
                    st = self.clear_dialogues(max_presses=12)
                    if st.map_name != start_map:
                        return st
                    continue
                if (int(st.x), int(st.y)) != cur:
                    if is_warp(int(st.x), int(st.y)):
                        cur = (int(st.x), int(st.y))
                        progressed = True
                        break
                    st = self.walk_to(cur[0], cur[1])
                    if st.map_name != start_map:
                        return st
            if not progressed:
                st = self.tap("A")
                if st.map_name != start_map:
                    return st
            self.log(f"warp retry {label}", self.read())
        return self.read()

    # -- story helpers -------------------------------------------------------
    def navigate(self, target_map: str, label: str, max_steps: int = 600):
        """Navigate across the real map graph with the production NavigateSkill."""
        nav = NavigateSkill(target_map)
        fails = 0
        for i in range(max_steps):
            st = self.read()
            if st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                st = self.fight_battle(f"{label}-wild")
                st = self.clear_dialogues(max_presses=30)
                continue
            if st.map_name == target_map and self._quiet(st):
                self.log(f"nav arrived {label}", st)
                return st
            if st.ui_screen != "OVERWORLD" or st.field_locked or (st.dialogue or "").strip():
                st = self.clear_dialogues(max_presses=30)
                continue
            self.ctx.state = st
            self.ctx.ledger = None
            out = nav.step(self.ctx)
            self.actions += 1
            st2 = self.ctx.state or self.read()
            if st2.field_locked or (st2.dialogue or "").strip():
                self.clear_dialogues(max_presses=25)
            if out.status == "failed":
                fails += 1
                self.log(f"nav {label} fail#{fails} {out.detail[:40]}", self.read())
                if fails >= 6:
                    return self.read()
                st = self.clear_dialogues(max_presses=20)
                if st.field_locked:
                    for _ in range(3):
                        st = self.tap("A")
            elif out.status == "done" and out.done:
                st = self.read()
                if st.map_name == target_map and self._quiet(st):
                    return st
            if i % 25 == 0:
                self.log(f"nav {label}#{i} ({(out.detail or '')[:30]})", self.read())
        return self.read()

    def talk_object(self, map_name: str, ox: int, oy: int, label: str,
                    goal_fn=None, max_tries: int = 14):
        """Stand next to an NPC/object, face it, press A, advance its script."""
        for _ in range(max_tries):
            st = self.read()
            if st.map_name != map_name or st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                return st
            st = self.clear_dialogues(max_presses=20)
            if st.map_name != map_name:
                return st
            adj = None
            try:
                adj = self.world.path_to_adjacent(map_name, (int(st.x), int(st.y)), (ox, oy),
                                                  avoid_warps=True, avoid=set())
            except Exception as exc:
                print(f"[prologue] talk {label} path error: {exc}", flush=True)
            if adj is not None:
                path, face = adj
                if path:
                    for (nx, ny) in list(path)[:6]:
                        st = self.read()
                        if st.map_name != map_name or st.in_battle:
                            break
                        cur = (int(st.x), int(st.y))
                        d = "UP" if ny < cur[1] else "DOWN" if ny > cur[1] else "LEFT" if nx < cur[0] else "RIGHT"
                        st = self.press_dir(d, hold=12)
                        if st.field_locked or (st.dialogue or "").strip():
                            self.clear_dialogues(max_presses=25)
                            break
                    continue
                if getattr(st, "facing", face) != face:
                    st = self.press_dir(face, hold=5)
                st = self.tap("A")
                st = self.clear_dialogues(max_presses=50)
                self.log(f"talked {label}", self.read())
                if goal_fn is None or goal_fn(self.read()):
                    return self.read()
                continue
            st = self.tap("A")
            st = self.clear_dialogues(max_presses=20)
            if goal_fn is not None and goal_fn(self.read()):
                return self.read()
        return self.read()

    # -- main ----------------------------------------------------------------
    def run(self, out: Path) -> int:
        st = self.read()
        self.log("START", st)

        # ---- Stage 1: get the starter --------------------------------------
        party, has_dex, _badges, _balls = self._fact(st)
        if not party:
            if st.map_name == "PalletTown_PlayersHouse_2F":
                st = self.walk_to(10, 2)
                st = self.trigger_warp(10, 2, "stairs2f")
                self.log("after stairs", st)
            if st.map_name == "PalletTown_PlayersHouse_1F":
                st = self.walk_to(5, 8)
                st = self.trigger_warp(5, 8, "exit1f")
                self.log("after exit", st)
            if st.map_name == "PalletTown":
                # Oak's "don't go out" scene at the north exit -> walks you to the lab
                st = self.walk_to(12, 1)
                for _ in range(10):
                    st = self.read()
                    if st.map_name != "PalletTown" or st.field_locked or (st.dialogue or "").strip() or st.in_battle:
                        break
                    st = self.press_dir("UP")
                self.log("north exit pressed", st)
                for _ in range(120):
                    st = self.read()
                    if st.in_battle:
                        st = self.fight_battle("oak-scene")
                        continue
                    if st.map_name == "PalletTown_ProfessorOaksLab" and self._quiet(st):
                        break
                    st = self.tap("A")
                self.log("after oak scene", st)
            if st.map_name == "PalletTown":
                st = self.trigger_warp(16, 13, "labdoor")
            if st.map_name != "PalletTown_ProfessorOaksLab":
                self.log("UNEXPECTED MAP (expected lab)", st)
                return 3
            st = self.clear_dialogues(max_presses=120)
            self.log("lab scene cleared?", st)
            for i in range(240):
                st = self.read()
                if st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                    st = self.fight_battle("lab-battle")
                    st = self.clear_dialogues(max_presses=40)
                    continue
                party, has_dex, _b, _bl = self._fact(st)
                if party:
                    self.log("got starter!", st)
                    break
                if self._quiet(st):
                    if (int(st.x), int(st.y)) != (9, 5):
                        st = self.walk_to(9, 5)
                        if st.in_battle or st.map_name != "PalletTown_ProfessorOaksLab":
                            continue
                    if i % 4 == 0:
                        st = self.press_dir("UP", hold=5)
                    st = self.tap("A")
                    continue
                st = self.tap("A")
            party, has_dex, _b, _bl = self._fact(self.read())
            if not party:
                self.log("FAILED: no starter", self.read())
                return 2
        self.log("stage1 done", self.read())

        # ---- Stage 2: leave lab (rival battle fires outside), parcel quest --
        st = self.read()
        if st.map_name == "PalletTown_ProfessorOaksLab":
            st = self.walk_to(6, 12)
            for _ in range(6):
                st = self.read()
                if st.map_name != "PalletTown_ProfessorOaksLab":
                    break
                st = self.trigger_warp(6, 12, "labeexit")
            for i in range(240):
                st = self.read()
                if st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                    st = self.fight_battle("rival-battle")
                    st = self.clear_dialogues(max_presses=40)
                    continue
                if st.map_name == "PalletTown" and self._quiet(st):
                    break
                st = self.tap("A")
            self.log("after rival", st)

        st = self.navigate("ViridianCity_Mart", "mart")
        if st.map_name != "ViridianCity_Mart":
            self.log("FAILED: could not reach mart", st)
            return 4
        # clerk (2,3): talk for Oak's Parcel
        st = self.talk_object("ViridianCity_Mart", 2, 3, "mart-clerk")
        st = self.clear_dialogues(max_presses=60)
        self.log("after clerk", st)
        # walk out of the mart: step onto an exit warp tile (3..5,7) then DOWN
        for _ in range(12):
            st = self.read()
            if st.map_name != "ViridianCity_Mart":
                break
            st = self.walk_to(4, 7)
            if st.map_name != "ViridianCity_Mart":
                break
            st = self.trigger_warp(4, 7, "martexit")
        st = self.navigate("PalletTown_ProfessorOaksLab", "oaklab")
        if st.map_name != "PalletTown_ProfessorOaksLab":
            self.log("FAILED: could not return to lab", st)
            return 5
        st = self.clear_dialogues(max_presses=40)

        # talk to Oak (6,3) from (6,4) -> Pokedex + 5 Poke Balls
        for i in range(160):
            st = self.read()
            if st.in_battle or str(st.ui_screen).startswith("BATTLE"):
                st = self.fight_battle("oak-battle")
                continue
            party, has_dex, _b, balls = self._fact(st)
            if has_dex and balls >= 5:
                self.log("POKEDEX + BALLS confirmed", st)
                break
            if self._quiet(st):
                if (int(st.x), int(st.y)) != (6, 4):
                    st = self.walk_to(6, 4)
                    if st.in_battle or st.map_name != "PalletTown_ProfessorOaksLab":
                        continue
                if i % 4 == 0:
                    st = self.press_dir("UP", hold=5)
                st = self.tap("A")
                continue
            st = self.tap("A")
        st = self.clear_dialogues(max_presses=80)
        st = self.read()
        self.log("POST", st)
        party, has_dex, badges, balls = self._fact(st)
        if not party or not has_dex or balls < 5:
            print(f"[prologue] FAILED: party={len(party)} has_dex={has_dex} balls={balls}", flush=True)
            return 6

        # ---- Stage 3: save the first stable overworld -----------------------
        for _ in range(80):
            st = self.read()
            if self._quiet(st):
                for _j in range(6):
                    self.driver._advance_one_frame()
                st2 = self.read()
                if self._quiet(st2):
                    out.parent.mkdir(parents=True, exist_ok=True)
                    saved = self.emu.save_state(str(out))
                    self.log("SAVED", st2)
                    print(f"[prologue] saved={saved} path={out} actions={self.actions} "
                          f"elapsed={time.time() - self.t0:.1f}s "
                          f"party={[getattr(p, 'species', '?') for p in party]} "
                          f"levels={[getattr(p, 'level', 0) for p in party]} "
                          f"has_dex={has_dex} balls={balls} badges={badges}", flush=True)
                    return 0 if saved else 1
            self.tap("A")
        print("[prologue] FAILED: never reached a stable overworld to save", flush=True)
        return 7


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--sym", type=Path, required=True)
    ap.add_argument("--map-groups", type=Path, default=None)
    ap.add_argument("--seed", type=Path, required=True, help="raw new-game savestate")
    ap.add_argument("--out", type=Path, required=True, help="output post-prologue savestate")
    ap.add_argument("--workdir", type=Path, default=None)
    args = ap.parse_args()

    work = args.workdir or (args.out.parent / "_prologue_boot")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    rom = work / "leafgreen.gba"
    shutil.copyfile(args.rom, rom)
    for stale in work.glob("*.sav"):
        stale.unlink()

    sym = SymbolRegistry(args.sym if args.sym.exists() else None)
    mg = args.map_groups
    if mg is None:
        cand = ROOT / "data" / "map_groups.json"
        mg = cand if cand.exists() else None
    rom_ref = RomSpeciesRef(rom_path=rom, map_groups_path=mg, symbols=sym)
    emu = EmbeddedMGBAClient(rom_path=rom, autosave_path=None)
    decoder = FairPlayRAMDecoder(emu, rom_ref, symbols=sym)
    driver = FrameDriver(emu, decoder, V3Config())
    try:
        ok = emu.load_state(str(args.seed))
        print(f"[prologue] loaded seed {args.seed} ok={ok}", flush=True)
        if not ok:
            return 9
        runner = Prologue(emu, decoder, driver, World.load(), rom_ref)
        return runner.run(args.out)
    finally:
        try:
            driver.close()
            emu.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
