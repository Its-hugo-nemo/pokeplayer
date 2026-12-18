#!/usr/bin/env python3
"""Create a genuine fresh NEW GAME savestate for LeafGreen (offline tool).

Boots a COPY of the ROM in a directory with no ``.sav`` beside it (so mGBA
starts with blank cartridge flash), advances the title/main-menu/intro by
pressing A/START, types the default names on the two NAMING screens with the
deterministic NamingFSM, and saves an mGBA savestate at the first stable
OVERWORLD frame (player's bedroom, before any story progress).

Usage (run on the box with libmgba, e.g. rig):
    python3 tools/make_new_game_state.py \
        --rom roms/leafgreen.gba --sym pokeleafgreen_rev1.sym \
        --out state_v10_fresh/new_game.ss1
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import V3Config  # noqa: E402
from src.emulator import EmbeddedMGBAClient  # noqa: E402
from src.frame_driver import FrameDriver  # noqa: E402
from src.menu_fsms import NamingFSM  # noqa: E402
from src.ram_decoder import FairPlayRAMDecoder  # noqa: E402
from src.rom_ref import RomSpeciesRef  # noqa: E402
from src.symbols import SymbolRegistry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--sym", type=Path, required=True)
    ap.add_argument("--map-groups", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--player-name", default="ARCA")
    ap.add_argument("--rival-name", default="HUGO")
    ap.add_argument("--max-actions", type=int, default=900)
    args = ap.parse_args()

    work = args.workdir or (args.out.parent / "_newgame_boot")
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
    naming = NamingFSM(driver)

    names = [args.player_name, args.rival_name]
    naming_idx = 0
    last_sig = None
    stable = 0
    actions = 0
    t0 = time.time()
    try:
        while actions < args.max_actions:
            st = decoder.read_state()
            sig = (st.ui_screen, st.map_name, st.field_locked, (st.dialogue or "")[:24])
            if sig == last_sig:
                stable += 1
            else:
                stable = 0
                last_sig = sig
            if actions % 10 == 0 or st.ui_screen == "NAMING":
                print(f"[newgame {actions}] ui={st.ui_screen} map={st.map_name!r} "
                      f"locked={st.field_locked} dlg={(st.dialogue or '')[:40]!r}",
                      flush=True)
            if st.ui_screen == "NAMING":
                name = names[min(naming_idx, len(names) - 1)]
                res = naming.enter_name(name)
                print(f"[newgame] naming #{naming_idx+1} -> {name!r}: ok={res.ok} {res.status} "
                      f"{res.detail} ui={res.state.ui_screen}", flush=True)
                naming_idx += 1
                # let the screen finish closing
                for _ in range(30):
                    driver._advance_one_frame()
                actions += 1
                continue
            if st.ui_screen == "OVERWORLD" and not st.field_locked and st.in_game and st.map_name and not st.map_name.startswith("MAP_"):
                # Wait until the player sprite and map are stable for a few reads.
                ok, st2 = driver.wait_until(
                    lambda s: s.ui_screen == "OVERWORLD" and not s.field_locked and s.map_name == st.map_name,
                    max_frames=90, poll_every_frames=3,
                )
                args.out.parent.mkdir(parents=True, exist_ok=True)
                saved = emu.save_state(str(args.out))
                print(f"[newgame] SAVED {args.out} ok={saved} map={st2.map_name} "
                      f"pos=({getattr(st2,'x',0)},{getattr(st2,'y',0)}) "
                      f"party={len(getattr(st2, 'party', []) or [])} "
                      f"after {actions} actions / {time.time()-t0:.1f}s", flush=True)
                return 0 if saved else 1
            # Advance: A for most screens; alternate START if the screen has been
            # stuck for several presses (title screen / intro prompts).
            btn = "START" if stable >= 4 and (actions // 2) % 2 == 0 else "A"
            driver.tap_button(btn, max_frames=26)
            actions += 1
        print("[newgame] FAILED: max actions reached without reaching OVERWORLD", flush=True)
        return 2
    finally:
        try:
            driver.close()
            emu.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
