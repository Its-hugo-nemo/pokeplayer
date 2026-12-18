#!/usr/bin/env python3
"""Capture battle-entry savestates for the V10 replay corpus (P0/P2).

Runs an OFFLINE EngineV10 (deterministic runner, no LLM) on a copy of an
overworld savestate and saves the mGBA savestate at the first stable
``BATTLE_ACTION`` frame (before any menu input) of every battle the runner
enters.  The runner supplies real variety: wild and trainer battles on its
route as it trains/heals/fights with the deterministic policy.

The live bot service is never touched: ``--autosave`` is copied to a scratch
path before loading.  Determinism: identical savestate + identical inputs replay
identical fights because the RNG lives inside the savestate.

Usage (on the box with libmgba):
    python3 tools/capture_battle_states.py --autosave state_tools/autosave_live.ss1 \
        --rom roms/leafgreen.gba --sym pokeleafgreen_rev1.sym \
        --out-dir tests/fixtures/battle_start --count 25
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import V3Config  # noqa: E402
from src.emulator import EmbeddedMGBAClient  # noqa: E402
from src.frame_driver import FrameDriver  # noqa: E402
from src.ram_decoder import FairPlayRAMDecoder  # noqa: E402
from src.rom_ref import RomSpeciesRef  # noqa: E402
from src.symbols import SymbolRegistry  # noqa: E402
from src.v10.runner import EngineV10  # noqa: E402
from src.v10.world import World  # noqa: E402


def _battle_meta(st: Any, cid: int) -> Dict[str, Any]:
    """Capture metadata: everything the outcome-tier replay needs to label it."""
    b = st.battle
    enemies: List[Dict[str, Any]] = []
    if b is not None:
        for e in (getattr(b, "visible_enemies", None) or []):
            enemies.append({
                "species_id": int(getattr(e, "species_id", 0) or 0),
                "level": int(getattr(e, "level", 0) or 0),
                "hp_pct": int(getattr(e, "hp_pct", 0) or 0),
                "status": str(getattr(e, "status_code", "") or ""),
            })
    return {
        "id": f"battle_{cid:02d}",
        "savestate": f"battle_{cid:02d}.ss1",
        "kind": "battle_start",
        "ui_screen": st.ui_screen,
        "map": st.map_name,
        "pos": [int(st.x), int(st.y)],
        "battle_type": str(getattr(b, "battle_type", "") or ""),
        "is_trainer": str(getattr(b, "battle_type", "") or "") == "TRAINER",
        "enemies": enemies,
        "party": [
            {"slot": int(p.slot), "species_id": int(p.species_id),
             "species": str(p.species), "level": int(p.level),
             "hp": int(p.hp), "max_hp": int(p.max_hp)}
            for p in st.party
        ],
        "own_active_slots": list(getattr(b, "active_own_slots", []) or []) if b is not None else [],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, default=ROOT / "roms" / "leafgreen.gba")
    ap.add_argument("--sym", type=Path, default=ROOT / "pokeleafgreen_rev1.sym")
    ap.add_argument("--autosave", type=Path, required=True)
    ap.add_argument("--world", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "tests" / "fixtures" / "battle_start")
    ap.add_argument("--count", type=int, default=25)
    ap.add_argument("--max-ticks", type=int, default=3000)
    ap.add_argument("--time-limit-sec", type=float, default=1500.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scratch = args.out_dir / "_autosave_copy.ss1"
    shutil.copyfile(args.autosave, scratch)

    sym = SymbolRegistry(args.sym if args.sym.exists() else None)
    rom_ref = RomSpeciesRef(rom_path=args.rom, map_groups_path=ROOT / "data" / "map_groups.json", symbols=sym)
    emu = EmbeddedMGBAClient(rom_path=args.rom, autosave_path=scratch)
    decoder = FairPlayRAMDecoder(emu, rom_ref, symbols=sym)
    driver = FrameDriver(emu, decoder, dataclasses.replace(V3Config(), rom_path=args.rom, sym_path=args.sym))
    world = World.load(args.world)
    engine = EngineV10(
        bus=emu, decoder=decoder, driver=driver, world=world,
        rom_ref=rom_ref, symbols=sym, state_dir=None,
    )

    index_path = args.out_dir / "index.json"
    entries: List[Dict[str, Any]] = []
    if index_path.exists():
        try:
            entries = list(json.loads(index_path.read_text()))
        except Exception:
            entries = []
    entries = [e for e in entries if (args.out_dir / str(e.get("savestate") or "")).exists()]

    captured = len(entries)
    started = time.time()
    in_encounter = False
    print(f"[capture] start captured={captured} target={args.count} out={args.out_dir}", flush=True)

    ticks = 0
    while captured < args.count and ticks < args.max_ticks:
        if time.time() - started > args.time_limit_sec:
            print("[capture] time limit reached", flush=True)
            break
        res = engine.tick()
        ticks += 1
        st = decoder.read_state()
        # Workaround for locked overworld dialogue: the runner pauses on a
        # repeated state; press A to clear narration so the walk/battle resumes.
        if res.status in ("stalled", "blocked") or (st.ui_screen != "OVERWORLD" and not st.in_battle):
            for _ in range(3):
                if st.in_battle:
                    break
                driver.tap_button("A", max_frames=40)
                st = decoder.read_state()
                if st.in_battle or (st.ui_screen == "OVERWORLD" and not st.field_locked):
                    break
        if not st.in_battle:
            in_encounter = False
        else:
            # Capture at the first stable BATTLE_ACTION frame of each encounter.
            if not in_encounter and st.ui_screen == "BATTLE_ACTION":
                stable = True
                for _ in range(2):
                    check = decoder.read_state()
                    if not (check.in_battle and check.ui_screen == "BATTLE_ACTION"):
                        stable = False
                        break
                if stable:
                    in_encounter = True
                    cid = captured
                    ss_path = args.out_dir / f"battle_{cid:02d}.ss1"
                    if emu.save_state(str(ss_path)):
                        meta = _battle_meta(st, cid)
                        entries.append(meta)
                        index_path.write_text(json.dumps(entries, indent=1))
                        captured += 1
                        print(f"[capture] saved {ss_path.name} step={res.step} task={res.task} "
                              f"map={meta['map']} type={meta['battle_type']} enemy={meta['enemies'][:1]}",
                              flush=True)
                        if captured >= args.count:
                            break
                    else:
                        print(f"[capture] save_state failed for {ss_path}", flush=True)
                        break
        if ticks % 25 == 0:
            print(f"[capture] tick={ticks} step={res.step} status={res.status} task={res.task} "
                  f"detail={res.detail[:80]}", flush=True)

    print(f"[capture] done captured={captured} ticks={ticks} elapsed={time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
