#!/usr/bin/env python3
"""V10 CLI launcher (deterministic runner, no LLM in the hot loop).

This file is prepared for a later cutover.  It does not start any web servers
and does not touch the v8 service or state directory by default.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.config import DEFAULT_MAP_GROUPS_PATH, DEFAULT_ROM_PATH, DEFAULT_SYM_PATH, V3Config
from src.emulator import EmbeddedMGBAClient
from src.frame_driver import FrameDriver
from src.ram_decoder import FairPlayRAMDecoder
from src.rom_ref import RomSpeciesRef
from src.symbols import SymbolRegistry
from src.v10.planner import Planner
from src.v10.runner import EngineV10
from src.v10.world import World


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pokemon LeafGreen V10 deterministic runner.")
    parser.add_argument("--rom", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym", type=Path, default=DEFAULT_SYM_PATH)
    parser.add_argument("--state-dir", type=Path, default=Path("state_v10"))
    parser.add_argument("--world", type=Path, default=None)
    parser.add_argument("--autosave", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=120)
    parser.add_argument("--step-limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true",
                        help="Load the newest checkpoint savestate if present")
    args = parser.parse_args()

    if not args.rom.exists():
        print(f"[v10] ERROR: ROM not found at {args.rom}", file=sys.stderr)
        return 2
    args.state_dir.mkdir(parents=True, exist_ok=True)
    sym = SymbolRegistry(args.sym if args.sym.exists() else None)
    rom_ref = RomSpeciesRef(rom_path=args.rom, map_groups_path=DEFAULT_MAP_GROUPS_PATH, symbols=sym)
    autosave = args.autosave if args.autosave else None
    if autosave is None and args.resume:
        ck = args.state_dir / "checkpoints" / "latest.json"
        if ck.exists():
            try:
                meta = json.loads(ck.read_text())
                if meta.get("savestate") and Path(meta["savestate"]).exists():
                    autosave = Path(meta["savestate"])
                    print(f"[v10] Resuming from checkpoint {autosave}")
            except Exception:
                pass
    emu = EmbeddedMGBAClient(rom_path=args.rom, autosave_path=autosave)
    decoder = FairPlayRAMDecoder(emu, rom_ref, symbols=sym)
    driver = FrameDriver(emu, decoder, V3Config())
    world = World.load(args.world)
    planner = Planner(world)
    engine = EngineV10(
        bus=emu, decoder=decoder, driver=driver, world=world, planner=planner,
        rom_ref=rom_ref, symbols=sym, state_dir=args.state_dir,
        checkpoint_every=args.checkpoint_every,
    )
    print("[v10] Pokemon LeafGreen deterministic runner | no LLM in hot loop")
    print(f"[v10] world maps={len(world.maps)} major_trainers={len(world.major_trainers)} "
          f"obtainable={len(world.obtainable_species)}")
    steps = 0
    try:
        while True:
            res = engine.tick()
            if res.status != "idle" or res.action_key != "idle":
                print(f"[v10 step {res.step}] {res.task or '-'} -> {res.status}: {res.detail}")
            steps += 1
            if args.step_limit and steps >= args.step_limit:
                break
            if res.status == "idle":
                time.sleep(0.25)
    except KeyboardInterrupt:
        print("[v10] interrupted")
    finally:
        engine.save_persist()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
