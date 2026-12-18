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
from collections import deque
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
    parser.add_argument("--frame-png", type=Path, default=None,
                        help="Viewer screenshot path (default <state-dir>/frame.png)")
    parser.add_argument("--no-view", action="store_true",
                        help="Do not write the viewer frame/view json")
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
    frame_png = args.frame_png if args.frame_png is not None else (args.state_dir / "frame.png")
    view_json = args.state_dir / "view.json"
    recent = deque(maxlen=28)
    last_view = 0.0
    steps = 0
    try:
        while True:
            res = engine.tick()
            if res.status != "idle" or res.action_key != "idle":
                print(f"[v10 step {res.step}] {res.task or '-'} -> {res.status}: {res.detail}")
                recent.append({"step": res.step, "status": res.status, "task": res.task or "",
                               "detail": res.detail})
            steps += 1
            now = time.time()
            if not args.no_view and now - last_view >= 0.5:
                last_view = now
                try:
                    st = engine.decoder.read_state()
                    if frame_png:
                        emu.screenshot(str(frame_png))
                    prog = getattr(st, "progression", None)
                    view = {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                        "step": res.step, "status": res.status, "task": res.task or "",
                        "detail": res.detail, "action_key": res.action_key,
                        "map": getattr(st, "map_name", "") or "",
                        "x": int(getattr(st, "x", 0) or 0), "y": int(getattr(st, "y", 0) or 0),
                        "ui": getattr(st, "ui_screen", "") or "",
                        "in_battle": bool(getattr(st, "in_battle", False)),
                        "dialogue": getattr(st, "dialogue", "") or "",
                        "money": int(getattr(prog, "money", 0) or 0) if prog is not None else 0,
                        "badges": list(getattr(prog, "badges", []) or []) if prog is not None else [],
                        "party": [{"species": getattr(p, "species", "?"), "level": int(getattr(p, "level", 0) or 0),
                                   "hp": int(getattr(p, "hp", 0) or 0), "max_hp": int(getattr(p, "max_hp", 0) or 0)}
                                  for p in (getattr(st, "party", []) or [])],
                        "recent": list(recent),
                    }
                    tmp = view_json.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(view))
                    tmp.replace(view_json)
                except Exception as exc:  # viewer export must never stop the bot
                    recent.append({"step": res.step, "status": "viewerr", "task": "",
                                   "detail": f"view: {type(exc).__name__}: {exc}"})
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
