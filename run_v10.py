#!/usr/bin/env python3
"""V10 CLI launcher (deterministic runner, no LLM in the hot loop).

This file is prepared for a later cutover.  It does not start any web servers
and does not touch the v8 service or state directory by default.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from src.config import DEFAULT_MAP_GROUPS_PATH, DEFAULT_ROM_PATH, DEFAULT_SYM_PATH, V3Config
from src.emulator import EmbeddedMGBAClient
from src.frame_driver import FrameDriver
from src.ram_decoder import FairPlayRAMDecoder
from src.rom_ref import RomSpeciesRef
from src.symbols import SymbolRegistry
from src.v10.commander import Commander
from src.v10.memory import ModelMemory
from src.v10.planner import Planner
from src.v10.runner import EngineV10
from src.v10.world import World


FRAME_FPS = float(os.getenv("V10_FRAME_FPS", "15"))


def _start_frame_writer(emu, frame_png: Path, stop: threading.Event) -> threading.Thread:
    """Write frame.png at FRAME_FPS so the viewer shows live motion.

    The old loop called emu.screenshot() synchronously only inside the 0.5 s
    view block: the display refreshed twice a second and every encode paused
    the runner.  This thread copies the emulator's video buffer and replaces
    frame.png atomically 15 times a second; the runner never waits on PNG
    encoding.
    """
    import PIL.Image as _Image  # local import: only the viewer path needs PIL

    interval = 1.0 / max(1.0, FRAME_FPS)

    def _run() -> None:
        tmp = frame_png.with_name(frame_png.name + ".tmp")
        while not stop.is_set():
            t0 = time.time()
            try:
                from src.emulator import GBA_H, GBA_W
                raw = emu.copy_frame_bytes()
                img = _Image.frombytes("RGBA", (GBA_W, GBA_H), raw).convert("RGB")
                img.save(tmp, format="PNG")
                os.replace(tmp, frame_png)
            except Exception:
                pass
            dt = interval - (time.time() - t0)
            if dt > 0:
                stop.wait(dt)

    th = threading.Thread(target=_run, name="v10-frame-writer", daemon=True)
    th.start()
    return th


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
    parser.add_argument("--no-commander", action="store_true",
                        help="Disable the local-model commander (deterministic chooser; offline/tests only)")
    parser.add_argument("--commander-model", type=str,
                        default=os.getenv("V10_COMMANDER_MODEL", "qwen4-35b-a3b"))
    parser.add_argument("--commander-url", type=str,
                        default=os.getenv("V10_COMMANDER_URL", "http://127.0.0.1:11436/v1"))
    parser.add_argument("--commander-timeout", type=int,
                        default=int(os.getenv("V10_COMMANDER_TIMEOUT_SEC", "90")))
    parser.add_argument("--commander-wait", type=float,
                        default=float(os.getenv("V10_COMMANDER_WAIT_SEC", "120")))
    parser.add_argument("--commander-publish-every", type=int,
                        default=int(os.getenv("V10_COMMANDER_PUBLISH_EVERY", "10")))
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
    driver.pace_1x = True  # live runner: throttle emulator to real GBA 60 fps
    world = World.load(args.world)
    planner = Planner(world)
    memory = ModelMemory.load(args.state_dir)
    commander = None
    if not args.no_commander:
        commander = Commander(config=V3Config(), model=args.commander_model,
                              base_url=args.commander_url, timeout_sec=args.commander_timeout)
    engine = EngineV10(
        bus=emu, decoder=decoder, driver=driver, world=world, planner=planner,
        rom_ref=rom_ref, symbols=sym, state_dir=args.state_dir,
        checkpoint_every=args.checkpoint_every,
        commander=commander, memory=memory,
        commander_threaded=commander is not None,
        commander_wait_sec=args.commander_wait,
        commander_publish_every=args.commander_publish_every,
    )
    if commander is not None:
        engine.start_commander()
        print(f"[v10] commander: local model {args.commander_model} @ {args.commander_url} "
              f"decides every order (code = hands only)", flush=True)
    else:
        print("[v10] WARNING: commander disabled (--no-commander): deterministic priority chooser")
    print("[v10] Pokemon LeafGreen AI runner | model decides, code executes")
    print(f"[v10] world maps={len(world.maps)} major_trainers={len(world.major_trainers)} "
          f"obtainable={len(world.obtainable_species)}")
    frame_png = args.frame_png if args.frame_png is not None else (args.state_dir / "frame.png")
    view_json = args.state_dir / "view.json"
    frame_stop = threading.Event()
    if frame_png and not args.no_view:
        _start_frame_writer(emu, frame_png, frame_stop)
    recent = deque(maxlen=28)
    last_view = 0.0
    steps = 0
    last_cmd_sig = None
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
                    prog = getattr(st, "progression", None)
                    party_detail = []
                    for p in (getattr(st, "party", []) or []):
                        mv = list(getattr(p, "moves", []) or [])
                        pdet = {
                            "slot": int(getattr(p, "slot", 0) or 0),
                            "species": str(getattr(p, "species", "?") or "?"),
                            "species_id": int(getattr(p, "species_id", 0) or 0),
                            "nickname": str(getattr(p, "nickname", "") or ""),
                            "level": int(getattr(p, "level", 0) or 0),
                            "hp": int(getattr(p, "hp", 0) or 0),
                            "max_hp": int(getattr(p, "max_hp", 0) or 0),
                            "hp_pct": int(getattr(p, "hp_pct", 0) or 0),
                            "status": str(getattr(p, "status_code", "OK") or "OK"),
                            "moves": mv,
                            "exp_pct": int(round(100.0 * (getattr(p, "exp", 0) or 0) / (getattr(p, "exp_to_next", 0) or 1))),
                        }
                        party_detail.append(pdet)
                    battle_info = {}
                    try:
                        b = getattr(st, "battle", None)
                        if b is not None:
                            enemies = []
                            for e in (getattr(b, "visible_enemies", []) or []):
                                enemies.append({
                                    "species": str(getattr(e, "species", "") or getattr(e, "species_name", "") or "?"),
                                    "level": int(getattr(e, "level", 0) or 0),
                                    "hp_pct": int(getattr(e, "hp_pct", 0) or 0),
                                })
                            owns = []
                            for ob in (getattr(b, "own_battlers", []) or []):
                                owns.append({
                                    "slot": int(getattr(ob, "slot", 0) or 0),
                                    "species": str(getattr(ob, "species", "") or "?"),
                                    "hp": int(getattr(ob, "hp", 0) or 0),
                                    "max_hp": int(getattr(ob, "max_hp", 0) or 0),
                                })
                            battle_info = {"type": str(getattr(b, "battle_type", "") or ""),
                                           "enemies": enemies, "own": owns}
                    except Exception:
                        battle_info = {}
                    plan_mem = getattr(engine, "memory", None)
                    plan_info = {}
                    if plan_mem is not None:
                        try:
                            try:
                                from src.v10.memory import GOAL_FOCUS_MAX_SECONDS
                                _max_s = int(GOAL_FOCUS_MAX_SECONDS)
                            except Exception:
                                _max_s = 1800
                            plan_info = {"goal_focus": getattr(plan_mem, "goal_focus", ""),
                                         "goal_focus_age_seconds": int(plan_mem.goal_age_seconds()) if hasattr(plan_mem, "goal_age_seconds") else 0,
                                         "goal_focus_max_seconds": _max_s,
                                         "goal_rotation_due": bool(plan_mem.goal_rotation_due()) if hasattr(plan_mem, "goal_rotation_due") else False,
                                         "team_plan": getattr(plan_mem, "team_plan", {}) or {},
                                         "lessons": list(getattr(plan_mem, "lessons", []) or [])[-12:],
                                         "plan_version": int(getattr(plan_mem, "plan_version", 0) or 0),
                                         "updated_step": int(getattr(plan_mem, "updated_step", 0) or 0),
                                         "macro": ({row["task_key"]: row for row in plan_mem.macro_summary()} if hasattr(plan_mem, "macro_summary") else {})}
                        except Exception:
                            plan_info = {}
                    goals_info = {}
                    atlas_info = {"visited_maps": [], "total_maps": len(world.maps)}
                    dex_info = {"owned": 0, "seen": 0, "obtainable": len(world.obtainable_species)}
                    led = getattr(engine, "ledger", None)
                    if led is not None:
                        try:
                            raw_goals = led.goals(world) or {}
                            for gid, g in raw_goals.items():
                                row = {"done": bool(g.get("done")), "progress": str(g.get("progress", ""))[:160]}
                                if g.get("remaining"):
                                    row["remaining"] = [str(x) for x in g["remaining"][:8]]
                                goals_info[gid] = row
                        except Exception:
                            goals_info = {}
                        try:
                            atlas_info = {
                                "visited_maps": sorted(str(m) for m in (led.visited_maps or [])),
                                "total_maps": len(world.maps),
                                "trainers_beaten": len(getattr(led, "defeated_trainers", set()) or set()),
                                "major_trainers": len(world.major_trainers),
                            }
                            dex_info = {"owned": len(getattr(led, "owned_species", set()) or set()),
                                        "seen": len(getattr(led, "seen_species", set()) or set()),
                                        "obtainable": len(world.obtainable_species)}
                        except Exception:
                            pass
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
                        "party_detail": party_detail,
                        "dex": dex_info,
                        "goals": goals_info,
                        "plan": plan_info,
                        "atlas": atlas_info,
                        "battle": battle_info,
                        "history": [dict(r) for r in list(getattr(engine, "recent_outcomes", []) or [])],
                        "commander_history": [dict(r) for r in list(getattr(engine, "commander_history", []) or [])],
                        "commander": dict(getattr(engine, "commander_state", {}) or {}),
                        "recent": list(recent),
                    }
                    cs = view.get("commander") or {}
                    cmd_sig = (cs.get("step"), cs.get("order"), cs.get("held"), cs.get("error"))
                    if cs and cmd_sig != last_cmd_sig:
                        last_cmd_sig = cmd_sig
                        if cs.get("order"):
                            detail = ("HELD " if cs.get("held") else "chose ") + str(cs.get("order")) + \
                                     " | why: " + str(cs.get("why") or cs.get("error") or "")[:190]
                            if cs.get("team"):
                                detail += " | team: " + str(cs.get("team"))[:150]
                        else:
                            detail = "no decision: " + str(cs.get("error") or "")[:190]
                        recent.append({"step": res.step, "status": "commander", "task": "", "detail": detail})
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
        frame_stop.set()
        try:
            engine.save_persist()
        except Exception as exc:
            print(f"[v10] save_persist failed: {type(exc).__name__}: {exc}")
        try:
            engine.memory.save(args.state_dir)
        except Exception:
            pass
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
