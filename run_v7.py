#!/usr/bin/env python3
"""Primary CLI launcher for Pokemon LeafGreen Autonomous AI V3 (1x pacing + GBNF)."""

from __future__ import annotations

import argparse
import shutil
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from src.config import DEFAULT_MAP_GROUPS_PATH, DEFAULT_ROM_PATH, DEFAULT_SYM_PATH, STATE_DIR, V3Config
from src.emulator import EmbeddedMGBAClient
from src.engine_v3 import AgentEngineV3
from src.llm_client import CognitiveRouterV3, OllamaClientV3
from src.rom_ref import RomSpeciesRef
from src.symbols import SymbolRegistry
from src.web_server import FrameCache, start_web_servers


def prepare_fresh_save(state_dir: Path, rom_path: Path, wipe_sram: bool = True) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    mon_cfg = state_dir / "kiosk_monitor.txt"
    mon_data = mon_cfg.read_text(encoding="utf-8") if mon_cfg.exists() else None
    if state_dir.exists() and any(state_dir.iterdir()):
        backup = state_dir.parent / f"state_backup_{ts}"
        shutil.move(str(state_dir), str(backup))
        print(f"[v3] Backed up previous state/ -> {backup}")
    state_dir.mkdir(parents=True, exist_ok=True)
    if mon_data is not None:
        (state_dir / "kiosk_monitor.txt").write_text(mon_data, encoding="utf-8")

    if wipe_sram:
        sav_path = rom_path.with_suffix(".sav")
        if sav_path.exists():
            sav_bak = state_dir.parent / f"{sav_path.name}.backup_{ts}"
            shutil.move(str(sav_path), str(sav_bak))
            print(f"[v3] Backed up previous SRAM {sav_path.name} -> {sav_bak}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pokemon LeafGreen Autonomous AI V3 at 1x pacing.")
    parser.add_argument("--rom", type=Path, default=DEFAULT_ROM_PATH)
    parser.add_argument("--sym", type=Path, default=DEFAULT_SYM_PATH)
    parser.add_argument("--state-dir", type=Path, default=STATE_DIR)
    parser.add_argument("--ollama-host", type=str, default="http://10.42.1.233:11435")
    parser.add_argument("--model", type=str, default="gemma4:12b")
    parser.add_argument("--stream-port", type=int, default=8780)
    parser.add_argument("--ui-port", type=int, default=8770)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--step-limit", type=int, default=0)
    args = parser.parse_args()

    if not args.rom.exists():
        print(f"[v3] ERROR: ROM not found at {args.rom}", file=sys.stderr)
        return 2

    if args.fresh:
        prepare_fresh_save(args.state_dir, args.rom, wipe_sram=True)
    else:
        args.state_dir.mkdir(parents=True, exist_ok=True)

    cfg = V3Config(
        rom_path=args.rom,
        sym_path=args.sym,
        map_groups_path=DEFAULT_MAP_GROUPS_PATH,
        state_dir=args.state_dir,
        ollama_host=args.ollama_host,
        primary_model=args.model,
        executor_model=args.model,
    )

    ollama = OllamaClientV3(cfg)
    ok, _models, status_msg = ollama.check_health()
    print(f"[v3] Ollama health: {status_msg} | target model={cfg.primary_model} (GBNF JSON Schema ON)")
    if not ok:
        print("[v3] WARNING: Ollama unreachable at startup; will retry during loop.", file=sys.stderr)

    sym = SymbolRegistry(cfg.sym_path if cfg.sym_path.exists() else None)
    rom_ref = RomSpeciesRef(rom_path=cfg.rom_path, map_groups_path=cfg.map_groups_path, symbols=sym)
    emu = EmbeddedMGBAClient(
        rom_path=cfg.rom_path,
        autosave_path=None if args.fresh else cfg.autosave_path,
    )
    emu.external_ticker = True

    engine = AgentEngineV3(
        bus=emu,
        config=cfg,
        rom_ref=rom_ref,
        router=CognitiveRouterV3(ollama, cfg),
    )
    frame_cache = FrameCache()
    srv_stream, srv_ui = start_web_servers(engine, frame_cache, args.stream_port, args.ui_port)
    print(f"[v3] Lobby Stream: http://0.0.0.0:{args.stream_port}/ | Read-Only Observer: http://0.0.0.0:{args.ui_port}/")

    stop_event = threading.Event()

    def _on_signal(_sig: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def _ticker_loop() -> None:
        frame_dt = 1.0 / max(1, cfg.target_fps)
        n = 0
        next_t = time.perf_counter()
        while not stop_event.is_set():
            emu.tick_frames(1)
            n += 1
            if n % 4 == 0:
                frame_cache.update_from_rgba(emu.copy_frame_bytes())
            next_t += frame_dt
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

    ticker_thread = threading.Thread(target=_ticker_loop, daemon=True, name="v3-1x-ticker")
    ticker_thread.start()

    print("[v3] AgentEngineV3 started at 1x pacing.")
    try:
        while not stop_event.is_set():
            if engine.paused and not engine.single_step_requested:
                time.sleep(0.1)
                continue
            if engine.single_step_requested:
                engine.single_step_requested = False
            try:
                out = engine.step_once()
                print(f"[v3 step {out.get('step')}] {out.get('tool', out.get('error'))}: {out.get('summary', '')}")
            except Exception as exc:
                traceback.print_exc()
                engine.log_chat("error", f"Step exception ({type(exc).__name__}): {exc}")
                time.sleep(1.0)
                continue
            if args.step_limit > 0 and engine.step_count >= args.step_limit:
                break
            time.sleep(0.05)
    finally:
        stop_event.set()
        ticker_thread.join(timeout=2.0)
        srv_stream.shutdown()
        srv_ui.shutdown()
        engine.close()
        emu.close()
        print("[v3] Shutdown complete; state persisted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
