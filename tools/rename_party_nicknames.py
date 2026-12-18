#!/usr/bin/env python3
"""Offline: give bad party nicknames a computer-themed name in a savestate.

Gen 3 stores the nickname at offset 0x08 (10 bytes, 0xFF padded) of the 100-byte
party Pokemon struct, OUTSIDE the encrypted 48-byte data block, so no checksum
recompute is needed.  Used once to fix the AAAAAAAAAA / "Edrd" / ".ae" names
typed by the old open-loop NamingFSM (and the prologue's blind A taps).

Usage: rename_party_nicknames.py <in.ss1> <out.ss1> [--slot N=Name ...]
       Without --slot, any nickname that is not a computer-themed name is
       replaced by the next unused COMPUTER_NICKNAMES entry.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.charset import encode_gen3_string
from src.emulator import EmbeddedMGBAClient
from src.nicknames import COMPUTER_NICKNAMES, normalize_name
from src.ram_decoder import FairPlayRAMDecoder
from src.rom_ref import RomSpeciesRef
from src.symbols import SymbolRegistry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("savestate")
    ap.add_argument("out")
    ap.add_argument("--slot", action="append", default=[], help="N=Name override")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sym = SymbolRegistry(root / "pokeleafgreen_rev1.sym")
    ref = RomSpeciesRef(rom_path=root / "roms/leafgreen.gba",
                        map_groups_path=root / "data/map_groups.json", symbols=sym)
    emu = EmbeddedMGBAClient(rom_path=root / "roms/leafgreen.gba", autosave_path=Path(args.savestate))
    dec = FairPlayRAMDecoder(emu, ref, symbols=sym)
    st = dec.read_state()
    party_addr = sym.addr("gPlayerParty")
    valid = {normalize_name(n) for n in COMPUTER_NICKNAMES}
    used = {normalize_name(p.nickname) for p in st.party}
    overrides = {}
    for item in args.slot:
        k, _, v = item.partition("=")
        overrides[int(k)] = v
    pool = list(COMPUTER_NICKNAMES)
    changed = 0
    for idx, mon in enumerate(st.party):
        old = str(mon.nickname or "")
        new = overrides.get(idx + 1)
        if new is None:
            if normalize_name(old) in valid:
                continue
            new = next((n for n in pool if normalize_name(n) not in used), None)
            if new is None:
                continue
        used.add(normalize_name(new))
        raw = encode_gen3_string(new)
        raw = raw + b"\xff" * (10 - len(raw))
        raw = raw[:10]
        addr = party_addr + idx * 100 + 8
        off = addr - 0x02000000
        if not emu._ewram_ptr or off < 0:
            print(f"slot {idx + 1}: gPlayerParty not in EWRAM?")
            return 2
        ctypes.memmove(emu._ewram_ptr + off, raw, 10)
        print(f"slot {idx + 1}: {old!r} -> {new!r}")
        changed += 1
        # update in-RAM state too so the verification below sees it
    if changed and not emu.save_state(args.out):
        print("save_state failed")
        return 3
    emu.close() if hasattr(emu, "close") else None

    chk = EmbeddedMGBAClient(rom_path=root / "roms/leafgreen.gba", autosave_path=Path(args.out))
    st2 = FairPlayRAMDecoder(chk, ref, symbols=sym).read_state()
    print("verify:", [(p.species, repr(p.nickname)) for p in st2.party])
    chk.close() if hasattr(chk, "close") else None
    return 0 if changed else 1


if __name__ == "__main__":
    raise SystemExit(main())
