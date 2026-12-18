"""Computer-themed nicknames for caught Pokemon.

Barrett's rule: any Pokemon the agent catches gets a real computer-related word as
its nickname (not random letters, not the species name).  Names fit the Gen 3
nickname entry grid (ASCII letters only, <= 7 characters) and are picked
deterministically so the same state never yields two different names.
"""

from __future__ import annotations

from typing import Any, Iterable

MAX_NICKNAME_LEN = 7

# Every entry is one real computer/hardware/software word, <= 7 letters, A-Z only.
COMPUTER_NICKNAMES = (
    "Kernel", "Pixel", "Modem", "Binary", "Socket", "Packet", "Router", "Server",
    "Syntax", "Python", "Daemon", "Cursor", "Driver", "Engine", "Cache", "Buffer",
    "Thread", "Vector", "Matrix", "Opcode", "Parser", "Qubit", "Reboot", "Runtime",
    "Scanner", "Silicon", "Storage", "Gateway", "Console", "Desktop", "Compile",
    "Integer", "Monitor", "Network", "Printer", "Program", "Raster", "Refresh",
    "Session", "Speaker", "Virtual", "Update", "Cipher", "Cookie",
    "Memory", "Analog", "Bit", "Byte", "Chip", "Core", "Data", "Disk",
    "Edge", "File", "Flux", "Host", "Icon", "Java", "Link", "Loop", "Node", "Null",
    "Port", "Root", "Ruby", "Rust", "Shell", "Sudo", "Sync", "Unix", "User", "Wiki",
    "Wire", "Bios", "Boot", "Code", "Dash", "Deck", "Dump", "Fork", "Hash", "Hex",
    "Json", "Lisp", "Load", "Lock", "Macro", "Mips", "Nano", "Octal", "Patch",
    "Ping", "Plug", "Poll", "Proc", "Push", "Query", "Queue", "Regex", "Reset",
    "Robot", "Route", "Scope", "Slack", "Spark", "Stack", "State", "Swift", "Table",
    "Token", "Trace", "Tuple", "Value", "Virus", "Wifi", "Xerox", "Zoom", "Acid",
    "Atom", "Baud", "Beta", "Cmos", "Cron", "Dram", "Edit", "Exec", "Font", "Giga",
    "Grid", "Init", "Kilo", "Lamp", "Laser", "Mega", "Midi", "Mode", "Mux", "Nibble",
    "Over", "Pipe", "Plan", "Read", "Rect", "Rom", "Save", "Scan", "Seed", "Sram",
    "Stat", "Swap", "Tape", "Term", "Test", "Tile", "True", "Unit", "Void", "Xor",
)

# Collapse duplicates while keeping first-seen order.
_SEEN: set[str] = set()
_UNIQUE_NAMES: list[str] = []
for _n in COMPUTER_NICKNAMES:
    if _n and _n.isalpha() and 2 <= len(_n) <= MAX_NICKNAME_LEN and _n.lower() not in _SEEN:
        _SEEN.add(_n.lower())
        _UNIQUE_NAMES.append(_n)


def normalize_name(name: str) -> str:
    return "".join(ch for ch in str(name or "") if ch.isalnum()).lower()


def pick_computer_nickname(used: Iterable[str] = (), seed: int = 0) -> str:
    """Return the next computer-related nickname not already used (deterministic).

    `used` is every nickname/species currently owned (party + PC boxes + any name
    already handed out).  `seed` only rotates the starting point so consecutive
    catches do not walk the list in dictionary order.
    """
    used_norm = {normalize_name(u) for u in used if u}
    pool = _UNIQUE_NAMES
    n = len(pool)
    start = abs(int(seed)) % n
    for step in range(n):
        cand = pool[(start + step) % n]
        if normalize_name(cand) not in used_norm:
            return cand
    # Pool exhausted (over 150 owned mons): fall back to a numbered name.
    for i in range(2, 100):
        cand = f"{pool[start % n][:MAX_NICKNAME_LEN - len(str(i))]}{i}"
        if normalize_name(cand) not in used_norm:
            return cand
    return pool[start % n]


def used_names_from_state(state: Any) -> list[str]:
    """Collect every nickname/species already owned so the picker never repeats."""
    used: list[str] = []
    for p in getattr(state, "party", []) or []:
        used.append(getattr(p, "nickname", "") or "")
        used.append(getattr(p, "species", "") or "")
    for mons in (getattr(state, "pc_boxes", {}) or {}).values():
        for bm in mons or []:
            used.append(getattr(bm, "nickname", "") or "")
            used.append(getattr(bm, "species", "") or "")
    return used
