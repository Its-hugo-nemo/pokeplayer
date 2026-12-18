"""Gen 3 (Pokemon FireRed/LeafGreen) string decoder with exact variable-length 0xFC control codes."""

from __future__ import annotations

from typing import Dict, List, Optional

GEN3_CHARMAP: Dict[int, str] = {
    0x00: " ", 0x01: "À", 0x02: "Á", 0x03: "Â", 0x04: "Ç", 0x05: "È", 0x06: "É", 0x07: "Ê",
    0x08: "Ë", 0x09: "Ì", 0x0B: "Î", 0x0C: "Ï", 0x0D: "Ò", 0x0E: "Ó", 0x0F: "Ô",
    0x10: "Œ", 0x11: "Ù", 0x12: "Ú", 0x13: "Û", 0x14: "Ñ", 0x15: "ß", 0x16: "à", 0x17: "á",
    0x19: "ç", 0x1A: "è", 0x1B: "é", 0x1C: "ê", 0x1D: "ë", 0x1E: "ì", 0x20: "î", 0x21: "ï",
    0x22: "ò", 0x23: "ó", 0x24: "ô", 0x25: "œ", 0x26: "ù", 0x27: "ú", 0x28: "û", 0x29: "ñ",
    0x2A: "º", 0x2B: "ª", 0x2D: "&", 0x2E: "+",
    0x34: "Lv", 0x35: "=", 0x36: ";",
    0x51: "¿", 0x52: "¡", 0x53: "PK", 0x54: "MN",
    0xA1: "0", 0xA2: "1", 0xA3: "2", 0xA4: "3", 0xA5: "4",
    0xA6: "5", 0xA7: "6", 0xA8: "7", 0xA9: "8", 0xAA: "9",
    0xAB: "!", 0xAC: "?", 0xAD: ".", 0xAE: "-", 0xAF: "·",
    0xB0: "...", 0xB1: '"', 0xB2: '"', 0xB3: "'", 0xB4: "'",
    0xB5: "♂", 0xB6: "♀", 0xB7: "$", 0xB8: ",", 0xB9: "×",
    0xBA: "/",
    0xBB: "A", 0xBC: "B", 0xBD: "C", 0xBE: "D", 0xBF: "E", 0xC0: "F", 0xC1: "G",
    0xC2: "H", 0xC3: "I", 0xC4: "J", 0xC5: "K", 0xC6: "L", 0xC7: "M", 0xC8: "N",
    0xC9: "O", 0xCA: "P", 0xCB: "Q", 0xCC: "R", 0xCD: "S", 0xCE: "T", 0xCF: "U",
    0xD0: "V", 0xD1: "W", 0xD2: "X", 0xD3: "Y", 0xD4: "Z",
    0xD5: "a", 0xD6: "b", 0xD7: "c", 0xD8: "d", 0xD9: "e", 0xDA: "f", 0xDB: "g",
    0xDC: "h", 0xDD: "i", 0xDE: "j", 0xDF: "k", 0xE0: "l", 0xE1: "m", 0xE2: "n",
    0xE3: "o", 0xE4: "p", 0xE5: "q", 0xE6: "r", 0xE7: "s", 0xE8: "t", 0xE9: "u",
    0xEA: "v", 0xEB: "w", 0xEC: "x", 0xED: "y", 0xEE: "z",
    0xEF: "▶", 0xF0: ":",
    0xFA: " ", 0xFB: " ", 0xFE: "\n",
}

# Exact argument byte counts for Gen 3 0xFC extended control codes (pokefirered/src/string_util.c).
# Total bytes consumed = 2 (0xFC + cmd) + arg_len.
EXT_CTRL_ARG_LENGTHS: Dict[int, int] = {
    0x00: 0,  # NOP
    0x01: 1,  # COLOR
    0x02: 1,  # HIGHLIGHT
    0x03: 1,  # SHADOW
    0x04: 3,  # COLOR_HIGHLIGHT_SHADOW (fg, bg, shadow)
    0x05: 1,  # PALETTE
    0x06: 1,  # FONT
    0x07: 0,  # RESET_FONT
    0x08: 1,  # PAUSE
    0x09: 0,  # PAUSE_UNTIL_PRESS
    0x0A: 0,  # WAIT_SE
    0x0B: 2,  # PLAY_BGM (u16)
    0x0C: 1,  # ESCAPE
    0x0D: 1,  # SHIFT_RIGHT
    0x0E: 1,  # SHIFT_DOWN
    0x0F: 0,  # FILL_WINDOW
    0x10: 2,  # PLAY_SE (u16)
    0x11: 1,  # CLEAR
    0x12: 1,  # SKIP
    0x13: 1,  # CLEAR_TO
    0x14: 1,  # MIN_LETTER_SPACING
    0x15: 0,  # JPN
    0x16: 0,  # ENG
    0x17: 0,  # PAUSE_MUSIC
    0x18: 0,  # RESUME_MUSIC
}

CHAR_TO_GEN3: Dict[str, int] = {v: k for k, v in GEN3_CHARMAP.items() if len(v) == 1}


def decode_gen3_string(data: bytes) -> str:
    """Decode a Gen 3 0xFF-terminated string accurately skipping variable-length 0xFC control codes."""
    out: List[str] = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0xFF:
            break
        if b == 0xFC:
            if i + 1 >= n:
                break
            cmd = data[i + 1]
            arg_len = EXT_CTRL_ARG_LENGTHS.get(cmd, 1)
            i += 2 + arg_len
            continue
        if b == 0xFD:
            i += 2
            out.append("{VAR}")
            continue
        ch = GEN3_CHARMAP.get(b)
        if ch is not None:
            out.append(ch)
        i += 1
    return " ".join("".join(out).split())


def encode_gen3_string(text: str, max_len: Optional[int] = None) -> bytes:
    """Encode an ASCII/UTF-8 string to Gen 3 bytes terminated by 0xFF (useful for tests)."""
    out = bytearray()
    for ch in text:
        if max_len is not None and len(out) >= max_len - 1:
            break
        code = CHAR_TO_GEN3.get(ch)
        if code is not None:
            out.append(code)
    out.append(0xFF)
    return bytes(out)
