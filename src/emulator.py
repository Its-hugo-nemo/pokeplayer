"""Emulator memory bus protocol and thread-safe embedded libmgba 0.10.x client."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from PIL import Image

GBA_W = 240
GBA_H = 160

KEY_BITS: Dict[str, int] = {
    "A": 1 << 0,
    "B": 1 << 1,
    "SELECT": 1 << 2,
    "START": 1 << 3,
    "RIGHT": 1 << 4,
    "LEFT": 1 << 5,
    "UP": 1 << 6,
    "DOWN": 1 << 7,
    "R": 1 << 8,
    "L": 1 << 9,
}


from .contracts import EmulatorBus


def _find_libmgba() -> str:
    candidates = [
        "/usr/lib/x86_64-linux-gnu/libmgba.so.0.10.2",
        "/usr/lib/x86_64-linux-gnu/libmgba.so.0.10",
        "/usr/lib/libmgba.so.0.10.2",
        "/usr/lib/libmgba.so.0.10",
        "/usr/lib/libmgba.so",
        "/usr/local/lib/libmgba.so",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return ctypes.util.find_library("mgba") or candidates[0]


_LOG_FN = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_void_p,
)
_VFILE_CLOSE_FN = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)


class _MLogger(ctypes.Structure):
    _fields_ = [("log", _LOG_FN), ("filter", ctypes.c_void_p)]


class EmbeddedMGBAClient:
    """Thread-safe embedded libmgba core supporting 1x Qt timer ticking or headless stepping."""

    def __init__(
        self,
        rom_path: Path,
        autosave_path: Optional[Path] = None,
        libmgba_path: Optional[str] = None,
    ) -> None:
        self.rom_path = Path(rom_path)
        self.autosave_path = Path(autosave_path) if autosave_path else None
        self._lock = threading.RLock()
        self._lib = ctypes.CDLL(libmgba_path or _find_libmgba())

        self._noop_log = _LOG_FN(lambda *args: None)
        self._logger = _MLogger(self._noop_log, None)
        self._lib.mLogSetDefaultLogger.argtypes = [ctypes.c_void_p]
        self._lib.mLogSetDefaultLogger(ctypes.byref(self._logger))

        self._lib.mCoreFind.argtypes = [ctypes.c_char_p]
        self._lib.mCoreFind.restype = ctypes.c_void_p
        self._lib.mCoreInitConfig.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.mCoreLoadFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.mCoreLoadFile.restype = ctypes.c_bool
        self._lib.mCoreAutoloadSave.argtypes = [ctypes.c_void_p]
        self._lib.mCoreAutoloadSave.restype = ctypes.c_bool
        self._lib.mCoreGetMemoryBlock.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mCoreGetMemoryBlock.restype = ctypes.c_void_p
        self._lib.VFileOpen.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._lib.VFileOpen.restype = ctypes.c_void_p
        self._lib.mCoreSaveStateNamed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._lib.mCoreSaveStateNamed.restype = ctypes.c_bool
        self._lib.mCoreLoadStateNamed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        self._lib.mCoreLoadStateNamed.restype = ctypes.c_bool

        self._core: Optional[int] = None
        self._video_buf = (ctypes.c_uint32 * (GBA_W * GBA_H))()
        self._ewram_ptr: int = 0
        self._ewram_size: int = 0
        self._iwram_ptr: int = 0
        self._iwram_size: int = 0

        self._input_queue: Deque[Dict[str, int]] = deque()
        self._current_action: Optional[Dict[str, int]] = None
        self._manual_keys: int = 0
        self.external_ticker: bool = False  # Set True when a Qt 60 FPS QTimer owns tick_frames()

        self._init_core()

    def _init_core(self) -> None:
        rom_bytes = str(self.rom_path).encode("utf-8")
        core = self._lib.mCoreFind(rom_bytes)
        if not core:
            raise RuntimeError(f"mCoreFind failed for {self.rom_path}")

        arr = (ctypes.c_uint64 * 700).from_address(core)
        base = ctypes.cast(self._lib.mCoreFind, ctypes.c_void_p).value
        init_idx = None
        if (
            abs(arr[606] - base) < 0x2000000
            and abs(arr[607] - base) < 0x2000000
            and abs(arr[606] - arr[607]) < 0x200000
        ):
            init_idx = 606
        else:
            in_lib = [i for i in range(700) if abs(arr[i] - base) < 0x2000000]
            for k in range(len(in_lib) - 25):
                idx = in_lib[k]
                if in_lib[k + 20] - idx == 20 and idx + 28 < 700 and arr[idx + 28] != 0:
                    init_idx = idx
                    break
        if init_idx is None:
            raise RuntimeError("Could not locate mCore vtable inside libmgba")

        self._fn_init = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)(arr[init_idx + 0])
        self._fn_deinit = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(arr[init_idx + 1])
        self._fn_set_video_buf = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
        )(arr[init_idx + 8])
        self._fn_reset = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(arr[init_idx + 28])
        self._fn_run_frame = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(arr[init_idx + 29])
        self._fn_set_keys = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)(arr[init_idx + 35])
        self._fn_frame_counter = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(arr[init_idx + 39])
        self._fn_bus_read8 = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)(
            arr[init_idx + 45]
        )

        if not self._fn_init(core):
            raise RuntimeError("mCore->init() failed")

        self._fn_set_video_buf(core, self._video_buf, GBA_W)
        self._lib.mCoreInitConfig(core, None)
        if not self._lib.mCoreLoadFile(core, rom_bytes):
            self._fn_deinit(core)
            raise RuntimeError(f"mCoreLoadFile failed for {self.rom_path}")
        self._lib.mCoreAutoloadSave(core)
        self._fn_reset(core)
        # V14: reset() clears the core's video-buffer pointer; set it AFTER reset (and again
        # after load_state) so copy_frame_bytes()/screenshot()/the web stream get real pixels
        # instead of an all-black frame (which also made the vision screen check useless).
        self._fn_set_video_buf(core, self._video_buf, GBA_W)

        self._core = core
        self._refresh_memory_ptrs()
        self.tick_frames(2)
        if self.autosave_path and self.autosave_path.exists():
            self.load_state(str(self.autosave_path))

    def _refresh_memory_ptrs(self) -> None:
        if not self._core:
            return
        sz_ew = ctypes.c_size_t()
        ptr_ew = self._lib.mCoreGetMemoryBlock(self._core, 0x02000000, ctypes.byref(sz_ew))
        sz_iw = ctypes.c_size_t()
        ptr_iw = self._lib.mCoreGetMemoryBlock(self._core, 0x03000000, ctypes.byref(sz_iw))
        self._ewram_ptr = int(ptr_ew or 0)
        self._ewram_size = int(sz_ew.value or 0)
        self._iwram_ptr = int(ptr_iw or 0)
        self._iwram_size = int(sz_iw.value or 0)

    @property
    def connected(self) -> bool:
        return self._core is not None

    def close(self) -> None:
        with self._lock:
            if self._core is not None:
                try:
                    self._fn_deinit(self._core)
                finally:
                    self._core = None
                    self._ewram_ptr = 0
                    self._iwram_ptr = 0

    def set_manual_keys(self, mask: int) -> None:
        with self._lock:
            self._manual_keys = mask

    def tick_frames(self, count: int = 1) -> int:
        with self._lock:
            if self._core is None:
                return 0
            for _ in range(max(1, count)):
                if self._current_action is None and self._input_queue:
                    self._current_action = self._input_queue.popleft()
                ai_keys = 0
                if self._current_action is not None:
                    if self._current_action["hold"] > 0:
                        ai_keys = self._current_action["mask"]
                        self._current_action["hold"] -= 1
                    elif self._current_action["release"] > 0:
                        ai_keys = 0
                        self._current_action["release"] -= 1
                    else:
                        ai_keys = 0
                        self._current_action = None
                self._fn_set_keys(self._core, ai_keys | self._manual_keys)
                self._fn_run_frame(self._core)
            return int(self._fn_frame_counter(self._core))

    def copy_frame_bytes(self) -> bytes:
        with self._lock:
            return ctypes.string_at(self._video_buf, GBA_W * GBA_H * 4)

    def status(self) -> Tuple[int, bool, int]:
        with self._lock:
            if self._core is None:
                return 0, False, 0
            frame = int(self._fn_frame_counter(self._core))
            busy = self._current_action is not None or len(self._input_queue) > 0
            return frame, busy, len(self._input_queue)

    def read_bytes(self, addr: int, length: int) -> bytes:
        with self._lock:
            if self._core is None:
                raise RuntimeError("Embedded mGBA core is closed")
            if 0x02000000 <= addr < 0x02040000 and self._ewram_ptr:
                off = addr - 0x02000000
                if off + length <= self._ewram_size:
                    return ctypes.string_at(self._ewram_ptr + off, length)
            if 0x03000000 <= addr < 0x03008000 and self._iwram_ptr:
                off = addr - 0x03000000
                if off + length <= self._iwram_size:
                    return ctypes.string_at(self._iwram_ptr + off, length)
            return bytes(self._fn_bus_read8(self._core, addr + i) & 0xFF for i in range(length))

    def read_multi(self, regions: List[Tuple[int, int]]) -> List[bytes]:
        with self._lock:
            return [self.read_bytes(addr, length) for addr, length in regions]

    def press_keys(self, keys: List[str], hold_frames: int = 8, release_frames: int = 8) -> None:
        mask = 0
        for k in keys:
            mask |= KEY_BITS.get(k.upper(), 0)
        with self._lock:
            self._input_queue.append({"mask": mask, "hold": hold_frames, "release": release_frames})

    def press_button(self, button: str, hold_frames: int = 8, release_frames: int = 8, run: bool = False) -> None:
        keys = [button.upper()]
        if run and button.upper() in ("UP", "DOWN", "LEFT", "RIGHT"):
            keys.append("B")
        self.press_keys(keys, hold_frames=hold_frames, release_frames=release_frames)

    def clear_keys(self) -> None:
        with self._lock:
            self._input_queue.clear()
            self._current_action = None
            if self._core is not None:
                self._fn_set_keys(self._core, self._manual_keys)

    def screenshot(self, output_path: str) -> bool:
        raw = self.copy_frame_bytes()
        img = Image.frombytes("RGBA", (GBA_W, GBA_H), raw).convert("RGB")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        return True

    def save_state(self, output_path: str) -> bool:
        with self._lock:
            if self._core is None:
                return False
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            vf = self._lib.VFileOpen(output_path.encode("utf-8"), os.O_CREAT | os.O_TRUNC | os.O_RDWR)
            if not vf:
                return False
            try:
                return bool(self._lib.mCoreSaveStateNamed(self._core, vf, 31))
            finally:
                _VFILE_CLOSE_FN(ctypes.c_uint64.from_address(vf).value)(vf)

    def load_state(self, input_path: str) -> bool:
        with self._lock:
            if self._core is None or not Path(input_path).exists():
                return False
            vf = self._lib.VFileOpen(input_path.encode("utf-8"), os.O_RDONLY)
            if not vf:
                return False
            try:
                ok = bool(self._lib.mCoreLoadStateNamed(self._core, vf, 29))
                self._refresh_memory_ptrs()
                self._fn_set_video_buf(self._core, self._video_buf, GBA_W)
                return ok
            finally:
                _VFILE_CLOSE_FN(ctypes.c_uint64.from_address(vf).value)(vf)
