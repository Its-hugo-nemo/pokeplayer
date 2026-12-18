"""Central runtime configuration for Pokemon LeafGreen Autonomous AI V3."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_VERSION = "v8"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ROMS_DIR = ROOT_DIR / "roms"
STATE_DIR = ROOT_DIR / "state"

DEFAULT_ROM_PATH = ROMS_DIR / "leafgreen.gba"
DEFAULT_SYM_PATH = ROOT_DIR / "pokeleafgreen_rev1.sym"
DEFAULT_MAP_GROUPS_PATH = DATA_DIR / "map_groups.json"


@dataclass(frozen=True)
class V3Config:
    """Immutable V3 configuration snapshot with environment overrides."""

    rom_path: Path = field(default_factory=lambda: Path(os.getenv("ROM_PATH", str(DEFAULT_ROM_PATH))))
    sym_path: Path = field(default_factory=lambda: Path(os.getenv("SYM_PATH", str(DEFAULT_SYM_PATH))))
    map_groups_path: Path = field(default_factory=lambda: Path(os.getenv("MAP_GROUPS_PATH", str(DEFAULT_MAP_GROUPS_PATH))))
    state_dir: Path = field(default_factory=lambda: Path(os.getenv("STATE_DIR", str(STATE_DIR))))

    # V8: system Ollama on the P4000 pair (port 11435), single resident model gemma4:12b.
    # The old v7 agent on 10.42.1.67 has been paused (takeover) so this service owns the pair.
    # One model for every role: measured 40 tok/s 100% GPU on the Pascal pair. (qwen3.5:4b
    # was tried first: its hybrid attention layers fall back to CPU on Pascal -> 13 tok/s.)
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11435"))
    # Empty fallback = disabled. V7 pointed this at a dead host and every fallback call waited 90 s.
    ollama_fallback_host: str = field(default_factory=lambda: os.getenv("OLLAMA_FALLBACK_HOST", ""))
    # Battle tactician (per-battle planning revisions): gemma4:12b.
    primary_model: str = field(default_factory=lambda: os.getenv("PRIMARY_MODEL", "gemma4:12b"))
    # V8.2: long-term thinking / main strategy (Strategist) and the stuck guard (Recovery) run on
    # the bigger Qwen4-35B-A3B already served on this box (llama.cpp server on the P5000 pair,
    # OpenAI-compatible /v1, schema-constrained JSON, thinking disabled). Executor + battle
    # executor + battle tactician stay on gemma4:12b in Ollama on the P4000 pair for speed.
    # planner_api="ollama" falls back to primary_model on the Ollama host.
    planner_api: str = field(default_factory=lambda: os.getenv("PLANNER_API", "openai"))
    planner_base_url: str = field(default_factory=lambda: os.getenv("PLANNER_BASE_URL", "http://127.0.0.1:11436/v1"))
    planner_model: str = field(default_factory=lambda: os.getenv("PLANNER_MODEL", "qwen4-35b-a3b"))
    planner_timeout_sec: int = field(default_factory=lambda: int(os.getenv("PLANNER_TIMEOUT_SEC", "300")))
    # Per-step executor: gemma4:12b at short context (only 4-bit model that is 100% GPU on Pascal).
    executor_model: str = field(default_factory=lambda: os.getenv("EXECUTOR_MODEL", "gemma4:12b"))
    # V8: ONE context size for every role. Different num_ctx per request made Ollama
    # rebuild the runner context on nearly every call (logs alternated 8192 <-> 12288).
    ollama_num_ctx: int = field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "12288")))
    executor_num_ctx: int = field(default_factory=lambda: int(os.getenv("EXECUTOR_NUM_CTX", "12288")))
    strategist_num_ctx: int = field(default_factory=lambda: int(os.getenv("STRATEGIST_NUM_CTX", "12288")))
    # V14: Supervisor situational truth: occasional or on-suspicion screenshots verified by a
    # local vision pass (gemma4:12b supports images on the Ollama host), plus code-computed mode.
    strategist_screenshot_every_steps: int = field(default_factory=lambda: int(os.getenv("STRATEGIST_SCREENSHOT_EVERY", "30")))
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "gemma4:12b"))
    vision_timeout_sec: int = 60
    vision_num_predict: int = 256
    battle_stuck_steps: int = 3
    ollama_timeout_sec: int = field(default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT_SEC", "300")))

    # Reasoning token budgets under JSON Schema. V8.3: planner roles (Qwen) get room for
    # their full analysis text instead of being cut at a couple of sentences.
    # V9/V10 supervisor/worker cadence.
    # V10: the Supervisor runs a continuous background thread (always observing + planning);
    # `strategist_every_steps`/`strategist_min_gap_steps` are legacy knobs kept for API
    # compatibility. It commits a NEW executor order only on boundary events (done/blocked,
    # explicit replace, code-side stall/lease/cooldown checks), never on every tick.
    strategist_every_steps: int = 1
    strategist_min_gap_steps: int = 1
    strategist_wait_timeout_sec: int = 90
    strategist_continuous: bool = True
    strategist_tick_sec: float = 4.0       # background monitor re-thinks at least this often (s)
    order_stall_steps: int = 4             # consecutive zero-delta executor steps -> stalled
    order_lease_steps: int = 12            # hard max steps on one order before hand-back
    order_min_dwell_steps: int = 2         # no order-kind switch before this many steps
    order_cooldown_steps: int = 30         # failed order key cooldown on same map/state
    strategist_num_predict: int = 1300
    # Hard cap on the JSON payload sent to the Qwen planner. Qwen calls are already
    # single-turn (system + fresh user payload, no chat history), but growing atlas/memory
    # fields kept raising prompt_tokens over a long run; this bounds it.
    strategist_payload_max_chars: int = field(default_factory=lambda: int(os.getenv("STRATEGIST_PAYLOAD_MAX_CHARS", "10000")))
    battle_tactician_num_predict: int = 448
    executor_num_predict: int = 128
    battle_executor_num_predict: int = 96
    recovery_num_predict: int = 1200
    # Ceiling for the truncated-JSON retry in chat_structured (schemas are bounded so
    # this should almost never be reached; a low ceiling made strategist calls fail).
    structured_retry_max_predict: int = 1536

    # V8 loop control: deterministic progress ledger + recovery cooldown
    recovery_cooldown_steps: int = 4
    stuck_soft_steps: int = 40   # no durable progress this long -> reset plan, masks, guard notes
    stuck_hard_steps: int = 90   # still stuck -> reset plan/order; NEVER reload the game unless below is true
    stuck_hard_rollback: bool = False  # V15: loading an old save hides real progress/heal and loops deaths

    # 1x pacing (60 FPS) with exact Gen 3 tile timing
    target_fps: int = 60
    walk_hold_frames: int = 12
    walk_release_frames: int = 4
    ledge_wait_frames: int = 40
    tap_hold_frames: int = 5
    tap_release_frames: int = 7
    real_time_1x: bool = True

    # Strict 15x10 GBA Fog-of-War viewport radius around player sprite (240x160)
    viewport_dx_min: int = -7
    viewport_dx_max: int = 7
    viewport_dy_min: int = -4
    viewport_dy_max: int = 5

    # Fair-play & autonomy invariants
    strict_fair_play: bool = True
    strict_fog_of_war: bool = True
    free_starter_and_naming: bool = True

    @property
    def autosave_path(self) -> Path:
        return self.state_dir / "autosave.ss1"

    @property
    def atlas_path(self) -> Path:
        return self.state_dir / "world_atlas.json"

    @property
    def memory_path(self) -> Path:
        return self.state_dir / "memory_v3.json"

    @property
    def campaign_memory_path(self) -> Path:
        return self.memory_path

    @property
    def llm_metrics_path(self) -> Path:
        return self.state_dir / "llm_metrics.jsonl"


# Compatibility alias for shared low-level hardware/ROM/RAM decoders
V2Config = V3Config
