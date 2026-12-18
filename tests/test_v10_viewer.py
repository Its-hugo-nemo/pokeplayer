"""V10 monitor viewer: both monitors (display + inspection) payloads and assets."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib.util
_spec = importlib.util.spec_from_file_location("v10_viewer", str(ROOT / "tools" / "v10_viewer.py"))
_v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v)
ViewerCore, DISPLAY_PAGE, INSPECT_PAGE = _v.ViewerCore, _v.DISPLAY_PAGE, _v.INSPECT_PAGE


def _core(tmp_path):
    ts = time.time()
    view = {
        "ts": "2026-12-18T17:00:00Z", "step": 42, "status": "running", "task": "catch map=Route2, species_id=13",
        "detail": "searching", "map": "Route2", "x": 12, "y": 56, "ui": "OVERWORLD", "in_battle": False,
        "dialogue": "", "money": 3000, "badges": ["Boulder"],
        "party": [{"species": "Squirtle", "level": 6, "hp": 11, "max_hp": 22}],
        "party_detail": [{"slot": 1, "species": "Squirtle", "species_id": 7, "nickname": "Squirtle",
                          "level": 6, "hp": 11, "max_hp": 22, "hp_pct": 50, "status": "OK",
                          "moves": ["Tackle", "Tail Whip"], "exp_pct": 10}],
        "dex": {"owned": 1, "seen": 3, "obtainable": 154},
        "goals": {"all_gym_badges": {"done": False, "progress": "0/8"}},
        "plan": {"goal_focus": "all_gym_badges", "team_plan": {"summary": "Squirtle lead", "lead_slot": 0,
                                                                "targets": [{"species_id": 16, "role": "lead"}]},
                 "lessons": [{"id": 1, "text": "Train to L14", "evidence_step": 10, "expires_step": 210,
                              "bind_kind": "level", "bind_value": 14}],
                 "plan_version": 3, "updated_step": 40,
                 "macro": {"catch(map=Route2,species_id=13)": {"attempts": 2, "no_progress": 1, "last_step": 41,
                                                              "outcome": "ok", "reason": ""}}},
        "atlas": {"visited_maps": ["PalletTown", "Route1", "Route2"], "total_maps": 425,
                  "trainers_beaten": 0, "major_trainers": 15},
        "battle": {}, "history": [{"step": 41, "event": "commander_decision", "order": "explore(map=Route2)",
                                   "why": "here", "held": False, "ts": ts}],
        "commander_history": [
            {"step": 1, "ts": ts - 30, "order": "explore(map=PalletTown)", "why": "fresh start",
             "team": "Squirtle only", "loss_review": "", "ok": True, "held": False, "error": "",
             "model": "qwen4-35b-a3b", "latency_ms": 900, "plan_version": 1, "patch_errors": []},
            {"step": 42, "ts": ts, "order": "catch(map=Route2,species_id=13)", "why": "second mon",
             "team": "catch Caterpie", "loss_review": "", "ok": True, "held": False, "error": "",
             "model": "qwen4-35b-a3b", "latency_ms": 1200, "plan_version": 3, "patch_errors": []},
        ],
        "commander": {"order": "catch(map=Route2,species_id=13)", "why": "second mon", "team": "catch Caterpie",
                      "loss_review": "", "ok": True, "held": False, "error": "", "model": "qwen4-35b-a3b",
                      "latency_ms": 1200, "step": 42, "plan_version": 3, "goal_focus": "all_gym_badges",
                      "patch_applied": True, "patch_errors": [], "context_version": 4},
        "recent": [],
    }
    sd = tmp_path
    (sd / "view.json").write_text(json.dumps(view))
    (sd / "v10_plan.json").write_text(json.dumps({"goal_focus": "all_gym_badges", "plan_version": 3}))
    (sd / "v10_ledger.json").write_text(json.dumps({"visited_maps": ["Route2"]}))
    (sd / "v10.log").write_text("line1\n[v10 commander] chose explore(map=Route2)\n")
    return ViewerCore(sd)


def test_display_monitor_payload_matches_v8_stream_schema(tmp_path):
    core = _core(tmp_path)
    st = core.display_state()
    assert "<b>Route2</b>" in st["status"] and "step 42" in st["status"]
    assert "qwen4-35b-a3b" in st["status"]
    assert "Boulder" in st["status"]
    assert st["party"][0]["species_id"] == 7 and st["party"][0]["pct"] == 50
    assert st["party"][0]["moves"] == "Tackle Tail Whip"
    ids = [c["id"] for c in st["chat"]]
    assert len(st["chat"]) == 2 and ids == sorted(ids) and ids[-1] > ids[0]
    assert "catch(map=Route2,species_id=13)" in st["chat"][-1]["msg"]
    assert "why: second mon" in st["chat"][-1]["msg"]
    assert st["takeover"] is False


def test_inspection_monitor_payload_and_assets(tmp_path):
    core = _core(tmp_path)
    ins = core.inspect_state()
    assert ins["view"]["step"] == 42
    assert ins["log_tail"] and "commander" in ins["log_tail"][-1]
    assert ins["species_names"].get("16") == "PIDGEY"
    svg = core.minimap_svg("current").decode()
    assert svg.startswith("<svg") and "Route2" in svg
    atlas = core.minimap_svg("atlas").decode()
    assert "visited 3 / 425" in atlas
    raw = core.read_raw("v10_plan.json")
    assert json.loads(raw)["plan_version"] == 3
    assert core.read_raw("../etc/passwd") == "not allowed"


def test_pages_reference_both_monitor_endpoints():
    assert "/state.json" in DISPLAY_PAGE and "/minimap.svg" in DISPLAY_PAGE and "/sprite/" in DISPLAY_PAGE
    assert "/api/state" in INSPECT_PAGE and "/api/minimap.svg" in INSPECT_PAGE and "/api/raw" in INSPECT_PAGE
    assert "Commander Reasoning" in INSPECT_PAGE and "Observer" in INSPECT_PAGE
