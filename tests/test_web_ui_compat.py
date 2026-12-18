"""Tests verifying V3 keeps :8780 lobby stream UI verbatim and :8770 strictly read-only."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from src.config import V3Config
from src.engine_v3 import AgentEngineV3
from src.llm_client import CognitiveRouterV3, LLMCallResult, OllamaClientV3
from src.symbols import SymbolRegistry
from src.web_server import FrameCache, start_web_servers
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class StubRouterV3(CognitiveRouterV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(OllamaClientV3(cfg), cfg)

    def run_campaign_strategist(self, payload):
        return LLMCallResult(True, {"analysis": "Explore", "prep_needed": False, "campaign_goal": {"objective": "Explore", "target_map": "PalletTown"}, "prep_goal": None, "roster_plan": None, "notebook_ops": {"add": [], "remove": []}, "tactical_advice": "Explore"}, "{}", "", 10, 50.0, "stub", 100, False)

    def run_tactical_executor(self, payload, registry, screenshot_path=None, temperature=0.15):
        first_tool = next(iter(registry.specs.keys()))
        spec = registry.specs[first_tool]
        act = {"tool": first_tool}
        for k, ps in spec.json_schema.get("properties", {}).items():
            if k == "tool":
                continue
            if "enum" in ps and ps["enum"]:
                act[k] = ps["enum"][0]
        return act, LLMCallResult(True, {"analysis": "ok", "note": None}, "{}", "", 5, 50.0, "stub", 50, False)


class TestWebUICompatV3(unittest.TestCase):
    def test_8780_lobby_stream_and_8770_readonly_observer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=StubRouterV3(cfg))
            st = engine.decoder.read_state()
            engine._last_state = st
            engine.atlas.observe(st)

            fc = FrameCache()
            srv_s, srv_u = start_web_servers(engine, fc, stream_port=0, ui_port=0)
            p_s = srv_s.server_address[1]
            p_u = srv_u.server_address[1]
            try:
                # :8780 serves verbatim lobby STREAM_PAGE + /state.json
                with urllib.request.urlopen(f"http://127.0.0.1:{p_s}/") as r:
                    html_s = r.read().decode("utf-8")
                    self.assertIn("<title>LeafGreen AI</title>", html_s)
                with urllib.request.urlopen(f"http://127.0.0.1:{p_s}/state.json") as r:
                    sj = json.loads(r.read().decode("utf-8"))
                    self.assertIn("status", sj)
                    self.assertIn("party", sj)

                # :8770 serves read-only Observer + Kanto Minimap PNG + 403 on POST
                with urllib.request.urlopen(f"http://127.0.0.1:{p_u}/api/state") as r:
                    uj = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(uj["read_only"])
                    self.assertIn("minimap", uj)
                with urllib.request.urlopen(f"http://127.0.0.1:{p_u}/api/minimap.png?mode=kanto") as r:
                    png = r.read()
                    self.assertTrue(png.startswith(b"\x89PNG"))

                req = urllib.request.Request(f"http://127.0.0.1:{p_u}/api/nudge", data=b'{"text":"hi"}', method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, 403)
            finally:
                srv_s.shutdown()
                srv_u.shutdown()
                engine.close()

    def test_engine_v3_end_to_end_overworld_step_with_visible_warps_and_party(self) -> None:
        from src.ram_decoder import OwnPokemon

        with tempfile.TemporaryDirectory() as td:
            sym = SymbolRegistry()
            ref = build_test_rom_ref(sym)
            emu = FakeEmulator(sym)
            cfg = V3Config(state_dir=Path(td), real_time_1x=False)
            engine = AgentEngineV3(emu, cfg, rom_ref=ref, router=StubRouterV3(cfg))

            orig_read = engine.decoder.read_state

            def _patched_read(*args, **kwargs):
                st = orig_read(*args, **kwargs)
                st.visible_warps = [(st.x, st.y - 1)]
                st.party = [
                    OwnPokemon(
                        slot=1, species_id=1, species="Bulbasaur", nickname="Leafy", level=5, exp=135,
                        hp=20, max_hp=20, status=0, status_code="OK",
                        atk=10, defn=10, spe=10, spa=12, spd=12,
                        moves=["Tackle", "Growl", "-", "-"], move_ids=[33, 45, 0, 0],
                        pp=[35, 40, 0, 0], max_pp=[35, 40, 0, 0],
                    )
                ]
                return st

            engine.decoder.read_state = _patched_read  # type: ignore[method-assign]
            out = engine.step_once()
            self.assertEqual(out["step"], 1)
            self.assertNotIn("error", out)
            engine.close()


if __name__ == "__main__":
    unittest.main()
