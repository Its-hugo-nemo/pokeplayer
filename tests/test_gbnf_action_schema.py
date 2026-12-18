"""Tests for V3 GBNF ActionRegistry & JSON Schema compiler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.action_schema import (
    RECOVERY_JSON_SCHEMA,
    STRATEGIST_JSON_SCHEMA,
    build_action_registry,
    compile_battle_tactician_schema,
    compile_executor_schema,
)
from src.config import V3Config
from src.ram_decoder import FairPlayRAMDecoder
from src.semantic_atlas import SemanticAtlas, TileRecord, WarpRecord, map_id_of
from src.symbols import SymbolRegistry
from tests.fake_emulator import FakeEmulator, build_test_rom_ref


class TestGBNFActionSchema(unittest.TestCase):
    def test_locked_prompt_exposes_single_deduplicated_press_tool(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        emu.write_u8(sym.addr("sLockFieldControls"), 1)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dec.read_state()
        atlas = SemanticAtlas()
        pois = atlas.build_semantic_pois(st)

        reg = build_action_registry(st, atlas, pois, ref, masked_effects={"BTN:A"})
        # V16: locked prompts expose semantic dialogue intents, never raw button presses.
        self.assertEqual(list(reg.specs.keys()), ["advance_dialogue", "confirm_prompt", "decline_prompt"])
        self.assertNotIn("press", reg.specs)
        schema = compile_executor_schema(reg)
        self.assertEqual(schema["additionalProperties"], False)
        self.assertIn("advance_dialogue", reg.specs)
        self.assertIn("confirm_prompt", reg.specs)

    def test_heal_party_hidden_when_full_hp_and_hunt_exposed_with_tall_grass(self) -> None:
        sym = SymbolRegistry()
        ref = build_test_rom_ref(sym)
        emu = FakeEmulator(sym)
        dec = FairPlayRAMDecoder(emu, ref, sym, V3Config())
        st = dec.read_state()
        atlas = SemanticAtlas()
        atlas.observe(st)
        mid = map_id_of(st.map_group, st.map_num)
        ma = atlas.maps[mid]
        # Seed tall grass adjacent to player
        ma.tiles[f"{st.x + 1},{st.y}"] = TileRecord(walkable=True, is_tall_grass=True)
        ma.tiles[f"{st.x + 2},{st.y}"] = TileRecord(walkable=True, is_tall_grass=True)
        # Seed non-walkable animated outdoor door
        ma.tiles[f"{st.x},{st.y - 1}"] = TileRecord(walkable=False, is_warp=True)
        ma.warps[f"{st.x},{st.y - 1}"] = WarpRecord(x=st.x, y=st.y - 1)

        # Pretend we are in PokemonCenter with 100% healthy party -> heal_party must NOT be exposed!
        from src.ram_decoder import OwnPokemon
        st.map_name = "ViridianCity_PokemonCenter_1F"
        st.party = [
            OwnPokemon(
                slot=1, species_id=1, species="Bulbasaur", nickname="Leafy", level=8, exp=400,
                hp=27, max_hp=27, status=0, status_code="OK",
                atk=12, defn=12, spe=12, spa=14, spd=14,
                moves=["Tackle", "Growl", "-", "-"], move_ids=[33, 45, 0, 0],
                pp=[35, 40, 0, 0], max_pp=[35, 40, 0, 0],
            )
        ]

        pois = atlas.build_semantic_pois(st)
        reg = build_action_registry(st, atlas, pois, ref)
        self.assertNotIn("heal_party", reg.specs)
        self.assertIn("hunt_wild_pokemon", reg.specs)
        self.assertIn("enter_door", reg.specs)
        door_pid = next(iter(pois.doors))
        self.assertTrue(reg.validate({"tool": "hunt_wild_pokemon", "poi_id": "grass_1"})[0])
        self.assertTrue(reg.validate({"tool": "enter_door", "poi_id": door_pid})[0])
        self.assertFalse(reg.validate({"tool": "enter_door", "poi_id": "door_99999_99999"})[0])

        # Now damage party -> heal_party MUST appear!
        if st.party:
            st.party[0].hp = max(1, st.party[0].max_hp - 5)
            reg2 = build_action_registry(st, atlas, pois, ref)
            self.assertIn("heal_party", reg2.specs)

        # Verify all 4 envelope schemas compile cleanly
        exec_s = compile_executor_schema(reg)
        bat_s = compile_battle_tactician_schema(reg)
        self.assertIn("action", exec_s["properties"])
        self.assertIn("action", bat_s["properties"])
        self.assertEqual(STRATEGIST_JSON_SCHEMA["additionalProperties"], False)
        self.assertEqual(RECOVERY_JSON_SCHEMA["additionalProperties"], False)

    def test_planner_schemas_bound_every_string_and_array(self) -> None:
        # Unbounded free-text/arrays let the model generate past num_predict; the GBNF
        # cut lands mid-string and json.loads fails with Unterminated string.
        def walk(node, path="$"):
            if isinstance(node, dict):
                if node.get("type") == "array":
                    self.assertIn("maxItems", node, f"array missing maxItems at {path}")
                if node.get("type") == "string" and "enum" not in node:
                    self.assertIn("maxLength", node, f"string missing maxLength at {path}")
                for key, val in node.items():
                    if key in ("properties",):
                        for name, sub in val.items():
                            walk(sub, f"{path}.{name}")
                    elif key in ("items", "oneOf", "anyOf", "allOf"):
                        walk(val, f"{path}.{key}")
                if "oneOf" in node:
                    for i, sub in enumerate(node["oneOf"]):
                        walk(sub, f"{path}.oneOf[{i}]")
            elif isinstance(node, list):
                for i, sub in enumerate(node):
                    walk(sub, f"{path}[{i}]")

        walk(STRATEGIST_JSON_SCHEMA, "strategist")
        walk(RECOVERY_JSON_SCHEMA, "recovery")

    def test_truncated_json_retry_uses_configured_ceiling(self) -> None:
        from dataclasses import replace
        from src.llm_client import OllamaClientV3

        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(V3Config(), state_dir=Path(tmp))
            self.assertGreaterEqual(cfg.structured_retry_max_predict, 1536)
            client = OllamaClientV3(cfg)
            budgets = []

            class FakeResp:
                status_code = 200

                def __init__(self, payload):
                    self._payload = payload

                def json(self):
                    return self._payload

            def fake_post(url, json=None, timeout=None):
                budgets.append(json["options"]["num_predict"])
                if len(budgets) == 1:
                    return FakeResp({
                        "message": {"content": '{"analysis": "cut mid str'},
                        "done_reason": "length",
                        "eval_count": json["options"]["num_predict"],
                    })
                return FakeResp({
                    "message": {"content": '{"analysis": "ok"}'},
                    "done_reason": "stop",
                    "eval_count": 12,
                })

            client._session.post = fake_post
            res = client.chat_structured(
                role="strategist",
                system_prompt="s",
                user_payload={},
                json_schema=STRATEGIST_JSON_SCHEMA,
                num_predict=cfg.strategist_num_predict,
            )
            self.assertTrue(res.ok, res.error)
            self.assertEqual(len(budgets), 2)
            self.assertEqual(budgets[1], cfg.structured_retry_max_predict)


if __name__ == "__main__":
    unittest.main()
