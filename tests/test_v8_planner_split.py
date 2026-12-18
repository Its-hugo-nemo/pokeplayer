"""V8.2 model split: bigger Qwen planner for strategy/stuck-guard, gemma for fast actions.

- Strategist + Recovery (stuck guard) call the Qwen4-35B-A3B OpenAI-compatible llama.cpp
  server (json_schema structured output, thinking disabled).
- Executor / battle executor / battle tactician stay on gemma4:12b via Ollama.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import MagicMock

from src.config import V3Config
from src.llm_client import CognitiveRouterV3, LLMCallResult, OllamaClientV3


class _RecorderClient(OllamaClientV3):
    def __init__(self, cfg: V3Config) -> None:
        super().__init__(cfg)
        self.calls = []

    def chat_structured(self, **kw):
        self.calls.append(("ollama", kw["role"], kw.get("model")))
        return LLMCallResult(True, {"analysis": "x", "action": {"tool": "press", "button": "A"}, "goal": "win_conserving_hp"}, "{}", "", 1, 1.0, kw.get("model", ""), 1, False)

    def chat_structured_openai(self, **kw):
        self.calls.append(("openai", kw["role"], kw["model"], kw.get("base_url")))
        return LLMCallResult(True, {"analysis": "x", "action": {"tool": "press", "button": "A"}, "goal": "win_conserving_hp"}, "{}", "", 1, 1.0, kw["model"], 1, False)


class TestPlannerSplit(unittest.TestCase):
    def test_config_defaults_route_planner_to_qwen_server(self) -> None:
        cfg = V3Config()
        self.assertEqual(cfg.planner_api, "openai")
        self.assertEqual(cfg.planner_model, "qwen4-35b-a3b")
        self.assertEqual(cfg.planner_base_url, "http://127.0.0.1:11436/v1")
        self.assertEqual(cfg.primary_model, "gemma4:12b")
        self.assertEqual(cfg.executor_model, "gemma4:12b")

    def test_strategist_and_recovery_use_qwen_executors_use_gemma(self) -> None:
        cfg = replace(V3Config(), planner_api="openai")
        client = _RecorderClient(cfg)
        router = CognitiveRouterV3(client, cfg)

        class _Reg:
            specs = {}

            def to_prompt_list(self):
                return []

            def validate(self, a):
                return True, "ok"

        class _Registry(_Reg):
            pass

        from src.action_schema import ActionRegistry

        reg = ActionRegistry(ui_screen="OVERWORLD")
        router.run_campaign_strategist({"step": 1})
        router.run_recovery_strategist({"step": 1})
        router.run_tactical_executor({}, reg)
        router.run_battle_executor("b1", {}, reg, None)
        kinds = {c[1]: (c[0], c[2], c[3] if len(c) > 3 else None) for c in client.calls}
        # strategist + recovery -> qwen planner server
        self.assertEqual(kinds["strategist"], ("openai", "qwen4-35b-a3b", "http://127.0.0.1:11436/v1"))
        self.assertEqual(kinds["recovery"], ("openai", "qwen4-35b-a3b", "http://127.0.0.1:11436/v1"))
        # fast per-step roles -> gemma via Ollama
        self.assertEqual(kinds["executor"], ("ollama", "gemma4:12b", None))
        self.assertEqual(kinds["battle_executor"], ("ollama", "gemma4:12b", None))

    def test_planner_api_ollama_falls_back_to_primary_model(self) -> None:
        cfg = replace(V3Config(), planner_api="ollama")
        client = _RecorderClient(cfg)
        router = CognitiveRouterV3(client, cfg)
        router.run_campaign_strategist({"step": 1})
        self.assertEqual(client.calls[0], ("ollama", "strategist", "gemma4:12b"))

    def test_openai_structured_call_parses_schema_json(self) -> None:
        cfg = replace(V3Config(), planner_base_url="http://127.0.0.1:11436/v1")
        client = OllamaClientV3(cfg)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({"analysis": "Go north", "preferred_lead_mode": "combat", "x": 1})},
            }],
            "usage": {"prompt_tokens": 1400, "completion_tokens": 34},
            "timings": {"predicted_ms": 1000.0, "prompt_ms": 500.0},
        }
        client._session.post = MagicMock(return_value=resp)
        res = client.chat_structured_openai(
            role="strategist", system_prompt="sys", user_payload={"a": 1}, json_schema={"type": "object"},
            model="qwen4-35b-a3b", base_url=cfg.planner_base_url, num_predict=768,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["analysis"], "Go north")
        self.assertEqual(res.model, "qwen4-35b-a3b")
        self.assertEqual(res.prompt_tokens, 1400)
        self.assertEqual(res.eval_count, 34)
        # request went to the OpenAI-compatible endpoint with a json_schema response_format
        args, kwargs = client._session.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:11436/v1/chat/completions")
        body = kwargs["json"]
        self.assertEqual(body["model"], "qwen4-35b-a3b")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["response_format"]["json_schema"]["strict"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_openai_structured_call_retries_truncated_json(self) -> None:
        cfg = V3Config()
        client = OllamaClientV3(cfg)
        first = MagicMock(status_code=200)
        first.json.return_value = {
            "choices": [{"finish_reason": "length", "message": {"content": '{"analysis": "cut'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 128},
        }
        second = MagicMock(status_code=200)
        second.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"analysis": "done"}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        client._session.post = MagicMock(side_effect=[first, second])
        res = client.chat_structured_openai(
            role="strategist", system_prompt="sys", user_payload={}, json_schema={"type": "object"},
            model="qwen4-35b-a3b", base_url="http://127.0.0.1:11436/v1", num_predict=128,
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["analysis"], "done")
        self.assertEqual(client._session.post.call_count, 2)
        second_body = client._session.post.call_args.kwargs["json"]
        self.assertGreater(second_body["max_tokens"], 128)


if __name__ == "__main__":
    unittest.main()
