"""Per-session API configuration never mutates shared model settings."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch, sentinel

from src import graph
from src.llm_runtime import personal_llm_settings


class ByokTests(unittest.TestCase):
    def test_personal_settings_validate_and_hide_keys_from_repr(self) -> None:
        settings = personal_llm_settings("GLM", "secret-a", fallback_api_key="secret-b")
        self.assertEqual(settings.base_url, "https://open.bigmodel.cn/api/paas/v4/")
        self.assertNotIn("secret-a", repr(settings))
        self.assertNotIn("secret-b", repr(settings))
        self.assertEqual(settings.fallback_model, "deepseek-chat")
        with self.assertRaisesRegex(ValueError, "API Key"):
            personal_llm_settings("glm", "")
        with self.assertRaisesRegex(ValueError, "仅支持"):
            personal_llm_settings("custom", "secret")
        deepseek = personal_llm_settings("deepseek", "secret-c", fallback_api_key="unused")
        self.assertEqual(deepseek.fallback_api_key, "")

    def test_personal_client_never_inherits_platform_fallback_key(self) -> None:
        settings = personal_llm_settings("deepseek", "user-secret", "deepseek-chat")
        with (
            patch.object(graph, "LLM_API_KEY", "platform-secret"),
            patch.object(graph, "LLM_FALLBACK_API_KEY", "platform-fallback"),
            patch.object(graph, "_build_http_clients",
                         return_value=(sentinel.http_client, sentinel.async_client)),
            patch.object(graph, "ChatOpenAI") as client_class,
        ):
            graph._get_llm(settings=settings)
        client_class.assert_called_once()
        self.assertEqual(client_class.call_args.kwargs["api_key"], "user-secret")
        self.assertEqual(client_class.call_args.kwargs["base_url"], settings.base_url)

    def test_two_runs_use_distinct_keys_without_putting_them_in_agent_state(self) -> None:
        seen_keys = []

        class FakeClient:
            def __init__(self, api_key):
                self.api_key = api_key

            def invoke(self, messages):
                seen_keys.append(self.api_key)
                if "工作流 Planner" in messages[0].content:
                    return SimpleNamespace(content=json.dumps({"task_type": "other"}))
                return SimpleNamespace(content="你好，我可以帮你分析数据。")

        with (
            patch.object(graph, "LLM_API_KEY", "platform-secret"),
            patch.object(graph, "LLM_FALLBACK_API_KEY", "platform-fallback"),
            patch.object(graph, "_build_http_clients",
                         return_value=(sentinel.http_client, sentinel.async_client)),
            patch.object(graph, "ChatOpenAI", side_effect=lambda **kw: FakeClient(kw["api_key"])),
        ):
            first, _ = graph.run_agent("你好", llm_settings=personal_llm_settings("glm", "user-a"))
            second, _ = graph.run_agent("你好", llm_settings=personal_llm_settings("deepseek", "user-b"))
        self.assertEqual(seen_keys, ["user-a", "user-a", "user-b", "user-b"])
        for result in (first, second):
            serialized = json.dumps(result, ensure_ascii=False, default=str)
            self.assertNotIn("user-a", serialized)
            self.assertNotIn("user-b", serialized)
            self.assertNotIn("platform-secret", serialized)
        self.assertEqual(first["answer"], second["answer"])


if __name__ == "__main__":
    unittest.main()
