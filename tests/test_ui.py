"""Streamlit result layout smoke tests."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import RateLimitError
from streamlit.testing.v1 import AppTest

from src import config, graph

def sample_result_page() -> None:
    from src.ui import render_result

    render_result({
        "answer": "销售额上升。",
        "workflow_plan": {"level": "L2"},
        "tool_calls_used": 1,
        "sql_query": "SELECT 1 AS total",
        "query_result": [{"total": 1}],
        "columns": ["total"],
        "policy_trace": [{"after": "execute_sql", "next_action": "finalize",
                          "confidence": 0.8, "remaining_calls": 0}],
    }, ["execute_sql", "finalize"])


class StreamlitUiTests(unittest.TestCase):
    def test_result_has_answer_metrics_and_details_without_exception(self) -> None:
        app = AppTest.from_function(sample_result_page).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(len(app.tabs), 3)
        self.assertIn("销售额上升", " ".join(item.value for item in app.markdown))

    def test_review_history_displays_rejected_and_replacement_sql(self) -> None:
        def page() -> None:
            from src.ui import render_result

            render_result({
                "answer": "已按正确口径计算客单价。",
                "previous_failures": [{
                    "action": "review_sql", "analysis_depth": 2, "retry": 0,
                    "question": "比较各渠道客单价", "message": "客单价分母应为去重订单数",
                    "sql": "SELECT AVG(unit_price) FROM order_items",
                }],
                "sql_history": [
                    {"action": "generate_sql", "analysis_depth": 2, "retry": 1,
                     "question": "比较各渠道客单价", "sql": "SELECT COUNT(DISTINCT order_id) FROM orders"},
                    {"action": "generate_sql", "analysis_depth": 3, "retry": 0,
                     "question": "比较各渠道客单价", "sql": "SELECT 999"},
                ],
            }, ["review_sql", "repair_sql", "finalize"])

        app = AppTest.from_function(page).run()
        self.assertFalse(app.exception)
        self.assertIn("SQL 审查与修复记录", [item.label for item in app.expander])
        self.assertIn("客单价分母应为去重订单数", [item.value for item in app.markdown])
        self.assertEqual([item.value for item in app.code], [
            "SELECT AVG(unit_price) FROM order_items",
            "SELECT COUNT(DISTINCT order_id) FROM orders",
        ])

    def test_personal_api_form_saves_session_only_and_clears_password_widget(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        with patch.object(config, "UI_ALLOW_SERVER_LLM", False):
            app = AppTest.from_file(str(app_path)).run()
            app.text_input(key="personal_llm_key_input").set_value("session-test-secret")
            app.button(key="FormSubmitter:personal_llm_form-应用到当前会话").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["personal_llm_settings"].provider, "glm")
        self.assertEqual(app.text_input(key="personal_llm_key_input").value, "")
        self.assertNotIn("session-test-secret", " ".join(item.value for item in app.markdown))

    def test_api_error_displays_only_provider_message_and_stores_it_in_history(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        message = "余额不足或无可用资源包,请充值。"
        body = {"code": "1113", "message": message}
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
        error = RateLimitError(f"Error code: 429 - {{'error': {body}}}", response=response, body=body)

        with (
            patch.object(config, "UI_ALLOW_SERVER_LLM", True),
            patch.object(config, "LLM_AVAILABLE", True),
            patch.object(graph, "run_agent", side_effect=error),
        ):
            app = AppTest.from_file(str(app_path)).run()
            app.chat_input[0].set_value("查询订单数").run()
            self.assertFalse(app.exception)
            self.assertEqual([alert.value for alert in app.error], [message])
            self.assertEqual(app.session_state["messages"][-1]["content"], message)

    def test_metric_confirmation_resumes_question_then_enables_followup(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        captured = []

        def run(question, *, conversation, **kwargs):
            captured.append((question, conversation))
            result = {"question": question, "intent": "database", "answer": "已完成查询。"}
            if len(captured) == 1:
                result["clarification"] = {
                    "alias": "销售额", "question": "你想按哪个指标口径计算？",
                    "options": [
                        {"id": "gmv", "name": "GMV", "description": "成交总额"},
                        {"id": "net", "name": "实收金额", "description": "实际到账金额"},
                    ],
                }
                return result, ["ask_clarification"]
            result.update(sql_query="SELECT 90 AS total", query_result=[{"total": 90}],
                          columns=["total"], metric_choices=conversation.get("metric_choices", {}))
            return result, ["execute_sql", "finalize"]

        with (
            patch.object(config, "UI_ALLOW_SERVER_LLM", True),
            patch.object(config, "LLM_AVAILABLE", True),
            patch.object(graph, "run_agent", side_effect=run),
        ):
            app = AppTest.from_file(str(app_path)).run()
            app.chat_input[0].set_value("2024 年销售额多少？").run()
            self.assertFalse(app.exception)
            choice = next(item for item in app.radio if item.label == "选择指标口径")
            choice.set_value("net").run()
            next(item for item in app.button if item.label == "确认并继续分析").click().run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value("只看线上渠道").run()
            self.assertFalse(app.exception)

        self.assertEqual(captured[1][0], "2024 年销售额多少？")
        self.assertEqual(captured[1][1]["metric_choices"], {"销售额": "net"})
        self.assertEqual(captured[2][1]["previous"]["question"], "2024 年销售额多少？")
        self.assertEqual(captured[2][1]["previous"]["metric_choices"], {"销售额": "net"})


if __name__ == "__main__":
    unittest.main()
