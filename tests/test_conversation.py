"""Conversation behavior across the real SQL workflow, with a fake model."""
from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import graph, schema_linking
from src.conversation import last_successful_analysis
from src.semantic.models import MetricDefinition, MetricFormula, SemanticLayer


class ConversationTests(unittest.TestCase):
    def test_followup_uses_resolved_scope_and_independent_question_drops_it(self) -> None:
        sql_prompts = []
        previous = {
            "message_number": 2, "question": "2024 年各月线上和门店的订单数",
            "sql": "SELECT month, order_count FROM last_result WHERE year = 2024",
            "answer": "3 月订单数最高。", "metric_choices": {},
        }
        rewritten = "统计 2024 年线上渠道每月订单数"

        class Model:
            def invoke(self, messages):
                system, prompt = (message.content for message in messages)
                if "工作流 Planner" in system:
                    user = json.loads(prompt)["本轮问题"]
                    if user == "只看线上渠道":
                        return SimpleNamespace(content=json.dumps({
                            "task_type": "trend", "complexity": 2, "need_chart": False,
                            "conversation_relation": "followup", "resolved_question": rewritten,
                        }))
                    return SimpleNamespace(content='{"task_type":"lookup","conversation_relation":"standalone"}')
                if "SQL 专家" in system:
                    sql_prompts.append(prompt)
                    return SimpleNamespace(content="SELECT 7 AS 订单数")
                if "执行结果的质检员" in system:
                    return SimpleNamespace(content='{"ok":true,"issues":[]}')
                return SimpleNamespace(content="订单数是 7。")

        def connection():
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            return conn

        with (
            patch.object(graph, "_graph", None),
            patch.object(graph, "_get_llm", return_value=Model()),
            patch.object(graph, "get_connection", side_effect=connection),
            patch.object(graph, "active_semantic_layer", return_value=None),
            patch.object(graph, "resolve_question_semantics", return_value={}),
        ):
            continued, _ = graph.run_agent("只看线上渠道", conversation={"previous": previous})
            independent, _ = graph.run_agent("有几种商品？", conversation={"previous": previous})
        self.assertEqual(continued["user_question"], "只看线上渠道")
        self.assertEqual(continued["question"], rewritten)
        self.assertEqual(continued["inherited_from"], previous)
        self.assertIn(previous["sql"], sql_prompts[0])
        self.assertIn(rewritten, sql_prompts[0])
        self.assertEqual(independent["question"], "有几种商品？")
        self.assertNotIn(previous["sql"], sql_prompts[1])

    def test_ambiguity_pauses_and_choice_reaches_sql(self) -> None:
        layer = SemanticLayer(Path("test.yaml"), metrics={
            "gmv": MetricDefinition("gmv", ("销售额", "GMV"), "成交总额",
                                    MetricFormula("aggregation", "SUM(sales.gross)"), "order"),
            "net": MetricDefinition("net", ("实收金额", "销售额"), "实际到账金额",
                                    MetricFormula("aggregation", "SUM(sales.net)"), "order"),
        })
        catalog = {"tables": [{"name": "sales", "columns": [
            {"name": name, "qualified_name": f"sales.{name}"} for name in ("gross", "net")
        ]}]}
        generated_prompts = []

        class Model:
            def invoke(self, messages):
                system, prompt = (message.content for message in messages)
                if "工作流 Planner" in system:
                    return SimpleNamespace(content='{"task_type":"lookup","conversation_relation":"standalone"}')
                if "SQL 专家" in system:
                    generated_prompts.append(prompt)
                    return SimpleNamespace(content="SELECT SUM(sales.net) AS 实收金额 FROM sales")
                return SimpleNamespace(content="实收 90 元。")

        def connection():
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.execute("CREATE TABLE sales (gross INT, net INT)")
            conn.execute("INSERT INTO sales VALUES (100, 90)")
            return conn

        with (
            patch.object(graph, "_graph", None),
            patch.object(graph, "_get_llm", return_value=Model()),
            patch.object(graph, "get_connection", side_effect=connection),
            patch.object(graph, "active_semantic_layer", return_value=layer),
            patch.object(schema_linking, "active_semantic_layer", return_value=layer),
            patch.object(schema_linking, "load_or_build_schema_catalog", return_value=catalog),
        ):
            paused, steps = graph.run_agent("销售额是多少？", conversation={})
            self.assertIn("ask_clarification", steps)
            self.assertNotIn("generate_sql", steps)
            self.assertEqual({option["id"] for option in paused["clarification"]["options"]}, {"gmv", "net"})
            resolved, steps = graph.run_agent(paused["question"], conversation={
                "resume": True, "metric_choices": {"销售额": "net"},
            })
        self.assertNotIn("ask_clarification", steps)
        self.assertEqual(resolved["query_result"], [{"实收金额": 90}])
        self.assertIn("SUM(sales.net)", generated_prompts[0])
        self.assertNotIn("SUM(sales.gross)", generated_prompts[0])

    def test_reference_uses_successful_primary_evidence_and_does_not_copy_rows(self) -> None:
        previous = last_successful_analysis([
            {"result": {"intent": "database", "answer": "按月统计结果", "question": "2024 年每月销售额",
                        "analysis_evidence": [{"sql": "SELECT '2024'", "rows": [{"secret": 1}]}],
                        "sql_query": "SELECT 'unrelated drilldown'", "metric_choices": {"销售额": "gmv"}}},
            {"result": {"intent": "database", "answer": "失败", "question": "失败的问题", "sql_query": "SELECT 1"},
             "steps": ["finalize_error"]},
        ])
        self.assertEqual(previous["sql"], "SELECT '2024'")
        self.assertEqual(previous["metric_choices"], {"销售额": "gmv"})
        self.assertNotIn("secret", str(previous))
