from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import graph
from src.db import init_db
from src.state import default_state

from src import prompts
from src.schema_linking import build_schema_catalog, link_schema, render_linked_schema
from src.semantic.loader import load_semantic_config, validate_semantic_config
from src.semantic.resolver import render_semantic_context


ROOT = Path(__file__).resolve().parents[1]


class SemanticLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "demo.db"
        connection = sqlite3.connect(self.db)
        try:
            connection.executescript("""
                CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, city TEXT);
                CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER REFERENCES customers(customer_id),
                    status TEXT, channel TEXT);
                CREATE TABLE order_items (order_item_id INTEGER PRIMARY KEY,
                    order_id INTEGER REFERENCES orders(order_id),
                    quantity INTEGER, unit_price REAL);
                INSERT INTO customers VALUES (1, '上海');
                INSERT INTO orders VALUES (10, 1, '已完成', '线上');
                INSERT INTO order_items VALUES (100, 10, 2, 40.0);
            """)
        finally:
            connection.close()
        self.catalog = build_schema_catalog(self.db)
        self.layer = load_semantic_config(ROOT / "semantic_configs/ecommerce.yaml")

    def test_sales_amount_maps_to_gmv(self) -> None:
        links = link_schema("2024 年销售额是多少？", self.catalog, semantic_layer=self.layer)
        self.assertIn("gmv", [item["id"] for item in links["metric_links"]])
        self.assertIn("orders.status = '已完成'", render_semantic_context(links["semantic_links"]))

    def test_valid_order_and_city_are_grounded(self) -> None:
        links = link_schema("上海的有效订单数", self.catalog, semantic_layer=self.layer)
        self.assertIn("order_count", [item["id"] for item in links["metric_links"]])
        self.assertIn("orders.status = '已完成'", render_semantic_context(links["semantic_links"]))
        self.assertIn("customers.city", [item["column"] for item in links["value_links"]])
        self.assertEqual({"customers", "orders"}, set(links["tables"]))

    def test_derived_metric_and_dimension_reach_both_prompts(self) -> None:
        links = link_schema("各渠道客单价", self.catalog, semantic_layer=self.layer)
        matched = {item["id"]: item for item in links["metric_links"]}
        self.assertIn("aov", matched)
        self.assertIn("gmv / paid_order_count", matched["aov"]["formula_definition"])
        self.assertIn("orders.status", matched["aov"]["required_columns"])
        self.assertIn("valid_order", matched["aov"]["rules"])
        self.assertIn("valid_order", [item["id"] for item in links["business_rule_links"]])
        self.assertEqual("orders.channel", links["dimension_links"][0]["field"])
        context = render_semantic_context(links["semantic_links"])
        query_context = prompts.SQL_QUERY_CONTEXT_TEMPLATE.format(
            dialect="SQLite", schema="orders", semantic_context=context, original_question="客单价",
            initial_plan="", python_task_context="", question="客单价",
        )
        generate = prompts.GENERATE_SQL_TEMPLATE.format(query_context=query_context,
                                                        analysis_context="", error_feedback="")
        review = prompts.REVIEW_TEMPLATE.format(
            query_context=query_context, prior_queries="[]", sql="SELECT 1",
        )
        for rendered in (generate, review):
            self.assertIn("gmv / paid_order_count", rendered)
            self.assertIn("orders.status = '已完成'", rendered)
            self.assertIn("orders.channel", rendered)

    def test_no_config_uses_pure_schema_and_values(self) -> None:
        links = link_schema("上海客户", self.catalog, semantic_layer=None)
        self.assertEqual([], links["metric_links"])
        self.assertEqual([], links["business_rule_links"])
        self.assertIn("customers.city", [item["column"] for item in links["value_links"]])
        self.assertNotIn("业务指标与规则", render_linked_schema(self.catalog, links))

    def test_missing_custom_database_is_not_created(self) -> None:
        target = Path(self.temp.name) / "absent_game.db"
        with self.assertRaisesRegex(FileNotFoundError, "业务数据库不存在"):
            init_db(target)
        self.assertFalse(target.exists())

    def test_missing_config_is_explicit_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Semantic config 不存在"):
            load_semantic_config(Path(self.temp.name) / "missing.yaml")

    def test_no_config_sql_generation_does_not_crash(self) -> None:
        state = default_state("上海客户")
        state["semantic_links"] = {}
        state["schema"] = render_linked_schema(
            self.catalog, link_schema("上海客户", self.catalog, semantic_layer=None)
        )

        class FakeLLM:
            def invoke(self, messages):
                self.prompt = messages[1].content
                return SimpleNamespace(content="SELECT COUNT(*) FROM customers")

        fake = FakeLLM()
        with patch.object(graph, "_get_llm", return_value=fake):
            result = graph.generate_sql(state)
        self.assertEqual("SELECT COUNT(*) FROM customers", result["sql_query"])
        self.assertIn("匹配到的业务语义（无匹配则为空）", fake.prompt)

    def test_invalid_config_reference_warns_or_raises(self) -> None:
        invalid = Path(self.temp.name) / "invalid.yaml"
        invalid.write_text("""metrics:
  broken:
    aliases: [坏指标]
    formula:
      expression: SUM(orders.missing_amount)
""", encoding="utf-8")
        layer = load_semantic_config(invalid)
        issues = validate_semantic_config(layer, self.catalog)
        self.assertTrue(any("orders.missing_amount" in issue for issue in issues))
        with self.assertRaisesRegex(ValueError, "orders.missing_amount"):
            validate_semantic_config(layer, self.catalog, strict=True)
        links = link_schema("坏指标", self.catalog, semantic_layer=layer)
        self.assertEqual([], links["metric_links"])
        self.assertTrue(links["semantic_warnings"])

    def test_runtime_nodes_share_business_rules_and_repair_with_audit(self) -> None:
        links = link_schema("各渠道客单价", self.catalog, semantic_layer=self.layer)
        calls = []
        source = (" FROM orders o JOIN order_items oi ON o.order_id = oi.order_id"
                  " WHERE o.status = '已完成' GROUP BY o.channel")
        first_sql = "SELECT o.channel, AVG(oi.unit_price) AS aov" + source
        next_sql = ("SELECT o.channel, SUM(oi.quantity * oi.unit_price)"
                    " / NULLIF(COUNT(DISTINCT o.order_id), 0) AS aov") + source
        issue = "客单价需要用去重订单数作为分母"

        class FakeLLM:
            def invoke(self, messages):
                calls.append((messages[0].content, messages[1].content))
                if "SQL 审查员" in messages[0].content:
                    if len(calls) == 2:
                        return SimpleNamespace(content=f'{{"approved":false,"issues":["{issue}"]}}')
                    return SimpleNamespace(content='{"approved":true,"issues":[]}')
                return SimpleNamespace(content=first_sql if len(calls) == 1 else next_sql)

        state = default_state("2024 年客单价为何变化？")
        state.update(followup_question="比较各渠道客单价", analysis_depth=1,
                     schema=render_linked_schema(self.catalog, links),
                     initial_plan={"metric_definition": "已完成订单"},
                     analysis_evidence=[{"sql": "SELECT '2024' AS baseline_year",
                                         "rows": [{"sample_only_in_generator": 1}]}])
        with (
            patch.object(graph, "_get_llm", return_value=FakeLLM()),
            patch.object(graph, "resolve_question_semantics", return_value=links["semantic_links"]),
            patch.object(graph, "get_connection", side_effect=lambda: sqlite3.connect(self.db)),
        ):
            for node in (graph.generate_sql, graph.review_sql, graph.repair_sql,
                         graph.generate_sql, graph.review_sql):
                state.update(graph.tracked_action(node.__name__, node)(state))

        self.assertEqual(len(calls), 4)
        for system_prompt, prompt in calls:
            self.assertIn(prompts.SQL_BUSINESS_CHECKLIST, system_prompt)
            self.assertIn("gmv / paid_order_count", prompt)
            self.assertIn("orders.status = '已完成'", prompt)
            self.assertIn("2024 年客单价为何变化？", prompt)
            self.assertIn("比较各渠道客单价", prompt)
            self.assertIn("SELECT '2024' AS baseline_year", prompt)
        self.assertIn("sample_only_in_generator", calls[0][1])
        self.assertNotIn("sample_only_in_generator", calls[1][1])
        self.assertIn(issue, calls[2][1])
        self.assertIsNone(state["feedback"])
        self.assertEqual(state["previous_failures"][0]["sql"], first_sql)
        self.assertEqual(state["previous_failures"][0]["retry"], 0)
        self.assertEqual(state["sql_history"][-1]["sql"], next_sql)
        self.assertEqual(state["sql_history"][-1]["retry"], 1)

    def test_game_config_switches_domain_without_ecommerce_metrics(self) -> None:
        game_db = Path(self.temp.name) / "game.db"
        connection = sqlite3.connect(game_db)
        try:
            connection.executescript("""
                CREATE TABLE users (user_id INTEGER PRIMARY KEY, platform TEXT);
                CREATE TABLE activity (user_id INTEGER REFERENCES users(user_id), days_since_signup INTEGER);
                CREATE TABLE payments (user_id INTEGER REFERENCES users(user_id), amount REAL, is_test INTEGER);
                INSERT INTO users VALUES (1, 'iOS');
                INSERT INTO activity VALUES (1, 1);
                INSERT INTO payments VALUES (1, 100, 0);
            """)
        finally:
            connection.close()
        init_db(game_db)
        with sqlite3.connect(game_db) as check:
            names = {row[0] for row in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual({"users", "activity", "payments"}, names)
        catalog = build_schema_catalog(game_db)
        layer = load_semantic_config(ROOT / "semantic_configs/game_example.yaml", catalog=catalog, strict_schema=True)
        links = link_schema("各平台 ARPPU", catalog, semantic_layer=layer)
        self.assertIn("arppu", [item["id"] for item in links["metric_links"]])
        self.assertEqual("users.platform", links["dimension_links"][0]["field"])
        self.assertIn("payments.is_test = 0", render_semantic_context(links["semantic_links"]))
        self.assertNotIn("orders.status", render_semantic_context(links["semantic_links"]))
        self.assertEqual([], links["semantic_warnings"])
        retention = link_schema("次日留存", catalog, semantic_layer=layer)
        self.assertIn("d1_retention", [item["id"] for item in retention["metric_links"]])
        self.assertIn("days_since_signup = 1", render_semantic_context(retention["semantic_links"]))


if __name__ == "__main__":
    unittest.main()
