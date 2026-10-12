"""Workflow routing contract: flags must change the executed node path."""
import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src import graph
from src.state import default_state
from src.workflow_planner import normalize_workflow_plan


class RoutingTests(unittest.TestCase):
    def _run(self, plan, sql="SELECT COUNT(*) AS 订单数 FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'", question="2024 年一共有多少订单？", connection_factory=None):
        class FakeLLM:
            def invoke(self, messages):
                system = messages[0].content
                if "工作流 Planner" in system:
                    return SimpleNamespace(content=json.dumps(plan, ensure_ascii=False))
                if "SQL 专家" in system:
                    return SimpleNamespace(content=sql)
                if "SQL 审查员" in system:
                    return SimpleNamespace(content='{"approved":true,"issues":[]}')
                if "执行结果的质检员" in system:
                    return SimpleNamespace(content='{"ok":true,"issues":[]}')
                if "Analyzer" in system:
                    return SimpleNamespace(content='{"answer_sufficient":true,"candidates":[]}')
                return SimpleNamespace(content="2024 年共有 1 个订单。")

        def connection():
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.execute("CREATE TABLE orders (order_id INTEGER, order_date TEXT)")
            conn.execute("INSERT INTO orders VALUES (1, '2024-06-01')")
            return conn

        def linked_schema(*args, **kwargs):
            links = {"tables": ["orders"], "columns": [], "value_links": [],
                     "metric_links": [], "join_paths": []}
            return {"tables": []}, links, "orders(order_id, order_date)"

        state = dict(default_state(question))
        nodes = []
        with (
            patch.object(graph, "_get_llm", return_value=FakeLLM()),
            patch.object(graph, "get_connection", side_effect=connection_factory or connection),
            patch.object(graph, "link_question_to_schema", side_effect=linked_schema),
        ):
            for chunk in graph.build_graph().stream(state, stream_mode="updates", config={"recursion_limit": 180}):
                for node, update in chunk.items():
                    nodes.append(node)
                    state.update(update)
        return state, [node for node in nodes if node != "policy"]

    def test_simple_query_takes_exact_fast_path(self):
        state, nodes = self._run({
            "task_type": "metric_query", "complexity": "low", "ambiguity": "low",
            "needs_schema_search": False, "needs_metric_lookup": False,
            "needs_sql_review": False, "needs_python": False,
            "needs_drilldown": False, "needs_visualization": True,
            "max_tool_calls": 2, "next_action": "generate_sql",
        })
        self.assertEqual(nodes, ["plan_workflow", "generate_sql", "assess_sql_risk", "execute_sql", "answer_simple"])
        self.assertEqual(state["tool_calls_used"], 2)
        self.assertEqual(state["query_result"], [{"订单数": 1}])
        self.assertEqual(state["workflow_plan"]["next_action"], "generate_sql")
        self.assertEqual(state["next_action"], "end")
        self.assertEqual(state["policy_trace"][0]["next_action"], "generate_sql")
        self.assertEqual(state["attempted_actions"], nodes)
        self.assertEqual([item["action"] for item in state["sql_history"]], ["generate_sql", "execute_sql"])

    def test_unknown_policy_action_fails_closed(self):
        state = dict(default_state("测试问题"))
        state["last_action"] = "unexpected_action"
        update = graph.policy(state)
        self.assertEqual(update["next_action"], "finalize_error")
        self.assertEqual(graph.route_next_action({**state, **update}), "finalize_error")

    def test_planner_cannot_skip_sql_guards_via_next_action(self):
        state, nodes = self._run({
            "task_type": "lookup", "complexity": 1,
            "next_action": "execute_sql", "max_tool_calls": 2,
        })
        self.assertEqual(state["policy_trace"][0]["next_action"], "generate_sql")
        self.assertLess(nodes.index("assess_sql_risk"), nodes.index("execute_sql"))
        self.assertEqual(state["next_action"], "end")

    def test_medium_risk_enables_review_validator_and_python(self):
        _, nodes = self._run({
            "task_type": "metric_query", "complexity": "low", "ambiguity": "low",
            "needs_schema_search": False, "needs_metric_lookup": False,
            "needs_sql_review": True, "needs_python": True,
            "needs_drilldown": False, "needs_visualization": False,
            "max_tool_calls": 2,
        }, sql="SELECT COUNT(*) AS 订单数 FROM orders o JOIN orders o2 ON o.order_id = o2.order_id")
        self.assertEqual(nodes, [
            "plan_workflow", "generate_sql", "assess_sql_risk", "review_sql", "execute_sql",
            "check_results", "python_analysis", "analyze", "finalize",
        ])

    def test_metric_lookup_and_chart_flags_route_nodes(self):
        _, nodes = self._run({
            "task_type": "metric_query", "complexity": "low", "ambiguity": "low",
            "needs_schema_search": False, "needs_metric_lookup": True,
            "needs_sql_review": False, "needs_python": False,
            "needs_drilldown": False, "needs_visualization": True,
            "max_tool_calls": 2,
        }, sql="SELECT '2023' AS 年份, 0 AS 订单数 UNION ALL SELECT '2024', 1")
        self.assertEqual(nodes, [
            "plan_workflow", "lookup_metric", "generate_sql", "assess_sql_risk", "execute_sql",
            "answer_simple", "decide_chart", "finalize",
        ])

    def test_l2_chart_precedes_analysis(self):
        state, nodes = self._run({
            "task_type": "trend", "complexity": 2, "ambiguity": "low",
            "need_review": True, "need_drilldown": False, "need_chart": True,
            "max_tool_calls": 4,
        }, sql="SELECT '2023' AS 年份, 0 AS 订单数 UNION ALL SELECT '2024', 1")
        self.assertEqual(state["workflow_plan"]["level"], "L2")
        self.assertEqual(nodes, [
            "plan_workflow", "generate_sql", "assess_sql_risk", "execute_sql",
            "check_results", "decide_chart", "analyze", "finalize",
        ])

    def test_l3_runs_plan_drilldown_decision_and_attribution(self):
        state, nodes = self._run({
            "task_type": "root_cause", "complexity": 3, "ambiguity": "low",
            "need_review": True, "need_attribution": True,
            "need_drilldown": True, "need_chart": True,
            "max_depth": 1, "max_tool_calls": 6,
        })
        self.assertEqual(state["workflow_plan"]["level"], "L3")
        self.assertEqual(state["workflow_plan"]["max_depth"], 1)
        self.assertEqual(nodes, [
            "plan_workflow", "retrieve_schema", "lookup_metric", "create_analysis_plan",
            "generate_sql", "assess_sql_risk", "review_sql", "execute_sql", "check_results",
            "observe_result", "plan_analysis", "attribute", "decide_chart", "analyze", "finalize",
        ])
        self.assertEqual(state["analysis_plan"]["needs_followup"], False)
        self.assertIsNotNone(state["attribution"])

    def test_year_over_year_cause_does_not_stop_at_python_prerequisites(self):
        question = "2025年对比2024年的销售额变化原因"
        for python_task in ("none", "year_over_year_analysis"):
            with self.subTest(python_task=python_task):
                state, nodes = self._run({
                    "task_type": "attribution_analysis", "complexity": 3,
                    "python_task": python_task, "needs_python": True,
                    "max_depth": 1, "max_tool_calls": 6,
                }, question=question)
                self.assertEqual(state["workflow_plan"]["python_task"], "none")
                self.assertNotIn("check_tool_inputs", nodes)
                self.assertNotIn("answer_python_unavailable", nodes)
                self.assertIn("execute_sql", nodes)
                self.assertIn("attribute", nodes)

    def test_high_risk_uses_strong_result_validation(self):
        sql = (
            "WITH a AS (SELECT * FROM orders), b AS (SELECT * FROM orders), "
            "c AS (SELECT * FROM orders) "
            "SELECT COUNT(*) AS 订单数 FROM a "
            "JOIN b ON a.order_id = b.order_id "
            "JOIN c ON b.order_id = c.order_id"
        )
        state, nodes = self._run({
            "task_type": "lookup", "complexity": 1, "max_tool_calls": 2,
        }, sql=sql)
        self.assertEqual(state["sql_risk"]["tier"], "high")
        self.assertIn(
            {"after": "assess_sql_risk", "next_action": "review_sql"},
            [{"after": item["after"], "next_action": item["next_action"]}
             for item in state["policy_trace"]],
        )
        self.assertIn(
            {"after": "execute_sql", "next_action": "check_results_strict"},
            [{"after": item["after"], "next_action": item["next_action"]}
             for item in state["policy_trace"]],
        )
        self.assertIn("review_sql", nodes)
        self.assertIn("check_results_strict", nodes)
        self.assertNotIn("check_results", nodes)
        self.assertEqual(state["result_validation"]["validation_level"], "strong")

    def test_strict_validation_anomaly_backtracks_sql(self):
        sql = (
            "WITH a AS (SELECT * FROM orders), b AS (SELECT * FROM orders), "
            "c AS (SELECT * FROM orders) "
            "SELECT NULL AS 订单数, COUNT(*) AS n FROM a "
            "JOIN b ON a.order_id = b.order_id "
            "JOIN c ON b.order_id = c.order_id"
        )
        state, nodes = self._run({
            "task_type": "lookup", "complexity": 1, "max_tool_calls": 2,
        }, sql=sql)
        self.assertIn("check_results_strict", nodes)
        self.assertIn("repair_sql", nodes)
        self.assertIn("finalize_error", nodes)
        self.assertEqual(state["result_validation"]["issues"][0]["code"], "all_null_metric")
        self.assertEqual(len(state["validation_history"]), 1)

    def test_missing_ad_spend_stops_before_sql(self):
        state, nodes = self._run({
            "task_type": "comparison", "complexity": 2,
            "python_task": "correlation_regression", "follow_up_action": "python_analysis",
        }, question="广告投入和销售额有没有关系？")
        self.assertEqual(nodes, [
            "plan_workflow", "check_tool_inputs", "answer_python_unavailable",
        ])
        self.assertEqual(state["python_insights"]["status"], "unsupported")
        self.assertIn("ad_spend", state["answer"])

    def test_group_significance_routes_sql_rows_to_python(self):
        def connection():
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.executescript(
                "CREATE TABLE orders (order_id INTEGER, order_date TEXT, status TEXT, channel TEXT);"
                "CREATE TABLE order_items (order_item_id INTEGER, order_id INTEGER, "
                "quantity INTEGER, unit_price REAL);"
            )
            for index in range(12):
                channel = "线上" if index < 6 else "门店"
                price = 100 + index if index < 6 else 200 + index
                conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?)",
                             (index + 1, "2024-06-01", "已完成", channel))
                conn.execute("INSERT INTO order_items VALUES (?, ?, ?, ?)",
                             (index + 1, index + 1, 1, price))
            return conn

        sql = (
            "SELECT o.order_id AS order_id, o.channel AS channel, "
            "SUM(i.quantity * i.unit_price) AS order_amount "
            "FROM orders o JOIN order_items i ON o.order_id=i.order_id "
            "WHERE o.status='已完成' GROUP BY o.order_id, o.channel"
        )
        state, nodes = self._run({
            "task_type": "comparison", "complexity": 2,
            "python_task": "group_significance_test", "need_chart": False,
            "max_tool_calls": 4,
        }, sql=sql, question="不同渠道的客单价差异显著吗？", connection_factory=connection)
        self.assertEqual(nodes, [
            "plan_workflow", "check_tool_inputs", "generate_sql", "assess_sql_risk",
            "review_sql", "execute_sql", "check_results", "python_analysis",
            "analyze", "finalize",
        ])
        self.assertEqual(state["python_insights"]["status"], "ok")
        self.assertLess(state["python_insights"]["anova"]["p_value"], 0.05)
        self.assertEqual(state["python_insights"]["unit"], "completed_order")

    def test_ad_spend_correlation_routes_daily_rows_to_python(self):
        def connection():
            conn = sqlite3.connect(":memory:")
            conn.row_factory = sqlite3.Row
            conn.executescript(
                "CREATE TABLE orders (order_id INTEGER, order_date TEXT, status TEXT);"
                "CREATE TABLE order_items (order_item_id INTEGER, order_id INTEGER, "
                "quantity INTEGER, unit_price REAL);"
                "CREATE TABLE ads (date TEXT, ad_spend REAL);"
            )
            for index in range(1, 13):
                day = f"2024-07-{index:02d}"
                conn.execute("INSERT INTO orders VALUES (?, ?, ?)", (index, day, "已完成"))
                conn.execute("INSERT INTO order_items VALUES (?, ?, ?, ?)",
                             (index, index, 1, 2 * index + 5))
                conn.execute("INSERT INTO ads VALUES (?, ?)", (day, index))
            return conn

        sql = (
            "WITH revenue_by_day AS ("
            "SELECT o.order_date AS date, SUM(i.quantity*i.unit_price) AS revenue "
            "FROM orders o JOIN order_items i ON o.order_id=i.order_id "
            "WHERE o.status='已完成' GROUP BY o.order_date), "
            "spend_by_day AS (SELECT date, SUM(ad_spend) AS ad_spend FROM ads GROUP BY date) "
            "SELECT s.date AS date, s.ad_spend AS ad_spend, r.revenue AS revenue "
            "FROM spend_by_day s JOIN revenue_by_day r ON s.date=r.date"
        )
        state, nodes = self._run({
            "task_type": "comparison", "complexity": 2,
            "python_task": "correlation_regression", "need_chart": False,
        }, sql=sql, question="广告投入和销售额有没有关系？", connection_factory=connection)
        self.assertEqual(nodes, [
            "plan_workflow", "check_tool_inputs", "generate_sql", "assess_sql_risk",
            "review_sql", "execute_sql", "check_results", "python_analysis",
            "analyze", "finalize",
        ])
        self.assertEqual(state["python_insights"]["status"], "ok")
        self.assertAlmostEqual(state["python_insights"]["pearson_r"], 1.0)
        self.assertEqual(state["python_insights"]["n"], 12)

    def test_wrong_sql_grain_routes_back_to_sql_repair(self):
        state = dict(default_state("不同渠道的客单价差异显著吗？"))
        state["workflow_plan"] = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "python_task": "group_significance_test",
        })
        state["query_result"] = [
            {"channel": "线上", "order_amount": 100},
            {"channel": "门店", "order_amount": 200},
        ]
        update = graph.python_analysis(state)
        self.assertTrue(update["python_insights"]["retryable"])
        self.assertIn("order_id", update["feedback"])
        state.update(update)
        self.assertEqual(graph.route_after_python(state), "repair_sql")

    def test_python_insufficient_data_routes_to_clear_answer(self):
        state = dict(default_state("不同渠道的客单价差异显著吗？"))
        state["python_insights"] = {"status": "insufficient_data", "reason": "每组样本不足"}
        self.assertEqual(graph.route_after_python(state), "answer_python_unavailable")
        self.assertIn("每组样本不足", graph.answer_python_unavailable(state)["answer"])

    def test_l3_max_depth_is_bounded(self):
        plan = normalize_workflow_plan({
            "task_type": "root_cause", "complexity": 3, "max_depth": 5,
        }, max_depth=2)
        self.assertEqual(plan["max_depth"], 2)
        self.assertTrue(plan["need_attribution"])
        self.assertTrue(plan["need_drilldown"])

    def test_depth_limit_prevents_another_planner_call(self):
        state = dict(default_state("为什么订单数下降？"))
        state.update({
            "workflow_plan": normalize_workflow_plan({
                "task_type": "root_cause", "complexity": 3, "max_depth": 1,
            }),
            "analysis_depth": 1, "sql_query": "SELECT 1 AS 订单数",
            "query_result": [{"订单数": 1}], "columns": ["订单数"],
        })
        with patch.object(graph, "_get_llm", side_effect=AssertionError("depth exceeded")):
            update = graph.plan_analysis(state)
        self.assertFalse(update["analysis_plan"]["needs_followup"])
        self.assertEqual(update["analysis_plan"]["analysis_type"], "depth_limit")

    def test_planner_normalization_upgrades_diagnostic_questions(self):
        self.assertEqual(normalize_workflow_plan({
            "task_type": "lookup", "complexity": 1,
        }, question="为什么 7 月销售额下降？")["level"], "L3")
        self.assertEqual(normalize_workflow_plan({
            "task_type": "lookup", "complexity": 1,
        }, question="各月销售额趋势如何？")["level"], "L2")
        self.assertEqual(normalize_workflow_plan({
            "task_type": [], "complexity": [], "ambiguity": [],
        })["level"], "L3")

    def test_policy_uses_evidence_confidence_and_budget(self):
        plan = normalize_workflow_plan({
            "task_type": "root_cause", "complexity": 3,
            "max_tool_calls": 6, "max_depth": 3,
        })
        evidence = [
            {"question": f"第 {index} 轮指标", "row_count": 1, "rows": [{"value": index}]}
            for index in range(1, 4)
        ]
        proposed = {
            "needs_followup": True,
            "followup_question": "继续拆解小幅差异",
            "information_gain": 1,
            "rationale": "还可继续验证",
        }
        state = dict(default_state("为什么 GMV 下降？"))
        state.update({
            "workflow_plan": plan, "max_tool_calls": 6,
            "last_action": "plan_analysis", "tool_calls_used": 4,
            "analysis_evidence": evidence, "result_validation": {"ok": True},
            "analysis_plan": proposed, "analysis_trace": [dict(proposed)],
            "plan_steps": [{"id": "step_1", "question": "第 1 轮指标", "status": "completed"}],
        })
        high = graph.policy(state)
        self.assertEqual(high["confidence"], 0.88)
        self.assertEqual(high["next_action"], "attribute")
        self.assertEqual(high["analysis_plan"]["analysis_type"], "policy_stop")
        self.assertEqual(high["analysis_plan"]["proposed_followup"], "继续拆解小幅差异")
        self.assertNotIn("plan_steps", high)
        state["tool_calls_used"] = 5
        near_limit = graph.policy(state)
        self.assertEqual(near_limit["next_action"], "attribute")
        self.assertIn("预算", near_limit["policy_trace"][-1]["reason"])
        state.update(high)
        state["last_action"] = "attribute"
        self.assertEqual(graph.policy(state)["confidence"], 0.88)

        state.update({
            "tool_calls_used": 2,
            "last_action": "plan_analysis",
            "analysis_evidence": evidence[:1],
            "analysis_plan": {**proposed, "information_gain": 5},
        })
        low = graph.policy(state)
        self.assertEqual(low["confidence"], 0.42)
        self.assertEqual(low["next_action"], "prepare_followup")
        self.assertNotIn("analysis_plan", low)

    def test_policy_accounts_for_failure_history(self):
        plan = normalize_workflow_plan({
            "task_type": "root_cause", "complexity": 3, "max_tool_calls": 6,
        })
        state = dict(default_state("为什么下降？"))
        state.update({
            "workflow_plan": plan, "max_tool_calls": 6,
            "last_action": "plan_analysis", "tool_calls_used": 3,
            "analysis_evidence": [{"question": "整体变化", "row_count": 1, "rows": [{"value": 1}]}],
            "analysis_plan": {
                "needs_followup": True, "followup_question": "按渠道拆解",
                "information_gain": 5,
            },
            "previous_failures": [
                {"question": "旧查询", "message": "列不存在"},
                {"question": "旧查询", "message": "查询超时"},
            ],
        })
        stopped = graph.policy(state)
        self.assertEqual(stopped["next_action"], "attribute")
        self.assertEqual(stopped["policy_trace"][-1]["failure_count"], 2)

        state.update({"last_action": "repair_sql", "retry_count": 1,
                      "analysis_evidence": [], "previous_failures": [
                          {"question": "旧查询", "message": "列不存在"},
                          {"question": "旧查询", "message": "列不存在"},
                      ]})
        self.assertEqual(graph.policy(state)["next_action"], "finalize_error")

    def test_repeated_identical_sql_failure_stops_early(self):
        state, nodes = self._run({
            "task_type": "lookup", "complexity": 1, "max_tool_calls": 6,
        }, sql="DELETE FROM orders")
        self.assertEqual(nodes.count("generate_sql"), 2)
        self.assertEqual(len(state["previous_failures"]), 2)
        self.assertEqual(nodes[-1], "finalize_error")
        self.assertIsNone(state["query_result"])

    def test_invalid_sql_never_reaches_database_execution(self):
        state, nodes = self._run({
            "task_type": "metric_query", "complexity": "low", "ambiguity": "low",
            "max_tool_calls": 2,
        }, sql="DELETE FROM orders")
        self.assertIn("finalize_error", nodes)
        self.assertNotIn("answer_simple", nodes)
        self.assertEqual(state["tool_calls_used"], 1)
        self.assertIn("仅允许 SELECT", state["answer"])

    def test_uncertain_task_cannot_disable_review(self):
        plan = normalize_workflow_plan({
            "task_type": "attribution_analysis", "complexity": "high",
            "ambiguity": "high", "needs_schema_search": False,
            "needs_sql_review": False, "next_action": "generate_sql",
        })
        self.assertTrue(plan["needs_schema_search"])
        self.assertTrue(plan["needs_sql_review"])
        self.assertEqual(plan["next_action"], "retrieve_schema")


if __name__ == "__main__":
    unittest.main()
