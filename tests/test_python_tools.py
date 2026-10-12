"""Statistical Python tools use validated SQL rows, never generated code."""
import unittest

from src.python_tools import (
    check_python_prerequisites, correlation_regression, group_significance_test,
)
from src.workflow_planner import normalize_workflow_plan


class PythonToolsTests(unittest.TestCase):
    def test_group_significance_has_reproducible_tests_and_interval(self):
        rows = [
            {"order_id": f"{channel}-{index}", "channel": channel,
             "order_amount": base + index}
            for channel, base in (("线上", 100), ("门店", 200), ("分销", 300))
            for index in range(12)
        ]
        first = group_significance_test(rows)
        second = group_significance_test(rows)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["n"], 36)
        self.assertLess(first["anova"]["p_value"], 0.05)
        self.assertLess(first["kruskal_wallis"]["p_value"], 0.05)
        self.assertTrue(first["significant_at_0_05"])
        self.assertEqual(len(first["exploratory_bootstrap"]["ci95"]), 2)

    def test_degenerate_groups_are_json_safe(self):
        import json
        rows = [
            {"order_id": index, "channel": "线上" if index < 6 else "门店",
             "order_amount": 100 if index < 6 else 200}
            for index in range(12)
        ]
        result = group_significance_test(rows)
        self.assertEqual(result["anova"]["f_statistic"], "infinite")
        json.dumps(result, allow_nan=False)

    def test_group_tool_rejects_aggregates_duplicates_and_small_groups(self):
        aggregate = [{"channel": "线上", "order_amount": 100},
                     {"channel": "门店", "order_amount": 200}]
        self.assertEqual(group_significance_test(aggregate)["status"], "insufficient_data")
        self.assertTrue(group_significance_test(aggregate)["retryable"])
        rows = [
            {"order_id": index, "channel": "线上" if index < 5 else "门店",
             "order_amount": 100 + index}
            for index in range(10)
        ]
        rows[9]["order_id"] = rows[0]["order_id"]
        self.assertIn("唯一", group_significance_test(rows)["reason"])
        self.assertEqual(group_significance_test(rows[:6])["status"], "insufficient_data")
        self.assertFalse(group_significance_test(rows[:6])["retryable"])

    def test_daily_correlation_regression_and_missing_data(self):
        rows = [{"date": f"2024-01-{index:02d}", "ad_spend": index,
                 "revenue": 2 * index + 5} for index in range(1, 21)]
        result = correlation_regression(rows)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["pearson_r"], 1.0)
        self.assertAlmostEqual(result["regression"]["slope"], 2.0)
        self.assertLess(result["permutation_p_value"], 0.05)
        self.assertIn("不证明", result["limitations"][0])
        self.assertEqual(correlation_regression(rows[:5])["status"], "insufficient_data")

    def test_unregistered_python_code_is_never_executed(self):
        from src.python_tools import run_python_task
        plan = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "python_task": "exec('__import__(\\\"os\\\").system(\\\"whoami\\\")')",
        })
        self.assertEqual(plan["python_task"], "unsupported")
        self.assertEqual(plan["next_action"], "check_tool_inputs")
        self.assertEqual(run_python_task(plan["python_task"], [])["status"], "unsupported")
        malformed = normalize_workflow_plan({"task_type": "comparison", "python_task": []})
        self.assertEqual(malformed["python_task"], "none")

    def test_year_over_year_attribution_uses_sql_not_python(self):
        question = "2025年对比2024年的销售额变化原因"
        for python_task in ("none", "yoy_attribution", "correlation_regression"):
            with self.subTest(python_task=python_task):
                plan = normalize_workflow_plan({
                    "task_type": "attribution_analysis", "complexity": 3,
                    "needs_python": True, "python_task": python_task,
                }, question=question)
                self.assertEqual(plan["task_type"], "root_cause")
                self.assertEqual(plan["python_task"], "none")
                self.assertFalse(plan["needs_python"])
                self.assertEqual(plan["next_action"], "retrieve_schema")
                self.assertTrue(plan["needs_drilldown"])

    def test_explicit_none_python_task_keeps_descriptive_sql_path(self):
        plan = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "python_task": "none", "needs_python": True,
        }, question="2025 年和 2024 年销售额分别是多少？")
        self.assertEqual(plan["python_task"], "none")
        self.assertEqual(plan["next_action"], "generate_sql")

    def test_descriptive_questions_do_not_trigger_statistics(self):
        descriptive = normalize_workflow_plan({"task_type": "comparison", "complexity": 2},
            question="各渠道客单价有什么差异？")
        self.assertEqual(descriptive["python_task"], "none")
        spend_totals = normalize_workflow_plan({"task_type": "comparison", "complexity": 2},
            question="广告投入和销售额分别是多少？")
        self.assertEqual(spend_totals["python_task"], "none")
        recovered = normalize_workflow_plan({"task_type": "other"},
            question="广告投入和销售额有没有关系？")
        self.assertEqual(recovered["python_task"], "correlation_regression")
        self.assertEqual(recovered["next_action"], "check_tool_inputs")

    def test_planner_selects_registered_tool_and_missing_spend_is_blocked(self):
        group = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "next_action": "sql_query", "follow_up_action": "python_analysis",
            "python_task": "group_significance_test",
        }, question="不同渠道的客单价差异显著吗？")
        self.assertEqual(group["python_task"], "group_significance_test")
        self.assertEqual(group["follow_up_action"], "python_analysis")
        self.assertFalse(group["needs_visualization"])
        self.assertEqual(group["next_action"], "check_tool_inputs")
        self.assertEqual(group["sql_action"], "generate_sql")
        inferred = normalize_workflow_plan({"task_type": "comparison", "complexity": 2},
            question="广告投入和销售额有没有关系？")
        self.assertEqual(inferred["python_task"], "correlation_regression")
        check = check_python_prerequisites("correlation_regression", {
            "orders": {"order_id", "order_date", "status"},
            "order_items": {"order_id", "quantity", "unit_price"},
        })
        self.assertFalse(check["ok"])
        self.assertIn("ad_spend", check["reason"])


if __name__ == "__main__":
    unittest.main()
