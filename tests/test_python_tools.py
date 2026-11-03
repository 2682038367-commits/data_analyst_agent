"""Statistical Python tools use validated SQL rows, never generated code."""
import unittest

from src.python_tools import (
    check_python_prerequisites, chi_square_independence_test,
    correlation_regression, group_significance_test,
)
from src.workflow_planner import normalize_workflow_plan
from src.statistics_routing import bind_statistical_request


class PythonToolsTests(unittest.TestCase):
    def test_group_significance_has_reproducible_tests_and_interval(self):
        rows = [
            {"observation_id": f"{channel}-{index}", "group": channel,
             "value": base + index}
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
        self.assertEqual(first["regression"]["baseline_group"], "分销")
        self.assertEqual(first["regression"]["adjusted_for"], [])
        self.assertIn("线上", first["regression"]["group_effects"])

    def test_controlled_regression_removes_observed_confounding(self):
        rows = [
            {"observation_id": index, "group": "A" if index < 20 else "B",
             "value": 2 * (20 + index % 20 + (10 if index >= 20 else 0))
                      + ((index % 5) - 2) * 0.5,
             "control_numeric_1": 20 + index % 20 + (10 if index >= 20 else 0)}
            for index in range(40)
        ]
        unadjusted = group_significance_test([
            {key: value for key, value in row.items() if key != "control_numeric_1"}
            for row in rows
        ])
        adjusted = group_significance_test(rows)
        self.assertGreater(unadjusted["regression"]["group_effects"]["B"]["difference_vs_baseline"], 15)
        self.assertLess(abs(adjusted["regression"]["group_effects"]["B"]["difference_vs_baseline"]), 1)
        self.assertEqual(adjusted["regression"]["adjusted_for"], ["control_numeric_1"])
        self.assertGreater(adjusted["regression"]["omnibus_group_test"]["p_value"], 0.05)
        self.assertEqual(adjusted["status"], "ok")

    def test_controlled_regression_rejects_collinear_control(self):
        rows = [
            {"observation_id": index, "group": "A" if index < 10 else "B",
             "value": index, "control_category_1": "A" if index < 10 else "B"}
            for index in range(20)
        ]
        result = group_significance_test(rows)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIn("共线", result["reason"])

    def test_categorical_control_is_dummy_coded(self):
        rows = [
            {"observation_id": index, "group": "A" if index < 20 else "B",
             "control_category_1": "old" if index % 3 else "new",
             "value": 100 + (20 if index % 3 else 0) + index % 5}
            for index in range(40)
        ]
        result = group_significance_test(rows)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["regression"]["adjusted_for"], ["control_category_1"])
        self.assertLess(abs(result["regression"]["group_effects"]["B"]["difference_vs_baseline"]), 2)

    def test_degenerate_groups_are_json_safe(self):
        import json
        rows = [
            {"observation_id": index, "group": "线上" if index < 6 else "门店",
             "value": 100 if index < 6 else 200}
            for index in range(12)
        ]
        result = group_significance_test(rows)
        self.assertEqual(result["anova"]["f_statistic"], "infinite")
        json.dumps(result, allow_nan=False)

    def test_group_tool_rejects_aggregates_duplicates_and_small_groups(self):
        aggregate = [{"group": "线上", "value": 100},
                     {"group": "门店", "value": 200}]
        self.assertEqual(group_significance_test(aggregate)["status"], "insufficient_data")
        self.assertTrue(group_significance_test(aggregate)["retryable"])
        rows = [
            {"observation_id": index, "group": "线上" if index < 5 else "门店",
             "value": 100 + index}
            for index in range(10)
        ]
        rows[9]["observation_id"] = rows[0]["observation_id"]
        self.assertIn("唯一", group_significance_test(rows)["reason"])
        self.assertEqual(group_significance_test(rows[:6])["status"], "insufficient_data")
        self.assertFalse(group_significance_test(rows[:6])["retryable"])

    def test_daily_correlation_regression_and_missing_data(self):
        rows = [{"observation_id": f"2024-01-{index:02d}", "x": index,
                 "y": 2 * index + 5} for index in range(1, 21)]
        result = correlation_regression(rows)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["pearson_r"], 1.0)
        self.assertAlmostEqual(result["regression"]["slope"], 2.0)
        self.assertLess(result["permutation_p_value"], 0.05)
        self.assertIn("不证明", result["limitations"][0])
        self.assertEqual(correlation_regression(rows[:5])["status"], "insufficient_data")

    def test_generic_numeric_variables_need_no_advertising_fields(self):
        catalog = {"tables": [{"name": "samples", "columns": [
            {"name": "temperature", "qualified_name": "samples.temperature", "kind": "number"},
            {"name": "yield", "qualified_name": "samples.yield", "kind": "number"},
        ]}]}
        bound = bind_statistical_request(
            "temperature 与 yield 是否相关？", catalog, "group_significance_test",
            {"x": "samples.temperature", "y": "samples.yield"},
        )
        self.assertTrue(bound["ok"])
        self.assertEqual(bound["task"], "correlation_regression")
        self.assertEqual(bound["bindings"]["x"]["source"], "samples.temperature")
        rows = [{"observation_id": index, "x": index - 10, "y": 2 * index - 20}
                for index in range(20)]
        self.assertEqual(correlation_regression(rows)["status"], "ok")

    def test_chi_square_independence_and_sparse_fisher(self):
        rows = [
            {"observation_id": index, "x_category": "A" if index < 20 else "B",
             "y_category": "yes" if index < 18 or 20 <= index < 22 else "no"}
            for index in range(40)
        ]
        result = chi_square_independence_test(rows)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["degrees_of_freedom"], 1)
        self.assertEqual(result["p_method"], "permutation_chi_square")
        self.assertLess(result["p_value"], 0.05)
        self.assertAlmostEqual(result["cramers_v"], 0.8)
        sparse = rows[:3] + rows[20:]
        sparse_result = chi_square_independence_test(sparse)
        self.assertEqual(sparse_result["p_method"], "fisher_exact_two_sided")
        self.assertGreaterEqual(sparse_result["p_value"], 0)
        self.assertLessEqual(sparse_result["p_value"], 1)
        self.assertEqual(chi_square_independence_test(rows[:2])["status"], "insufficient_data")
        duplicate = [dict(row) for row in rows]
        duplicate[1]["observation_id"] = duplicate[0]["observation_id"]
        self.assertTrue(chi_square_independence_test(duplicate)["retryable"])

    def test_two_categorical_fields_route_to_chi_square(self):
        catalog = {"tables": [{"name": "samples", "columns": [
            {"name": "channel", "qualified_name": "samples.channel", "kind": "text"},
            {"name": "segment", "qualified_name": "samples.segment", "kind": "text"},
        ]}]}
        bound = bind_statistical_request(
            "channel 与 segment 是否有关联？", catalog, "correlation_regression",
            {"x_category": "samples.channel", "y_category": "samples.segment"},
        )
        self.assertTrue(bound["ok"])
        self.assertEqual(bound["task"], "chi_square_independence_test")

    def test_control_binding_requires_real_field(self):
        catalog = {"tables": [{"name": "samples", "columns": [
            {"name": "channel", "qualified_name": "samples.channel", "kind": "text"},
            {"name": "revenue", "qualified_name": "samples.revenue", "kind": "number"},
            {"name": "age", "qualified_name": "samples.age", "kind": "number"},
        ]}]}
        question = "控制 age 后 channel 与 revenue 的差异显著吗？"
        bound = bind_statistical_request(question, catalog, "group_significance_test", {
            "group": "samples.channel", "value": "samples.revenue",
            "controls": ["samples.age"],
        })
        self.assertTrue(bound["ok"])
        self.assertEqual(bound["bindings"]["controls"][0]["column_alias"], "control_numeric_1")
        inferred_main = bind_statistical_request(question, catalog, "group_significance_test", {
            "controls": ["samples.age"],
        })
        self.assertTrue(inferred_main["ok"])
        self.assertEqual(inferred_main["bindings"]["value"]["source"], "samples.revenue")
        inferred_control = bind_statistical_request(question, catalog, "group_significance_test")
        self.assertTrue(inferred_control["ok"])
        self.assertEqual(inferred_control["bindings"]["controls"][0]["source"], "samples.age")
        missing = bind_statistical_request(question, catalog, "group_significance_test", {
            "group": "samples.channel", "value": "samples.revenue", "controls": ["samples.unknown"],
        })
        self.assertFalse(missing["ok"])
        omitted = bind_statistical_request(question, catalog, "group_significance_test", {
            "group": "samples.channel", "value": "samples.revenue",
        })
        self.assertTrue(omitted["ok"])
        self.assertEqual(omitted["bindings"]["controls"][0]["source"], "samples.age")
        unavailable = bind_statistical_request(
            "控制 unknown 后 channel 与 revenue 的差异显著吗？", catalog,
            "group_significance_test", {"group": "samples.channel", "value": "samples.revenue"},
        )
        self.assertFalse(unavailable["ok"])
        too_many = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "stat_variables": {"controls": ["a", "b", "c", "d"]},
        }, question=question)
        self.assertEqual(len(too_many["stat_variables"]["controls"]), 4)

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
        self.assertEqual(recovered["python_task"], "auto_statistical_test")
        self.assertEqual(recovered["next_action"], "check_tool_inputs")

    def test_planner_selects_registered_tool_and_missing_spend_is_blocked(self):
        group = normalize_workflow_plan({
            "task_type": "comparison", "complexity": 2,
            "next_action": "sql_query", "follow_up_action": "python_analysis",
            "python_task": "group_significance_test",
        }, question="不同渠道的客单价差异显著吗？")
        self.assertEqual(group["python_task"], "auto_statistical_test")
        self.assertEqual(group["follow_up_action"], "python_analysis")
        self.assertFalse(group["needs_visualization"])
        self.assertEqual(group["next_action"], "check_tool_inputs")
        self.assertEqual(group["sql_action"], "generate_sql")
        inferred = normalize_workflow_plan({"task_type": "comparison", "complexity": 2},
            question="广告投入和销售额有没有关系？")
        self.assertEqual(inferred["python_task"], "auto_statistical_test")
        check = check_python_prerequisites("correlation_regression", {})
        self.assertFalse(check["ok"])
        self.assertIn("变量绑定", check["reason"])


if __name__ == "__main__":
    unittest.main()
