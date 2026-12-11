from __future__ import annotations

import unittest

from src.analysis_spec import build_analysis_spec
from src.result_validator import validate_result, validate_strict_result


class ResultValidatorTests(unittest.TestCase):
    def test_empty_result(self) -> None:
        report = validate_result([], ["销售额"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["issues"][0]["code"], "empty_result")

    def test_detects_retention_out_of_range(self) -> None:
        report = validate_result([{"月份": "2024-01", "次月留存率": 1.2}], ["月份", "次月留存率"])
        self.assertIn("retention_out_of_range", {item["code"] for item in report["issues"]})

    def test_detects_ratio_over_one_hundred_percent(self) -> None:
        report = validate_result([{"渠道": "线上", "销售占比": 101}], ["渠道", "销售占比"])
        self.assertIn("rate_out_of_range", {item["code"] for item in report["issues"]})

    def test_negative_year_over_year_change_is_valid(self) -> None:
        rows = [{
            "2023年GMV": 473262.02,
            "2024年GMV": 449835.55,
            "GMV绝对变化额(2024相比2023)": -23426.47,
            "GMV同比变化率(2024相比2023,小数)": -0.0495,
        }]
        columns = list(rows[0])
        base = validate_result(rows, columns)
        strong = validate_strict_result(rows, columns, base)
        self.assertTrue(base["ok"], base["issues"])
        self.assertTrue(strong["ok"], strong["issues"])

    def test_growth_above_one_hundred_percent_is_valid(self) -> None:
        rows = [{"销售额环比增长率_小数": 1.5}]
        base = validate_result(rows, list(rows[0]))
        strong = validate_strict_result(rows, list(rows[0]), base)
        self.assertTrue(base["ok"], base["issues"])
        self.assertTrue(strong["ok"], strong["issues"])

    def test_retention_level_remains_bounded_but_its_change_can_be_negative(self) -> None:
        rows = [{"次日留存率": 1.2, "次日留存率同比变化率_小数": -0.2}]
        base = validate_result(rows, list(rows[0]))
        strong = validate_strict_result(rows, list(rows[0]), base)
        self.assertEqual({item["code"] for item in base["issues"]}, {"retention_out_of_range"})
        self.assertEqual({item["column"] for item in strong["issues"]}, {"次日留存率"})

    def test_detects_negative_amount_but_allows_negative_profit(self) -> None:
        bad = validate_result([{"销售额": -1}], ["销售额"])
        allowed = validate_result([{"利润": -1}], ["利润"])
        self.assertIn("unexpected_negative_amount", {item["code"] for item in bad["issues"]})
        self.assertTrue(allowed["ok"])

    def test_detects_total_mismatch(self) -> None:
        rows = [
            {"品类": "A", "销售额": 30},
            {"品类": "B", "销售额": 40},
            {"品类": "合计", "销售额": 100},
        ]
        report = validate_result(rows, ["品类", "销售额"])
        self.assertIn("total_mismatch", {item["code"] for item in report["issues"]})

    def test_accepts_consistent_total(self) -> None:
        rows = [
            {"品类": "A", "销售额": 30},
            {"品类": "B", "销售额": 70},
            {"品类": "合计", "销售额": 100},
        ]
        self.assertTrue(validate_result(rows, ["品类", "销售额"])["ok"])

    def test_detects_exact_duplicates(self) -> None:
        rows = [{"城市": "上海", "订单数": 2}, {"城市": "上海", "订单数": 2}]
        report = validate_result(rows, ["城市", "订单数"])
        self.assertIn("duplicate_rows", {item["code"] for item in report["issues"]})

    def test_detects_top_n_mismatch(self) -> None:
        rows = [{"客户": str(index)} for index in range(6)]
        report = validate_result(rows, ["客户"], question="消费最高的前 5 名客户")
        self.assertIn("top_n_row_count_mismatch", {item["code"] for item in report["issues"]})

    def test_per_month_top_three_accepts_31_total_rows(self) -> None:
        rows = [{"order_month": f"2024-{month:02d}", "order_rank": rank}
                for month in range(2, 13)
                for rank in range(1, 2 if month == 9 else 4)]
        self.assertEqual(len(rows), 31)
        report = validate_result(rows, list(rows[0]), question="2024年每个月Top3订单及集中度")
        self.assertTrue(report["ok"], report["issues"])

        rows.append({"order_month": "2024-06", "order_rank": 4})
        report = validate_result(rows, list(rows[0]), question="按月取金额最大的前3笔订单")
        issue = next(item for item in report["issues"] if item["code"] == "top_n_group_row_count_mismatch")
        self.assertIn("2024-06", issue["message"])
        self.assertEqual(issue["observed"], 4)

    def test_monthly_top_three_concentration_uses_summary_grain(self) -> None:
        rows = [{"月份": f"2024-{month:02d}", "Top3集中度": 0.5} for month in range(1, 13)]
        question = "2024年每月Top3订单集中度"
        self.assertTrue(validate_result(rows, list(rows[0]), question=question)["ok"])

        rows.append({"月份": "2024-05", "Top3集中度": 0.7})
        report = validate_result(rows, list(rows[0]), question=question)
        self.assertIn("top_n_summary_grain_mismatch", {item["code"] for item in report["issues"]})

    def test_top_three_months_remains_global_even_with_a_month_column(self) -> None:
        rows = [{"月份": f"2024-{month:02d}", "GMV": 100 * month} for month in range(1, 5)]
        report = validate_result(rows, list(rows[0]), question="按月统计GMV，找出GMV最高的前3个月")
        self.assertIn("top_n_row_count_mismatch", {item["code"] for item in report["issues"]})

    def test_shared_spec_decides_grain_before_results_are_available(self) -> None:
        rows = [{"month": "2024-01", "order_id": 1}, {"month": "2024-01", "order_id": 2}]
        detail = build_analysis_spec("2024年每月 GMV 最高的前3笔订单明细")
        summary = build_analysis_spec("2024年各月的Top3订单集中度")
        self.assertEqual(detail["time_range"], {"start": "2024-01-01", "end_exclusive": "2025-01-01"})
        self.assertEqual(detail["group_by"], ["month"])
        self.assertEqual(detail["ranking"], {"limit": 3, "scope": "per_group", "order": "desc"})
        self.assertTrue(validate_result(rows, list(rows[0]), analysis_spec=detail)["ok"])
        report = validate_result(rows, list(rows[0]), analysis_spec=summary)
        self.assertIn("top_n_summary_grain_mismatch", {item["code"] for item in report["issues"]})

        report = validate_result([{"order_id": 1}], ["order_id"], analysis_spec=detail)
        self.assertIn("top_n_missing_group_columns", {item["code"] for item in report["issues"]})


    def test_two_partition_keys_are_checked_together(self) -> None:
        spec = build_analysis_spec("按月份和渠道取 Top 3 订单")
        rows = [{"month": "2024-09", "channel": channel, "order_id": rank}
                for channel in ("线上", "门店") for rank in range(1, 4)]
        self.assertEqual(spec["group_by"], ["month", "channel"])
        self.assertTrue(validate_result(rows, list(rows[0]), analysis_spec=spec)["ok"])

    def test_sorting_metric_is_not_a_partition_or_time_range(self) -> None:
        spec = build_analysis_spec("在2024年前6个月内，按用户数排名找Top 3城市")
        self.assertEqual(spec["group_by"], [])
        self.assertEqual(spec["ranking"]["limit"], 3)
        self.assertIsNone(spec["time_range"])

    def test_detects_excessive_row_count(self) -> None:
        rows = [{"订单": index} for index in range(3)]
        report = validate_result(rows, ["订单"], max_rows=2)
        self.assertIn("excessive_row_count", {item["code"] for item in report["issues"]})


if __name__ == "__main__":
    unittest.main()

