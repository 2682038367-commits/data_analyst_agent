"""Unit tests for deterministic SQL risk scoring and strict result checks."""
import unittest

from src.result_validator import validate_result, validate_strict_result
from src.sql_risk import score_sql_risk


class SqlRiskTests(unittest.TestCase):
    def test_low_medium_high_thresholds(self):
        low = score_sql_risk("SELECT COUNT(*) FROM orders", "2024 年订单数")
        self.assertEqual((low["score"], low["tier"]), (1, "low"))
        medium = score_sql_risk(
            "SELECT COUNT(*) FROM orders o JOIN order_items i ON o.order_id=i.order_id",
            "订单明细数量",
        )
        self.assertEqual((medium["score"], medium["tier"]), (3, "medium"))
        high = score_sql_risk(
            "SELECT COUNT(*) FROM customers c JOIN orders o ON c.customer_id=o.customer_id "
            "JOIN order_items i ON o.order_id=i.order_id",
            "付费用户数",
        )
        self.assertGreaterEqual(high["score"], 5)
        self.assertEqual(high["tier"], "high")
        self.assertTrue(high["strong_validation"])

    def test_comma_join_and_complex_time_are_scored(self):
        comma = score_sql_risk(
            "SELECT COUNT(*) FROM orders o, order_items i WHERE o.order_id=i.order_id",
            "订单明细数量",
        )
        self.assertEqual(comma["tier"], "medium")
        self.assertIn("join", {item["feature"] for item in comma["features"]})
        time_sql = score_sql_risk(
            "SELECT strftime('%Y-%m', order_date) AS month FROM orders",
            "月度趋势",
        )
        self.assertEqual(time_sql["tier"], "medium")
        self.assertIn("complex_time_window", {item["feature"] for item in time_sql["features"]})

    def test_ratio_cohort_and_sql_literals(self):
        ratio = score_sql_risk("SELECT 0.5 AS rate FROM orders", "转化率")
        self.assertEqual(ratio["score"], 2)
        cohort = score_sql_risk("SELECT COUNT(*) FROM orders", "新用户次日留存")
        self.assertGreaterEqual(cohort["score"], 4)
        literal = score_sql_risk("SELECT 'JOIN COUNT(' AS text FROM orders -- JOIN users", "文本")
        self.assertEqual(literal["score"], 0)

    def test_strict_checks_null_metric_and_decimal_ratio(self):
        rows = [{"转化率_小数": 1.2, "用户数": None}]
        base = validate_result(rows, list(rows[0]))
        self.assertTrue(base["ok"])
        strong = validate_strict_result(rows, list(rows[0]), base)
        self.assertFalse(strong["ok"])
        self.assertEqual(
            {issue["code"] for issue in strong["issues"]},
            {"all_null_metric", "decimal_ratio_out_of_range"},
        )


if __name__ == "__main__":
    unittest.main()
