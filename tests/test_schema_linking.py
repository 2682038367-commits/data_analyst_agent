from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.schema_linking import (
    build_schema_catalog,
    load_or_build_schema_catalog,
    link_question_to_schema,
    link_schema,
    render_linked_schema,
)


class SchemaLinkingTests(unittest.TestCase):
    def setUp(self) -> None:
        handle = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        handle.close()
        self.db_path = Path(handle.name)
        connection = sqlite3.connect(self.db_path)
        try:
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT,
                    email TEXT,
                    city TEXT,
                    segment TEXT
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER REFERENCES customers(customer_id),
                    order_date TEXT,
                    status TEXT,
                    channel TEXT
                );
                CREATE TABLE order_items (
                    order_item_id INTEGER PRIMARY KEY,
                    order_id INTEGER REFERENCES orders(order_id),
                    quantity INTEGER,
                    unit_price REAL
                );
                INSERT INTO customers VALUES
                    (1, '张三', 'zhang@example.com', '上海', '企业'),
                    (2, '李四', 'li@example.com', '北京', '个人');
                INSERT INTO orders VALUES
                    (10, 1, '2024-01-01', '已完成', '线上'),
                    (11, 2, '2024-01-02', '已取消', '门店');
                INSERT INTO order_items VALUES
                    (100, 10, 2, 100.0),
                    (101, 11, 1, 80.0);
                """
            )
            connection.commit()
        finally:
            connection.close()

    def tearDown(self) -> None:
        self.db_path.unlink(missing_ok=True)
        self.db_path.with_name(
            self.db_path.name + ".schema_catalog.json"
        ).unlink(missing_ok=True)

    def test_catalog_reads_metadata_fk_and_safe_enum_values(self) -> None:
        catalog = build_schema_catalog(self.db_path)
        self.assertEqual(
            [table["name"] for table in catalog["tables"]],
            ["customers", "order_items", "orders"],
        )
        self.assertEqual(len(catalog["foreign_keys"]), 2)
        columns = {
            column["qualified_name"]: column
            for table in catalog["tables"]
            for column in table["columns"]
        }
        self.assertEqual(columns["customers.city"]["sample_values"], ["上海", "北京"])
        self.assertEqual(columns["customers.email"]["sample_values"], [])
        self.assertTrue(columns["customers.customer_id"]["primary_key"])

    def test_links_values_metrics_and_required_join_path(self) -> None:
        catalog = build_schema_catalog(self.db_path)
        links = link_schema("上海企业客户中平均客单价最高的前 5 位", catalog)
        self.assertEqual(set(links["tables"]), {"customers", "orders", "order_items"})
        self.assertIn("客单价", [metric["name"] for metric in links["metric_links"]])
        self.assertIn(
            ("上海", "customers.city"),
            [(item["mention"], item["column"]) for item in links["value_links"]],
        )
        joins = {
            (item["from_table"], item["to_table"])
            for item in links["join_paths"]
        }
        self.assertEqual(joins, {("orders", "customers"), ("order_items", "orders")})

    def test_metric_dependencies_add_tables_not_named_by_user(self) -> None:
        catalog = build_schema_catalog(self.db_path)
        paying = link_schema("2024 年有多少位去重付费客户？", catalog)
        self.assertIn("orders", paying["tables"])
        self.assertIn("付费客户数", [item["name"] for item in paying["metric_links"]])

        units = link_schema("2024 年售出了多少件商品？", catalog)
        self.assertEqual(
            set(units["tables"]), {"orders", "order_items"},
        )
        self.assertIn("商品销量", [item["name"] for item in units["metric_links"]])

    def test_falls_back_to_all_tables_for_unknown_question(self) -> None:
        catalog = build_schema_catalog(self.db_path)
        links = link_schema("完全无法匹配的术语", catalog)
        self.assertTrue(links["fallback_all_tables"])
        self.assertEqual(len(links["tables"]), 3)

    def test_rendered_schema_contains_explicit_links(self) -> None:
        catalog, links, schema = link_question_to_schema(
            "线上渠道订单量", self.db_path
        )
        self.assertEqual(catalog["version"], 3)
        self.assertIn("orders.channel", {item["column"] for item in links["value_links"]})
        self.assertIn("## 字段值链接", schema)
        self.assertIn("## 业务指标", schema)
        self.assertIn("线上", schema)
        self.assertEqual(render_linked_schema(catalog, links), schema)

    def test_catalog_is_persisted_and_reused(self) -> None:
        output = self.db_path.with_name("catalog.json")
        try:
            first = load_or_build_schema_catalog(
                self.db_path, catalog_path=output, force_rebuild=True
            )
            second = load_or_build_schema_catalog(self.db_path, catalog_path=output)
            self.assertEqual(first["generated_at"], second["generated_at"])
            self.assertTrue(output.exists())
        finally:
            output.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
