from __future__ import annotations

import sys
import types
import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import patch

from src import config
from src.db import init_db
from src.graph import check_sql_safe
from src.mysql_backend import DatabaseRow, MySQLConnection, get_mysql_connection
from src.schema_linking import build_schema_catalog, load_or_build_schema_catalog


class FakeCursor:
    description = (("amount",), ("day",))

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.sql = None
        self.params = None
        self.closed = False

    def execute(self, sql, params=()):
        self.sql, self.params = sql, params

    def fetchone(self):
        return self.rows.pop(0) if self.rows else None

    def fetchall(self):
        rows, self.rows = self.rows, []
        return rows

    def fetchmany(self, size):
        rows, self.rows = self.rows[:size], self.rows[size:]
        return rows

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class FakeRawConnection:
    def __init__(self):
        self.cursors = []
        self.closed = False

    def cursor(self):
        cursor = FakeCursor()
        self.cursors.append(cursor)
        return cursor

    def close(self):
        self.closed = True


class FakeCatalogConnection:
    def __init__(self):
        self.queries = []
        self.closed = False

    def execute(self, sql, params=()):
        self.queries.append((sql, params))
        if "information_schema.TABLES" in sql:
            return FakeCursor([DatabaseRow(TABLE_NAME="orders")])
        if "information_schema.COLUMNS" in sql:
            return FakeCursor([
                DatabaseRow(COLUMN_NAME="id", COLUMN_TYPE="bigint", IS_NULLABLE="NO",
                            COLUMN_DEFAULT=None, COLUMN_KEY="PRI", ORDINAL_POSITION=1),
                DatabaseRow(COLUMN_NAME="amount", COLUMN_TYPE="decimal(10,2)", IS_NULLABLE="YES",
                            COLUMN_DEFAULT=None, COLUMN_KEY="", ORDINAL_POSITION=2),
            ])
        if "information_schema.KEY_COLUMN_USAGE" in sql:
            return FakeCursor([])
        raise AssertionError(f"Unexpected query: {sql}")

    def close(self):
        self.closed = True


class MySQLBackendTests(unittest.TestCase):
    def test_connection_starts_read_only_transaction_and_uses_streaming_cursor(self):
        raw = FakeRawConnection()
        seen = {}

        def connect(**kwargs):
            seen.update(kwargs)
            return raw

        fake_pymysql = types.SimpleNamespace(
            connect=connect, cursors=types.SimpleNamespace(SSDictCursor=object())
        )
        with patch.dict(sys.modules, {"pymysql": fake_pymysql}), \
                patch.object(config, "MYSQL_USER", "readonly"), \
                patch.object(config, "MYSQL_DATABASE", "business"), \
                patch.object(config, "MYSQL_HOST", "127.0.0.1"):
            connection = get_mysql_connection()
        self.assertEqual(raw.cursors[0].sql, "START TRANSACTION READ ONLY")
        self.assertIs(seen["cursorclass"], fake_pymysql.cursors.SSDictCursor)
        self.assertFalse(seen["local_infile"])
        self.assertFalse(seen["autocommit"])
        connection.close()
        self.assertTrue(raw.closed)

    def test_remote_connection_requires_verified_tls_by_default(self):
        with patch.object(config, "MYSQL_USER", "readonly"), \
                patch.object(config, "MYSQL_DATABASE", "business"), \
                patch.object(config, "MYSQL_HOST", "db.example.com"), \
                patch.object(config, "MYSQL_SSL_CA", ""), \
                patch.object(config, "MYSQL_ALLOW_INSECURE_REMOTE", False):
            with self.assertRaisesRegex(ValueError, "MYSQL_SSL_CA"):
                get_mysql_connection()

    def test_adapter_preserves_sqlite_style_rows_and_converts_values(self):
        raw = FakeRawConnection()
        connection = MySQLConnection(raw)
        cursor = connection.execute("SELECT ?", (1,))
        self.assertEqual(raw.cursors[0].sql, "SELECT %s")
        self.assertEqual(raw.cursors[0].params, (1,))
        raw.cursors[0].rows = [{"amount": Decimal("3.25"), "day": date(2024, 1, 1)}]
        row = cursor.fetchone()
        self.assertEqual(row[0], 3.25)
        self.assertEqual(dict(row), {"amount": 3.25, "day": "2024-01-01"})

    def test_catalog_uses_metadata_only_and_never_seeds_business_database(self):
        from src import db, schema_linking

        connections = []

        def new_connection(*_args, **_kwargs):
            connection = FakeCatalogConnection()
            connections.append(connection)
            return connection

        with patch.object(config, "DB_BACKEND", "mysql"), \
                patch.object(db, "get_connection", side_effect=new_connection), \
                patch.object(schema_linking, "get_connection", side_effect=new_connection):
            init_db()
            catalog = build_schema_catalog()
            live_catalog = load_or_build_schema_catalog()
        self.assertEqual([table["name"] for table in catalog["tables"]], ["orders"])
        self.assertEqual(live_catalog["tables"][0]["columns"][0]["sample_values"], [])
        self.assertTrue(all(connection.closed for connection in connections))
        self.assertTrue(all("information_schema" in sql for connection in connections
                            for sql, _params in connection.queries))

    def test_mysql_safety_blocks_file_and_lock_operations(self):
        with patch.object(config, "DB_BACKEND", "mysql"):
            self.assertFalse(check_sql_safe("SELECT * FROM orders INTO OUTFILE '/tmp/data'")[0])
            self.assertFalse(check_sql_safe("SELECT GET_LOCK('x', 1)")[0])
            self.assertTrue(check_sql_safe("SELECT amount FROM orders")[0])


if __name__ == "__main__":
    unittest.main()
