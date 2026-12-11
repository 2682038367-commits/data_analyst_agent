"""Small, read-only PyMySQL adapter matching the project's SQLite row interface."""
from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Mapping, Sequence

from . import config


class DatabaseRow(dict):
    """Mapping row that also accepts SQLite-style integer column indexes."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


def _safe_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.hex()
    return value


class MySQLCursor:
    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor
        self.description = cursor.description

    def _row(self, raw: Mapping[str, Any] | None) -> DatabaseRow | None:
        return (DatabaseRow({key: _safe_value(value) for key, value in raw.items()})
                if raw is not None else None)

    def fetchone(self) -> DatabaseRow | None:
        return self._row(self._cursor.fetchone())

    def fetchall(self) -> list[DatabaseRow]:
        return [self._row(row) for row in self._cursor.fetchall()]

    def fetchmany(self, size: int) -> list[DatabaseRow]:
        return [self._row(row) for row in self._cursor.fetchmany(size)]


class MySQLConnection:
    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def execute(self, sql: str, params: Sequence[Any] = ()) -> MySQLCursor:
        cursor = self._raw.cursor()
        try:
            cursor.execute(sql.replace("?", "%s") if params else sql, params)
            return MySQLCursor(cursor)
        except Exception:
            cursor.close()
            raise

    def close(self) -> None:
        # Closing the connection rolls back the read-only transaction. Avoid
        # draining a large server-side result merely to issue ROLLBACK.
        self._raw.close()


def get_mysql_connection() -> MySQLConnection:
    """Connect only to the configured schema and begin a read-only transaction."""
    if not config.MYSQL_USER or not config.MYSQL_DATABASE:
        raise ValueError("MySQL 连接缺少 MYSQL_USER 或 MYSQL_DATABASE")
    if (config.MYSQL_HOST not in {"127.0.0.1", "localhost", "::1"}
            and not config.MYSQL_SSL_CA and not config.MYSQL_ALLOW_INSECURE_REMOTE):
        raise ValueError("远程 MySQL 需要 MYSQL_SSL_CA 验证 TLS；仅在可信私网中才设置 MYSQL_ALLOW_INSECURE_REMOTE=1")
    try:
        import pymysql
    except ImportError as exc:
        raise RuntimeError("MySQL 驱动未安装；请运行 pip install -r requirements.txt") from exc
    kwargs: dict[str, Any] = {
        "host": config.MYSQL_HOST,
        "port": config.MYSQL_PORT,
        "user": config.MYSQL_USER,
        "password": config.MYSQL_PASSWORD,
        "database": config.MYSQL_DATABASE,
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.SSDictCursor,
        "autocommit": False,
        "connect_timeout": config.MYSQL_CONNECT_TIMEOUT,
        "read_timeout": config.MYSQL_READ_TIMEOUT,
        "write_timeout": config.MYSQL_READ_TIMEOUT,
        "local_infile": False,
    }
    if config.MYSQL_SSL_CA:
        kwargs.update(ssl_ca=config.MYSQL_SSL_CA,
                      ssl_verify_cert=True, ssl_verify_identity=True)
    raw = pymysql.connect(**kwargs)
    try:
        with raw.cursor() as cursor:
            cursor.execute("START TRANSACTION READ ONLY")
    except Exception:
        raw.close()
        raise
    return MySQLConnection(raw)


def quote_identifier(value: str) -> str:
    return "`" + value.replace("`", "``") + "`"


def list_mysql_tables(connection: MySQLConnection) -> list[str]:
    rows = connection.execute(
        "SELECT TABLE_NAME FROM information_schema.TABLES "
        "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE IN ('BASE TABLE', 'VIEW') "
        "ORDER BY TABLE_NAME"
    ).fetchall()
    return [str(row[0]) for row in rows]


def mysql_table_columns(connection: MySQLConnection, table: str) -> list[DatabaseRow]:
    return connection.execute(
        "SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE, COLUMN_DEFAULT, COLUMN_KEY, "
        "ORDINAL_POSITION FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION",
        (table,),
    ).fetchall()
