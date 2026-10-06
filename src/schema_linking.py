"""Deterministic-first schema catalog and schema linking for SQLite.

The catalog is built from database metadata and bounded column profiling.  At
query time, user mentions are linked to tables, columns, low-cardinality
values, metrics, and the foreign-key paths required to join the selected
tables.  No LLM call is required, which makes this layer cheap, auditable, and
independently testable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .config import DB_PATH
from .db import get_connection


CATALOG_VERSION = 2
MAX_ENUM_VALUES = 20

# This small business glossary enriches the demo database. Unknown databases
# still work through identifiers, comments/DDL, values, and FK metadata.
TABLE_SEMANTICS: Dict[str, Dict[str, Any]] = {
    "customers": {
        "description": "客户基础信息",
        "synonyms": ["客户", "用户", "会员", "消费者", "买家", "客群"],
    },
    "orders": {
        "description": "订单主表",
        "synonyms": ["订单", "交易", "下单", "购买", "成交"],
    },
    "order_items": {
        "description": "订单商品明细",
        "synonyms": ["订单明细", "商品明细", "销售明细", "购买明细"],
    },
    "products": {
        "description": "商品基础信息",
        "synonyms": ["商品", "产品", "品类", "SKU"],
    },
}

COLUMN_SEMANTICS: Dict[str, Dict[str, Any]] = {
    "customers.customer_id": {"description": "客户唯一标识", "synonyms": ["客户ID", "用户ID"]},
    "customers.name": {"description": "客户姓名", "synonyms": ["客户名称", "用户姓名"]},
    "customers.email": {"description": "客户邮箱", "synonyms": ["邮箱", "电子邮件"]},
    "customers.city": {"description": "客户所在城市", "synonyms": ["城市", "地区", "所在城市"]},
    "customers.segment": {"description": "客户类型", "synonyms": ["客户类型", "客户分群", "个人客户", "企业客户"]},
    "customers.signup_date": {"description": "客户注册日期", "synonyms": ["注册时间", "注册日期", "加入时间"]},
    "orders.order_id": {"description": "订单唯一标识", "synonyms": ["订单ID", "订单号"]},
    "orders.customer_id": {"description": "下单客户标识", "synonyms": ["客户ID", "用户ID"]},
    "orders.order_date": {"description": "订单日期", "synonyms": ["下单时间", "购买日期", "交易日期"]},
    "orders.status": {"description": "订单状态", "synonyms": ["状态", "支付状态", "完成状态"]},
    "orders.channel": {"description": "订单渠道", "synonyms": ["渠道", "销售渠道", "下单渠道", "来源"]},
    "order_items.order_item_id": {"description": "订单明细唯一标识", "synonyms": ["明细ID"]},
    "order_items.order_id": {"description": "所属订单标识", "synonyms": ["订单ID", "订单号"]},
    "order_items.product_id": {"description": "商品标识", "synonyms": ["商品ID", "产品ID"]},
    "order_items.quantity": {"description": "购买数量", "synonyms": ["数量", "件数", "销量"]},
    "order_items.unit_price": {"description": "成交单价", "synonyms": ["单价", "成交价", "售价"]},
    "products.product_id": {"description": "商品唯一标识", "synonyms": ["商品ID", "产品ID"]},
    "products.name": {"description": "商品名称", "synonyms": ["商品名", "产品名"]},
    "products.category": {"description": "商品品类", "synonyms": ["品类", "类别", "商品分类"]},
    "products.price": {"description": "商品标价", "synonyms": ["标价", "售价"]},
    "products.cost": {"description": "商品单位成本", "synonyms": ["成本", "单位成本"]},
}

METRIC_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "销售额",
        "synonyms": ["销售额", "营收", "收入", "成交额", "流水", "GMV", "消费金额", "消费"],
        "formula": "SUM(order_items.quantity * order_items.unit_price)",
        "required_columns": [
            "orders.order_id", "orders.status", "order_items.order_id",
            "order_items.quantity", "order_items.unit_price",
        ],
        "default_filters": ["orders.status = '已完成'"],
    },
    {
        "name": "利润",
        "synonyms": ["利润", "毛利", "盈利"],
        "formula": "SUM(order_items.quantity * (order_items.unit_price - products.cost))",
        "required_columns": [
            "orders.order_id", "orders.status", "order_items.order_id",
            "order_items.product_id", "order_items.quantity",
            "order_items.unit_price", "products.product_id", "products.cost",
        ],
        "default_filters": ["orders.status = '已完成'"],
    },
    {
        "name": "订单数",
        "synonyms": ["订单数", "订单量", "交易笔数", "成交订单"],
        "formula": "COUNT(DISTINCT orders.order_id)",
        "required_columns": ["orders.order_id"],
        "default_filters": [],
    },
    {
        "name": "客户数",
        "synonyms": ["客户数", "用户数", "人数", "购买客户数"],
        "formula": "COUNT(DISTINCT orders.customer_id)",
        "required_columns": ["orders.customer_id"],
        "default_filters": [],
    },
    {
        "name": "付费客户数",
        "synonyms": ["付费客户", "购买客户", "成交客户", "去重付费客户"],
        "formula": "COUNT(DISTINCT orders.customer_id)",
        "required_columns": [
            "orders.customer_id", "orders.order_date", "orders.status",
        ],
        "default_filters": ["orders.status = '已完成'"],
    },
    {
        "name": "商品销量",
        "synonyms": ["销量", "售出", "销售数量", "售出件数", "销售件数"],
        "formula": "SUM(order_items.quantity)",
        "required_columns": [
            "orders.order_id", "orders.order_date", "orders.status",
            "order_items.order_id", "order_items.quantity",
        ],
        "default_filters": ["orders.status = '已完成'"],
    },
    {
        "name": "客单价",
        "synonyms": ["客单价", "平均订单金额", "平均每单金额", "平均消费"],
        "formula": (
            "SUM(order_items.quantity * order_items.unit_price) / "
            "COUNT(DISTINCT orders.order_id)"
        ),
        "required_columns": [
            "orders.order_id", "orders.status", "order_items.order_id",
            "order_items.quantity", "order_items.unit_price",
        ],
        "default_filters": ["orders.status = '已完成'"],
    },
]

SENSITIVE_COLUMN_RE = re.compile(
    r"email|e_mail|phone|mobile|address|id_card|identity|password|token|secret|"
    r"(^|_)(full_?)?name$|邮箱|电话|手机|地址|身份证|密码|姓名",
    re.IGNORECASE,
)


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _normalize(value: Any) -> str:
    return re.sub(r"[\s_\-./]+", "", str(value).casefold())


def _identifier_terms(value: str) -> List[str]:
    raw = value.casefold()
    terms = [raw, raw.replace("_", " "), raw.replace("_", "")]
    terms.extend(part for part in raw.split("_") if len(part) > 1)
    return list(dict.fromkeys(terms))


def _semantic_entry(table: str, column: str | None = None) -> Dict[str, Any]:
    if column is None:
        return TABLE_SEMANTICS.get(table, {})
    return COLUMN_SEMANTICS.get(f"{table}.{column}", {})


def _column_kind(declared_type: str) -> str:
    upper = declared_type.upper()
    if any(token in upper for token in ("INT", "REAL", "NUM", "DEC", "DOUBLE", "FLOAT")):
        return "number"
    if any(token in upper for token in ("DATE", "TIME")):
        return "time"
    if any(token in upper for token in ("CHAR", "CLOB", "TEXT", "VARCHAR")):
        return "text"
    return "other"


def _profile_enum_values(
    connection: Any,
    table: str,
    column: str,
    declared_type: str,
    max_values: int,
) -> List[Any]:
    """Return bounded distinct values for safe, low-cardinality text columns."""
    if _column_kind(declared_type) != "text" or SENSITIVE_COLUMN_RE.search(column):
        return []
    table_sql = _quote_identifier(table)
    column_sql = _quote_identifier(column)
    rows = connection.execute(
        f"SELECT DISTINCT {column_sql} FROM {table_sql} "
        f"WHERE {column_sql} IS NOT NULL LIMIT ?",
        (max_values + 1,),
    ).fetchall()
    if len(rows) > max_values:
        return []
    values = []
    for row in rows:
        value = row[0]
        if value in (None, ""):
            continue
        text = str(value)
        if len(text) > 80 or any(character in text for character in "\r\n\t"):
            continue
        values.append(value)
    return values


def build_schema_catalog(
    db_path: Path | str = DB_PATH,
    *,
    max_enum_values: int = MAX_ENUM_VALUES,
) -> Dict[str, Any]:
    """Build a catalog from SQLite metadata and bounded value profiling."""
    connection = get_connection(db_path)
    try:
        table_rows = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables: List[Dict[str, Any]] = []
        foreign_keys: List[Dict[str, str]] = []
        for table_row in table_rows:
            table = str(table_row[0])
            ddl = str(table_row[1] or "")
            column_rows = connection.execute(
                f"PRAGMA table_info({_quote_identifier(table)})"
            ).fetchall()
            fk_rows = connection.execute(
                f"PRAGMA foreign_key_list({_quote_identifier(table)})"
            ).fetchall()
            columns: List[Dict[str, Any]] = []
            for row in column_rows:
                name = str(row[1])
                declared_type = str(row[2] or "")
                semantic = _semantic_entry(table, name)
                columns.append({
                    "name": name,
                    "qualified_name": f"{table}.{name}",
                    "type": declared_type,
                    "kind": _column_kind(declared_type),
                    "not_null": bool(row[3]),
                    "default": row[4],
                    "primary_key": bool(row[5]),
                    "description": str(semantic.get("description") or ""),
                    "synonyms": list(semantic.get("synonyms") or []),
                    "sample_values": _profile_enum_values(
                        connection, table, name, declared_type, max_enum_values
                    ),
                })
            for row in fk_rows:
                foreign_keys.append({
                    "from_table": table,
                    "from_column": str(row[3]),
                    "to_table": str(row[2]),
                    "to_column": str(row[4]),
                })
            table_semantic = _semantic_entry(table)
            tables.append({
                "name": table,
                "description": str(table_semantic.get("description") or ""),
                "synonyms": list(table_semantic.get("synonyms") or []),
                "ddl": ddl,
                "columns": columns,
            })
        schema_material = "\n".join(
            f"{row[0]}\n{row[1] or ''}" for row in table_rows
        )
        database_path = Path(db_path).resolve()
        return {
            "version": CATALOG_VERSION,
            "database": str(database_path),
            "schema_hash": hashlib.sha256(schema_material.encode("utf-8")).hexdigest(),
            "database_mtime_ns": (
                database_path.stat().st_mtime_ns if database_path.exists() else None
            ),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "tables": tables,
            "foreign_keys": foreign_keys,
            "metrics": [dict(metric) for metric in METRIC_DEFINITIONS],
        }
    finally:
        connection.close()


def _catalog_path_for(db_path: Path | str) -> Path:
    path = Path(db_path)
    return path.with_name(path.name + ".schema_catalog.json")


def _current_database_signature(db_path: Path | str) -> tuple[str, int | None]:
    path = Path(db_path).resolve()
    connection = get_connection(path)
    try:
        rows = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        material = "\n".join(f"{row[0]}\n{row[1] or ''}" for row in rows)
    finally:
        connection.close()
    return (
        hashlib.sha256(material.encode("utf-8")).hexdigest(),
        path.stat().st_mtime_ns if path.exists() else None,
    )


def load_or_build_schema_catalog(
    db_path: Path | str = DB_PATH,
    *,
    catalog_path: Path | str | None = None,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Load a valid catalog or rebuild it after schema/data changes.

    The database mtime also participates in invalidation so newly observed
    low-cardinality values become linkable without requiring a schema change.
    """
    database_path = Path(db_path).resolve()
    target = Path(catalog_path) if catalog_path is not None else _catalog_path_for(database_path)
    schema_hash, database_mtime_ns = _current_database_signature(database_path)
    if not force_rebuild and target.exists():
        try:
            cached = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("version") == CATALOG_VERSION
            and cached.get("database") == str(database_path)
            and cached.get("schema_hash") == schema_hash
            and cached.get("database_mtime_ns") == database_mtime_ns
        ):
            return cached
    catalog = build_schema_catalog(database_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(target)
    return catalog


def _aliases_for_table(table: Mapping[str, Any]) -> Iterable[str]:
    yield from _identifier_terms(str(table["name"]))
    if table.get("description"):
        yield str(table["description"])
    yield from (str(value) for value in table.get("synonyms") or [])


def _aliases_for_column(column: Mapping[str, Any]) -> Iterable[str]:
    yield from _identifier_terms(str(column["name"]))
    if column.get("description"):
        yield str(column["description"])
    yield from (str(value) for value in column.get("synonyms") or [])


def _match_score(question_normalized: str, aliases: Iterable[str]) -> float:
    best = 0.0
    for alias in aliases:
        normalized = _normalize(alias)
        if len(normalized) < 2 or normalized not in question_normalized:
            continue
        best = max(best, 1.0 + min(len(normalized), 12) / 12)
    return best


def _column_lookup(catalog: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(column["qualified_name"]): column
        for table in catalog.get("tables") or []
        for column in table.get("columns") or []
    }


def _foreign_key_path(
    start: str,
    target: str,
    foreign_keys: Sequence[Mapping[str, str]],
) -> List[Dict[str, str]]:
    if start == target:
        return []
    graph: Dict[str, List[tuple[str, Dict[str, str]]]] = {}
    for raw_fk in foreign_keys:
        fk = dict(raw_fk)
        left, right = fk["from_table"], fk["to_table"]
        graph.setdefault(left, []).append((right, fk))
        graph.setdefault(right, []).append((left, fk))
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        table, path = queue.popleft()
        for neighbor, fk in graph.get(table, []):
            if neighbor in visited:
                continue
            next_path = [*path, fk]
            if neighbor == target:
                return next_path
            visited.add(neighbor)
            queue.append((neighbor, next_path))
    return []


def _expand_join_paths(
    selected_tables: Sequence[str],
    foreign_keys: Sequence[Mapping[str, str]],
) -> tuple[List[str], List[Dict[str, str]]]:
    if not selected_tables:
        return [], []
    expanded = list(dict.fromkeys(selected_tables))
    joins: List[Dict[str, str]] = []
    connected = {expanded[0]}
    for target in expanded[1:]:
        best_path: List[Dict[str, str]] | None = None
        for start in connected:
            candidate = _foreign_key_path(start, target, foreign_keys)
            if candidate and (best_path is None or len(candidate) < len(best_path)):
                best_path = candidate
        if best_path:
            for fk in best_path:
                if fk not in joins:
                    joins.append(fk)
                connected.update((fk["from_table"], fk["to_table"]))
                if fk["from_table"] not in expanded:
                    expanded.append(fk["from_table"])
                if fk["to_table"] not in expanded:
                    expanded.append(fk["to_table"])
        connected.add(target)
    return expanded, joins


def link_schema(
    question: str,
    catalog: Mapping[str, Any],
    *,
    max_columns: int = 24,
    expand_neighbors: bool = False,
) -> Dict[str, Any]:
    """Link a question to schema elements and the join paths between them."""
    normalized_question = _normalize(question)
    column_candidates: List[Dict[str, Any]] = []
    table_scores: Dict[str, float] = {}
    value_links: List[Dict[str, Any]] = []

    for table in catalog.get("tables") or []:
        table_name = str(table["name"])
        table_score = _match_score(normalized_question, _aliases_for_table(table))
        if table_score:
            table_scores[table_name] = table_score
        for column in table.get("columns") or []:
            score = _match_score(normalized_question, _aliases_for_column(column))
            if score:
                column_candidates.append({
                    "name": str(column["qualified_name"]),
                    "score": round(score + table_score * 0.15, 4),
                    "reason": "字段名、描述或同义词匹配",
                })
                table_scores[table_name] = max(table_scores.get(table_name, 0), score)
            for value in column.get("sample_values") or []:
                normalized_value = _normalize(value)
                if not normalized_value or normalized_value not in normalized_question:
                    continue
                value_links.append({
                    "mention": str(value),
                    "column": str(column["qualified_name"]),
                    "value": value,
                })
                table_scores[table_name] = max(table_scores.get(table_name, 0), 2.5)
                column_candidates.append({
                    "name": str(column["qualified_name"]),
                    "score": 2.5,
                    "reason": f"字段值匹配：{value}",
                })

    metric_links: List[Dict[str, Any]] = []
    required_columns: List[str] = []
    available_columns = _column_lookup(catalog)
    for metric in catalog.get("metrics") or []:
        matched = [
            str(alias) for alias in metric.get("synonyms") or []
            if len(_normalize(alias)) >= 2 and _normalize(alias) in normalized_question
        ]
        if not matched:
            continue
        metric_columns = [str(value) for value in metric.get("required_columns") or []]
        if any(column not in available_columns for column in metric_columns):
            continue
        metric_links.append({
            "name": metric["name"],
            "mention": max(matched, key=len),
            "formula": metric["formula"],
            "default_filters": list(metric.get("default_filters") or []),
            "required_columns": metric_columns,
        })
        required_columns.extend(metric_columns)

    # Keep the best explanation when a column matched through several routes.
    best_columns: Dict[str, Dict[str, Any]] = {}
    for candidate in column_candidates:
        existing = best_columns.get(candidate["name"])
        if existing is None or candidate["score"] > existing["score"]:
            best_columns[candidate["name"]] = candidate
    for qualified_name in required_columns:
        if qualified_name not in best_columns:
            best_columns[qualified_name] = {
                "name": qualified_name,
                "score": 2.25,
                "reason": "业务指标依赖字段",
            }
    linked_columns = sorted(
        best_columns.values(), key=lambda item: (-item["score"], item["name"])
    )[:max_columns]

    selected_tables = list(table_scores)
    selected_tables.extend(
        item["name"].split(".", 1)[0] for item in linked_columns if "." in item["name"]
    )
    selected_tables = list(dict.fromkeys(selected_tables))
    all_tables = [str(table["name"]) for table in catalog.get("tables") or []]
    fallback = not selected_tables
    if fallback:
        selected_tables = all_tables
    expanded_tables, join_paths = _expand_join_paths(
        selected_tables, catalog.get("foreign_keys") or []
    )
    if expand_neighbors and not fallback:
        expanded_set = set(expanded_tables)
        for raw_fk in catalog.get("foreign_keys") or []:
            fk = dict(raw_fk)
            if fk["from_table"] in expanded_set or fk["to_table"] in expanded_set:
                if fk not in join_paths:
                    join_paths.append(fk)
                expanded_set.update((fk["from_table"], fk["to_table"]))
        expanded_tables = list(expanded_set)
    # Preserve catalog order for stable prompts and tests.
    linked_table_set = set(expanded_tables)
    ordered_tables = [table for table in all_tables if table in linked_table_set]
    return {
        "question": question,
        "tables": ordered_tables,
        "columns": linked_columns,
        "value_links": value_links,
        "metric_links": metric_links,
        "join_paths": join_paths,
        "fallback_all_tables": fallback,
        "expanded_for_analysis": expand_neighbors and not fallback,
    }


def render_linked_schema(
    catalog: Mapping[str, Any],
    links: Mapping[str, Any],
) -> str:
    """Render compact, explicit schema context for planning and SQL generation."""
    selected = set(str(value) for value in links.get("tables") or [])
    linked_columns = {str(item["name"]) for item in links.get("columns") or []}
    lines = ["# Schema Linking 结果", ""]
    for table in catalog.get("tables") or []:
        table_name = str(table["name"])
        if table_name not in selected:
            continue
        description = str(table.get("description") or "")
        lines.append(f"## 表: {table_name}" + (f" — {description}" if description else ""))
        for column in table.get("columns") or []:
            qualified = str(column["qualified_name"])
            flags = []
            if column.get("primary_key"):
                flags.append("PK")
            if qualified in linked_columns:
                flags.append("已匹配")
            flag_text = f" [{', '.join(flags)}]" if flags else ""
            description_text = f" — {column['description']}" if column.get("description") else ""
            samples = column.get("sample_values") or []
            sample_text = f"；可选值: {samples}" if samples else ""
            lines.append(
                f"- {column['name']} {column.get('type') or ''}{flag_text}"
                f"{description_text}{sample_text}"
            )
        lines.append("")
    if links.get("join_paths"):
        lines.append("## JOIN 路径")
        for fk in links["join_paths"]:
            lines.append(
                f"- {fk['from_table']}.{fk['from_column']} = "
                f"{fk['to_table']}.{fk['to_column']}"
            )
        lines.append("")
    if links.get("value_links"):
        lines.append("## 字段值链接")
        for item in links["value_links"]:
            lines.append(f"- {item['mention']} -> {item['column']} = {item['value']!r}")
        lines.append("")
    if links.get("metric_links"):
        lines.append("## 业务指标")
        for metric in links["metric_links"]:
            lines.append(f"- {metric['mention']} -> {metric['name']}: {metric['formula']}")
            for condition in metric.get("default_filters") or []:
                lines.append(f"  默认口径: {condition}")
        lines.append("")
    if links.get("fallback_all_tables"):
        lines.append("说明：未找到高置信度链接，已回退到全部可用表。")
    return "\n".join(lines).strip()


def link_question_to_schema(
    question: str,
    db_path: Path | str = DB_PATH,
    *,
    catalog: Mapping[str, Any] | None = None,
    expand_neighbors: bool = False,
) -> tuple[Dict[str, Any], Dict[str, Any], str]:
    """Convenience entry point returning catalog, structured links, and prompt text."""
    materialized_catalog = (
        dict(catalog) if catalog is not None else load_or_build_schema_catalog(db_path)
    )
    links = link_schema(
        question, materialized_catalog, expand_neighbors=expand_neighbors
    )
    return materialized_catalog, links, render_linked_schema(materialized_catalog, links)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建并查看 SQLite Schema Catalog")
    parser.add_argument("--db", default=str(DB_PATH), help="SQLite 数据库路径")
    parser.add_argument("--output", help="Catalog JSON 输出路径")
    parser.add_argument("--rebuild", action="store_true", help="忽略缓存并强制重建")
    args = parser.parse_args()
    catalog = load_or_build_schema_catalog(
        args.db, catalog_path=args.output, force_rebuild=args.rebuild
    )
    print(json.dumps({
        "catalog": str(args.output or _catalog_path_for(args.db)),
        "tables": [table["name"] for table in catalog["tables"]],
        "foreign_key_count": len(catalog["foreign_keys"]),
        "schema_hash": catalog["schema_hash"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
