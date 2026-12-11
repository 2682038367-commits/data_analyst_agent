"""Resolve business meanings against a real schema catalog."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Mapping

from .loader import REFERENCES, validate_semantic_config
from .models import FilterDefinition, SemanticLayer


def _normalize(value: Any) -> str:
    return re.sub(r"[\s_\-./]+", "", str(value).casefold())


def _mention(question: str, aliases: tuple[str, ...]) -> str:
    normalized = _normalize(question)
    matches = [alias for alias in aliases if len(_normalize(alias)) >= 2 and _normalize(alias) in normalized]
    return max(matches, key=len, default="")


def shared_metric_aliases(question: str, layer: SemanticLayer) -> set[str]:
    """Find possible collisions before loading schema metadata to verify them."""
    mentions = Counter(_normalize(_mention(question, metric.aliases))
                       for metric in layer.metrics.values())
    return {alias for alias, count in mentions.items() if alias and count > 1}


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def filter_sql(condition: FilterDefinition) -> str:
    if condition.operator in {"in", "not in"}:
        return f"{condition.column} {condition.operator.upper()} ({', '.join(_literal(part) for part in condition.value)})"
    return f"{condition.column} {condition.operator} {_literal(condition.value)}"


def _metric_details(layer: SemanticLayer, metric_id: str, seen: frozenset[str] = frozenset()
                    ) -> tuple[str, list[str], list[str]]:
    if metric_id in seen:
        raise ValueError(f"指标定义存在循环引用：{metric_id}")
    metric = layer.metrics[metric_id]
    refs = list(metric.required_columns)
    filters = [filter_sql(item) for item in metric.default_filters]
    refs.extend(item.column for item in metric.default_filters)
    for rule_id in metric.rules:
        filters.extend(filter_sql(item) for item in layer.business_rules[rule_id].filters)
        refs.extend(item.column for item in layer.business_rules[rule_id].filters)
    if metric.formula.type == "aggregation":
        refs.extend(REFERENCES.findall(metric.formula.expression))
        return metric.formula.expression, list(dict.fromkeys(refs)), list(dict.fromkeys(filters))
    numerator, nrefs, nfilters = _metric_details(layer, metric.formula.numerator, seen | {metric_id})
    denominator, drefs, dfilters = _metric_details(layer, metric.formula.denominator, seen | {metric_id})
    return (
        f"({numerator}) / NULLIF(({denominator}), 0)",
        list(dict.fromkeys([*refs, *nrefs, *drefs])),
        list(dict.fromkeys([*filters, *nfilters, *dfilters])),
    )


def _metric_rule_ids(layer: SemanticLayer, metric_id: str) -> list[str]:
    metric = layer.metrics[metric_id]
    ids = list(metric.rules)
    if metric.formula.type == "derived":
        ids.extend(_metric_rule_ids(layer, metric.formula.numerator))
        ids.extend(_metric_rule_ids(layer, metric.formula.denominator))
    return list(dict.fromkeys(ids))


def resolve_semantic(question: str, schema_catalog: Mapping[str, Any],
                     semantic_layer: SemanticLayer | None, *,
                     metric_choices: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return only references that exist in the discovered database schema."""
    result: dict[str, Any] = {
        "matched_metrics": [], "matched_dimensions": [], "matched_business_rules": [],
        "matched_tables": [], "matched_fields": [], "confidence": 0.0, "warnings": [],
    }
    if semantic_layer is None:
        return result
    layer = semantic_layer
    result["warnings"] = validate_semantic_config(layer, schema_catalog)
    tables = {str(table["name"]) for table in schema_catalog.get("tables") or []}
    fields = {str(column["qualified_name"]) for table in schema_catalog.get("tables") or []
              for column in table.get("columns") or []}
    for name, definition in layer.tables.items():
        mention = _mention(question, definition.aliases)
        if mention and name in tables:
            result["matched_tables"].append({"name": name, "mention": mention, "description": definition.description})
    for name, definition in layer.fields.items():
        mention = _mention(question, definition.aliases)
        if mention and name in fields:
            result["matched_fields"].append({"name": name, "mention": mention, "description": definition.description})
    for dimension in layer.dimensions.values():
        mention = _mention(question, dimension.aliases)
        if mention and dimension.field in fields:
            result["matched_dimensions"].append({
                "id": dimension.id, "name": dimension.id, "mention": mention,
                "field": dimension.field, "description": dimension.description,
            })
    matched_rules: dict[str, dict[str, Any]] = {}
    for rule in layer.business_rules.values():
        mention = _mention(question, rule.aliases)
        if mention and all(item.column in fields for item in rule.filters):
            matched_rules[rule.id] = {
                "id": rule.id, "mention": mention, "description": rule.description,
                "filters": [filter_sql(item) for item in rule.filters],
                "required_columns": [item.column for item in rule.filters],
            }
    for metric in layer.metrics.values():
        mention = _mention(question, metric.aliases)
        if not mention:
            continue
        selected = (metric_choices or {}).get(_normalize(mention))
        if selected is not None and selected != metric.id:
            continue
        try:
            expression, required, filters = _metric_details(layer, metric.id)
        except ValueError as exc:
            result["warnings"].append(str(exc))
            continue
        if any(column not in fields for column in required):
            result["warnings"].append(f"指标 {metric.id} 引用不存在字段，已跳过")
            continue
        if any(item.column not in fields for item in metric.default_filters):
            result["warnings"].append(f"指标 {metric.id} 默认过滤引用不存在字段，已跳过")
            continue
        if any(any(item.column not in fields for item in layer.business_rules[rule_id].filters)
               for rule_id in metric.rules):
            result["warnings"].append(f"指标 {metric.id} 业务规则引用不存在字段，已跳过")
            continue
        symbolic = (
            f"{metric.formula.numerator} / {metric.formula.denominator}"
            if metric.formula.type == "derived" else metric.formula.expression
        )
        result["matched_metrics"].append({
            "id": metric.id, "name": metric.aliases[0] if metric.aliases else metric.id,
            "mention": mention, "description": metric.description,
            "formula": expression, "formula_definition": symbolic,
            "formula_type": metric.formula.type, "grain": metric.grain,
            "expected_grain": metric.grain, "required_columns": required,
            "default_filters": filters, "rules": _metric_rule_ids(layer, metric.id),
        })
        for rule_id in _metric_rule_ids(layer, metric.id):
            rule = layer.business_rules[rule_id]
            if all(item.column in fields for item in rule.filters) and rule_id not in matched_rules:
                matched_rules[rule_id] = {
                    "id": rule.id, "mention": "由指标引用", "description": rule.description,
                    "filters": [filter_sql(item) for item in rule.filters],
                    "required_columns": [item.column for item in rule.filters],
                }
    result["matched_business_rules"] = list(matched_rules.values())
    result["confidence"] = round(min(1.0,
        0.4 * bool(result["matched_metrics"]) + 0.25 * bool(result["matched_dimensions"])
        + 0.15 * bool(matched_rules) + 0.1 * bool(result["matched_tables"])
        + 0.1 * bool(result["matched_fields"]),
    ), 2)
    result["warnings"] = sorted(set(result["warnings"]))
    return result


def resolve_metric_clarification(links: Mapping[str, Any], shared_aliases: set[str],
                                 choices: Mapping[str, str]) -> dict[str, Any] | None:
    """Offer distinct business definitions only when their underlying fields exist."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for metric in links.get("matched_metrics") or []:
        alias = _normalize(metric["mention"])
        if alias in shared_aliases:
            grouped.setdefault(alias, []).append(metric)
    for alias, metrics in grouped.items():
        definitions = {(m["formula"], m["grain"], tuple(sorted(m["default_filters"]))) for m in metrics}
        if len(definitions) < 2 or choices.get(alias) in {m["id"] for m in metrics}:
            continue
        term = metrics[0]["mention"]
        return {
            "alias": alias,
            "question": f"你说的「{term}」想按哪个指标口径计算？",
            "options": [{"id": m["id"], "name": m["name"], "description": m["description"]}
                        for m in metrics],
        }
    return None


def render_semantic_context(links: Mapping[str, Any]) -> str:
    """Compact governed metric, dimension and rule definitions for SQL/review prompts."""
    lines = []
    for item in links.get("matched_metrics") or []:
        lines.append(
            f"指标 {item['id']} ({item['mention']}): {item['formula_definition']}; "
            f"SQL 表达式={item['formula']}; grain={item['grain']}"
        )
        if item.get("description"):
            lines.append(f"  口径: {item['description']}")
        for condition in item.get("default_filters") or []:
            lines.append(f"  默认过滤: {condition}")
    for item in links.get("matched_tables") or []:
        lines.append(f"表别名 {item['mention']} -> {item['name']}: {item['description']}")
    for item in links.get("matched_fields") or []:
        lines.append(f"字段别名 {item['mention']} -> {item['name']}: {item['description']}")
    for item in links.get("matched_dimensions") or []:
        lines.append(f"维度 {item['id']}: {item['field']}")
    for item in links.get("matched_business_rules") or []:
        lines.append(f"业务规则 {item['id']}: {item['description']}")
        for condition in item.get("filters") or []:
            lines.append(f"  规则过滤: {condition}")
    return "\n".join(lines)
