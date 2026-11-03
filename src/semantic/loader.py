"""Load and validate external business semantics without touching database DDL."""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Mapping

import yaml

from .models import (
    AliasDefinition, BusinessRule, DimensionDefinition, FilterDefinition,
    MetricDefinition, MetricFormula, SemanticLayer,
)

QUALIFIED = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*$")
REFERENCES = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*\b")
OPERATORS = {"=", "!=", "<", ">", "<=", ">=", "in", "not in"}


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} 必须是 YAML mapping")
    return value


def _aliases(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{label}.aliases 必须是非空字符串列表")
    return tuple(dict.fromkeys(item.strip() for item in value))


def _filters(value: Any, label: str) -> tuple[FilterDefinition, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{label}.filters 必须是列表")
    result = []
    for index, raw in enumerate(value):
        item = _mapping(raw, f"{label}.filters[{index}]")
        column = str(item.get("column") or "")
        operator = str(item.get("operator") or "=").lower().strip()
        data = item.get("value")
        if not QUALIFIED.fullmatch(column) or operator not in OPERATORS:
            raise ValueError(f"{label}.filters[{index}] 字段或操作符无效")
        if operator in {"in", "not in"}:
            if not isinstance(data, list) or not data or any(isinstance(part, (dict, list)) for part in data):
                raise ValueError(f"{label}.filters[{index}] 的 in 值必须是非空标量列表")
        elif isinstance(data, (dict, list)) or data is None:
            raise ValueError(f"{label}.filters[{index}] 的值必须是非空标量")
        result.append(FilterDefinition(column, operator, data))
    return tuple(result)


def _string_list(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{label} 必须是字符串列表")
    return tuple(value)


def load_semantic_config(path: Path | str, *, catalog: Mapping[str, Any] | None = None,
                         strict_schema: bool = False) -> SemanticLayer:
    """Read one YAML file into typed objects; optional catalog check emits warnings."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Semantic config 不存在：{source}")
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Semantic config YAML 无效：{source}: {exc}") from exc
    data = _mapping(raw, str(source))
    tables = {
        str(key): AliasDefinition(_aliases(_mapping(value, f"tables.{key}").get("aliases"), f"tables.{key}"),
                                  str(value.get("description") or ""))
        for key, value in _mapping(data.get("tables", {}), "tables").items()
    }
    fields = {
        str(key): AliasDefinition(_aliases(_mapping(value, f"fields.{key}").get("aliases"), f"fields.{key}"),
                                  str(value.get("description") or ""),
                                  value.get("optional", False))
        for key, value in _mapping(data.get("fields", {}), "fields").items()
    }
    if any(not isinstance(definition.optional, bool) for definition in fields.values()):
        raise ValueError("fields.*.optional 必须是布尔值")
    rules = {}
    for key, raw_rule in _mapping(data.get("business_rules", {}), "business_rules").items():
        item = _mapping(raw_rule, f"business_rules.{key}")
        rules[str(key)] = BusinessRule(
            str(key), _aliases(item.get("aliases"), f"business_rules.{key}"),
            str(item.get("description") or ""), _filters(item.get("filters"), f"business_rules.{key}"),
        )
    metrics = {}
    for key, raw_metric in _mapping(data.get("metrics", {}), "metrics").items():
        item = _mapping(raw_metric, f"metrics.{key}")
        raw_formula = _mapping(item.get("formula"), f"metrics.{key}.formula")
        kind = str(raw_formula.get("type") or "aggregation")
        if kind not in {"aggregation", "derived"}:
            raise ValueError(f"metrics.{key}.formula.type 不支持：{kind}")
        formula = MetricFormula(kind, str(raw_formula.get("expression") or ""),
                                str(raw_formula.get("numerator") or ""),
                                str(raw_formula.get("denominator") or ""))
        if kind == "aggregation" and not formula.expression:
            raise ValueError(f"metrics.{key} 缺少聚合 expression")
        if kind == "derived" and not (formula.numerator and formula.denominator):
            raise ValueError(f"metrics.{key} 缺少 numerator/denominator")
        required = _string_list(item.get("required_columns"), f"metrics.{key}.required_columns")
        if any(not QUALIFIED.fullmatch(column) for column in required):
            raise ValueError(f"metrics.{key}.required_columns 含无效字段")
        metrics[str(key)] = MetricDefinition(
            str(key), _aliases(item.get("aliases"), f"metrics.{key}"),
            str(item.get("description") or ""), formula, str(item.get("grain") or "row"),
            required, _string_list(item.get("rules"), f"metrics.{key}.rules"),
            _filters(item.get("default_filters"), f"metrics.{key}"),
        )
    dimensions = {}
    for key, raw_dimension in _mapping(data.get("dimensions", {}), "dimensions").items():
        item = _mapping(raw_dimension, f"dimensions.{key}")
        field = str(item.get("field") or "")
        if not QUALIFIED.fullmatch(field):
            raise ValueError(f"dimensions.{key}.field 必须是 table.column")
        dimensions[str(key)] = DimensionDefinition(
            str(key), field, _aliases(item.get("aliases"), f"dimensions.{key}"),
            str(item.get("description") or ""),
        )
    layer = SemanticLayer(source, tables, fields, metrics, dimensions, rules)
    for metric in metrics.values():
        for dependency in (metric.formula.numerator, metric.formula.denominator) if metric.formula.type == "derived" else ():
            if dependency not in metrics:
                raise ValueError(f"metrics.{metric.id} 引用了不存在的指标 {dependency}")
        for rule in metric.rules:
            if rule not in rules:
                raise ValueError(f"metrics.{metric.id} 引用了不存在的业务规则 {rule}")
    if catalog is not None:
        for issue in validate_semantic_config(layer, catalog, strict=strict_schema):
            warnings.warn(issue, UserWarning, stacklevel=2)
    return layer


def validate_semantic_config(layer: SemanticLayer, catalog: Mapping[str, Any], *,
                             strict: bool = False) -> list[str]:
    """Check references against discovered schema; never synthesize missing columns."""
    tables = {str(table["name"]) for table in catalog.get("tables") or []}
    fields = {str(column["qualified_name"]) for table in catalog.get("tables") or []
              for column in table.get("columns") or []}
    issues: list[str] = []
    for name in layer.tables:
        if name not in tables:
            issues.append(f"Semantic table 不存在于数据库：{name}")
    for name, definition in layer.fields.items():
        if name not in fields and not definition.optional:
            issues.append(f"Semantic field 不存在于数据库：{name}")
    for dimension in layer.dimensions.values():
        if dimension.field not in fields:
            issues.append(f"维度 {dimension.id} 引用不存在字段：{dimension.field}")
    for rule in layer.business_rules.values():
        for condition in rule.filters:
            if condition.column not in fields:
                issues.append(f"业务规则 {rule.id} 引用不存在字段：{condition.column}")
    for metric in layer.metrics.values():
        references = set(metric.required_columns) | set(REFERENCES.findall(metric.formula.expression))
        references.update(condition.column for condition in metric.default_filters)
        for name in references - fields:
            issues.append(f"指标 {metric.id} 引用不存在字段：{name}")
    if strict and issues:
        raise ValueError("Semantic config 与数据库 schema 不匹配：" + "; ".join(sorted(issues)))
    return sorted(set(issues))
