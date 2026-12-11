"""Bind statistical roles to discovered schema fields and semantic metrics."""
from __future__ import annotations

import re
from typing import Any, Mapping

from .schema_linking import resolve_question_semantics


def _norm(value: str) -> str:
    return re.sub(r"[\s_./-]+", "", value.casefold())


def bind_statistical_request(
    question: str, catalog: Mapping[str, Any], requested_task: str,
    requested_variables: Mapping[str, Any] | None = None,
    *, metric_choices: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Select a test from actual variable types, not the model's tool name."""
    variables = dict(requested_variables or {})
    semantic = resolve_question_semantics(question, catalog=catalog, metric_choices=metric_choices)
    metrics = semantic["matched_metrics"]
    dimensions = semantic["matched_dimensions"]
    fields = [column for table in catalog.get("tables", []) for column in table["columns"]]
    field_by_name = {field["qualified_name"]: field for field in fields}
    semantic_fields = [
        {"source": item["name"], "label": item["mention"], "kind": "field"}
        for item in semantic["matched_fields"]
    ]

    def candidates(mention: str, kind: str) -> list[dict[str, str]]:
        name = _norm(mention)
        found: list[dict[str, str]] = []
        for metric in metrics:
            if kind == "numeric" and name in {_norm(metric["id"]), _norm(metric["name"]), _norm(metric["mention"])}:
                found.append({"source": metric["id"], "label": metric["mention"], "kind": "metric"})
        for dimension in dimensions:
            if kind == "categorical" and name in {_norm(dimension["field"]), _norm(dimension["id"]), _norm(dimension["mention"])}:
                found.append({"source": dimension["field"], "label": dimension["mention"], "kind": "field"})
        for item in semantic_fields:
            field_kind = field_by_name[item["source"]]["kind"]
            if name in {_norm(item["source"]), _norm(item["label"])} and (
                (kind == "numeric" and field_kind == "number") or
                (kind == "categorical" and field_kind == "text")
            ):
                found.append(item)
        for field in fields:
            qualified = field["qualified_name"]
            if name not in {_norm(qualified), _norm(field["name"])}:
                continue
            field_kind = field["kind"]
            if (kind == "numeric" and field_kind == "number") or (kind == "categorical" and field_kind == "text" and not re.search(r"date|time|day", qualified, re.I)):
                found.append({"source": qualified, "label": mention, "kind": "field"})
        return found

    numeric = [{"source": item["id"], "label": item["mention"], "kind": "metric"} for item in metrics]
    categorical = [{"source": item["field"], "label": item["mention"], "kind": "field"} for item in dimensions]
    numeric.extend(item for item in semantic_fields if field_by_name[item["source"]]["kind"] == "number")
    categorical.extend(item for item in semantic_fields if field_by_name[item["source"]]["kind"] == "text"
                       and not re.search(r"date|time|day", item["source"], re.I))
    question_norm = _norm(question)
    control_phrase = re.search(r"(?:控制|调整|校正)(.{1,40}?)(?:后|时|下|，|,|再)", question)
    if control_phrase and not variables.get("controls"):
        phrase = _norm(control_phrase.group(1))
        inferred = []
        for item in [*semantic_fields,
                     *({"source": part["field"], "label": part["mention"]}
                       for part in dimensions)]:
            if _norm(item["label"]) in phrase and item["label"] not in inferred:
                inferred.append(item["label"])
        for field in fields:
            if len(field["name"]) >= 3 and _norm(field["name"]) in phrase and field["name"] not in inferred:
                inferred.append(field["name"])
        if inferred:
            variables["controls"] = inferred[:3]
    for field in fields:
        name = field["name"]
        if len(name) < 3 or _norm(name) not in question_norm:
            continue
        if field["kind"] == "number" and not name.casefold().endswith("_id"):
            numeric.append({"source": field["qualified_name"], "label": name, "kind": "field"})
        elif field["kind"] == "text" and not re.search(r"date|time|day", name, re.I):
            categorical.append({"source": field["qualified_name"], "label": name, "kind": "field"})

    for role, mention in variables.items():
        if role not in {"group", "value", "x", "y", "x_category", "y_category"} or not isinstance(mention, str) or not mention.strip():
            continue
        matches = candidates(mention, "categorical" if role in {"group", "x_category", "y_category"} else "numeric")
        if not matches:
            return {"ok": False, "reason": f"无法在当前数据库中定位变量「{mention}」；请确认字段或指标定义"}
        grounded_sources = {
            *[item["id"] for item in metrics],
            *[item["field"] for item in dimensions],
            *[item["name"] for item in semantic["matched_fields"]],
        }
        matches = [item for item in matches if item["source"] in grounded_sources or
                   _norm(item["source"].split(".")[-1]) in _norm(question)]
        if not matches:
            return {"ok": False, "reason": f"变量「{mention}」虽在表结构中，但无法与当前问题对应；请明确要分析的字段"}
        if len({item["source"] for item in matches}) > 1:
            return {"ok": False, "reason": f"变量「{mention}」对应多个字段或指标；请指定表名或指标名"}
        if role in {"group", "x_category", "y_category"}:
            categorical.insert(0, matches[0])
        else:
            numeric.insert(0, matches[0])

    def unique(items: list[dict[str, str]]) -> list[dict[str, str]]:
        return list({item["source"]: item for item in reversed(items)}.values())[::-1]

    numeric, categorical = unique(numeric), unique(categorical)
    requested_controls = variables.get("controls")
    if isinstance(requested_controls, list):
        control_sources = {
            item["source"] for mention in requested_controls if isinstance(mention, str)
            for item in [*candidates(mention, "categorical"), *candidates(mention, "numeric")]
        }
        if not variables.get("group"):
            categorical = [item for item in categorical if item["source"] not in control_sources]
        if not variables.get("value"):
            numeric = [item for item in numeric if item["source"] not in control_sources]
    if not any(role in variables for role in ("x", "y", "value")):
        numeric.sort(key=lambda item: question_norm.find(_norm(item["label"]))
                     if _norm(item["label"]) in question_norm else len(question_norm))
    if categorical and numeric and not (variables.get("x_category") and variables.get("y_category")):
        binding = {"group": categorical[0], "value": numeric[0]}
        control_request = variables.get("controls", [])
        if re.search(r"控制|调整|校正", question) and not control_request:
            return {"ok": False, "reason": "问题要求控制其他因素，但未明确识别控制变量；请指定可用字段"}
        if control_request:
            if not isinstance(control_request, list) or len(control_request) > 3:
                return {"ok": False, "reason": "控制变量必须是最多 3 个字段的列表"}
            controls = []
            for index, mention in enumerate(control_request, start=1):
                if not isinstance(mention, str):
                    return {"ok": False, "reason": "控制变量必须是字段名或已配置的别名"}
                matches = [*candidates(mention, "categorical"), *candidates(mention, "numeric")]
                matches = [item for item in matches if item["kind"] == "field" and
                           (item["source"] in {part["field"] for part in dimensions} or
                            item["source"] in {part["name"] for part in semantic["matched_fields"]} or
                            _norm(item["source"].split(".")[-1]) in question_norm)]
                sources = {item["source"] for item in matches}
                if len(sources) != 1:
                    return {"ok": False, "reason": f"控制变量「{mention}」无法唯一对应当前问题中的真实字段"}
                source = next(iter(sources))
                if source == binding["group"]["source"] or source == binding["value"]["source"] or any(
                    item["source"] == source for item in controls
                ):
                    return {"ok": False, "reason": f"控制变量「{mention}」与主变量重复"}
                kind = field_by_name[source]["kind"]
                if kind not in {"text", "number"}:
                    return {"ok": False, "reason": f"控制变量「{mention}」不是可用的分类或数值字段"}
                controls.append({"source": source, "label": mention, "kind": kind,
                                 "column_alias": f"control_{'category' if kind == 'text' else 'numeric'}_{index}"})
            binding["controls"] = controls
        return {"ok": True, "task": "group_significance_test", "bindings": binding,
                "reason": "分类变量与数值变量使用组间检验及哑变量回归"}
    if variables.get("controls") or re.search(r"控制|调整|校正", question):
        return {"ok": False, "reason": "当前仅支持分类变量 × 数值结果的受控线性回归；不能把未调整检验当成调整后结论"}
    if len(categorical) >= 2:
        chosen = categorical[:2]
        if variables.get("x_category") and variables.get("y_category"):
            chosen = [candidates(variables["x_category"], "categorical")[0],
                      candidates(variables["y_category"], "categorical")[0]]
        elif not any(role in variables for role in ("x_category", "y_category")):
            chosen.sort(key=lambda item: question_norm.find(_norm(item["label"]))
                        if _norm(item["label"]) in question_norm else len(question_norm))
        if chosen[0]["source"] != chosen[1]["source"]:
            return {"ok": True, "task": "chi_square_independence_test",
                    "bindings": {"x_category": chosen[0], "y_category": chosen[1]},
                    "reason": "两个分类变量使用卡方独立性检验"}
    if len(numeric) >= 2:
        chosen = numeric[:2]
        if variables.get("x") and variables.get("y"):
            x = candidates(variables["x"], "numeric")[0]
            y = candidates(variables["y"], "numeric")[0]
            chosen = [x, y]
        if chosen[0]["source"] != chosen[1]["source"]:
            return {"ok": True, "task": "correlation_regression",
                    "bindings": {"x": chosen[0], "y": chosen[1]},
                    "reason": "两个数值变量使用相关与回归分析"}
    missing = ("分类变量和数值变量" if requested_task == "group_significance_test" else
               "两个分类变量" if requested_task == "chi_square_independence_test" else "两个数值变量")
    return {"ok": False, "reason": f"无法从当前表结构和指标定义中定位{missing}，因此不能进行统计检验；请明确变量及观测粒度"}
