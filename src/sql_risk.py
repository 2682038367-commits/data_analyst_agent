"""Deterministic, auditable SQL semantic-risk scoring."""
from __future__ import annotations

import re
from typing import Any

USER_COUNT_RE = re.compile(r"用户数|客户数|人数|付费用户|活跃用户|user count|customer count", re.I)
RATIO_RE = re.compile(r"转化率|完成率|复购率|占比|比例|百分比|比率|同比|环比|conversion|percentage|ratio|\brate\b", re.I)
COHORT_RE = re.compile(r"留存|cohort|retention|首购.*(?:回访|复购)|新用户.*(?:回访|复购)", re.I)
DIAGNOSTIC_RE = re.compile(r"为什么|原因|归因|导致|为何|怎么回事", re.I)
WINDOW_RE = re.compile(r"\b(?:LAG|LEAD|ROW_NUMBER|RANK|DENSE_RANK)\s*\(|\bOVER\s*\(", re.I)
COMPLEX_TIME_RE = re.compile(r"\b(?:STRFTIME|JULIANDAY)\s*\(|\bDATE\s*\([^)]*(?:month|day|year)", re.I)
TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+([\w]+)(?:\s|$)", re.I)


def _mask_literals_and_comments(sql: str) -> str:
    """Ignore SQL comments and quoted values when scoring structural keywords."""
    pattern = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", re.S)
    return pattern.sub(" ", sql)


def score_sql_risk(sql: str, question: str, *, task_type: str = "") -> dict[str, Any]:
    """Return a score, tier, and feature-level audit trail for one SQL attempt."""
    code = _mask_literals_and_comments(sql)
    upper = code.upper()
    features: list[dict[str, Any]] = []

    def add(name: str, points: int, detail: str) -> None:
        features.append({"feature": name, "points": points, "detail": detail})

    comma_join = re.search(r"\bFROM\s+\w+(?:\s+\w+)?\s*,\s*\w+", upper)
    if re.search(r"\bJOIN\b", upper) or comma_join:
        add("join", 2, "SQL 包含 JOIN 或逗号连接，需检查关联键和行数膨胀")
    if re.search(r"\bCOUNT\s*\(", upper):
        add("count", 1, "SQL 包含 COUNT，需检查实体粒度")
    if USER_COUNT_RE.search(question) and not re.search(r"\bCOUNT\s*\(\s*DISTINCT", upper):
        add("user_count_without_distinct", 2, "问题要求用户/客户人数，但 SQL 未使用 DISTINCT")
    tables = {match.group(1).lower() for match in TABLE_RE.finditer(code)}
    if comma_join:
        tables.add(upper[comma_join.start():comma_join.end()].rsplit(",", 1)[-1].strip().lower())
    if len(tables) >= 3:
        add("three_or_more_tables", 2, f"SQL 引用了 {len(tables)} 个不同表/CTE")
    if RATIO_RE.search(question) or re.search(r"\b(?:RATIO|PERCENT|RATE)\b", upper):
        add("ratio_metric", 2, "问题或 SQL 涉及比率/占比指标")
    if COHORT_RE.search(question):
        add("cohort_analysis", 3, "问题涉及 cohort 或留存口径")
    if COMPLEX_TIME_RE.search(upper):
        add("complex_time_window", 2, "SQL 使用日期转换或相对时间窗口")
    if WINDOW_RE.search(upper):
        add("window_function", 2, "SQL 使用窗口函数，需检查分区和排序")
    if DIAGNOSTIC_RE.search(question) or task_type == "root_cause":
        add("diagnostic_context", 2, "诊断/归因问题需要核对同口径对比")
    score = sum(feature["points"] for feature in features)
    tier = "low" if score <= 1 else "medium" if score <= 4 else "high"
    return {
        "score": score, "tier": tier, "features": features,
        "tables": sorted(tables), "requires_llm_review": score >= 2,
        "strong_validation": score >= 5,
    }
