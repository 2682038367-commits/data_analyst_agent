"""Validate and normalize three-level workflow plans before graph routing."""
from __future__ import annotations

import re
from typing import Any

from .monthly_yoy import monthly_gmv_yoy_year

TASK_ALIASES = {
    "metric_query": "lookup", "trend_analysis": "trend",
    "anomaly_diagnosis": "root_cause", "attribution_analysis": "root_cause",
    "user_segmentation": "segment", "funnel_retention": "retention",
}
TASK_TYPES = {"lookup", "trend", "comparison", "root_cause", "segment", "retention", "other"}
LEVEL_BY_TASK = {
    "lookup": 1, "trend": 2, "comparison": 2,
    "root_cause": 3, "segment": 2, "retention": 2, "other": 0,
}


def normalize_workflow_plan(raw: Any, *, question: str = "", max_depth: int = 3) -> dict[str, Any]:
    """Map model output to safe L1/L2/L3 routes; ambiguous plans take a deeper path."""
    data = raw if isinstance(raw, dict) else {}
    raw_task = data.get("task_type")
    task = TASK_ALIASES.get(raw_task, raw_task) if isinstance(raw_task, str) else None
    if task not in TASK_TYPES:
        task = "root_cause"
    raw_level = data.get("complexity")
    level_aliases = {"low": 1, "medium": 2, "high": 3}
    if isinstance(raw_level, int) and not isinstance(raw_level, bool) and raw_level in (1, 2, 3):
        level = raw_level
    else:
        level = level_aliases.get(raw_level, LEVEL_BY_TASK[task]) if isinstance(raw_level, str) else LEVEL_BY_TASK[task]
    ambiguity = data.get("ambiguity", "low" if isinstance(raw, dict) else "high")
    if not isinstance(ambiguity, str) or ambiguity not in {"low", "medium", "high"}:
        ambiguity = "high"
    if task != "other":
        level = max(level, LEVEL_BY_TASK[task])
        if ambiguity != "low":
            level = max(level, 2)
        if re.search(r"为什么|原因|归因|导致|为何|怎么回事", question):
            level = 3
            task = "root_cause"
        elif level == 1 and re.search(r"趋势|各月|每月|各渠道|差异|对比|比较", question):
            level = 2
            task = "trend" if re.search(r"趋势|各月|每月", question) else "comparison"
    else:
        level = 0

    def flag(name: str, legacy: str, default: bool) -> bool:
        value = data.get(name, data.get(legacy))
        return value if isinstance(value, bool) else default

    requested_python_task = data.get("python_task")
    requested_python_name = (
        requested_python_task.strip().lower()
        if isinstance(requested_python_task, str) else ""
    )
    statistical_question = bool(re.search(
        r"显著|统计检验|统计验证|显著性|相关|关联|有没有关系|回归|卡方|独立性检验|控制.{0,20}(差异|影响|关系)|置信区间|p\s*值|ANOVA|Kruskal|bootstrap|correlation|regression|chi.square",
        question, re.I,
    ))
    if statistical_question:
        python_task = "auto_statistical_test"
    elif requested_python_name in {"none", "null"}:
        python_task = "none"
    elif requested_python_name in {"group_significance_test", "correlation_regression", "chi_square_independence_test"}:
        python_task = "none"  # The question must itself request a statistical test.
    elif requested_python_name == "numeric_profile":
        python_task = "numeric_profile"
    elif isinstance(requested_python_task, str) and requested_python_task:
        python_task = "unsupported"
    elif data.get("needs_python") is True:
        python_task = "numeric_profile"
    else:
        python_task = "none"
    # A root-cause request needs SQL drill-down, not an invented Python tool.
    # Keep explicit statistical requests on the tool whitelist path.
    if task == "root_cause" and not statistical_question:
        python_task = "none"
    if statistical_question and task in {"other", "root_cause"} and not re.search(r"为什么|原因|归因|导致|为何", question):
        task, level = "comparison", 2
    if python_task in {"auto_statistical_test", "group_significance_test", "correlation_regression", "chi_square_independence_test", "unsupported"} and task != "other":
        level = max(level, 2)
        if task == "lookup":
            task = "comparison"

    plan = {
        "task_type": task, "complexity": level, "level": f"L{level}" if level else "other",
        "ambiguity": ambiguity,
        "needs_schema_search": flag("needs_schema_search", "needs_schema_search", level == 3),
        "needs_metric_lookup": flag("needs_metric_lookup", "needs_metric_lookup", level == 3),
        "needs_sql_review": flag("need_review", "needs_sql_review", level >= 2),
        "needs_python": python_task != "none",
        "needs_drilldown": flag("need_drilldown", "needs_drilldown", level == 3),
        "needs_visualization": flag("need_chart", "needs_visualization", level >= 2 and python_task in {"none", "numeric_profile"}),
        "needs_attribution": flag("need_attribution", "needs_attribution", level == 3),
    }
    plan["python_task"] = python_task if level else "none"
    raw_variables = data.get("stat_variables")
    plan["stat_variables"] = {
        role: value.strip() for role, value in raw_variables.items()
        if role in {"group", "value", "x", "y", "x_category", "y_category"} and isinstance(value, str) and value.strip()
    } if isinstance(raw_variables, dict) else {}
    if isinstance(raw_variables, dict) and isinstance(raw_variables.get("controls"), list):
        plan["stat_variables"]["controls"] = [
            value.strip() for value in raw_variables["controls"][:4]
            if isinstance(value, str) and value.strip()
        ]
    plan["follow_up_action"] = "python_analysis" if plan["python_task"] != "none" else None
    if level >= 2:
        plan["needs_sql_review"] = True
    if level == 3:
        plan["needs_schema_search"] = True
        plan["needs_drilldown"] = True
        plan["needs_attribution"] = True
    elif statistical_question:
        plan["needs_drilldown"] = False
        plan["needs_attribution"] = False
    calendar_yoy = monthly_gmv_yoy_year(question) is not None
    if calendar_yoy:
        # This query has a fixed output grain and two defined comparison windows.
        level = 2
        plan.update(task_type="trend", complexity=2, level="L2", needs_sql_review=True, needs_drilldown=False,
                    needs_attribution=False, needs_python=False, python_task="none",
                    follow_up_action=None)
    if level == 0:
        for key in tuple(plan):
            if key.startswith("needs_"):
                plan[key] = False
    configured_cap = max(0, min(max_depth, 5))
    requested_depth = data.get("max_depth")
    if not isinstance(requested_depth, int) or isinstance(requested_depth, bool):
        requested_depth = 3
    plan["max_depth"] = min(max(1, requested_depth), configured_cap) if level == 3 else 0
    requested_calls = data.get("max_tool_calls")
    if isinstance(requested_calls, int) and not isinstance(requested_calls, bool):
        budget = max(2, min(requested_calls, 20))
    else:
        budget = {0: 0, 1: 2, 2: 4, 3: 12}[level]
    if plan["needs_drilldown"] and plan["max_depth"]:
        budget = max(budget, 4)
    if calendar_yoy:
        budget = max(budget, 4)
    plan["max_tool_calls"] = budget
    plan["need_review"] = plan["needs_sql_review"]
    plan["need_drilldown"] = plan["needs_drilldown"]
    plan["need_chart"] = plan["needs_visualization"]
    plan["need_attribution"] = plan["needs_attribution"]
    plan["sql_action"] = (
        "direct_answer" if level == 0 else
        "retrieve_schema" if plan["needs_schema_search"] else
        "lookup_metric" if plan["needs_metric_lookup"] else
        "generate_sql"
    )
    plan["next_action"] = (
        "check_tool_inputs" if plan["python_task"] in {
            "auto_statistical_test", "group_significance_test", "correlation_regression", "chi_square_independence_test", "unsupported"
        } else plan["sql_action"]
    )
    return plan
