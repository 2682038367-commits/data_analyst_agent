"""Human-readable milestones for the live Agent progress panel."""
from __future__ import annotations

from typing import Any, Mapping


TASK_LABELS = {
    "lookup": "指标查询",
    "trend": "趋势分析",
    "comparison": "对比分析",
    "root_cause": "原因归因",
    "segment": "分群分析",
    "retention": "留存分析",
    "other": "非数据库问题",
}


def _brief(value: Any, limit: int = 120) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_progress(node: str, state: Mapping[str, Any]) -> str | None:
    """Expose meaningful observations and decisions, not every graph edge."""
    if node == "plan_workflow":
        plan = state.get("workflow_plan") or {}
        level = plan.get("level", "L?")
        kind = TASK_LABELS.get(plan.get("task_type"), "数据分析")
        return f"🧭 已判断为 {level} {kind}；SQL 动作预算 {plan.get('max_tool_calls', 0)} 次。"
    if node == "retrieve_schema":
        tables = (state.get("schema_links") or {}).get("tables") or []
        return "🔗 已匹配相关表：" + ("、".join(map(str, tables[:5])) or "未命中，使用可用表结构")
    if node == "lookup_metric":
        metrics = (state.get("semantic_links") or {}).get("matched_metrics") or []
        if metrics:
            return "📐 已匹配指标口径：" + "、".join(str(item.get("name") or item.get("id")) for item in metrics[:4])
        return "📐 未命中预定义指标，依据数据库结构继续分析。"
    if node == "create_analysis_plan":
        steps = state.get("plan_steps") or []
        return "📝 首轮分析问题：" + _brief(steps[0].get("question")) if steps else None
    if node == "generate_sql":
        return f"🧩 已生成第 {state.get('analysis_depth', 0) + 1} 轮查询 SQL。"
    if node == "assess_sql_risk":
        risk = state.get("sql_risk") or {}
        route = "进入语义审查" if risk.get("requires_llm_review") else "通过确定性检查后执行"
        return f"⚖️ SQL 风险 {risk.get('tier', '未知')}（{risk.get('score', 0)} 分），{route}。"
    if node == "review_sql":
        return "⚠️ SQL 审查发现问题，准备修正。" if state.get("feedback") else "✅ SQL 审查通过。"
    if node == "execute_sql":
        if state.get("feedback"):
            return "⚠️ SQL 执行未通过：" + _brief(state["feedback"])
        if state.get("monthly_yoy_source_rows") is not None:
            return f"🗄️ SQL 取回 {state['monthly_yoy_source_rows']} 条月度汇总，已对齐为 12 个月。"
        return f"🗄️ SQL 已执行，返回 {len(state.get('query_result') or [])} 行。"
    if node in {"check_results", "check_results_strict"}:
        return "⚠️ 结果合理性检查发现异常，准备修正。" if state.get("feedback") else "✅ 结果合理性检查通过。"
    if node == "repair_sql":
        return f"🔄 正在修正 SQL（第 {state.get('retry_count', 0)} 次回溯）。"
    if node == "observe_result":
        return f"📌 已记录第 {len(state.get('analysis_evidence') or [])} 轮分析证据。"
    if node == "policy" and state.get("last_action") == "plan_analysis":
        decision = (state.get("policy_trace") or [{}])[-1]
        reason = _brief(decision.get("reason") or (state.get("analysis_plan") or {}).get("rationale"))
        if decision.get("next_action") == "prepare_followup":
            followup = _brief((state.get("analysis_plan") or {}).get("followup_question"))
            return f"🧠 决定继续下钻：{followup}" + (f"；原因：{reason}" if reason else "")
        return "🧠 决定停止下钻并总结" + (f"：{reason}" if reason else "。")
    if node == "policy":
        next_action = (state.get("policy_trace") or [{}])[-1].get("next_action")
        waiting = {
            "create_analysis_plan": "⏳ 正在规划首轮查询…",
            "generate_sql": "⏳ 正在生成 SQL…",
            "review_sql": "⏳ 正在审查 SQL 业务口径…",
            "check_results": "⏳ 正在检查结果合理性…",
            "check_results_strict": "⏳ 正在加强结果校验…",
            "plan_analysis": "⏳ 正在判断是否需要继续下钻…",
            "attribute": "⏳ 正在根据证据归因…",
            "analyze": "⏳ 正在整理分析结论…",
        }
        return waiting.get(next_action)
    if node == "prepare_followup":
        return f"🔎 开始第 {state.get('analysis_depth', 0) + 1} 轮：{_brief(state.get('followup_question'))}"
    if node == "abandon_followup":
        return "⚠️ 后续查询未能完成，改用已有证据总结。"
    if node == "python_analysis":
        result = state.get("python_insights") or {}
        return "🐍 Python 统计分析完成。" if result.get("status") == "ok" else "⚠️ Python 统计分析未能完成。"
    if node == "attribute":
        return "🧮 已根据查询证据完成归因校验。"
    if node == "finalize_error":
        return "⚠️ 分析未能完成：" + _brief(state.get("feedback") or state.get("answer"))
    return None
