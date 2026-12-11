"""Streamlit presentation components for the data-analysis workspace."""
from __future__ import annotations

from html import escape
from typing import Any, Mapping, Sequence

import pandas as pd
import streamlit as st
from openai import APIStatusError

from .viz import build_figure


def format_run_error(exc: Exception, secrets: Sequence[str] = ()) -> str:
    """Extract the provider's message without displaying the full API response."""
    if isinstance(exc, APIStatusError):
        body = exc.body
        nested = body.get("error") if isinstance(body, Mapping) else None
        message = "模型 API 请求失败，请稍后重试。"
        for item in (nested, body):
            detail = item.get("message") if isinstance(item, Mapping) else None
            if isinstance(detail, str) and detail.strip():
                message = detail.strip()
                break
    else:
        message = str(exc).strip() or "分析失败，请稍后重试。"

    for secret in secrets:
        if secret:
            message = message.replace(secret, "[已隐藏]")
    return message


def apply_theme() -> None:
    """Style only our own markup plus a few Streamlit layout surfaces."""
    st.markdown(
        """
        <style>
        .block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 6rem;}
        [data-testid="stSidebar"] {border-right: 1px solid #e6eaf2;}
        [data-testid="stChatMessage"] {
            border: 1px solid #e8edf5;
            border-radius: 18px;
            background: #fff;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 18px rgba(32, 50, 86, .035);
        }
        [data-testid="stStatusWidget"] {border-radius: 14px;}
        .studio-hero {
            position: relative;
            overflow: hidden;
            border-radius: 24px;
            padding: 2.1rem 2.3rem;
            margin: .1rem 0 1.5rem;
            color: #fff;
            background: linear-gradient(115deg, #172a56 0%, #29499a 58%, #5275db 100%);
            box-shadow: 0 14px 35px rgba(35, 68, 147, .16);
        }
        .studio-hero:after {
            content: "";
            position: absolute;
            width: 250px;
            height: 250px;
            right: -45px;
            top: -105px;
            border: 1px solid rgba(255,255,255,.2);
            border-radius: 50%;
            box-shadow: 0 0 0 42px rgba(255,255,255,.055), 0 0 0 90px rgba(255,255,255,.035);
            pointer-events: none;
        }
        .studio-eyebrow {font-size: .72rem; letter-spacing: .18em; font-weight: 800; opacity: .8;}
        .studio-title {font-size: clamp(1.8rem, 3vw, 2.55rem); font-weight: 800; margin: .65rem 0 .5rem; letter-spacing: -.035em;}
        .studio-subtitle {font-size: .96rem; opacity: .9; max-width: 700px; line-height: 1.7;}
        .studio-chips {display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.3rem;}
        .studio-chip {font-size: .76rem; border-radius: 99px; padding: .32rem .7rem; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.2);}
        .studio-sidebar-brand {font-size: 1.15rem; font-weight: 800; color: #233f85; letter-spacing: -.02em; margin: .25rem 0 .15rem;}
        .studio-sidebar-kicker {font-size: .75rem; color: #71809c; margin-bottom: 1.15rem;}
        .studio-section-label {font-size: .72rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; color: #7d8ba5; margin: .5rem 0 .65rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(database_label: str, model_label: str) -> None:
    st.markdown(
        '<div class="studio-hero">'
        '<div class="studio-eyebrow">DATA ANALYSIS WORKSPACE</div>'
        '<div class="studio-title">从问题，到可信的数据结论。</div>'
        '<div class="studio-subtitle">用自然语言提问，Agent 会规划查询、检查结果，并在需要时继续下钻。'
        '关键决策和 SQL 都可以展开查看。</div>'
        '<div class="studio-chips">'
        f'<span class="studio-chip">● {escape(database_label)}</span>'
        f'<span class="studio-chip">✦ {escape(model_label)}</span>'
        '<span class="studio-chip">只读分析</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def _frame(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns or None)


def _latest_query(result: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
    evidence = result.get("analysis_evidence") or []
    if evidence:
        item = evidence[-1]
        return item.get("sql") or "", item.get("rows") or [], item.get("columns") or []
    return (result.get("sql_query") or "", result.get("query_result") or [],
            result.get("columns") or [])


def _render_evidence(result: Mapping[str, Any], key_prefix: str) -> None:
    evidence = result.get("analysis_evidence") or []
    if not evidence:
        st.info("本次没有多轮下钻证据。")
        return
    for index, item in enumerate(evidence, 1):
        question = str(item.get("question") or "查询")
        with st.expander(f"第 {item.get('round') or index} 轮 · {question}", expanded=False):
            if item.get("sql"):
                st.code(item["sql"], language="sql")
            rows, columns = item.get("rows") or [], item.get("columns") or []
            if columns:
                st.dataframe(_frame(rows, columns), width="stretch", hide_index=True,
                             key=f"{key_prefix}_evidence_{index}")
            if item.get("truncated"):
                st.caption(f"仅展示前 {len(rows)} 行，共 {item.get('row_count')} 行。")


def _render_sql_review_repairs(result: Mapping[str, Any]) -> None:
    failures = [item for item in result.get("previous_failures") or []
                if item.get("action") == "review_sql"]
    if not failures:
        return

    generated = {
        (event.get("analysis_depth", 0), event.get("question"), event["retry"]): event["sql"]
        for event in result.get("sql_history") or []
        if event.get("action") == "generate_sql" and "retry" in event and event.get("sql")
    }
    with st.expander("SQL 审查与修复记录", expanded=False):
        for index, failure in enumerate(failures):
            if index:
                st.divider()
            depth = failure.get("analysis_depth", 0)
            question = failure.get("question")
            retry = failure.get("retry")
            label = f"第 {depth + 1} 轮"
            if retry is not None:
                label += f" · 第 {retry + 1} 版"
            st.markdown(f"**{label}**")
            if question:
                st.caption(question)
            st.markdown(failure.get("message") or "审查未通过。")
            if failure.get("sql"):
                st.caption("被驳回的 SQL")
                st.code(failure["sql"], language="sql")
            if retry is not None:
                replacement = generated.get((depth, question, retry + 1))
                if replacement:
                    st.caption("下一版 SQL")
                    st.code(replacement, language="sql")
                else:
                    st.caption("本轮没有生成下一版 SQL。")


def _render_trace(result: Mapping[str, Any], steps: Sequence[str]) -> None:
    with st.expander("流程与任务规划", expanded=False):
        if steps:
            st.caption(" → ".join(steps))
        plan = result.get("workflow_plan") or {}
        if plan:
            st.json(plan)
        initial = result.get("initial_plan") or {}
        if initial:
            st.markdown("**首轮分析计划**")
            if initial.get("metric_definition"):
                st.write(f"指标口径：{initial['metric_definition']}")
            if initial.get("decomposition"):
                st.write(f"拆解思路：{initial['decomposition']}")
            status_labels = {"pending": "待执行", "completed": "已完成", "skipped": "已跳过",
                             "failed": "失败", "superseded": "已改选"}
            for step in result.get("plan_steps") or initial.get("steps") or []:
                status = status_labels.get(step.get("status", "pending"), "待执行")
                st.write(f"{step.get('question', '')} · {status}")
            for limitation in initial.get("limitations") or []:
                st.caption(f"数据限制：{limitation}")

    specs_by_round = {}
    for event in result.get("sql_history") or []:
        spec = event.get("analysis_spec")
        if spec and any(spec.get(field) for field in ("metrics", "time_range", "ranking", "calendar")):
            specs_by_round[event.get("analysis_depth", 0)] = spec
    if specs_by_round:
        with st.expander("各轮结构化分析计划", expanded=False):
            for depth, spec in sorted(specs_by_round.items()):
                st.caption(f"第 {depth + 1} 轮 · {spec['question']}")
                st.json({name: value for name, value in spec.items() if name != "question" and value})

    risk = result.get("sql_risk") or {}
    if risk:
        with st.expander("SQL 风险与审查", expanded=False):
            st.caption(f"风险等级：{risk.get('tier', '未知')} · 分数：{risk.get('score', 0)}")
            for feature in risk.get("features") or []:
                st.write(f"+{feature.get('points', 0)} · {feature.get('detail', '')}")
            risk_history = result.get("sql_risk_history") or []
            if len(risk_history) > 1:
                st.caption(f"共评估 {len(risk_history)} 条候选 SQL（含修复和下钻）。")
            for issue in result.get("review_issues") or []:
                st.warning(str(issue))

    _render_sql_review_repairs(result)

    links = result.get("schema_links") or {}
    if links:
        with st.expander("表结构与指标匹配", expanded=False):
            st.write("关联表：" + ("、".join(links.get("tables") or []) or "无"))
            for column in links.get("columns") or []:
                st.write(f"`{column.get('name')}` · {column.get('reason', '')}")
            for value in links.get("value_links") or []:
                st.write(f"值：`{value.get('mention')}` → `{value.get('column')}`")
            for join in links.get("join_paths") or []:
                st.write(f"JOIN：`{join.get('from_table')}.{join.get('from_column')}` = "
                         f"`{join.get('to_table')}.{join.get('to_column')}`")
            for metric in links.get("metric_links") or []:
                st.write(f"指标：{metric.get('name')} = `{metric.get('formula')}`")

    decisions = result.get("analysis_trace") or []
    policy = result.get("policy_trace") or []
    if decisions or policy:
        with st.expander("下钻与路由决策", expanded=False):
            if decisions:
                st.markdown("**Analyzer 决策**")
                for decision in decisions:
                    st.write(f"第 {decision.get('round')} 轮 · {decision.get('rationale', '')}")
                    if decision.get("followup_question"):
                        st.caption(f"下一问：{decision['followup_question']}")
                    for candidate in decision.get("considered_candidates") or []:
                        if not candidate.get("selected"):
                            st.caption(f"未选：{candidate.get('question', '')} · "
                                       f"{candidate.get('reason', '信息增益较低')}")
            if policy:
                st.markdown("**Policy 路由**")
                st.caption("充分度是规则评分，不是统计置信概率。")
                for decision in policy:
                    st.write(f"`{decision.get('after', '')}` → `{decision.get('next_action', '')}` "
                             f"· 充分度 {decision.get('confidence', 0):.2f} "
                             f"· 剩余 SQL 动作 {decision.get('remaining_calls', 0)}")
                    if decision.get("reason"):
                        st.caption(str(decision["reason"]))

    validation = result.get("validation_history") or []
    if validation:
        with st.expander("结果质检与修复记录", expanded=False):
            for attempt in validation:
                messages = "；".join(str(issue.get("message", "未知异常"))
                                    for issue in attempt.get("issues") or [])
                st.write(f"第 {attempt.get('retry', 0) + 1} 次：{messages}")

    python_result = result.get("python_insights") or {}
    if python_result:
        with st.expander("Python 统计检验详情", expanded=False):
            st.json(python_result)


def render_result(result: Mapping[str, Any], steps: Sequence[str],
                  *, key_prefix: str = "result") -> None:
    """Put the answer first; make evidence and engineering detail discoverable."""
    inherited = result.get("inherited_from")
    if inherited:
        st.caption(f"承接第 {inherited['message_number']} 条消息中的分析 · {inherited['question']}")
        st.caption(f"本轮实际问题 · {result.get('question', '')}")
    clarification = result.get("clarification")
    if clarification:
        st.info(clarification["question"])
        return
    choices = result.get("metric_choices") or {}
    if choices:
        st.caption("已确认指标 · " + "、".join(f"{alias} → {metric}" for alias, metric in choices.items()))

    failed = "finalize_error" in steps or "answer_python_unavailable" in steps
    with st.container(border=True):
        st.markdown('<div class="studio-section-label">分析结论</div>', unsafe_allow_html=True)
        if failed:
            st.warning("本次分析未完成；以下是已确认的信息和限制。")
        st.markdown(result.get("answer") or "暂无回答。")

    plan = result.get("workflow_plan") or {}
    level = plan.get("level") or f"L{result.get('complexity', '?')}"
    sql, rows, columns = _latest_query(result)
    a, b, c = st.columns(3)
    a.metric("分析等级", level)
    b.metric("SQL 调用", result.get("tool_calls_used", 0))
    c.metric("结果行数", len(rows))

    chart = result.get("chart") or {}
    if chart.get("should_chart") and rows and columns:
        try:
            fig = build_figure(chart, _frame(rows, columns))
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_chart")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"图表暂时无法显示：{exc}")

    data_tab, evidence_tab, trace_tab = st.tabs(["查询数据", "分析证据", "决策与质检"])
    with data_tab:
        if columns:
            st.dataframe(_frame(rows, columns), width="stretch", hide_index=True,
                         key=f"{key_prefix}_data")
            source_rows = result.get("monthly_yoy_source_rows")
            if source_rows is not None:
                st.caption(f"SQL 返回 {source_rows} 条月度汇总，应用按自然月对齐为 12 行。空白指标表示无可用记录或不可计算。")
            else:
                st.caption(f"显示 {len(rows)} 行 · {len(columns)} 列。大结果可能已按查询上限截断。")
        else:
            st.info("没有可展示的查询数据。")
        if sql:
            with st.expander("查看生成的 SQL", expanded=False):
                st.code(sql, language="sql")
    with evidence_tab:
        _render_evidence(result, key_prefix)
    with trace_tab:
        _render_trace(result, steps)
