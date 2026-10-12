"""Streamlit 交互界面：输入问题 → 展示 SQL / 结果 / 图表 / 回答。"""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import (
    DB_PATH, LLM_API_KEY, LLM_AVAILABLE, LLM_BASE_URL, LLM_FALLBACK_API_KEY,
    LLM_FALLBACK_MODEL, LLM_KEY_HINT, LLM_MODEL, LLM_PROVIDER,
)
from src.db import get_table_schema, init_db, list_tables
from src.graph import run_agent
from src.progress import summarize_progress
from src.viz import build_figure

st.set_page_config(page_title="LangGraph SQL Agent", page_icon="🛢️", layout="wide")

# 首次启动自动建表 + 灌入示例数据
init_db()


def render_result(result: Dict[str, Any], steps: List[str]) -> None:
    with st.expander("🔍 Agent 执行流程", expanded=False):
        st.write(" → ".join(steps))
        issues = result.get("review_issues")
        if issues:
            st.markdown("**审查/质检发现的问题：**")
            for i in issues:
                st.markdown(f"- {i}")
        history = result.get("validation_history") or []
        if history:
            st.markdown("**Result Validator 回溯历史：**")
            for attempt in history:
                messages = "；".join(
                    str(item.get("message", "未知异常"))
                    for item in attempt.get("issues", [])
                )
                st.markdown(f"- 第 {attempt.get('retry', 0) + 1} 次结果：{messages}")

    risk = result.get("sql_risk") or {}
    if risk:
        with st.expander("⚖️ SQL Risk Scorer", expanded=False):
            st.caption(f"当前风险：{risk.get('tier', 'unknown')} · {risk.get('score', 0)} 分")
            for feature in risk.get("features") or []:
                st.markdown(f"- +{feature.get('points', 0)} {feature.get('detail', '')}")
            history = result.get("sql_risk_history") or []
            if len(history) > 1:
                st.caption(f"本次共评估 {len(history)} 条候选 SQL（含重试和下钻）")

    schema_links = result.get("schema_links") or {}
    if schema_links:
        with st.expander("🔗 Schema Linking", expanded=False):
            st.markdown("**关联表：** " + ", ".join(schema_links.get("tables") or []))
            columns = schema_links.get("columns") or []
            if columns:
                st.markdown("**命中字段：**")
                for column in columns:
                    st.markdown(
                        f"- `{column.get('name')}` · {column.get('reason', '')}"
                    )
            for value in schema_links.get("value_links") or []:
                st.markdown(
                    f"- 值链接：`{value.get('mention')}` → "
                    f"`{value.get('column')}`"
                )
            for join in schema_links.get("join_paths") or []:
                st.markdown(
                    f"- JOIN：`{join.get('from_table')}.{join.get('from_column')}` = "
                    f"`{join.get('to_table')}.{join.get('to_column')}`"
                )
            for metric in schema_links.get("metric_links") or []:
                st.markdown(
                    f"- 指标：**{metric.get('name')}** = `{metric.get('formula')}`"
                )

    workflow_plan = result.get("workflow_plan") or {}
    if workflow_plan:
        with st.expander("🧭 Workflow Planner", expanded=False):
            st.caption(f"分析等级：{workflow_plan.get('level', '未知')} · 最大下钻：{workflow_plan.get('max_depth', 0)} 轮")
            st.json(workflow_plan)
            st.caption(f"SQL 动作：{result.get('tool_calls_used', 0)} / {workflow_plan.get('max_tool_calls', 0)}")

    python_result = result.get("python_insights") or {}
    if python_result:
        with st.expander("🐍 Python 统计分析", expanded=python_result.get("status") == "ok"):
            st.json(python_result)

    initial_plan = result.get("initial_plan") or {}
    if initial_plan:
        labels = {
            "metric_query": "指标查询",
            "trend_analysis": "趋势分析",
            "anomaly_diagnosis": "异常诊断",
            "attribution_analysis": "归因分析",
            "user_segmentation": "用户分群",
            "funnel_retention": "漏斗 / 留存分析",
        }
        st.markdown(
            "**🧭 分析计划** · "
            + labels.get(initial_plan.get("question_type"), "指标查询")
        )
        if initial_plan.get("metric_definition"):
            st.caption(f"指标口径：{initial_plan['metric_definition']}")
        if initial_plan.get("decomposition"):
            st.caption(f"拆解路径：{initial_plan['decomposition']}")
        status_labels = {"pending": "待执行", "completed": "已完成", "skipped": "已跳过", "failed": "失败", "superseded": "已改选"}
        for step in result.get("plan_steps") or initial_plan.get("steps") or []:
            status = status_labels.get(step.get("status", "pending"), "待执行")
            st.markdown(f"- {step.get('id')}: {step.get('question')} ({status})")
        for limitation in initial_plan.get("limitations") or []:
            st.caption(f"数据限制：{limitation}")

    trace = result.get("analysis_trace") or []
    if trace:
        with st.expander("🧠 Analyzer 决策轨迹", expanded=False):
            for decision in trace:
                followup = decision.get("followup_question")
                st.markdown(
                    f"**第 {decision.get('round')} 轮**："
                    f"{decision.get('rationale', '')}"
                )
                if followup:
                    gain = decision.get("information_gain")
                    if gain is not None:
                        st.caption(f"相对信息增益：{gain}/5")
                    st.markdown(f"下一步查询：{followup}")
                for candidate in decision.get("considered_candidates") or []:
                    if not candidate.get("selected"):
                        st.caption(
                            f"未选：{candidate.get('question')}；"
                            f"{candidate.get('reason', '信息增益较低')}"
                        )

    policy_trace = result.get("policy_trace") or []
    if policy_trace:
        with st.expander("🧭 Policy 动作路由", expanded=False):
            st.caption(
                f"任务：{result.get('task_type', '')} · "
                f"复杂度：L{result.get('complexity', 0)} · "
                f"SQL 工具调用：{result.get('tool_calls_used', 0)}/{result.get('max_tool_calls', 0)}"
            )
            score = result.get("confidence", 0.0)
            failures = len(result.get("previous_failures") or [])
            st.caption(
                f"证据充分度：{score:.2f}（规则评分，非统计概率） · "
                f"失败记录：{failures} 次"
            )
            for decision in policy_trace:
                st.markdown(
                    f"- `{decision.get('after', '')}` → "
                    f"`{decision.get('next_action', '')}` "
                    f"（充分度 {decision.get('confidence', 0):.2f}，"
                    f"剩余 SQL 动作 {decision.get('remaining_calls', 0)}）"
                )
                if decision.get("reason"):
                    st.caption(decision["reason"])

    evidence = result.get("analysis_evidence") or []
    display_rows = result.get("query_result")
    display_columns = result.get("columns") or []
    if evidence:
        st.markdown("**🧭 自主分析证据链**")
        for item in evidence:
            with st.expander(
                f"第 {item.get('round')} 轮：{item.get('question', '')}",
                expanded=len(evidence) == 1,
            ):
                st.code(item.get("sql") or "", language="sql")
                item_rows = item.get("rows") or []
                item_columns = item.get("columns") or []
                if item_rows and item_columns:
                    st.dataframe(
                        pd.DataFrame(item_rows, columns=item_columns),
                        use_container_width=True,
                    )
                if item.get("truncated"):
                    st.caption(f"仅展示前 {len(item_rows)} 行，共 {item.get('row_count')} 行")
        display_rows = evidence[-1].get("rows") or []
        display_columns = evidence[-1].get("columns") or []
    else:
        sql = result.get("sql_query")
        if sql:
            st.markdown("**🧩 生成的 SQL**")
            st.code(sql, language="sql")
        if display_rows is not None and display_columns:
            st.markdown("**📋 查询结果**")
            st.dataframe(
                pd.DataFrame(display_rows, columns=display_columns),
                use_container_width=True,
            )

    chart = result.get("chart")
    if chart and chart.get("should_chart") and display_rows and display_columns:
        try:
            fig = build_figure(
                chart,
                pd.DataFrame(display_rows, columns=display_columns),
            )
            st.markdown("**📊 可视化**")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"图表生成失败：{exc}")

    st.markdown("**💬 回答**")
    st.markdown(result.get("answer") or "(无回答)")


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 配置")
    st.caption(f"供应商：{LLM_PROVIDER}")
    st.caption(f"模型：`{LLM_MODEL}`")
    if LLM_PROVIDER == "glm":
        if LLM_API_KEY and LLM_FALLBACK_API_KEY:
            st.caption(f"自动回退：DeepSeek / {LLM_FALLBACK_MODEL}")
        elif LLM_FALLBACK_API_KEY:
            st.warning("未配置 GLM Key，当前仅使用 DeepSeek")
        elif LLM_API_KEY:
            st.caption("未配置 DeepSeek Key，自动回退不可用")
    st.caption(f"接口：`{LLM_BASE_URL}`")
    st.caption(f"数据库：`{DB_PATH}`")
    st.divider()
    st.subheader("🗄️ 数据表")
    for t in list_tables():
        with st.expander(t):
            st.code(get_table_schema(t), language="text")

# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------
st.title("🛢️ LangGraph SQL Agent")
st.caption("用自然语言查询数据库，自动完成 意图识别 → Schema Linking → 问题分类与分析规划 → SQL 审查与执行 → 结果质检 → 按证据下钻 → 总结")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("输入你的问题，例如：2024 年每月销售额是多少？"):
    if not LLM_AVAILABLE:
        st.error(f"未检测到 API Key。请配置 {LLM_KEY_HINT} 或 DEEPSEEK_API_KEY。")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            result = None
            steps = []
            with st.status("🧭 Agent 正在规划分析…", expanded=True) as progress:
                def show_progress(node: str, state: Dict[str, Any]) -> None:
                    message = summarize_progress(node, state)
                    if message:
                        progress.write(message)
                        title = message if len(message) <= 72 else message[:71] + "…"
                        progress.update(label=title, state="running")

                try:
                    result, steps = run_agent(prompt, on_progress=show_progress)
                except Exception as exc:  # noqa: BLE001
                    progress.update(label="⚠️ Agent 分析中断", state="error", expanded=True)
                    st.error(f"运行出错：{exc}")
                    st.session_state.messages.append({"role": "assistant", "content": f"运行出错：{exc}"})
                else:
                    failed = "finalize_error" in steps or "answer_python_unavailable" in steps
                    progress.update(
                        label="⚠️ Agent 未能完成分析" if failed else "✅ Agent 分析完成",
                        state="error" if failed else "complete",
                        expanded=True,
                    )
            if result is not None:
                render_result(result, steps)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.get("answer", "")}
                )
