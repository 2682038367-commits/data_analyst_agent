"""Streamlit workspace for the LangGraph data-analysis agent."""
from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import (
    DB_BACKEND, DB_PATH, MYSQL_DATABASE, MYSQL_HOST, MYSQL_PORT,
    LLM_API_KEY, LLM_AVAILABLE, LLM_BASE_URL, LLM_FALLBACK_API_KEY,
    LLM_FALLBACK_MODEL, LLM_KEY_HINT, LLM_MODEL, LLM_PROVIDER, UI_ALLOW_SERVER_LLM,
)
from src.conversation import ConversationInput, last_successful_analysis
from src.db import get_table_schema, init_db, list_tables
from src.graph import run_agent
from src.llm_runtime import PROVIDER_DEFAULTS, personal_llm_settings
from src.progress import summarize_progress
from src.ui import apply_theme, format_run_error, render_header, render_result


st.set_page_config(page_title="Data Analyst · 智能分析工作台", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()

# SQLite 演示库可初始化；MySQL 只验证连接，不修改业务库。
try:
    init_db()
except Exception as exc:  # noqa: BLE001
    st.error(f"数据库连接失败：{exc}")
    st.stop()

database_label = (f"MySQL · {MYSQL_DATABASE}" if DB_BACKEND == "mysql"
                  else "SQLite · 电商示例库")
database_detail = (f"{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}" if DB_BACKEND == "mysql"
                   else str(DB_PATH))
if "messages" not in st.session_state:
    st.session_state.messages = []


def apply_personal_llm() -> None:
    """Form callback: save per-session credentials, then clear password widgets."""
    provider = st.session_state.get("personal_llm_provider", "GLM").lower()
    previous = st.session_state.get("personal_llm_settings")
    if previous is not None and previous.provider != provider:
        previous = None
    primary_key = st.session_state.get("personal_llm_key_input", "") or (
        previous.api_key if previous else ""
    )
    fallback_key = st.session_state.get("personal_fallback_key_input", "") or (
        previous.fallback_api_key if previous else ""
    )
    model = st.session_state.get(f"personal_model_{provider}", "")
    try:
        st.session_state.personal_llm_settings = personal_llm_settings(
            provider, primary_key, model, fallback_key,
        )
    except ValueError as exc:
        st.session_state.personal_llm_notice = ("error", str(exc))
    else:
        st.session_state.personal_llm_notice = ("success", "已应用。后续提问使用你自己的 API。")
    finally:
        st.session_state.personal_llm_key_input = ""
        st.session_state.personal_fallback_key_input = ""


with st.sidebar:
    st.markdown('<div class="studio-sidebar-brand">◈ Data Analyst</div>'
                '<div class="studio-sidebar-kicker">你的只读数据分析工作台</div>',
                unsafe_allow_html=True)
    st.caption("当前工作区")
    st.markdown(f"**{database_label}**")
    st.divider()
    st.subheader("模型 API")
    modes = (["使用平台配置", "使用我的 API"]
             if UI_ALLOW_SERVER_LLM and LLM_AVAILABLE else ["使用我的 API"])
    mode = st.radio("模型配置来源", modes, label_visibility="collapsed", key="llm_mode")
    saved_settings = st.session_state.get("personal_llm_settings")
    if mode == "使用我的 API":
        st.caption("Key 仅保存在当前 Streamlit 会话的服务端内存中，不写入项目配置。")
        st.caption("分析会向所选模型服务发送必要的表结构与查询结果样本。")
        selected_provider = st.selectbox(
            "供应商", ["GLM", "DeepSeek"],
            index=0 if saved_settings is None or saved_settings.provider == "glm" else 1,
            key="personal_llm_provider",
        )
        provider = selected_provider.lower()
        default_model = PROVIDER_DEFAULTS[provider][1]
        current_model = (saved_settings.model if saved_settings and saved_settings.provider == provider
                         else default_model)
        with st.form("personal_llm_form"):
            st.text_input("API Key", type="password", key="personal_llm_key_input",
                          placeholder="留空则保留当前供应商已保存的 Key")
            st.text_input("模型名称", value=current_model, key=f"personal_model_{provider}")
            if provider == "glm":
                st.text_input(
                    "DeepSeek 回退 Key（可选）", type="password",
                    key="personal_fallback_key_input",
                    placeholder="留空则保留已保存的回退 Key",
                )
            st.form_submit_button("应用到当前会话", width="stretch", on_click=apply_personal_llm)
        notice = st.session_state.pop("personal_llm_notice", None)
        if notice:
            (st.success if notice[0] == "success" else st.error)(notice[1])
        if saved_settings:
            st.caption(f"已配置：{saved_settings.provider.upper()} · {saved_settings.model}")
            if st.button("清除我的 API 配置", width="stretch"):
                st.session_state.pop("personal_llm_settings", None)
                st.rerun()
        else:
            st.info("请填写 API Key 并点击应用。")
    else:
        st.caption(f"主模型：{LLM_PROVIDER.upper()} · {LLM_MODEL}")
        if LLM_PROVIDER == "glm" and LLM_FALLBACK_API_KEY:
            st.caption(f"故障回退：DeepSeek · {LLM_FALLBACK_MODEL}")
        elif LLM_PROVIDER == "glm" and not LLM_API_KEY:
            st.info("GLM 不可用，当前仅使用 DeepSeek 回退模型。")

    if st.session_state.get("messages") and st.button("清空对话", width="stretch"):
        st.session_state.messages = []
        st.session_state.pop("pending_clarification", None)
        st.rerun()

    st.divider()
    st.subheader("数据表")
    try:
        tables = list_tables()
    except Exception as exc:  # noqa: BLE001
        st.error(f"读取表结构失败：{exc}")
        tables = []
    st.caption(f"当前可见 {len(tables)} 张表")
    if tables:
        selected_table = st.selectbox("浏览字段与结构", tables, label_visibility="collapsed")
        with st.expander("查看表结构", expanded=False):
            st.code(get_table_schema(selected_table), language="sql")
    else:
        st.info("尚未发现可查询的数据表。")

    with st.expander("连接详情", expanded=False):
        st.caption(f"数据库：{database_detail}")
        endpoint = (saved_settings.base_url if saved_settings else "待配置") if mode == "使用我的 API" else LLM_BASE_URL
        st.caption(f"模型接口：{endpoint}")
        st.caption("SQL 执行前会进行只读安全检查。")


active_settings = saved_settings if mode == "使用我的 API" else None
llm_available = bool(active_settings) if mode == "使用我的 API" else LLM_AVAILABLE
model_label = (f"{active_settings.provider.upper()} · {active_settings.model}"
               if active_settings else f"{LLM_PROVIDER.upper()} · {LLM_MODEL}"
               if mode == "使用平台配置" else "等待配置模型 API")
render_header(database_label, model_label)

suggested_prompt = None
if not st.session_state.messages:
    st.subheader("从一个问题开始")
    st.caption("明确指标、时间范围和分组维度，通常能得到更可靠的结论。")
    if DB_BACKEND == "sqlite":
        examples = [
            "2024 年总销售额是多少？",
            "各渠道销售额有什么差异？",
            "2024 年每月销售额趋势怎么样？",
        ]
        example_columns = st.columns(3)
        for index, (column, example) in enumerate(zip(example_columns, examples)):
            with column:
                if st.button(example, key=f"example_{index}", width="stretch"):
                    suggested_prompt = example
    else:
        st.info("已连接真实数据库。请根据左侧数据表，提出与你的业务字段对应的问题。")

for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("result") is not None:
            render_result(message["result"], message.get("steps") or [],
                          key_prefix=f"history_{message_index}")
        else:
            st.markdown(message.get("content") or "")

pending = st.session_state.get("pending_clarification") or {}
clarification = pending.get("clarification") or {}
options = {option["id"]: option for option in clarification.get("options") or []}
selected_metric = None
pending_panel = None
if options:
    pending_panel = st.empty()
    with pending_panel.container(border=True):
        selection = st.radio(
            "选择指标口径", list(options), index=None,
            format_func=lambda key: f"{options[key]['name']} ({key}) · {options[key]['description']}",
            key=f"metric_choice_{len(st.session_state.messages)}",
        )
        if st.button("确认并继续分析", disabled=selection is None, type="primary"):
            selected_metric = selection

typed_prompt = st.chat_input("输入新问题，或接着问：只看线上渠道、改成环比…")
prompt = typed_prompt or suggested_prompt
conversation: ConversationInput = {"previous": last_successful_analysis(st.session_state.messages)}
user_message = prompt
resuming_clarification = bool(selected_metric and not prompt)
if resuming_clarification:
    prompt = pending["question"]
    user_message = f"按「{options[selected_metric]['name']}（{selected_metric}）」口径继续。"
    conversation = {
        "resume": True,
        "previous": pending.get("inherited_from"),
        "user_question": pending.get("user_question") or prompt,
        "metric_choices": {**(pending.get("metric_choices") or {}), clarification["alias"]: selected_metric},
    }

if prompt:
    if not llm_available:
        st.error("请先在左侧配置并应用你的模型 API Key。"
                 if mode == "使用我的 API" else f"未检测到 API Key：{LLM_KEY_HINT}。")
    else:
        if not resuming_clarification:
            st.session_state.pop("pending_clarification", None)
        st.session_state.messages.append({"role": "user", "content": user_message})
        with st.chat_message("user"):
            st.markdown(user_message)

        with st.chat_message("assistant"):
            result: dict[str, Any] | None = None
            steps: list[str] = []
            with st.status("正在理解问题并规划分析…", expanded=True) as progress:
                def show_progress(node: str, state: dict[str, Any]) -> None:
                    message = summarize_progress(node, state)
                    if message:
                        progress.write(message)
                        title = message if len(message) <= 72 else message[:71] + "…"
                        progress.update(label=title, state="running")

                try:
                    result, steps = run_agent(prompt, on_progress=show_progress,
                                              llm_settings=active_settings, conversation=conversation)
                except Exception as exc:  # noqa: BLE001
                    progress.update(label="分析中断", state="error", expanded=False)
                    secrets = (LLM_API_KEY, LLM_FALLBACK_API_KEY)
                    if active_settings is not None:
                        secrets = (active_settings.api_key, active_settings.fallback_api_key)
                    error_text = format_run_error(exc, secrets)
                    st.error(error_text)
                    st.session_state.messages.append({"role": "assistant", "content": error_text})
                else:
                    failed = "finalize_error" in steps or "answer_python_unavailable" in steps
                    waiting = result.get("clarification")
                    label = "分析未完成" if failed else "分析完成"
                    if waiting:
                        label = "等待确认口径" if waiting.get("options") else "等待补充问题"
                    progress.update(label=label, state="error" if failed else "complete", expanded=False)
            if result is not None:
                render_result(result, steps, key_prefix=f"current_{len(st.session_state.messages)}")
                st.session_state.messages.append({"role": "assistant", "result": result,
                                                  "steps": steps})
                if (result.get("clarification") or {}).get("options"):
                    st.session_state.pending_clarification = result
                    st.rerun()
                st.session_state.pop("pending_clarification", None)
                if pending_panel is not None:
                    pending_panel.empty()
