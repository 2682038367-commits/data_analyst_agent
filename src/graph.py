"""Policy-driven LangGraph SQL agent with a fast path for simple metrics.

The planner controls optional schema search, metric lookup, semantic review,
result validation, drill-down, numeric profiling, and visualization. Every SQL
execution still passes deterministic read-only and compilation checks.
"""

import json
import re
from datetime import datetime
from functools import partial
from typing import Any, Callable, Dict, List, Tuple
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from . import prompts
from . import config
from .config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FALLBACK_API_KEY,
    LLM_FALLBACK_BASE_URL,
    LLM_FALLBACK_MODEL,
    LLM_KEY_HINT,
    LLM_MODEL,
    LLM_PROXY,
    LLM_TEMPERATURE,
    MAX_ANALYSIS_DEPTH,
    MAX_RETRIES,
    RESULT_MAX_ROWS,
)
from .analysis_workflow import (
    active_question,
    complete_plan_step,
    format_evidence,
    needs_broad_schema,
    choose_drilldown,
    evidence_sufficiency,
    normalize_initial_plan,
    snapshot_evidence,
)
from .analysis_spec import AnalysisSpec, build_analysis_spec, render_analysis_spec
from .db import get_connection
from .conversation import ConversationInput
from .mysql_backend import list_mysql_tables, mysql_table_columns, quote_identifier
from .llm_runtime import RuntimeLLMSettings
from .monthly_yoy import (
    build_monthly_gmv_yoy, monthly_gmv_yoy_columns,
    summarize_monthly_gmv_yoy,
)
from .result_validator import format_validation_feedback, validate_result, validate_strict_result
from .sql_risk import score_sql_risk
from .python_tools import run_python_task, validate_sample_contract
from .statistics_routing import bind_statistical_request
from .workflow_planner import normalize_workflow_plan
from .schema_linking import active_semantic_layer, link_question_to_schema, resolve_question_semantics
from .semantic.resolver import render_semantic_context, resolve_metric_clarification, shared_metric_aliases
from .state import AgentState, default_state
from .viz import parse_chart_spec

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _build_http_clients():
    """构建显式 httpx 客户端，默认绕过环境代理。

    很多开发机配置了 socks 代理（如 Clash 的 socks://127.0.0.1:7897），
    但 httpx/openai 客户端不支持 socks 协议，会导致 ChatOpenAI 初始化失败。
    当前模型服务可按需直连，因此默认 trust_env=False 忽略环境代理；
    如需代理，在 .env 里配置 LLM_PROXY=http://... 即可。
    """
    if LLM_PROXY:
        client = httpx.Client(proxy=LLM_PROXY, trust_env=False)
        async_client = httpx.AsyncClient(proxy=LLM_PROXY, trust_env=False)
    else:
        client = httpx.Client(trust_env=False)
        async_client = httpx.AsyncClient(trust_env=False)
    return client, async_client


def _get_llm(model: str | None = None, *, settings: RuntimeLLMSettings | None = None) -> Runnable:
    """Build a model from one request's settings, never process-global mutation."""
    primary_key = settings.api_key if settings is not None else LLM_API_KEY
    primary_url = settings.base_url if settings is not None else LLM_BASE_URL
    primary_model = settings.model if settings is not None else LLM_MODEL
    fallback_key = settings.fallback_api_key if settings is not None else LLM_FALLBACK_API_KEY
    fallback_url = settings.fallback_base_url if settings is not None else LLM_FALLBACK_BASE_URL
    fallback_model = settings.fallback_model if settings is not None else LLM_FALLBACK_MODEL
    if not primary_key and not fallback_key:
        raise RuntimeError(
            f"未配置模型 API Key：请设置 {LLM_KEY_HINT} 或 DEEPSEEK_API_KEY"
        )
    http_client, http_async_client = _build_http_clients()

    def build_client(api_key: str, base_url: str, model_name: str) -> ChatOpenAI:
        return ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model_name,
            temperature=LLM_TEMPERATURE,
            http_client=http_client,
            http_async_client=http_async_client,
            http_socket_options=(),
        )

    if primary_key:
        primary = build_client(primary_key, primary_url, model or primary_model)
        if fallback_key:
            secondary = build_client(
                fallback_key, fallback_url, fallback_model
            )
            return primary.with_fallbacks([secondary])
        return primary
    return build_client(
        fallback_key, fallback_url, model or fallback_model,
    )


_SQL_STRAY_CONTROL = r"[\x00-\x08\x0b\x0e-\x1f\x7f]"


def _clean_sql_whitespace(sql: str) -> str:
    """Replace stray ASCII controls at whitespace boundaries in generated SQL."""
    if not re.search(_SQL_STRAY_CONTROL, sql):
        return sql

    mysql = config.DB_BACKEND == "mysql"
    line_comment = r"--(?=[\x00-\x20\x7f])[^\n]*|#[^\n]*" if mysql else r"--[^\n]*"
    protected = [line_comment, r"/\*[\s\S]*?(?:\*/|\Z)", r"`(?:``|[^`])*(?:`|\Z)"]
    if not mysql:
        protected.append(r"\[[^\]]*(?:\]|\Z)")

    def control_spans(backslash_escapes: bool) -> set[tuple[int, int]]:
        quoted = []
        for quote in ("'", '"'):
            content = f"{quote}{quote}|[^{quote}]"
            if backslash_escapes:
                content = rf"\\(?:[\s\S]|\Z)|{quote}{quote}|[^{quote}\\]"
            quoted.append(f"{quote}(?:{content})*(?:{quote}|\\Z)")
        pattern = "|".join([*protected, *quoted, f"(?P<control>{_SQL_STRAY_CONTROL}+)"])
        return {match.span() for match in re.finditer(pattern, sql) if match.lastgroup == "control"}

    spans = control_spans(backslash_escapes=False)
    if mysql and "\\" in sql:
        # Only rewrite spans outside quotes in both MySQL escape modes.
        spans &= control_spans(backslash_escapes=True)

    cleaned = list(sql)
    for start, end in spans:
        if start == 0 or end == len(sql) or sql[start - 1] in " \t\r\n\f" or sql[end] in " \t\r\n\f":
            cleaned[start:end] = [" "] * (end - start)
    return "".join(cleaned)


def _extract_sql(text: str) -> str:
    """Unwrap the model output and normalize SQL whitespace before validation."""
    text = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    return _clean_sql_whitespace(text).strip().rstrip(";").strip()


def _parse_json_object(text: str) -> Any:
    """尽力从 LLM 文本中解析出 JSON 对象，失败返回 None。"""
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group(0) if m else text)
    except Exception:  # noqa: BLE001
        return None


def _format_rows(rows: List[Dict[str, Any]], limit: int = 50) -> str:
    return json.dumps(rows[:limit], ensure_ascii=False)


FORBIDDEN_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create", "replace",
    "attach", "detach", "pragma", "vacuum", "reindex", "trigger",
    "grant", "revoke", "truncate",
)


def check_sql_safe(sql: str) -> Tuple[bool, str]:
    """SQL 安全校验：只允许单条 SELECT 查询。"""
    s = sql.strip().rstrip(";").strip()
    if not s:
        return False, "SQL 为空"
    parts = [p for p in s.split(";") if p.strip()]
    if len(parts) > 1:
        return False, "一次只允许执行一条 SQL"
    s = parts[0].strip() if parts else s
    low = s.lower()
    if not (low.startswith("select") or low.startswith("with")):
        return False, "仅允许 SELECT 查询"
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", low):
            return False, f"检测到禁用关键字: {kw}"
    if config.DB_BACKEND == "mysql" and re.search(
        r"\b(?:into|outfile|dumpfile|load_file|sleep|benchmark|get_lock|release_lock|is_free_lock|for\s+update|lock\s+in\s+share\s+mode)\b",
        low,
    ):
        return False, "MySQL 查询包含不允许的文件、锁或副作用操作"
    return True, ""


def compile_check(sql: str) -> Tuple[bool, str]:
    """用 EXPLAIN 做确定性编译校验：验证语法 / 表名 / 列名，不真正执行。"""
    conn = get_connection()
    try:
        conn.execute("EXPLAIN " + sql)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------

def plan_workflow(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """One LLM call decides which nodes are allowed to run."""
    question = state["question"]
    conversation = state.get("conversation")
    system, request = prompts.WORKFLOW_PLAN_SYSTEM, question
    if conversation is not None and not conversation.get("resume"):
        system += prompts.CONVERSATION_PLAN_SYSTEM
        request = json.dumps({"本轮问题": question, "最近一次成功分析": conversation.get("previous")},
                             ensure_ascii=False)
    elif conversation is not None:
        request += "\n用户已确认的指标 ID：" + json.dumps(conversation.get("metric_choices") or {}, ensure_ascii=False)

    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=request),
    ])
    raw = _parse_json_object(resp.content if isinstance(resp.content, str) else str(resp.content))
    updates = _resolve_conversation_turn(state, raw)
    effective_question = updates.get("question", question)
    plan = normalize_workflow_plan(raw, question=effective_question, max_depth=MAX_ANALYSIS_DEPTH)
    if conversation is not None and not updates.get("clarification") and plan["task_type"] != "other":
        layer = active_semantic_layer()
        shared_aliases = shared_metric_aliases(effective_question, layer) if layer is not None else set()
        if shared_aliases:
            links = resolve_question_semantics(effective_question, semantic_layer=layer)
            updates["clarification"] = resolve_metric_clarification(
                links, shared_aliases, updates["metric_choices"],
            )
    return {
        **updates,
        "workflow_plan": plan,
        "task_type": plan["task_type"],
        "complexity": plan["complexity"],
        "max_tool_calls": plan["max_tool_calls"],
        "intent": "other" if plan["task_type"] == "other" else "database",
    }


def _resolve_conversation_turn(state: AgentState, raw: Any) -> Dict[str, Any]:
    conversation = state.get("conversation")
    if conversation is None:
        return {}

    question = state["question"]
    previous = conversation.get("previous")
    if conversation.get("resume"):
        return {"user_question": conversation.get("user_question") or question,
                "inherited_from": previous, "metric_choices": dict(conversation.get("metric_choices") or {})}

    data = raw if isinstance(raw, dict) else {}
    relation = data.get("conversation_relation")
    resolved = data.get("resolved_question")
    updates: Dict[str, Any] = {"user_question": question, "metric_choices": {}}
    if (relation == "followup" and previous and isinstance(resolved, str)
            and resolved.strip() and resolved.strip() != question.strip() and len(resolved) <= 3000):
        updates.update(question=resolved.strip(), inherited_from=previous,
                       metric_choices=dict(previous.get("metric_choices") or {}))
    elif relation in ("missing_context", "followup"):
        updates["clarification"] = {
            "question": "请补充本轮要分析的指标、时间或具体结果，我需要这些信息来确定查询条件。",
            "options": [],
        }
    return updates


def ask_clarification(state: AgentState) -> Dict[str, Any]:
    return {"answer": state["clarification"]["question"]}


def check_tool_inputs(state: AgentState) -> Dict[str, Any]:
    """Bind statistical variable roles against discovered metadata before SQL."""
    task = state["workflow_plan"]["python_task"]
    if task == "unsupported":
        check = {"ok": False, "reason": "未注册的 Python 统计任务"}
        return {"tool_check": check, "python_insights": {"status": "unsupported", "task": task,
                                                   "reason": check["reason"]}}
    conn = get_connection()
    try:
        names = (list_mysql_tables(conn) if config.DB_BACKEND == "mysql" else
                 [row[0] for row in conn.execute(
                     "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                 )])
        tables = []
        for name in names:
            columns = []
            quoted = name.replace('"', '""')
            rows = (mysql_table_columns(conn, name) if config.DB_BACKEND == "mysql" else
                    conn.execute(f'PRAGMA table_info("{quoted}")'))
            for row in rows:
                column_name = row["COLUMN_NAME"] if config.DB_BACKEND == "mysql" else row[1]
                declared = str((row["COLUMN_TYPE"] if config.DB_BACKEND == "mysql" else row[2]) or "").upper()
                kind = ("number" if any(token in declared for token in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE"))
                        else "text" if any(token in declared for token in ("TEXT", "CHAR", "CLOB", "ENUM", "SET")) else "other")
                columns.append({"name": column_name, "qualified_name": f"{name}.{column_name}",
                                "type": declared, "kind": kind})
            tables.append({"name": name, "columns": columns})
    finally:
        conn.close()
    plan = dict(state["workflow_plan"])
    check = bind_statistical_request(state["question"], {"tables": tables}, task,
                                     plan.get("stat_variables"), metric_choices=state.get("metric_choices"))
    updates = {"tool_check": check}
    if check["ok"]:
        plan["python_task"] = check["task"]
        plan["stat_bindings"] = check["bindings"]
        updates["workflow_plan"] = plan
    else:
        updates["python_insights"] = {"status": "unsupported", "task": task,
                                      "reason": check["reason"]}
    return updates


def answer_python_unavailable(state: AgentState) -> Dict[str, Any]:
    """Never ask an LLM to invent a statistical result from missing inputs."""
    result = state.get("python_insights") or {}
    answer = f"无法完成统计检验：{result.get('reason', '缺少所需数据')}。"
    return {"analysis": answer, "answer": answer}

def compact_schema() -> str:
    """Read small DDL metadata for the fast path, without catalog linking/search."""
    conn = get_connection()
    try:
        if config.DB_BACKEND == "mysql":
            lines = []
            for table in list_mysql_tables(conn):
                columns = mysql_table_columns(conn, table)
                fields = ", ".join(
                    f"{quote_identifier(str(row['COLUMN_NAME']))} {row['COLUMN_TYPE']}"
                    for row in columns
                )
                lines.append(f"CREATE TABLE {quote_identifier(table)} ({fields});")
            return "\n".join(lines)
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return "\n".join(str(row[1]) for row in rows if row[1])
    finally:
        conn.close()


def _semantic_for_state(state: AgentState) -> tuple[Dict[str, Any], str]:
    links = (state.get("schema_links") or {}).get("semantic_links")
    if links is None:
        links = state.get("semantic_links")
    if links is None:
        links = resolve_question_semantics(active_question(state), metric_choices=state.get("metric_choices"))
    return links, render_semantic_context(links)


def _statistical_sql_context(state: AgentState) -> str:
    plan = state.get("workflow_plan") or {}
    contract = prompts.PYTHON_SQL_CONTRACTS.get(plan.get("python_task"))
    if not contract:
        return "无"
    return contract + "\n已验证变量绑定：" + json.dumps(
        plan.get("stat_bindings") or {}, ensure_ascii=False
    )


def _analysis_spec(state: AgentState, semantic_links: Dict[str, Any] | None = None) -> AnalysisSpec:
    question = active_question(state)
    existing = state.get("analysis_spec")
    if existing is not None and existing["question"] == question:
        return existing
    return build_analysis_spec(question, semantic_links)


def _sql_query_context(state: AgentState, semantic_context: str, spec: AnalysisSpec) -> str:
    context = prompts.SQL_QUERY_CONTEXT_TEMPLATE.format(
        dialect="MySQL 8+" if config.DB_BACKEND == "mysql" else "SQLite",
        schema=state.get("schema") or compact_schema(),
        semantic_context=semantic_context,
        original_question=state["question"],
        initial_plan=json.dumps(state.get("initial_plan") or {}, ensure_ascii=False),
        python_task_context=_statistical_sql_context(state),
        question=spec["question"],
    )
    context += "\n本轮结构化分析计划：\n" + render_analysis_spec(spec) + "\n"
    inherited = state.get("inherited_from")
    if inherited:
        context += ("\n上一轮查询引用（仅用于核对继承的时间、指标与过滤条件，本轮明示条件优先）：\n"
                    f"{inherited['sql']}\n")
    return context


def lookup_metric(state: AgentState) -> Dict[str, Any]:
    """Expose governed metrics already resolved from the active semantic config."""
    links, context = _semantic_for_state(state)
    return {
        "schema": state.get("schema") or compact_schema(),
        "semantic_links": links,
        "semantic_context": context,
    }


def direct_answer(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """节点 1b：非数据库问题直接回答。"""
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.DIRECT_ANSWER_SYSTEM),
        HumanMessage(content=state["question"]),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    return {"analysis": text, "answer": text}


def retrieve_schema(state: AgentState) -> Dict[str, Any]:
    """节点 2：构建 Catalog，并把用户问题链接到相关 schema 子图。"""
    _, links, schema = link_question_to_schema(
        state["question"], expand_neighbors=needs_broad_schema(state["question"]),
        metric_choices=state.get("metric_choices"),
    )
    return {
        "schema_links": links,
        "semantic_links": links.get("semantic_links"),
        "semantic_context": render_semantic_context(links.get("semantic_links") or {}),
        "schema_link_history": [links],
        "schema": schema,
        "tables": links["tables"],
    }


def create_analysis_plan(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """查询前分类并规划可执行步骤；解析失败时退化为单步核心查询。"""
    prompt = prompts.INITIAL_PLAN_TEMPLATE.format(
        today=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
        question=state["question"],
        schema=state.get("schema", ""),
        max_steps=1,
    )
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.INITIAL_PLAN_SYSTEM.replace(
            "SQLite", "MySQL 8+" if config.DB_BACKEND == "mysql" else "SQLite"
        )),
        HumanMessage(content=prompt),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    plan = normalize_initial_plan(
        _parse_json_object(text),
        question=state["question"],
        max_followups=0,
        schema=state.get("schema", ""),
    )
    return {
        "initial_plan": plan,
        "plan_steps": plan["steps"],
        "followup_question": plan["steps"][0]["question"],
    }


def generate_sql(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """节点 3：为核心问题或 Analyzer 追问生成 SQL。"""
    feedback = ""
    if state.get("feedback"):
        feedback = (
            "上一次生成的 SQL 存在以下问题，请针对性修复后重新生成：\n"
            f"{state['feedback']}\n\n"
        )
    semantic_links, semantic_context = _semantic_for_state(state)
    spec = _analysis_spec(state, semantic_links)
    prompt = prompts.GENERATE_SQL_TEMPLATE.format(
        query_context=_sql_query_context(state, semantic_context, spec),
        analysis_context=format_evidence(state.get("analysis_evidence") or []),
        error_feedback=feedback,
    )
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.GENERATE_SQL_SYSTEM.replace(
            "SQLite", "MySQL 8+" if config.DB_BACKEND == "mysql" else "SQLite"
        )),
        HumanMessage(content=prompt),
    ])
    sql = _extract_sql(resp.content if isinstance(resp.content, str) else str(resp.content))
    return {
        "sql_query": sql, "feedback": None, "analysis_spec": spec,
        "semantic_links": semantic_links, "semantic_context": semantic_context,
        "tool_calls_used": state.get("tool_calls_used", 0) + 1,
    }


def assess_sql_risk(state: AgentState) -> Dict[str, Any]:
    """Score every generated SQL before deciding whether LLM review is worth its cost."""
    report = score_sql_risk(
        state.get("sql_query", ""), active_question(state),
        task_type=(state.get("workflow_plan") or {}).get("task_type", ""),
    )
    history = list(state.get("sql_risk_history") or [])
    history.append({
        "sql": state.get("sql_query", ""), "question": active_question(state),
        "analysis_depth": state.get("analysis_depth", 0), **report,
    })
    return {"sql_risk": report, "sql_risk_history": history}

def review_sql(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """节点 4：SQL 审查 = 安全校验 + 编译校验 + 语义审查。"""
    sql = state.get("sql_query", "")

    # 1. 安全校验（确定性）
    ok, reason = check_sql_safe(sql)
    if not ok:
        return {"review_issues": [reason], "feedback": reason}

    # 2. 编译校验：语法 / 表名 / 列名（确定性，EXPLAIN 不真正执行）
    ok, err = compile_check(sql)
    if not ok:
        msg = f"SQL 无法编译（表/列不存在或语法错误）：{err}"
        return {"review_issues": [msg], "feedback": msg}

    # 3. 语义审查（LLM）：COUNT/DISTINCT、JOIN 膨胀、聚合粒度、时间窗口等
    semantic_links, semantic_context = _semantic_for_state(state)
    spec = _analysis_spec(state, semantic_links)
    issues = _llm_review_sql(
        sql,
        query_context=_sql_query_context(state, semantic_context, spec),
        prior_queries=format_evidence(state.get("analysis_evidence") or [], row_limit=0),
        llm_settings=llm_settings,
    )
    if issues:
        feedback = "SQL 语义审查发现问题，请针对性修复：\n" + "\n".join(f"- {i}" for i in issues)
        return {"review_issues": issues, "feedback": feedback}

    return {"review_issues": [], "feedback": None}


def _llm_review_sql(sql: str, *, query_context: str, prior_queries: str,
                    llm_settings: RuntimeLLMSettings | None = None) -> List[str]:
    """LLM 语义审查，返回问题列表；解析失败则放行（fail-open）。"""
    prompt = prompts.REVIEW_TEMPLATE.format(query_context=query_context, prior_queries=prior_queries, sql=sql)
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.REVIEW_SYSTEM),
        HumanMessage(content=prompt),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    data = _parse_json_object(text)
    if not isinstance(data, dict):
        return []  # 解析失败放行，避免审查器自身不稳定卡死流程
    if not data.get("approved", True):
        return [str(i) for i in (data.get("issues") or [])]
    return []


def execute_sql(state: AgentState) -> Dict[str, Any]:
    """节点 5：执行 SQL。"""
    sql = state.get("sql_query", "")
    ok, reason = check_sql_safe(sql)
    if not ok:
        return {"query_result": None, "feedback": reason}
    ok, reason = compile_check(sql)
    if not ok:
        return {"query_result": None, "feedback": f"SQL 无法编译：{reason}"}
    conn = get_connection()
    try:
        cur = conn.execute(sql)
        rows = [dict(r) for r in cur.fetchmany(RESULT_MAX_ROWS + 1)]
        columns = [d[0] for d in cur.description] if cur.description else []
        calendar = _analysis_spec(state)["calendar"]
        source_rows = None
        if calendar is not None:
            year = calendar["year"]
            source_rows = len(rows)
            try:
                if source_rows > RESULT_MAX_ROWS:
                    raise ValueError("月度汇总结果已截断，请先按自然月聚合")
                rows = build_monthly_gmv_yoy(year, rows, columns)
            except ValueError as exc:
                return {"query_result": None, "columns": None, "monthly_yoy_source_rows": None,
                        "feedback": f"月度同比取数不符合要求：{exc}",
                        "tool_calls_used": state.get("tool_calls_used", 0) + 1}
            columns = monthly_gmv_yoy_columns(year)
        return {"query_result": rows, "columns": columns, "feedback": None,
                "monthly_yoy_source_rows": source_rows, "tool_calls_used": state.get("tool_calls_used", 0) + 1}
    except Exception as exc:  # noqa: BLE001
        return {"query_result": None, "columns": None, "feedback": f"SQL 执行报错：{exc}", "tool_calls_used": state.get("tool_calls_used", 0) + 1}
    finally:
        conn.close()


def _check_results(state: AgentState, *, strict: bool = False,
                   llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """节点 6：确定性规则检查 + LLM 业务语义复核。"""
    rows = state.get("query_result") or []
    columns = state.get("columns") or []
    current_question = active_question(state)
    spec = _analysis_spec(state)
    calendar_comparison = state.get("monthly_yoy_source_rows") is not None

    # 第一层：范围、重复、加总等高置信度规则，异常直接回溯 SQL。
    report = validate_result(
        rows, columns, question=current_question, max_rows=RESULT_MAX_ROWS, analysis_spec=spec,
    )
    if strict:
        report = validate_strict_result(
            rows, columns, report,
            allow_all_null=columns[1:4] if calendar_comparison else (),
        )
    else:
        report = {**report, "validation_level": "standard"}
    report["risk_score"] = (state.get("sql_risk") or {}).get("score", 0)
    sample_issue = validate_sample_contract(
        (state.get("workflow_plan") or {}).get("python_task", "none"), rows,
        (state.get("workflow_plan") or {}).get("stat_bindings"),
    )
    if sample_issue:
        report = {**report, "ok": False, "issues": [*report["issues"],
                 {"code": "statistical_sample_grain", "severity": "error",
                  "message": sample_issue}]}
    history = list(state.get("validation_history") or [])
    if not report["ok"]:
        history.append({
            "sql": state.get("sql_query", ""),
            "question": current_question,
            "analysis_depth": state.get("analysis_depth", 0),
            "retry": state.get("retry_count", 0),
            **report,
        })
        issue_messages = [str(item["message"]) for item in report["issues"]]
        return {
            "result_validation": report,
            "validation_history": history,
            "review_issues": issue_messages,
            "feedback": format_validation_feedback(report),
        }

    # Statistical SQL returns input samples, not the final statistical answer.
    # Let the whitelisted Python tool check sample adequacy and calculate the test;
    # an LLM result critic tends to mistake missing SQL p-values for a bad query.
    # The SQL Reviewer checks the source period and metric. For the normalized
    # calendar, missing comparison periods are data limitations, not SQL errors.
    if calendar_comparison or (state.get("workflow_plan") or {}).get("python_task") in prompts.PYTHON_SQL_CONTRACTS:
        return {"result_validation": report, "review_issues": [], "feedback": None}

    # 第二层：粒度、时间窗口、业务量级等需要上下文的异常由 LLM 复核。
    prompt = prompts.CHECK_RESULT_TEMPLATE.format(
        question=current_question,
        analysis_spec=render_analysis_spec(spec),
        python_task_context=_statistical_sql_context(state),
        sql=state.get("sql_query", ""),
        columns=", ".join(columns),
        row_count=len(rows),
        sample=_format_rows(rows, 30),
        deterministic_report=json.dumps(report, ensure_ascii=False),
    )
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.CHECK_RESULT_SYSTEM + (prompts.STRICT_RESULT_SYSTEM if strict else "")),
        HumanMessage(content=prompt),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    data = _parse_json_object(text)
    if isinstance(data, dict) and data.get("ok") is False:
        issues = [str(i) for i in (data.get("issues") or [])]
        if issues:
            llm_report = {
                **report,
                "ok": False,
                "issues": [
                    {"code": "semantic_anomaly", "severity": "error", "message": issue}
                    for issue in issues
                ],
            }
            history.append({
                "sql": state.get("sql_query", ""),
                "question": current_question,
                "analysis_depth": state.get("analysis_depth", 0),
                "retry": state.get("retry_count", 0),
                **llm_report,
            })
            return {
                "result_validation": llm_report,
                "validation_history": history,
                "review_issues": issues,
                "feedback": "执行结果语义质检发现异常：\n"
                + "\n".join(f"- {issue}" for issue in issues),
            }
    return {"result_validation": report, "review_issues": [], "feedback": None}


def check_results(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    return _check_results(state, llm_settings=llm_settings)


def check_results_strict(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    return _check_results(state, strict=True, llm_settings=llm_settings)

def repair_sql(state: AgentState) -> Dict[str, Any]:
    """当前查询失败后计数并回退到 SQL 生成。"""
    return {"retry_count": state.get("retry_count", 0) + 1}


def observe_result(state: AgentState) -> Dict[str, Any]:
    """把本轮通过质检的 SQL 结果固化为 Observation。"""
    question = active_question(state)
    observation = snapshot_evidence(
        question=question,
        sql=state.get("sql_query", ""),
        rows=state.get("query_result"),
        columns=state.get("columns"),
        depth=state.get("analysis_depth", 0),
    )
    return {
        "current_observation": observation,
        "analysis_evidence": [*(state.get("analysis_evidence") or []), observation],
        "plan_steps": complete_plan_step(state.get("plan_steps") or [], question),
    }


def plan_analysis(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """Analyzer 只提出下一问；是否执行由后续 Policy 决定。"""
    depth = state.get("analysis_depth", 0)
    current_question = active_question(state)
    evidence = list(state.get("analysis_evidence") or [])
    max_depth = state["workflow_plan"]["max_depth"]
    remaining_calls = action_budget(state) - state.get("tool_calls_used", 0)
    raw_plan: Any = None
    if depth < max_depth and remaining_calls >= 2:
        prompt = prompts.ANALYSIS_PLANNER_TEMPLATE.format(
            question=state["question"],
            schema=state.get("schema", ""),
            depth=depth,
            max_depth=max_depth,
            remaining_calls=remaining_calls,
            confidence=state.get("confidence", 0.0),
            previous_failures=json.dumps([
                {"question": item.get("question"), "message": str(item.get("message", ""))[:180]}
                for item in (state.get("previous_failures") or [])[-3:]
            ], ensure_ascii=False),
            initial_plan=json.dumps(state.get("initial_plan") or {}, ensure_ascii=False),
            current_observation=json.dumps(state.get("current_observation") or {}, ensure_ascii=False),
            evidence=format_evidence(evidence),
        )
        llm = _get_llm(settings=llm_settings)
        resp = llm.invoke([
            SystemMessage(content=prompts.ANALYSIS_PLANNER_SYSTEM),
            HumanMessage(content=prompt),
        ])
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        raw_plan = _parse_json_object(text)
    plan = choose_drilldown(
        raw_plan, original_question=state["question"], evidence=evidence,
        depth=depth, max_depth=max_depth, schema=state.get("schema", ""),
    )
    if depth < max_depth and remaining_calls < 2:
        plan.update({
            "needs_followup": False, "followup_question": "",
            "rationale": "剩余 SQL 工具预算不足，基于已有证据总结",
            "analysis_type": "tool_budget_limit",
        })
    trace = list(state.get("analysis_trace") or [])
    trace.append({
        "round": depth + 1,
        "source_question": current_question,
        "observation": state.get("current_observation"),
        **plan,
    })
    updates: Dict[str, Any] = {
        "analysis_plan": plan,
        "analysis_trace": trace,
    }
    if not plan["needs_followup"]:
        updates["followup_question"] = None
    return updates


def prepare_followup(state: AgentState) -> Dict[str, Any]:
    """只有 Policy 确定继续后，才准备下一轮 SQL 并变更分析状态。"""
    plan = state.get("analysis_plan") or {}
    followup = str(plan.get("followup_question") or "").strip()
    steps = [dict(step) for step in state.get("plan_steps") or []]
    if not plan.get("needs_followup") or not followup or any(
        step.get("question") == followup for step in steps
    ):
        return {"feedback": "Policy 拒绝无效或重复的下钻问题"}
    link_question = f"{state['question']}\n{followup}"
    _, schema_links, linked_schema = link_question_to_schema(link_question, metric_choices=state.get("metric_choices"))
    history = list(state.get("schema_link_history") or [])
    history.append(schema_links)
    steps.append({
        "id": f"step_{len(steps) + 1}",
        "question": followup,
        "purpose": plan.get("expected_insight", ""),
        "status": "pending",
    })
    return {
        "plan_steps": steps,
        "analysis_plan": None,
        "analysis_spec": None,
        "followup_question": followup,
        "schema": linked_schema,
        "tables": schema_links["tables"],
        "schema_links": schema_links,
            "semantic_links": schema_links.get("semantic_links"),
            "semantic_context": render_semantic_context(schema_links.get("semantic_links") or {}),
        "schema_link_history": history,
        "analysis_depth": state.get("analysis_depth", 0) + 1,
        "retry_count": 0,
        "feedback": None,
        "review_issues": [],
        "sql_query": "",
        "query_result": None,
        "columns": None,
        "monthly_yoy_source_rows": None,
        "result_validation": None,
        "current_observation": None,
    }


def abandon_followup(state: AgentState) -> Dict[str, Any]:
    """后续查询重试耗尽时，保留既有证据并降级完成分析。"""
    trace = list(state.get("analysis_trace") or [])
    trace.append({
        "round": state.get("analysis_depth", 0) + 1,
        "source_question": active_question(state),
        "needs_followup": False,
        "followup_question": "",
        "rationale": f"后续查询多次失败，已用先前证据降级总结：{state.get('feedback')}",
        "analysis_type": "query_failure_fallback",
        "expected_insight": "",
    })
    steps = [dict(step) for step in state.get("plan_steps") or []]
    for step in steps:
        if step.get("question") == active_question(state) and step.get("status") == "pending":
            step["status"] = "failed"
            break
    return {
        "plan_steps": steps,
        "followup_question": None,
        "analysis_plan": {
            "needs_followup": False,
            "rationale": "后续查询失败，使用已有证据总结",
            "analysis_type": "query_failure_fallback",
        },
        "analysis_trace": trace,
        "feedback": None,
    }


def attribute(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """L3: extract only evidence-backed drivers before the final summary."""
    evidence = state.get("analysis_evidence") or []
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.ATTRIBUTION_SYSTEM),
        HumanMessage(content=(
            f"原问题：{state['question']}；已执行证据：{format_evidence(evidence)}"
        )),
    ])
    raw = _parse_json_object(resp.content if isinstance(resp.content, str) else str(resp.content))
    if not isinstance(raw, dict) or not isinstance(raw.get("evidence"), list):
        raw = {"driver": "证据不足", "contribution": "", "evidence": [],
               "limitations": ["归因阶段未返回有效结构化结果"]}
    return {"attribution": raw}

def analyze(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """基于完整 SQL 证据链做归因总结。"""
    evidence = list(state.get("analysis_evidence") or [])
    if not evidence and state.get("query_result") is not None:
        evidence.append(snapshot_evidence(
            question=active_question(state),
            sql=state.get("sql_query", ""),
            rows=state.get("query_result"),
            columns=state.get("columns"),
            depth=state.get("analysis_depth", 0),
        ))
    if state.get("monthly_yoy_source_rows") is not None:
        return {"analysis": summarize_monthly_gmv_yoy(state["query_result"]),
                "analysis_evidence": evidence}
    prompt = prompts.ANALYZE_TEMPLATE.format(
        question=state["question"],
        initial_plan=json.dumps(
            {**(state.get("initial_plan") or {}), "steps": state.get("plan_steps") or []},
            ensure_ascii=False,
        ),
        analysis_trace=json.dumps(state.get("analysis_trace") or [], ensure_ascii=False),
        evidence=format_evidence(evidence, row_limit=50) + "\n归因校验：" + json.dumps(state.get("attribution") or {}, ensure_ascii=False) + "\nPython统计结果：" + json.dumps(state.get("python_insights") or {}, ensure_ascii=False),
    )
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.ANALYZE_SYSTEM),
        HumanMessage(content=prompt),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    return {"analysis": text, "analysis_evidence": evidence}


def python_analysis(state: AgentState) -> Dict[str, Any]:
    """Run one whitelisted, deterministic Python task on validated SQL rows."""
    task = (state.get("workflow_plan") or {}).get("python_task", "none")
    rows = state.get("query_result") or []
    if task == "numeric_profile":
        numeric = pd.DataFrame(rows).select_dtypes(include="number")
        result = {"status": "ok", "task": task,
                  "summary": numeric.describe().round(4).to_dict() if not numeric.empty else {}}
    else:
        result = run_python_task(task, rows)
    if result.get("status") == "ok" and (state.get("workflow_plan") or {}).get("stat_bindings"):
        result = {**result, "variable_bindings": state["workflow_plan"]["stat_bindings"]}
    updates = {"python_insights": result}
    if result.get("retryable"):
        updates["feedback"] = f"Python 统计工具拒绝当前 SQL 的数据粒度：{result['reason']}。请按下游工具契约重写 SQL。"
    return updates


def answer_simple(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """Answer a single query directly, without an analysis-planning loop."""
    rows = state.get("query_result") or []
    if not rows:
        answer = "查询没有返回数据；请检查时间范围和筛选条件。"
    else:
        llm = _get_llm(settings=llm_settings)
        resp = llm.invoke([
            SystemMessage(content="根据 SQL 查询结果简洁回答用户。只能引用结果中的数值，不得编造原因。"),
            HumanMessage(content=f"问题：{state['question']}；结果：{_format_rows(rows)}"),
        ])
        answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    return {"analysis": answer, "answer": answer}

def decide_chart(state: AgentState, *, llm_settings: RuntimeLLMSettings | None = None) -> Dict[str, Any]:
    """节点 9：可视化决策。"""
    rows = state.get("query_result") or []
    columns = state.get("columns") or []
    if (not rows or not columns) and state.get("analysis_evidence"):
        last_evidence = state["analysis_evidence"][-1]
        rows = last_evidence.get("rows") or []
        columns = last_evidence.get("columns") or []
    if not rows or not columns:
        return {"chart": {"should_chart": False}}

    df = pd.DataFrame(rows, columns=columns)
    sample = df.head(30).to_string(index=False)
    prompt = prompts.CHART_TEMPLATE.format(
        question=state["question"],
        columns=", ".join(columns),
        sample=sample,
    )
    llm = _get_llm(settings=llm_settings)
    resp = llm.invoke([
        SystemMessage(content=prompts.CHART_SYSTEM),
        HumanMessage(content=prompt),
    ])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    return {"chart": parse_chart_spec(text, df)}


def finalize(state: AgentState) -> Dict[str, Any]:
    """节点 10：汇总最终回答。"""
    return {"answer": state.get("analysis", "")}


def finalize_error(state: AgentState) -> Dict[str, Any]:
    """重试耗尽后的兜底回答。"""
    reason = state.get("feedback") or "SQL 动作预算已用尽"
    return {"answer": f"抱歉，无法完成查询：{reason}"}


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------

def action_budget(state: AgentState) -> int:
    """优先使用 Policy 状态中的预算，兼容直接调用节点的旧状态。"""
    budget = state.get("max_tool_calls")
    if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
        return budget
    return state["workflow_plan"]["max_tool_calls"]


def route_after_planner(state: AgentState) -> str:
    return "ask_clarification" if state.get("clarification") else state["workflow_plan"]["next_action"]


def route_after_tool_check(state: AgentState) -> str:
    return (state["workflow_plan"]["sql_action"] if (state.get("tool_check") or {}).get("ok")
            else "answer_python_unavailable")

def route_after_schema(state: AgentState) -> str:
    plan = state["workflow_plan"]
    return "lookup_metric" if plan["needs_metric_lookup"] else route_after_lookup(state)


def route_after_lookup(state: AgentState) -> str:
    return "create_analysis_plan" if state["workflow_plan"]["needs_drilldown"] else "generate_sql"


def route_after_generate(state: AgentState) -> str:
    if state.get("tool_calls_used", 0) >= action_budget(state):
        return "finalize_error"
    return "assess_sql_risk"


def route_after_risk(state: AgentState) -> str:
    report = state.get("sql_risk") or {}
    return "review_sql" if report.get("requires_llm_review") else "execute_sql"

def route_after_review(state: AgentState) -> str:
    return "repair_sql" if state.get("feedback") else "execute_sql"


def route_after_execute(state: AgentState) -> str:
    if state.get("feedback"):
        return "repair_sql"
    plan = state["workflow_plan"]
    risk = state.get("sql_risk") or {}
    if risk.get("strong_validation"):
        return "check_results_strict"
    if plan["complexity"] >= 2 or risk.get("requires_llm_review") or (state.get("analysis_spec") or {}).get("ranking"):
        return "check_results"
    return route_after_check(state)


def route_after_check(state: AgentState) -> str:
    if state.get("feedback"):
        return "repair_sql"
    plan = state["workflow_plan"]
    if plan["needs_drilldown"]:
        return "observe_result"
    if plan.get("follow_up_action") == "python_analysis":
        return "python_analysis"
    return "answer_simple" if plan["complexity"] == 1 else route_after_optional(state)


def summary_action(state: AgentState) -> str:
    return ("python_analysis" if state["workflow_plan"].get("follow_up_action") == "python_analysis"
            else route_after_optional(state))


def analysis_policy_decision(state: AgentState) -> Tuple[str, str]:
    """综合证据充分度、边际收益、失败历史和预算选择继续或收束。"""
    plan = state.get("analysis_plan") or {}
    if not plan.get("needs_followup"):
        return summary_action(state), str(plan.get("rationale") or "当前证据足以总结")
    remaining = action_budget(state) - state.get("tool_calls_used", 0)
    if remaining < 2:
        return summary_action(state), "剩余预算不足以完成一轮 SQL 生成和执行"
    confidence = float(state.get("confidence") or 0)
    gain = plan.get("information_gain", 5)
    try:
        gain = float(gain)
    except (TypeError, ValueError):
        gain = 5.0
    if confidence >= 0.85 and (gain <= 2 or remaining <= 2):
        return summary_action(state), "证据充分度较高且继续下钻的边际收益有限"
    failures = list(state.get("previous_failures") or [])
    followup = str(plan.get("followup_question") or "")
    related = [item for item in failures if item.get("question") == followup]
    if len(related) >= 2 or (len(failures) >= 2 and remaining <= 3):
        return summary_action(state), "近期失败过多，继续查询的预算风险高"
    return "prepare_followup", "证据仍不充分且预算允许，执行下一轮下钻"


def route_after_analysis_plan(state: AgentState) -> str:
    return analysis_policy_decision(state)[0]


def route_after_repair(state: AgentState) -> str:
    budget = action_budget(state)
    failures = list(state.get("previous_failures") or [])
    latest = failures[-1] if failures else {}
    repeated = sum(
        item.get("question") == latest.get("question")
        and item.get("message") == latest.get("message")
        for item in failures
    ) if latest else 0
    if repeated >= 2:
        return ("abandon_followup" if state.get("analysis_evidence")
                else "finalize_error")
    if state.get("retry_count", 0) < MAX_RETRIES and state.get("tool_calls_used", 0) + 1 < budget:
        return "generate_sql"
    if state.get("analysis_evidence") and state.get("analysis_depth", 0) > 0:
        return "abandon_followup"
    return "finalize_error"


def route_after_optional(state: AgentState) -> str:
    plan = state["workflow_plan"]
    if plan["needs_attribution"]:
        return "attribute"
    return "decide_chart" if plan["needs_visualization"] else "analyze"


def route_after_python(state: AgentState) -> str:
    if state.get("feedback"):
        return "repair_sql"
    result = state.get("python_insights") or {}
    if result.get("status") != "ok":
        return "answer_python_unavailable"
    return route_after_optional(state)


def route_after_attribution(state: AgentState) -> str:
    return "decide_chart" if state["workflow_plan"]["needs_visualization"] else "analyze"

def route_after_chart(state: AgentState) -> str:
    return "finalize" if state["workflow_plan"]["complexity"] == 1 else "analyze"

def route_after_answer(state: AgentState) -> str:
    plan = state["workflow_plan"]
    rows = state.get("query_result") or []
    return "decide_chart" if plan["needs_visualization"] and len(rows) > 1 else "end"


def route_after_analyze(state: AgentState) -> str:
    return "finalize"

# 各工具只返回 Observation；下一步由统一 Policy 读取状态决定。
POLICY_RESOLVERS = {
    "plan_workflow": route_after_planner,
    "check_tool_inputs": route_after_tool_check,
    "retrieve_schema": route_after_schema,
    "lookup_metric": route_after_lookup,
    "create_analysis_plan": lambda state: "generate_sql",
    "generate_sql": route_after_generate,
    "assess_sql_risk": route_after_risk,
    "review_sql": route_after_review,
    "execute_sql": route_after_execute,
    "check_results": route_after_check,
    "check_results_strict": route_after_check,
    "repair_sql": route_after_repair,
    "observe_result": lambda state: "plan_analysis",
    "plan_analysis": route_after_analysis_plan,
    "prepare_followup": lambda state: (
        "abandon_followup" if state.get("feedback") and state.get("analysis_evidence")
        else "finalize_error" if state.get("feedback") else "generate_sql"
    ),
    "abandon_followup": route_after_optional,
    "python_analysis": route_after_python,
    "attribute": route_after_attribution,
    "answer_simple": route_after_answer,
    "analyze": route_after_analyze,
    "decide_chart": route_after_chart,
    "direct_answer": lambda state: "end",
    "answer_python_unavailable": lambda state: "end",
    "ask_clarification": lambda state: "end",
    "finalize": lambda state: "end",
    "finalize_error": lambda state: "end",
}


def policy(state: AgentState) -> Dict[str, Any]:
    """每步重新评估证据、失败和预算，写入真正控制图的 next_action。"""
    last_action = state.get("last_action", "")
    assessment = evidence_sufficiency(state)
    decision_state = {**state, "confidence": assessment["score"]}
    reason = ""
    if last_action == "plan_analysis":
        action, reason = analysis_policy_decision(decision_state)
    else:
        resolver = POLICY_RESOLVERS.get(last_action)
        action = resolver(decision_state) if resolver is not None else "finalize_error"
    if action not in POLICY_RESOLVERS and action != "end":
        action, reason = "finalize_error", "未知动作被安全拦截"
    remaining = max(0, action_budget(decision_state) - state.get("tool_calls_used", 0)) if state.get("workflow_plan") else 0
    trace = list(state.get("policy_trace") or [])
    trace.append({
        "after": last_action,
        "next_action": action,
        "tool_calls_used": state.get("tool_calls_used", 0),
        "remaining_calls": remaining,
        "confidence": assessment["score"],
        "evidence_rounds": assessment["evidence_rounds"],
        "failure_count": assessment["failure_count"],
        "reason": reason,
    })
    updates: Dict[str, Any] = {
        "next_action": action,
        "policy_trace": trace,
        "confidence": assessment["score"],
        "confidence_detail": assessment,
    }
    plan = state.get("analysis_plan") or {}
    if last_action == "plan_analysis" and plan.get("needs_followup") and action != "prepare_followup":
        stopped = {
            **plan,
            "proposed_followup": plan.get("followup_question"),
            "needs_followup": False,
            "followup_question": "",
            "analysis_type": "policy_stop",
            "rationale": reason,
        }
        analysis_trace = list(state.get("analysis_trace") or [])
        if analysis_trace:
            analysis_trace[-1] = {**analysis_trace[-1], **stopped}
        updates.update({
            "analysis_plan": stopped,
            "analysis_trace": analysis_trace,
            "followup_question": None,
        })
    return updates


def route_next_action(state: AgentState) -> str:
    return state.get("next_action") or "finalize_error"


TOOL_ACTIONS = {
    "check_tool_inputs", "retrieve_schema", "lookup_metric", "generate_sql",
    "assess_sql_risk", "review_sql", "execute_sql", "check_results",
    "check_results_strict", "python_analysis", "decide_chart",
}


def tracked_action(name: str, handler):
    """记录实际执行动作；工具结果只保存简短审计信息。"""
    def invoke(state: AgentState) -> Dict[str, Any]:
        update = handler(state) or {}
        attempts = [*(state.get("attempted_actions") or []), name]
        event = {
            "action": name,
            "analysis_depth": state.get("analysis_depth", 0),
            "tool_calls_used": update.get("tool_calls_used", state.get("tool_calls_used", 0)),
            "feedback": update.get("feedback"),
        }
        history = [*(state.get("tool_history") or [])]
        if name in TOOL_ACTIONS:
            history.append(event)
        if update.get("feedback") and name in TOOL_ACTIONS | {"prepare_followup"}:
            failure = {
                "action": name,
                "question": active_question(state),
                "message": str(update["feedback"]),
                "analysis_depth": state.get("analysis_depth", 0),
            }
            if name == "review_sql":
                failure["sql"] = state.get("sql_query", "")
                failure["retry"] = state.get("retry_count", 0)
            result_failures = [*(state.get("previous_failures") or []), failure]
        else:
            result_failures = list(state.get("previous_failures") or [])
        result = {
            **update,
            "last_action": name,
            "attempted_actions": attempts,
            "tool_history": history,
            "previous_failures": result_failures,
        }
        if name in {"generate_sql", "execute_sql"}:
            sql_event = {
                "action": name,
                "question": active_question(state),
                "sql": update.get("sql_query", state.get("sql_query", "")),
                "analysis_depth": state.get("analysis_depth", 0),
                "retry": state.get("retry_count", 0),
                "feedback": update.get("feedback"),
            }
            if name == "generate_sql" and update.get("analysis_spec") is not None:
                sql_event["analysis_spec"] = update["analysis_spec"]
            if name == "execute_sql":
                rows = update.get("query_result")
                sql_event["row_count"] = len(rows) if rows is not None else None
                if update.get("monthly_yoy_source_rows") is not None:
                    sql_event["source_row_count"] = update["monthly_yoy_source_rows"]
            result["sql_history"] = [*(state.get("sql_history") or []), sql_event]
        return result
    return invoke

PERSONAL_LLM_ACTIONS = {
    "plan_workflow", "direct_answer", "create_analysis_plan", "generate_sql",
    "review_sql", "check_results", "check_results_strict", "plan_analysis",
    "attribute", "analyze", "answer_simple", "decide_chart",
}


def build_graph(llm_settings: RuntimeLLMSettings | None = None):
    g = StateGraph(AgentState)
    handlers = {
        "plan_workflow": plan_workflow,
        "check_tool_inputs": check_tool_inputs,
        "answer_python_unavailable": answer_python_unavailable,
        "ask_clarification": ask_clarification,
        "direct_answer": direct_answer,
        "retrieve_schema": retrieve_schema,
        "lookup_metric": lookup_metric,
        "create_analysis_plan": create_analysis_plan,
        "generate_sql": generate_sql,
        "assess_sql_risk": assess_sql_risk,
        "review_sql": review_sql,
        "execute_sql": execute_sql,
        "check_results": check_results,
        "check_results_strict": check_results_strict,
        "repair_sql": repair_sql,
        "observe_result": observe_result,
        "plan_analysis": plan_analysis,
        "prepare_followup": prepare_followup,
        "attribute": attribute,
        "abandon_followup": abandon_followup,
        "python_analysis": python_analysis,
        "answer_simple": answer_simple,
        "analyze": analyze,
        "decide_chart": decide_chart,
        "finalize": finalize,
        "finalize_error": finalize_error,
    }
    for name, handler in handlers.items():
        if llm_settings is not None and name in PERSONAL_LLM_ACTIONS:
            handler = partial(handler, llm_settings=llm_settings)
        g.add_node(name, tracked_action(name, handler))
    g.add_node("policy", policy)
    g.add_edge(START, "plan_workflow")
    for name in handlers:
        g.add_edge(name, "policy")
    g.add_conditional_edges(
        "policy", route_next_action,
        {**{name: name for name in handlers}, "end": END},
    )
    return g.compile()


_graph = None


def run_agent(
    question: str,
    on_progress: Callable[[str, AgentState], None] | None = None,
    *,
    llm_settings: RuntimeLLMSettings | None = None,
    conversation: ConversationInput | None = None,
) -> Tuple[AgentState, List[str]]:
    """执行工作流；可选回调在每个节点更新后收到状态快照。"""
    global _graph
    if llm_settings is None:
        if _graph is None:
            _graph = build_graph()
        active_graph = _graph
    else:
        # Each personal graph captures only its owner's immutable credentials;
        # never cache it globally or place credentials in AgentState.
        active_graph = build_graph(llm_settings)

    initial = default_state(question)
    if conversation is not None:
        initial["conversation"] = conversation
    state = dict(initial)
    steps: List[str] = []
    for chunk in active_graph.stream(
        initial,
        stream_mode="updates",
        config={"recursion_limit": 60 + (MAX_ANALYSIS_DEPTH + 1) * (MAX_RETRIES + 12) * 2},
    ):
        for node, update in chunk.items():
            steps.append(node)
            if update:
                state.update(update)
            if on_progress is not None:
                on_progress(node, dict(state))
    return state, steps
