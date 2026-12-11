"""Agent 状态定义。

LangGraph 各节点通过读写这个共享状态对象来协作。
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict

from .analysis_spec import AnalysisSpec
from .conversation import AnalysisReference, ConversationInput


NextAction = Literal[
    "plan_workflow",
    "check_tool_inputs", "direct_answer", "retrieve_schema", "lookup_metric",
    "create_analysis_plan", "generate_sql", "assess_sql_risk", "review_sql",
    "execute_sql", "check_results", "check_results_strict", "repair_sql",
    "observe_result", "plan_analysis", "prepare_followup", "attribute", "abandon_followup",
    "python_analysis", "answer_simple", "analyze", "decide_chart",
    "answer_python_unavailable", "ask_clarification", "finalize", "finalize_error", "end",
]


class AgentState(TypedDict, total=False):
    # 输入
    question: str
    user_question: str
    conversation: ConversationInput
    inherited_from: AnalysisReference | None
    metric_choices: Dict[str, str]
    clarification: Optional[Dict[str, Any]]

    # 意图识别
    intent: str  # "database" | "other"
    workflow_plan: Optional[Dict[str, Any]]
    task_type: str
    complexity: int
    max_tool_calls: int
    next_action: NextAction
    last_action: str
    attempted_actions: List[str]
    tool_history: List[Dict[str, Any]]
    sql_history: List[Dict[str, Any]]
    policy_trace: List[Dict[str, Any]]
    previous_failures: List[Dict[str, Any]]
    confidence: float  # 证据充分度启发式分数，不是统计置信概率
    confidence_detail: Dict[str, Any]
    tool_check: Optional[Dict[str, Any]]
    tool_calls_used: int

    # schema 检索
    schema: str
    tables: List[str]
    schema_links: Optional[Dict[str, Any]]
    semantic_links: Optional[Dict[str, Any]]
    semantic_context: str
    schema_link_history: List[Dict[str, Any]]
    # 查询前分析计划及各步骤执行状态
    initial_plan: Optional[Dict[str, Any]]
    plan_steps: List[Dict[str, Any]]
    analysis_spec: AnalysisSpec | None

    # SQL 生成 / 审查 / 执行
    sql_query: str
    sql_risk: Optional[Dict[str, Any]]
    sql_risk_history: List[Dict[str, Any]]
    # 修复反馈：语义审查问题 / 执行错误 / 结果异常，统一作为「回炉重造」的信号
    feedback: Optional[str]
    # 审查/质检发现的问题清单（供展示）
    review_issues: Optional[List[str]]
    query_result: Optional[List[Dict[str, Any]]]
    columns: Optional[List[str]]
    monthly_yoy_source_rows: Optional[int]
    # 当前结果的结构化合理性检查报告，以及每次回溯的审计历史
    result_validation: Optional[Dict[str, Any]]
    validation_history: List[Dict[str, Any]]
    retry_count: int

    # 自主分析循环：当前追问、深挖轮数、规划决策和多轮证据链
    followup_question: Optional[str]
    analysis_depth: int
    analysis_plan: Optional[Dict[str, Any]]
    analysis_trace: List[Dict[str, Any]]
    analysis_evidence: List[Dict[str, Any]]
    current_observation: Optional[Dict[str, Any]]

    # 分析 / 可视化 / 回答
    python_insights: Optional[Dict[str, Any]]
    attribution: Optional[Dict[str, Any]]
    analysis: str
    chart: Optional[Dict[str, Any]]
    answer: str


def default_state(question: str = "") -> AgentState:
    """返回一个带默认值的初始状态。"""
    return AgentState(
        question=question,
        intent="",
        workflow_plan=None,
        task_type="",
        complexity=0,
        max_tool_calls=0,
        next_action="plan_workflow",
        last_action="",
        attempted_actions=[],
        tool_history=[],
        sql_history=[],
        policy_trace=[],
        previous_failures=[],
        confidence=0.0,
        confidence_detail={},
        tool_check=None,
        tool_calls_used=0,
        schema="",
        tables=[],
        schema_links=None,
        semantic_links=None,
        semantic_context="",
        schema_link_history=[],
        initial_plan=None,
        plan_steps=[],
        analysis_spec=None,
        sql_query="",
        sql_risk=None,
        sql_risk_history=[],
        feedback=None,
        review_issues=None,
        query_result=None,
        columns=None,
        result_validation=None,
        validation_history=[],
        retry_count=0,
        followup_question=None,
        analysis_depth=0,
        analysis_plan=None,
        analysis_trace=[],
        analysis_evidence=[],
        current_observation=None,
        python_insights=None,
        attribution=None,
        analysis="",
        chart=None,
        answer="",
    )
