"""Bounded context for continuing a completed analysis in one chat session."""
from __future__ import annotations

from typing import Any, Mapping, Sequence, TypedDict


class AnalysisReference(TypedDict):
    message_number: int
    question: str
    sql: str
    answer: str
    metric_choices: dict[str, str]


class ConversationInput(TypedDict, total=False):
    previous: AnalysisReference | None
    resume: bool
    user_question: str
    metric_choices: dict[str, str]


def last_successful_analysis(messages: Sequence[Mapping[str, Any]]) -> AnalysisReference | None:
    """Keep the primary successful SQL and a short answer, without copying result rows."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        result = message.get("result") or {}
        steps = message.get("steps") or []
        if (result.get("intent") != "database" or not result.get("answer") or not result.get("question")
                or result.get("clarification")
                or "finalize_error" in steps or "answer_python_unavailable" in steps):
            continue
        evidence = result.get("analysis_evidence") or []
        primary_sql = evidence[0].get("sql") if evidence else result.get("sql_query")
        if not primary_sql or (not evidence and result.get("query_result") is None):
            continue
        return {
            "message_number": index + 1,
            "question": result["question"],
            "sql": primary_sql[:6000],
            "answer": result["answer"][:1000],
            "metric_choices": dict(result.get("metric_choices") or {}),
        }
    return None
