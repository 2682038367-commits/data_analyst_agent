"""Machine-readable constraints shared by one round of the SQL workflow."""
from __future__ import annotations

import json
import re
from typing import Any, Literal, Mapping, TypedDict

from .monthly_yoy import monthly_gmv_yoy_year


class MetricSpec(TypedDict):
    id: str
    name: str
    formula: str | None
    grain: str
    default_filters: list[str]


class TimeRange(TypedDict):
    start: str
    end_exclusive: str


class RankingSpec(TypedDict):
    limit: int
    scope: Literal["global", "per_group", "unresolved"]
    order: Literal["asc", "desc"] | None


class CalendarSpec(TypedDict):
    year: int
    comparison: Literal["yoy"]
    missing_policy: Literal["keep_month_and_null"]
    zero_baseline: Literal["null_rate"]


class AnalysisSpec(TypedDict):
    question: str
    metrics: list[MetricSpec]
    time_range: TimeRange | None
    group_by: list[str]
    grain: Literal["ranked_rows", "concentration_summary", "calendar_month", "unspecified"]
    ranking: RankingSpec | None
    calendar: CalendarSpec | None


# (name used in the spec and SQL alias, question terms, recognized result aliases)
RANK_GROUPS = (
    ("month", r"月份?|年月|months?\b", {"月", "月份", "年月", "订单月份", "统计月份", "month", "ordermonth", "yearmonth", "monthstart"}),
    ("channel", r"渠道|channels?\b", {"渠道", "订单渠道", "销售渠道", "channel", "orderchannel"}),
    ("category", r"品类|类别|(?:categories|category)\b", {"品类", "类别", "category", "productcategory"}),
    ("city", r"城市|地区|区域|(?:cities|city|regions?)\b", {"城市", "地区", "区域", "city", "region"}),
    ("customer", r"客户|用户|(?:customers?|users?)\b", {"客户", "客户id", "用户", "用户id", "customer", "customerid", "userid"}),
)
GROUP_TERMS = "|".join(terms for _, terms, _ in RANK_GROUPS)
GROUP_TERM = rf"(?:{GROUP_TERMS})(?!数|量|均|率|价|额|占比)"
GROUP_RE = re.compile(
    rf"(?:每(?:个|一)?|各|逐|按|分|\bper\s+|\beach\s+|\bby\s+)\s*(?:自然)?"
    rf"(?P<groups>{GROUP_TERM}(?:\s*(?:、|和|与|及|/|\band\s+)\s*{GROUP_TERM})*)",
    re.I,
)
TOP_N_RE = re.compile(
    r"(?P<marker>前|(?<![a-z0-9_])top[\s-]*|最多)\s*(?P<limit>\d{1,6})(?!\d)\s*(?:名|个|条|项|笔|大)?",
    re.I,
)
CONCENTRATION_RE = re.compile(r"集中度|concentration|(?:金额|GMV|销售额)(?:合计)?\s*占", re.I)
DETAIL_REQUEST_RE = re.compile(r"明细|订单\s*(?:及|和|与|、)\s*(?:订单)?集中度|\b(?:details?|list)\b", re.I)
EXPLICIT_GLOBAL_RE = re.compile(r"(?:全局|整体|全年范围内|所有组|\boverall|\bglobal)\s*(?:的|排名|取|选取)?\s*$", re.I)
UNKNOWN_GROUP_RE = re.compile(r"每组|各组|组内|分组|各\w{1,6}内|\bper\b|\beach\b", re.I)
TOP_N_SHARE_COLUMN_RE = re.compile(r"集中度|占比|concentration|share|top\d+(?:ratio|pct|percent)", re.I)
YEAR_RE = re.compile(r"(?<!\d)(20\d{2})\s*年")
SUBYEAR_RE = re.compile(
    r"\d+\s*(?:个\s*月|月|季度|日)|[上下]半年|第[一二三四1234]季度|\d{4}[-/]\d{1,2}|q[1-4]\b",
    re.I,
)


def _rank_groups(question: str, suffix: str) -> list[str]:
    requested = "、".join(match["groups"] for match in GROUP_RE.finditer(question))
    return [name for name, terms, _ in RANK_GROUPS
            if re.search(terms, requested, re.I)
            # "按月统计，取前 3 个月" ranks the months themselves.
            and not re.match(rf"(?:{terms})", suffix, re.I)]


def _ranking(question: str) -> tuple[RankingSpec | None, list[str], bool]:
    matches = [match for match in TOP_N_RE.finditer(question) if not (
        match["marker"] == "前"
        and re.match(r"\s*(?:月|天|周|年)", question[match.end():])
        and re.search(r"(?:年|最近|过去)\s*$", question[:match.start()])
    )]
    if not matches:
        return None, [], False
    summary = bool(CONCENTRATION_RE.search(question) and not DETAIL_REQUEST_RE.search(question))
    limits = {int(match["limit"]) for match in matches}
    if len(limits) != 1:
        # Independent rankings with different limits need a richer spec.
        return None, [], False

    match = matches[0]
    suffix = question[match.end():].lstrip()
    global_scope = bool(EXPLICIT_GLOBAL_RE.search(question[:match.start()]))
    groups = [] if global_scope else _rank_groups(question, suffix)
    scope: Literal["global", "per_group", "unresolved"] = "global"
    if groups:
        scope = "per_group"
    elif not global_scope and UNKNOWN_GROUP_RE.search(question):
        scope = "unresolved"

    order = None
    if re.search(r"最低|最少|最小|\bbottom\b|\blowest\b", question, re.I):
        order = "asc"
    elif summary or re.search(r"最高|最多|最大|(?<![a-z0-9_])top|\bhighest\b", question, re.I):
        order = "desc"
    return {"limit": max(limits), "scope": scope, "order": order}, groups, summary


def _full_year_range(question: str) -> TimeRange | None:
    years = YEAR_RE.findall(question)
    if (len(years) != 1 or SUBYEAR_RE.search(question)
            or re.search(r"同比|过去|截至|以来|之前|之后|年\s*(?:前|后|起|至|到|[~～-])", question)):
        return None
    year = int(years[0])
    return {"start": f"{year}-01-01", "end_exclusive": f"{year + 1}-01-01"}


def build_analysis_spec(question: str, semantic_links: Mapping[str, Any] | None = None) -> AnalysisSpec:
    metrics: list[MetricSpec] = [
        {"id": metric["id"], "name": metric.get("name") or metric["id"],
         "formula": metric.get("formula"), "grain": metric.get("grain") or "",
         "default_filters": list(metric.get("default_filters") or [])}
        for metric in (semantic_links or {}).get("matched_metrics") or []
    ]
    year = monthly_gmv_yoy_year(question)
    ranking, groups, summary = _ranking(question)
    spec: AnalysisSpec = {
        "question": question, "metrics": metrics, "time_range": _full_year_range(question), "group_by": groups,
        "grain": "concentration_summary" if summary else "ranked_rows" if ranking else "unspecified",
        "ranking": ranking, "calendar": None,
    }
    if year is not None:
        spec.update(
            group_by=["month"], grain="calendar_month",
            time_range={"start": f"{year - 1}-01-01", "end_exclusive": f"{year + 1}-01-01"},
            calendar={"year": year, "comparison": "yoy", "missing_policy": "keep_month_and_null", "zero_baseline": "null_rate"},
        )
        if not metrics:
            spec["metrics"] = [{"id": "gmv", "name": "GMV", "formula": None, "grain": "", "default_filters": []}]
    return spec


def result_group_columns(spec: AnalysisSpec, columns: list[str]) -> list[str] | None:
    """Bind a declared partition to result aliases without inferring its scope."""
    named = {re.sub(r"[\s_-]+", "", column.casefold()): column for column in columns}
    groups = []
    for dimension, _, aliases in RANK_GROUPS:
        if dimension not in spec["group_by"]:
            continue
        column = named.get(dimension) or next((original for key, original in named.items() if key in aliases), None)
        if column is None:
            return None
        if dimension == "month":
            year_column = named.get("year") or named.get("年份")
            if year_column:
                groups.append(year_column)
        groups.append(column)
    return groups


def render_analysis_spec(spec: AnalysisSpec) -> str:
    """Provide the same structured scope to all LLM stages."""
    fields = {key: value for key, value in spec.items() if key != "question" and value}
    if not any(value for key, value in fields.items() if key != "grain"):
        return "无额外结构化约束"
    description = json.dumps(fields, ensure_ascii=False)
    calendar, time_range = spec["calendar"], spec["time_range"]
    if calendar and time_range:
        description += (
            f"\nSQL 仅取 [{time_range['start']}, {time_range['end_exclusive']}) 的月度 GMV，"
            "两期使用相同口径。只输出 month（YYYY-MM）和 gmv，每个有记录的自然月一行。"
            "应用会补齐月份并计算同比，SQL 不提前配对、填零或计算同比。"
        )
    ranking = spec["ranking"]
    if ranking and ranking["scope"] == "per_group":
        description += "\n保留分组列，建议使用 group_by 中的字段名作为输出别名。"
    if ranking and ranking["scope"] == "unresolved":
        description += "\n排名的分组范围或字段尚未绑定，根据当前问题和 schema 核对。"
    if spec["grain"] == "concentration_summary":
        description += "\n输出集中度汇总，建议列名 top_n_share。分母为该组所有合格实体的指标总额。"
    return description
