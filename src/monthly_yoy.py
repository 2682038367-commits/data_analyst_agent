"""Calendar alignment for a single metric's full-year monthly GMV comparison."""
from __future__ import annotations

import math
import re
from numbers import Real
from typing import Any, Mapping, Sequence


MONTHLY_GMV_YOY = re.compile(
    r"(?:请)?(?:帮我)?(?:看|查询|分析|计算|统计|查看)?"
    r"(?P<year>20\d{2})年(?:度|全年)?的?(?:已完成订单的?)?"
    r"(?:各月|每个月|每月|逐月|月度|按月)(?:已完成订单)?的?"
    r"gmv(?:的|及|和)?同比(?:增长率|变化率|增幅|变化|情况)?"
    r"(?:是多少|如何|怎么样)?[?？。！!]*",
    re.IGNORECASE,
)
MONTH_KEY = re.compile(r"(?P<year>\d{4})-(?P<month>0[1-9]|1[0-2])")


def monthly_gmv_yoy_year(question: str) -> int | None:
    """Opt in only for an explicit single-year, single-series GMV request."""
    match = MONTHLY_GMV_YOY.fullmatch(re.sub(r"\s+", "", question))
    return int(match["year"]) if match else None


def monthly_gmv_yoy_columns(year: int) -> list[str]:
    return ["月份", f"{year} 年 GMV", f"{year - 1} 年同期 GMV", "同比变化率（%）", "比较状态"]


def build_monthly_gmv_yoy(
    year: int,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> list[dict[str, Any]]:
    names = {name.casefold(): name for name in columns}
    if len(columns) != 2 or names.keys() != {"month", "gmv"}:
        raise ValueError("SQL 应仅返回 month（YYYY-MM）和 gmv 两列")

    values = {}
    for row in rows:
        key = str(row[names["month"]])
        match = MONTH_KEY.fullmatch(key)
        if not match or int(match["year"]) not in (year - 1, year):
            raise ValueError(f"月份必须是 {year - 1} 或 {year} 年的 YYYY-MM")
        if key in values:
            raise ValueError("每个自然月只能返回一行，请按年份和月份聚合")
        gmv = row[names["gmv"]]
        if gmv is not None and (not isinstance(gmv, Real) or isinstance(gmv, bool) or not math.isfinite(gmv)):
            raise ValueError("gmv 必须为有限数值或 NULL")
        values[key] = gmv

    result = []
    output_columns = monthly_gmv_yoy_columns(year)
    for month in range(1, 13):
        current_month = f"{year}-{month:02d}"
        current = values.get(current_month)
        prior = values.get(f"{year - 1}-{month:02d}")
        rate = None
        if current is None and prior is None:
            status = "两期均无可用记录"
        elif current is None:
            status = "当期无可用记录"
        elif prior is None:
            status = "上年同期无可用记录"
        elif prior == 0:
            status = "上年同期 GMV 为零"
        else:
            rate = round(100 * (current - prior) / prior, 2)
            status = "可比较"
        result.append(dict(zip(output_columns, (current_month, current, prior, rate, status))))
    return result


def summarize_monthly_gmv_yoy(rows: Sequence[Mapping[str, Any]]) -> str:
    comparisons = [(row["月份"], row["同比变化率（%）"]) for row in rows
                   if row["同比变化率（%）"] is not None]
    paragraphs = []
    if comparisons:
        up = sum(rate > 0 for _, rate in comparisons)
        down = sum(rate < 0 for _, rate in comparisons)
        paragraphs.append(f"{len(comparisons)} 个月可比较，其中 {up} 个月增长、{down} 个月下降、"
                          f"{len(comparisons) - up - down} 个月持平。")
        if up:
            month, rate = max(comparisons, key=lambda item: item[1])
            paragraphs.append(f"增幅最大的是 {month}（{rate:+,.2f}%）。")
        if down:
            month, rate = min(comparisons, key=lambda item: item[1])
            paragraphs.append(f"降幅最大的是 {month}（{rate:+,.2f}%）。")
    unavailable = [f"{row['月份']}（{row['比较状态']}）" for row in rows
                   if row["同比变化率（%）"] is None]
    if unavailable:
        paragraphs.append("无法计算同比的月份包括 " + "、".join(unavailable) + "。")
    return "\n\n".join(paragraphs)
