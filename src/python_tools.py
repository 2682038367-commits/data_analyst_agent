"""Whitelisted statistical tools over SQL result rows; no generated code execution."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

PERMUTATIONS = 999
BOOTSTRAPS = 999
SEED = 42
MIN_GROUP_SIZE = 5
MIN_DAILY_OBSERVATIONS = 10


def _failure(reason: str, *, task: str, retryable: bool = False) -> dict[str, Any]:
    return {"status": "insufficient_data", "task": task, "reason": reason, "retryable": retryable}


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _column(rows: Sequence[Mapping[str, Any]], aliases: Sequence[str]) -> str | None:
    if not rows:
        return None
    names = {str(name).casefold(): str(name) for name in rows[0]}
    return next((names[alias.casefold()] for alias in aliases if alias.casefold() in names), None)


def _permutation_p(observed: float, values: np.ndarray, sizes: list[int], statistic, rng) -> float:
    hits = 0
    for _ in range(PERMUTATIONS):
        shuffled = rng.permutation(values)
        groups = np.split(shuffled, np.cumsum(sizes)[:-1])
        if statistic(groups) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (PERMUTATIONS + 1)


def _anova_f(groups: Sequence[np.ndarray]) -> float:
    values = np.concatenate(groups)
    center = float(values.mean())
    between = sum(len(group) * (float(group.mean()) - center) ** 2 for group in groups)
    within = sum(float(np.square(group - group.mean()).sum()) for group in groups)
    if within == 0:
        return math.inf if between > 0 else 0.0
    return (between / (len(groups) - 1)) / (within / (len(values) - len(groups)))


def _rankdata(values: np.ndarray) -> tuple[np.ndarray, float]:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    tie_total = 0
    position = 0
    while position < len(values):
        end = position + 1
        while end < len(values) and values[order[end]] == values[order[position]]:
            end += 1
        ranks[order[position:end]] = (position + 1 + end) / 2
        tie_size = end - position
        tie_total += tie_size ** 3 - tie_size
        position = end
    n = len(values)
    correction = 1 - tie_total / (n ** 3 - n)
    return ranks, correction


def _kruskal_h(groups: Sequence[np.ndarray], correction: float) -> float:
    n = sum(len(group) for group in groups)
    if correction <= 0:
        return 0.0
    raw = 12 / (n * (n + 1)) * sum(float(group.sum()) ** 2 / len(group) for group in groups)
    return max(0.0, (raw - 3 * (n + 1)) / correction)


def group_significance_test(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Permutation ANOVA/Kruskal plus exploratory stratified bootstrap CI."""
    task = "group_significance_test"
    id_col = _column(rows, ("order_id", "订单ID", "订单号"))
    group_col = _column(rows, ("channel", "渠道"))
    amount_col = _column(rows, ("order_amount", "订单金额", "每单金额"))
    if not all((id_col, group_col, amount_col)):
        return _failure("需要每订单一行的 order_id、channel、order_amount；渠道汇总均值不能用于显著性检验", task=task, retryable=True)
    ids = [row.get(id_col) for row in rows]
    if any(value is None for value in ids) or len(set(ids)) != len(ids):
        return _failure("order_id 必须非空且唯一；当前结果不是可靠的订单级样本", task=task, retryable=True)
    grouped: dict[str, list[float]] = {}
    for row in rows:
        group = row.get(group_col)
        amount = _number(row.get(amount_col))
        if group is None or amount is None or amount < 0:
            return _failure("渠道或订单金额存在空值、非有限数值或负值", task=task)
        grouped.setdefault(str(group), []).append(amount)
    if not 2 <= len(grouped) <= 20:
        return _failure("需要 2～20 个可比较渠道", task=task)
    if any(len(values) < MIN_GROUP_SIZE for values in grouped.values()):
        return _failure(f"每个渠道至少需要 {MIN_GROUP_SIZE} 笔订单", task=task)
    labels = sorted(grouped)
    groups = [np.asarray(grouped[label], dtype=float) for label in labels]
    sizes = [len(group) for group in groups]
    values = np.concatenate(groups)
    rng = np.random.default_rng(SEED)
    f_stat = _anova_f(groups)
    f_p = _permutation_p(f_stat, values, sizes, _anova_f, rng)
    ranks, tie_correction = _rankdata(values)
    rank_groups = np.split(ranks, np.cumsum(sizes)[:-1])
    h_stat = _kruskal_h(rank_groups, tie_correction)
    h_p = _permutation_p(
        h_stat, ranks, sizes, lambda parts: _kruskal_h(parts, tie_correction), rng
    )
    means = {label: float(group.mean()) for label, group in zip(labels, groups)}
    high = max(labels, key=lambda label: means[label])
    low = min(labels, key=lambda label: means[label])
    high_values = groups[labels.index(high)]
    low_values = groups[labels.index(low)]
    differences = [
        float(rng.choice(high_values, len(high_values), replace=True).mean()
              - rng.choice(low_values, len(low_values), replace=True).mean())
        for _ in range(BOOTSTRAPS)
    ]
    ci_low, ci_high = np.quantile(differences, [0.025, 0.975])
    total_variance = float(np.square(values - values.mean()).sum())
    between_variance = sum(len(group) * (float(group.mean()) - float(values.mean())) ** 2 for group in groups)
    return {
        "status": "ok", "task": task, "unit": "completed_order", "n": len(values),
        "groups": {label: {"n": len(grouped[label]), "mean_order_amount": means[label]}
                   for label in labels},
        "anova": {"method": "permutation_one_way_anova", "f_statistic": float(f_stat) if math.isfinite(f_stat) else "infinite",
                  "p_value": f_p, "permutations": PERMUTATIONS},
        "kruskal_wallis": {"method": "permutation_kruskal_wallis",
                           "h_statistic": float(h_stat), "p_value": h_p,
                           "permutations": PERMUTATIONS},
        "effect_size_eta_squared": between_variance / total_variance if total_variance else 0.0,
        "exploratory_bootstrap": {
            "higher_mean_channel": high, "lower_mean_channel": low,
            "mean_difference": means[high] - means[low],
            "ci95": [float(ci_low), float(ci_high)], "resamples": BOOTSTRAPS,
        },
        "significant_at_0_05": f_p < 0.05 and h_p < 0.05,
        "limitations": [
            "置换检验需要订单独立且组间可交换；未控制客户重复购买、异方差、季节性或混杂因素",
            "最高与最低均值渠道为事后选择，bootstrap 区间仅作探索性描述，未做多重比较校正",
        ],
    }


def correlation_regression(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Daily Pearson association, simple regression, and bootstrap slope CI."""
    task = "correlation_regression"
    date_col = _column(rows, ("date", "day", "日期", "统计日期"))
    spend_col = _column(rows, ("ad_spend", "广告投入", "广告花费"))
    revenue_col = _column(rows, ("revenue", "gmv", "销售额", "营收"))
    if not all((date_col, spend_col, revenue_col)):
        return _failure("需要每日 date、ad_spend、revenue 三列的配对数据", task=task, retryable=True)
    if len(rows) < MIN_DAILY_OBSERVATIONS:
        return _failure(f"至少需要 {MIN_DAILY_OBSERVATIONS} 个不同日期的完整观测", task=task)
    dates = [row.get(date_col) for row in rows]
    if any(value is None for value in dates) or len(set(dates)) != len(dates):
        return _failure("date 必须非空且每天唯一，不能把同一天重复计入回归", task=task, retryable=True)
    x_values = [_number(row.get(spend_col)) for row in rows]
    y_values = [_number(row.get(revenue_col)) for row in rows]
    if any(value is None or value < 0 for value in x_values + y_values):
        return _failure("广告投入或销售额存在空值、负值或非有限数值", task=task)
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return _failure("广告投入和销售额都需要至少两个不同数值", task=task)
    centered_x = x - x.mean()
    centered_y = y - y.mean()
    slope = float(np.dot(centered_x, centered_y) / np.dot(centered_x, centered_x))
    intercept = float(y.mean() - slope * x.mean())
    correlation = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(SEED)
    hits = sum(
        abs(float(np.corrcoef(x, rng.permutation(y))[0, 1])) >= abs(correlation) - 1e-12
        for _ in range(PERMUTATIONS)
    )
    slopes = []
    for _ in range(BOOTSTRAPS):
        indices = rng.integers(0, len(x), size=len(x))
        sample_x, sample_y = x[indices], y[indices]
        if np.unique(sample_x).size >= 2:
            dx = sample_x - sample_x.mean()
            dy = sample_y - sample_y.mean()
            slopes.append(float(np.dot(dx, dy) / np.dot(dx, dx)))
    if len(slopes) < BOOTSTRAPS // 2:
        return _failure("bootstrap 重采样中广告投入变化不足，无法稳定估计斜率区间", task=task)
    ci_low, ci_high = np.quantile(slopes, [0.025, 0.975])
    return {
        "status": "ok", "task": task, "unit": "day", "n": len(rows),
        "pearson_r": correlation, "permutation_p_value": (hits + 1) / (PERMUTATIONS + 1),
        "regression": {"slope": float(slope), "intercept": float(intercept),
                       "r_squared": correlation ** 2,
                       "slope_ci95_bootstrap": [float(ci_low), float(ci_high)]},
        "limitations": [
            "相关和简单回归不证明广告投入导致销售额变化",
            "未控制季节性、促销、渠道混杂和时间序列自相关",
        ],
    }


def check_python_prerequisites(task: str, tables: Mapping[str, set[str]]) -> dict[str, Any]:
    """Reject statistical tasks whose required raw inputs do not exist."""
    normalized = {name.casefold(): {column.casefold() for column in columns}
                  for name, columns in tables.items()}
    if task == "group_significance_test":
        direct = any({"order_id", "channel", "order_amount"} <= columns
                     for columns in normalized.values())
        orders = normalized.get("orders", set())
        items = normalized.get("order_items", set())
        joined = {"order_id", "channel", "status"} <= orders and {
            "order_id", "quantity", "unit_price"
        } <= items
        if not (direct or joined):
            return {"ok": False, "reason": "缺少订单级客单价检验所需的订单号、渠道或订单明细金额字段"}
        return {"ok": True}
    if task == "correlation_regression":
        spend_tables = [columns for columns in normalized.values() if "ad_spend" in columns]
        if not spend_tables:
            return {"ok": False, "reason": "数据库没有 ad_spend（广告投入）字段，不能检验广告投入与销售额的关系"}
        if not any({"date", "day", "spend_date"} & columns for columns in spend_tables):
            return {"ok": False, "reason": "广告投入数据缺少日期字段，无法与每日销售额配对"}
        direct_revenue = any("revenue" in columns and {"date", "day"} & columns
                             for columns in normalized.values())
        orders = normalized.get("orders", set())
        items = normalized.get("order_items", set())
        derived_revenue = {"order_id", "order_date", "status"} <= orders and {
            "order_id", "quantity", "unit_price"
        } <= items
        if not (direct_revenue or derived_revenue):
            return {"ok": False, "reason": "缺少可按日期计算或读取的销售额字段"}
        return {"ok": True}
    return {"ok": False, "reason": f"未注册的 Python 统计任务：{task}"}

def run_python_task(task: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if task == "group_significance_test":
        return group_significance_test(rows)
    if task == "correlation_regression":
        return correlation_regression(rows)
    return {"status": "unsupported", "task": task, "reason": "未注册的 Python 统计任务"}
