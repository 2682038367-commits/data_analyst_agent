"""Whitelisted statistical tools over SQL result rows; no generated code execution."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

PERMUTATIONS = 999
BOOTSTRAPS = 999
SEED = 42
MIN_GROUP_SIZE = 5
MIN_PAIRED_OBSERVATIONS = 10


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


def _categorical_regression(
    rows: Sequence[Mapping[str, Any]], labels: list[str], group_col: str, value_col: str,
) -> dict[str, Any]:
    """Dummy-coded OLS; HC3 coefficient intervals and omnibus permutation test."""
    n = len(rows)
    baseline = labels[0]
    columns = [np.ones(n)]
    names = ["intercept"]
    for label in labels[1:]:
        columns.append(np.asarray([float(str(row[group_col]) == label) for row in rows]))
        names.append(f"group:{label}")
    group_column_count = len(columns)
    control_names = sorted(str(name) for name in rows[0]
                           if str(name).casefold().startswith(("control_numeric_", "control_category_")))
    if len(control_names) > 3:
        return _failure("最多支持 3 个明确指定的控制变量", task="group_significance_test")
    for name in control_names:
        raw = [row.get(name) for row in rows]
        if name.casefold().startswith("control_numeric_"):
            values = [_number(value) for value in raw]
            if any(value is None for value in values):
                return _failure(f"控制变量 {name} 有空值或非有限数值", task="group_significance_test", retryable=True)
            columns.append(np.asarray(values, dtype=float))
            names.append(name)
        else:
            if any(value is None for value in raw):
                return _failure(f"控制变量 {name} 有空值", task="group_significance_test", retryable=True)
            levels = sorted({str(value) for value in raw})
            if not 2 <= len(levels) <= 10:
                return _failure(f"控制变量 {name} 需有 2～10 个类别", task="group_significance_test")
            for level in levels[1:]:
                columns.append(np.asarray([float(str(value) == level) for value in raw]))
                names.append(f"{name}:{level}")
    x = np.column_stack(columns)
    y = np.asarray([_number(row[value_col]) for row in rows], dtype=float)
    p = x.shape[1]
    if n <= p + 3:
        return _failure("样本量相对回归参数过少，无法稳定估计", task="group_significance_test")
    if np.linalg.matrix_rank(x) != p:
        return _failure("控制变量与分组完全共线，无法区分各自效应", task="group_significance_test")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    xtx_inv = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
    if np.any(leverage >= 1 - 1e-10):
        return _failure("存在完全杠杆观测，HC3 区间不可估计", task="group_significance_test")
    scaled = x * (residual / (1 - leverage))[:, None]
    hc3 = xtx_inv @ (scaled.T @ scaled) @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(hc3), 0))
    effect_rows = {}
    for index, label in enumerate(labels[1:], start=1):
        z = abs(float(beta[index] / se[index])) if se[index] > 0 else (
            math.inf if beta[index] else 0.0
        )
        effect_rows[label] = {
            "difference_vs_baseline": float(beta[index]),
            "hc3_se": float(se[index]),
            "ci95_normal_approx": [float(beta[index] - 1.96 * se[index]),
                                   float(beta[index] + 1.96 * se[index])],
            "p_value_normal_approx": math.erfc(z / math.sqrt(2)),
        }
    reduced = x[:, [0, *range(group_column_count, p)]]
    reduced_beta = np.linalg.lstsq(reduced, y, rcond=None)[0]
    reduced_fit = reduced @ reduced_beta
    reduced_residual = y - reduced_fit
    rss_full = float(np.dot(residual, residual))
    rss_reduced = float(np.dot(reduced_residual, reduced_residual))
    group_df = len(labels) - 1
    denominator_df = n - p

    def partial_f(response: np.ndarray) -> float:
        full_error = response - x @ np.linalg.lstsq(x, response, rcond=None)[0]
        reduced_error = response - reduced @ np.linalg.lstsq(reduced, response, rcond=None)[0]
        full_rss = float(np.dot(full_error, full_error))
        reduced_rss = float(np.dot(reduced_error, reduced_error))
        if full_rss < 1e-12:
            return math.inf if reduced_rss > 1e-12 else 0.0
        return max(0.0, ((reduced_rss - full_rss) / group_df) / (full_rss / denominator_df))

    observed_f = partial_f(y)
    rng = np.random.default_rng(SEED)
    hits = sum(partial_f(reduced_fit + rng.permutation(reduced_residual)) >= observed_f - 1e-12
               for _ in range(PERMUTATIONS))
    total_sum_squares = float(np.square(y - y.mean()).sum())
    return {
        "method": "dummy_coded_ols_hc3",
        "baseline_group": baseline,
        "adjusted_for": control_names,
        "group_effects": effect_rows,
        "omnibus_group_test": {
            "method": "freedman_lane_permutation_partial_f",
            "f_statistic": float(observed_f) if math.isfinite(observed_f) else "infinite",
            "degrees_of_freedom": [group_df, denominator_df],
            "p_value": (hits + 1) / (PERMUTATIONS + 1),
            "permutations": PERMUTATIONS,
            "partial_r_squared": max(0.0, min(1.0, (rss_reduced - rss_full) / rss_reduced))
            if rss_reduced else 0.0,
        },
        "r_squared": max(0.0, min(1.0, 1 - rss_full / total_sum_squares))
        if total_sum_squares else 0.0,
        "limitations": [
            "HC3 系数 p 值与 95% 区间采用大样本正态近似；多组比较未校正多重检验",
            "置换部分 F 检验依赖独立且可交换的残差；观测性数据不能证明因果",
            "同一用户等实体反复出现时，需聚类稳健误差或层级模型；当前仅支持独立观测",
        ],
    }


def group_significance_test(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Permutation ANOVA/Kruskal plus exploratory stratified bootstrap CI."""
    task = "group_significance_test"
    id_col = _column(rows, ("observation_id",))
    group_col = _column(rows, ("group",))
    amount_col = _column(rows, ("value",))
    if not all((id_col, group_col, amount_col)):
        return _failure("需要每个独立观测一行的 observation_id、group、value；分组汇总值不能用于显著性检验", task=task, retryable=True)
    ids = [row.get(id_col) for row in rows]
    if any(value is None for value in ids) or len(set(ids)) != len(ids):
        return _failure("observation_id 必须非空且唯一；当前结果不是可靠的观测级样本", task=task, retryable=True)
    grouped: dict[str, list[float]] = {}
    for row in rows:
        group = row.get(group_col)
        amount = _number(row.get(amount_col))
        if group is None or amount is None:
            return _failure("分组或数值存在空值、非有限数值", task=task)
        grouped.setdefault(str(group), []).append(amount)
    if not 2 <= len(grouped) <= 20:
        return _failure("需要 2～20 个可比较分组", task=task)
    if all(len(values) == 1 for values in grouped.values()):
        return _failure("每组只有一行，疑似 SQL 按组汇总；请返回每个独立观测一行的样本", task=task, retryable=True)
    if any(len(values) < MIN_GROUP_SIZE for values in grouped.values()):
        return _failure(f"每个分组至少需要 {MIN_GROUP_SIZE} 个独立观测", task=task)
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
    regression = _categorical_regression(rows, labels, group_col, amount_col)
    if regression.get("status") == "insufficient_data":
        return regression
    return {
        "status": "ok", "task": task, "unit": "observation", "n": len(values),
        "groups": {label: {"n": len(grouped[label]), "mean_value": means[label]}
                   for label in labels},
        "anova": {"method": "permutation_one_way_anova", "f_statistic": float(f_stat) if math.isfinite(f_stat) else "infinite",
                  "p_value": f_p, "permutations": PERMUTATIONS},
        "kruskal_wallis": {"method": "permutation_kruskal_wallis",
                           "h_statistic": float(h_stat), "p_value": h_p,
                           "permutations": PERMUTATIONS},
        "effect_size_eta_squared": between_variance / total_variance if total_variance else 0.0,
        "regression": regression,
        "exploratory_bootstrap": {
            "higher_mean_group": high, "lower_mean_group": low,
            "mean_difference": means[high] - means[low],
            "ci95": [float(ci_low), float(ci_high)], "resamples": BOOTSTRAPS,
        },
        "unadjusted_significant_at_0_05": f_p < 0.05 and h_p < 0.05,
        "adjusted_significant_at_0_05": regression["omnibus_group_test"]["p_value"] < 0.05,
        "significant_at_0_05": (regression["omnibus_group_test"]["p_value"] < 0.05
                                if regression["adjusted_for"] else f_p < 0.05 and h_p < 0.05),
        "limitations": [
            "置换组间检验需要观测独立且组间可交换；未调整重复观测、异方差或混杂因素",
            "最高与最低均值分组为事后选择，bootstrap 区间仅作探索性描述，未做多重比较校正",
            "组间 ANOVA/Kruskal 是未调整检验；有控制变量时以回归的调整后组别检验为准",
        ],
    }


def correlation_regression(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pearson association, simple regression, and bootstrap slope CI."""
    task = "correlation_regression"
    date_col = _column(rows, ("observation_id",))
    spend_col = _column(rows, ("x",))
    revenue_col = _column(rows, ("y",))
    if not all((date_col, spend_col, revenue_col)):
        return _failure("需要每个独立观测一行的 observation_id、x、y 配对数据", task=task, retryable=True)
    if len(rows) < MIN_PAIRED_OBSERVATIONS:
        return _failure(f"至少需要 {MIN_PAIRED_OBSERVATIONS} 个完整配对观测", task=task)
    dates = [row.get(date_col) for row in rows]
    if any(value is None for value in dates) or len(set(dates)) != len(dates):
        return _failure("observation_id 必须非空且唯一，不能重复计入回归", task=task, retryable=True)
    x_values = [_number(row.get(spend_col)) for row in rows]
    y_values = [_number(row.get(revenue_col)) for row in rows]
    if any(value is None for value in x_values + y_values):
        return _failure("x 或 y 存在空值或非有限数值", task=task)
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return _failure("x 和 y 都需要至少两个不同数值", task=task)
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
        return _failure("bootstrap 重采样中 x 变化不足，无法稳定估计斜率区间", task=task)
    ci_low, ci_high = np.quantile(slopes, [0.025, 0.975])
    return {
        "status": "ok", "task": task, "unit": "observation", "n": len(rows),
        "pearson_r": correlation, "permutation_p_value": (hits + 1) / (PERMUTATIONS + 1),
        "regression": {"slope": float(slope), "intercept": float(intercept),
                       "r_squared": correlation ** 2,
                       "slope_ci95_bootstrap": [float(ci_low), float(ci_high)]},
        "limitations": [
            "相关和简单回归不证明 x 导致 y 变化",
            "未控制混杂因素；若是时间序列数据，还需检查趋势、季节性和自相关",
        ],
    }


def chi_square_independence_test(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pearson chi-square statistic with permutation or exact 2x2 inference."""
    task = "chi_square_independence_test"
    id_col = _column(rows, ("observation_id",))
    x_col = _column(rows, ("x_category",))
    y_col = _column(rows, ("y_category",))
    if not all((id_col, x_col, y_col)):
        return _failure("需要每个独立观测一行的 observation_id、x_category、y_category；不能只返回已汇总的列联表", task=task, retryable=True)
    ids = [row.get(id_col) for row in rows]
    if any(value is None for value in ids) or len(set(ids)) != len(ids):
        return _failure("observation_id 必须非空且唯一", task=task, retryable=True)
    if len(rows) < 10:
        return _failure("卡方独立性检验至少需要 10 个独立观测", task=task)
    x_values = [row.get(x_col) for row in rows]
    y_values = [row.get(y_col) for row in rows]
    if any(value is None for value in x_values + y_values):
        return _failure("分类变量存在空值", task=task)
    x_labels = sorted({str(value) for value in x_values})
    y_labels = sorted({str(value) for value in y_values})
    if not 2 <= len(x_labels) <= 20 or not 2 <= len(y_labels) <= 20:
        return _failure("两个分类变量都需要 2～20 个类别", task=task)
    x_index = {value: index for index, value in enumerate(x_labels)}
    y_index = {value: index for index, value in enumerate(y_labels)}
    observed = np.zeros((len(x_labels), len(y_labels)), dtype=int)
    for x_value, y_value in zip(x_values, y_values):
        observed[x_index[str(x_value)], y_index[str(y_value)]] += 1
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(rows)
    statistic = float((np.square(observed - expected) / expected).sum())
    sparse = bool(np.any(expected < 5))
    if observed.shape == (2, 2) and sparse:
        # Conditional two-sided Fisher p: all tables with probability <= observed.
        from math import comb
        row_total = int(observed[0].sum())
        col_total = int(observed[:, 0].sum())
        n = len(rows)
        low = max(0, row_total + col_total - n)
        high = min(row_total, col_total)
        denominator = comb(n, row_total)
        probability = lambda a: comb(col_total, a) * comb(n - col_total, row_total - a) / denominator
        observed_probability = probability(int(observed[0, 0]))
        p_value = min(1.0, sum(probability(a) for a in range(low, high + 1)
                               if probability(a) <= observed_probability + 1e-12))
        p_method = "fisher_exact_two_sided"
    else:
        rng = np.random.default_rng(SEED)
        x_codes = np.asarray([x_index[str(value)] for value in x_values])
        y_codes = np.asarray([y_index[str(value)] for value in y_values])
        hits = 0
        for _ in range(PERMUTATIONS):
            permuted = np.zeros_like(observed)
            np.add.at(permuted, (x_codes, rng.permutation(y_codes)), 1)
            simulated = float((np.square(permuted - expected) / expected).sum())
            hits += simulated >= statistic - 1e-12
        p_value = (hits + 1) / (PERMUTATIONS + 1)
        p_method = "permutation_chi_square"
    return {
        "status": "ok", "task": task, "unit": "observation", "n": len(rows),
        "x_categories": x_labels, "y_categories": y_labels,
        "observed": observed.tolist(), "expected_min": float(expected.min()),
        "chi_square_statistic": statistic,
        "degrees_of_freedom": (len(x_labels) - 1) * (len(y_labels) - 1),
        "p_value": p_value, "p_method": p_method,
        "cramers_v": math.sqrt(statistic / (len(rows) * min(len(x_labels) - 1, len(y_labels) - 1))),
        "significant_at_0_05": p_value < 0.05,
        "limitations": ["检验关联而非因果；要求各行是独立观测", "稀疏 2×2 表使用 Fisher 精确检验；其余表使用置换卡方 p 值"],
    }


def check_python_prerequisites(task: str, bindings: Mapping[str, Any]) -> dict[str, Any]:
    """Validate role bindings, never business-specific source field names."""
    roles = ({"group", "value"} if task == "group_significance_test" else
             {"x", "y"} if task == "correlation_regression" else
             {"x_category", "y_category"} if task == "chi_square_independence_test" else None)
    if roles is None:
        return {"ok": False, "reason": f"未注册的 Python 统计任务：{task}"}
    if not all(isinstance(bindings.get(role), Mapping) and bindings[role].get("source")
               for role in roles):
        return {"ok": False, "reason": "缺少已核实的统计变量绑定"}
    return {"ok": True}


def validate_sample_contract(task: str, rows: Sequence[Mapping[str, Any]],
                             bindings: Mapping[str, Any] | None = None) -> str | None:
    """Detect malformed SQL sample shape before LLM result interpretation."""
    required = ({"observation_id", "group", "value"} if task == "group_significance_test" else
                {"observation_id", "x", "y"} if task == "correlation_regression" else
                {"observation_id", "x_category", "y_category"} if task == "chi_square_independence_test" else set())
    if not required or not rows:
        return None
    names = {str(name).casefold() for name in rows[0]}
    if not required <= names:
        return "统计 SQL 必须返回独立观测级列：" + ", ".join(sorted(required))
    if task == "group_significance_test":
        controls = (bindings or {}).get("controls") or []
        missing = [item["column_alias"] for item in controls
                   if item["column_alias"].casefold() not in names]
        if missing:
            return "SQL 遗漏了用户要求的控制变量列：" + ", ".join(missing)
    if task == "group_significance_test":
        group_col = _column(rows, ("group",))
        if len({str(row[group_col]) for row in rows}) == len(rows):
            return "每组仅一行，疑似按 group 汇总；请使用真实独立观测键作为 observation_id，逐订单/用户输出 value"
    return None

def run_python_task(task: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if task == "group_significance_test":
        return group_significance_test(rows)
    if task == "correlation_regression":
        return correlation_regression(rows)
    if task == "chi_square_independence_test":
        return chi_square_independence_test(rows)
    return {"status": "unsupported", "task": task, "reason": "未注册的 Python 统计任务"}
