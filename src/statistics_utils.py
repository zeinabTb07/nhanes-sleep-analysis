"""
statistics_utils.py
-------------------
Descriptive, probability, estimation, inference, distribution, and survey utilities.

Important:
- weighted=True means point estimates use the supplied sampling weights.
- survey_design=True means uncertainty is estimated using weights + strata + PSU.
- These are different operations. Do not call an ordinary weighted mean's
  standard error a design-based standard error.
- For NHANES, verify the correct component/cycle weight before analysis.
"""

from __future__ import annotations

from typing import Any, Sequence
import warnings
import numpy as np
import pandas as pd
from scipy import stats


def _clean_xy(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    cols = [value_col] + ([weight_col] if weight_col else [])
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    x = pd.to_numeric(data[value_col], errors="coerce").to_numpy(dtype=float)
    if weight_col:
        w = pd.to_numeric(data[weight_col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
        return x[mask], w[mask]
    mask = np.isfinite(x)
    return x[mask], None


def effective_sample_size(weights: Sequence[float]) -> float:
    """Kish effective sample size: (sum w)^2 / sum(w^2); not design df."""
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) == 0:
        return float("nan")
    return float(w.sum() ** 2 / np.square(w).sum())


def weighted_mean(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
) -> float:
    """Calculate arithmetic mean or sampling-weighted mean."""
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    if len(x) == 0:
        return float("nan")
    return float(np.mean(x) if w is None else np.average(x, weights=w))


def weighted_variance(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
    ddof: int = 1,
) -> float:
    """
    Calculate ordinary sample variance or a normalized weighted variance.
    The weighted version is descriptive and is NOT a design-based variance.
    """
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    if len(x) <= ddof:
        return float("nan")
    if w is None:
        return float(np.var(x, ddof=ddof))
    mu = np.average(x, weights=w)
    # Normalized-weight population-style variance; explicitly descriptive.
    return float(np.average((x - mu) ** 2, weights=w))


def standard_deviation(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
) -> float:
    """Square root of ordinary or descriptive weighted variance."""
    return float(np.sqrt(weighted_variance(data, value_col, weight_col, weighted)))


def weighted_proportion(
    data: pd.DataFrame,
    indicator_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
) -> float:
    """Estimate proportion of 1/True values; weighted or unweighted."""
    x, w = _clean_xy(data, indicator_col, weight_col if weighted else None)
    if len(x) == 0:
        return float("nan")
    if not np.isin(x, [0, 1]).all():
        raise ValueError("indicator_col must contain only 0/1 (after missing-value handling).")
    return float(np.mean(x) if w is None else np.average(x, weights=w))


def weighted_quantile(
    data: pd.DataFrame,
    value_col: str,
    quantiles: float | Sequence[float],
    weight_col: str | None = None,
    weighted: bool = False,
) -> float | np.ndarray:
    """Calculate ordinary or inverse-CDF weighted quantiles."""
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    q = np.atleast_1d(quantiles).astype(float)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Quantiles must be between 0 and 1.")
    if len(x) == 0:
        result = np.full(len(q), np.nan)
    elif w is None:
        result = np.quantile(x, q)
    else:
        order = np.argsort(x)
        xs, ws = x[order], w[order]
        cdf = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
        result = np.interp(q, cdf, xs, left=xs[0], right=xs[-1])
    return float(result[0]) if np.ndim(quantiles) == 0 else result


def descriptive_summary(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
) -> pd.Series:
    """Return n, mean, SD, median, Q1, Q3, IQR, min and max."""
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    if len(x) == 0:
        return pd.Series(dtype=float)
    q1, median, q3 = weighted_quantile(
        data, value_col, [0.25, 0.50, 0.75],
        weight_col=weight_col, weighted=weighted
    )
    mean = np.mean(x) if w is None else np.average(x, weights=w)
    sd = np.std(x, ddof=1) if w is None and len(x) > 1 else (
        np.sqrt(np.average((x - mean) ** 2, weights=w)) if w is not None else np.nan
    )
    return pd.Series({
        "n_unweighted": int(len(x)),
        "mean": float(mean),
        "sd_descriptive": float(sd),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "effective_n_kish": effective_sample_size(w) if w is not None else float(len(x)),
    })


def frequency_table(
    data: pd.DataFrame,
    category_col: str,
    weight_col: str | None = None,
    weighted: bool = False,
    normalize: bool = False,
) -> pd.DataFrame:
    """Frequency table with raw counts and optionally weighted totals/proportions."""
    if category_col not in data:
        raise KeyError(category_col)
    cols = [category_col] + ([weight_col] if weighted and weight_col else [])
    d = data[cols].dropna(subset=[category_col]).copy()
    raw = d[category_col].value_counts(dropna=False).sort_index()
    out = pd.DataFrame({"category": raw.index, "count": raw.values})
    if weighted:
        if not weight_col:
            raise ValueError("weight_col is required when weighted=True.")
        d[weight_col] = pd.to_numeric(d[weight_col], errors="coerce")
        d = d.loc[d[weight_col].notna() & (d[weight_col] > 0)]
        totals = d.groupby(category_col)[weight_col].sum()
        out["weighted_total"] = out["category"].map(totals).fillna(0.0)
        out["weighted_proportion"] = out["weighted_total"] / out["weighted_total"].sum()
    if normalize:
        out["proportion"] = out["count"] / out["count"].sum()
    return out


def standard_error_mean(
    data: pd.DataFrame,
    value_col: str,
) -> float:
    """Ordinary SRS-style SE of the mean; not suitable for complex-survey inference."""
    x, _ = _clean_xy(data, value_col)
    if len(x) < 2:
        return float("nan")
    return float(stats.sem(x))


def mean_confidence_interval(
    data: pd.DataFrame,
    value_col: str,
    confidence_level: float = 0.95,
    weight_col: str | None = None,
    weighted: bool = False,
) -> dict[str, float]:
    """
    Ordinary t CI or a simple weighted-mean CI using a naive variance approximation.
    The weighted version is NOT a substitute for a survey-design CI.
    """
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    n = len(x)
    if n < 2:
        return {"estimate": np.nan, "se": np.nan, "lower": np.nan, "upper": np.nan, "df": np.nan}
    if w is None:
        estimate = float(np.mean(x))
        se = float(stats.sem(x))
        df = n - 1
    else:
        estimate = float(np.average(x, weights=w))
        # Kish n_eff used only as a rough naive approximation.
        neff = effective_sample_size(w)
        var = np.average((x - estimate) ** 2, weights=w)
        se = float(np.sqrt(var / neff))
        df = max(neff - 1, 1)
        warnings.warn(
            "This weighted CI uses a naive Kish approximation, not NHANES "
            "Taylor-linearized/design-based variance.", RuntimeWarning
        )
    alpha = 1 - confidence_level
    crit = stats.t.ppf(1 - alpha / 2, df)
    return {
        "estimate": estimate, "se": se,
        "lower": float(estimate - crit * se),
        "upper": float(estimate + crit * se), "df": float(df)
    }


def normal_distribution_summary(
    data: pd.DataFrame,
    value_col: str,
) -> dict[str, float]:
    """Describe a variable against a fitted normal distribution; no normality claim."""
    x, _ = _clean_xy(data, value_col)
    if len(x) < 2:
        return {"n": len(x), "mean": np.nan, "sd": np.nan, "skewness": np.nan, "kurtosis": np.nan}
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "skewness": float(stats.skew(x, bias=False)),
        "kurtosis_excess": float(stats.kurtosis(x, fisher=True, bias=False)),
    }


def normal_probability(
    x: float | Sequence[float],
    mean: float,
    sd: float,
    tail: str = "below",
) -> float | np.ndarray:
    """Calculate normal probability: below, above, or between (x must be a pair)."""
    if sd <= 0:
        raise ValueError("sd must be positive.")
    if tail == "below":
        return stats.norm.cdf(x, loc=mean, scale=sd)
    if tail == "above":
        return stats.norm.sf(x, loc=mean, scale=sd)
    if tail == "between":
        vals = np.asarray(x, dtype=float)
        if vals.size != 2 or vals[0] > vals[1]:
            raise ValueError("For tail='between', x must be [lower, upper].")
        return float(stats.norm.cdf(vals[1], mean, sd) - stats.norm.cdf(vals[0], mean, sd))
    raise ValueError("tail must be 'below', 'above', or 'between'.")


def bootstrap_statistic(
    data: pd.DataFrame,
    value_col: str,
    statistic: str = "mean",
    iterations: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    weight_col: str | None = None,
    weighted: bool = False,
) -> dict[str, Any]:
    """
    IID row bootstrap for an ordinary sample, or weighted row resampling when
    weighted=True. Neither option is a design-based NHANES bootstrap.
    """
    x, w = _clean_xy(data, value_col, weight_col if weighted else None)
    if len(x) < 2:
        raise ValueError("At least two valid observations are required.")
    funcs = {
        "mean": np.mean,
        "median": np.median,
        "std": lambda z: np.std(z, ddof=1),
    }
    if statistic not in funcs:
        raise ValueError("statistic must be 'mean', 'median', or 'std'.")
    rng = np.random.default_rng(random_state)
    reps = np.empty(iterations)
    p = w / w.sum() if w is not None else None
    for b in range(iterations):
        idx = rng.choice(len(x), size=len(x), replace=True, p=p)
        reps[b] = funcs[statistic](x[idx])
    alpha = 1 - confidence_level
    return {
        "estimate": float(funcs[statistic](x)),
        "bootstrap_se": float(np.std(reps, ddof=1)),
        "ci_lower_percentile": float(np.quantile(reps, alpha / 2)),
        "ci_upper_percentile": float(np.quantile(reps, 1 - alpha / 2)),
        "replicates": reps,
        "method": "weighted-row bootstrap (not design-based)" if weighted else "IID row bootstrap",
    }


def two_sample_t_test(
    data: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_a: Any,
    group_b: Any,
    equal_var: bool = False,
) -> dict[str, float]:
    """Welch (default) or pooled independent two-sample t-test; unweighted only."""
    validate = [value_col, group_col]
    missing = [c for c in validate if c not in data]
    if missing:
        raise KeyError(missing)
    a = pd.to_numeric(data.loc[data[group_col] == group_a, value_col], errors="coerce").dropna()
    b = pd.to_numeric(data.loc[data[group_col] == group_b, value_col], errors="coerce").dropna()
    test = stats.ttest_ind(a, b, equal_var=equal_var, nan_policy="omit")
    return {
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "difference_a_minus_b": float(a.mean() - b.mean()),
        "t_statistic": float(test.statistic), "p_value": float(test.pvalue),
        "n_a": int(len(a)), "n_b": int(len(b)),
    }


def one_way_anova(
    data: pd.DataFrame,
    value_col: str,
    group_col: str,
) -> dict[str, float]:
    """Ordinary one-way ANOVA; does not account for NHANES survey design."""
    groups = [
        pd.to_numeric(g[value_col], errors="coerce").dropna().to_numpy()
        for _, g in data.groupby(group_col)
    ]
    groups = [g for g in groups if len(g)]
    if len(groups) < 2:
        raise ValueError("At least two nonempty groups are required.")
    result = stats.f_oneway(*groups)
    return {"f_statistic": float(result.statistic), "p_value": float(result.pvalue), "n_groups": len(groups)}


def pearson_correlation(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> dict[str, float]:
    """Ordinary Pearson correlation and p-value; unweighted and non-causal."""
    d = data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    r, p = stats.pearsonr(d[x_col], d[y_col])
    return {"r": float(r), "p_value": float(p), "n": int(len(d))}


def covariance(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> float:
    """Ordinary sample covariance; unweighted."""
    d = data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    return float(d[x_col].cov(d[y_col]))


def survey_mean(
    data: pd.DataFrame,
    value_col: str,
    weight_col: str,
    strata_col: str,
    psu_col: str,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """
    Taylor-linearized mean and design-based CI using samplics.
    Requires samplics; confirm package API/version in the project environment.
    """
    try:
        from samplics.estimation import TaylorEstimator
    except ImportError as exc:
        raise ImportError("Install samplics to use survey_mean: pip install samplics") from exc

    d = data[[value_col, weight_col, strata_col, psu_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d[weight_col] = pd.to_numeric(d[weight_col], errors="coerce")
    d = d.dropna()
    d = d.loc[d[weight_col] > 0]
    if d.empty:
        raise ValueError("No complete observations with positive survey weights.")
    estimator = TaylorEstimator(param="mean")
    estimator.estimate(
        y=d[value_col].to_numpy(),
        samp_weight=d[weight_col].to_numpy(),
        stratum=d[strata_col].astype(str).to_numpy(),
        psu=d[psu_col].astype(str).to_numpy(),
    )
    # samplics result attributes may vary by version; inspect estimator.results
    # in the installed version before relying on this adapter in final reporting.
    result = estimator.to_dataframe()
    return {"samplics_result": result}


def survey_proportion(
    data: pd.DataFrame,
    indicator_col: str,
    weight_col: str,
    strata_col: str,
    psu_col: str,
) -> dict[str, Any]:
    """Design-based proportion via samplics TaylorEstimator."""
    try:
        from samplics.estimation import TaylorEstimator
    except ImportError as exc:
        raise ImportError("Install samplics to use survey_proportion: pip install samplics") from exc

    d = data[[indicator_col, weight_col, strata_col, psu_col]].copy()
    for col in [indicator_col, weight_col]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna()
    d = d.loc[d[weight_col] > 0]
    if not d[indicator_col].isin([0, 1]).all():
        raise ValueError("indicator_col must be coded 0/1.")
    estimator = TaylorEstimator(param="mean")
    estimator.estimate(
        y=d[indicator_col].to_numpy(),
        samp_weight=d[weight_col].to_numpy(),
        stratum=d[strata_col].astype(str).to_numpy(),
        psu=d[psu_col].astype(str).to_numpy(),
    )
    return {"samplics_result": estimator.to_dataframe()}


# ===========================================================================
# PHASE 3 ADDITIONS  (paste at the END of src/statistics_utils.py)
# Design-based (complex-survey) inference with NumPy/SciPy only (no samplics needed).
#  * df = FULL survey frame (all PSUs/strata kept)
#  * domain = boolean mask of the analysis subpopulation (always intersected with "outcome not missing")
#  * variance = Taylor linearization, PSUs within strata; design df = #PSU - #strata (=15 here)
# ===========================================================================
from scipy.stats import f as _f_dist


def _design_arrays(
    df: pd.DataFrame, weight_col: str, strata_col: str, psu_col: str
) -> dict[str, Any]:
    missing = [c for c in [weight_col, strata_col, psu_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing design columns: {missing}")
    w = pd.to_numeric(df[weight_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Weights must be finite and non-negative on the FULL design frame.")
    if df[strata_col].isna().any() or df[psu_col].isna().any():
        raise ValueError("Strata / PSU must be non-missing on the FULL design frame.")
    stratum_code, _ = pd.factorize(df[strata_col])
    key = df[strata_col].astype(str) + "|" + df[psu_col].astype(str)
    cluster_code, _ = pd.factorize(key)
    n_strata = int(stratum_code.max() + 1)
    n_clusters = int(cluster_code.max() + 1)
    return {
        "w": w, "stratum": stratum_code, "cluster": cluster_code,
        "n_strata": n_strata, "n_clusters": n_clusters,
        "df": n_clusters - n_strata,
    }


def _domain_mask(df: pd.DataFrame, domain: Any) -> np.ndarray:
    if domain is None:
        return np.ones(len(df), dtype=bool)
    if isinstance(domain, pd.Series):
        d = domain.reindex(df.index)
    else:
        arr = np.asarray(domain)
        if arr.shape[0] != len(df):
            raise ValueError("domain must have the same length as df.")
        d = pd.Series(arr, index=df.index)
    if d.isna().any():
        raise ValueError("domain contains missing values.")
    return d.to_numpy(dtype=bool)


def _numeric(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        raise KeyError(col)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _taylor_cov(U: np.ndarray, des: dict[str, Any]) -> np.ndarray:
    """Covariance of the TOTAL of linearized scores U (n x k) under the stratified PSU design."""
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    n_cl = des["n_clusters"]
    totals = np.zeros((n_cl, U.shape[1]))
    np.add.at(totals, des["cluster"], U)
    cl_stratum = np.zeros(n_cl, dtype=int)
    cl_stratum[des["cluster"]] = des["stratum"]
    cov = np.zeros((U.shape[1], U.shape[1]))
    for h in np.unique(cl_stratum):
        Th = totals[cl_stratum == h]
        m = Th.shape[0]
        if m < 2:
            warnings.warn(f"Stratum {h} has a single PSU; it is skipped (lonely PSU).", RuntimeWarning)
            continue
        dev = Th - Th.mean(axis=0, keepdims=True)
        cov += m / (m - 1) * dev.T @ dev
    return cov


def _mean_linearization(y: np.ndarray, w: np.ndarray, d: np.ndarray):
    ok = d & np.isfinite(y)
    if ok.sum() == 0:
        raise ValueError("The analysis domain is empty (no valid observations).")
    wd = np.where(ok, w, 0.0)
    y0 = np.where(ok, y, 0.0)
    den = wd.sum()
    if den <= 0:
        raise ValueError("Sum of weights in the domain is zero.")
    mu = float((wd * y0).sum() / den)
    u = wd * (y0 - mu) / den
    return mu, u, ok, float(den)


def _t_interval(est: float, se: float, dfree: float, confidence_level: float) -> tuple[float, float, float]:
    crit = float(stats.t.ppf(1 - (1 - confidence_level) / 2, dfree))
    return est - crit * se, est + crit * se, crit


def design_mean(
    df: pd.DataFrame,
    value_col: str,
    weight_col: str,
    strata_col: str,
    psu_col: str,
    domain: Any = None,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """
    Design-based mean of value_col in a domain: weighted point estimate,
    Taylor-linearized SE, t-based CI with design df, and design effect (deff).
    deff = Var_design / Var_SRS, where Var_SRS = (weighted descriptive variance) / n.
    """
    des = _design_arrays(df, weight_col, strata_col, psu_col)
    y = _numeric(df, value_col)
    mu, u, ok, den = _mean_linearization(y, des["w"], _domain_mask(df, domain))
    var = float(_taylor_cov(u, des)[0, 0])
    se = float(np.sqrt(var))
    lo, hi, crit = _t_interval(mu, se, des["df"], confidence_level)
    n = int(ok.sum())
    wv = float((des["w"][ok] * (y[ok] - mu) ** 2).sum() / den)
    var_srs = wv / n
    deff = var / var_srs if var_srs > 0 else float("nan")
    return {
        "estimate": mu, "se": se, "ci_lower": lo, "ci_upper": hi,
        "df": float(des["df"]), "t_crit": crit,
        "n": n, "weighted_total": den,
        "deff": float(deff), "n_eff_design": float(n / deff) if deff > 0 else float("nan"),
        "variance": var,
    }


def design_proportion(
    df: pd.DataFrame,
    indicator_col: str,
    weight_col: str,
    strata_col: str,
    psu_col: str,
    domain: Any = None,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """Design-based proportion of a 0/1 indicator (same machinery as design_mean)."""
    x = _numeric(df, indicator_col)
    if not np.isin(x[np.isfinite(x)], [0, 1]).all():
        raise ValueError("indicator_col must be coded 0/1.")
    return design_mean(df, indicator_col, weight_col, strata_col, psu_col, domain, confidence_level)


def design_domain_contrast(
    df: pd.DataFrame,
    value_col: str,
    domain_a: Any,
    domain_b: Any,
    weight_col: str,
    strata_col: str,
    psu_col: str,
    confidence_level: float = 0.95,
    null_difference: float = 0.0,
) -> dict[str, float]:
    """
    Difference of two domain means (a - b) with a design-based SE.
    Because both domains share PSUs, the covariance between the two means is
    handled automatically by linearizing the DIFFERENCE (u_a - u_b).
    Returns two-sided p and the two one-sided p-values (greater / less).
    """
    des = _design_arrays(df, weight_col, strata_col, psu_col)
    y = _numeric(df, value_col)
    mu_a, u_a, ok_a, _ = _mean_linearization(y, des["w"], _domain_mask(df, domain_a))
    mu_b, u_b, ok_b, _ = _mean_linearization(y, des["w"], _domain_mask(df, domain_b))
    diff = mu_a - mu_b
    var = float(_taylor_cov(u_a - u_b, des)[0, 0])
    se = float(np.sqrt(var))
    t = (diff - null_difference) / se if se > 0 else float("nan")
    dfree = des["df"]
    lo, hi, crit = _t_interval(diff, se, dfree, confidence_level)
    return {
        "mean_a": mu_a, "mean_b": mu_b, "difference_a_minus_b": diff,
        "se": se, "t_statistic": float(t), "df": float(dfree),
        "p_value": float(2 * stats.t.sf(abs(t), dfree)),
        "p_greater": float(stats.t.sf(t, dfree)),   # H1: a > b
        "p_less": float(stats.t.cdf(t, dfree)),     # H1: a < b
        "ci_lower": lo, "ci_upper": hi,
        "n_a": int(ok_a.sum()), "n_b": int(ok_b.sum()),
    }


def design_group_means(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: Sequence[Any],
    weight_col: str,
    strata_col: str,
    psu_col: str,
    domain: Any = None,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Design-based mean, SE, CI, deff for each group (groups are sub-domains of `domain`)."""
    base = _domain_mask(df, domain)
    rows = []
    for g in groups:
        dom = base & (df[group_col] == g).to_numpy()
        r = design_mean(df, value_col, weight_col, strata_col, psu_col, dom, confidence_level)
        rows.append({"group": g, **r})
    return pd.DataFrame(rows)


def design_wald_equal_means(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: Sequence[Any],
    weight_col: str,
    strata_col: str,
    psu_col: str,
    domain: Any = None,
) -> dict[str, float]:
    """
    Design-based 'ANOVA' F-test of H0: all group means are equal.
    Contrasts (mean_k - mean_ref) are tested jointly with a Wald statistic whose
    covariance comes from the PSU/strata design. The reported F uses the
    Korn-Graubard / Stata adjusted-Wald correction:
        F = W * (f - k + 1) / (f * k)  ~  F(k, f - k + 1),  k = #groups - 1, f = design df.
    """
    if len(groups) < 2:
        raise ValueError("Need at least two groups.")
    des = _design_arrays(df, weight_col, strata_col, psu_col)
    y = _numeric(df, value_col)
    base = _domain_mask(df, domain)
    mus, us = [], []
    for g in groups:
        mu, u, _, _ = _mean_linearization(y, des["w"], base & (df[group_col] == g).to_numpy())
        mus.append(mu)
        us.append(u)
    theta = np.array(mus[1:]) - mus[0]
    U = np.column_stack([us[k] - us[0] for k in range(1, len(groups))])
    V = _taylor_cov(U, des)
    k, f = len(groups) - 1, des["df"]
    if f - k + 1 <= 0:
        raise ValueError("Not enough design degrees of freedom for this many groups.")
    W = float(theta @ np.linalg.solve(V, theta))
    F = W * (f - k + 1) / (f * k)
    return {
        "wald_chi2": W, "f_statistic": float(F), "df_num": k, "df_den": f - k + 1,
        "p_value": float(_f_dist.sf(F, k, f - k + 1)),
        "p_value_chi2_approx": float(stats.chi2.sf(W, k)),
        "reference_group": groups[0],
    }


def adjust_pvalues(pvalues: Sequence[float], method: str = "holm") -> np.ndarray:
    """Multiple-testing adjustment: 'holm', 'bonferroni' or 'bh' (Benjamini-Hochberg FDR)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    if method == "bonferroni":
        adj = np.minimum(p * m, 1.0)
    elif method == "holm":
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, (m - rank) * p[i])
            adj[i] = min(run, 1.0)
    elif method == "bh":
        run = 1.0
        for rank in range(m - 1, -1, -1):
            i = order[rank]
            run = min(run, p[i] * m / (rank + 1))
            adj[i] = run
    else:
        raise ValueError("method must be 'holm', 'bonferroni' or 'bh'.")
    return adj


def design_pairwise_contrasts(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: Sequence[Any],
    weight_col: str,
    strata_col: str,
    psu_col: str,
    domain: Any = None,
    adjust: str = "holm",
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """All pairwise design-based mean differences with multiplicity-adjusted p-values."""
    base = _domain_mask(df, domain)
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a = base & (df[group_col] == groups[i]).to_numpy()
            b = base & (df[group_col] == groups[j]).to_numpy()
            r = design_domain_contrast(df, value_col, a, b, weight_col, strata_col, psu_col,
                                       confidence_level)
            rows.append({"group_a": groups[i], "group_b": groups[j],
                         "difference": r["difference_a_minus_b"], "se": r["se"],
                         "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                         "t": r["t_statistic"], "p_raw": r["p_value"]})
    out = pd.DataFrame(rows)
    out[f"p_{adjust}"] = adjust_pvalues(out["p_raw"].to_numpy(), adjust)
    return out


def _wquantile_array(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Same inverse-CDF weighted quantile as weighted_quantile(), on raw arrays."""
    keep = w > 0
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind="mergesort")
    xs, ws = x[order], w[order]
    cdf = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return float(np.interp(q, cdf, xs, left=xs[0], right=xs[-1]))


def rao_wu_multipliers(
    df: pd.DataFrame,
    weight_col: str,
    strata_col: str,
    psu_col: str,
    iterations: int = 1000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rao-Wu rescaled bootstrap multipliers, one per PSU per replicate.
    In every stratum with m PSUs, m-1 PSUs are drawn WITH replacement; a PSU drawn r times
    gets multiplier m/(m-1) * r (0 if never drawn). Returns (multipliers[B, n_psu], cluster_code[n]).
    With 2 PSUs per stratum (NHANES) exactly one PSU per stratum is kept (x2) per replicate.
    """
    des = _design_arrays(df, weight_col, strata_col, psu_col)
    rng = np.random.default_rng(random_state)
    n_cl = des["n_clusters"]
    cl_stratum = np.zeros(n_cl, dtype=int)
    cl_stratum[des["cluster"]] = des["stratum"]
    M = np.ones((iterations, n_cl))
    for h in np.unique(cl_stratum):
        idx = np.where(cl_stratum == h)[0]
        m = len(idx)
        if m < 2:
            continue
        counts = rng.multinomial(m - 1, np.full(m, 1.0 / m), size=iterations)
        M[:, idx] = counts * m / (m - 1)
    return M, des["cluster"]


def design_bootstrap_statistic(df, value_col, weight_col, strata_col, psu_col, statistic="median", q=0.5,
                               domain=None, iterations=1000, random_state=42, confidence_level=0.95):
    """Rao-Wu bootstrap (PSUs resampled within strata, NOT rows) of a weighted 'mean', 'median' or 'quantile'.
    Returns estimate, bootstrap SE, percentile CI, t-based CI (design df) and all replicates."""
    des = _design_arrays(df, weight_col, strata_col, psu_col)
    y = _numeric(df, value_col)
    ok = _domain_mask(df, domain) & np.isfinite(y)
    if ok.sum() < 2:
        raise ValueError("Too few valid observations in the domain.")
    if statistic == "mean":
        func = lambda yy, ww: float(np.average(yy, weights=ww))
    elif statistic == "median":
        func = lambda yy, ww: _wquantile_array(yy, ww, 0.5)
    elif statistic == "quantile":
        func = lambda yy, ww: _wquantile_array(yy, ww, q)
    else:
        raise ValueError("statistic must be 'mean', 'median' or 'quantile'.")
    M, cluster = rao_wu_multipliers(df, weight_col, strata_col, psu_col, iterations, random_state)
    y_ok, w_ok, c_ok = y[ok], des["w"][ok], cluster[ok]
    est = func(y_ok, w_ok)
    reps = np.array([func(y_ok, w_ok * M[b, c_ok]) for b in range(iterations)])
    alpha = 1 - confidence_level
    se = float(np.std(reps, ddof=1))
    lo_t, hi_t, _ = _t_interval(est, se, des["df"], confidence_level)
    return {"estimate": float(est), "bootstrap_se": se, "bias": float(reps.mean() - est),
            "ci_lower_percentile": float(np.quantile(reps, alpha / 2)),
            "ci_upper_percentile": float(np.quantile(reps, 1 - alpha / 2)),
            "ci_lower_t": lo_t, "ci_upper_t": hi_t, "df": float(des["df"]), "n": int(ok.sum()),
            "replicates": reps}


def anova_table(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """
    Classical (UNWEIGHTED, simple-random-sample) one-way ANOVA table:
    SS between/within/total, df, MS, F, p, eta^2 and omega^2.
    """
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    if groups is not None:
        d = d[d[group_col].isin(groups)]
    g = d.groupby(group_col)[value_col]
    n_i, m_i = g.count(), g.mean()
    grand = d[value_col].mean()
    N, K = len(d), len(n_i)
    ssb = float((n_i * (m_i - grand) ** 2).sum())
    ssw = float(((d[value_col] - d[group_col].map(m_i)) ** 2).sum())
    sst = ssb + ssw
    dfb, dfw = K - 1, N - K
    msb, msw = ssb / dfb, ssw / dfw
    F = msb / msw
    table = pd.DataFrame({
        "source": ["Between groups", "Within groups", "Total"],
        "ss": [ssb, ssw, sst], "df": [dfb, dfw, N - 1],
        "ms": [msb, msw, np.nan], "f": [F, np.nan, np.nan],
        "p_value": [float(_f_dist.sf(F, dfb, dfw)), np.nan, np.nan],
    })
    return {"table": table, "eta_squared": ssb / sst,
            "omega_squared": (ssb - dfb * msw) / (sst + msw), "n": N, "k": K}


def anova_assumption_checks(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: Sequence[Any] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Classical ANOVA assumption diagnostics (unweighted): Levene/Brown-Forsythe equal variance,
    Shapiro-Wilk on residuals (subsampled to 5000), residual skewness/kurtosis, Kruskal-Wallis.
    """
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    if groups is not None:
        d = d[d[group_col].isin(groups)]
    arrays = [g[value_col].to_numpy() for _, g in d.groupby(group_col)]
    resid = (d[value_col] - d.groupby(group_col)[value_col].transform("mean")).to_numpy()
    sample = resid if len(resid) <= 5000 else np.random.default_rng(random_state).choice(resid, 5000, replace=False)
    lev = stats.levene(*arrays, center="median")
    kw = stats.kruskal(*arrays)
    return {
        "levene_stat": float(lev.statistic), "levene_p": float(lev.pvalue),
        "shapiro_W": float(stats.shapiro(sample).statistic), "shapiro_p": float(stats.shapiro(sample).pvalue),
        "resid_skewness": float(stats.skew(resid)), "resid_excess_kurtosis": float(stats.kurtosis(resid)),
        "kruskal_H": float(kw.statistic), "kruskal_p": float(kw.pvalue),
        "sd_ratio_max_min": float(max(a.std(ddof=1) for a in arrays) / min(a.std(ddof=1) for a in arrays)),
    }


# ---------------------------------------------------------------------------
# TOOLBOX INDEX — extend this list as the project grows.
# ---------------------------------------------------------------------------
# effective_sample_size: computes Kish effective n from unequal weights (not design df).
# weighted_mean: computes an ordinary or sampling-weighted mean.
# weighted_variance: computes ordinary or descriptive weighted variance (not design variance).
# standard_deviation: returns the square root of ordinary/descriptive weighted variance.
# weighted_proportion: estimates a binary proportion, optionally using sampling weights.
# weighted_quantile: computes ordinary or inverse-CDF weighted quantiles.
# descriptive_summary: returns n, mean, SD, median, quartiles, IQR, min/max and Kish n.
# frequency_table: returns raw frequencies and optionally weighted totals/proportions.
# standard_error_mean: computes the ordinary SRS-style SE; not for complex survey inference.
# mean_confidence_interval: computes ordinary or naive weighted t CI; not design-based.
# normal_distribution_summary: reports mean, SD, skewness and excess kurtosis.
# normal_probability: calculates below/above/between probabilities under a normal model.
# bootstrap_statistic: IID or weighted-row bootstrap for mean/median/SD; not design-based.
# two_sample_t_test: performs ordinary independent two-sample t-test (Welch by default).
# one_way_anova: performs ordinary one-way ANOVA.
# pearson_correlation: computes ordinary Pearson correlation and its p-value.
# covariance: computes ordinary sample covariance.
# survey_mean: estimates a design-based mean using Taylor linearization via samplics.
# survey_proportion: estimates a design-based binary proportion via samplics.
#
# Planned additions:
# - survey_total / survey_ratio: design-based totals and ratios.
# - survey_mean_difference: design-based contrast between two domains/groups.
# - survey_wald_test: design-based hypothesis tests with design degrees of freedom.
# - survey_regression: design-aware linear regression with PSU/strata/weights.
# - survey_quantile: design-based quantiles and uncertainty if supported by chosen package.
# - design_effect: compare design variance with SRS reference variance.
# - replicate_weight_ci: replicate-weight variance/CI methods if appropriate.
# - design_based_bootstrap: PSU/strata-aware resampling, not row resampling.
# - normality_diagnostics: Q-Q data, histogram summaries, robust skewness checks.
# - effect_size: Cohen's d / standardized mean difference with assumptions stated.
# - pooled_variance / proportion_difference_ci: standard inference utilities.
