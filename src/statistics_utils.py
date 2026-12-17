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
