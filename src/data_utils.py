"""
data_utils.py
-------------
Utilities for preparing, validating, filtering, sampling, and summarizing NHANES data.

Design principles
-----------------
- Functions do not silently drop observations unless explicitly documented.
- NHANES special codes (e.g. refused / don't know) must be configured per variable.
- Survey weights are not interchangeable: choose the weight matching the analytic
  component and the NHANES cycle before estimating population quantities.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence
import numpy as np
import pandas as pd


def validate_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise a clear error if one or more requested columns are absent."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def validate_survey_design(
    df: pd.DataFrame,
    weight_col: str,
    strata_col: str,
    psu_col: str,
) -> dict[str, Any]:
    """
    Check availability and basic validity of weight, stratum, and PSU columns.
    This is a data check, not proof that the chosen weight is analytically correct.
    """
    validate_columns(df, [weight_col, strata_col, psu_col])
    w = pd.to_numeric(df[weight_col], errors="coerce")
    return {
        "n": int(len(df)),
        "missing_weight": int(w.isna().sum()),
        "nonpositive_weight": int((w <= 0).fillna(False).sum()),
        "missing_strata": int(df[strata_col].isna().sum()),
        "missing_psu": int(df[psu_col].isna().sum()),
        "n_strata": int(df[strata_col].nunique(dropna=True)),
        "n_psu": int(df[psu_col].nunique(dropna=True)),
        "weight_sum": float(w.sum(skipna=True)),
    }


def replace_special_codes(
    df: pd.DataFrame,
    special_codes: Mapping[str, Iterable[Any]],
    replacement: Any = np.nan,
    copy: bool = True,
) -> pd.DataFrame:
    """
    Replace configured NHANES special response codes with NaN.
    Example: {"DMDEDUC2": [7, 9], "INQ300": [7, 9]}.
    Configure codes from the variable-specific codebook; do not assume all
    variables use the same special codes.
    """
    out = df.copy() if copy else df
    for col, codes in special_codes.items():
        validate_columns(out, [col])
        out[col] = out[col].replace(list(codes), replacement)
    return out


def filter_age(
    df: pd.DataFrame,
    age_col: str,
    min_age: float | None = None,
    max_age: float | None = None,
    inclusive: str = "both",
    copy: bool = True,
) -> pd.DataFrame:
    """Filter rows by age range; inclusive is 'both', 'left', 'right', or 'neither'."""
    validate_columns(df, [age_col])
    if inclusive not in {"both", "left", "right", "neither"}:
        raise ValueError("inclusive must be 'both', 'left', 'right', or 'neither'")
    age = pd.to_numeric(df[age_col], errors="coerce")
    left_ok = age >= min_age if min_age is not None else pd.Series(True, index=df.index)
    right_ok = age <= max_age if max_age is not None else pd.Series(True, index=df.index)
    if inclusive in {"right", "neither"} and min_age is not None:
        left_ok = age > min_age
    if inclusive in {"left", "neither"} and max_age is not None:
        right_ok = age < max_age
    out = df.loc[left_ok & right_ok]
    return out.copy() if copy else out


def filter_complete_cases(
    df: pd.DataFrame,
    columns: Sequence[str],
    copy: bool = True,
) -> pd.DataFrame:
    """Keep rows complete on the specified analysis columns only."""
    validate_columns(df, columns)
    out = df.dropna(subset=list(columns))
    return out.copy() if copy else out


def analysis_sample(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    age_col: str | None = None,
    min_age: float | None = None,
    max_age: float | None = None,
    weight_col: str | None = None,
    require_positive_weight: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Build an analysis subset and return an exclusion-flow dictionary.
    Missingness is checked only on required_columns plus weight_col if requested.
    """
    cols = list(required_columns)
    if age_col:
        cols.append(age_col)
    if require_positive_weight and weight_col:
        cols.append(weight_col)
    validate_columns(df, list(dict.fromkeys(cols)))

    out = df.copy()
    flow = {"n_initial": int(len(out))}
    if age_col:
        age = pd.to_numeric(out[age_col], errors="coerce")
        mask = pd.Series(True, index=out.index)
        if min_age is not None:
            mask &= age >= min_age
        if max_age is not None:
            mask &= age <= max_age
        out = out.loc[mask]
    flow["n_after_age_filter"] = int(len(out))

    before = len(out)
    out = out.dropna(subset=list(required_columns))
    flow["n_missing_analysis_variables_removed"] = int(before - len(out))

    if require_positive_weight and weight_col:
        w = pd.to_numeric(out[weight_col], errors="coerce")
        before = len(out)
        out = out.loc[w.notna() & (w > 0)]
        flow["n_invalid_weight_removed"] = int(before - len(out))
    else:
        flow["n_invalid_weight_removed"] = 0

    flow["n_final"] = int(len(out))
    flow["n_total_removed"] = int(flow["n_initial"] - flow["n_final"])
    return out.copy(), flow


def missingness_report(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return missing counts and percentages for selected columns."""
    cols = list(columns) if columns is not None else list(df.columns)
    validate_columns(df, cols)
    n = len(df)
    return pd.DataFrame({
        "missing_n": df[cols].isna().sum(),
        "missing_pct": (df[cols].isna().mean() * 100).round(2),
        "nonmissing_n": df[cols].notna().sum(),
    }).rename_axis("variable").reset_index().assign(n_total=n)


def duplicate_report(
    df: pd.DataFrame,
    id_col: str,
) -> dict[str, int]:
    """Report duplicate IDs and rows; does not remove duplicates."""
    validate_columns(df, [id_col])
    duplicated = df[id_col].duplicated(keep=False)
    return {
        "n_rows": int(len(df)),
        "n_missing_ids": int(df[id_col].isna().sum()),
        "n_rows_with_duplicate_id": int(duplicated.sum()),
        "n_duplicate_ids_beyond_first": int(df[id_col].duplicated().sum()),
    }


def assert_unique_id(df: pd.DataFrame, id_col: str) -> None:
    """Raise an error if IDs are missing or duplicated."""
    report = duplicate_report(df, id_col)
    if report["n_missing_ids"] or report["n_duplicate_ids_beyond_first"]:
        raise ValueError(f"ID integrity check failed: {report}")


def merge_nhanes_files(
    files: Sequence[pd.DataFrame],
    id_col: str = "SEQN",
    how: str = "inner",
    validate: str = "one_to_one",
) -> tuple[pd.DataFrame, list[dict[str, int]]]:
    """
    Merge NHANES component files by SEQN and return row-count audit trail.
    Use validate='one_to_one' unless the file structure justifies otherwise.
    """
    if not files:
        raise ValueError("At least one dataframe is required.")
    merged = files[0].copy()
    assert_unique_id(merged, id_col)
    audit = [{"step": 1, "n_rows": int(len(merged))}]
    for i, frame in enumerate(files[1:], start=2):
        assert_unique_id(frame, id_col)
        before = len(merged)
        merged = merged.merge(frame, on=id_col, how=how, validate=validate)
        audit.append({
            "step": i,
            "n_before": int(before),
            "n_component": int(len(frame)),
            "n_after": int(len(merged)),
        })
    return merged, audit


def simple_random_sample(
    df: pd.DataFrame,
    n: int | None = None,
    frac: float | None = None,
    random_state: int = 42,
    replace: bool = False,
) -> pd.DataFrame:
    """Draw a simple random sample; this does not reproduce NHANES design sampling."""
    if (n is None) == (frac is None):
        raise ValueError("Specify exactly one of n or frac.")
    return df.sample(n=n, frac=frac, random_state=random_state, replace=replace)


def weighted_resample(
    df: pd.DataFrame,
    weight_col: str,
    n: int | None = None,
    frac: float | None = None,
    random_state: int = 42,
    replace: bool = True,
) -> pd.DataFrame:
    """
    Draw rows with probability proportional to positive weights.
    This is a weighted resampling utility, NOT a survey-design bootstrap.
    """
    validate_columns(df, [weight_col])
    if (n is None) == (frac is None):
        raise ValueError("Specify exactly one of n or frac.")
    w = pd.to_numeric(df[weight_col], errors="coerce")
    valid = w.notna() & (w > 0)
    clean = df.loc[valid]
    if clean.empty:
        raise ValueError("No rows have positive nonmissing weights.")
    probs = w.loc[valid] / w.loc[valid].sum()
    return clean.sample(
        n=n, frac=frac, replace=replace, weights=probs,
        random_state=random_state
    )


def group_summary(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> pd.DataFrame:
    """Unweighted descriptive summary by group: n, mean, SD, median, quartiles."""
    validate_columns(df, [group_col, value_col])
    return (
        df.groupby(group_col, dropna=False)[value_col]
        .agg(
            n="count",
            mean="mean",
            sd="std",
            median="median",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )


def add_domain_indicator(
    df: pd.DataFrame,
    age_col: str,
    min_age: float,
    max_age: float,
    domain_col: str = "In_Target_Age_Domain",
    copy: bool = True,
) -> pd.DataFrame:
    """
    Add a Boolean domain indicator without removing observations.
    """
    validate_columns(df, [age_col])

    out = df.copy() if copy else df
    age = pd.to_numeric(out[age_col], errors="coerce")

    out[domain_col] = age.between(
        min_age, max_age, inclusive="both"
    )

    return out


def add_sleep_difference(
    df: pd.DataFrame,
    weekday_col: str,
    weekend_col: str,
    output_col: str = "Sleep_Difference",
    copy: bool = True,
) -> pd.DataFrame:
    """
    Calculate weekend sleep minus weekday sleep.
    """
    validate_columns(df, [weekday_col, weekend_col])

    out = df.copy() if copy else df

    weekday = pd.to_numeric(
        out[weekday_col], errors="coerce"
    )
    weekend = pd.to_numeric(
        out[weekend_col], errors="coerce"
    )

    out[output_col] = weekend - weekday

    return out

# ===========================================================================
# PHASE 3 ADDITIONS  
# ===========================================================================
import json
from pathlib import Path


def attach_sleep_times(df, slq_path, time_cols, id_col="SEQN"):
    """Add raw 'HH:MM' sleep columns from SLQ_L.xpt by SEQN (left merge: no row is lost).
    If the columns already exist in df, df is returned unchanged."""
    validate_columns(df, [id_col])
    missing = [c for c in time_cols if c not in df.columns]
    if not missing:
        return df.copy()
    raw = pd.read_sas(slq_path, format="xport", encoding="utf-8")
    validate_columns(raw, [id_col] + missing)
    raw[id_col] = pd.to_numeric(raw[id_col], errors="coerce")
    out = df.copy()
    out[id_col] = pd.to_numeric(out[id_col], errors="coerce")
    return out.merge(raw[[id_col] + missing], on=id_col, how="left", validate="one_to_one")


def clock_to_hours(series):
    """'HH:MM' -> decimal hours ('23:30' -> 23.5). Invalid -> NaN."""
    s = series.astype("string").str.strip()
    ok = s.str.fullmatch(r"\d{1,2}:\d{2}").fillna(False).astype(bool)
    parts = s.where(ok).str.split(":", expand=True).reindex(columns=[0, 1])
    hh = pd.to_numeric(parts[0], errors="coerce")
    mm = pd.to_numeric(parts[1], errors="coerce")
    out = hh + mm / 60.0
    return out.where((hh >= 0) & (hh < 24) & (mm >= 0) & (mm < 60)).astype(float)


def shift_clock_hours(hours, origin_hour=12.0):
    """Circular clock -> linear scale [origin, origin+24). With origin=12: 23:00->23, 01:00->25."""
    return ((pd.to_numeric(hours, errors="coerce") - origin_hour) % 24) + origin_hour


def hours_to_clock_string(hours):
    """Decimal hours (mod 24) -> 'HH:MM'. Works on a scalar or an array."""
    def _one(v):
        if v is None or not np.isfinite(v):
            return ""
        v = float(v) % 24
        hh, mm = int(v), int(round((v - int(v)) * 60))
        if mm == 60:
            hh, mm = (hh + 1) % 24, 0
        return f"{hh:02d}:{mm:02d}"
    if np.isscalar(hours):
        return _one(hours)
    return [_one(v) for v in np.asarray(hours, dtype=float)]


def build_sleep_variables(df, weekday_start_col, weekday_end_col, weekend_start_col, weekend_end_col,
                          onset_origin_hour=12.0, wake_origin_hour=0.0, weekday_days=5, weekend_days=2):
    """Add numeric sleep variables (no rows removed):
    Sleep_Weekday / Sleep_Weekend : duration = (wake - start) mod 24   (midnight-safe)
    Sleep_Diff                    : weekend - weekday
    Onset_Weekday / Onset_Weekend : bedtime on a linear clock
    Wake_Weekday / Wake_Weekend   : wake time on a linear clock
    Wake_Avg                      : weekly average wake time (5:2 weights)"""
    cols = [weekday_start_col, weekday_end_col, weekend_start_col, weekend_end_col]
    validate_columns(df, cols)
    out = df.copy()
    h = {c: clock_to_hours(out[c]) for c in cols}
    out["Sleep_Weekday"] = (h[weekday_end_col] - h[weekday_start_col]) % 24
    out["Sleep_Weekend"] = (h[weekend_end_col] - h[weekend_start_col]) % 24
    out["Sleep_Diff"] = out["Sleep_Weekend"] - out["Sleep_Weekday"]
    out["Onset_Weekday"] = shift_clock_hours(h[weekday_start_col], onset_origin_hour)
    out["Onset_Weekend"] = shift_clock_hours(h[weekend_start_col], onset_origin_hour)
    out["Wake_Weekday"] = shift_clock_hours(h[weekday_end_col], wake_origin_hour)
    out["Wake_Weekend"] = shift_clock_hours(h[weekend_end_col], wake_origin_hour)
    out["Wake_Avg"] = (weekday_days * out["Wake_Weekday"] + weekend_days * out["Wake_Weekend"]) / (weekday_days + weekend_days)
    return out


def make_analysis_domain(df, age_col, min_age, max_age, required_columns=()):
    """Boolean domain: age in [min_age, max_age] AND required columns non-missing.
    Rows are NEVER removed; use the mask as a survey domain."""
    validate_columns(df, [age_col] + list(required_columns))
    mask = pd.to_numeric(df[age_col], errors="coerce").between(min_age, max_age, inclusive="both")
    for c in required_columns:
        mask &= pd.to_numeric(df[c], errors="coerce").notna()
    return mask.astype(bool)


def recode_income_groups(pir, cuts, labels):
    """PIR -> ordered groups, left-closed bins. cuts=[1.3, 3.5] -> <1.3 | 1.3-<3.5 | >=3.5.
    Missing PIR stays missing (NOT imputed)."""
    if len(labels) != len(cuts) + 1:
        raise ValueError("labels must have len(cuts) + 1 items.")
    x = pd.to_numeric(pir, errors="coerce")
    return pd.cut(x, bins=[-np.inf, *cuts, np.inf], labels=list(labels), right=False).astype(object)


def save_table(df, name, directory, index=False):
    """Save DataFrame as CSV (UTF-8 with BOM)."""
    path = Path(directory); path.mkdir(parents=True, exist_ok=True)
    file = path / f"{name}.csv"
    df.to_csv(file, index=index, encoding="utf-8-sig")
    return file


def save_figure(fig, name, directory, dpi=200):
    """Save a matplotlib figure as PNG."""
    path = Path(directory); path.mkdir(parents=True, exist_ok=True)
    file = path / f"{name}.png"
    fig.savefig(file, dpi=dpi, bbox_inches="tight")
    return file


def save_json(obj, name, directory):
    """Save a dict as JSON (numpy / pandas values are converted)."""
    def _default(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, pd.DataFrame): return o.to_dict(orient="records")
        return str(o)
    path = Path(directory); path.mkdir(parents=True, exist_ok=True)
    file = path / f"{name}.json"
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    return file

# ---------------------------------------------------------------------------
# TOOLBOX INDEX — extend this list as the project grows.
# ---------------------------------------------------------------------------
# validate_columns: checks that requested variables exist.
# validate_survey_design: audits weight/strata/PSU availability and basic validity.
# replace_special_codes: converts codebook-defined refused/don't-know codes to NaN.
# filter_age: filters participants by an inclusive/exclusive age interval.
# filter_complete_cases: keeps complete rows for specified analysis variables.
# analysis_sample: applies analysis filters and reports the number excluded at each step.
# missingness_report: reports missing counts and percentages.
# duplicate_report: reports missing and duplicate participant IDs.
# assert_unique_id: stops processing if participant IDs are not unique and complete.
# merge_nhanes_files: merges NHANES component files by SEQN with an audit trail.
# simple_random_sample: draws an ordinary random sample; not a NHANES design resample.
# weighted_resample: samples rows proportional to weights; not a design-based bootstrap.
# group_summary: creates unweighted descriptive summaries by a grouping variable.
#add_domain_indicator : 
#add_sleep_difference

# Planned additions:
# - validate_value_ranges: check plausible ranges using codebook-defined limits.
# - recode_categorical: apply documented category labels/references.
# - create_sleep_duration: derive overnight sleep duration, handling midnight correctly.
# - combine_cycle_weights: construct multi-cycle weights only when NHANES guidance permits.
# - design_stratified_bootstrap: PSU/strata-aware replicate resampling where justified.
