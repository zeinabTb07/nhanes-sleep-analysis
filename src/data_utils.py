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
#
# Planned additions:
# - validate_value_ranges: check plausible ranges using codebook-defined limits.
# - recode_categorical: apply documented category labels/references.
# - create_sleep_duration: derive overnight sleep duration, handling midnight correctly.
# - combine_cycle_weights: construct multi-cycle weights only when NHANES guidance permits.
# - design_stratified_bootstrap: PSU/strata-aware replicate resampling where justified.
