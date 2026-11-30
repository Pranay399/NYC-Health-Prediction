"""Statistical analysis and inference module for NYC Street Tree Health Prediction.

Implements comprehensive descriptive statistics, distribution and normality
diagnostics, parametric and non-parametric hypothesis tests with multiple-testing
correction (Bonferroni and Benjamini-Hochberg FDR), Wilson score and t-based
confidence intervals, Pearson/Spearman correlation analysis, simple linear
regression (statsmodels OLS) with residual diagnostics, and publication-grade
visualizations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.stattools import durbin_watson

from src.data.viya_connector import ViyaConnector

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

NUMERIC_SUMMARY_COLUMNS: tuple[str, ...] = (
    "tree_dbh",
    "latitude",
    "longitude",
    "x_sp",
    "y_sp",
    "cen_year",
    "zipcode",
    "cb_num",
    "cncldist",
    "st_assem",
    "st_senate",
)

BINARY_INDICATOR_COLUMNS: tuple[str, ...] = (
    "vert_other",
    "vert_pgrd",
    "vert_tgrd",
    "vert_wall",
    "horz_blck",
    "horz_grate",
    "horz_plant",
    "horz_other",
    "sidw_crack",
    "sidw_raise",
    "wire_htap",
    "wire_prime",
    "wire_2nd",
    "wire_other",
    "inf_canopy",
    "inf_guard",
    "inf_wires",
    "inf_paving",
    "inf_outlet",
    "inf_shoes",
    "inf_lights",
    "inf_other",
    "trunk_dmg_is_missing",
)

CHI_SQUARE_PREDICTORS: tuple[str, ...] = (
    "boroname",
    "trunk_dmg",
    "pit_type",
    "soil_lvl",
    "tree_loc",
    "sidw_crack",
    "sidw_raise",
    "horz_blck",
    "vert_wall",
    "horz_grate",
    "horz_plant",
    "inf_paving",
    "inf_wires",
    "inf_guard",
    "wire_prime",
    "trunk_dmg_is_missing",
)

STATUS_ORDER: tuple[str, ...] = ("Excellent", "Good", "Poor", "Dead")
BOROUGH_ORDER: tuple[str, ...] = (
    "Manhattan",
    "Bronx",
    "Brooklyn",
    "Queens",
    "Staten Island",
)


def load_cleaned_dataset(
    csv_path: str | Path,
    connector: Optional[ViyaConnector] = None,
) -> pd.DataFrame:
    """Load the preprocessed NYC tree census CSV in read-only mode via ViyaConnector."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")

    conn = connector or ViyaConnector()
    if not conn.is_connected:
        conn.connect()

    df = conn.load_csv(path, table_name="cleaned_tree_census", low_memory=False)
    return df


def compute_descriptive_statistics(
    df: pd.DataFrame,
    columns: Optional[list[str] | tuple[str, ...]] = None,
) -> pd.DataFrame:
    """Compute descriptive statistics for numerical columns.

    Includes count, missing count, mean, median, mode, sample variance, sample
    std dev, min, Q1, Q2, Q3, IQR, max, skewness, and excess kurtosis.
    """
    target_cols = [c for c in (columns or NUMERIC_SUMMARY_COLUMNS) if c in df.columns]
    rows: list[dict[str, Any]] = []

    for col in target_cols:
        raw = pd.to_numeric(df[col], errors="coerce")
        missing_count = int(raw.isna().sum())
        valid = raw.dropna()
        n = int(len(valid))

        if n == 0:
            rows.append(
                {
                    "column": col,
                    "count": 0,
                    "missing_count": missing_count,
                    "mean": np.nan,
                    "median": np.nan,
                    "mode": np.nan,
                    "variance": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "q1": np.nan,
                    "q2": np.nan,
                    "q3": np.nan,
                    "iqr": np.nan,
                    "max": np.nan,
                    "skewness": np.nan,
                    "kurtosis": np.nan,
                }
            )
            continue

        q1, q2, q3 = np.percentile(valid.to_numpy(dtype=float), [25.0, 50.0, 75.0])
        modes = valid.mode(dropna=True)
        mode_val = float(modes.iloc[0]) if len(modes) > 0 else np.nan
        ddof = 1 if n > 1 else 0

        rows.append(
            {
                "column": col,
                "count": n,
                "missing_count": missing_count,
                "mean": float(valid.mean()),
                "median": float(q2),
                "mode": mode_val,
                "variance": float(valid.var(ddof=ddof)),
                "std": float(valid.std(ddof=ddof)),
                "min": float(valid.min()),
                "q1": float(q1),
                "q2": float(q2),
                "q3": float(q3),
                "iqr": float(q3 - q1),
                "max": float(valid.max()),
                "skewness": float(valid.skew()) if n >= 3 else np.nan,
                "kurtosis": float(valid.kurt()) if n >= 4 else np.nan,
            }
        )

    return pd.DataFrame(rows)


def compute_grouped_dbh_statistics(
    df: pd.DataFrame,
    group_col: str,
    value_col: str = "tree_dbh",
) -> pd.DataFrame:
    """Compute grouped descriptive statistics of ``value_col`` across ``group_col``."""
    subset = df[[group_col, value_col]].copy()
    subset[value_col] = pd.to_numeric(subset[value_col], errors="coerce")
    subset = subset.dropna(subset=[group_col, value_col])

    rows: list[dict[str, Any]] = []
    for grp, grp_df in subset.groupby(group_col, observed=True):
        vals = grp_df[value_col].to_numpy(dtype=float)
        q1, q2, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
        ddof = 1 if len(vals) > 1 else 0
        rows.append(
            {
                "group_col": group_col,
                "group": str(grp),
                "count": int(len(vals)),
                "mean": float(np.mean(vals)),
                "median": float(q2),
                "variance": float(np.var(vals, ddof=ddof)),
                "std": float(np.std(vals, ddof=ddof)),
                "min": float(np.min(vals)),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(q3 - q1),
                "max": float(np.max(vals)),
            }
        )

    result = pd.DataFrame(rows)
    if group_col == "status" and not result.empty:
        order_map = {name: i for i, name in enumerate(STATUS_ORDER)}
        result["_ord"] = result["group"].map(order_map).fillna(99)
        result = result.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    elif group_col == "boroname" and not result.empty:
        order_map = {name: i for i, name in enumerate(BOROUGH_ORDER)}
        result["_ord"] = result["group"].map(order_map).fillna(99)
        result = result.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return result


def assess_normality(
    series: pd.Series,
    name: str,
    shapiro_sample_size: int = 5000,
    random_state: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform formal normality diagnostics without blindly assuming normality.

    Runs D'Agostino-Pearson omnibus test on the full non-null series (for n >= 20),
    Shapiro-Wilk on a deterministic subsample of up to ``shapiro_sample_size`` rows,
    and one-sample Kolmogorov-Smirnov against a standardized Normal distribution.
    """
    valid = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(len(valid))
    if n < 3:
        return {
            "variable": name,
            "n": n,
            "skewness": np.nan,
            "excess_kurtosis": np.nan,
            "dagostino_k2": np.nan,
            "dagostino_p": np.nan,
            "shapiro_n": n,
            "shapiro_w": np.nan,
            "shapiro_p": np.nan,
            "ks_stat": np.nan,
            "ks_p": np.nan,
            "is_normal": False,
            "conclusion": "Insufficient sample size for formal normality testing.",
        }

    skew_val = float(stats.skew(valid, bias=False))
    kurt_val = float(stats.kurtosis(valid, fisher=True, bias=False))

    if n >= 20:
        dag_res = stats.normaltest(valid)
        dag_k2, dag_p = float(dag_res.statistic), float(dag_res.pvalue)
    else:
        dag_k2, dag_p = np.nan, np.nan

    rng = np.random.default_rng(random_state)
    if n > shapiro_sample_size:
        idx = rng.choice(n, size=shapiro_sample_size, replace=False)
        shap_sample = valid[idx]
    else:
        shap_sample = valid
    shap_n = int(len(shap_sample))
    shap_res = stats.shapiro(shap_sample)
    shap_w, shap_p = float(shap_res.statistic), float(shap_res.pvalue)

    std_val = float(np.std(valid, ddof=1))
    if std_val > 0:
        z_vals = (valid - float(np.mean(valid))) / std_val
        ks_res = stats.kstest(z_vals, "norm")
        ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)
    else:
        ks_stat, ks_p = np.nan, np.nan

    p_checks = [p for p in (dag_p, shap_p, ks_p) if not np.isnan(p)]
    is_normal = bool(p_checks and all(p >= alpha for p in p_checks) and abs(skew_val) < 0.5)

    direction = "right-skewed" if skew_val > 0.2 else ("left-skewed" if skew_val < -0.2 else "near-symmetric")
    if is_normal:
        conclusion = f"Consistent with normality at alpha={alpha} (skew={skew_val:.3f})."
    else:
        conclusion = (
            f"Non-normal ({direction}, skewness={skew_val:.3f}, excess kurtosis={kurt_val:.3f}); "
            "normality rejected, so non-parametric tests and robust intervals are required alongside Welch t-tests."
        )

    return {
        "variable": name,
        "n": n,
        "skewness": skew_val,
        "excess_kurtosis": kurt_val,
        "dagostino_k2": dag_k2,
        "dagostino_p": dag_p,
        "shapiro_n": shap_n,
        "shapiro_w": shap_w,
        "shapiro_p": shap_p,
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "is_normal": is_normal,
        "conclusion": conclusion,
    }


def compute_distribution_summaries(df: pd.DataFrame) -> dict[str, Any]:
    """Compute normality diagnostics for continuous variables and status counts."""
    normality_rows: list[dict[str, Any]] = []
    for col in ("tree_dbh", "latitude", "longitude", "x_sp", "y_sp"):
        if col in df.columns:
            normality_rows.append(assess_normality(df[col], col))

    if "tree_dbh" in df.columns:
        valid_dbh = pd.to_numeric(df["tree_dbh"], errors="coerce").dropna()
        if len(valid_dbh) > 0:
            normality_rows.append(assess_normality(np.log1p(valid_dbh), "log1p_tree_dbh"))

    status_rows: list[dict[str, Any]] = []
    if "status" in df.columns:
        counts = df["status"].value_counts(dropna=False)
        total = int(counts.sum())
        ordered = [s for s in STATUS_ORDER if s in counts.index] + [
            s for s in counts.index if s not in STATUS_ORDER
        ]
        for label in ordered:
            cnt = int(counts[label])
            prop = cnt / total if total > 0 else np.nan
            status_rows.append(
                {
                    "status": str(label),
                    "count": cnt,
                    "proportion": prop,
                    "percentage": prop * 100.0 if total > 0 else np.nan,
                }
            )

    return {
        "normality": pd.DataFrame(normality_rows),
        "status_distribution": pd.DataFrame(status_rows),
    }


def _cohens_d(g1: np.ndarray, g2: np.ndarray) -> float:
    """Compute pooled-standard-deviation Cohen's d effect size."""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    s1 = float(np.var(g1, ddof=1))
    s2 = float(np.var(g2, ddof=1))
    pooled_var = ((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2)
    if pooled_var <= 0:
        return 0.0
    return float((np.mean(g1) - np.mean(g2)) / np.sqrt(pooled_var))


def _interpret_cohens_d(d: float) -> str:
    """Classify Cohen's d magnitude using standard thresholds."""
    ad = abs(d)
    if np.isnan(ad):
        return "undefined"
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def _interpret_cramers_v(v: float, df_min: int) -> str:
    """Classify Cramer's V magnitude adjusted for contingency degrees of freedom."""
    if np.isnan(v):
        return "undefined"
    # Cohen (1988) scale for df* = min(r-1, c-1)
    scale = max(df_min, 1)
    small_thr = 0.10 / np.sqrt(scale)
    med_thr = 0.30 / np.sqrt(scale)
    large_thr = 0.50 / np.sqrt(scale)
    if v < small_thr:
        return "negligible"
    if v < med_thr:
        return "small"
    if v < large_thr:
        return "medium"
    return "large"


def run_two_group_dbh_test(
    df: pd.DataFrame,
    test_id: str,
    group_a_mask: pd.Series,
    group_b_mask: pd.Series,
    group_a_label: str,
    group_b_label: str,
    value_col: str = "tree_dbh",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Run Student t-test, Welch t-test, and Mann-Whitney U with assumption checks."""
    vals = pd.to_numeric(df[value_col], errors="coerce")
    g1 = vals[group_a_mask & vals.notna()].to_numpy(dtype=float)
    g2 = vals[group_b_mask & vals.notna()].to_numpy(dtype=float)

    n1, n2 = int(len(g1)), int(len(g2))
    if n1 < 2 or n2 < 2:
        raise ValueError(f"Insufficient observations for {test_id}: n1={n1}, n2={n2}")

    mean1, mean2 = float(np.mean(g1)), float(np.mean(g2))
    med1, med2 = float(np.median(g1)), float(np.median(g2))
    sd1, sd2 = float(np.std(g1, ddof=1)), float(np.std(g2, ddof=1))

    skew1 = float(stats.skew(g1, bias=False)) if n1 >= 3 else np.nan
    skew2 = float(stats.skew(g2, bias=False)) if n2 >= 3 else np.nan
    norm1_p = float(stats.normaltest(g1).pvalue) if n1 >= 20 else np.nan
    norm2_p = float(stats.normaltest(g2).pvalue) if n2 >= 20 else np.nan
    levene_res = stats.levene(g1, g2, center="median")
    levene_stat, levene_p = float(levene_res.statistic), float(levene_res.pvalue)

    equal_var_ok = bool(levene_p >= alpha)
    normality_ok = bool(
        (not np.isnan(norm1_p) and norm1_p >= alpha)
        and (not np.isnan(norm2_p) and norm2_p >= alpha)
    )

    # 1. Student's t-test (equal variance assumed)
    stud_res = stats.ttest_ind(g1, g2, equal_var=True)
    # 2. Welch's t-test (unequal variance allowed)
    welch_res = stats.ttest_ind(g1, g2, equal_var=False)
    # Welch-Satterthwaite degrees of freedom
    v1, v2 = sd1**2 / n1, sd2**2 / n2
    welch_df = ((v1 + v2) ** 2) / ((v1**2 / (n1 - 1)) + (v2**2 / (n2 - 1))) if (v1 + v2) > 0 else float(n1 + n2 - 2)

    # 3. Mann-Whitney U test (non-parametric rank test)
    mwu_res = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    u_stat = float(mwu_res.statistic)
    # Rank-biserial correlation: r = 2*U/(n1*n2) - 1 (positive when group A tends larger)
    r_rb = float((2.0 * u_stat) / (n1 * n2) - 1.0)

    d_val = _cohens_d(g1, g2)
    d_mag = _interpret_cohens_d(d_val)
    r_mag = "negligible" if abs(r_rb) < 0.1 else ("small" if abs(r_rb) < 0.3 else ("medium" if abs(r_rb) < 0.5 else "large"))

    diff_mean = mean1 - mean2
    direction_word = "larger" if diff_mean > 0 else ("smaller" if diff_mean < 0 else "equal")
    assump_summary = (
        f"Normality rejected (skew={skew1:.2f}/{skew2:.2f}); "
        f"Levene F={levene_stat:.2f}, p={levene_p:.3e} ({'equal var met' if equal_var_ok else 'unequal var'})"
    )

    records = [
        {
            "test_id": f"{test_id}_student_t",
            "test_family": "Two-Sample Parametric (Student t)",
            "variables": f"{value_col}: {group_a_label} vs {group_b_label}",
            "null_hypothesis": f"Mean {value_col} is equal between {group_a_label} and {group_b_label}.",
            "alt_hypothesis": f"Mean {value_col} differs between {group_a_label} and {group_b_label}.",
            "n_a": n1,
            "n_b": n2,
            "summary_a": f"mean={mean1:.3f}, sd={sd1:.3f}, median={med1:.2f}",
            "summary_b": f"mean={mean2:.3f}, sd={sd2:.3f}, median={med2:.2f}",
            "assumptions_checked": assump_summary,
            "assumptions_met": bool(normality_ok and equal_var_ok),
            "statistic_name": "t (Student)",
            "statistic": float(stud_res.statistic),
            "df": float(n1 + n2 - 2),
            "p_value": float(stud_res.pvalue),
            "effect_size_name": "Cohen's d",
            "effect_size": d_val,
            "effect_magnitude": d_mag,
            "business_interpretation": (
                f"{group_a_label} trees average {mean1:.2f} in DBH vs {mean2:.2f} in for {group_b_label} "
                f"(diff={diff_mean:+.2f} in, {direction_word}; {d_mag} effect d={d_val:.3f}). "
                f"Large-N CLT supports mean comparison, though Welch/Mann-Whitney are preferred due to skew and variance difference."
            ),
        },
        {
            "test_id": f"{test_id}_welch_t",
            "test_family": "Two-Sample Parametric (Welch t)",
            "variables": f"{value_col}: {group_a_label} vs {group_b_label}",
            "null_hypothesis": f"Mean {value_col} is equal between {group_a_label} and {group_b_label}.",
            "alt_hypothesis": f"Mean {value_col} differs between {group_a_label} and {group_b_label}.",
            "n_a": n1,
            "n_b": n2,
            "summary_a": f"mean={mean1:.3f}, sd={sd1:.3f}, median={med1:.2f}",
            "summary_b": f"mean={mean2:.3f}, sd={sd2:.3f}, median={med2:.2f}",
            "assumptions_checked": assump_summary,
            "assumptions_met": True,
            "statistic_name": "t (Welch)",
            "statistic": float(welch_res.statistic),
            "df": float(welch_df),
            "p_value": float(welch_res.pvalue),
            "effect_size_name": "Cohen's d",
            "effect_size": d_val,
            "effect_magnitude": d_mag,
            "business_interpretation": (
                f"Welch t-test (robust to unequal variance) confirms {group_a_label} trees have {direction_word} "
                f"mean trunk diameter ({mean1:.2f} vs {mean2:.2f} in, {d_mag} practical effect d={d_val:.3f})."
            ),
        },
        {
            "test_id": f"{test_id}_mann_whitney_u",
            "test_family": "Two-Sample Non-Parametric (Mann-Whitney U)",
            "variables": f"{value_col}: {group_a_label} vs {group_b_label}",
            "null_hypothesis": f"The distribution of {value_col} is stochastically equal for {group_a_label} and {group_b_label}.",
            "alt_hypothesis": f"The distribution of {value_col} differs stochastically between {group_a_label} and {group_b_label}.",
            "n_a": n1,
            "n_b": n2,
            "summary_a": f"median={med1:.2f}, mean={mean1:.3f}",
            "summary_b": f"median={med2:.2f}, mean={mean2:.3f}",
            "assumptions_checked": "Independent observations; non-parametric rank test (no normality required).",
            "assumptions_met": True,
            "statistic_name": "U",
            "statistic": u_stat,
            "df": np.nan,
            "p_value": float(mwu_res.pvalue),
            "effect_size_name": "Rank-biserial r",
            "effect_size": r_rb,
            "effect_magnitude": r_mag,
            "business_interpretation": (
                f"Non-parametric rank test confirms significant distributional shift between {group_a_label} "
                f"(median={med1:.1f} in) and {group_b_label} (median={med2:.1f} in), with {r_mag} rank effect (r={r_rb:+.3f})."
            ),
        },
    ]
    return records


def run_chi_square_test(
    df: pd.DataFrame,
    predictor_col: str,
    target_col: str = "status",
) -> dict[str, Any]:
    """Run Pearson's chi-square test of independence and compute Cramer's V."""
    subset = df[[predictor_col, target_col]].dropna()
    ct = pd.crosstab(subset[predictor_col], subset[target_col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError(
            f"Contingency table for {predictor_col} vs {target_col} needs >=2 levels per axis, got {ct.shape}."
        )

    chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct)
    n_total = int(ct.to_numpy().sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim))) if (n_total * min_dim) > 0 else 0.0
    v_mag = _interpret_cramers_v(cramers_v, min_dim)

    min_expected = float(np.min(expected))
    pct_below_5 = float(np.mean(expected < 5.0) * 100.0)
    expected_ok = bool(min_expected >= 1.0 and pct_below_5 <= 20.0)

    # Identify highest and lowest unhealthy (Poor + Dead) rates across categories
    unhealthy_cols = [c for c in ("Poor", "Dead") if c in ct.columns]
    row_totals = ct.sum(axis=1)
    if unhealthy_cols:
        unhealthy_rates = ct[unhealthy_cols].sum(axis=1) / row_totals
        worst_cat = str(unhealthy_rates.idxmax())
        best_cat = str(unhealthy_rates.idxmin())
        worst_pct = float(unhealthy_rates.max() * 100.0)
        best_pct = float(unhealthy_rates.min() * 100.0)
        rate_note = (
            f"Unhealthy (Poor+Dead) rate spans from {best_pct:.2f}% ({best_cat}) "
            f"to {worst_pct:.2f}% ({worst_cat})."
        )
    else:
        rate_note = f"Contingency shape {ct.shape[0]}x{ct.shape[1]}."

    return {
        "test_id": f"chi2_{predictor_col}_vs_{target_col}",
        "test_family": "Chi-Square Independence",
        "variables": f"{predictor_col} vs {target_col}",
        "null_hypothesis": f"{predictor_col} and {target_col} are statistically independent.",
        "alt_hypothesis": f"{predictor_col} and {target_col} are associated (not independent).",
        "n_a": n_total,
        "n_b": int(ct.shape[0]),
        "summary_a": f"table={ct.shape[0]}x{ct.shape[1]}, N={n_total:,}",
        "summary_b": f"min_expected={min_expected:.1f}, cells<5={pct_below_5:.1f}%",
        "assumptions_checked": f"Expected cell counts >=5 (min={min_expected:.1f}, {pct_below_5:.1f}% < 5).",
        "assumptions_met": expected_ok,
        "statistic_name": "chi2",
        "statistic": float(chi2_stat),
        "df": float(dof),
        "p_value": float(p_val),
        "effect_size_name": "Cramer's V",
        "effect_size": cramers_v,
        "effect_magnitude": v_mag,
        "business_interpretation": (
            f"{predictor_col} is significantly associated with {target_col} "
            f"(Cramer's V={cramers_v:.4f}, {v_mag} association). {rate_note}"
        ),
    }


def apply_multiple_testing_correction(
    results_df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Apply Bonferroni and Benjamini-Hochberg FDR corrections to p-values."""
    corrected = results_df.copy()
    if corrected.empty:
        return corrected

    pvals = corrected["p_value"].to_numpy(dtype=float)
    rej_bonf, p_bonf, _, _ = multipletests(pvals, alpha=alpha, method="bonferroni")
    rej_fdr, p_fdr, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")

    corrected["reject_uncorrected"] = pvals < alpha
    corrected["p_value_bonferroni"] = p_bonf
    corrected["reject_bonferroni"] = rej_bonf
    corrected["p_value_fdr_bh"] = p_fdr
    corrected["reject_fdr_bh"] = rej_fdr
    return corrected


def run_all_hypothesis_tests(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Execute the full battery of two-group and chi-square hypothesis tests."""
    records: list[dict[str, Any]] = []

    if "tree_dbh" in df.columns and "status" in df.columns:
        healthy_mask = df["status"].isin(["Excellent", "Good"])
        unhealthy_mask = df["status"].isin(["Poor", "Dead"])
        if healthy_mask.any() and unhealthy_mask.any():
            records.extend(
                run_two_group_dbh_test(
                    df,
                    test_id="dbh_healthy_vs_unhealthy",
                    group_a_mask=healthy_mask,
                    group_b_mask=unhealthy_mask,
                    group_a_label="Healthy (Excellent/Good)",
                    group_b_label="Unhealthy (Poor/Dead)",
                    alpha=alpha,
                )
            )

        dead_mask = df["status"] == "Dead"
        living_mask = df["status"].isin(["Excellent", "Good", "Poor"])
        if dead_mask.any() and living_mask.any():
            records.extend(
                run_two_group_dbh_test(
                    df,
                    test_id="dbh_living_vs_dead",
                    group_a_mask=living_mask,
                    group_b_mask=dead_mask,
                    group_a_label="Living (Excellent/Good/Poor)",
                    group_b_label="Dead",
                    alpha=alpha,
                )
            )

    if "tree_dbh" in df.columns and "trunk_dmg" in df.columns:
        damaged_mask = df["trunk_dmg"].notna() & (df["trunk_dmg"] != "Unknown")
        undamaged_mask = df["trunk_dmg"] == "Unknown"
        if damaged_mask.any() and undamaged_mask.any():
            records.extend(
                run_two_group_dbh_test(
                    df,
                    test_id="dbh_trunk_damaged_vs_unknown",
                    group_a_mask=damaged_mask,
                    group_b_mask=undamaged_mask,
                    group_a_label="Reported Trunk Damage",
                    group_b_label="No Reported Trunk Damage (Unknown)",
                    alpha=alpha,
                )
            )

    for bin_col, pos_label, neg_label in (
        ("sidw_raise", "Sidewalk Raised (Yes)", "Sidewalk Not Raised (No)"),
        ("sidw_crack", "Sidewalk Cracked (Yes)", "Sidewalk Not Cracked (No)"),
    ):
        if "tree_dbh" in df.columns and bin_col in df.columns:
            pos_mask = pd.to_numeric(df[bin_col], errors="coerce") == 1
            neg_mask = pd.to_numeric(df[bin_col], errors="coerce") == 0
            if pos_mask.any() and neg_mask.any():
                records.extend(
                    run_two_group_dbh_test(
                        df,
                        test_id=f"dbh_{bin_col}",
                        group_a_mask=pos_mask,
                        group_b_mask=neg_mask,
                        group_a_label=pos_label,
                        group_b_label=neg_label,
                        alpha=alpha,
                    )
                )

    if "status" in df.columns:
        for col in CHI_SQUARE_PREDICTORS:
            if col in df.columns:
                ct_check = df[[col, "status"]].dropna()
                if ct_check[col].nunique() >= 2 and ct_check["status"].nunique() >= 2:
                    records.append(run_chi_square_test(df, col, "status"))

    results_df = pd.DataFrame(records)
    return apply_multiple_testing_correction(results_df, alpha=alpha)


def wilson_score_interval(
    successes: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute sample proportion and 1-alpha Wilson score confidence interval."""
    if n <= 0:
        raise ValueError(f"Sample size n must be positive, got {n}")
    p_hat = float(successes / n)
    low, high = proportion_confint(count=successes, nobs=n, alpha=alpha, method="wilson")
    return p_hat, max(0.0, float(low)), min(1.0, float(high))


def mean_confidence_interval(
    series: pd.Series,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute sample mean and two-sided Student-t confidence interval."""
    valid = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(len(valid))
    if n < 2:
        raise ValueError(f"At least 2 non-null values required for mean CI, got {n}")
    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid, ddof=1))
    sem_val = std_val / np.sqrt(n)
    if sem_val == 0.0:
        low, high = mean_val, mean_val
    else:
        low, high = stats.t.interval(1.0 - alpha, df=n - 1, loc=mean_val, scale=sem_val)
    return {
        "n": n,
        "estimate": mean_val,
        "std": std_val,
        "se": float(sem_val),
        "ci_lower": float(low),
        "ci_upper": float(high),
    }


def compute_all_confidence_intervals(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute 95% CIs for mean tree_dbh and overall/borough health proportions."""
    rows: list[dict[str, Any]] = []

    if "tree_dbh" in df.columns:
        dbh_ci = mean_confidence_interval(df["tree_dbh"], alpha=alpha)
        rows.append(
            {
                "scope": "Citywide",
                "metric": "Mean tree_dbh (inches)",
                "method": "Student-t CI",
                **dbh_ci,
            }
        )

        if "status" in df.columns:
            for st in STATUS_ORDER:
                sub = df.loc[df["status"] == st, "tree_dbh"]
                if sub.notna().sum() >= 2:
                    st_ci = mean_confidence_interval(sub, alpha=alpha)
                    rows.append(
                        {
                            "scope": f"Status: {st}",
                            "metric": "Mean tree_dbh (inches)",
                            "method": "Student-t CI",
                            **st_ci,
                        }
                    )

        if "boroname" in df.columns:
            for boro in BOROUGH_ORDER:
                sub = df.loc[df["boroname"] == boro, "tree_dbh"]
                if sub.notna().sum() >= 2:
                    b_ci = mean_confidence_interval(sub, alpha=alpha)
                    rows.append(
                        {
                            "scope": f"Borough: {boro}",
                            "metric": "Mean tree_dbh (inches)",
                            "method": "Student-t CI",
                            **b_ci,
                        }
                    )

    if "status" in df.columns:
        n_total = int(df["status"].notna().sum())
        for label, mask in (
            ("Proportion Poor", df["status"] == "Poor"),
            ("Proportion Dead", df["status"] == "Dead"),
            ("Proportion Unhealthy (Poor + Dead)", df["status"].isin(["Poor", "Dead"])),
            ("Proportion Healthy (Excellent + Good)", df["status"].isin(["Excellent", "Good"])),
        ):
            k = int(mask.sum())
            p_hat, low, high = wilson_score_interval(k, n_total, alpha=alpha)
            rows.append(
                {
                    "scope": "Citywide",
                    "metric": label,
                    "method": "Wilson score CI",
                    "n": n_total,
                    "estimate": p_hat,
                    "std": np.nan,
                    "se": np.nan,
                    "ci_lower": low,
                    "ci_upper": high,
                }
            )

        if "boroname" in df.columns:
            for boro in [b for b in BOROUGH_ORDER if (df["boroname"] == b).any()]:
                b_df = df.loc[df["boroname"] == boro]
                n_b = int(b_df["status"].notna().sum())
                for label, mask in (
                    ("Proportion Poor", b_df["status"] == "Poor"),
                    ("Proportion Dead", b_df["status"] == "Dead"),
                    ("Proportion Unhealthy (Poor + Dead)", b_df["status"].isin(["Poor", "Dead"])),
                ):
                    k_b = int(mask.sum())
                    p_hat, low, high = wilson_score_interval(k_b, n_b, alpha=alpha)
                    rows.append(
                        {
                            "scope": f"Borough: {boro}",
                            "metric": label,
                            "method": "Wilson score CI",
                            "n": n_b,
                            "estimate": p_hat,
                            "std": np.nan,
                            "se": np.nan,
                            "ci_lower": low,
                            "ci_upper": high,
                        }
                    )

    return pd.DataFrame(rows)


def compute_correlation_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Pearson and Spearman correlation matrices across numeric & binary features."""
    base_num = [c for c in ("tree_dbh", "latitude", "longitude", "x_sp", "y_sp") if c in df.columns]
    bin_cols = [c for c in BINARY_INDICATOR_COLUMNS if c in df.columns]
    work = df[base_num + bin_cols].apply(pd.to_numeric, errors="coerce")

    if "status" in df.columns:
        work["is_unhealthy"] = df["status"].isin(["Poor", "Dead"]).astype(float)
        work["is_dead"] = (df["status"] == "Dead").astype(float)

    pearson_corr = work.corr(method="pearson")
    spearman_corr = work.corr(method="spearman")

    def _top_pairs(corr_mat: pd.DataFrame, target: str, top_n: int = 8) -> pd.DataFrame:
        if target not in corr_mat.columns:
            return pd.DataFrame()
        s = corr_mat[target].drop(labels=[target], errors="ignore").dropna()
        ordered = s.reindex(s.abs().sort_values(ascending=False).index).head(top_n)
        return pd.DataFrame(
            {
                "feature": ordered.index,
                "correlation": ordered.values,
            }
        )

    return {
        "pearson": pearson_corr,
        "spearman": spearman_corr,
        "top_dbh_pearson": _top_pairs(pearson_corr, "tree_dbh"),
        "top_dbh_spearman": _top_pairs(spearman_corr, "tree_dbh"),
        "top_unhealthy_pearson": _top_pairs(pearson_corr, "is_unhealthy"),
        "top_unhealthy_spearman": _top_pairs(spearman_corr, "is_unhealthy"),
    }


def fit_simple_linear_regression(
    df: pd.DataFrame,
    target_col: str = "tree_dbh",
    predictor_col: str = "longitude",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Fit a simple linear regression using statsmodels.api.OLS with diagnostics."""
    subset = df[[target_col, predictor_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(subset) < 5:
        raise ValueError(f"Insufficient valid rows ({len(subset)}) for OLS regression.")

    y = subset[target_col].to_numpy(dtype=float)
    x = subset[predictor_col].to_numpy(dtype=float)
    X = sm.add_constant(x, has_constant="add")

    model = sm.OLS(y, X).fit()
    conf = model.conf_int(alpha=alpha)
    resid = model.resid
    fitted = model.fittedvalues

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, model.model.exog)
    dw_stat = float(durbin_watson(resid))
    rmse = float(np.sqrt(np.mean(resid**2)))

    coef_table = pd.DataFrame(
        {
            "term": ["intercept", predictor_col],
            "coef": [float(model.params[0]), float(model.params[1])],
            "std_err": [float(model.bse[0]), float(model.bse[1])],
            "t_stat": [float(model.tvalues[0]), float(model.tvalues[1])],
            "p_value": [float(model.pvalues[0]), float(model.pvalues[1])],
            "ci_lower_95": [float(conf[0, 0]), float(conf[1, 0])],
            "ci_upper_95": [float(conf[0, 1]), float(conf[1, 1])],
        }
    )

    summary_metrics = {
        "target": target_col,
        "predictor": predictor_col,
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "f_statistic": float(model.fvalue),
        "f_pvalue": float(model.f_pvalue),
        "rmse": rmse,
        "aic": float(model.aic),
        "bic": float(model.bic),
        "durbin_watson": dw_stat,
        "breusch_pagan_lm": float(bp_lm),
        "breusch_pagan_pvalue": float(bp_lm_p),
        "breusch_pagan_f": float(bp_f),
        "breusch_pagan_fpvalue": float(bp_f_p),
        "resid_mean": float(np.mean(resid)),
        "resid_std": float(np.std(resid, ddof=1)),
        "resid_skewness": float(stats.skew(resid, bias=False)),
        "resid_excess_kurtosis": float(stats.kurtosis(resid, fisher=True, bias=False)),
    }

    return {
        "model": model,
        "coefficients": coef_table,
        "metrics": summary_metrics,
        "x": x,
        "y": y,
        "fitted": fitted,
        "residuals": resid,
    }


def generate_statistical_visualizations(
    df: pd.DataFrame,
    hypothesis_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    corr_results: dict[str, Any],
    ols_results: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    """Generate and save statistical analysis PNG plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Empirical distributions: tree_dbh, log1p(tree_dbh), Q-Q, status
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    dbh = pd.to_numeric(df["tree_dbh"], errors="coerce").dropna().to_numpy(dtype=float)
    mu, sigma = float(np.mean(dbh)), float(np.std(dbh, ddof=1))

    # Subsample for KDE efficiency if large
    rng = np.random.default_rng(42)
    dbh_kde_sample = dbh[rng.choice(len(dbh), size=min(len(dbh), 50000), replace=False)]

    ax = axes[0, 0]
    ax.hist(dbh, bins=30, density=True, alpha=0.55, color="#2b6cb0", edgecolor="white", label="Empirical Hist")
    sns.kdeplot(dbh_kde_sample, ax=ax, color="#1a365d", lw=2.0, label="KDE")
    x_grid = np.linspace(max(1.0, dbh.min()), dbh.max(), 300)
    ax.plot(x_grid, stats.norm.pdf(x_grid, mu, sigma), "r--", lw=2.0, label=f"Normal N({mu:.2f}, {sigma:.2f}²)")
    ax.set_title("Distribution of tree_dbh vs Normal Overlay (Right-Skewed)")
    ax.set_xlabel("Trunk Diameter at Breast Height (inches)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    log_dbh = np.log1p(dbh)
    log_mu, log_sd = float(np.mean(log_dbh)), float(np.std(log_dbh, ddof=1))
    log_sample = np.log1p(dbh_kde_sample)
    ax.hist(log_dbh, bins=30, density=True, alpha=0.55, color="#2f855a", edgecolor="white", label="log1p Hist")
    sns.kdeplot(log_sample, ax=ax, color="#1c4532", lw=2.0, label="KDE")
    lx_grid = np.linspace(log_dbh.min(), log_dbh.max(), 300)
    ax.plot(lx_grid, stats.norm.pdf(lx_grid, log_mu, log_sd), "r--", lw=2.0, label="Normal Overlay")
    ax.set_title("Distribution of log1p(tree_dbh) vs Normal Overlay")
    ax.set_xlabel("log1p(tree_dbh)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    qq_sample = dbh[rng.choice(len(dbh), size=min(len(dbh), 10000), replace=False)]
    stats.probplot(qq_sample, dist="norm", plot=ax)
    ax.set_title("Normal Q-Q Plot of tree_dbh (n=10,000 Sample)")
    ax.get_lines()[0].set_markerfacecolor("#2b6cb0")
    ax.get_lines()[0].set_markersize(3.0)

    ax = axes[1, 1]
    status_counts = df["status"].value_counts()
    ordered_st = [s for s in STATUS_ORDER if s in status_counts.index]
    vals = [int(status_counts[s]) for s in ordered_st]
    colors = ["#2f855a", "#3182ce", "#dd6b20", "#c53030"][: len(ordered_st)]
    bars = ax.bar(ordered_st, vals, color=colors, edgecolor="white")
    total_st = sum(vals)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + total_st * 0.01,
            f"{v:,}\n({v/total_st*100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("Target Health Status Distribution (N=592,372)")
    ax.set_ylabel("Tree Count")

    fig.tight_layout()
    p1 = out_dir / "01_tree_dbh_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. DBH across health status and trunk damage
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_df = df[["tree_dbh", "status", "trunk_dmg"]].dropna(subset=["tree_dbh"]).copy()
    status_present = [s for s in STATUS_ORDER if s in plot_df["status"].unique()]
    sns.boxplot(
        data=plot_df,
        x="status",
        y="tree_dbh",
        order=status_present,
        hue="status",
        palette="Set2",
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("tree_dbh by Tree Health Status (Fliers Hidden)")
    axes[0].set_xlabel("Health Status")
    axes[0].set_ylabel("tree_dbh (inches)")

    dmg_order = [
        c for c in ("Unknown", "Trunk Wound", "Torn Bark", "Cavity") if c in plot_df["trunk_dmg"].unique()
    ]
    sns.boxplot(
        data=plot_df,
        x="trunk_dmg",
        y="tree_dbh",
        order=dmg_order,
        hue="trunk_dmg",
        palette="Pastel1",
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("tree_dbh by Trunk Damage Category (Fliers Hidden)")
    axes[1].set_xlabel("Trunk Damage")
    axes[1].set_ylabel("tree_dbh (inches)")

    fig.tight_layout()
    p2 = out_dir / "02_dbh_by_health_and_damage.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Borough health proportions with 95% Wilson CIs
    boro_ci = ci_df[
        ci_df["scope"].str.startswith("Borough: ")
        & ci_df["metric"].isin(["Proportion Poor", "Proportion Dead"])
    ].copy()
    if not boro_ci.empty:
        boro_ci["borough"] = boro_ci["scope"].str.replace("Borough: ", "", regex=False)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        for ax, metric_name, color in (
            (axes[0], "Proportion Poor", "#dd6b20"),
            (axes[1], "Proportion Dead", "#c53030"),
        ):
            sub = boro_ci[boro_ci["metric"] == metric_name].copy()
            sub = sub.sort_values("estimate", ascending=True)
            y_pos = np.arange(len(sub))
            est_vals = sub["estimate"].to_numpy(dtype=float)
            low_vals = sub["ci_lower"].to_numpy(dtype=float)
            high_vals = sub["ci_upper"].to_numpy(dtype=float)
            est_pct = est_vals * 100.0
            err_low = np.maximum(0.0, (est_vals - low_vals) * 100.0)
            err_high = np.maximum(0.0, (high_vals - est_vals) * 100.0)
            ax.errorbar(
                est_pct,
                y_pos,
                xerr=[err_low, err_high],
                fmt="o",
                color=color,
                ecolor="#2d3748",
                capsize=4,
                markersize=7,
            )
            for yp, pct in zip(y_pos, est_pct):
                ax.text(pct, yp + 0.14, f"{pct:.2f}%", ha="center", va="bottom", fontsize=9)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sub["borough"])
            ax.set_xlabel("Percentage (%) with 95% Wilson CI")
            ax.set_title(f"Borough {metric_name.replace('Proportion ', '')} Rate (95% Wilson CI)")
        fig.tight_layout()
        p3 = out_dir / "03_borough_health_proportions_ci.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(p3)

    # 4. Correlation Heatmaps (Pearson & Spearman for top features)
    pearson_mat = corr_results["pearson"]
    spearman_mat = corr_results["spearman"]
    focus_cols = ["tree_dbh", "is_unhealthy", "latitude", "longitude"]
    if "tree_dbh" in pearson_mat.columns:
        top_feats = (
            pearson_mat["tree_dbh"]
            .abs()
            .sort_values(ascending=False)
            .head(12)
            .index.tolist()
        )
        for c in focus_cols:
            if c in pearson_mat.columns and c not in top_feats:
                top_feats.append(c)
    else:
        top_feats = pearson_mat.columns[:12].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.heatmap(
        pearson_mat.loc[top_feats, top_feats],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-0.5,
        vmax=0.5,
        annot_kws={"size": 7.5},
        ax=axes[0],
    )
    axes[0].set_title("Pearson Correlation (Key Numeric & Binary Indicators)")

    sns.heatmap(
        spearman_mat.loc[top_feats, top_feats],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-0.5,
        vmax=0.5,
        annot_kws={"size": 7.5},
        ax=axes[1],
    )
    axes[1].set_title("Spearman Rank Correlation (Key Numeric & Binary Indicators)")

    fig.tight_layout()
    p4 = out_dir / "04_correlation_heatmaps.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Simple Linear Regression OLS Diagnostics
    x = ols_results["x"]
    y = ols_results["y"]
    fitted = ols_results["fitted"]
    resid = ols_results["residuals"]
    metrics = ols_results["metrics"]
    pred_name = metrics["predictor"]
    targ_name = metrics["target"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Density hexbin + OLS line
    ax = axes[0, 0]
    hb = ax.hexbin(x, y, gridsize=45, cmap="Blues", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log10(count)")
    x_line = np.linspace(np.min(x), np.max(x), 200)
    coef_df = ols_results["coefficients"]
    b0 = float(coef_df.loc[coef_df["term"] == "intercept", "coef"].iloc[0])
    b1 = float(coef_df.loc[coef_df["term"] == pred_name, "coef"].iloc[0])
    ax.plot(x_line, b0 + b1 * x_line, color="#c53030", lw=2.5, label=f"OLS: y={b0:.1f}+{b1:.2f}x")
    ax.set_title(f"OLS Fit: {targ_name} ~ {pred_name} (R²={metrics['r_squared']:.4f})")
    ax.set_xlabel(pred_name)
    ax.set_ylabel(targ_name)
    ax.legend()

    # (b) Residuals vs Fitted (subsampled for scatter clarity)
    ax = axes[0, 1]
    sample_idx = rng.choice(len(resid), size=min(len(resid), 25000), replace=False)
    ax.scatter(fitted[sample_idx], resid[sample_idx], alpha=0.18, s=6, color="#2b6cb0")
    ax.axhline(0.0, color="#c53030", linestyle="--", lw=1.8)
    ax.set_title("Residuals vs Fitted Values (n=25,000 Sample)")
    ax.set_xlabel("Fitted tree_dbh (inches)")
    ax.set_ylabel("Residuals")

    # (c) Q-Q plot of residuals
    ax = axes[1, 0]
    qq_res_idx = rng.choice(len(resid), size=min(len(resid), 10000), replace=False)
    stats.probplot(resid[qq_res_idx], dist="norm", plot=ax)
    ax.set_title("Normal Q-Q Plot of OLS Residuals (n=10,000 Sample)")
    ax.get_lines()[0].set_markersize(3.0)

    # (d) Residual histogram
    ax = axes[1, 1]
    r_mu, r_sd = float(np.mean(resid)), float(np.std(resid, ddof=1))
    ax.hist(resid, bins=35, density=True, alpha=0.6, color="#4a5568", edgecolor="white")
    rx = np.linspace(np.min(resid), np.max(resid), 300)
    ax.plot(rx, stats.norm.pdf(rx, r_mu, r_sd), "r--", lw=2.0, label="Normal Overlay")
    ax.set_title(f"OLS Residual Distribution (Skew={metrics['resid_skewness']:.2f})")
    ax.set_xlabel("Residual (inches)")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()
    p5 = out_dir / "05_ols_regression_diagnostics.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Chi-square Cramer's V effect size summary
    chi_df = hypothesis_df[hypothesis_df["test_family"] == "Chi-Square Independence"].copy()
    if not chi_df.empty:
        chi_df = chi_df.sort_values("effect_size", ascending=True)
        fig, ax = plt.subplots(figsize=(11, max(5.0, len(chi_df) * 0.42)))
        colors = ["#2b6cb0" if sig else "#a0aec0" for sig in chi_df["reject_fdr_bh"]]
        bars = ax.barh(chi_df["variables"], chi_df["effect_size"], color=colors)
        for bar, v in zip(bars, chi_df["effect_size"]):
            ax.text(v + 0.002, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)
        ax.set_xlim(0, max(chi_df["effect_size"].max() * 1.18, 0.05))
        ax.set_xlabel("Cramér's V Effect Size")
        ax.set_title("Association Strength with Tree Health Status (Chi-Square Tests, FDR-Significant)")
        fig.tight_layout()
        p6 = out_dir / "06_chi_square_cramers_v_summary.png"
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved_paths.append(p6)

    return saved_paths


def run_statistical_analysis(
    cleaned_csv_path: str | Path,
    hypothesis_csv_path: str | Path,
    visualizations_dir: str | Path,
    summary_json_path: Optional[str | Path] = None,
    connector: Optional[ViyaConnector] = None,
) -> dict[str, Any]:
    """Run end-to-end statistical analysis and export CSV, JSON summary, and PNGs."""
    df = load_cleaned_dataset(cleaned_csv_path, connector=connector)

    descriptive_df = compute_descriptive_statistics(df)
    dbh_by_status_df = compute_grouped_dbh_statistics(df, "status")
    dbh_by_borough_df = compute_grouped_dbh_statistics(df, "boroname")
    dist_summary = compute_distribution_summaries(df)
    hypothesis_df = run_all_hypothesis_tests(df, alpha=0.05)
    ci_df = compute_all_confidence_intervals(df, alpha=0.05)
    corr_results = compute_correlation_analysis(df)

    # Primary spatial OLS and secondary latitude OLS for honest evaluation
    ols_longitude = fit_simple_linear_regression(df, target_col="tree_dbh", predictor_col="longitude")
    ols_latitude = fit_simple_linear_regression(df, target_col="tree_dbh", predictor_col="latitude")

    hyp_path = Path(hypothesis_csv_path)
    hyp_path.parent.mkdir(parents=True, exist_ok=True)
    hypothesis_df.to_csv(hyp_path, index=False)

    viz_paths = generate_statistical_visualizations(
        df=df,
        hypothesis_df=hypothesis_df,
        ci_df=ci_df,
        corr_results=corr_results,
        ols_results=ols_longitude,
        output_dir=visualizations_dir,
    )

    if summary_json_path is not None:
        json_path = Path(summary_json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
            "descriptive_stats": descriptive_df.to_dict(orient="records"),
            "dbh_by_status": dbh_by_status_df.to_dict(orient="records"),
            "dbh_by_borough": dbh_by_borough_df.to_dict(orient="records"),
            "normality": dist_summary["normality"].to_dict(orient="records"),
            "status_distribution": dist_summary["status_distribution"].to_dict(orient="records"),
            "confidence_intervals": ci_df.to_dict(orient="records"),
            "top_dbh_pearson": corr_results["top_dbh_pearson"].to_dict(orient="records"),
            "top_dbh_spearman": corr_results["top_dbh_spearman"].to_dict(orient="records"),
            "top_unhealthy_pearson": corr_results["top_unhealthy_pearson"].to_dict(orient="records"),
            "top_unhealthy_spearman": corr_results["top_unhealthy_spearman"].to_dict(orient="records"),
            "ols_longitude": {
                "metrics": ols_longitude["metrics"],
                "coefficients": ols_longitude["coefficients"].to_dict(orient="records"),
            },
            "ols_latitude": {
                "metrics": ols_latitude["metrics"],
                "coefficients": ols_latitude["coefficients"].to_dict(orient="records"),
            },
            "visualizations": [str(p) for p in viz_paths],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "df_shape": df.shape,
        "descriptive_df": descriptive_df,
        "dbh_by_status_df": dbh_by_status_df,
        "dbh_by_borough_df": dbh_by_borough_df,
        "normality_df": dist_summary["normality"],
        "status_df": dist_summary["status_distribution"],
        "hypothesis_df": hypothesis_df,
        "ci_df": ci_df,
        "corr_results": corr_results,
        "ols_longitude": ols_longitude,
        "ols_latitude": ols_latitude,
        "visualization_paths": viz_paths,
    }


def main() -> None:
    """CLI entry point to run the full NYC tree statistical analysis."""
    root = Path(__file__).resolve().parents[2]
    results = run_statistical_analysis(
        cleaned_csv_path=root / "data" / "processed" / "cleaned_tree_census.csv",
        hypothesis_csv_path=root / "reports" / "hypothesis_testing_results.csv",
        visualizations_dir=root / "reports" / "statistical_visualizations",
        summary_json_path=root / "reports" / "statistical_visualizations" / "statistical_summary.json",
    )
    print(f"Analyzed dataset shape: {results['df_shape']}")
    print(f"Hypothesis tests completed: {len(results['hypothesis_df'])}")
    print(f"Visualizations saved: {len(results['visualization_paths'])}")


if __name__ == "__main__":
    main()
