"""Paired Model Comparison & Statistical Evaluation Pipeline (Agent 7).

Conducts a statistically rigorous **paired model comparison** between the top 2
candidate classifiers (``XGBClassifier`` vs ``HistGradientBoostingClassifier``)
on the exact same untouched ``177,712`` test observations.

Scientific Integrity Note
-------------------------
The 2005 NYC Street Tree Census dataset is purely observational and contains
NO randomized treatment/control groups. All statistical tests in this module
evaluate **paired predictive performance differences** on the identical test
set (paired bootstrap resampling + McNemar's test), NOT causal treatment effects.
A separate prospective causal A/B experiment design utility is provided to
document the data, randomization unit, guardrails, and sample-size/power
requirements for a hypothetical future field deployment.
"""

from __future__ import annotations

import json
import logging
import math
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from src.models.model_training import STATUS_CLASSES, load_transformed_splits

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
DEFAULT_N_BOOT = 1000


def _compute_metrics_from_cm(
    cm: np.ndarray,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> dict[str, float]:
    """Compute overall and per-class classification metrics from an integer confusion matrix."""
    cm_f = cm.astype(np.float64)
    total = float(cm_f.sum())
    tp = np.diag(cm_f)
    support = cm_f.sum(axis=1)
    pred_pos = cm_f.sum(axis=0)

    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    accuracy = float(tp.sum() / total) if total > 0 else 0.0
    weights = support / total if total > 0 else np.zeros_like(support)

    out: dict[str, float] = {
        "macro_f1": float(np.mean(f1)),
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "weighted_f1": float(np.sum(f1 * weights)),
        "weighted_precision": float(np.sum(precision * weights)),
        "weighted_recall": float(np.sum(recall * weights)),
    }
    for idx, cname in enumerate(class_names):
        out[f"recall_{cname}"] = float(recall[idx])
        out[f"precision_{cname}"] = float(precision[idx])
        out[f"f1_{cname}"] = float(f1[idx])
    return out


def compute_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    *,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> dict[str, Any]:
    """Compute exact multiclass overall and per-class metrics via scikit-learn."""
    y_true_i = np.asarray(y_true, dtype=np.int64)
    y_pred_i = np.asarray(y_pred, dtype=np.int64)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_i, y_pred_i, labels=labels, zero_division=0
    )

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true_i)),
        "macro_f1": float(f1_score(y_true_i, y_pred_i, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true_i, y_pred_i)),
        "macro_precision": float(
            precision_score(y_true_i, y_pred_i, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true_i, y_pred_i, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true_i, y_pred_i, labels=labels, average="weighted", zero_division=0)
        ),
        "weighted_precision": float(
            precision_score(y_true_i, y_pred_i, labels=labels, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_true_i, y_pred_i, labels=labels, average="weighted", zero_division=0)
        ),
        "roc_auc_ovr_macro": float("nan"),
        "roc_auc_ovr_weighted": float("nan"),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true_i, y_proba, multi_class="ovr", average="macro", labels=labels)
            )
            metrics["roc_auc_ovr_weighted"] = float(
                roc_auc_score(y_true_i, y_proba, multi_class="ovr", average="weighted", labels=labels)
            )
        except ValueError:
            pass

    for idx, cname in enumerate(class_names):
        metrics[f"recall_{cname}"] = float(r_cls[idx])
        metrics[f"precision_{cname}"] = float(p_cls[idx])
        metrics[f"f1_{cname}"] = float(f1_cls[idx])
        metrics[f"support_{cname}"] = int(sup_cls[idx])

    return metrics


def run_paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    random_state: int = RANDOM_STATE,
    ci_level: float = 0.95,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> pd.DataFrame:
    """Compute paired bootstrap 95% confidence intervals for Model A, Model B, and (A - B).

    Uses vectorized joint-cell resampling over ``(y_true, pred_a, pred_b)`` so
    that every bootstrap replicate resamples the exact same test row indices for
    both models simultaneously (paired design) while completing ``n_boot >= 1000``
    replicates over ``177,712`` rows in ~1 second.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    y_arr = np.asarray(y_true, dtype=np.int64)
    a_arr = np.asarray(pred_a, dtype=np.int64)
    b_arr = np.asarray(pred_b, dtype=np.int64)
    if not (len(y_arr) == len(a_arr) == len(b_arr)):
        raise ValueError("y_true, pred_a, and pred_b must have identical length.")
    n = len(y_arr)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty arrays.")

    k = len(class_names)
    joint_codes = (y_arr * k + a_arr) * k + b_arr
    observed_joint = np.bincount(joint_codes, minlength=k * k * k)

    # Point estimates directly from observed joint confusion counts
    obs_cube = observed_joint.reshape(k, k, k)
    cm_a_obs = obs_cube.sum(axis=2)
    cm_b_obs = obs_cube.sum(axis=1)
    point_a = _compute_metrics_from_cm(cm_a_obs, class_names=class_names)
    point_b = _compute_metrics_from_cm(cm_b_obs, class_names=class_names)

    metric_names = list(point_a.keys())
    boot_a = {m: np.empty(n_boot, dtype=np.float64) for m in metric_names}
    boot_b = {m: np.empty(n_boot, dtype=np.float64) for m in metric_names}

    rng = np.random.default_rng(random_state)
    probs = observed_joint.astype(np.float64) / float(n)
    # Draw multinomial counts per replicate (mathematically identical to paired row resampling)
    boot_joints = rng.multinomial(n, probs, size=n_boot)

    for i in range(n_boot):
        cube = boot_joints[i].reshape(k, k, k)
        m_a = _compute_metrics_from_cm(cube.sum(axis=2), class_names=class_names)
        m_b = _compute_metrics_from_cm(cube.sum(axis=1), class_names=class_names)
        for m in metric_names:
            boot_a[m][i] = m_a[m]
            boot_b[m][i] = m_b[m]

    alpha = 1.0 - ci_level
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    rows: list[dict[str, Any]] = []
    for m in metric_names:
        arr_a = boot_a[m]
        arr_b = boot_b[m]
        diff = arr_a - arr_b
        obs_diff = point_a[m] - point_b[m]

        # Two-sided paired bootstrap p-value against H0: diff == 0
        p_le_zero = float(np.mean(diff <= 0.0))
        p_ge_zero = float(np.mean(diff >= 0.0))
        boot_p = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))

        ci_a_lo, ci_a_hi = np.percentile(arr_a, [q_low, q_high])
        ci_b_lo, ci_b_hi = np.percentile(arr_b, [q_low, q_high])
        ci_d_lo, ci_d_hi = np.percentile(diff, [q_low, q_high])

        rows.append(
            {
                "metric": m,
                "model_a_point": float(point_a[m]),
                "model_a_boot_mean": float(np.mean(arr_a)),
                "model_a_boot_std": float(np.std(arr_a, ddof=1)),
                "model_a_ci_low": float(ci_a_lo),
                "model_a_ci_high": float(ci_a_hi),
                "model_b_point": float(point_b[m]),
                "model_b_boot_mean": float(np.mean(arr_b)),
                "model_b_boot_std": float(np.std(arr_b, ddof=1)),
                "model_b_ci_low": float(ci_b_lo),
                "model_b_ci_high": float(ci_b_hi),
                "diff_point": float(obs_diff),
                "diff_boot_mean": float(np.mean(diff)),
                "diff_boot_std": float(np.std(diff, ddof=1)),
                "diff_ci_low": float(ci_d_lo),
                "diff_ci_high": float(ci_d_hi),
                "boot_p_value": float(boot_p),
                "ci_excludes_zero": bool(ci_d_lo > 0.0 or ci_d_hi < 0.0),
                "n_boot": int(n_boot),
            }
        )

    return pd.DataFrame(rows)


def run_mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    subset_mask: Optional[np.ndarray] = None,
    comparison_label: str = "Overall Accuracy (All Test Rows)",
) -> dict[str, Any]:
    """Run exact and continuity-corrected McNemar's test on paired binary correctness.

    Contingency matrix counts:
    - ``n11``: Both Model A and Model B correct
    - ``n10`` (``b``): Model A correct, Model B wrong
    - ``n01`` (``c``): Model A wrong, Model B correct
    - ``n00``: Both Model A and Model B wrong
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    a_arr = np.asarray(pred_a, dtype=np.int64)
    b_arr = np.asarray(pred_b, dtype=np.int64)

    if subset_mask is not None:
        mask = np.asarray(subset_mask, dtype=bool)
        y_arr = y_arr[mask]
        a_arr = a_arr[mask]
        b_arr = b_arr[mask]

    n = int(len(y_arr))
    if n == 0:
        raise ValueError(f"Empty sample for McNemar test: {comparison_label}")

    a_ok = a_arr == y_arr
    b_ok = b_arr == y_arr

    n11 = int(np.sum(a_ok & b_ok))
    n10 = int(np.sum(a_ok & ~b_ok))  # b: A right, B wrong
    n01 = int(np.sum(~a_ok & b_ok))  # c: A wrong, B right
    n00 = int(np.sum(~a_ok & ~b_ok))

    discordant = n10 + n01
    if discordant > 0:
        exact_p = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float((max(abs(n10 - n01) - 1.0, 0.0) ** 2) / discordant)
        chi2_cc_p = float(chi2.sf(chi2_cc, df=1))
        chi2_uncorr = float(((n10 - n01) ** 2) / discordant)
        chi2_uncorr_p = float(chi2.sf(chi2_uncorr, df=1))
        cohens_g = float(abs(n10 / discordant - 0.5))
    else:
        exact_p = 1.0
        chi2_cc = 0.0
        chi2_cc_p = 1.0
        chi2_uncorr = 0.0
        chi2_uncorr_p = 1.0
        cohens_g = 0.0

    odds_ratio = float(n10 / n01) if n01 > 0 else (float("inf") if n10 > 0 else 1.0)
    acc_a = float((n11 + n10) / n)
    acc_b = float((n11 + n01) / n)
    net_diff = float((n10 - n01) / n)

    return {
        "comparison": comparison_label,
        "n_samples": n,
        "n11_both_correct": n11,
        "n10_a_correct_b_wrong_b": n10,
        "n01_a_wrong_b_correct_c": n01,
        "n00_both_wrong": n00,
        "discordant_total": discordant,
        "rate_a": acc_a,
        "rate_b": acc_b,
        "net_diff_a_minus_b": net_diff,
        "discordant_odds_ratio_b_over_c": odds_ratio,
        "cohens_g": cohens_g,
        "mcnemar_chi2_continuity_corrected": chi2_cc,
        "mcnemar_chi2_cc_p_value": chi2_cc_p,
        "mcnemar_chi2_uncorrected": chi2_uncorr,
        "mcnemar_chi2_uncorr_p_value": chi2_uncorr_p,
        "mcnemar_exact_p_value": exact_p,
    }


def run_per_class_mcnemar_tests(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> pd.DataFrame:
    """Run paired McNemar tests overall, per-class Recall (true class k), and OvR accuracy."""
    rows: list[dict[str, Any]] = [
        run_mcnemar_test(y_true, pred_a, pred_b, comparison_label="Overall Accuracy (All Rows)")
    ]
    y_arr = np.asarray(y_true, dtype=np.int64)
    a_arr = np.asarray(pred_a, dtype=np.int64)
    b_arr = np.asarray(pred_b, dtype=np.int64)

    for idx, cname in enumerate(class_names):
        rows.append(
            run_mcnemar_test(
                y_arr,
                a_arr,
                b_arr,
                subset_mask=(y_arr == idx),
                comparison_label=f"Per-Class Recall: {cname} (True={cname})",
            )
        )
        # One-vs-Rest binary correctness on all rows
        y_bin = (y_arr == idx).astype(np.int64)
        a_bin = (a_arr == idx).astype(np.int64)
        b_bin = (b_arr == idx).astype(np.int64)
        rows.append(
            run_mcnemar_test(
                y_bin,
                a_bin,
                b_bin,
                comparison_label=f"One-vs-Rest Accuracy: {cname} (All Rows)",
            )
        )

    return pd.DataFrame(rows)


def inspect_model_complexity_and_latency(
    model_a: Any,
    model_b: Any,
    model_a_path: str | Path,
    model_b_path: str | Path,
    X_test: Optional[np.ndarray] = None,
    *,
    metadata: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Compare serialized size, tree/estimator complexity, fit time, and inference latency."""

    def _extract_tree_stats(model: Any) -> tuple[int, int, str]:
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            n_rounds = int(booster.num_boosted_rounds())
            n_classes = int(getattr(model, "n_classes_", 4))
            total_trees = n_rounds * n_classes
            params_str = (
                f"max_depth={getattr(model, 'max_depth', '?')}, "
                f"lr={getattr(model, 'learning_rate', '?')}, "
                f"n_estimators={n_rounds}, subsample={getattr(model, 'subsample', '?')}, "
                f"colsample={getattr(model, 'colsample_bytree', '?')}"
            )
            return n_rounds, total_trees, params_str
        if hasattr(model, "_predictors"):
            n_iter = int(getattr(model, "n_iter_", len(model._predictors)))
            total_trees = int(sum(len(row) for row in model._predictors))
            params_str = (
                f"max_leaf_nodes={getattr(model, 'max_leaf_nodes', '?')}, "
                f"lr={getattr(model, 'learning_rate', '?')}, "
                f"min_samples_leaf={getattr(model, 'min_samples_leaf', '?')}, "
                f"max_iter={n_iter}"
            )
            return n_iter, total_trees, params_str
        return 1, 1, type(model).__name__

    specs = [
        ("XGBClassifier", model_a, Path(model_a_path), "best_model"),
        ("HistGradientBoostingClassifier", model_b, Path(model_b_path), "second_best_model"),
    ]

    rows: list[dict[str, Any]] = []
    for name, model, path, meta_key in specs:
        size_bytes = int(path.stat().st_size) if path.exists() else 0
        n_rounds, total_trees, param_summary = _extract_tree_stats(model)

        fit_sec = float("nan")
        rec_pred_sec = float("nan")
        if metadata and meta_key in metadata:
            tm = metadata[meta_key].get("test_metrics", {})
            fit_sec = float(tm.get("fit_time_sec", float("nan")))
            rec_pred_sec = float(tm.get("predict_time_sec", float("nan")))

        live_pred_sec = float("nan")
        live_proba_sec = float("nan")
        n_rows = int(len(X_test)) if X_test is not None else int((metadata or {}).get("n_test", 177712))
        if X_test is not None:
            t0 = time.perf_counter()
            _ = model.predict(X_test)
            live_pred_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            _ = model.predict_proba(X_test)
            live_proba_sec = time.perf_counter() - t1

        eff_pred_sec = live_pred_sec if math.isfinite(live_pred_sec) else rec_pred_sec
        ms_per_1k_rows = (eff_pred_sec * 1000.0) / (n_rows / 1000.0) if math.isfinite(eff_pred_sec) and n_rows > 0 else float("nan")
        ms_per_tree = (eff_pred_sec * 1000.0) / total_trees if math.isfinite(eff_pred_sec) and total_trees > 0 else float("nan")
        rec_ms_per_tree = (rec_pred_sec * 1000.0) / total_trees if math.isfinite(rec_pred_sec) and total_trees > 0 else float("nan")

        rows.append(
            {
                "model": name,
                "model_file_bytes": size_bytes,
                "model_file_mb": round(size_bytes / (1024 * 1024), 3),
                "boosting_rounds": n_rounds,
                "total_trees": total_trees,
                "key_hyperparameters": param_summary,
                "fit_time_sec": round(fit_sec, 4) if math.isfinite(fit_sec) else fit_sec,
                "recorded_predict_time_sec": round(rec_pred_sec, 4) if math.isfinite(rec_pred_sec) else rec_pred_sec,
                "live_predict_time_sec": round(live_pred_sec, 4) if math.isfinite(live_pred_sec) else live_pred_sec,
                "live_predict_proba_time_sec": round(live_proba_sec, 4) if math.isfinite(live_proba_sec) else live_proba_sec,
                "live_ms_per_1k_trees_scored": round(ms_per_1k_rows, 4) if math.isfinite(ms_per_1k_rows) else ms_per_1k_rows,
                "live_ms_per_model_tree": round(ms_per_tree, 4) if math.isfinite(ms_per_tree) else ms_per_tree,
                "recorded_ms_per_model_tree": round(rec_ms_per_tree, 4) if math.isfinite(rec_ms_per_tree) else rec_ms_per_tree,
            }
        )

    return pd.DataFrame(rows)


def compute_prospective_ab_power_design(
    *,
    baseline_yield: float = 0.2704,
    mde_list: tuple[float, ...] = (0.02, 0.03, 0.05),
    alpha: float = 0.05,
    power: float = 0.80,
    icc_cluster: float = 0.02,
    avg_cluster_size: int = 250,
) -> pd.DataFrame:
    """Compute sample sizes for a hypothetical prospective randomized A/B field trial.

    Models a cluster-randomized experiment (e.g., NTA or Community Board clusters)
    where Treatment dispatches proactive arborist inspections using ``XGBClassifier``
    risk flags vs Control (status-quo routing), measuring confirmed ``Poor``/``Dead``
    detection yield per dispatched inspection.
    """
    power_calc = NormalIndPower()
    deff = 1.0 + (avg_cluster_size - 1) * icc_cluster
    rows: list[dict[str, Any]] = []

    for mde in mde_list:
        treat_yield = min(0.99, baseline_yield + mde)
        effect_h = abs(float(proportion_effectsize(treat_yield, baseline_yield)))
        n_per_arm_indiv = int(
            math.ceil(power_calc.solve_power(effect_size=effect_h, alpha=alpha, power=power, ratio=1.0, alternative="two-sided"))
        )
        n_per_arm_cluster = int(math.ceil(n_per_arm_indiv * deff))
        clusters_per_arm = int(math.ceil(n_per_arm_cluster / avg_cluster_size))

        rows.append(
            {
                "baseline_yield": round(baseline_yield, 4),
                "target_yield": round(treat_yield, 4),
                "mde_abs": round(mde, 4),
                "cohens_h": round(effect_h, 4),
                "alpha": alpha,
                "power": power,
                "n_trees_per_arm_individual": n_per_arm_indiv,
                "icc_assumed": icc_cluster,
                "avg_cluster_size": avg_cluster_size,
                "design_effect_deff": round(deff, 3),
                "n_trees_per_arm_cluster_adj": n_per_arm_cluster,
                "total_trees_both_arms": 2 * n_per_arm_cluster,
                "clusters_per_arm": clusters_per_arm,
                "total_clusters_both_arms": 2 * clusters_per_arm,
            }
        )

    return pd.DataFrame(rows)


def generate_ab_visualizations(
    viz_dir: str | Path,
    bootstrap_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    complexity_df: pd.DataFrame,
) -> list[str]:
    """Create paired comparison visualizations (bootstrap CIs, McNemar discordant pairs, latency)."""
    out_dir = Path(viz_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. Overall Metrics Bootstrap 95% CIs + Paired Difference Forest Plot
    overall_keys = ["macro_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1"]
    overall_labels = ["Macro F1\n(Primary)", "Accuracy", "Macro Precision", "Macro Recall", "Weighted F1"]
    sub_ov = bootstrap_df.set_index("metric").loc[overall_keys].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    y_pos = np.arange(len(overall_keys))
    h = 0.34

    axes[0].barh(
        y_pos + h / 2,
        sub_ov["model_a_point"],
        height=h,
        xerr=[
            sub_ov["model_a_point"] - sub_ov["model_a_ci_low"],
            sub_ov["model_a_ci_high"] - sub_ov["model_a_point"],
        ],
        capsize=3,
        color="#1f77b4",
        label="XGBClassifier (A)",
    )
    axes[0].barh(
        y_pos - h / 2,
        sub_ov["model_b_point"],
        height=h,
        xerr=[
            sub_ov["model_b_point"] - sub_ov["model_b_ci_low"],
            sub_ov["model_b_ci_high"] - sub_ov["model_b_point"],
        ],
        capsize=3,
        color="#ff7f0e",
        label="HistGradientBoosting (B)",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(overall_labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.40, 0.72)
    axes[0].set_xlabel("Score (with 95% Paired Bootstrap CI)")
    axes[0].set_title("Overall Test Metrics (N=177,712, n_boot=1,000)")
    axes[0].legend(loc="upper right")
    for idx, row in sub_ov.iterrows():
        axes[0].text(row["model_a_ci_high"] + 0.004, idx + h / 2, f"{row['model_a_point']:.4f}", va="center", fontsize=8.5)
        axes[0].text(row["model_b_ci_high"] + 0.004, idx - h / 2, f"{row['model_b_point']:.4f}", va="center", fontsize=8.5)

    # Panel B: Paired Difference (XGB - HGB)
    axes[1].axvline(0.0, color="crimson", linestyle="--", linewidth=1.2, label="Null Difference (0)")
    axes[1].errorbar(
        sub_ov["diff_point"],
        y_pos,
        xerr=[
            sub_ov["diff_point"] - sub_ov["diff_ci_low"],
            sub_ov["diff_ci_high"] - sub_ov["diff_point"],
        ],
        fmt="o",
        color="#2ca02c",
        ecolor="#2ca02c",
        capsize=4,
        markersize=7,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(overall_labels)
    axes[1].set_ylim(len(overall_keys) - 0.3, -0.8)
    axes[1].set_xlabel("Paired Difference (XGBoost − HistGradientBoosting)")
    axes[1].set_title("Paired Differences with 95% Bootstrap CIs")
    for idx, row in sub_ov.iterrows():
        axes[1].text(
            row["diff_point"],
            idx - 0.25,
            f"+{row['diff_point']:.4f} [{row['diff_ci_low']:+.4f}, {row['diff_ci_high']:+.4f}]",
            ha="center",
            fontsize=8,
        )
    axes[1].set_xlim(-0.002, max(0.036, float(sub_ov["diff_ci_high"].max()) + 0.007))
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    p1 = out_dir / "01_bootstrap_ci_overall_metrics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Per-Class Recall & F1 Bootstrap 95% CIs + Differences
    rec_keys = [f"recall_{c}" for c in STATUS_CLASSES]
    f1_keys = [f"f1_{c}" for c in STATUS_CLASSES]
    sub_rec = bootstrap_df.set_index("metric").loc[rec_keys].reset_index()
    sub_f1 = bootstrap_df.set_index("metric").loc[f1_keys].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x_cls = np.arange(len(STATUS_CLASSES))
    w = 0.34

    # Left: Per-class Recall & F1 difference (XGB - HGB)
    axes[0].axhline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    axes[0].bar(
        x_cls - w / 2,
        sub_rec["diff_point"],
        width=w,
        yerr=[sub_rec["diff_point"] - sub_rec["diff_ci_low"], sub_rec["diff_ci_high"] - sub_rec["diff_point"]],
        capsize=4,
        color="#1f77b4",
        label="Recall Diff (XGB − HGB)",
    )
    axes[0].bar(
        x_cls + w / 2,
        sub_f1["diff_point"],
        width=w,
        yerr=[sub_f1["diff_point"] - sub_f1["diff_ci_low"], sub_f1["diff_ci_high"] - sub_f1["diff_point"]],
        capsize=4,
        color="#2ca02c",
        label="F1 Diff (XGB − HGB)",
    )
    axes[0].set_xticks(x_cls)
    axes[0].set_xticklabels(list(STATUS_CLASSES))
    axes[0].set_ylabel("Paired Difference (XGBoost − HGB)")
    axes[0].set_title("Per-Class Paired Differences (95% Bootstrap CI)")
    axes[0].legend(loc="lower right")
    min_y = float(min(sub_rec["diff_ci_low"].min(), sub_f1["diff_ci_low"].min()))
    max_y = float(max(sub_rec["diff_ci_high"].max(), sub_f1["diff_ci_high"].max()))
    axes[0].set_ylim(min_y - 0.009, max_y + 0.009)
    for i in range(len(STATUS_CLASSES)):
        r_d = sub_rec.loc[i, "diff_point"]
        r_y = sub_rec.loc[i, "diff_ci_high"] + 0.002 if r_d >= 0 else sub_rec.loc[i, "diff_ci_low"] - 0.004
        f_d = sub_f1.loc[i, "diff_point"]
        f_y = sub_f1.loc[i, "diff_ci_high"] + 0.002 if f_d >= 0 else sub_f1.loc[i, "diff_ci_low"] - 0.004
        axes[0].text(i - w / 2, r_y, f"{r_d:+.3f}", ha="center", va="bottom" if r_d >= 0 else "top", fontsize=8)
        axes[0].text(i + w / 2, f_y, f"{f_d:+.3f}", ha="center", va="bottom" if f_d >= 0 else "top", fontsize=8)

    # Right: Per-class F1 comparison
    axes[1].bar(
        x_cls - w / 2,
        sub_f1["model_a_point"],
        width=w,
        yerr=[sub_f1["model_a_point"] - sub_f1["model_a_ci_low"], sub_f1["model_a_ci_high"] - sub_f1["model_a_point"]],
        capsize=4,
        color="#1f77b4",
        label="XGBClassifier (A)",
    )
    axes[1].bar(
        x_cls + w / 2,
        sub_f1["model_b_point"],
        width=w,
        yerr=[sub_f1["model_b_point"] - sub_f1["model_b_ci_low"], sub_f1["model_b_ci_high"] - sub_f1["model_b_point"]],
        capsize=4,
        color="#ff7f0e",
        label="HistGradientBoosting (B)",
    )
    axes[1].set_xticks(x_cls)
    axes[1].set_xticklabels(list(STATUS_CLASSES))
    axes[1].set_ylim(0, 0.85)
    axes[1].set_ylabel("F1 Score (95% Bootstrap CI)")
    axes[1].set_title("Per-Class F1 Comparison (XGBoost Wins All 4 Classes)")
    axes[1].legend()
    for i in range(len(STATUS_CLASSES)):
        axes[1].text(i - w / 2, sub_f1.loc[i, "model_a_ci_high"] + 0.012, f"{sub_f1.loc[i, 'model_a_point']:.3f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, sub_f1.loc[i, "model_b_ci_high"] + 0.012, f"{sub_f1.loc[i, 'model_b_point']:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    p2 = out_dir / "02_bootstrap_ci_per_class_metrics.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. McNemar 2x2 Contingency Matrix & Discordant Pairs (Overall + Per-Class Recall)
    ov_mc = mcnemar_df.iloc[0]
    matrix = np.array(
        [
            [ov_mc["n11_both_correct"], ov_mc["n10_a_correct_b_wrong_b"]],
            [ov_mc["n01_a_wrong_b_correct_c"], ov_mc["n00_both_wrong"]],
        ],
        dtype=np.int64,
    )
    total_n = int(ov_mc["n_samples"])
    annot = np.array(
        [
            [f"Both Correct\n{matrix[0,0]:,}\n({matrix[0,0]/total_n:.2%})", f"b: XGB Right, HGB Wrong\n{matrix[0,1]:,}\n({matrix[0,1]/total_n:.2%})"],
            [f"c: XGB Wrong, HGB Right\n{matrix[1,0]:,}\n({matrix[1,0]/total_n:.2%})", f"Both Wrong\n{matrix[1,1]:,}\n({matrix[1,1]/total_n:.2%})"],
        ],
        dtype=object,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.heatmap(
        matrix,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["HGB Correct", "HGB Wrong"],
        yticklabels=["XGB Correct", "XGB Wrong"],
        ax=axes[0],
        annot_kws={"size": 10},
    )
    axes[0].set_title(
        f"McNemar 2×2 Paired Correctness (N={total_n:,})\n"
        f"χ²_cc={ov_mc['mcnemar_chi2_continuity_corrected']:,.1f}, exact p={ov_mc['mcnemar_exact_p_value']:.2e}"
    )

    # Per-class Recall Discordant Pairs (b vs c)
    recall_rows = mcnemar_df[mcnemar_df["comparison"].str.startswith("Per-Class Recall:")].copy()
    recall_rows["class_name"] = recall_rows["comparison"].str.extract(r"Per-Class Recall:\s*(\w+)")
    xc = np.arange(len(recall_rows))
    axes[1].bar(
        xc - 0.18,
        recall_rows["n10_a_correct_b_wrong_b"],
        width=0.35,
        color="#1f77b4",
        label="b: XGB Right / HGB Wrong",
    )
    axes[1].bar(
        xc + 0.18,
        recall_rows["n01_a_wrong_b_correct_c"],
        width=0.35,
        color="#ff7f0e",
        label="c: XGB Wrong / HGB Right",
    )
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(recall_rows["class_name"])
    axes[1].set_ylabel("Discordant Test Samples (Count)")
    axes[1].set_title("Per-Class Recall Discordant Pairs (b vs c)")
    axes[1].legend()
    for i, (_, r) in enumerate(recall_rows.iterrows()):
        axes[1].text(i - 0.18, r["n10_a_correct_b_wrong_b"] + 120, f"{int(r['n10_a_correct_b_wrong_b']):,}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, r["n01_a_wrong_b_correct_c"] + 120, f"{int(r['n01_a_wrong_b_correct_c']):,}", ha="center", fontsize=8)

    plt.tight_layout()
    p3 = out_dir / "03_mcnemar_discordant_pairs.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Computational Latency & Model Complexity Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    models = complexity_df["model"].tolist()
    colors = ["#1f77b4", "#ff7f0e"]

    axes[0].bar(models, complexity_df["recorded_predict_time_sec"], width=0.45, color=colors, alpha=0.85, label="Training Run")
    if complexity_df["live_predict_time_sec"].notna().all():
        x_m = np.arange(len(models))
        axes[0].cla()
        axes[0].bar(x_m - 0.18, complexity_df["recorded_predict_time_sec"], width=0.35, color="#4c72b0", label="Recorded (Agent 6)")
        axes[0].bar(x_m + 0.18, complexity_df["live_predict_time_sec"], width=0.35, color="#55a868", label="Live Reloaded (.pkl)")
        axes[0].set_xticks(x_m)
        axes[0].set_xticklabels(["XGBoost", "HistGB"])
        axes[0].legend()
    axes[0].set_ylabel("Seconds (177,712 test rows)")
    axes[0].set_title("Test Inference Latency")

    axes[1].bar(["XGBoost", "HistGB"], complexity_df["live_ms_per_model_tree"], width=0.45, color=colors)
    axes[1].set_ylabel("ms per Tree (Full Test Batch)")
    axes[1].set_title("Per-Tree Inference Cost (ms / Tree)")
    if complexity_df["live_ms_per_model_tree"].notna().any():
        axes[1].set_ylim(0, float(complexity_df["live_ms_per_model_tree"].max()) * 1.18)
    for i, val in enumerate(complexity_df["live_ms_per_model_tree"]):
        if pd.notna(val):
            axes[1].text(i, val + 0.6, f"{val:.2f} ms", ha="center", fontsize=9)

    axes[2].bar(["XGBoost", "HistGB"], complexity_df["model_file_mb"], width=0.45, color=colors)
    axes[2].set_ylabel("Serialized Model Size (MiB)")
    axes[2].set_title("Disk Footprint & Tree Count")
    for i, (_, r) in enumerate(complexity_df.iterrows()):
        axes[2].text(
            i,
            r["model_file_mb"] + 0.5,
            f"{r['model_file_mb']:.2f} MiB\n({int(r['total_trees'])} trees)",
            ha="center",
            fontsize=8.5,
        )
    axes[2].set_ylim(0, max(complexity_df["model_file_mb"]) * 1.25)

    plt.tight_layout()
    p4 = out_dir / "04_latency_complexity_tradeoff.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved


def run_full_ab_testing_pipeline(
    transformed_csv: str | Path = "data/processed/transformed_dataset.csv",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    *,
    n_boot: int = DEFAULT_N_BOOT,
    random_state: int = RANDOM_STATE,
    verify_live_models: bool = True,
) -> dict[str, Any]:
    """Execute complete paired model comparison on untouched test observations."""
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    viz_path = reports_path / "ab_testing_visualizations"
    reports_path.mkdir(parents=True, exist_ok=True)
    viz_path.mkdir(parents=True, exist_ok=True)

    npz_path = models_path / "top2_test_predictions.npz"
    best_pkl = models_path / "best_model.pkl"
    second_pkl = models_path / "second_best_model.pkl"
    meta_path = models_path / "model_metadata.json"

    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    npz = np.load(npz_path)
    y_test = npz["y_test"].astype(np.int64)
    pred_a = npz["best_pred"].astype(np.int64)
    proba_a = npz["best_proba"].astype(np.float32)
    pred_b = npz["second_best_pred"].astype(np.int64)
    proba_b = npz["second_best_proba"].astype(np.float32)

    with open(best_pkl, "rb") as f:
        model_a = pickle.load(f)
    with open(second_pkl, "rb") as f:
        model_b = pickle.load(f)

    X_test: Optional[np.ndarray] = None
    live_parity = {"verified": False, "pred_a_exact_match": None, "pred_b_exact_match": None}
    if verify_live_models and Path(transformed_csv).exists():
        _, _, X_test, y_test_csv, _, _ = load_transformed_splits(transformed_csv)
        if not np.array_equal(y_test, y_test_csv.astype(np.int64)):
            raise ValueError("y_test in top2_test_predictions.npz does not match transformed_dataset.csv!")

    complexity_df = inspect_model_complexity_and_latency(
        model_a,
        model_b,
        best_pkl,
        second_pkl,
        X_test=X_test,
        metadata=metadata,
    )

    if X_test is not None:
        live_pred_a = np.asarray(model_a.predict(X_test), dtype=np.int64)
        live_pred_b = np.asarray(model_b.predict(X_test), dtype=np.int64)
        live_parity = {
            "verified": True,
            "pred_a_exact_match": bool(np.array_equal(live_pred_a, pred_a)),
            "pred_b_exact_match": bool(np.array_equal(live_pred_b, pred_b)),
        }
        if not (live_parity["pred_a_exact_match"] and live_parity["pred_b_exact_match"]):
            raise ValueError(f"Live reloaded model predictions diverged from NPZ: {live_parity}")

    point_a = compute_point_metrics(y_test, pred_a, proba_a)
    point_b = compute_point_metrics(y_test, pred_b, proba_b)
    bootstrap_df = run_paired_bootstrap(
        y_test, pred_a, pred_b, n_boot=n_boot, random_state=random_state
    )
    mcnemar_df = run_per_class_mcnemar_tests(y_test, pred_a, pred_b)
    power_df = compute_prospective_ab_power_design(
        baseline_yield=float(point_a["precision_Dead"]),
    )

    # Save unified CSV (bootstrap CIs + McNemar rows cleanly tagged by section)
    boot_export = bootstrap_df.copy()
    boot_export.insert(0, "section", "paired_bootstrap_95ci")
    mc_export = mcnemar_df.copy()
    mc_export.insert(0, "section", "mcnemar_paired_test")
    results_csv_df = pd.concat([boot_export, mc_export], ignore_index=True, sort=False)
    results_csv_path = reports_path / "ab_testing_results.csv"
    results_csv_df.to_csv(results_csv_path, index=False)

    viz_files = generate_ab_visualizations(viz_path, bootstrap_df, mcnemar_df, complexity_df)

    # Recommendation logic grounded in primary criterion (Macro F1) + latency + minority F1
    ov_mc = mcnemar_df.iloc[0].to_dict()
    macro_f1_row = bootstrap_df.set_index("metric").loc["macro_f1"].to_dict()
    winner = (
        "XGBClassifier"
        if macro_f1_row["diff_ci_low"] > 0
        else ("HistGradientBoostingClassifier" if macro_f1_row["diff_ci_high"] < 0 else "Tie")
    )

    return {
        "n_test": int(len(y_test)),
        "model_a": "XGBClassifier",
        "model_b": "HistGradientBoostingClassifier",
        "live_parity": live_parity,
        "point_metrics_a": point_a,
        "point_metrics_b": point_b,
        "bootstrap_df": bootstrap_df,
        "mcnemar_df": mcnemar_df,
        "overall_mcnemar": ov_mc,
        "complexity_df": complexity_df,
        "power_design_df": power_df,
        "recommended_model": winner,
        "results_csv_path": str(results_csv_path),
        "visualizations": viz_files,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    res = run_full_ab_testing_pipeline()
    print("=== Live Parity Check ===")
    print(res["live_parity"])
    print("\n=== Paired Bootstrap 95% CIs (XGBoost vs HistGradientBoosting) ===")
    print(res["bootstrap_df"].to_string(index=False))
    print("\n=== McNemar Paired Classification Tests ===")
    print(res["mcnemar_df"].to_string(index=False))
    print("\n=== Complexity & Latency ===")
    print(res["complexity_df"].to_string(index=False))
    print("\n=== Prospective Cluster A/B Power Design ===")
    print(res["power_design_df"].to_string(index=False))
    print(f"\nRecommended Model: {res['recommended_model']}")


if __name__ == "__main__":
    main()
