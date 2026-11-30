"""Unit tests for src.evaluation.model_ab_testing on synthetic test predictions."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

from src.evaluation.model_ab_testing import (
    compute_point_metrics,
    compute_prospective_ab_power_design,
    inspect_model_complexity_and_latency,
    run_full_ab_testing_pipeline,
    run_mcnemar_test,
    run_paired_bootstrap,
    run_per_class_mcnemar_tests,
)
from src.models.model_training import STATUS_CLASSES


def _make_synthetic_predictions(n: int = 400, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_true = rng.choice([0, 1, 2, 3], size=n, p=[0.05, 0.25, 0.60, 0.10])
    pred_a = y_true.copy()
    pred_b = y_true.copy()

    # Model A has ~82% accuracy; Model B has ~70% accuracy
    flip_a = rng.random(n) < 0.18
    flip_b = rng.random(n) < 0.30
    pred_a[flip_a] = (y_true[flip_a] + 1) % 4
    pred_b[flip_b] = (y_true[flip_b] + 2) % 4
    return y_true, pred_a, pred_b


def test_paired_bootstrap_reproducibility_and_bounds() -> None:
    y_true, pred_a, pred_b = _make_synthetic_predictions(n=500, seed=42)
    pt_a = compute_point_metrics(y_true, pred_a)
    pt_b = compute_point_metrics(y_true, pred_b)

    df1 = run_paired_bootstrap(y_true, pred_a, pred_b, n_boot=1000, random_state=42)
    df2 = run_paired_bootstrap(y_true, pred_a, pred_b, n_boot=1000, random_state=42)
    pd.testing.assert_frame_equal(df1, df2)

    indexed = df1.set_index("metric")
    assert indexed.loc["macro_f1", "model_a_point"] == pytest.approx(pt_a["macro_f1"], abs=1e-12)
    assert indexed.loc["macro_f1", "model_b_point"] == pytest.approx(pt_b["macro_f1"], abs=1e-12)
    assert indexed.loc["accuracy", "diff_point"] == pytest.approx(pt_a["accuracy"] - pt_b["accuracy"], abs=1e-12)

    for _, row in df1.iterrows():
        assert row["model_a_ci_low"] <= row["model_a_point"] <= row["model_a_ci_high"]
        assert row["model_b_ci_low"] <= row["model_b_point"] <= row["model_b_ci_high"]
        assert row["diff_ci_low"] <= row["diff_point"] <= row["diff_ci_high"]

    assert bool(indexed.loc["macro_f1", "ci_excludes_zero"]) is True

    with pytest.raises(ValueError, match="n_boot"):
        run_paired_bootstrap(y_true, pred_a, pred_b, n_boot=0)
    with pytest.raises(ValueError, match="identical length"):
        run_paired_bootstrap(y_true[:-1], pred_a, pred_b, n_boot=100)


def test_mcnemar_exact_and_per_class() -> None:
    # Construct known discordant counts: n11=50, b=n10=25, c=n01=5, n00=20 (N=100)
    y = np.zeros(100, dtype=np.int64)
    pred_a = np.zeros(100, dtype=np.int64)
    pred_b = np.zeros(100, dtype=np.int64)
    pred_b[50:75] = 1  # b = 25 (A right, B wrong)
    pred_a[75:80] = 1  # c = 5 (A wrong, B right)
    pred_a[80:] = 1
    pred_b[80:] = 1  # both wrong = 20

    res = run_mcnemar_test(y, pred_a, pred_b)
    assert res["n_samples"] == 100
    assert res["n11_both_correct"] == 50
    assert res["n10_a_correct_b_wrong_b"] == 25
    assert res["n01_a_wrong_b_correct_c"] == 5
    assert res["n00_both_wrong"] == 20
    assert res["discordant_total"] == 30

    expected_p = binomtest(5, n=30, p=0.5, alternative="two-sided").pvalue
    expected_chi2_cc = ((abs(25 - 5) - 1) ** 2) / 30.0
    assert res["mcnemar_exact_p_value"] == pytest.approx(expected_p, abs=1e-12)
    assert res["mcnemar_chi2_continuity_corrected"] == pytest.approx(expected_chi2_cc, abs=1e-12)

    # Zero discordant edge case
    tie_res = run_mcnemar_test(y, pred_a, pred_a)
    assert tie_res["discordant_total"] == 0
    assert tie_res["mcnemar_exact_p_value"] == 1.0

    # Per-class table check (1 overall + 4 recall + 4 OvR = 9 rows)
    y_mc, pa_mc, pb_mc = _make_synthetic_predictions(n=300, seed=7)
    mc_df = run_per_class_mcnemar_tests(y_mc, pa_mc, pb_mc)
    assert len(mc_df) == 1 + 2 * len(STATUS_CLASSES)
    assert (
        mc_df["n11_both_correct"]
        + mc_df["n10_a_correct_b_wrong_b"]
        + mc_df["n01_a_wrong_b_correct_c"]
        + mc_df["n00_both_wrong"]
        == mc_df["n_samples"]
    ).all()


def test_prospective_power_design_monotonicity() -> None:
    power_df = compute_prospective_ab_power_design(
        baseline_yield=0.27, mde_list=(0.02, 0.04, 0.06), icc_cluster=0.02, avg_cluster_size=200
    )
    assert len(power_df) == 3
    assert (power_df["design_effect_deff"] > 1.0).all()
    assert power_df["n_trees_per_arm_cluster_adj"].is_monotonic_decreasing


def test_end_to_end_pipeline_with_synthetic_models(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_train, n_test, n_feat = 160, 120, 8
    X_all = rng.normal(0.0, 1.0, size=(n_train + n_test, n_feat)).astype(np.float32)
    y_all = rng.choice([0, 1, 2, 3], size=n_train + n_test, p=[0.10, 0.25, 0.50, 0.15]).astype(np.int8)
    # Inject clear signal into feature 0 and 1
    X_all[:, 0] += y_all * 1.2
    X_all[:, 1] -= (y_all == 0).astype(np.float32) * 2.0

    feat_names = [f"f_{i}" for i in range(n_feat)]
    df = pd.DataFrame(X_all, columns=feat_names)
    status_map = {i: s for i, s in enumerate(STATUS_CLASSES)}
    df["status"] = [status_map[int(v)] for v in y_all]
    df["status_ord"] = y_all
    df["status_label_enc"] = y_all
    df["split"] = ["train"] * n_train + ["test"] * n_test
    t_csv = tmp_path / "transformed_dataset.csv"
    df.to_csv(t_csv, index=False)

    X_tr, y_tr = X_all[:n_train], y_all[:n_train]
    X_te, y_te = X_all[n_train:], y_all[n_train:]

    model_a = XGBClassifier(n_estimators=10, max_depth=3, learning_rate=0.1, n_jobs=1, random_state=42)
    model_a.fit(X_tr, y_tr)
    model_b = HistGradientBoostingClassifier(max_iter=8, max_leaf_nodes=15, min_samples_leaf=5, random_state=42)
    model_b.fit(X_tr, y_tr)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    models_dir.mkdir()

    best_pkl = models_dir / "best_model.pkl"
    second_pkl = models_dir / "second_best_model.pkl"
    with open(best_pkl, "wb") as f:
        pickle.dump(model_a, f)
    with open(second_pkl, "wb") as f:
        pickle.dump(model_b, f)

    np.savez_compressed(
        models_dir / "top2_test_predictions.npz",
        y_test=y_te.astype(np.int8),
        best_pred=model_a.predict(X_te).astype(np.int8),
        best_proba=model_a.predict_proba(X_te).astype(np.float32),
        second_best_pred=model_b.predict(X_te).astype(np.int8),
        second_best_proba=model_b.predict_proba(X_te).astype(np.float32),
    )

    meta = {
        "n_test": n_test,
        "best_model": {"test_metrics": {"fit_time_sec": 1.2, "predict_time_sec": 0.05}},
        "second_best_model": {"test_metrics": {"fit_time_sec": 0.9, "predict_time_sec": 0.08}},
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    comp_df = inspect_model_complexity_and_latency(
        model_a, model_b, best_pkl, second_pkl, X_test=X_te, metadata=meta
    )
    assert comp_df["total_trees"].tolist() == [40, 32]
    assert (comp_df["live_predict_time_sec"] > 0).all()

    summary = run_full_ab_testing_pipeline(
        transformed_csv=t_csv,
        models_dir=models_dir,
        reports_dir=reports_dir,
        n_boot=200,
        random_state=42,
        verify_live_models=True,
    )
    assert summary["live_parity"]["verified"] is True
    assert summary["live_parity"]["pred_a_exact_match"] is True
    assert summary["live_parity"]["pred_b_exact_match"] is True
    assert (reports_dir / "ab_testing_results.csv").exists()
    assert len(summary["visualizations"]) == 4
    for vname in summary["visualizations"]:
        vpath = reports_dir / "ab_testing_visualizations" / vname
        assert vpath.exists() and vpath.stat().st_size > 0

    # Dummy fallback smoke check for non-tree estimator branch
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    dummy_df = inspect_model_complexity_and_latency(dummy, model_b, best_pkl, second_pkl)
    assert dummy_df.loc[0, "total_trees"] == 1
