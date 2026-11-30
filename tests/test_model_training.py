"""Unit tests for src.models.model_training using synthetic mini-datasets."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.model_training import (
    DBH_LEAKAGE_COLS,
    LINEAR_DROP_COLS,
    STATUS_CLASSES,
    build_logistic_regression_pipeline,
    evaluate_multiclass_predictions,
    load_cleaned_alignment_columns,
    load_transformed_splits,
    run_full_modeling_pipeline,
    run_secondary_dbh_regression,
    run_spatial_group_cv,
    tune_and_train_all_models,
)


def _make_synthetic_modeling_csvs(
    tmp_path: Path,
    *,
    n_train: int = 140,
    n_test: int = 60,
    seed: int = 42,
) -> tuple[Path, Path, list[str]]:
    """Create synthetic transformed_dataset.csv and aligned cleaned_tree_census.csv."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test

    # Include all LINEAR_DROP_COLS and DBH_LEAKAGE_COLS plus representative engineered features
    feature_cols = [
        "tree_dbh",
        "tree_dbh_group",
        "trunk_dmg_is_missing",
        "is_valid_lat_lon",
        "flag_tree_dbh_nonpositive",
        "flag_tree_dbh_outlier_iqr",
        "flag_tree_dbh_outlier_zscore",
        "flag_tree_dbh_capped",
        "dbh_borough_ratio",
        "dbh_species_ratio",
        "infra_issue_count",
        "sidewalk_issue_count",
        "latitude",
        "longitude",
        "dist_nyc_centroid_km",
        "spc_latin_freq",
        "spc_genus_freq",
        "spc_latin_grouped_idx",
        "spc_genus_grouped_idx",
        "ohe_boroname_Bronx",
        "ohe_boroname_Brooklyn",
        "ohe_boroname_Manhattan",
        "ohe_boroname_Staten_Island",
        "ohe_trunk_dmg_Cavity",
        "cen_year_is_2006",
    ]

    boros = np.tile(["Queens", "Brooklyn", "Bronx", "Manhattan", "Staten Island"], n_total // 5 + 1)[:n_total]
    rng.shuffle(boros)
    ntas = np.array([f"NTA_{i % 10}" for i in range(n_total)], dtype=object)

    raw_dbh = rng.uniform(2.0, 35.0, size=n_total).astype(np.float32)
    raw_dbh[0] = np.nan  # simulate non-positive/missing DBH excluded from regression

    # Generate class labels with enough samples per class for 5-fold CV and StratifiedShuffleSplit
    y_enc = np.array(
        [0] * (n_total // 10)
        + [1] * (n_total // 4)
        + [3] * (n_total // 5)
        + [2] * (n_total - (n_total // 10) - (n_total // 4) - (n_total // 5)),
        dtype=np.int8,
    )
    rng.shuffle(y_enc)

    status_map = {i: name for i, name in enumerate(STATUS_CLASSES)}
    ord_map = {"Dead": 0, "Poor": 1, "Good": 2, "Excellent": 3}

    # Signal correlated with class so classifiers and regression learn real signal
    signal = (y_enc.astype(np.float32) - 1.5) * 0.8
    data: dict[str, Any] = {
        "tree_dbh": ((raw_dbh - 12.0) / 8.0).astype(np.float32),
        "tree_dbh_group": rng.integers(0, 5, size=n_total, dtype=np.int8),
        "trunk_dmg_is_missing": (y_enc != 3).astype(np.int8),
        "is_valid_lat_lon": np.ones(n_total, dtype=np.int8),
        "flag_tree_dbh_nonpositive": np.isnan(raw_dbh).astype(np.int8),
        "flag_tree_dbh_outlier_iqr": np.zeros(n_total, dtype=np.int8),
        "flag_tree_dbh_outlier_zscore": np.zeros(n_total, dtype=np.int8),
        "flag_tree_dbh_capped": np.zeros(n_total, dtype=np.int8),
        "dbh_borough_ratio": (np.nan_to_num(raw_dbh, nan=11.0) / 12.0).astype(np.float32),
        "dbh_species_ratio": (np.nan_to_num(raw_dbh, nan=11.0) / 11.0).astype(np.float32),
        "infra_issue_count": (rng.normal(0.0, 1.0, size=n_total) - 0.3 * signal).astype(np.float32),
        "sidewalk_issue_count": ((np.nan_to_num(raw_dbh, nan=11.0) - 10.0) * 0.08 + rng.normal(0, 0.4, n_total)).astype(np.float32),
        "latitude": (rng.normal(0.0, 1.0, size=n_total)).astype(np.float32),
        "longitude": (rng.normal(0.0, 1.0, size=n_total)).astype(np.float32),
        "dist_nyc_centroid_km": (rng.normal(0.0, 1.0, size=n_total)).astype(np.float32),
        "spc_latin_freq": (rng.normal(0.0, 1.0, size=n_total) + 0.4 * signal).astype(np.float32),
        "spc_genus_freq": (rng.normal(0.0, 1.0, size=n_total) + 0.3 * signal).astype(np.float32),
        "spc_latin_grouped_idx": rng.integers(0, 10, size=n_total, dtype=np.int16),
        "spc_genus_grouped_idx": rng.integers(0, 8, size=n_total, dtype=np.int16),
        "ohe_boroname_Bronx": (boros == "Bronx").astype(np.int8),
        "ohe_boroname_Brooklyn": (boros == "Brooklyn").astype(np.int8),
        "ohe_boroname_Manhattan": (boros == "Manhattan").astype(np.int8),
        "ohe_boroname_Staten_Island": (boros == "Staten Island").astype(np.int8),
        "ohe_trunk_dmg_Cavity": (y_enc == 3).astype(np.int8),
        "cen_year_is_2006": rng.integers(0, 2, size=n_total, dtype=np.int8),
    }
    data["tree_dbh"] = np.nan_to_num(data["tree_dbh"], nan=0.0).astype(np.float32)

    transformed_df = pd.DataFrame(data)
    transformed_df["status"] = [status_map[int(v)] for v in y_enc]
    transformed_df["status_ord"] = [ord_map[s] for s in transformed_df["status"]]
    transformed_df["status_label_enc"] = y_enc
    transformed_df["split"] = ["train"] * n_train + ["test"] * n_test

    cleaned_df = pd.DataFrame(
        {
            "boroname": boros,
            "nta": ntas,
            "tree_dbh": raw_dbh,
            "status": transformed_df["status"],
        }
    )

    t_csv = tmp_path / "transformed_dataset.csv"
    c_csv = tmp_path / "cleaned_tree_census.csv"
    transformed_df.to_csv(t_csv, index=False)
    cleaned_df.to_csv(c_csv, index=False)
    return t_csv, c_csv, feature_cols


def test_load_splits_and_alignment_check(tmp_path: Path) -> None:
    t_csv, c_csv, feat_cols = _make_synthetic_modeling_csvs(tmp_path)
    X_train, y_train, X_test, y_test, loaded_feats, split_s = load_transformed_splits(t_csv)

    assert loaded_feats == feat_cols
    assert X_train.dtype == np.float32
    assert X_test.dtype == np.float32
    assert X_train.shape == (140, len(feat_cols))
    assert X_test.shape == (60, len(feat_cols))
    assert len(split_s) == 200
    assert set(np.unique(y_train)) == {0, 1, 2, 3}
    assert set(np.unique(y_test)) == {0, 1, 2, 3}

    align_df = load_cleaned_alignment_columns(c_csv, expected_rows=200)
    assert len(align_df) == 200
    with pytest.raises(ValueError, match="Row count mismatch"):
        load_cleaned_alignment_columns(c_csv, expected_rows=199)


def test_logistic_regression_pipeline_drops_collinear_features(tmp_path: Path) -> None:
    t_csv, _, feat_cols = _make_synthetic_modeling_csvs(tmp_path)
    X_train, y_train, X_test, _, _, _ = load_transformed_splits(t_csv)

    pipe = build_logistic_regression_pipeline(feat_cols, c_val=0.1, max_iter=100)
    pipe.fit(X_train, y_train)

    kept_idx = pipe.named_steps["preprocess"].transformers[0][2]
    kept_names = {feat_cols[i] for i in kept_idx}
    for dropped in LINEAR_DROP_COLS:
        assert dropped not in kept_names

    proba = pipe.predict_proba(X_test)
    assert proba.shape == (len(X_test), 4)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_tune_train_five_models_and_spatial_cv(tmp_path: Path) -> None:
    t_csv, c_csv, feat_cols = _make_synthetic_modeling_csvs(tmp_path)
    X_train, y_train, X_test, y_test, loaded_feats, split_s = load_transformed_splits(t_csv)
    align_df = load_cleaned_alignment_columns(c_csv, expected_rows=len(split_s))
    boro_train = align_df["boroname"].to_numpy()[split_s == "train"]

    trained = tune_and_train_all_models(
        X_train, y_train, loaded_feats, n_jobs=1, random_state=42, fast_mode=True
    )
    expected_names = {
        "LogisticRegression",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "XGBClassifier",
        "HistGradientBoostingClassifier",
    }
    assert set(trained.keys()) == expected_names

    for name, bundle in trained.items():
        y_pred = bundle["model"].predict(X_test)
        y_proba = bundle["model"].predict_proba(X_test)
        eval_dict = evaluate_multiclass_predictions(y_test, y_pred, y_proba)
        assert 0.0 <= eval_dict["macro_f1"] <= 1.0
        assert 0.0 <= eval_dict["accuracy"] <= 1.0
        assert np.shape(eval_dict["confusion_matrix"]) == (4, 4)
        assert set(eval_dict["per_class"].keys()) == set(STATUS_CLASSES)

    cv_res = run_spatial_group_cv(
        trained["DecisionTreeClassifier"]["model"],
        X_train,
        y_train,
        boro_train,
        n_splits=5,
        use_sample_weight=False,
        group_label="boroname",
    )
    assert cv_res["n_splits"] == 5
    assert len(cv_res["folds"]) == 5
    assert 0.0 <= cv_res["mean_macro_f1"] <= 1.0


def test_secondary_regression_excludes_dbh_leakage(tmp_path: Path) -> None:
    t_csv, c_csv, feat_cols = _make_synthetic_modeling_csvs(tmp_path)
    X_train, _, X_test, _, loaded_feats, split_s = load_transformed_splits(t_csv)
    align_df = load_cleaned_alignment_columns(c_csv, expected_rows=len(split_s))
    raw_dbh = pd.to_numeric(align_df["tree_dbh"], errors="coerce").to_numpy(dtype=np.float32)

    train_mask = (split_s == "train").to_numpy()
    test_mask = (split_s == "test").to_numpy()
    reg_res = run_secondary_dbh_regression(
        X_train,
        X_test,
        loaded_feats,
        raw_dbh[train_mask],
        raw_dbh[test_mask],
        fast_mode=True,
    )
    for leak_col in DBH_LEAKAGE_COLS:
        assert leak_col not in reg_res["reg_feature_names"]
    assert reg_res["models"][0]["n_train"] == 139  # 1 NaN excluded
    for m in reg_res["models"]:
        assert np.isfinite(m["rmse"])
        assert np.isfinite(m["mae"])
        assert np.isfinite(m["r2"])


def test_end_to_end_pipeline_artifacts_and_serialization(tmp_path: Path) -> None:
    t_csv, c_csv, _ = _make_synthetic_modeling_csvs(tmp_path)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    summary = run_full_modeling_pipeline(
        transformed_csv=t_csv,
        cleaned_csv=c_csv,
        models_dir=models_dir,
        reports_dir=reports_dir,
        n_jobs=1,
        random_state=42,
        fast_mode=True,
    )

    assert (models_dir / "best_model.pkl").is_file()
    assert (models_dir / "second_best_model.pkl").is_file()
    assert (models_dir / "model_metadata.json").is_file()
    assert (models_dir / "top2_test_predictions.npz").is_file()
    assert (reports_dir / "model_comparison.csv").is_file()
    assert len(summary["visualizations"]) >= 6

    # Verify both pickle.load and joblib.load work and reproduce saved test predictions
    with open(models_dir / "best_model.pkl", "rb") as f:
        best_pickle = pickle.load(f)
    best_joblib = joblib.load(models_dir / "best_model.pkl")

    _, _, X_test, y_test, _, _ = load_transformed_splits(t_csv)
    npz = np.load(models_dir / "top2_test_predictions.npz")
    assert np.array_equal(npz["y_test"], y_test)
    assert np.allclose(best_pickle.predict_proba(X_test), npz["best_proba"], atol=1e-5)
    assert np.allclose(best_joblib.predict_proba(X_test), npz["best_proba"], atol=1e-5)

    meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["n_train"] == 140
    assert meta["n_test"] == 60
    assert len(meta["all_models"]) == 5
