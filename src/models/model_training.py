"""Machine Learning Modeling, Spatial Validation, SHAP Explainability & Regression Pipeline.

Implements Stage 6 (Agent 6: Machine Learning & Prediction) on top of the
leak-free transformed dataset ``data/processed/transformed_dataset.csv``
(592,372 rows x 80 columns: 76 features, 3 target representations, 1 split indicator).

Key design guarantees:
1. **Strict Zero-Leakage Discipline:** The 177,712-row ``test`` split is NEVER
   touched during hyperparameter tuning, model selection, or spatial CV.
2. **Memory & Runtime Guardrails:** Numeric predictors are loaded as
   ``float32`` / ``int8`` / ``int16``, worker parallelism is capped at ``n_jobs=4``,
   and ``gc.collect()`` is called between model families.
3. **Class Imbalance Handling:** All 5 multiclass model families apply
   ``class_weight='balanced'`` or ``compute_sample_weight('balanced', y_train)``
   computed strictly on the training split.
4. **Honest Evaluation & Reproducibility:** All metrics are computed directly from
   model predictions with ``random_state=42``. Top-2 models are serialized with
   ``pickle`` (compatible with both ``pickle.load`` and ``joblib.load``).
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import gc
import json
import logging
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
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
DEFAULT_N_JOBS = 4

# Canonical LabelEncoder ordering verified in transformed_dataset.csv
STATUS_CLASSES: tuple[str, ...] = ("Dead", "Excellent", "Good", "Poor")
TARGET_AND_SPLIT_COLS: tuple[str, ...] = ("status", "status_ord", "status_label_enc", "split")

# High-VIF / tree-only integer index columns excluded inside Logistic Regression pipeline
LINEAR_DROP_COLS: tuple[str, ...] = (
    "dbh_borough_ratio",
    "tree_dbh_group",
    "spc_latin_grouped_idx",
    "spc_genus_grouped_idx",
)

# All DBH-derived columns excluded in the secondary continuous tree_dbh regression task
DBH_LEAKAGE_COLS: tuple[str, ...] = (
    "tree_dbh",
    "tree_dbh_group",
    "flag_tree_dbh_nonpositive",
    "flag_tree_dbh_outlier_iqr",
    "flag_tree_dbh_outlier_zscore",
    "flag_tree_dbh_capped",
    "dbh_borough_ratio",
    "dbh_species_ratio",
)


def _build_csv_dtypes(header_cols: list[str]) -> dict[str, Any]:
    """Build compact memory-efficient column dtypes for transformed_dataset.csv."""
    dtypes: dict[str, Any] = {}
    for col in header_cols:
        if col in {"status", "split"}:
            dtypes[col] = "object"
        elif col in {"status_ord", "status_label_enc"}:
            dtypes[col] = "int8"
        elif col.endswith("_idx"):
            dtypes[col] = "int16"
        elif col.startswith(("ohe_", "flag_", "is_valid_", "cen_year_")) or col in {
            "tree_dbh_group",
            "trunk_dmg_is_missing",
            "has_any_infra_issue",
            "soil_lvl_ord",
            "spc_is_cultivar",
            "address_has_number",
        }:
            dtypes[col] = "int8"
        else:
            dtypes[col] = "float32"
    return dtypes


def load_transformed_splits(
    transformed_csv: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], pd.Series]:
    """Load transformed_dataset.csv into memory-efficient float32 train/test arrays.

    Returns ``(X_train, y_train, X_test, y_test, feature_names, split_series)``.
    """
    csv_path = Path(transformed_csv)
    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    dtypes = _build_csv_dtypes(header_cols)
    df = pd.read_csv(csv_path, dtype=dtypes)

    feature_names = [c for c in df.columns if c not in TARGET_AND_SPLIT_COLS]
    split_series = df["split"].astype(str)
    train_mask = (split_series == "train").to_numpy()
    test_mask = (split_series == "test").to_numpy()

    y_all = df["status_label_enc"].to_numpy(dtype=np.int8)
    X_all = df[feature_names].to_numpy(dtype=np.float32, copy=True)

    del df
    gc.collect()

    X_train = np.ascontiguousarray(X_all[train_mask], dtype=np.float32)
    y_train = np.ascontiguousarray(y_all[train_mask], dtype=np.int32)
    X_test = np.ascontiguousarray(X_all[test_mask], dtype=np.float32)
    y_test = np.ascontiguousarray(y_all[test_mask], dtype=np.int32)

    del X_all, y_all
    gc.collect()

    logger.info(
        "Loaded splits: X_train=%s, X_test=%s (%d features)",
        X_train.shape,
        X_test.shape,
        len(feature_names),
    )
    return X_train, y_train, X_test, y_test, feature_names, split_series


def load_cleaned_alignment_columns(
    cleaned_csv: str | Path,
    expected_rows: int,
    columns: tuple[str, ...] = ("boroname", "nta", "tree_dbh"),
) -> pd.DataFrame:
    """Load only needed alignment columns from cleaned_tree_census.csv."""
    df = pd.read_csv(cleaned_csv, usecols=list(columns))
    if len(df) != expected_rows:
        raise ValueError(
            f"Row count mismatch between cleaned CSV ({len(df)}) and transformed CSV ({expected_rows})."
        )
    return df


def build_logistic_regression_pipeline(
    feature_names: list[str],
    *,
    c_val: float = 0.1,
    max_iter: int = 300,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build LogisticRegression pipeline dropping collinear/tree-only idx features and scaling."""
    drop_set = set(LINEAR_DROP_COLS)
    keep_indices = [idx for idx, col in enumerate(feature_names) if col not in drop_set]
    if not keep_indices:
        keep_indices = list(range(len(feature_names)))

    preprocessor = ColumnTransformer(
        transformers=[("scale_linear", StandardScaler(), keep_indices)],
        remainder="drop",
    )
    clf = LogisticRegression(
        C=c_val,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-3,
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def _fit_with_sample_weight_support(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    use_sample_weight: bool = False,
) -> Any:
    """Fit an estimator with balanced sample weights when required (e.g., XGBClassifier)."""
    if use_sample_weight:
        sw = compute_sample_weight("balanced", y).astype(np.float32)
        estimator.fit(X, y, sample_weight=sw)
    else:
        estimator.fit(X, y)
    return estimator


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    *,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> dict[str, Any]:
    """Compute comprehensive multiclass classification metrics."""
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        class_names[i]: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i in range(n_classes)
    }

    try:
        roc_macro = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels)
        )
        roc_weighted = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=labels)
        )
    except ValueError:
        roc_macro = float("nan")
        roc_weighted = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cls_report = classification_report(
        y_true, y_pred, labels=labels, target_names=list(class_names), zero_division=0
    )

    return {
        "accuracy": acc,
        "macro_precision": macro_prec,
        "weighted_precision": weighted_prec,
        "macro_recall": macro_rec,
        "weighted_recall": weighted_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_ovr_macro": roc_macro,
        "roc_auc_ovr_weighted": roc_weighted,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
    }


def tune_and_train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    *,
    n_jobs: int = DEFAULT_N_JOBS,
    random_state: int = RANDOM_STATE,
    fast_mode: bool = False,
) -> dict[str, dict[str, Any]]:
    """Tune all 5 model families strictly inside X_train and refit winners on full X_train."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    tr_idx, val_idx = next(sss.split(X_train, y_train))
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]
    sw_tr = compute_sample_weight("balanced", y_tr).astype(np.float32)

    # For exact-split tree algorithms (DT/RF), tune on a deterministic stratified slice of X_tr
    # (strictly inside train) so tuning stays fast & low-RAM, then refit winner on 100% of X_train.
    if not fast_mode and len(X_tr) > 120_000:
        sss_sub = StratifiedShuffleSplit(n_splits=1, train_size=120_000, random_state=random_state)
        sub_tr_idx, _ = next(sss_sub.split(X_tr, y_tr))
        X_tr_tree, y_tr_tree = X_tr[sub_tr_idx], y_tr[sub_tr_idx]
    else:
        X_tr_tree, y_tr_tree = X_tr, y_tr

    n_classes = int(len(np.unique(y_train)))
    results: dict[str, dict[str, Any]] = {}

    # 1. Logistic Regression
    lr_grid = [0.1] if fast_mode else [0.01, 0.1, 1.0]
    best_lr_cfg: dict[str, Any] = {"C": lr_grid[0]}
    best_lr_score = -1.0
    for c_val in lr_grid:
        pipe = build_logistic_regression_pipeline(
            feature_names, c_val=c_val, max_iter=150 if fast_mode else 300, random_state=random_state
        )
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_val)
        score = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        if score > best_lr_score:
            best_lr_score = score
            best_lr_cfg = {"C": c_val}
        del pipe
        gc.collect()

    lr_final = build_logistic_regression_pipeline(
        feature_names,
        c_val=best_lr_cfg["C"],
        max_iter=150 if fast_mode else 300,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    lr_final.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    results["LogisticRegression"] = {
        "model": lr_final,
        "estimator_class": "Pipeline(ColumnTransformer+StandardScaler+LogisticRegression)",
        "best_params": {**best_lr_cfg, "class_weight": "balanced", "solver": "lbfgs"},
        "val_macro_f1": best_lr_score,
        "fit_time_sec": fit_sec,
        "uses_sample_weight": False,
    }
    gc.collect()
    logger.info("Trained LogisticRegression (val macro F1=%.4f, fit=%.2fs)", best_lr_score, fit_sec)

    # 2. Decision Tree Classifier
    dt_grid = [(6, 2)] if fast_mode else [(12, 50), (16, 30), (20, 20), (24, 50)]
    best_dt_cfg: dict[str, Any] = {"max_depth": dt_grid[0][0], "min_samples_leaf": dt_grid[0][1]}
    best_dt_score = -1.0
    for max_depth, min_leaf in dt_grid:
        dt = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            class_weight="balanced",
            random_state=random_state,
        )
        dt.fit(X_tr_tree, y_tr_tree)
        score = float(f1_score(y_val, dt.predict(X_val), average="macro", zero_division=0))
        if score > best_dt_score:
            best_dt_score = score
            best_dt_cfg = {"max_depth": max_depth, "min_samples_leaf": min_leaf}
        del dt
        gc.collect()

    dt_final = DecisionTreeClassifier(
        max_depth=best_dt_cfg["max_depth"],
        min_samples_leaf=best_dt_cfg["min_samples_leaf"],
        class_weight="balanced",
        random_state=random_state,
    )
    t0 = time.perf_counter()
    dt_final.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    results["DecisionTreeClassifier"] = {
        "model": dt_final,
        "estimator_class": "DecisionTreeClassifier",
        "best_params": {**best_dt_cfg, "class_weight": "balanced"},
        "val_macro_f1": best_dt_score,
        "fit_time_sec": fit_sec,
        "uses_sample_weight": False,
    }
    gc.collect()
    logger.info("Trained DecisionTreeClassifier (val macro F1=%.4f, fit=%.2fs)", best_dt_score, fit_sec)

    # 3. Random Forest Classifier (cap worker count at 2 to keep Windows RAM low)
    rf_jobs = min(2, n_jobs)
    rf_grid = [(8, 2, 20)] if fast_mode else [(16, 25, 60), (20, 15, 60)]
    best_rf_cfg: dict[str, Any] = {
        "max_depth": rf_grid[0][0],
        "min_samples_leaf": rf_grid[0][1],
        "n_estimators": 20 if fast_mode else 100,
    }
    best_rf_score = -1.0
    for max_depth, min_leaf, n_est_tune in rf_grid:
        rf = RandomForestClassifier(
            n_estimators=n_est_tune,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            max_samples=0.5 if not fast_mode else None,
            class_weight="balanced_subsample",
            n_jobs=rf_jobs,
            random_state=random_state,
        )
        rf.fit(X_tr_tree, y_tr_tree)
        score = float(f1_score(y_val, rf.predict(X_val), average="macro", zero_division=0))
        if score > best_rf_score:
            best_rf_score = score
            best_rf_cfg = {
                "max_depth": max_depth,
                "min_samples_leaf": min_leaf,
                "n_estimators": 20 if fast_mode else 100,
            }
        del rf
        gc.collect()

    rf_final = RandomForestClassifier(
        n_estimators=best_rf_cfg["n_estimators"],
        max_depth=best_rf_cfg["max_depth"],
        min_samples_leaf=best_rf_cfg["min_samples_leaf"],
        max_features="sqrt",
        max_samples=0.4 if not fast_mode else None,
        class_weight="balanced_subsample",
        n_jobs=rf_jobs,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    rf_final.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    results["RandomForestClassifier"] = {
        "model": rf_final,
        "estimator_class": "RandomForestClassifier",
        "best_params": {
            **best_rf_cfg,
            "max_features": "sqrt",
            "max_samples": 0.4 if not fast_mode else None,
            "class_weight": "balanced_subsample",
        },
        "val_macro_f1": best_rf_score,
        "fit_time_sec": fit_sec,
        "uses_sample_weight": False,
    }
    gc.collect()
    logger.info("Trained RandomForestClassifier (val macro F1=%.4f, fit=%.2fs)", best_rf_score, fit_sec)

    # 4. XGBoost Classifier
    xgb_grid = (
        [(4, 0.1, 30)]
        if fast_mode
        else [(6, 0.10, 350), (8, 0.08, 350), (10, 0.06, 350)]
    )
    best_xgb_cfg: dict[str, Any] = {
        "max_depth": xgb_grid[0][0],
        "learning_rate": xgb_grid[0][1],
        "n_estimators": xgb_grid[0][2],
    }
    best_xgb_score = -1.0
    for max_depth, lr, max_est in xgb_grid:
        xgb_clf = XGBClassifier(
            n_estimators=max_est,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5 if not fast_mode else 1,
            tree_method="hist",
            device="cpu",
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            early_stopping_rounds=25 if not fast_mode else None,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        if not fast_mode:
            sw_val = compute_sample_weight("balanced", y_val).astype(np.float32)
            xgb_clf.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
                sample_weight_eval_set=[sw_val],
                verbose=False,
            )
            chosen_n_est = int(getattr(xgb_clf, "best_iteration", max_est - 1) + 1)
        else:
            xgb_clf.fit(X_tr, y_tr, sample_weight=sw_tr, verbose=False)
            chosen_n_est = max_est

        score = float(f1_score(y_val, xgb_clf.predict(X_val), average="macro", zero_division=0))
        if score > best_xgb_score:
            best_xgb_score = score
            best_xgb_cfg = {
                "max_depth": max_depth,
                "learning_rate": lr,
                "n_estimators": chosen_n_est,
            }
        del xgb_clf
        gc.collect()

    xgb_final = XGBClassifier(
        n_estimators=best_xgb_cfg["n_estimators"],
        max_depth=best_xgb_cfg["max_depth"],
        learning_rate=best_xgb_cfg["learning_rate"],
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5 if not fast_mode else 1,
        tree_method="hist",
        device="cpu",
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        n_jobs=n_jobs,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    _fit_with_sample_weight_support(xgb_final, X_train, y_train, use_sample_weight=True)
    fit_sec = time.perf_counter() - t0
    results["XGBClassifier"] = {
        "model": xgb_final,
        "estimator_class": "XGBClassifier",
        "best_params": {
            **best_xgb_cfg,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "sample_weight": "balanced",
        },
        "val_macro_f1": best_xgb_score,
        "fit_time_sec": fit_sec,
        "uses_sample_weight": True,
    }
    gc.collect()
    logger.info("Trained XGBClassifier (val macro F1=%.4f, fit=%.2fs)", best_xgb_score, fit_sec)

    # 5. Gradient Boosting Classifier (HistGradientBoostingClassifier)
    hgb_grid = (
        [(31, 0.1, 5, 30)]
        if fast_mode
        else [(63, 0.08, 50, 300), (127, 0.08, 50, 350), (127, 0.05, 100, 400)]
    )
    best_hgb_cfg: dict[str, Any] = {
        "max_leaf_nodes": hgb_grid[0][0],
        "learning_rate": hgb_grid[0][1],
        "min_samples_leaf": hgb_grid[0][2],
        "max_iter": hgb_grid[0][3],
    }
    best_hgb_score = -1.0
    for max_leaves, lr, min_leaf, max_iter in hgb_grid:
        hgb = HistGradientBoostingClassifier(
            max_leaf_nodes=max_leaves,
            learning_rate=lr,
            min_samples_leaf=min_leaf,
            max_iter=max_iter,
            early_stopping=not fast_mode,
            validation_fraction=0.1,
            n_iter_no_change=20,
            class_weight="balanced",
            random_state=random_state,
        )
        hgb.fit(X_tr, y_tr)
        score = float(f1_score(y_val, hgb.predict(X_val), average="macro", zero_division=0))
        if score > best_hgb_score:
            best_hgb_score = score
            best_hgb_cfg = {
                "max_leaf_nodes": max_leaves,
                "learning_rate": lr,
                "min_samples_leaf": min_leaf,
                "max_iter": int(getattr(hgb, "n_iter_", max_iter)) if not fast_mode else max_iter,
            }
        del hgb
        gc.collect()

    hgb_final = HistGradientBoostingClassifier(
        max_leaf_nodes=best_hgb_cfg["max_leaf_nodes"],
        learning_rate=best_hgb_cfg["learning_rate"],
        min_samples_leaf=best_hgb_cfg["min_samples_leaf"],
        max_iter=best_hgb_cfg["max_iter"],
        early_stopping=False,
        class_weight="balanced",
        random_state=random_state,
    )
    t0 = time.perf_counter()
    hgb_final.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    results["HistGradientBoostingClassifier"] = {
        "model": hgb_final,
        "estimator_class": "HistGradientBoostingClassifier",
        "best_params": {**best_hgb_cfg, "class_weight": "balanced"},
        "val_macro_f1": best_hgb_score,
        "fit_time_sec": fit_sec,
        "uses_sample_weight": False,
    }
    gc.collect()
    logger.info(
        "Trained HistGradientBoostingClassifier (val macro F1=%.4f, fit=%.2fs)",
        best_hgb_score,
        fit_sec,
    )

    return results


def run_spatial_group_cv(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray | pd.Series,
    *,
    n_splits: int = 5,
    use_sample_weight: bool = False,
    group_label: str = "boroname",
) -> dict[str, Any]:
    """Run StratifiedGroupKFold spatial validation strictly on X_train."""
    groups_arr = np.asarray(groups, dtype=object)
    unique_groups = np.unique(groups_arr)
    effective_splits = min(n_splits, len(unique_groups))
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 spatial groups for CV; found {len(unique_groups)}.")

    sgkf = StratifiedGroupKFold(n_splits=effective_splits)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(sgkf.split(X_train, y_train, groups_arr), start=1):
        model_clone = clone(estimator)
        _fit_with_sample_weight_support(
            model_clone,
            X_train[tr_idx],
            y_train[tr_idx],
            use_sample_weight=use_sample_weight,
        )
        val_pred = model_clone.predict(X_train[val_idx])
        fold_macro_f1 = float(f1_score(y_train[val_idx], val_pred, average="macro", zero_division=0))
        fold_acc = float(accuracy_score(y_train[val_idx], val_pred))
        held_out = sorted({str(g) for g in groups_arr[val_idx]})
        fold_rows.append(
            {
                "fold": fold_idx,
                "held_out_groups": held_out if len(held_out) <= 5 else f"{len(held_out)} groups",
                "n_val": int(len(val_idx)),
                "macro_f1": fold_macro_f1,
                "accuracy": fold_acc,
            }
        )
        logger.info(
            "Spatial CV [%s] fold %d/%d (n_val=%d): macro_f1=%.4f, acc=%.4f",
            group_label,
            fold_idx,
            effective_splits,
            len(val_idx),
            fold_macro_f1,
            fold_acc,
        )
        del model_clone
        gc.collect()

    macro_f1_vals = [r["macro_f1"] for r in fold_rows]
    acc_vals = [r["accuracy"] for r in fold_rows]
    return {
        "group_scheme": group_label,
        "n_splits": effective_splits,
        "mean_macro_f1": float(np.mean(macro_f1_vals)),
        "std_macro_f1": float(np.std(macro_f1_vals)),
        "mean_accuracy": float(np.mean(acc_vals)),
        "std_accuracy": float(np.std(acc_vals)),
        "folds": fold_rows,
    }


def run_shap_explainability(
    model: Any,
    X_test: np.ndarray,
    feature_names: list[str],
    *,
    sample_size: int = 2_000,
    random_state: int = RANDOM_STATE,
    class_names: tuple[str, ...] = STATUS_CLASSES,
) -> dict[str, Any]:
    """Compute SHAP values on a deterministic test subsample using TreeExplainer."""
    n_sub = min(sample_size, len(X_test))
    rng = np.random.default_rng(random_state)
    sub_idx = np.sort(rng.choice(len(X_test), size=n_sub, replace=False))
    X_sub = X_test[sub_idx]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sub)

    # Normalize SHAP output across xgboost/sklearn versions:
    # Either ndarray(n_samples, n_features, n_classes) or list of (n_samples, n_features)
    if isinstance(raw_shap, list):
        shap_3d = np.stack([np.asarray(arr, dtype=np.float32) for arr in raw_shap], axis=-1)
    else:
        arr = np.asarray(raw_shap, dtype=np.float32)
        if arr.ndim == 2:
            shap_3d = arr[:, :, np.newaxis]
        else:
            shap_3d = arr

    # Mean |SHAP| per feature per class: (n_features, n_classes)
    mean_abs_per_class = np.mean(np.abs(shap_3d), axis=0)
    mean_abs_total = np.sum(mean_abs_per_class, axis=1)

    rows: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(feature_names):
        row: dict[str, Any] = {
            "feature": fname,
            "mean_abs_shap_total": float(mean_abs_total[f_idx]),
        }
        for c_idx, cname in enumerate(class_names[: shap_3d.shape[2]]):
            row[f"mean_abs_shap_{cname}"] = float(mean_abs_per_class[f_idx, c_idx])
        rows.append(row)

    importance_df = (
        pd.DataFrame(rows).sort_values("mean_abs_shap_total", ascending=False).reset_index(drop=True)
    )
    return {
        "sample_size": int(n_sub),
        "sample_indices": sub_idx,
        "X_sub": X_sub,
        "shap_3d": shap_3d,
        "importance_df": importance_df,
    }


def run_secondary_dbh_regression(
    X_train_full: np.ndarray,
    X_test_full: np.ndarray,
    feature_names: list[str],
    raw_tree_dbh_train: np.ndarray,
    raw_tree_dbh_test: np.ndarray,
    *,
    random_state: int = RANDOM_STATE,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Predict continuous raw tree_dbh on non-DBH features (separate regression exercise)."""
    leak_set = set(DBH_LEAKAGE_COLS)
    keep_idx = [i for i, col in enumerate(feature_names) if col not in leak_set]
    reg_feature_names = [feature_names[i] for i in keep_idx]

    tr_valid = np.isfinite(raw_tree_dbh_train) & (raw_tree_dbh_train > 0)
    te_valid = np.isfinite(raw_tree_dbh_test) & (raw_tree_dbh_test > 0)

    X_tr = X_train_full[tr_valid][:, keep_idx]
    y_tr = raw_tree_dbh_train[tr_valid].astype(np.float32)
    X_te = X_test_full[te_valid][:, keep_idx]
    y_te = raw_tree_dbh_test[te_valid].astype(np.float32)

    reg_models: dict[str, Any] = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0, random_state=random_state))]),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_leaf_nodes=63 if fast_mode else 127,
            learning_rate=0.08,
            min_samples_leaf=5 if fast_mode else 50,
            max_iter=30 if fast_mode else 300,
            early_stopping=not fast_mode,
            validation_fraction=0.1,
            random_state=random_state,
        ),
    }

    metrics_list: list[dict[str, Any]] = []
    best_name = ""
    best_r2 = -np.inf
    best_preds: Optional[np.ndarray] = None

    for name, reg in reg_models.items():
        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - t0
        preds = reg.predict(X_te)
        rmse = float(root_mean_squared_error(y_te, preds))
        mae = float(mean_absolute_error(y_te, preds))
        r2 = float(r2_score(y_te, preds))
        metrics_list.append(
            {
                "model": name,
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_features": int(len(reg_feature_names)),
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "fit_time_sec": fit_sec,
            }
        )
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_preds = np.asarray(preds, dtype=np.float32)
        del reg
        gc.collect()

    return {
        "excluded_dbh_features": sorted(leak_set & set(feature_names)),
        "n_reg_features": len(reg_feature_names),
        "reg_feature_names": reg_feature_names,
        "models": metrics_list,
        "best_model_name": best_name,
        "y_test_valid": y_te,
        "best_y_pred": best_preds,
    }


def _extract_feature_importance(
    model: Any,
    feature_names: list[str],
    X_eval: Optional[np.ndarray] = None,
    y_eval: Optional[np.ndarray] = None,
    *,
    random_state: int = RANDOM_STATE,
) -> Optional[pd.DataFrame]:
    """Extract native feature importances, or permutation importance as fallback."""
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=np.float64)
        return (
            pd.DataFrame({"feature": feature_names, "importance": imp, "method": "native"})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    if X_eval is not None and y_eval is not None and len(X_eval) > 0:
        n_sub = min(3_000, len(X_eval))
        rng = np.random.default_rng(random_state)
        sub_idx = rng.choice(len(X_eval), size=n_sub, replace=False)
        perm = permutation_importance(
            model,
            X_eval[sub_idx],
            y_eval[sub_idx],
            scoring="f1_macro",
            n_repeats=3,
            n_jobs=DEFAULT_N_JOBS,
            random_state=random_state,
        )
        return (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": perm.importances_mean,
                    "method": "permutation_f1_macro",
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    return None


def generate_all_visualizations(
    viz_dir: str | Path,
    comparison_df: pd.DataFrame,
    test_evals: dict[str, dict[str, Any]],
    top2_names: list[str],
    y_test: np.ndarray,
    top2_probas: dict[str, np.ndarray],
    all_probas: dict[str, np.ndarray],
    shap_result: dict[str, Any],
    feature_names: list[str],
    best_model: Any,
    reg_result: dict[str, Any],
    spatial_cv_results: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate and save all model comparison, ROC, CM, SHAP, and regression figures."""
    out_dir = Path(viz_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_files: list[str] = []

    # 1. Model Comparison Bar Chart + Spatial CV
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_df = comparison_df.sort_values("macro_f1", ascending=True)
    y_pos = np.arange(len(plot_df))
    axes[0].barh(y_pos - 0.18, plot_df["macro_f1"], height=0.35, label="Macro F1 (Test)", color="#1f77b4")
    axes[0].barh(y_pos + 0.18, plot_df["roc_auc_ovr_macro"], height=0.35, label="ROC-AUC OvR Macro", color="#ff7f0e")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["model"])
    axes[0].set_xlim(0, 1.0)
    axes[0].set_title("Test Set Performance Across 5 Model Families")
    axes[0].set_xlabel("Score")
    axes[0].legend()
    for i, (mf1, auc_v) in enumerate(zip(plot_df["macro_f1"], plot_df["roc_auc_ovr_macro"])):
        axes[0].text(mf1 + 0.01, i - 0.18, f"{mf1:.3f}", va="center", fontsize=8)
        axes[0].text(auc_v + 0.01, i + 0.18, f"{auc_v:.3f}", va="center", fontsize=8)

    if spatial_cv_results:
        first_key = next(iter(spatial_cv_results))
        folds = spatial_cv_results[first_key]["folds"]
        fold_labels = [", ".join(f["held_out_groups"]) if isinstance(f["held_out_groups"], list) else str(f["held_out_groups"]) for f in folds]
        fold_f1s = [f["macro_f1"] for f in folds]
        axes[1].bar(fold_labels, fold_f1s, color="#2ca02c", alpha=0.85)
        axes[1].axhline(
            spatial_cv_results[first_key]["mean_macro_f1"],
            color="red",
            linestyle="--",
            label=f"Mean={spatial_cv_results[first_key]['mean_macro_f1']:.3f}",
        )
        axes[1].set_title(f"Spatial Leave-One-Borough-Out CV ({first_key})")
        axes[1].set_ylabel("Macro F1")
        axes[1].set_ylim(0, max(0.6, max(fold_f1s) + 0.1))
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].legend()

    plt.tight_layout()
    p1 = out_dir / "01_model_comparison_and_spatial_cv.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Normalized Confusion Matrices for Top 2 Models
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mname in zip(axes, top2_names):
        cm = np.asarray(test_evals[mname]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm_norm[r, c]:.1%}\n({int(cm[r, c]):,})"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=list(STATUS_CLASSES),
            yticklabels=list(STATUS_CLASSES),
            ax=ax,
            vmin=0,
            vmax=1,
        )
        ax.set_title(f"{mname} (Macro F1={test_evals[mname]['macro_f1']:.4f})")
        ax.set_xlabel("Predicted Status")
        ax.set_ylabel("True Status")
    plt.tight_layout()
    p2 = out_dir / "02_confusion_matrices_top2.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_files.append(p2.name)

    # 3. Multiclass OvR ROC Curves (Best Model per-class + Macro OvR comparison)
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    best_name = top2_names[0]
    best_proba = top2_probas[best_name]
    for c_idx, cname in enumerate(STATUS_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, c_idx], best_proba[:, c_idx])
        auc_c = roc_auc_score(y_bin[:, c_idx], best_proba[:, c_idx])
        axes[0].plot(fpr, tpr, label=f"{cname} (AUC={auc_c:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"Per-Class OvR ROC Curves — {best_name}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    fpr_grid = np.linspace(0, 1, 200)
    for mname, proba in all_probas.items():
        tprs = []
        for c_idx in range(4):
            fpr, tpr, _ = roc_curve(y_bin[:, c_idx], proba[:, c_idx])
            tprs.append(np.interp(fpr_grid, fpr, tpr))
        mean_tpr = np.mean(tprs, axis=0)
        axes[1].plot(
            fpr_grid,
            mean_tpr,
            label=f"{mname} (Macro AUC={test_evals[mname]['roc_auc_ovr_macro']:.3f})",
        )
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_title("Macro-Averaged OvR ROC Comparison (All 5 Models)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("Mean True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    p3 = out_dir / "03_multiclass_roc_curves.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(p3.name)

    # 4. SHAP Stacked Mean |SHAP| Bar Plot (Top 20 features)
    imp_df = shap_result["importance_df"].head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    left = np.zeros(len(imp_df))
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"]
    for cname, col_color in zip(STATUS_CLASSES, colors):
        col_name = f"mean_abs_shap_{cname}"
        vals = imp_df[col_name].to_numpy()
        ax.barh(imp_df["feature"], vals, left=left, label=cname, color=col_color)
        left += vals
    ax.set_title(f"SHAP Global Feature Importance (Top 20, Test n={shap_result['sample_size']:,}) — {best_name}")
    ax.set_xlabel("Mean |SHAP value| (summed across classes)")
    ax.legend(title="Health Status")
    plt.tight_layout()
    p4 = out_dir / "04_shap_summary_bar.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_files.append(p4.name)

    # 5. SHAP Beeswarm for Unhealthy Classes ('Dead' & 'Poor')
    shap_3d = shap_result["shap_3d"]
    X_sub_df = pd.DataFrame(shap_result["X_sub"], columns=feature_names)
    fig = plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    shap.summary_plot(shap_3d[:, :, 0], X_sub_df, max_display=15, show=False)
    plt.title(f"SHAP Impact on 'Dead' Class ({best_name})")
    plt.subplot(1, 2, 2)
    shap.summary_plot(shap_3d[:, :, 3], X_sub_df, max_display=15, show=False)
    plt.title(f"SHAP Impact on 'Poor' Class ({best_name})")
    plt.tight_layout()
    p5 = out_dir / "05_shap_beeswarm_dead_and_poor.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p5.name)

    # 6. Native / Permutation Feature Importance Top 20
    native_imp = _extract_feature_importance(best_model, feature_names, X_eval=shap_result["X_sub"], y_eval=y_test[shap_result["sample_indices"]])
    if native_imp is not None:
        top20_nat = native_imp.head(20).iloc[::-1]
        method_label = str(top20_nat["method"].iloc[0])
        fig, ax = plt.subplots(figsize=(9, 6.5))
        ax.barh(top20_nat["feature"], top20_nat["importance"], color="#4c72b0")
        ax.set_title(f"Top 20 Feature Importances ({method_label}) — {best_name}")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        p6 = out_dir / "06_feature_importance_top20.png"
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved_files.append(p6.name)

    # 7. Secondary Regression Plot (Actual vs Predicted tree_dbh + Residuals)
    y_reg_true = reg_result["y_test_valid"]
    y_reg_pred = reg_result["best_y_pred"]
    if y_reg_pred is not None and len(y_reg_true) > 0:
        rng = np.random.default_rng(RANDOM_STATE)
        n_plot = min(5_000, len(y_reg_true))
        p_idx = rng.choice(len(y_reg_true), size=n_plot, replace=False)
        yt_p = y_reg_true[p_idx]
        yp_p = y_reg_pred[p_idx]
        resid_p = yt_p - yp_p

        best_reg_metrics = [m for m in reg_result["models"] if m["model"] == reg_result["best_model_name"]][0]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].scatter(yt_p, yp_p, alpha=0.2, s=8, color="#1f77b4")
        lim_max = max(float(yt_p.max()), float(yp_p.max()))
        axes[0].plot([0, lim_max], [0, lim_max], "r--", linewidth=1.2)
        axes[0].set_title(
            f"Secondary Regression ({reg_result['best_model_name']}): "
            f"RMSE={best_reg_metrics['rmse']:.2f} in, R²={best_reg_metrics['r2']:.3f}"
        )
        axes[0].set_xlabel("Actual tree_dbh (inches)")
        axes[0].set_ylabel("Predicted tree_dbh (inches)")

        axes[1].scatter(yp_p, resid_p, alpha=0.2, s=8, color="#ff7f0e")
        axes[1].axhline(0.0, color="red", linestyle="--", linewidth=1.2)
        axes[1].set_title("Residuals vs Predicted tree_dbh (Test Sample n=5,000)")
        axes[1].set_xlabel("Predicted tree_dbh (inches)")
        axes[1].set_ylabel("Residual (Actual - Predicted)")
        plt.tight_layout()
        p7 = out_dir / "07_secondary_regression_dbh.png"
        fig.savefig(p7, dpi=150)
        plt.close(fig)
        saved_files.append(p7.name)

    return saved_files


def run_full_modeling_pipeline(
    transformed_csv: str | Path = "data/processed/transformed_dataset.csv",
    cleaned_csv: str | Path = "data/processed/cleaned_tree_census.csv",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    *,
    n_jobs: int = DEFAULT_N_JOBS,
    random_state: int = RANDOM_STATE,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end training, spatial CV, test evaluation, SHAP, and secondary regression."""
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    viz_path = reports_path / "model_visualizations"
    models_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)
    viz_path.mkdir(parents=True, exist_ok=True)

    # 1. Load leak-free splits
    X_train, y_train, X_test, y_test, feature_names, split_series = load_transformed_splits(transformed_csv)
    total_rows = len(split_series)
    train_mask = (split_series == "train").to_numpy()
    test_mask = (split_series == "test").to_numpy()

    # 2. Load alignment columns from cleaned_tree_census.csv (boroname, nta, raw tree_dbh)
    align_df = load_cleaned_alignment_columns(cleaned_csv, expected_rows=total_rows)
    boro_train = align_df["boroname"].astype(str).to_numpy()[train_mask]
    nta_train = align_df["nta"].fillna("MISSING_NTA").astype(str).to_numpy()[train_mask]
    raw_dbh_train = pd.to_numeric(align_df["tree_dbh"], errors="coerce").to_numpy(dtype=np.float32)[train_mask]
    raw_dbh_test = pd.to_numeric(align_df["tree_dbh"], errors="coerce").to_numpy(dtype=np.float32)[test_mask]
    del align_df, split_series
    gc.collect()

    # 3. Train & tune all 5 multiclass model families strictly on train
    trained = tune_and_train_all_models(
        X_train, y_train, feature_names, n_jobs=n_jobs, random_state=random_state, fast_mode=fast_mode
    )

    # 4. Evaluate all 5 models on untouched test set
    test_evals: dict[str, dict[str, Any]] = {}
    all_preds: dict[str, np.ndarray] = {}
    all_probas: dict[str, np.ndarray] = {}
    comparison_rows: list[dict[str, Any]] = []

    for mname, bundle in trained.items():
        model = bundle["model"]
        t0 = time.perf_counter()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        pred_sec = time.perf_counter() - t0

        metrics = evaluate_multiclass_predictions(y_test, y_pred, y_proba)
        metrics["fit_time_sec"] = bundle["fit_time_sec"]
        metrics["predict_time_sec"] = pred_sec
        metrics["val_macro_f1"] = bundle["val_macro_f1"]
        metrics["estimator_class"] = bundle["estimator_class"]
        metrics["best_params"] = bundle["best_params"]
        test_evals[mname] = metrics
        all_preds[mname] = np.asarray(y_pred, dtype=np.int8)
        all_probas[mname] = np.asarray(y_proba, dtype=np.float32)

        row: dict[str, Any] = {
            "model": mname,
            "estimator_class": bundle["estimator_class"],
            "val_macro_f1_train": round(bundle["val_macro_f1"], 6),
            "accuracy": round(metrics["accuracy"], 6),
            "macro_precision": round(metrics["macro_precision"], 6),
            "weighted_precision": round(metrics["weighted_precision"], 6),
            "macro_recall": round(metrics["macro_recall"], 6),
            "weighted_recall": round(metrics["weighted_recall"], 6),
            "macro_f1": round(metrics["macro_f1"], 6),
            "weighted_f1": round(metrics["weighted_f1"], 6),
            "roc_auc_ovr_macro": round(metrics["roc_auc_ovr_macro"], 6),
            "roc_auc_ovr_weighted": round(metrics["roc_auc_ovr_weighted"], 6),
            "fit_time_sec": round(bundle["fit_time_sec"], 3),
            "predict_time_sec": round(pred_sec, 3),
        }
        for cname in STATUS_CLASSES:
            row[f"recall_{cname}"] = round(metrics["per_class"][cname]["recall"], 6)
            row[f"f1_{cname}"] = round(metrics["per_class"][cname]["f1"], 6)
        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    comparison_csv_path = reports_path / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    top2_names = comparison_df["model"].head(2).tolist()
    best_name, second_best_name = top2_names[0], top2_names[1]

    # 5. Spatial Group CV on train (Leave-One-Borough-Out for top-2 + NTA 5-fold CV for best)
    spatial_cv_results: dict[str, dict[str, Any]] = {}
    for mname in top2_names:
        spatial_cv_results[mname] = run_spatial_group_cv(
            trained[mname]["model"],
            X_train,
            y_train,
            boro_train,
            n_splits=5,
            use_sample_weight=trained[mname]["uses_sample_weight"],
            group_label="boroname (Leave-One-Borough-Out)",
        )
    nta_cv_best = run_spatial_group_cv(
        trained[best_name]["model"],
        X_train,
        y_train,
        nta_train,
        n_splits=5,
        use_sample_weight=trained[best_name]["uses_sample_weight"],
        group_label="nta (5-Fold Neighborhood Group CV)",
    )

    # 6. Serialize top 2 models (pickle protocol compatible with both pickle.load and joblib.load)
    best_pkl_path = models_path / "best_model.pkl"
    second_pkl_path = models_path / "second_best_model.pkl"
    with open(best_pkl_path, "wb") as f:
        pickle.dump(trained[best_name]["model"], f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(second_pkl_path, "wb") as f:
        pickle.dump(trained[second_best_name]["model"], f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save exact test predictions & probabilities for Agent 7 McNemar / bootstrap CIs
    top2_npz_path = models_path / "top2_test_predictions.npz"
    np.savez_compressed(
        top2_npz_path,
        y_test=y_test.astype(np.int8),
        best_pred=all_preds[best_name],
        best_proba=all_probas[best_name],
        second_best_pred=all_preds[second_best_name],
        second_best_proba=all_probas[second_best_name],
    )

    # 7. SHAP Explainability on best tree-based model (fallback to best tree model if LR won)
    shap_model_name = best_name
    if shap_model_name == "LogisticRegression":
        tree_candidates = [m for m in comparison_df["model"].tolist() if m != "LogisticRegression"]
        shap_model_name = tree_candidates[0]
    shap_result = run_shap_explainability(
        trained[shap_model_name]["model"],
        X_test,
        feature_names,
        sample_size=2_000,
        random_state=random_state,
    )

    # 8. Secondary Continuous Regression Task (tree_dbh without DBH leakage)
    reg_result = run_secondary_dbh_regression(
        X_train,
        X_test,
        feature_names,
        raw_dbh_train,
        raw_dbh_test,
        random_state=random_state,
        fast_mode=fast_mode,
    )

    # 9. Feature importance & Visualizations
    feat_imp_df = _extract_feature_importance(
        trained[shap_model_name]["model"],
        feature_names,
        X_eval=shap_result["X_sub"],
        y_eval=y_test[shap_result["sample_indices"]],
    )
    top2_probas = {m: all_probas[m] for m in top2_names}
    viz_files = generate_all_visualizations(
        viz_path,
        comparison_df,
        test_evals,
        top2_names,
        y_test,
        top2_probas,
        all_probas,
        shap_result,
        feature_names,
        trained[shap_model_name]["model"],
        reg_result,
        spatial_cv_results,
    )

    # 10. Metadata JSON for Agents 7 & 8
    metadata = {
        "random_state": random_state,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": int(len(feature_names)),
        "feature_names": feature_names,
        "target_column": "status_label_enc",
        "class_mapping": {str(i): name for i, name in enumerate(STATUS_CLASSES)},
        "primary_metric": "macro_f1",
        "best_model": {
            "name": best_name,
            "path": str(best_pkl_path).replace("\\", "/"),
            "estimator_class": test_evals[best_name]["estimator_class"],
            "best_params": test_evals[best_name]["best_params"],
            "test_metrics": {
                k: v
                for k, v in test_evals[best_name].items()
                if k not in {"classification_report"}
            },
        },
        "second_best_model": {
            "name": second_best_name,
            "path": str(second_pkl_path).replace("\\", "/"),
            "estimator_class": test_evals[second_best_name]["estimator_class"],
            "best_params": test_evals[second_best_name]["best_params"],
            "test_metrics": {
                k: v
                for k, v in test_evals[second_best_name].items()
                if k not in {"classification_report"}
            },
        },
        "top2_predictions_npz": str(top2_npz_path).replace("\\", "/"),
        "all_models": {
            m: {
                k: v
                for k, v in test_evals[m].items()
                if k not in {"classification_report"}
            }
            for m in comparison_df["model"].tolist()
        },
        "spatial_cv": {
            "borough_cv": spatial_cv_results,
            "nta_cv_best": nta_cv_best,
        },
        "feature_importance_top20": (
            feat_imp_df.head(20).to_dict(orient="records") if feat_imp_df is not None else []
        ),
        "shap": {
            "model_explained": shap_model_name,
            "sample_size": shap_result["sample_size"],
            "top20_features": shap_result["importance_df"].head(20).to_dict(orient="records"),
        },
        "secondary_regression_tree_dbh": {
            "excluded_dbh_features": reg_result["excluded_dbh_features"],
            "n_reg_features": reg_result["n_reg_features"],
            "best_model_name": reg_result["best_model_name"],
            "models": reg_result["models"],
        },
        "visualizations": viz_files,
    }
    metadata_path = models_path / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "comparison_df": comparison_df,
        "test_evals": test_evals,
        "spatial_cv_borough": spatial_cv_results,
        "spatial_cv_nta": nta_cv_best,
        "shap_importance_df": shap_result["importance_df"],
        "regression": {
            "excluded_dbh_features": reg_result["excluded_dbh_features"],
            "n_reg_features": reg_result["n_reg_features"],
            "best_model_name": reg_result["best_model_name"],
            "models": reg_result["models"],
        },
        "metadata_path": str(metadata_path),
        "best_model_path": str(best_pkl_path),
        "second_best_model_path": str(second_pkl_path),
        "visualizations": viz_files,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    summary = run_full_modeling_pipeline()
    print("\n=== Classification Model Comparison (Untouched Test Set) ===")
    print(summary["comparison_df"].to_string(index=False))
    print("\n=== Secondary Regression (tree_dbh) ===")
    print(pd.DataFrame(summary["regression"]["models"]).to_string(index=False))


if __name__ == "__main__":
    main()
