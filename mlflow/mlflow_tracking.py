"""MLflow experiment tracking for NYC Street Tree Health Prediction.

Logs all 5 evaluated candidate model families into a local SQLite MLflow
tracking backend (``sqlite:///mlflow/mlflow.db``) using verified artifacts
and metrics from ``reports/model_comparison.csv``, ``models/model_metadata.json``,
``models/best_model.pkl``, ``models/second_best_model.pkl``, and
``reports/model_visualizations/`` without retraining from scratch.
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import importlib.metadata
import json
import logging
import platform
import tempfile
from pathlib import Path
from typing import Any, Optional

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow" / "mlflow.db"
DEFAULT_MLFLOW_ARTIFACT_DIR = PROJECT_ROOT / "mlflow" / "mlartifacts"
DEFAULT_EXPERIMENT_NAME = "nyc-street-tree-health-prediction"

TRACKED_LIBRARIES: tuple[str, ...] = (
    "mlflow",
    "xgboost",
    "scikit-learn",
    "pandas",
    "numpy",
    "shap",
    "fastapi",
    "uvicorn",
    "joblib",
)


def build_sqlite_tracking_uri(db_path: str | Path = DEFAULT_MLFLOW_DB_PATH) -> str:
    """Build a cross-platform SQLAlchemy SQLite URI for MLflow."""
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved.as_posix()}"


def get_environment_versions() -> dict[str, str]:
    """Collect exact Python and installed library versions."""
    versions: dict[str, str] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in TRACKED_LIBRARIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _format_classification_report(per_class: dict[str, dict[str, Any]], accuracy: float) -> str:
    """Render a clean sklearn-style text classification report from metadata."""
    lines = [
        f"{'class':<14} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}",
        "-" * 58,
    ]
    total_support = 0
    for cls_name, stats in per_class.items():
        sup = int(stats["support"])
        total_support += sup
        lines.append(
            f"{cls_name:<14} {stats['precision']:>10.4f} {stats['recall']:>10.4f} "
            f"{stats['f1']:>10.4f} {sup:>10d}"
        )
    lines.append("-" * 58)
    lines.append(f"{'accuracy':<14} {'':>10} {'':>10} {accuracy:>10.4f} {total_support:>10d}")
    return "\n".join(lines) + "\n"


def ensure_experiment(
    *,
    tracking_uri: str,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    artifact_dir: str | Path = DEFAULT_MLFLOW_ARTIFACT_DIR,
) -> str:
    """Create or retrieve the MLflow experiment with a deterministic local artifact store."""
    art_path = Path(artifact_dir).resolve()
    art_path.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        if existing.lifecycle_stage == "deleted":
            client.restore_experiment(existing.experiment_id)
        return str(existing.experiment_id)
    return str(client.create_experiment(experiment_name, artifact_location=art_path.as_uri()))


def log_candidate_models_to_mlflow(
    *,
    db_path: str | Path = DEFAULT_MLFLOW_DB_PATH,
    artifact_dir: str | Path = DEFAULT_MLFLOW_ARTIFACT_DIR,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    metadata_path: str | Path = PROJECT_ROOT / "models" / "model_metadata.json",
    comparison_csv_path: str | Path = PROJECT_ROOT / "reports" / "model_comparison.csv",
    best_model_path: str | Path = PROJECT_ROOT / "models" / "best_model.pkl",
    second_best_model_path: str | Path = PROJECT_ROOT / "models" / "second_best_model.pkl",
    viz_dir: str | Path = PROJECT_ROOT / "reports" / "model_visualizations",
) -> dict[str, Any]:
    """Log all 5 candidate runs, artifacts, metrics, and models to local SQLite MLflow."""
    meta_file = Path(metadata_path)
    cmp_file = Path(comparison_csv_path)
    if not meta_file.is_file():
        raise FileNotFoundError(f"Model metadata not found: {meta_file}")
    if not cmp_file.is_file():
        raise FileNotFoundError(f"Model comparison CSV not found: {cmp_file}")

    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    comparison_df = pd.read_csv(cmp_file)
    cmp_by_model = comparison_df.set_index("model").to_dict(orient="index")

    tracking_uri = build_sqlite_tracking_uri(db_path)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    experiment_id = ensure_experiment(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_dir=artifact_dir,
    )

    env_versions = get_environment_versions()
    feature_names: list[str] = list(metadata.get("feature_names", []))
    class_mapping: dict[str, str] = dict(metadata.get("class_mapping", {}))
    best_model_name = str(metadata["best_model"]["name"])
    second_best_name = str(metadata["second_best_model"]["name"])

    dataset_info = {
        "dataset_path": "data/processed/transformed_dataset.csv",
        "n_train": int(metadata["n_train"]),
        "n_test": int(metadata["n_test"]),
        "n_total": int(metadata["n_train"]) + int(metadata["n_test"]),
        "n_features": int(metadata["n_features"]),
        "feature_names": feature_names,
        "target_column": metadata.get("target_column", "status_label_enc"),
        "class_mapping": class_mapping,
        "random_state": int(metadata.get("random_state", 42)),
        "primary_metric": metadata.get("primary_metric", "macro_f1"),
        "environment_versions": env_versions,
    }

    # Lightweight input example for signature inference (zero-leakage synthetic float32 frame)
    input_example = pd.DataFrame(
        np.zeros((1, len(feature_names)), dtype=np.float32),
        columns=feature_names,
    ) if feature_names else None

    logged_runs: list[dict[str, Any]] = []
    all_models_meta: dict[str, Any] = metadata["all_models"]
    spatial_borough = metadata.get("spatial_cv", {}).get("borough_cv", {})
    spatial_nta = metadata.get("spatial_cv", {}).get("nta_cv_best", {})

    for rank_idx, (model_name, model_eval) in enumerate(all_models_meta.items(), start=1):
        is_best = model_name == best_model_name
        is_second = model_name == second_best_name

        with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as run:
            run_id = run.info.run_id

            # Tags
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "estimator_class": str(model_eval.get("estimator_class", model_name)),
                    "rank_by_macro_f1": str(rank_idx),
                    "is_best_model": str(is_best).lower(),
                    "is_second_best_model": str(is_second).lower(),
                    "random_state": str(metadata.get("random_state", 42)),
                    "source_script": "src/models/model_training.py",
                    "dataset_source": "data/processed/transformed_dataset.csv",
                    "python_version": env_versions["python_version"],
                    "mlflow_version": env_versions["mlflow"],
                    "xgboost_version": env_versions["xgboost"],
                    "sklearn_version": env_versions["scikit-learn"],
                }
            )

            # Hyperparameters + dataset split parameters
            params_to_log: dict[str, Any] = {
                "model_name": model_name,
                "estimator_class": model_eval.get("estimator_class", model_name),
                "n_train": int(metadata["n_train"]),
                "n_test": int(metadata["n_test"]),
                "n_features": int(metadata["n_features"]),
                "random_state": int(metadata.get("random_state", 42)),
                "split_strategy": "stratified_70_30",
                "primary_metric": metadata.get("primary_metric", "macro_f1"),
            }
            for hp_k, hp_v in model_eval.get("best_params", {}).items():
                params_to_log[f"hp_{hp_k}"] = hp_v
            mlflow.log_params(params_to_log)

            # Core + per-class metrics
            metrics_to_log: dict[str, float] = {
                "val_macro_f1_train": float(model_eval["val_macro_f1"]),
                "accuracy": float(model_eval["accuracy"]),
                "macro_precision": float(model_eval["macro_precision"]),
                "weighted_precision": float(model_eval["weighted_precision"]),
                "macro_recall": float(model_eval["macro_recall"]),
                "weighted_recall": float(model_eval["weighted_recall"]),
                "macro_f1": float(model_eval["macro_f1"]),
                "weighted_f1": float(model_eval["weighted_f1"]),
                "roc_auc_ovr_macro": float(model_eval["roc_auc_ovr_macro"]),
                "roc_auc_ovr_weighted": float(model_eval["roc_auc_ovr_weighted"]),
                "fit_time_sec": float(model_eval["fit_time_sec"]),
                "predict_time_sec": float(model_eval["predict_time_sec"]),
            }
            per_class = model_eval.get("per_class", {})
            for cls_name, cls_stats in per_class.items():
                metrics_to_log[f"precision_{cls_name}"] = float(cls_stats["precision"])
                metrics_to_log[f"recall_{cls_name}"] = float(cls_stats["recall"])
                metrics_to_log[f"f1_{cls_name}"] = float(cls_stats["f1"])

            if model_name in spatial_borough:
                metrics_to_log["spatial_cv_borough_mean_macro_f1"] = float(
                    spatial_borough[model_name]["mean_macro_f1"]
                )
                metrics_to_log["spatial_cv_borough_std_macro_f1"] = float(
                    spatial_borough[model_name]["std_macro_f1"]
                )
                metrics_to_log["spatial_cv_borough_mean_accuracy"] = float(
                    spatial_borough[model_name]["mean_accuracy"]
                )
            if is_best and spatial_nta:
                metrics_to_log["spatial_cv_nta_mean_macro_f1"] = float(spatial_nta["mean_macro_f1"])
                metrics_to_log["spatial_cv_nta_std_macro_f1"] = float(spatial_nta["std_macro_f1"])

            mlflow.log_metrics(metrics_to_log)

            # Artifacts: confusion matrix, classification report, dataset/env JSON, feature importance
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                cm_file = tmp_path / "confusion_matrix.json"
                cm_file.write_text(
                    json.dumps(
                        {
                            "model_name": model_name,
                            "class_mapping": class_mapping,
                            "confusion_matrix": model_eval["confusion_matrix"],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(cm_file), artifact_path="evaluation")

                rep_file = tmp_path / "classification_report.txt"
                rep_file.write_text(
                    _format_classification_report(per_class, float(model_eval["accuracy"])),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(rep_file), artifact_path="evaluation")

                ds_file = tmp_path / "dataset_and_env_info.json"
                ds_file.write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(ds_file), artifact_path="metadata")

                if model_name in cmp_by_model:
                    cmp_row_file = tmp_path / "comparison_row.json"
                    cmp_row_file.write_text(json.dumps(cmp_by_model[model_name], indent=2), encoding="utf-8")
                    mlflow.log_artifact(str(cmp_row_file), artifact_path="evaluation")

                if is_best:
                    fi_file = tmp_path / "feature_importance_top20.json"
                    fi_file.write_text(
                        json.dumps(metadata.get("feature_importance_top20", []), indent=2),
                        encoding="utf-8",
                    )
                    mlflow.log_artifact(str(fi_file), artifact_path="explainability")

                    shap_file = tmp_path / "shap_top20.json"
                    shap_file.write_text(json.dumps(metadata.get("shap", {}), indent=2), encoding="utf-8")
                    mlflow.log_artifact(str(shap_file), artifact_path="explainability")
                else:
                    spec_file = tmp_path / "candidate_model_spec.json"
                    spec_file.write_text(
                        json.dumps(
                            {
                                "model_name": model_name,
                                "estimator_class": model_eval.get("estimator_class"),
                                "best_params": model_eval.get("best_params"),
                                "serialized_pickle_available": is_second,
                                "serialized_path": (
                                    str(second_best_model_path) if is_second else None
                                ),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    mlflow.log_artifact(str(spec_file), artifact_path="model_spec")

            # Shared comparison & visualizations on winning run (plus comparison CSV on all runs)
            mlflow.log_artifact(str(cmp_file), artifact_path="reports")
            viz_path = Path(viz_dir)
            if is_best and viz_path.is_dir():
                mlflow.log_artifact(str(meta_file), artifact_path="reports")
                for png in sorted(viz_path.glob("*.png")):
                    mlflow.log_artifact(str(png), artifact_path="visualizations")

            # Log native MLflow model artifacts for serialized top-2 models
            model_uri: Optional[str] = None
            if is_best and Path(best_model_path).is_file():
                best_est = joblib.load(best_model_path)
                signature = (
                    infer_signature(input_example, best_est.predict_proba(input_example.to_numpy(dtype=np.float32)))
                    if input_example is not None
                    else None
                )
                xgb_reqs = [
                    f"xgboost=={env_versions['xgboost']}",
                    f"scikit-learn=={env_versions['scikit-learn']}",
                    f"numpy=={env_versions['numpy']}",
                    f"pandas=={env_versions['pandas']}",
                ]
                model_info = mlflow.xgboost.log_model(
                    best_est,
                    name="model",
                    input_example=input_example,
                    signature=signature,
                    pip_requirements=xgb_reqs,
                )
                model_uri = model_info.model_uri
            elif is_second and Path(second_best_model_path).is_file():
                second_est = joblib.load(second_best_model_path)
                signature = (
                    infer_signature(input_example, second_est.predict_proba(input_example.to_numpy(dtype=np.float32)))
                    if input_example is not None
                    else None
                )
                sk_reqs = [
                    f"scikit-learn=={env_versions['scikit-learn']}",
                    f"numpy=={env_versions['numpy']}",
                    f"pandas=={env_versions['pandas']}",
                ]
                model_info = mlflow.sklearn.log_model(
                    second_est,
                    name="model",
                    input_example=input_example,
                    signature=signature,
                    pip_requirements=sk_reqs,
                    skops_trusted_types=[
                        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
                    ],
                )
                model_uri = model_info.model_uri

            logged_runs.append(
                {
                    "rank": rank_idx,
                    "model_name": model_name,
                    "run_id": run_id,
                    "macro_f1": float(model_eval["macro_f1"]),
                    "accuracy": float(model_eval["accuracy"]),
                    "roc_auc_ovr_macro": float(model_eval["roc_auc_ovr_macro"]),
                    "model_uri": model_uri,
                    "is_best_model": is_best,
                }
            )
            logger.info(
                "Logged MLflow run %s (%s): macro_f1=%.4f, model_uri=%s",
                run_id,
                model_name,
                float(model_eval["macro_f1"]),
                model_uri,
            )

    best_run_entry = next(r for r in logged_runs if r["is_best_model"])
    return {
        "tracking_uri": tracking_uri,
        "registry_uri": tracking_uri,
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "environment_versions": env_versions,
        "best_run": best_run_entry,
        "runs": logged_runs,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    summary = log_candidate_models_to_mlflow()
    print(json.dumps(summary, indent=2))
