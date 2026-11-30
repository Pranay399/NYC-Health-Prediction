"""MLflow Model Registry management and loading helpers for NYC Street Tree Health.

Registers the winning ``XGBClassifier`` run into the local SQLite MLflow Model
Registry (``sqlite:///mlflow/mlflow.db``), assigns the ``champion`` alias, and
exposes deterministic loading helpers for FastAPI serving and tests.
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import importlib.util
import json
import logging
from pathlib import Path
from typing import Any, Optional

import mlflow
import mlflow.xgboost
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow" / "mlflow.db"
DEFAULT_REGISTERED_MODEL_NAME = "nyc-street-tree-health-xgb"
DEFAULT_MODEL_ALIAS = "champion"


def _load_tracking_module() -> Any:
    """Load local mlflow/mlflow_tracking.py without shadowing the mlflow site-package."""
    tracking_path = Path(__file__).resolve().with_name("mlflow_tracking.py")
    spec = importlib.util.spec_from_file_location("local_mlflow_tracking", tracking_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load tracking module at {tracking_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_sqlite_registry_uri(db_path: str | Path = DEFAULT_MLFLOW_DB_PATH) -> str:
    """Return the SQLAlchemy SQLite URI for the local MLflow Model Registry."""
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved.as_posix()}"


def register_winning_model(
    *,
    run_id: str,
    model_uri: Optional[str] = None,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    db_path: str | Path = DEFAULT_MLFLOW_DB_PATH,
    alias: str = DEFAULT_MODEL_ALIAS,
    tags: Optional[dict[str, str]] = None,
    description: Optional[str] = None,
) -> dict[str, Any]:
    """Register the winning XGBClassifier run in the local SQLite MLflow Model Registry."""
    registry_uri = build_sqlite_registry_uri(db_path)
    mlflow.set_tracking_uri(registry_uri)
    mlflow.set_registry_uri(registry_uri)
    client = MlflowClient(tracking_uri=registry_uri, registry_uri=registry_uri)

    source_uri = model_uri or f"runs:/{run_id}/model"

    # Reuse existing version if this exact run_id was already registered under registered_model_name
    existing_versions = []
    try:
        existing_versions = client.search_model_versions(f"name = '{registered_model_name}'")
    except MlflowException:
        existing_versions = []

    matching = [v for v in existing_versions if v.run_id == run_id]
    if matching:
        mv = sorted(matching, key=lambda v: int(v.version))[-1]
        version_str = str(mv.version)
        logger.info(
            "Reusing existing registered model '%s' version %s for run_id=%s",
            registered_model_name,
            version_str,
            run_id,
        )
    else:
        mv = mlflow.register_model(model_uri=source_uri, name=registered_model_name)
        version_str = str(mv.version)
        logger.info(
            "Registered model '%s' version %s from %s",
            registered_model_name,
            version_str,
            source_uri,
        )

    desc = description or (
        "Winning multiclass NYC Street Tree Health classifier (XGBClassifier, "
        "Test Macro F1=0.5298, Macro OvR ROC-AUC=0.8574, 76 leakage-free features)."
    )
    client.update_registered_model(name=registered_model_name, description=desc)
    client.update_model_version(name=registered_model_name, version=version_str, description=desc)

    default_tags = {
        "model_family": "XGBClassifier",
        "primary_metric": "macro_f1",
        "source_run_id": run_id,
    }
    if tags:
        default_tags.update({str(k): str(v) for k, v in tags.items()})
    for tk, tv in default_tags.items():
        client.set_model_version_tag(
            name=registered_model_name,
            version=version_str,
            key=tk,
            value=tv,
        )

    if alias:
        client.set_registered_model_alias(
            name=registered_model_name,
            alias=alias,
            version=version_str,
        )

    return {
        "registered_model_name": registered_model_name,
        "version": version_str,
        "alias": alias,
        "run_id": run_id,
        "source_uri": source_uri,
        "models_uri": f"models:/{registered_model_name}/{version_str}",
        "alias_uri": f"models:/{registered_model_name}@{alias}" if alias else None,
        "registry_uri": registry_uri,
    }


def get_registered_model_metadata(
    *,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    version: Optional[str | int] = None,
    alias: Optional[str] = DEFAULT_MODEL_ALIAS,
    db_path: str | Path = DEFAULT_MLFLOW_DB_PATH,
) -> dict[str, Any]:
    """Fetch registered model version, source URI, and run metrics from MLflow."""
    registry_uri = build_sqlite_registry_uri(db_path)
    client = MlflowClient(tracking_uri=registry_uri, registry_uri=registry_uri)

    if version is not None:
        mv = client.get_model_version(name=registered_model_name, version=str(version))
        model_uri = f"models:/{registered_model_name}/{mv.version}"
    elif alias:
        try:
            mv = client.get_model_version_by_alias(name=registered_model_name, alias=alias)
            model_uri = f"models:/{registered_model_name}@{alias}"
        except MlflowException:
            versions = client.search_model_versions(f"name = '{registered_model_name}'")
            if not versions:
                raise
            mv = sorted(versions, key=lambda v: int(v.version))[-1]
            model_uri = f"models:/{registered_model_name}/{mv.version}"
    else:
        versions = client.search_model_versions(f"name = '{registered_model_name}'")
        if not versions:
            raise MlflowException(f"No versions found for registered model {registered_model_name!r}")
        mv = sorted(versions, key=lambda v: int(v.version))[-1]
        model_uri = f"models:/{registered_model_name}/{mv.version}"

    run = client.get_run(mv.run_id)
    return {
        "registered_model_name": registered_model_name,
        "version": str(mv.version),
        "alias": alias,
        "model_uri": model_uri,
        "run_id": mv.run_id,
        "source": mv.source,
        "status": mv.status,
        "tags": dict(mv.tags or {}),
        "run_metrics": dict(run.data.metrics or {}),
        "run_params": dict(run.data.params or {}),
        "registry_uri": registry_uri,
    }


def load_registered_model(
    *,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    version: Optional[str | int] = None,
    alias: Optional[str] = DEFAULT_MODEL_ALIAS,
    db_path: str | Path = DEFAULT_MLFLOW_DB_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the registered XGBClassifier model and its MLflow registry metadata."""
    meta = get_registered_model_metadata(
        registered_model_name=registered_model_name,
        version=version,
        alias=alias,
        db_path=db_path,
    )
    mlflow.set_tracking_uri(meta["registry_uri"])
    mlflow.set_registry_uri(meta["registry_uri"])
    model = mlflow.xgboost.load_model(meta["model_uri"])
    return model, meta


def populate_tracking_and_register(
    *,
    db_path: str | Path = DEFAULT_MLFLOW_DB_PATH,
    artifact_dir: str | Path = PROJECT_ROOT / "mlflow" / "mlartifacts",
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
) -> dict[str, Any]:
    """Run MLflow tracking for all 5 candidate models and register the winning XGBClassifier."""
    tracking_mod = _load_tracking_module()
    tracking_summary = tracking_mod.log_candidate_models_to_mlflow(
        db_path=db_path,
        artifact_dir=artifact_dir,
    )
    best_run = tracking_summary["best_run"]
    reg_info = register_winning_model(
        run_id=best_run["run_id"],
        model_uri=best_run["model_uri"],
        registered_model_name=registered_model_name,
        db_path=db_path,
        tags={
            "macro_f1": f"{best_run['macro_f1']:.6f}",
            "accuracy": f"{best_run['accuracy']:.6f}",
            "roc_auc_ovr_macro": f"{best_run['roc_auc_ovr_macro']:.6f}",
        },
    )
    return {
        "tracking": tracking_summary,
        "registry": reg_info,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    result = populate_tracking_and_register()
    print(json.dumps(result, indent=2))
