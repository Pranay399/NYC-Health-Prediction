"""End-to-end tests for MLflow tracking, Model Registry, and FastAPI deployment."""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

import deployment.app as app_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, module_alias: str) -> Any:
    """Import a local module by path without shadowing site-packages mlflow."""
    mod_path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_alias, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = mod
    spec.loader.exec_module(mod)
    return mod


mlflow_tracking = _load_module("mlflow/mlflow_tracking.py", "local_mlflow_tracking_test")
model_registry = _load_module("mlflow/model_registry.py", "local_model_registry_test")


def _valid_tree_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tree_dbh": 6.0,
        "boroname": "Brooklyn",
        "tree_loc": "Front",
        "pit_type": "Sidewalk Pit",
        "soil_lvl": "Level",
        "spc_latin": "PYRUS CALLERYANA",
        "spc_common": "PEAR, CALLERY",
        "latitude": 40.63265321,
        "longitude": -74.00024499,
        "cen_year": 2005,
        "address": "1139 57 STREET",
        "zipcode": 11219,
        "nta": "BK88",
        "horz_plant": "Yes",
        "wire_prime": "Yes",
    }
    payload.update(overrides)
    return payload


def test_populated_mlflow_tracking_and_registry_end_to_end() -> None:
    """Verify live mlflow/mlflow.db holds all 5 runs and registered XGBClassifier v1."""
    db_path = PROJECT_ROOT / "mlflow" / "mlflow.db"
    assert db_path.is_file(), "mlflow/mlflow.db must exist after running model_registry.py"

    import mlflow
    from mlflow.tracking import MlflowClient

    uri = mlflow_tracking.build_sqlite_tracking_uri(db_path)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp = client.get_experiment_by_name(mlflow_tracking.DEFAULT_EXPERIMENT_NAME)
    assert exp is not None

    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 5

    cmp_df = pd.read_csv(PROJECT_ROOT / "reports" / "model_comparison.csv")
    runs_by_model = {r.data.tags.get("model_name"): r for r in runs}
    assert set(runs_by_model.keys()) == set(cmp_df["model"].tolist())

    for _, row in cmp_df.iterrows():
        run = runs_by_model[row["model"]]
        assert run.data.metrics["macro_f1"] == pytest.approx(float(row["macro_f1"]), abs=1e-5)
        assert run.data.metrics["accuracy"] == pytest.approx(float(row["accuracy"]), abs=1e-5)
        assert run.data.params["n_train"] == "414660"
        assert run.data.params["n_test"] == "177712"
        assert run.data.params["n_features"] == "76"
        assert "python_version" in run.data.tags

    # Verify registered winning XGBClassifier loads and predicts
    model, reg_meta = model_registry.load_registered_model(
        registered_model_name=model_registry.DEFAULT_REGISTERED_MODEL_NAME,
        alias=model_registry.DEFAULT_MODEL_ALIAS,
        db_path=db_path,
    )
    assert reg_meta["registered_model_name"] == "nyc-street-tree-health-xgb"
    assert reg_meta["version"] == "1"
    assert isinstance(model, XGBClassifier)

    probe = np.zeros((2, 76), dtype=np.float32)
    probs = model.predict_proba(probe)
    assert probs.shape == (2, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    mlflow.end_run()


def test_isolated_mlflow_tracking_and_registration_cycle(tmp_path: Path) -> None:
    """Verify mlflow_tracking + model_registry work end-to-end in an isolated SQLite DB."""
    import joblib

    meta_src = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    feature_names = meta_src["feature_names"]

    # Build a tiny fast XGBClassifier for isolated serialization test
    rng = np.random.default_rng(42)
    X_syn = rng.normal(size=(40, len(feature_names))).astype(np.float32)
    y_syn = np.tile(np.arange(4, dtype=np.int32), 10)
    tiny_xgb = XGBClassifier(n_estimators=3, max_depth=2, random_state=42, n_jobs=1)
    tiny_xgb.fit(X_syn, y_syn)

    best_pkl = tmp_path / "best_model.pkl"
    second_pkl = tmp_path / "second_best_model.pkl"
    joblib.dump(tiny_xgb, best_pkl)
    # Reuse tiny classifier only for isolated second-best artifact test? No, omit second_best_model.pkl
    # to test clean handling when optional second artifact is absent, while all 5 runs still log.

    meta_path = tmp_path / "model_metadata.json"
    meta_path.write_text(json.dumps(meta_src), encoding="utf-8")
    cmp_path = tmp_path / "model_comparison.csv"
    cmp_path.write_text(
        (PROJECT_ROOT / "reports" / "model_comparison.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    iso_db = tmp_path / "iso_mlflow.db"
    iso_art = tmp_path / "iso_artifacts"
    summary = mlflow_tracking.log_candidate_models_to_mlflow(
        db_path=iso_db,
        artifact_dir=iso_art,
        metadata_path=meta_path,
        comparison_csv_path=cmp_path,
        best_model_path=best_pkl,
        second_best_model_path=second_pkl,
        viz_dir=tmp_path / "no_viz",
    )
    assert len(summary["runs"]) == 5
    best_run_id = summary["best_run"]["run_id"]

    reg_info = model_registry.register_winning_model(
        run_id=best_run_id,
        model_uri=summary["best_run"]["model_uri"],
        registered_model_name="iso-test-xgb",
        db_path=iso_db,
    )
    assert reg_info["version"] == "1"

    loaded_model, loaded_meta = model_registry.load_registered_model(
        registered_model_name="iso-test-xgb",
        db_path=iso_db,
    )
    assert loaded_meta["run_id"] == best_run_id
    assert loaded_model.predict_proba(X_syn[:2]).shape == (2, 4)
    gc.collect()


def test_fastapi_health_and_model_info() -> None:
    """Verify GET /health and GET /model-info return live registered model metadata."""
    with TestClient(app_module.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["transformer_loaded"] is True
        assert health_data["registered_model_name"] == "nyc-street-tree-health-xgb"
        assert health_data["model_version"] == "1"
        assert health_data["model_alias"] == "champion"
        assert health_data["feature_count"] == 76

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info_data = info_resp.json()
        assert info_data["registered_model_name"] == "nyc-street-tree-health-xgb"
        assert info_data["model_version"] == "1"
        assert info_data["n_features"] == 76
        assert len(info_data["feature_names"]) == 76
        assert info_data["class_mapping"] == {
            "0": "Dead",
            "1": "Excellent",
            "2": "Good",
            "3": "Poor",
        }
        assert info_data["test_metrics"]["macro_f1"] == pytest.approx(0.529753, abs=1e-5)


def test_fastapi_predict_valid_and_reproducible() -> None:
    """Verify valid prediction payload, class probabilities, timestamp, and reproducibility."""
    payload = _valid_tree_payload()
    with TestClient(app_module.app) as client:
        r1 = client.post("/predict", json=payload)
        r2 = client.post("/predict", json=payload)

    assert r1.status_code == 200
    assert r2.status_code == 200
    d1 = r1.json()
    d2 = r2.json()

    assert d1["status"] in {"Excellent", "Good", "Poor", "Dead"}
    assert d1["model_version"] == "nyc-street-tree-health-xgb/v1"
    assert d1["unknown_dead_masked"] is False

    # Verify UTC ISO-8601 timestamp
    ts = datetime.fromisoformat(d1["prediction_timestamp"])
    assert ts.tzinfo is not None

    probs = d1["probabilities"]
    assert set(probs.keys()) == {"Excellent", "Good", "Poor", "Dead"}
    for val in probs.values():
        assert 0.0 <= val <= 1.0
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)

    # Reproducibility across repeated identical payloads
    assert d1["status"] == d2["status"]
    assert d1["probabilities"] == d2["probabilities"]
    assert d1["model_version"] == d2["model_version"]


def test_fastapi_unknown_dead_masking_parity() -> None:
    """Verify 'Unknown Dead' is masked to 'UNKNOWN' identically to training."""
    p_unknown_dead = _valid_tree_payload(
        spc_latin="Unknown Dead",
        spc_common="Unknown Dead",
    )
    p_unknown = _valid_tree_payload(
        spc_latin="UNKNOWN",
        spc_common="UNKNOWN",
    )
    with TestClient(app_module.app) as client:
        r_ud = client.post("/predict", json=p_unknown_dead)
        r_uk = client.post("/predict", json=p_unknown)

    assert r_ud.status_code == 200
    assert r_uk.status_code == 200
    d_ud = r_ud.json()
    d_uk = r_uk.json()

    assert d_ud["unknown_dead_masked"] is True
    assert d_uk["unknown_dead_masked"] is False
    assert d_ud["status"] == d_uk["status"]
    assert d_ud["probabilities"] == d_uk["probabilities"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Missing required fields
        {k: v for k, v in _valid_tree_payload().items() if k != "tree_dbh"},
        {k: v for k, v in _valid_tree_payload().items() if k != "boroname"},
        # Invalid categorical values
        _valid_tree_payload(boroname="JerseyCity"),
        _valid_tree_payload(pit_type="PlanterBox"),
        _valid_tree_payload(soil_lvl="Deep"),
        _valid_tree_payload(tree_loc="Rooftop"),
        # Numerical boundary violations
        _valid_tree_payload(tree_dbh=-3.0),
        _valid_tree_payload(tree_dbh=500.0),
        _valid_tree_payload(latitude=35.0),
        _valid_tree_payload(longitude=-80.0),
        _valid_tree_payload(zipcode=99999),
        # Blank species or unexpected extra field
        _valid_tree_payload(spc_latin="   "),
        _valid_tree_payload(unexpected_field="boom"),
    ],
)
def test_fastapi_predict_validation_errors_422(bad_payload: dict[str, Any]) -> None:
    """Verify missing required inputs, invalid categories, and boundary violations return 422."""
    with TestClient(app_module.app) as client:
        resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_fastapi_missing_model_returns_503(tmp_path: Path) -> None:
    """Verify clear 503 error handling when registered MLflow model cannot be loaded."""
    broken_app = app_module.create_app(
        db_path=tmp_path / "nonexistent.db",
        registered_model_name="missing-model",
    )
    client = TestClient(broken_app, raise_server_exceptions=False)
    resp = client.get("/health")
    assert resp.status_code == 503
    assert "Service unhealthy" in resp.json()["detail"]
