"""End-to-end synthetic integration test across the full NYC Street Tree Health pipeline.

Exercises:
    ViyaConnector -> data_understanding -> preprocessing_pipeline
    -> TreeFeaturePipeline -> model_training -> model_ab_testing
    -> MLflow tracking/registry -> FastAPI /health, /model-info, /predict parity
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import deployment.app as app_module
from src.data.data_understanding import (
    audit_data_quality,
    build_data_dictionary,
    load_dataset_via_viya,
)
from src.data.viya_connector import ViyaConfig, ViyaConnector
from src.evaluation.model_ab_testing import run_full_ab_testing_pipeline
from src.features.feature_engineering import (
    IDENTIFIER_AND_LEAKAGE_DROP_COLS,
    run_feature_engineering_pipeline,
)
from src.models.model_training import STATUS_CLASSES, run_full_modeling_pipeline
from src.preprocessing.preprocessing_pipeline import run_preprocessing_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_local_module(rel_path: str, alias: str) -> Any:
    """Load local mlflow/*.py without colliding with site-packages mlflow."""
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_raw_census_csv(csv_path: Path, n_rows: int = 180, seed: int = 42) -> Path:
    """Create a synthetic 54-column raw CSV mirroring NYC 2005 Tree Census schema & quirks."""
    rng = np.random.default_rng(seed)
    boroughs = ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]
    borocodes = {"Manhattan": 1, "Bronx": 2, "Brooklyn": 3, "Queens": 4, "Staten Island": 5}
    boro_lats = {"Manhattan": 40.78, "Bronx": 40.85, "Brooklyn": 40.65, "Queens": 40.73, "Staten Island": 40.58}
    boro_lons = {"Manhattan": -73.97, "Bronx": -73.88, "Brooklyn": -73.95, "Queens": -73.82, "Staten Island": -74.15}

    # Stratified status classes with distinct nonlinear feature patterns
    statuses = np.array(
        ["Dead"] * 18 + ["Poor"] * 36 + ["Excellent"] * 46 + ["Good"] * (n_rows - 100),
        dtype=object,
    )
    rng.shuffle(statuses)

    rows: list[dict[str, Any]] = []
    binary_cols = [
        "vert_other", "vert_pgrd", "vert_tgrd", "vert_wall",
        "horz_blck", "horz_grate", "horz_plant", "horz_other",
        "sidw_crack", "sidw_raise",
        "wire_htap", "wire_prime", "wire_2nd", "wire_other",
        "inf_canopy", "inf_guard", "inf_wires", "inf_paving",
        "inf_outlet", "inf_shoes", "inf_lights", "inf_other",
    ]

    for i in range(n_rows):
        status = str(statuses[i])
        boro = boroughs[i % len(boroughs)]
        bcode = borocodes[boro]
        lat = round(boro_lats[boro] + float(rng.uniform(-0.02, 0.02)), 6)
        lon = round(boro_lons[boro] + float(rng.uniform(-0.02, 0.02)), 6)

        # Nonlinear class signal so XGBoost/trees cleanly separate classes
        if status == "Dead":
            dbh = float(rng.choice([2, 3, 4, 5]))
            trunk_dmg = "Unknown" if i % 2 == 0 else "Cavity"
            spc_lat, spc_com = ("Unknown Dead", "Unknown Dead") if i % 3 == 0 else ("ACER PLATANOIDES", "MAPLE, NORWAY")
            pit_type = "Sidewalk Pit"
            soil_lvl = "Below"
            inf_paving = "Yes"
        elif status == "Poor":
            dbh = float(rng.integers(8, 18))
            trunk_dmg = "Cavity" if i % 2 == 0 else "Trunk Wound"
            spc_lat, spc_com = ("ACER PLATANOIDES", "MAPLE, NORWAY")
            pit_type = "Sidewalk Pit"
            soil_lvl = "Below"
            inf_paving = "Yes"
        elif status == "Excellent":
            dbh = float(rng.integers(14, 30))
            trunk_dmg = np.nan
            spc_lat, spc_com = ("PYRUS CALLERYANA", "PEAR, CALLERY")
            pit_type = "Lawn"
            soil_lvl = "Level"
            inf_paving = "No"
        else:  # Good
            dbh = float(rng.integers(6, 24))
            trunk_dmg = np.nan if i % 4 != 0 else "Torn Bark"
            spc_lat, spc_com = ("PLATANUS ACERIFOLIA", "LONDON PLANETREE")
            pit_type = "Continuous Pit" if i % 2 == 0 else "Sidewalk Pit"
            soil_lvl = "Level"
            inf_paving = "No"

        # Inject realistic raw data quirks on specific rows
        oid_str = f'\ufeff"      {1000 + i}"' if i == 0 else f"      {1000 + i}"
        boroname_raw = "5" if (boro == "Staten Island" and i % 2 == 0) else boro
        cen_year_raw = 0 if i == 5 else (2006 if i % 3 == 0 else 2005)
        if i == 1:
            dbh = -1.0
        elif i == 2:
            dbh = 0.0
        elif i == 3:
            dbh = 2100.0
        if i == 4:
            lat, lon = 0.0, 0.0

        row: dict[str, Any] = {
            "OBJECTID": oid_str,
            "cen_year": cen_year_raw,
            "tree_dbh": dbh,
            "address": f" {100 + i}  Main   St " if i % 2 == 0 else f"{200 + i} Bedford Avenue",
            "tree_loc": "Front" if status in {"Excellent", "Good"} else "Median",
            "pit_type": np.nan if i == 6 else pit_type,
            "soil_lvl": soil_lvl,
            "status": status,
            "spc_latin": spc_lat,
            "spc_common": spc_com,
            "trunk_dmg": trunk_dmg,
            "zipcode": 0 if i == 4 else 10001 + (bcode * 100) + (i % 10),
            "zip_city": np.nan if i == 4 else boro,
            "cb_num": bcode * 100 + 1,
            "borocode": bcode,
            "boroname": boroname_raw,
            "cncldist": bcode * 5 + 1,
            "st_assem": 40 + bcode,
            "st_senate": 15 + bcode,
            "nta": f"NT{bcode}{i % 3}",
            "nta_name": f"Neighborhood {bcode}-{i % 3}",
            "boro_ct": "           ." if i == 7 else f"   {bcode}001000",
            "state": "New York",
            "latitude": lat,
            "longitude": lon,
            "x_sp": 0 if i == 4 else 990000 + i * 10,
            "y_sp": 0 if i == 4 else 190000 + i * 10,
            "objectid_1": i,
            "census tract": "           ." if i == 8 else f"     {100 + i}",
            "bin": "           ." if i == 9 else f"  {bcode}000{100 + i}",
            "bbl": "           ." if i == 9 else f"  {bcode}000{200 + i}",
            "Location 1": "(0, 0)" if i == 4 else f"({lat}, {lon})",
        }
        for idx, bcol in enumerate(binary_cols):
            row[bcol] = "Yes" if (i + idx) % 7 == 0 else "No"
        row["inf_paving"] = inf_paving
        row["horz_plant"] = "Yes" if status == "Excellent" else "No"
        row["sidw_crack"] = "Yes" if status == "Poor" else "No"
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path


def test_full_end_to_end_synthetic_pipeline(tmp_path: Path) -> None:
    """Verify full data -> preprocessing -> features -> modeling -> AB test -> MLflow -> FastAPI."""
    raw_csv = _write_synthetic_raw_census_csv(tmp_path / "data" / "raw" / "synthetic_census.csv")
    cleaned_csv = tmp_path / "data" / "processed" / "cleaned_tree_census.csv"
    transformed_csv = tmp_path / "data" / "processed" / "transformed_dataset.csv"
    transformer_path = tmp_path / "data" / "processed" / "feature_transformer.joblib"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    # 1. Stage 1: ViyaConnector + Data Understanding
    connector = ViyaConnector(ViyaConfig(prefer_backend="auto"))
    assert connector.connect() == "pandas"
    loaded_df, load_meta = load_dataset_via_viya(raw_csv, connector=connector, optimize_memory=True)
    assert loaded_df.shape == (180, 54)
    assert load_meta["backend"] == "pandas"

    dict_df = build_data_dictionary(loaded_df)
    qual_df, qual_findings = audit_data_quality(loaded_df)
    assert len(dict_df) == 54
    assert len(qual_df) == 54
    assert qual_findings["exact_duplicate_rows"] == 0

    # 2. Stage 2: Preprocessing Pipeline
    cleaned_df, prep_metrics = run_preprocessing_pipeline(
        input_csv=raw_csv,
        output_csv=cleaned_csv,
        metrics_json_path=reports_dir / "preprocessing_metrics.json",
    )
    assert cleaned_df.shape == (180, 62)
    assert "state" not in cleaned_df.columns
    assert int((cleaned_df["boroname"].astype(str) == "5").sum()) == 0
    assert prep_metrics["duplicates"]["exact_duplicates_dropped"] == 0
    assert int(cleaned_df["flag_species_unknown_dead"].sum()) > 0

    # 3. Stage 4: Leak-Free Feature Engineering
    transformed_df, pipeline, feat_metrics = run_feature_engineering_pipeline(
        input_csv=cleaned_csv,
        output_csv=transformed_csv,
        transformer_joblib_path=transformer_path,
        feature_dictionary_csv_path=reports_dir / "feature_dictionary.csv",
        metrics_json_path=reports_dir / "feature_engineering_metrics.json",
    )
    assert transformed_df.shape[0] == 180
    assert (transformed_df["split"] == "train").sum() == 126
    assert (transformed_df["split"] == "test").sum() == 54
    assert feat_metrics["unknown_dead_leakage_audit"]["flag_species_unknown_dead_dropped"] is True
    for leak_col in IDENTIFIER_AND_LEAKAGE_DROP_COLS:
        assert leak_col not in pipeline.feature_names_out_

    # 4. Stage 6: Model Training + Spatial CV + Secondary Regression
    modeling_summary = run_full_modeling_pipeline(
        transformed_csv=transformed_csv,
        cleaned_csv=cleaned_csv,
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
    top_model_name = str(modeling_summary["comparison_df"].iloc[0]["model"])
    assert top_model_name in {
        "XGBClassifier",
        "HistGradientBoostingClassifier",
        "RandomForestClassifier",
        "DecisionTreeClassifier",
        "LogisticRegression",
    }

    # 5. Stage 7: Paired Model Comparison & A/B Testing
    ab_summary = run_full_ab_testing_pipeline(
        transformed_csv=transformed_csv,
        models_dir=models_dir,
        reports_dir=reports_dir,
        n_boot=50,
        random_state=42,
        verify_live_models=True,
    )
    assert ab_summary["n_test"] == 54
    assert ab_summary["live_parity"]["verified"] is True
    assert ab_summary["live_parity"]["pred_a_exact_match"] is True
    assert ab_summary["live_parity"]["pred_b_exact_match"] is True
    assert (reports_dir / "ab_testing_results.csv").is_file()

    # 6. Stage 8: MLflow Tracking / Registry + FastAPI Training-Serving Parity
    mlflow_tracking = _load_local_module("mlflow/mlflow_tracking.py", "integ_mlflow_tracking")
    model_registry = _load_local_module("mlflow/model_registry.py", "integ_model_registry")

    # If XGBClassifier / HistGradientBoostingClassifier weren't rank #1 / #2 on tiny 180-row
    # synthetic data, supply fitted estimators so MLflow's XGB/HGB loggers are exercised cleanly.
    meta_path = models_dir / "model_metadata.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    X_syn_tr = transformed_df.loc[
        transformed_df["split"] == "train", pipeline.feature_names_out_
    ].to_numpy(dtype=np.float32)
    y_syn_tr = transformed_df.loc[
        transformed_df["split"] == "train", "status_label_enc"
    ].to_numpy(dtype=np.int32)

    if meta_json["best_model"]["name"] != "XGBClassifier":
        import joblib
        from xgboost import XGBClassifier

        xgb_est = XGBClassifier(n_estimators=5, max_depth=3, random_state=42, n_jobs=1)
        xgb_est.fit(X_syn_tr, y_syn_tr)
        xgb_pkl = models_dir / "xgb_for_registry.pkl"
        joblib.dump(xgb_est, xgb_pkl)
        meta_json["best_model"] = {"name": "XGBClassifier", **meta_json["all_models"]["XGBClassifier"]}
        best_model_file = xgb_pkl
    else:
        best_model_file = models_dir / "best_model.pkl"

    if meta_json["second_best_model"]["name"] != "HistGradientBoostingClassifier":
        import joblib
        from sklearn.ensemble import HistGradientBoostingClassifier

        hgb_est = HistGradientBoostingClassifier(max_iter=10, max_depth=3, random_state=42)
        hgb_est.fit(X_syn_tr, y_syn_tr)
        hgb_pkl = models_dir / "hgb_for_registry.pkl"
        joblib.dump(hgb_est, hgb_pkl)
        meta_json["second_best_model"] = {
            "name": "HistGradientBoostingClassifier",
            **meta_json["all_models"]["HistGradientBoostingClassifier"],
        }
        second_model_file = hgb_pkl
    else:
        second_model_file = models_dir / "second_best_model.pkl"

    meta_path.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")

    db_path = tmp_path / "mlflow" / "mlflow.db"
    art_dir = tmp_path / "mlflow" / "mlartifacts"
    track_res = mlflow_tracking.log_candidate_models_to_mlflow(
        db_path=db_path,
        artifact_dir=art_dir,
        experiment_name="integ-tree-health",
        metadata_path=meta_path,
        comparison_csv_path=reports_dir / "model_comparison.csv",
        best_model_path=best_model_file,
        second_best_model_path=second_model_file,
        viz_dir=reports_dir / "model_visualizations",
    )
    reg_res = model_registry.register_winning_model(
        run_id=track_res["best_run"]["run_id"],
        model_uri=track_res["best_run"]["model_uri"],
        registered_model_name="integ-xgb-health",
        db_path=db_path,
        alias="champion",
    )
    assert reg_res["version"] == "1"

    app = app_module.create_app(
        db_path=db_path,
        transformer_path=transformer_path,
        metadata_path=meta_path,
        registered_model_name="integ-xgb-health",
        model_alias="champion",
    )
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["feature_count"] == len(pipeline.feature_names_out_)

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        assert info_resp.json()["feature_names"] == list(pipeline.feature_names_out_)

        base_payload = {
            "tree_dbh": 10.0,
            "boroname": "Brooklyn",
            "tree_loc": "Front",
            "pit_type": "Sidewalk Pit",
            "soil_lvl": "Level",
            "spc_latin": "Unknown Dead",
            "spc_common": "Unknown Dead",
            "latitude": 40.65,
            "longitude": -73.95,
            "cen_year": 2005,
            "address": "100 Main St",
            "zipcode": 11219,
            "nta": "NT30",
        }
        r_ud = client.post("/predict", json=base_payload)
        r_uk = client.post("/predict", json={**base_payload, "spc_latin": "UNKNOWN", "spc_common": "UNKNOWN"})
        assert r_ud.status_code == 200
        assert r_uk.status_code == 200
        assert r_ud.json()["unknown_dead_masked"] is True
        assert r_uk.json()["unknown_dead_masked"] is False
        assert r_ud.json()["status"] in STATUS_CLASSES
        assert r_ud.json()["status"] == r_uk.json()["status"]
        assert r_ud.json()["probabilities"] == r_uk.json()["probabilities"]
