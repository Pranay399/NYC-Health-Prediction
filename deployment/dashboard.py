"""Streamlit Deployment & Monitoring Dashboard for NYC Street Tree Health Prediction.

Provides an interactive UI for:
1. Live tree health predictions via the FastAPI service (with optional direct
   ServingRuntime fallback when Uvicorn is not running separately).
2. 5-model benchmark, spatial CV, SHAP explainability, and paired McNemar/bootstrap
   comparison from verified repository reports.
3. Live MLflow Experiment Tracking & Model Registry inspection (sqlite:///mlflow/mlflow.db).
4. Exploratory Data Analysis & Statistical Hypothesis Testing artifacts.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.app import BORONAME_TO_CODE, TreePredictionRequest  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MLFLOW_DB = PROJECT_ROOT / "mlflow" / "mlflow.db"

BINARY_INFRA_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Vertical & Guard": [
        ("vert_pgrd", "Tree Pit Guard"),
        ("vert_tgrd", "Tree Guard"),
        ("vert_wall", "Retaining Wall"),
        ("vert_other", "Other Vertical"),
    ],
    "Horizontal & Pit Surface": [
        ("horz_blck", "Belgian Block"),
        ("horz_grate", "Tree Grate"),
        ("horz_plant", "Planting / Groundcover"),
        ("horz_other", "Other Horizontal"),
    ],
    "Sidewalk & Overhead Wires": [
        ("sidw_crack", "Sidewalk Cracked"),
        ("sidw_raise", "Sidewalk Raised"),
        ("wire_htap", "High-Tension Wire"),
        ("wire_prime", "Primary Wire"),
        ("wire_2nd", "Secondary Wire"),
        ("wire_other", "Other Wire"),
    ],
    "Tree Stress / Site Conflicts": [
        ("inf_canopy", "Canopy Conflict"),
        ("inf_guard", "Guard Damage / Conflict"),
        ("inf_wires", "Wire Conflict"),
        ("inf_paving", "Close Paving"),
        ("inf_outlet", "Electrical Outlet"),
        ("inf_shoes", "Shoes in Tree"),
        ("inf_lights", "Lights Attached"),
        ("inf_other", "Other Conflict"),
    ],
}

PRESET_TREES: dict[str, dict[str, Any]] = {
    "Healthy Brooklyn Callery Pear": {
        "tree_dbh": 6.0,
        "boroname": "Brooklyn",
        "tree_loc": "Front",
        "pit_type": "Sidewalk Pit",
        "soil_lvl": "Level",
        "spc_latin": "PYRUS CALLERYANA",
        "spc_common": "PEAR, CALLERY",
        "trunk_dmg": None,
        "cen_year": 2005,
        "latitude": 40.63265321,
        "longitude": -74.00024499,
        "zipcode": 11219,
        "nta": "BK88",
        "address": "1139 57 STREET",
        "active_flags": ["horz_plant", "wire_prime"],
    },
    "Stressed Bronx Norway Maple (Cavity)": {
        "tree_dbh": 15.0,
        "boroname": "Bronx",
        "tree_loc": "Median",
        "pit_type": "Sidewalk Pit",
        "soil_lvl": "Below",
        "spc_latin": "ACER PLATANOIDES",
        "spc_common": "MAPLE, NORWAY",
        "trunk_dmg": "Cavity",
        "cen_year": 2005,
        "latitude": 40.8448,
        "longitude": -73.8648,
        "zipcode": 10462,
        "nta": "BX46",
        "address": "1500 METROPOLITAN AVENUE",
        "active_flags": ["inf_paving", "sidw_crack", "inf_guard"],
    },
    "Staten Island Lawn London Planetree": {
        "tree_dbh": 22.0,
        "boroname": "Staten Island",
        "tree_loc": "Front",
        "pit_type": "Lawn",
        "soil_lvl": "Level",
        "spc_latin": "PLATANUS ACERIFOLIA",
        "spc_common": "LONDON PLANETREE",
        "trunk_dmg": None,
        "cen_year": 2006,
        "latitude": 40.5795,
        "longitude": -74.1502,
        "zipcode": 10306,
        "nta": "SI25",
        "address": "250 RICHMOND ROAD",
        "active_flags": ["sidw_raise"],
    },
    "Unknown Dead Leakage Check": {
        "tree_dbh": 4.0,
        "boroname": "Queens",
        "tree_loc": "Front",
        "pit_type": "Sidewalk Pit",
        "soil_lvl": "Level",
        "spc_latin": "Unknown Dead",
        "spc_common": "Unknown Dead",
        "trunk_dmg": None,
        "cen_year": 2005,
        "latitude": 40.7282,
        "longitude": -73.7949,
        "zipcode": 11365,
        "nta": "QN38",
        "address": "165-10 UNION TURNPIKE",
        "active_flags": [],
    },
}

COMMON_SPECIES_PAIRS: list[tuple[str, str]] = [
    ("PLATANUS ACERIFOLIA", "LONDON PLANETREE"),
    ("ACER PLATANOIDES", "MAPLE, NORWAY"),
    ("PYRUS CALLERYANA", "PEAR, CALLERY"),
    ("GLEDITSIA TRIACANTHOS", "HONEYLOCUST"),
    ("QUERCUS PALUSTRIS", "OAK, PIN"),
    ("TILIA CORDATA", "LINDEN, LITTLE LEAF"),
    ("FRAXINUS PENNSYLVANICA", "ASH, GREEN"),
    ("ACER RUBRUM", "MAPLE, RED"),
    ("UNKNOWN", "UNKNOWN"),
    ("Unknown Dead", "Unknown Dead"),
]


def _load_local_module(rel_path: str, alias: str) -> Any:
    """Import local mlflow/*.py without colliding with site-packages mlflow."""
    mod_path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(alias, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module at {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def build_prediction_payload(
    *,
    tree_dbh: float,
    boroname: str,
    tree_loc: str,
    pit_type: str,
    soil_lvl: str,
    spc_latin: str,
    spc_common: str,
    trunk_dmg: Optional[str],
    cen_year: int,
    latitude: float,
    longitude: float,
    zipcode: Optional[int],
    nta: Optional[str],
    address: Optional[str],
    binary_flags: dict[str, bool],
) -> dict[str, Any]:
    """Assemble and validate a JSON payload against TreePredictionRequest."""
    raw: dict[str, Any] = {
        "tree_dbh": float(tree_dbh),
        "boroname": boroname,
        "borocode": BORONAME_TO_CODE.get(boroname),
        "tree_loc": tree_loc,
        "pit_type": pit_type,
        "soil_lvl": soil_lvl,
        "spc_latin": spc_latin.strip(),
        "spc_common": spc_common.strip() if spc_common and spc_common.strip() else "UNKNOWN",
        "trunk_dmg": None if trunk_dmg in {None, "", "None / Not Recorded"} else trunk_dmg,
        "cen_year": int(cen_year),
        "latitude": float(latitude),
        "longitude": float(longitude),
        "zipcode": int(zipcode) if zipcode else None,
        "nta": nta.strip().upper() if nta and nta.strip() else None,
        "address": address.strip() if address and address.strip() else None,
    }
    for group in BINARY_INFRA_GROUPS.values():
        for col, _ in group:
            raw[col] = "Yes" if binary_flags.get(col, False) else "No"

    validated = TreePredictionRequest(**raw)
    return validated.model_dump()


def fetch_api_status(api_base_url: str, timeout_sec: float = 2.5) -> dict[str, Any]:
    """Query FastAPI /health and /model-info endpoints."""
    base = api_base_url.rstrip("/")
    with httpx.Client(timeout=timeout_sec) as client:
        health = client.get(f"{base}/health")
        health.raise_for_status()
        info = client.get(f"{base}/model-info")
        info.raise_for_status()
        return {"health": health.json(), "model_info": info.json()}


def invoke_prediction_api(
    api_base_url: str,
    payload: dict[str, Any],
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Send POST /predict to the running FastAPI service."""
    base = api_base_url.rstrip("/")
    with httpx.Client(timeout=timeout_sec) as client:
        resp = client.post(f"{base}/predict", json=payload)
        resp.raise_for_status()
        return resp.json()


def load_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    """Read a CSV report if present on disk."""
    if path.is_file():
        return pd.read_csv(path)
    return None


def load_mlflow_snapshot(db_path: Path = DEFAULT_MLFLOW_DB) -> dict[str, Any]:
    """Read logged experiment runs and registered model versions from MLflow SQLite."""
    if not db_path.is_file():
        return {"available": False, "error": f"MLflow DB not found at {db_path}"}

    from mlflow.tracking import MlflowClient

    tracking_mod = _load_local_module("mlflow/mlflow_tracking.py", "dashboard_mlflow_tracking")
    registry_mod = _load_local_module("mlflow/model_registry.py", "dashboard_model_registry")

    uri = tracking_mod.build_sqlite_tracking_uri(db_path)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    exp = client.get_experiment_by_name(tracking_mod.DEFAULT_EXPERIMENT_NAME)
    if exp is None:
        return {"available": False, "error": "Experiment not found in MLflow DB."}

    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    run_rows: list[dict[str, Any]] = []
    for r in runs:
        run_rows.append(
            {
                "Run Name": r.info.run_name,
                "Run ID": r.info.run_id,
                "Status": r.info.status,
                "Macro F1": r.data.metrics.get("macro_f1"),
                "Accuracy": r.data.metrics.get("accuracy"),
                "Macro ROC-AUC": r.data.metrics.get("roc_auc_ovr_macro"),
                "Dead Recall": r.data.metrics.get("recall_Dead"),
                "Poor Recall": r.data.metrics.get("recall_Poor"),
                "Best Model": r.data.tags.get("is_best_model"),
            }
        )

    versions = client.search_model_versions(
        f"name = '{registry_mod.DEFAULT_REGISTERED_MODEL_NAME}'"
    )
    version_rows: list[dict[str, Any]] = []
    for mv in versions:
        version_rows.append(
            {
                "Registered Name": mv.name,
                "Version": mv.version,
                "Aliases": ", ".join(mv.aliases or []),
                "Status": mv.status,
                "Run ID": mv.run_id,
                "Source": mv.source,
            }
        )

    return {
        "available": True,
        "tracking_uri": uri,
        "experiment_id": exp.experiment_id,
        "experiment_name": exp.name,
        "runs_df": pd.DataFrame(run_rows).sort_values("Macro F1", ascending=False),
        "versions_df": pd.DataFrame(version_rows),
    }


@st.cache_resource(show_spinner=False)
def _get_direct_runtime() -> Any:
    """Lazy-load ServingRuntime in-process if FastAPI is not started separately."""
    from deployment.app import ServingRuntime

    rt = ServingRuntime()
    rt.load()
    return rt


def main() -> None:
    st.set_page_config(
        page_title="NYC Street Tree Health — Deployment Dashboard",
        page_icon="🌳",
        layout="wide",
    )

    st.title("NYC Street Tree Health Prediction — Deployment Dashboard")
    st.caption(
        "End-to-end 2005 NYC Street Tree Census MLflow + FastAPI serving interface "
        "(XGBoost Champion, 76 leak-free features)."
    )

    with st.sidebar:
        st.header("Serving Connection")
        inference_mode = st.radio(
            "Inference Backend",
            options=["FastAPI REST API", "Direct In-Process Runtime"],
            index=0,
            help="Use FastAPI REST API when uvicorn is running, or Direct In-Process Runtime standalone.",
        )
        api_base_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_BASE_URL)

        api_state: Optional[dict[str, Any]] = None
        if inference_mode == "FastAPI REST API":
            try:
                api_state = fetch_api_status(api_base_url)
                health = api_state["health"]
                st.success(
                    f"API Online | {health['registered_model_name']} "
                    f"v{health['model_version']} (@{health['model_alias']})"
                )
            except Exception as exc:
                st.warning(f"FastAPI unreachable at {api_base_url}: {exc}")
                st.info("Switch to 'Direct In-Process Runtime' or start uvicorn on port 8000.")
        else:
            try:
                rt = _get_direct_runtime()
                st.success(
                    f"In-Process Ready | {rt.model_version_label} "
                    f"({len(rt.feature_transformer.feature_names_out_)} features)"
                )
            except Exception as exc:
                st.error(f"Unable to load local ServingRuntime: {exc}")

        st.divider()
        st.markdown("**Quick Links**")
        st.markdown("- FastAPI Docs: `/docs` on API host\n- Health Endpoint: `/health`\n- Model Info: `/model-info`")

    tab_predict, tab_models, tab_mlflow, tab_insights = st.tabs(
        [
            "Live Tree Predictor",
            "Model Benchmark & A/B Comparison",
            "MLflow Tracking & Registry",
            "EDA & Statistical Insights",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE PREDICTION
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Predict Street Tree Health Status")

        preset_name = st.selectbox(
            "Load Sample Preset",
            options=list(PRESET_TREES.keys()),
            index=0,
        )
        preset = PRESET_TREES[preset_name]

        with st.form("tree_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                boroname = st.selectbox(
                    "Borough",
                    options=["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"],
                    index=["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"].index(
                        preset["boroname"]
                    ),
                )
                tree_dbh = st.number_input(
                    "Tree Diameter (DBH, inches)",
                    min_value=0.0,
                    max_value=200.0,
                    value=float(preset["tree_dbh"]),
                    step=1.0,
                )
                cen_year = st.selectbox(
                    "Census Year",
                    options=[2005, 2006],
                    index=0 if preset["cen_year"] == 2005 else 1,
                )
                species_labels = [f"{lat} ({com})" for lat, com in COMMON_SPECIES_PAIRS]
                default_sp_idx = next(
                    (
                        idx
                        for idx, (lat, _) in enumerate(COMMON_SPECIES_PAIRS)
                        if lat == preset["spc_latin"]
                    ),
                    0,
                )
                species_choice = st.selectbox(
                    "Tree Species (Latin / Common)",
                    options=species_labels + ["Custom..."],
                    index=default_sp_idx,
                )

            with c2:
                tree_loc = st.selectbox(
                    "Tree Location",
                    options=[
                        "Front", "Side", "Across", "Adjacent",
                        "Assigned", "Median", "Rear", "Side/Across", "Side/Median",
                    ],
                    index=[
                        "Front", "Side", "Across", "Adjacent",
                        "Assigned", "Median", "Rear", "Side/Across", "Side/Median",
                    ].index(preset["tree_loc"]),
                )
                pit_type = st.selectbox(
                    "Pit Type",
                    options=["Sidewalk Pit", "Continuous Pit", "Lawn", "Unknown"],
                    index=["Sidewalk Pit", "Continuous Pit", "Lawn", "Unknown"].index(
                        preset["pit_type"]
                    ),
                )
                soil_lvl = st.selectbox(
                    "Soil Level",
                    options=["Below", "Level", "Above"],
                    index=["Below", "Level", "Above"].index(preset["soil_lvl"]),
                )
                trunk_options = ["None / Not Recorded", "Trunk Wound", "Torn Bark", "Cavity", "Unknown"]
                trunk_default = preset["trunk_dmg"] or "None / Not Recorded"
                trunk_dmg = st.selectbox(
                    "Trunk Damage",
                    options=trunk_options,
                    index=trunk_options.index(trunk_default),
                )

            with c3:
                latitude = st.number_input(
                    "Latitude",
                    min_value=40.47,
                    max_value=40.95,
                    value=float(preset["latitude"]),
                    format="%.6f",
                )
                longitude = st.number_input(
                    "Longitude",
                    min_value=-74.27,
                    max_value=-73.68,
                    value=float(preset["longitude"]),
                    format="%.6f",
                )
                zipcode = st.number_input(
                    "ZIP Code",
                    min_value=10001,
                    max_value=11697,
                    value=int(preset["zipcode"]),
                    step=1,
                )
                nta = st.text_input("NTA Code", value=preset["nta"])
                address = st.text_input("Street Address", value=preset["address"])

            if species_choice == "Custom...":
                sc1, sc2 = st.columns(2)
                with sc1:
                    spc_latin = st.text_input("Custom Latin Species", value=preset["spc_latin"])
                with sc2:
                    spc_common = st.text_input("Custom Common Name", value=preset["spc_common"])
            else:
                idx = species_labels.index(species_choice)
                spc_latin, spc_common = COMMON_SPECIES_PAIRS[idx]

            st.markdown("**Infrastructure & Site Conflict Indicators**")
            binary_flags: dict[str, bool] = {}
            grp_cols = st.columns(len(BINARY_INFRA_GROUPS))
            for col_widget, (grp_title, items) in zip(grp_cols, BINARY_INFRA_GROUPS.items()):
                with col_widget:
                    st.caption(grp_title)
                    for field_key, label in items:
                        binary_flags[field_key] = st.checkbox(
                            label,
                            value=field_key in preset["active_flags"],
                            key=f"chk_{preset_name}_{field_key}",
                        )

            submitted = st.form_submit_button("Run Tree Health Prediction", type="primary")

        if submitted:
            try:
                payload = build_prediction_payload(
                    tree_dbh=tree_dbh,
                    boroname=boroname,
                    tree_loc=tree_loc,
                    pit_type=pit_type,
                    soil_lvl=soil_lvl,
                    spc_latin=spc_latin,
                    spc_common=spc_common,
                    trunk_dmg=trunk_dmg,
                    cen_year=cen_year,
                    latitude=latitude,
                    longitude=longitude,
                    zipcode=zipcode,
                    nta=nta,
                    address=address,
                    binary_flags=binary_flags,
                )
                if inference_mode == "FastAPI REST API":
                    result = invoke_prediction_api(api_base_url, payload)
                else:
                    rt = _get_direct_runtime()
                    result = rt.predict(TreePredictionRequest(**payload)).model_dump()

                st.success(f"Predicted Tree Health Status: **{result['status']}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Class", result["status"])
                m2.metric("Model Version", result["model_version"])
                m3.metric(
                    "Unknown Dead Masked",
                    "Yes -> UNKNOWN" if result["unknown_dead_masked"] else "No",
                )

                probs_df = pd.DataFrame(
                    {
                        "Status": list(result["probabilities"].keys()),
                        "Probability": list(result["probabilities"].values()),
                    }
                ).set_index("Status")
                st.bar_chart(probs_df)
                with st.expander("Raw Request & Response JSON"):
                    st.json({"request": payload, "response": result})
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # ------------------------------------------------------------------
    # TAB 2: MODEL BENCHMARK & A/B COMPARISON
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("5-Model Classification Benchmark (Untouched Test Set, N = 177,712)")
        cmp_df = load_csv_if_exists(REPORTS_DIR / "model_comparison.csv")
        if cmp_df is not None:
            st.dataframe(cmp_df, use_container_width=True)
        else:
            st.warning("reports/model_comparison.csv not found.")

        st.subheader("Paired Bootstrap & McNemar Comparison (XGBClassifier vs HistGradientBoosting)")
        ab_df = load_csv_if_exists(REPORTS_DIR / "ab_testing_results.csv")
        if ab_df is not None:
            st.dataframe(ab_df, use_container_width=True)

        viz_cols = st.columns(2)
        for idx, img_path in enumerate(
            [
                REPORTS_DIR / "model_visualizations" / "02_confusion_matrices_top2.png",
                REPORTS_DIR / "model_visualizations" / "04_shap_summary_bar.png",
                REPORTS_DIR / "ab_testing_visualizations" / "01_bootstrap_ci_comparison.png",
                REPORTS_DIR / "ab_testing_visualizations" / "03_mcnemar_discordance_heatmap.png",
            ]
        ):
            if img_path.is_file():
                viz_cols[idx % 2].image(str(img_path), caption=img_path.name, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: MLFLOW TRACKING & REGISTRY
    # ------------------------------------------------------------------
    with tab_mlflow:
        st.subheader("MLflow Experiment & Model Registry Explorer")
        snap = load_mlflow_snapshot(DEFAULT_MLFLOW_DB)
        if not snap.get("available"):
            st.warning(snap.get("error", "MLflow database unavailable."))
        else:
            st.info(
                f"Tracking URI: `{snap['tracking_uri']}` | "
                f"Experiment: `{snap['experiment_name']}` (ID `{snap['experiment_id']}`)"
            )
            st.markdown("**Logged Candidate Runs**")
            st.dataframe(snap["runs_df"], use_container_width=True)
            st.markdown("**Registered Model Versions**")
            st.dataframe(snap["versions_df"], use_container_width=True)

        if api_state is not None:
            with st.expander("Live FastAPI /model-info Payload"):
                st.json(api_state["model_info"])

    # ------------------------------------------------------------------
    # TAB 4: EDA & STATISTICAL INSIGHTS
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("EDA & Statistical Hypothesis Testing Summary")
        hyp_df = load_csv_if_exists(REPORTS_DIR / "hypothesis_testing_results.csv")
        if hyp_df is not None:
            st.dataframe(hyp_df, use_container_width=True)

        eda_imgs = sorted((REPORTS_DIR / "eda_visualizations").glob("*.png"))[:4]
        stat_imgs = sorted((REPORTS_DIR / "statistical_visualizations").glob("*.png"))[:2]
        cols = st.columns(2)
        for idx, p in enumerate(eda_imgs + stat_imgs):
            cols[idx % 2].image(str(p), caption=p.name, use_container_width=True)


if __name__ == "__main__":
    main()
