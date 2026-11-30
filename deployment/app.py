"""FastAPI inference service for NYC Street Tree Health Prediction.

Loads the registered winning ``XGBClassifier`` from the local SQLite MLflow
Model Registry and applies the exact training preprocessing
(``src/preprocessing/preprocessing_pipeline.py``) and leak-free feature
engineering (``data/processed/feature_transformer.joblib``) pipelines.
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import importlib.util
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.preprocessing.preprocessing_pipeline import preprocess_tree_census

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow" / "mlflow.db"
DEFAULT_TRANSFORMER_PATH = PROJECT_ROOT / "data" / "processed" / "feature_transformer.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DEFAULT_REGISTERED_MODEL_NAME = "nyc-street-tree-health-xgb"
DEFAULT_MODEL_ALIAS = "champion"

# Verified canonical LabelEncoder ordering from models/model_metadata.json
STATUS_CLASSES: tuple[str, ...] = ("Dead", "Excellent", "Good", "Poor")

# Census-wide tree_dbh outlier thresholds from reports/preprocessing_metrics.json
# so single-row API payloads receive identical IQR / Z-score flags as batch census rows.
CENSUS_DBH_IQR_LOWER = -12.0
CENSUS_DBH_IQR_UPPER = 36.0
CENSUS_DBH_RAW_MEAN = 12.8335
CENSUS_DBH_RAW_STD = 10.3165

BORONAME_TO_CODE: dict[str, int] = {
    "Manhattan": 1,
    "Bronx": 2,
    "Brooklyn": 3,
    "Queens": 4,
    "Staten Island": 5,
}

ValidBinaryInput = Literal["Yes", "No", "yes", "no", 0, 1]


def _load_registry_module() -> Any:
    """Load local mlflow/model_registry.py without colliding with site-packages mlflow."""
    reg_path = PROJECT_ROOT / "mlflow" / "model_registry.py"
    spec = importlib.util.spec_from_file_location("local_model_registry", reg_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load model_registry module at {reg_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _normalize_yes_no(val: Any) -> str:
    """Convert accepted binary inputs ('Yes'/'No'/0/1) to raw census 'Yes'/'No'."""
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return "Yes" if val == 1 else "No"
    return "Yes" if str(val).strip().lower() in {"yes", "1", "true"} else "No"


class TreePredictionRequest(BaseModel):
    """Strict Pydantic v2 schema for NYC Street Tree Health prediction requests."""

    model_config = ConfigDict(extra="forbid")

    # Required physical, species, and NYC location attributes
    tree_dbh: float = Field(..., ge=0.0, le=200.0, description="Tree diameter at breast height (inches).")
    boroname: Literal["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]
    tree_loc: Literal[
        "Front",
        "Side",
        "Across",
        "Adjacent",
        "Assigned",
        "Median",
        "Rear",
        "Side/Across",
        "Side/Median",
    ]
    pit_type: Literal["Sidewalk Pit", "Continuous Pit", "Lawn", "Unknown"]
    soil_lvl: Literal["Below", "Level", "Above"]
    spc_latin: str = Field(..., min_length=1, max_length=120)
    latitude: float = Field(..., ge=40.47, le=40.95)
    longitude: float = Field(..., ge=-74.27, le=-73.68)

    # Optional descriptive, temporal, and administrative attributes
    spc_common: Optional[str] = Field(default="UNKNOWN", max_length=120)
    trunk_dmg: Optional[Literal["Unknown", "Trunk Wound", "Torn Bark", "Cavity"]] = Field(
        default=None,
        description="Observed trunk damage; None or 'Unknown' maps to missingness indicator=1.",
    )
    cen_year: Optional[Literal[2005, 2006]] = 2005
    address: Optional[str] = Field(default=None, max_length=200)
    zipcode: Optional[int] = Field(default=None, ge=10001, le=11697)
    nta: Optional[str] = Field(default=None, max_length=16)
    borocode: Optional[int] = Field(default=None, ge=1, le=5)
    x_sp: Optional[float] = Field(default=None, ge=910_000.0, le=1_070_000.0)
    y_sp: Optional[float] = Field(default=None, ge=115_000.0, le=275_000.0)

    # 22 binary infrastructure and site conflict indicators
    vert_other: ValidBinaryInput = "No"
    vert_pgrd: ValidBinaryInput = "No"
    vert_tgrd: ValidBinaryInput = "No"
    vert_wall: ValidBinaryInput = "No"
    horz_blck: ValidBinaryInput = "No"
    horz_grate: ValidBinaryInput = "No"
    horz_plant: ValidBinaryInput = "No"
    horz_other: ValidBinaryInput = "No"
    sidw_crack: ValidBinaryInput = "No"
    sidw_raise: ValidBinaryInput = "No"
    wire_htap: ValidBinaryInput = "No"
    wire_prime: ValidBinaryInput = "No"
    wire_2nd: ValidBinaryInput = "No"
    wire_other: ValidBinaryInput = "No"
    inf_canopy: ValidBinaryInput = "No"
    inf_guard: ValidBinaryInput = "No"
    inf_wires: ValidBinaryInput = "No"
    inf_paving: ValidBinaryInput = "No"
    inf_outlet: ValidBinaryInput = "No"
    inf_shoes: ValidBinaryInput = "No"
    inf_lights: ValidBinaryInput = "No"
    inf_other: ValidBinaryInput = "No"

    @field_validator("spc_latin")
    @classmethod
    def _validate_spc_latin_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("spc_latin must not be blank.")
        return stripped


class ClassProbabilities(BaseModel):
    Excellent: float
    Good: float
    Poor: float
    Dead: float


class TreePredictionResponse(BaseModel):
    status: Literal["Excellent", "Good", "Poor", "Dead"]
    probabilities: ClassProbabilities
    model_version: str
    prediction_timestamp: str
    unknown_dead_masked: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    transformer_loaded: bool
    registered_model_name: str
    model_version: Optional[str] = None
    model_alias: Optional[str] = None
    feature_count: int
    timestamp: str


class ModelInfoResponse(BaseModel):
    registered_model_name: str
    model_version: str
    model_alias: Optional[str]
    model_uri: str
    run_id: str
    estimator_class: str
    class_mapping: dict[str, str]
    n_features: int
    feature_names: list[str]
    test_metrics: dict[str, Any]
    preprocessing_pipeline: str
    feature_transformer: str


class ServingRuntime:
    """Container holding the loaded MLflow model, feature transformer, and registry metadata."""

    def __init__(
        self,
        *,
        db_path: Path = DEFAULT_MLFLOW_DB_PATH,
        transformer_path: Path = DEFAULT_TRANSFORMER_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
        model_alias: str = DEFAULT_MODEL_ALIAS,
    ) -> None:
        self.db_path = Path(db_path)
        self.transformer_path = Path(transformer_path)
        self.metadata_path = Path(metadata_path)
        self.registered_model_name = registered_model_name
        self.model_alias = model_alias

        self.model: Any = None
        self.registry_meta: dict[str, Any] = {}
        self.feature_transformer: Any = None
        self.model_metadata: dict[str, Any] = {}
        self.load_error: Optional[str] = None

    def load(self) -> None:
        """Load the MLflow registered model and fitted TreeFeaturePipeline."""
        try:
            if not self.transformer_path.is_file():
                raise FileNotFoundError(
                    f"Feature transformer not found at {self.transformer_path}"
                )
            self.feature_transformer = joblib.load(self.transformer_path)

            if self.metadata_path.is_file():
                self.model_metadata = json.loads(
                    self.metadata_path.read_text(encoding="utf-8")
                )

            registry_mod = _load_registry_module()
            self.model, self.registry_meta = registry_mod.load_registered_model(
                registered_model_name=self.registered_model_name,
                alias=self.model_alias,
                db_path=self.db_path,
            )
            self.load_error = None
            logger.info(
                "Loaded MLflow registered model %s (version=%s, run_id=%s)",
                self.registered_model_name,
                self.registry_meta.get("version"),
                self.registry_meta.get("run_id"),
            )
        except Exception as exc:
            self.load_error = str(exc)
            logger.exception("Failed to initialize ServingRuntime: %s", exc)
            raise

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.feature_transformer is not None

    @property
    def model_version_label(self) -> str:
        ver = self.registry_meta.get("version", "unknown")
        return f"{self.registered_model_name}/v{ver}"

    def build_raw_dataframe(self, req: TreePredictionRequest) -> pd.DataFrame:
        """Convert validated TreePredictionRequest into raw census-schema DataFrame."""
        borocode = req.borocode if req.borocode is not None else BORONAME_TO_CODE[req.boroname]
        trunk_dmg_val = (
            np.nan
            if (req.trunk_dmg is None or req.trunk_dmg == "Unknown")
            else req.trunk_dmg
        )
        spc_common_val = req.spc_common if req.spc_common is not None else "UNKNOWN"
        loc_1_val = f"({req.latitude}, {req.longitude})"

        row: dict[str, Any] = {
            "OBJECTID": 1,
            "cen_year": req.cen_year if req.cen_year is not None else np.nan,
            "tree_dbh": float(req.tree_dbh),
            "address": req.address if req.address is not None else np.nan,
            "tree_loc": req.tree_loc,
            "pit_type": req.pit_type,
            "soil_lvl": req.soil_lvl,
            # Placeholder required by verify_target_and_flag_leakage; never used in features
            "status": "Good",
            "spc_latin": req.spc_latin,
            "spc_common": spc_common_val,
            "vert_other": _normalize_yes_no(req.vert_other),
            "vert_pgrd": _normalize_yes_no(req.vert_pgrd),
            "vert_tgrd": _normalize_yes_no(req.vert_tgrd),
            "vert_wall": _normalize_yes_no(req.vert_wall),
            "horz_blck": _normalize_yes_no(req.horz_blck),
            "horz_grate": _normalize_yes_no(req.horz_grate),
            "horz_plant": _normalize_yes_no(req.horz_plant),
            "horz_other": _normalize_yes_no(req.horz_other),
            "sidw_crack": _normalize_yes_no(req.sidw_crack),
            "sidw_raise": _normalize_yes_no(req.sidw_raise),
            "wire_htap": _normalize_yes_no(req.wire_htap),
            "wire_prime": _normalize_yes_no(req.wire_prime),
            "wire_2nd": _normalize_yes_no(req.wire_2nd),
            "wire_other": _normalize_yes_no(req.wire_other),
            "inf_canopy": _normalize_yes_no(req.inf_canopy),
            "inf_guard": _normalize_yes_no(req.inf_guard),
            "inf_wires": _normalize_yes_no(req.inf_wires),
            "inf_paving": _normalize_yes_no(req.inf_paving),
            "inf_outlet": _normalize_yes_no(req.inf_outlet),
            "inf_shoes": _normalize_yes_no(req.inf_shoes),
            "inf_lights": _normalize_yes_no(req.inf_lights),
            "inf_other": _normalize_yes_no(req.inf_other),
            "trunk_dmg": trunk_dmg_val,
            "zipcode": float(req.zipcode) if req.zipcode is not None else np.nan,
            "zip_city": req.boroname,
            "cb_num": np.nan,
            "borocode": borocode,
            "boroname": req.boroname,
            "cncldist": np.nan,
            "st_assem": np.nan,
            "st_senate": np.nan,
            "nta": req.nta if req.nta is not None else np.nan,
            "nta_name": np.nan,
            "boro_ct": np.nan,
            "state": "New York",
            "latitude": float(req.latitude),
            "longitude": float(req.longitude),
            "x_sp": float(req.x_sp) if req.x_sp is not None else np.nan,
            "y_sp": float(req.y_sp) if req.y_sp is not None else np.nan,
            "objectid_1": 0,
            "census tract": np.nan,
            "bin": np.nan,
            "bbl": np.nan,
            "Location 1": loc_1_val,
        }
        return pd.DataFrame([row])

    def preprocess_and_featurize(self, req: TreePredictionRequest) -> tuple[np.ndarray, bool]:
        """Run exact preprocessing + TreeFeaturePipeline (with Unknown Dead masking)."""
        raw_df = self.build_raw_dataframe(req)
        raw_dbh = float(req.tree_dbh)

        clean_df, _ = preprocess_tree_census(
            raw_df,
            drop_constant_cols=False,
            drop_exact_duplicates=False,
        )

        # Apply census-wide IQR & Z-score outlier flags on raw DBH for single-row consistency
        clean_df["flag_tree_dbh_outlier_iqr"] = np.int8(
            raw_dbh < CENSUS_DBH_IQR_LOWER or raw_dbh > CENSUS_DBH_IQR_UPPER
        )
        clean_df["flag_tree_dbh_outlier_zscore"] = np.int8(
            abs((raw_dbh - CENSUS_DBH_RAW_MEAN) / CENSUS_DBH_RAW_STD) > 3.0
        )

        unknown_dead_masked = bool(int(clean_df["flag_species_unknown_dead"].iloc[0]) == 1)

        # Feature transformer internally executes mask_unknown_dead_species() and ignores 'status'
        X_df = self.feature_transformer.transform(clean_df)
        expected_features = list(self.feature_transformer.feature_names_out_)
        X_df = X_df[expected_features]
        X_arr = X_df.to_numpy(dtype=np.float32)
        return X_arr, unknown_dead_masked

    def predict(self, req: TreePredictionRequest) -> TreePredictionResponse:
        """Execute end-to-end preprocessing, feature engineering, and MLflow model inference."""
        if not self.is_ready:
            raise HTTPException(
                status_code=503,
                detail=f"Model runtime not ready: {self.load_error or 'not initialized'}",
            )

        try:
            X_arr, unknown_dead_masked = self.preprocess_and_featurize(req)
            proba = self.model.predict_proba(X_arr)[0]
            pred_idx = int(np.argmax(proba))
            predicted_status = STATUS_CLASSES[pred_idx]
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Prediction failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        prob_map = {
            STATUS_CLASSES[i]: round(float(proba[i]), 6)
            for i in range(len(STATUS_CLASSES))
        }
        return TreePredictionResponse(
            status=predicted_status,  # type: ignore[arg-type]
            probabilities=ClassProbabilities(
                Excellent=prob_map["Excellent"],
                Good=prob_map["Good"],
                Poor=prob_map["Poor"],
                Dead=prob_map["Dead"],
            ),
            model_version=self.model_version_label,
            prediction_timestamp=datetime.now(timezone.utc).isoformat(),
            unknown_dead_masked=unknown_dead_masked,
        )


def create_app(
    *,
    db_path: Path | None = None,
    transformer_path: Path | None = None,
    metadata_path: Path | None = None,
    registered_model_name: str | None = None,
    model_alias: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI prediction application."""
    runtime = ServingRuntime(
        db_path=db_path or Path(os.getenv("MLFLOW_DB_PATH", str(DEFAULT_MLFLOW_DB_PATH))),
        transformer_path=transformer_path
        or Path(os.getenv("FEATURE_TRANSFORMER_PATH", str(DEFAULT_TRANSFORMER_PATH))),
        metadata_path=metadata_path
        or Path(os.getenv("MODEL_METADATA_PATH", str(DEFAULT_METADATA_PATH))),
        registered_model_name=registered_model_name
        or os.getenv("MLFLOW_REGISTERED_MODEL", DEFAULT_REGISTERED_MODEL_NAME),
        model_alias=model_alias or os.getenv("MLFLOW_MODEL_ALIAS", DEFAULT_MODEL_ALIAS),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not runtime.is_ready:
            runtime.load()
        yield

    application = FastAPI(
        title="NYC Street Tree Health Prediction API",
        version="1.0.0",
        description=(
            "FastAPI prediction service backed by MLflow Model Registry "
            "(XGBClassifier) with leak-free preprocessing and feature engineering."
        ),
        lifespan=lifespan,
    )
    application.state.runtime = runtime

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        if not runtime.is_ready:
            try:
                runtime.load()
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Service unhealthy: {exc}",
                ) from exc
        n_features = (
            len(runtime.feature_transformer.feature_names_out_)
            if runtime.feature_transformer is not None
            else 0
        )
        return HealthResponse(
            status="ok" if runtime.is_ready else "degraded",
            model_loaded=runtime.model is not None,
            transformer_loaded=runtime.feature_transformer is not None,
            registered_model_name=runtime.registered_model_name,
            model_version=runtime.registry_meta.get("version"),
            model_alias=runtime.model_alias,
            feature_count=n_features,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        if not runtime.is_ready:
            raise HTTPException(
                status_code=503,
                detail=f"Model not loaded: {runtime.load_error or 'uninitialized'}",
            )
        run_metrics = runtime.registry_meta.get("run_metrics", {})
        test_metrics = {
            k: run_metrics[k]
            for k in (
                "macro_f1",
                "weighted_f1",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "roc_auc_ovr_macro",
                "recall_Dead",
                "recall_Excellent",
                "recall_Good",
                "recall_Poor",
            )
            if k in run_metrics
        }
        feature_names = list(runtime.feature_transformer.feature_names_out_)
        return ModelInfoResponse(
            registered_model_name=runtime.registered_model_name,
            model_version=str(runtime.registry_meta.get("version", "unknown")),
            model_alias=runtime.model_alias,
            model_uri=str(runtime.registry_meta.get("model_uri", "")),
            run_id=str(runtime.registry_meta.get("run_id", "")),
            estimator_class=str(
                runtime.registry_meta.get("run_params", {}).get("estimator_class", "XGBClassifier")
            ),
            class_mapping={str(i): c for i, c in enumerate(STATUS_CLASSES)},
            n_features=len(feature_names),
            feature_names=feature_names,
            test_metrics=test_metrics,
            preprocessing_pipeline="src.preprocessing.preprocessing_pipeline.preprocess_tree_census",
            feature_transformer=str(runtime.transformer_path.name),
        )

    @application.post("/predict", response_model=TreePredictionResponse)
    def predict(payload: TreePredictionRequest) -> TreePredictionResponse:
        if not runtime.is_ready:
            runtime.load()
        return runtime.predict(payload)

    return application


app = create_app()
