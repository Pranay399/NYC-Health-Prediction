# Model Tracking & Deployment Guide — NYC Street Tree Health Prediction

**Agent:** Agent 8 (`@mlops-deployer`)  
**Environment Baseline:** `reports/sas_viya_environment_audit.md` (`Python 3.13.1`, `mlflow==3.16.1`, `fastapi==0.115.6`, `uvicorn==0.34.0`, `xgboost==3.1.2`, `scikit-learn==1.6.1`)  
**Owned Modules & Artifacts:**
- [`mlflow/mlflow_tracking.py`](../mlflow/mlflow_tracking.py)
- [`mlflow/model_registry.py`](../mlflow/model_registry.py)
- [`deployment/app.py`](../deployment/app.py)
- [`deployment/requirements.txt`](../deployment/requirements.txt)
- [`deployment/Dockerfile`](../deployment/Dockerfile)
- [`tests/test_mlflow_and_deployment.py`](../tests/test_mlflow_and_deployment.py)

---

## 1. Environment Reality & Architecture Decision

As documented in [`reports/sas_viya_environment_audit.md`](sas_viya_environment_audit.md), no SAS Viya CAS server, SAS Studio runtime, `swat`, or `saspy` client is reachable in the local environment. To provide immediate, reproducible experiment tracking, model lineage, and REST serving locally—while preserving dual-platform architectural compatibility with SAS Viya—this project uses:

1. **Local MLflow Tracking & Model Registry Backend:** SQLite tracking & registry database at `mlflow/mlflow.db` (`sqlite:///.../mlflow/mlflow.db`) paired with local file artifact storage under `mlflow/mlartifacts/`.
2. **FastAPI + Uvicorn Inference Service:** `deployment/app.py` serves real-time tree health predictions via `GET /health`, `GET /model-info`, and `POST /predict`, reusing the exact training preprocessing (`src/preprocessing/preprocessing_pipeline.py`) and leak-free feature engineering (`data/processed/feature_transformer.joblib`) pipelines.

---

## 2. MLflow Experiment Tracking & Model Registry

### 2.1 Experiment Summary (`nyc-street-tree-health-prediction`)

All 5 evaluated candidate model families from [`reports/model_comparison.csv`](model_comparison.csv) and [`models/model_metadata.json`](../models/model_metadata.json) (`n_train = 414,660`, `n_test = 177,712`, `76` leakage-free features, `random_state = 42`) were logged into MLflow experiment `nyc-street-tree-health-prediction` (Experiment ID `1`):

| Rank | Model | MLflow Run ID | Test Macro F1 | Accuracy | Macro OvR ROC-AUC | Logged Model Artifact URI |
| :---: | :--- | :--- | ---: | ---: | ---: | :--- |
| **1** | **`XGBClassifier`** (Winner) | `4790f79f1d834e8dbf761fdb5a9cee99` | **0.5298** | **0.6389** | **0.8574** | `models:/m-5874cd1cf44041589e306df10018e7ae` |
| **2** | `HistGradientBoostingClassifier` | `a3c3efe2de744c57adcb325f59559ea6` | 0.5071 | 0.6118 | 0.8495 | `models:/m-6ebe1503513048a69f65ba72579c206c` |
| **3** | `RandomForestClassifier` | `ff4425a81d264c3ea79eee7ae9d8145b` | 0.4606 | 0.5482 | 0.8006 | Spec logged (`evaluation/`, `model_spec/`) |
| **4** | `DecisionTreeClassifier` | `d99ce1cb60ae47cfa530d757e15de1f9` | 0.3984 | 0.4933 | 0.7502 | Spec logged (`evaluation/`, `model_spec/`) |
| **5** | `LogisticRegression` | `f85d548d9935484b86709e627a96c8f7` | 0.3430 | 0.4067 | 0.7200 | Spec logged (`evaluation/`, `model_spec/`) |

Each run records:
- **Parameters:** Model hyperparameters (`hp_*`), split sizes (`n_train=414660`, `n_test=177712`, `n_features=76`), `split_strategy=stratified_70_30`, and `primary_metric=macro_f1`.
- **Metrics:** Global (`macro_f1`, `weighted_f1`, `accuracy`, `macro_precision`, `macro_recall`, `roc_auc_ovr_macro`), per-class precision/recall/F1 for `Dead`, `Excellent`, `Good`, `Poor`, training/prediction timings, and spatial CV scores (`boroname`, `nta`) for top-2 models.
- **Artifacts:** `evaluation/confusion_matrix.json`, `evaluation/classification_report.txt`, `metadata/dataset_and_env_info.json` (with exact Python `3.13.1` & library versions), `reports/model_comparison.csv`, plus SHAP/feature-importance JSONs and all 7 PNG figures from `reports/model_visualizations/` on the winning run.

### 2.2 MLflow Model Registry

Local SQLite Model Registry (`mlflow==3.16.1`) works cleanly for registration, tagging, aliasing, and model loading:
- **Registered Model Name:** `nyc-street-tree-health-xgb`
- **Registered Version:** `1`
- **Alias:** `champion` (`models:/nyc-street-tree-health-xgb@champion`, `models:/nyc-street-tree-health-xgb/1`)
- **Re-populate / Re-register Command:**
  ```bash
  python mlflow/model_registry.py
  ```
- **Launch Local MLflow UI:**
  ```bash
  python -m mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
  ```

---

## 3. FastAPI Prediction Service (`deployment/app.py`)

### 3.1 Training-Serving Parity Guarantees

Every `POST /predict` call executes the identical transformation chain used during training:
1. **Strict Pydantic v2 Schema (`TreePredictionRequest`):** Rejects missing required fields, out-of-range coordinates (`latitude` in `[40.47, 40.95]`, `longitude` in `[-74.27, -73.68]`), out-of-bounds diameters (`tree_dbh` in `[0.0, 200.0]`), invalid boroughs/pit types/soil levels/tree locations, and unknown extra fields (`extra="forbid"`) with HTTP `422`.
2. **Preprocessing (`src.preprocessing.preprocessing_pipeline.preprocess_tree_census`):** Normalizes strings/whitespace, handles `trunk_dmg` missingness (`trunk_dmg_is_missing`), validates spatial bounds, caps `tree_dbh > 60.0` and masks `<= 0` to `NaN`, and applies census-wide IQR (`[-12.0, 36.0]`) and Z-score (`mean=12.8335, std=10.3165`) outlier flags from `reports/preprocessing_metrics.json`.
3. **Feature Engineering (`data/processed/feature_transformer.joblib`):** Applies train-fitted `TreeFeaturePipeline.transform()`, including **`Unknown Dead` -> `UNKNOWN` masking** (`mask_unknown_dead_species`) and exact 76-feature ordering (`feature_names_out_`).
4. **Model Inference:** Scores the `float32` `(1, 76)` matrix via the registered MLflow `XGBClassifier` (`models:/nyc-street-tree-health-xgb@champion`) and returns predicted `status`, all 4 class probabilities (`Excellent`, `Good`, `Poor`, `Dead`), `model_version`, UTC `prediction_timestamp`, and `unknown_dead_masked`.

### 3.2 Endpoints & Local Execution

Start the service locally:
```bash
python -m uvicorn deployment.app:app --host 0.0.0.0 --port 8000
```

- `GET /health` — Readiness check (`status`, `model_loaded`, `transformer_loaded`, `model_version`, `feature_count`).
- `GET /model-info` — Registered model metadata, run ID, 76 feature names, and verified test metrics.
- `POST /predict` — Single-tree health prediction. Example `curl`:
  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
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
      "wire_prime": "Yes"
    }'
  ```

### 3.3 Docker Deployment

Build and run the container from the project root:
```bash
docker build -f deployment/Dockerfile -t nyc-tree-health-api:1.0.0 .
docker run -d -p 8000:8000 --name nyc-tree-health-api nyc-tree-health-api:1.0.0
```
*Note:* Keep `mlflow/mlflow.db` and `mlflow/mlartifacts/` mounted or copied if you want external DB persistence across container restarts (`-v $(pwd)/mlflow/mlflow.db:/app/mlflow/mlflow.db -v $(pwd)/mlflow/mlartifacts:/app/mlflow/mlartifacts`).

---

## 4. Local MLflow/FastAPI vs. SAS Viya Model Manager & CAS Deployment

| Dimension | Local Deployment (Current Environment) | Enterprise SAS Viya Deployment (Target Architecture) |
| :--- | :--- | :--- |
| **Data Ingestion** | `ViyaConnector` local `pandas` fallback (`data/raw/`, `data/processed/`) | `ViyaConnector` via `swat` (CAS in-memory tables) or `saspy` (`CAS_HOST`, `CAS_PORT`, `CAS_CASLIB`) |
| **Experiment Tracking & Registry** | Local SQLite MLflow (`sqlite:///mlflow/mlflow.db`, `nyc-street-tree-health-xgb` v1 `@champion`) | **SAS Model Manager** repository (or enterprise MLflow server federated with Viya via `python-sasctl`) |
| **Model Packaging** | Native MLflow `xgboost` artifact + serialized `feature_transformer.joblib` | CAS Analytic Store (**ASTORE**) / `PROC GRADBOOST`, or Open-Source Python container published to **SAS Container Runtime (SCR)** / **SAS Micro Analytic Service (MAS)** |
| **Preprocessing Parity** | FastAPI invokes `preprocess_tree_census()` + `TreeFeaturePipeline.transform()` in-process | DS2 / Python score code wrapper bundling `TreeFeaturePipeline` + `XGBClassifier` inside MAS/SCR, or CAS `dataStep` + ASTORE pipeline |
| **Online Scoring Endpoint** | `uvicorn deployment.app:app` (`POST /predict`, Docker container on port `8000`) | SAS Micro Analytic Service (`POST /microanalyticScore/modules/{module}/steps/score`) or published SCR OCI container |
| **Batch Scoring** | Vectorized `pandas` / `TreeFeaturePipeline` + `XGBClassifier.predict_proba` | CAS `modelPublishing.runModel` / `astore.score` distributed across CAS worker nodes |
| **Governance & Monitoring** | MLflow run tags, SQLite version lineage, FastAPI `/model-info` & `pytest` validation | SAS Model Manager performance monitoring, data-drift KPIs (PSI/CSI), and automated challenger-champion retraining workflows |

### Migrating to SAS Viya Model Manager / SCR
1. **Export Open-Source Bundle:** Package `deployment/Dockerfile` or register the MLflow XGBoost + `feature_transformer.joblib` score wrapper using `sasctl.pzmm` (`PZMM.write_score_code`, `import_model`).
2. **Switch `ViyaConnector` Backend:** Set `VIYA_BACKEND=cas`, `CAS_HOST`, `CAS_PORT`, and `CAS_AUTHINFO` in production so batch scoring reads directly from the NYC Parks CAS library.
3. **Preserve Zero-Leakage Rules:** Ensure the SAS Viya score code retains the `Unknown Dead -> UNKNOWN` masking and excludes `flag_species_unknown_dead` and raw IDs (`OBJECTID`, `bin`, `bbl`, `address`, `Location 1`).
