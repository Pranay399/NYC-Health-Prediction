# NYC Street Tree Health Prediction

End-to-end, leak-free data science, statistical inference, and MLOps platform predicting street tree health (`Excellent`, `Good`, `Poor`, `Dead`) on the **2005 NYC Street Tree Census** (`592,372` records, `54` raw columns), built with dual compatibility for **SAS Viya (CAS / SASPy)** and local **Python / Pandas / MLflow / FastAPI**.

---

## Key Verified Results

- **Dataset Scope:** `592,372` street trees across 5 NYC boroughs (`Good` `66.42%`, `Excellent` `23.91%`, `Poor` `8.29%`, `Dead` `1.37%`; `0` missing target labels).
- **Memory & Quality Engineering:** Reduced Pandas in-memory footprint from `1,328.73 MB` (raw) to `230.48 MB` (loader) and `162.07 MB` (`cleaned_tree_census.csv`, `189.01 MB` on disk); resolved `227,474` disguised SAS `'.'` placeholders, `296` UTF-8 BOM artifacts, `99,701` `boroname == '5'` entries, and sentinel zeros without dropping co-located parcel trees.
- **Zero-Leakage Feature Pipeline:** `TreeFeaturePipeline` (`76` features, `0` infinite VIF columns) fitted strictly on the stratified 70% training split (`414,660` train / `177,712` test), masking `'Unknown Dead'` (`4,612` rows, `100%` `Dead`) to `'UNKNOWN'` and dropping raw IDs (`OBJECTID`, `objectid_1`, `bin`, `bbl`, `address`, `Location 1`, `flag_species_unknown_dead`).
- **Winning Classifier (`XGBClassifier`):** **Test Macro F1 = `0.5298`**, **Accuracy = `63.89%`**, **Macro OvR ROC-AUC = `0.8574`** (`Dead` recall `70.98%`, `Poor` recall `60.57%`), beating `HistGradientBoostingClassifier` (`0.5071` Macro F1) by `+0.0227` (`95% CI: [+0.0211, +0.0244]`, McNemar exact $p = 1.44 \times 10^{-291}$) and running `2.62×–4.38×` faster at inference.
- **Production Parity & Serving:** Registered in MLflow Model Registry (`nyc-street-tree-health-xgb` v1 `@champion`) and served via FastAPI (`deployment/app.py`) with **0 feature discrepancies across all 76 features** vs. `transformed_dataset.csv`.

---

## Project Architecture

```text
NYC-Street-Tree-Health-Prediction/
├── .github/workflows/
│   ├── ci.yml                         # GitHub Actions syntax + pytest CI
│   └── cd.yml                         # Docker GHCR publish, bundle & deploy CD
├── .dockerignore                      # Excludes large CSVs/local DBs from Docker context
├── data/
│   ├── raw/                           # Untracked raw CSV (table_NYC_STREET_TREE_CENSUS_2005.csv)
│   └── processed/                     # Untracked cleaned/transformed CSVs & feature_transformer.joblib
├── deployment/
│   ├── app.py                         # FastAPI service (/health, /model-info, /predict)
│   ├── dashboard.py                   # Streamlit deployment & monitoring dashboard
│   ├── Dockerfile                     # Containerized API build
│   └── requirements.txt               # Serving runtime dependencies
├── mlflow/
│   ├── mlflow_tracking.py             # Logs candidate runs, metrics, SHAP & confusion matrices
│   └── model_registry.py              # Registers winning XGBClassifier (@champion alias)
├── models/
│   ├── model_metadata.json            # Canonical 76-feature order & verified test metrics
│   └── top2_test_predictions.npz      # Untouched 177,712-row predictions (binary .pkl ignored)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_statistical_analysis.ipynb
│   ├── 06_model_training.ipynb
│   ├── 07_model_comparison.ipynb
│   └── 08_mlflow_and_deployment.ipynb
├── reports/
│   ├── final_project_report.md        # Comprehensive 9-agent project report
│   ├── sas_viya_environment_audit.md  # Local hardware/software & SAS Viya audit
│   ├── data_audit_report.md           # Agent 1 data dictionary & quality report
│   ├── preprocessing_report.md        # Agent 2 cleaning & outlier audit
│   ├── eda_insights.md                # Agent 3 exploratory findings & 12 charts
│   ├── feature_engineering_report.md  # Agent 4 feature pipeline, scaling & VIF audit
│   ├── statistical_report.md          # Agent 5 31 hypothesis tests, Wilson CIs & OLS
│   ├── model_report.md                # Agent 6 5-model benchmark, spatial CV & SHAP
│   ├── ab_testing_report.md           # Agent 7 bootstrap/McNemar comparison & trial design
│   └── deployment_guide.md            # Agent 8 MLflow, FastAPI & Viya migration guide
├── src/
│   ├── data/
│   │   ├── viya_connector.py          # SAS Viya CAS (swat) / SASPy adapter + Pandas fallback
│   │   ├── data_understanding.py      # Memory-optimized profiling & data quality audit
│   │   └── eda_analysis.py            # Univariate, bivariate & spatial EDA
│   ├── preprocessing/
│   │   └── preprocessing_pipeline.py  # Deterministic cleaning & sentinel handling
│   ├── features/
│   │   └── feature_engineering.py     # Leak-free TreeFeaturePipeline
│   ├── statistics/
│   │   └── statistical_analysis.py    # Normality, Welch/MWU, Chi-Square, Wilson CI & OLS
│   ├── models/
│   │   └── model_training.py          # 5 classifiers, Spatial Group CV, SHAP & DBH regression
│   └── evaluation/
│       └── model_ab_testing.py        # Paired bootstrap, McNemar & prospective power design
├── tests/                             # Unit & end-to-end synthetic integration tests
├── project_status.md                  # 9-agent lifecycle tracker
├── pytest.ini
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m pip install -r requirements.txt
```
> **SAS Viya Note:** `ViyaConnector` (`src/data/viya_connector.py`) supports `swat` (CAS) via `CAS_HOST`/`CAS_PORT` and `saspy` via `SASPY_CFGNAME`, automatically falling back to local `pandas` when no SAS Viya server is configured. See [reports/sas_viya_environment_audit.md](reports/sas_viya_environment_audit.md).

### 2. Run Full Pipeline (when `data/raw/table_NYC_STREET_TREE_CENSUS_2005.csv` is present)
```bash
python -m src.preprocessing.preprocessing_pipeline
python -m src.features.feature_engineering
python -m src.statistics.statistical_analysis
python -m src.models.model_training
python -m src.evaluation.model_ab_testing
python mlflow/model_registry.py
```

### 3. Start Inference Service, Streamlit Dashboard & MLflow UI
```bash
# FastAPI REST service
python -m uvicorn deployment.app:app --host 0.0.0.0 --port 8000

# Streamlit deployment & monitoring dashboard
python -m streamlit run deployment/dashboard.py --server.port 8501

# MLflow tracking & model registry UI
python -m mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
```

### 4. Run Tests & Syntax Checks
```bash
python -m compileall -q src mlflow deployment tests
python -m pytest -v
```
