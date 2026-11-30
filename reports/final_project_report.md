# Final Project Report — NYC Street Tree Health Prediction

**Project:** NYC Street Tree Health Prediction (2005 Census)  
**Architecture:** 9-Agent Modular Data Science & MLOps Lifecycle  
**Repository Root:** `C:\Users\prana\.gemini\antigravity\scratch\NYC-Street-Tree-Health-Prediction`  

---

## 1. Executive Summary

This project delivers an end-to-end, leak-free, reproducible machine learning and statistical inference system built on the **2005 NYC Street Tree Census** (`592,372` records, `54` raw columns, `324.26 MB` on disk). Every stage—from infrastructure auditing and data ingestion through preprocessing, exploratory analysis, statistical testing, feature engineering, multiclass classification, spatial cross-validation, paired model comparison, MLflow tracking, and FastAPI deployment—was implemented as modular, unit-tested Python packages and executed Jupyter notebooks.

**Headline Verified Outcomes:**
- **Target Scope (`status`, `0` missing):** `Good` (`393,464`, `66.4218%`), `Excellent` (`141,657`, `23.9135%`), `Poor` (`49,131`, `8.2939%`), and `Dead` (`8,120`, `1.3708%`).
- **Leakage Control:** Identified and neutralized a severe post-outcome target leak in `spc_latin == 'Unknown Dead'` (`4,612` rows, `100.0%` `Dead`, accounting for `56.80%` of all dead trees) by masking `'Unknown Dead'` $\rightarrow$ `'UNKNOWN'` before feature encoding and excluding `flag_species_unknown_dead` and all raw identifiers (`OBJECTID`, `objectid_1`, `bin`, `bbl`, `address`, `Location 1`).
- **Winning Model (`XGBClassifier`):** Achieved **Test Macro F1 = `0.5298`** (`0.529753`), **Accuracy = `63.89%`** (`0.638865`), **Macro OvR ROC-AUC = `0.8574`**, **`Dead` recall = `70.98%`**, and **`Poor` recall = `60.57%`** on the untouched `177,712`-row holdout split.
- **Statistical & Operational Superiority:** Outperformed runner-up `HistGradientBoostingClassifier` (`0.5071` Macro F1) by `+0.0227` (`95% CI: [+0.0211, +0.0244]`, McNemar exact $p = 1.44 \times 10^{-291}$, odds ratio `1.753:1`, `4,807` net additional correct test trees) while running `2.62×–4.38×` faster at batch inference.
- **Production Readiness:** Registered in local SQLite MLflow Model Registry (`nyc-street-tree-health-xgb` v1 `@champion`) and served via FastAPI (`deployment/app.py`) with **0 feature discrepancies across all 76 features** between offline batch preprocessing/engineering and online single-row JSON requests.

---

## 2. Infrastructure & SAS Viya Audit (Agent 9 / Section 3)

- **Observed Host Environment ([sas_viya_environment_audit.md](sas_viya_environment_audit.md)):**
  - OS: `Windows-11-10.0.26300-SP0` (`AMD64`), `18` logical CPU cores, `15.43 GB` total RAM (`2.14 GB` free at initial audit), `951.65 GB` disk (`427.01 GB` free), `Python 3.13.1`, `Git 2.47.1.windows.1`.
  - SAS Viya / CAS: No `CAS_HOST`/`SAS*`/`VIYA*` environment variables, no `SASHome`, and neither `swat` nor `saspy` installed.
  - Note: `statsmodels` was initially absent at baseline audit and subsequently installed (`statsmodels==0.15.0`) to support OLS diagnostics and power calculations.
- **Dual-Backend Connector ([src/data/viya_connector.py](../src/data/viya_connector.py)):** Implements `ViyaConnector` supporting SAS Viya CAS (`swat`), `saspy`, and automatic local `pandas` fallback with full unit test coverage ([tests/test_viya_connector.py](../tests/test_viya_connector.py)).

---

## 3. Data Understanding & Preprocessing (Agents 1 & 2)

| Stage | Input / Output | Shape | Memory / Disk | Key Verified Findings & Actions |
| :--- | :--- | :---: | :---: | :--- |
| **Agent 1: Audit** ([data_audit_report.md](data_audit_report.md)) | `table_NYC_STREET_TREE_CENSUS_2005.csv` | `592,372 × 54` | `1,328.73 MB` raw $\rightarrow$ `230.48 MB` opt. (`324.26 MB` disk) | Found `227,474` SAS `'.'` placeholders, `296` UTF-8 BOM `OBJECTID`s, `99,701` `boroname == '5'`, `8,840` `(0,0)` coords, `1,543` `tree_dbh <= 0`, `1,100` `tree_dbh > 60` (up to `2,100`), `0` exact duplicates, and `Unknown Dead` (`4,612` / `4,612` `Dead`). |
| **Agent 2: Clean** ([preprocessing_report.md](preprocessing_report.md)) | `cleaned_tree_census.csv` | `592,372 × 62` | `162.07 MB` RAM (`189.01 MB` disk) | Converted all SAS `'.'` placeholders to `NaN`; normalized `OBJECTID`, `address`, `spc_latin`; mapped `boroname == '5'` $\rightarrow$ `'Staten Island'`; dropped constant `state`; recoded `trunk_dmg` `433,220` NaNs to `'Unknown'` + `trunk_dmg_is_missing`; replaced invalid spatial/admin zeros with `NaN`; set `tree_dbh <= 0` to `NaN` (`flag_tree_dbh_nonpositive`) and capped `> 60` at `60.0` in (`flag_tree_dbh_capped`); preserved `35,658` co-located parcel trees (`0` exact duplicates). |

---

## 4. Exploratory Data Analysis & Statistical Inference (Agents 3 & 5)

### 4.1 Exploratory Data Analysis ([eda_insights.md](eda_insights.md))
- **Borough Disparities:** **Bronx** has the highest Unhealthy (`Poor + Dead`) rate at **`12.0167%`** (`10.0709%` `Poor`, `1.9458%` `Dead`), followed by **Manhattan** (`11.2537%`), **Queens** (`10.5738%`, largest volume `240,008` trees), **Brooklyn** (`9.0954%`), and **Staten Island** (`6.0832%`).
- **Species Vulnerability:** Top planted species are `LONDON PLANETREE` (`89,529`, `15.1136%`) and `MAPLE, NORWAY` (`74,721`, `12.6139%`). Among species with `n >= 500`, **`MAPLE, NORWAY`** carries both the highest `Poor` count (`13,154`) and `Poor` rate (`17.6042%`), ahead of `HORSECHESTNUT` (`16.1227%`).
- **Diameter & Infrastructure Signals:** Valid `Dead` trees average `7.9701` in (median `6.0` in) vs `12.19–13.12` in for living classes; `tree_dbh <= 0` rows (`n = 1,543`) are `68.96%` `Dead`. Physical conflict flags show substantial `Poor`-rate lifts: `inf_guard` (`+5.5335` pp, RR `1.67×`), `inf_canopy` (`+4.1338` pp), `horz_grate` (`+3.9770` pp), and `inf_paving` (`+2.5637` pp), while `trunk_dmg == 'Cavity'` exhibits `23.9318%` `Poor` health.

### 4.2 Statistical Analysis ([statistical_report.md](statistical_report.md))
- **Non-Normality:** D'Agostino-Pearson ($K^2 = 129,045.86$, $p < 10^{-300}$), Shapiro-Wilk ($W = 0.8959$), and KS ($D = 0.1200$) reject normality for `tree_dbh` (`skew = +1.2712`); Welch's $t$ and Mann-Whitney $U$ are reported across all contrasts.
- **31 Hypothesis Tests (Bonferroni & BH FDR corrected):**
  - `Living` vs `Dead` `tree_dbh`: Welch $t = 59.80$ ($p < 10^{-300}$), **medium** Cohen's $d = 0.5466$ (`12.88` vs `7.97` in).
  - `sidw_raise = 1` vs `0` `tree_dbh`: Welch $t = 179.20$ ($p < 10^{-300}$), **medium** Cohen's $d = 0.6435$ (`17.51` vs `11.88` in).
  - `Healthy` vs `Unhealthy` `tree_dbh`: Welch $t = 15.69$ ($p = 2.07 \times 10^{-55}$), **negligible** $d = 0.0672$ (`12.87` vs `12.27` in), demonstrating statistical vs. practical significance at $N \approx 592\text{k}$.
  - Pearson $\chi^2$ vs `status`: strongest associations are `trunk_dmg_is_missing` ($\chi^2 = 28,629.71$, Cramér's $V = 0.2198$), `trunk_dmg` ($\chi^2 = 32,798.18$, $V = 0.1359$), and `boroname` ($\chi^2 = 5,919.39$, $V = 0.0577$).
- **95% Wilson CIs:** Citywide `Poor` `8.2939%` `[8.2240%, 8.3644%]`; `Dead` `1.3708%` `[1.3415%, 1.4007%]`; Bronx Unhealthy `12.02%` `[11.76%, 12.28%]`.
- **Spatial OLS (`tree_dbh ~ longitude`, `n = 582,032`):** Slope `+10.7047` in/degree east ($p < 10^{-300}$), $R^2 = 0.023603$ (`2.36%`), RMSE `8.8785` in, Breusch-Pagan $p = 1.22 \times 10^{-122}$ — non-causal urban-forest geography proxy motivating non-linear multivariate ML.

---

## 5. Feature Engineering & Predictive Modeling (Agents 4 & 6)

### 5.1 Leak-Free Transformation ([feature_engineering_report.md](feature_engineering_report.md))
- Exported `data/processed/transformed_dataset.csv` (`592,372 × 80`, `192.83 MB` disk, `142.87 MB` RAM) and `data/processed/feature_transformer.joblib`.
- Stratified `70/30` split (`random_state=42`): `414,660` train / `177,712` test. All imputers, top-20 species / top-15 genera vocabularies, frequency encodings, Haversine centroids, and `StandardScaler` (`19` continuous/count features) were fitted **strictly on train**.
- `23` redundant/reference columns pruned (`0` infinite VIF columns; `76` final model features).

### 5.2 Classification Benchmark & Spatial Validation ([model_report.md](model_report.md))

| Rank | Model Family | Test Macro F1 | Accuracy | Macro OvR AUC | Weighted F1 | Fit Time (s) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **1** | **`XGBClassifier`** (`tree_method="hist"`, balanced) | **0.5298** | **0.6389** | **0.8574** | **0.6643** | 110.31 |
| **2** | **`HistGradientBoostingClassifier`** (balanced) | 0.5071 | 0.6118 | 0.8495 | 0.6414 | 80.90 |
| **3** | `RandomForestClassifier` | 0.4606 | 0.5482 | 0.8006 | 0.5743 | 548.89 |
| **4** | `DecisionTreeClassifier` | 0.3984 | 0.4933 | 0.7502 | 0.5270 | 45.91 |
| **5** | `LogisticRegression` (L2, collinearity-pruned) | 0.3430 | 0.4067 | 0.7200 | 0.4297 | 11.29 |

- **Spatial Group CV (`StratifiedGroupKFold`, `train = 414,660`):** `XGBClassifier` Macro F1 drops from `0.5298` (random stratified) to `0.4060 ± 0.0295` across held-out boroughs and `0.4313 ± 0.0154` across held-out NTAs, quantifying geographic micro-climate sensitivity.
- **SHAP Explainability (`n = 2,000`):** Top drivers are `spc_latin_token_count` (`0.8903`), `trunk_dmg_is_missing` (`0.8241`), `cen_year_is_2006` (`0.6611`), `spc_latin_grouped_idx` (`0.5047`), `longitude` (`0.4697`), and `dbh_borough_ratio` (`0.4176`).
- **Secondary Continuous Regression (`tree_dbh`, `68` non-DBH features):** `HistGradientBoostingRegressor` achieves **`RMSE = 6.0292` in**, **`MAE = 4.2770` in**, and **`R² = 0.5517`**, outperforming `Ridge` (`R² = 0.2626`, `RMSE = 7.7328` in).

---

## 6. Paired Model Comparison & Prospective Trial Design (Agent 7)

Evaluated on the exact same untouched `177,712` test observations ([ab_testing_report.md](ab_testing_report.md)):
- **Paired Bootstrap (`n_boot = 1,000`):** `XGBClassifier` outperforms `HistGradientBoostingClassifier` by **`+0.0227` Macro F1** (`95% CI: [+0.0211, +0.0244]`), **`+0.0270` Accuracy** (`[+0.0257, +0.0285]`), and **`+0.0078` Macro OvR AUC** (`0.8574` vs `0.8495`), winning F1 on all 4 classes (`Dead`: `+0.0296`, `Poor`: `+0.0221`, `Excellent`: `+0.0123`, `Good`: `+0.0267`).
- **McNemar's Test:** `n11 = 102,347`, `b = 11,187` (XGB right / HGB wrong), `c = 6,380` (XGB wrong / HGB right), `n00 = 57,798`; odds ratio **`1.753:1`**, $\chi^2 = 1,314.83$, exact binomial $p = 1.44 \times 10^{-291}$.
- **Prospective Cluster-Randomized Field Design:** Because the 2005 census is purely observational, causal field impact requires an NTA-cluster randomized trial (`ICC = 0.02`, `m = 250`, `DEFF = 5.98`, `80%` power, $\alpha = 0.05$): **`172` NTA clusters** (`86` per arm, `42,530` inspections) to detect a `+3.0 pp` inspection yield lift.

---

## 7. MLOps, FastAPI Deployment & Quality Assurance (Agents 8 & 9)

- **MLflow Tracking & Registry ([mlflow_tracking.py](../mlflow/mlflow_tracking.py), [model_registry.py](../mlflow/model_registry.py)):** All 5 runs logged to SQLite (`mlflow/mlflow.db`, Experiment ID `1`) and `XGBClassifier` registered as `nyc-street-tree-health-xgb` version `1` (`@champion`).
- **FastAPI Serving ([deployment/app.py](../deployment/app.py), [deployment_guide.md](deployment_guide.md)):** Exposes `GET /health`, `GET /model-info`, and `POST /predict` with strict Pydantic v2 validation (`422` on invalid input, `503` on uninitialized runtime) and **0 discrepancies across all 76 features** on real census row parity verification.
- **Verification & CI:** All 7 notebooks (`01`–`07`) executed cleanly with saved outputs, syntax compilation passes across `src mlflow deployment tests`, and the automated `pytest` suite (including end-to-end synthetic integration testing in `tests/test_integration_pipeline.py`) passes without skips or failures.
