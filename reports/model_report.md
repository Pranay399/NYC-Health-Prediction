# Machine Learning Modeling, Spatial Validation, SHAP & Regression Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 6 — Machine Learning & Prediction (`@ml-engineer`)  
**Input Dataset (Read-Only):** [`data/processed/transformed_dataset.csv`](../data/processed/transformed_dataset.csv) (`592,372` rows × `80` columns: `76` leakage-free features, `3` target columns, `1` split indicator)  
**Alignment Source (Read-Only):** [`data/processed/cleaned_tree_census.csv`](../data/processed/cleaned_tree_census.csv) (`boroname`, `nta`, and unscaled positive `tree_dbh`)  
**Owned Deliverables:**
- Training & Evaluation Module: [`src/models/model_training.py`](../src/models/model_training.py)
- Unit Tests: [`tests/test_model_training.py`](../tests/test_model_training.py)
- Executed Notebook: [`notebooks/06_model_training.ipynb`](../notebooks/06_model_training.ipynb)
- Serialized Top-2 Models & Handoff Artifacts (for Agents 7 & 8): `models/best_model.pkl` (`XGBClassifier`), `models/second_best_model.pkl` (`HistGradientBoostingClassifier`), `models/model_metadata.json`, `models/top2_test_predictions.npz`
- Model Comparison Table: [`reports/model_comparison.csv`](model_comparison.csv)
- Visualization Suite: [`reports/model_visualizations/`](model_visualizations/)

---

## 1. Executive Summary & Leakage-Free Protocol

1. **Best Multiclass Health Classifier — `XGBClassifier` (`tree_method="hist"`, balanced sample weights):** Achieved the highest **Test Macro F1 = `0.5298`** (`0.529753`), **Macro OvR ROC-AUC = `0.8574`**, **Weighted F1 = `0.6643`**, and **Accuracy = `63.89%`** on the untouched `177,712`-row test split, outperforming `HistGradientBoostingClassifier` (`0.5071`), `RandomForestClassifier` (`0.4606`), `DecisionTreeClassifier` (`0.3984`), and `LogisticRegression` (`0.3430`).
2. **Class Imbalance & Minority Recall:** Because `Dead` (`1.37%`) and `Poor` (`8.29%`) trees are heavily outnumbered by `Good` (`66.42%`) and `Excellent` (`23.91%`), balanced class weighting trained strictly on `train` (`414,660` rows) prioritizes minority health detection: `XGBClassifier` recovers **`70.98%` of `Dead` trees** (`OvR AUC = 0.941`) and **`60.57%` of `Poor` trees**, while `HistGradientBoostingClassifier` recovers **`73.07%` of `Dead`** and **`62.09%` of `Poor`**. High minority recall trades off against lower minority precision (`Dead` precision `0.2704`, `Poor` precision `0.2622`), creating a strong candidate for threshold/cost-curve calibration in Agent 7.
3. **Geographic Generalization (Spatial CV):** Holding out entire NYC boroughs (`StratifiedGroupKFold`, `n_splits=5`) drops `XGBClassifier` Macro F1 from `0.5298` (random stratified) to **`0.4060 ± 0.0295`**, while holding out 20% of neighborhoods (`nta`) yields **`0.4313 ± 0.0154`**. Street tree condition depends noticeably on borough/neighborhood-specific micro-environments and survey patterns.
4. **Top Health Drivers (SHAP `n = 2,000` Test Subsample):** Species record completeness/complexity (`spc_latin_token_count`), trunk damage reporting (`trunk_dmg_is_missing`, `ohe_trunk_dmg_Cavity`), survey wave (`cen_year_is_2006`), relative diameter (`dbh_borough_ratio`, `dbh_species_ratio`, `tree_dbh`), spatial coordinates (`longitude`, `latitude`, `dist_nyc_centroid_km`, `zipcode_freq`, `nta_freq`), and pit type (`ohe_pit_type_Lawn`) dominate predictions.
5. **Secondary Continuous Regression (`tree_dbh`):** With all `8` DBH-derived features strictly excluded (`68` predictors remaining across `590,829` valid positive-DBH trees), `HistGradientBoostingRegressor` achieves **`RMSE = 6.03` in**, **`MAE = 4.28` in**, and **`R² = 0.5517`**, more than doubling linear `Ridge` (`R² = 0.2626`, `RMSE = 7.73` in).

### Zero-Leakage & Memory Guardrails
- **Split Isolation:** Tuning used only an internal 80/20 stratified validation split inside `train` (`414,660` rows); exact-split `DecisionTreeClassifier` and `RandomForestClassifier` tuned hyperparameters on a deterministic `120,000`-row stratified slice of `X_tr` evaluated on `X_val` (`82,932` rows), then refitted on 100% of `X_train`. The `177,712`-row `test` split was never touched until final metric evaluation.
- **Memory Discipline:** Predictors were loaded as compact `float32`/`int8`/`int16` arrays (`~180 MB` combined for train + test), parallelism was capped (`n_jobs=4` OpenMP for XGBoost/HGB, `n_jobs=2` for RandomForest), and `gc.collect()` ran between every model fit.

---

## 2. Multiclass Classification Results (Untouched Test Set, `N = 177,712`)

Target classes (`status_label_enc`): `Dead = 0` (`2,436`), `Excellent = 1` (`42,497`), `Good = 2` (`118,040`), `Poor = 3` (`14,739`). All models used `random_state=42` and balanced class/sample weights computed strictly on `train`.

| Rank | Model Family | Estimator & Selected Hyperparameters | Train-Val Macro F1 | Test Macro F1 | Test Weighted F1 | Accuracy | Macro Prec. | Macro Recall | OvR AUC (Macro) | OvR AUC (Wtd.) | Fit (s) | Predict (s) |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **XGBoost** | `XGBClassifier(max_depth=10, lr=0.06, n_estimators=278, subsample=0.8, colsample=0.8, tree_method='hist', sample_weight='balanced')` | 0.5323 | **0.5298** | **0.6643** | **0.6389** | **0.4961** | **0.6707** | **0.8574** | **0.8269** | 110.31 | 5.84 |
| **2** | **Gradient Boosting** | `HistGradientBoostingClassifier(max_leaf_nodes=127, lr=0.08, min_samples_leaf=50, max_iter=143, class_weight='balanced')` | 0.5117 | **0.5071** | 0.6414 | 0.6118 | 0.4802 | 0.6653 | 0.8495 | 0.8162 | 80.90 | 25.22 |
| **3** | **Random Forest** | `RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=15, max_samples=0.4, class_weight='balanced_subsample')` | 0.4429 | 0.4606 | 0.5743 | 0.5482 | 0.4390 | 0.6106 | 0.8006 | 0.7398 | 548.89 | 3.65 |
| **4** | **Decision Tree** | `DecisionTreeClassifier(max_depth=20, min_samples_leaf=20, class_weight='balanced')` | 0.3650 | 0.3984 | 0.5270 | 0.4933 | 0.3989 | 0.5815 | 0.7502 | 0.7134 | 45.91 | 0.10 |
| **5** | **Logistic Regression** | `Pipeline(ColumnTransformer(drop 4 collinear/idx cols + StandardScaler) + LogisticRegression(C=0.01, solver='lbfgs', class_weight='balanced'))` | 0.3441 | 0.3430 | 0.4297 | 0.4067 | 0.3585 | 0.5399 | 0.7200 | 0.6378 | 11.29 | 0.74 |

*Note on Logistic Regression collinearity handling:* As flagged by Agent 4's VIF audit, `dbh_borough_ratio`, `tree_dbh_group`, `spc_latin_grouped_idx`, and `spc_genus_grouped_idx` are dropped inside the `LogisticRegression` `ColumnTransformer` (using integer column indices so the saved pipeline accepts the standard 76-feature matrix directly) before `StandardScaler` + L2-regularized `LogisticRegression`.

### Per-Class Performance & Confusion Analysis (Top 2 Models)

| Model | Class | Support | Precision | Recall | F1-Score | Key Misclassification Pattern |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`XGBClassifier`** | `Dead` | 2,436 | 0.2704 | 0.7098 | 0.3916 | `1,729` true `Dead` caught; `3,107` `Good` and `1,026` `Excellent` trees flagged as `Dead` due to balanced 48× weighting |
| **`XGBClassifier`** | `Excellent` | 42,497 | 0.5578 | 0.7749 | 0.6487 | `32,932` caught; `23,690` `Good` trees predicted as `Excellent` |
| **`XGBClassifier`** | `Good` | 118,040 | 0.8941 | 0.5926 | 0.7128 | Highest precision (`89.4%`), with `23,690` spilled to `Excellent` and `21,298` to `Poor` |
| **`XGBClassifier`** | `Poor` | 14,739 | 0.2622 | 0.6057 | 0.3659 | `8,928` caught; `21,298` `Good` trees flagged as `Poor` |
| **`HistGradientBoosting`** | `Dead` | 2,436 | 0.2406 | 0.7307 | 0.3620 | Slightly higher `Dead` recall (`73.1%`) but lower precision (`24.1%`) |
| **`HistGradientBoosting`** | `Excellent` | 42,497 | 0.5516 | 0.7519 | 0.6364 | `31,954` caught; `23,650` `Good` spilled to `Excellent` |
| **`HistGradientBoosting`** | `Good` | 118,040 | 0.8910 | 0.5578 | 0.6861 | `65,842` caught |
| **`HistGradientBoosting`** | `Poor` | 14,739 | 0.2378 | 0.6209 | 0.3439 | `9,151` caught; `24,773` `Good` flagged as `Poor` |

Visualizations: [`01_model_comparison_and_spatial_cv.png`](model_visualizations/01_model_comparison_and_spatial_cv.png), [`02_confusion_matrices_top2.png`](model_visualizations/02_confusion_matrices_top2.png), and [`03_multiclass_roc_curves.png`](model_visualizations/03_multiclass_roc_curves.png).

---

## 3. Spatially Grouped Validation (`StratifiedGroupKFold` on `train`, `N = 414,660`)

To test whether models generalize across **unseen geographic regions** rather than memorizing local street coordinates, we evaluated 5-fold `StratifiedGroupKFold` strictly inside `train` using `boroname` and `nta` aligned from `cleaned_tree_census.csv`:

### 3.1 Leave-One-Borough-Out Spatial CV (`boroname`, 5 Folds)

| Held-Out Borough | Val Rows | `XGBClassifier` Macro F1 | `XGBClassifier` Accuracy | `HistGradientBoosting` Macro F1 | `HistGradientBoosting` Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Queens** | 168,014 | 0.3845 | 0.5560 | 0.3739 | 0.5388 |
| **Brooklyn** | 99,844 | 0.3932 | 0.5934 | 0.3850 | 0.5596 |
| **Staten Island** | 69,725 | 0.3705 | 0.5729 | 0.3594 | 0.4824 |
| **Bronx** | 42,069 | 0.4375 | 0.5082 | 0.4096 | 0.4192 |
| **Manhattan** | 35,008 | 0.4442 | 0.4528 | 0.4218 | 0.4147 |
| **Mean ± Std** | — | **0.4060 ± 0.0295** | **0.5366 ± 0.0505** | **0.3900 ± 0.0229** | **0.4829 ± 0.0595** |

### 3.2 Neighborhood Group Spatial CV (`nta`, 5 Folds, `XGBClassifier`)

- **Mean Macro F1:** **`0.4313 ± 0.0154`** (Fold Macro F1s across 37–41 held-out NTAs per fold: `0.4183`, `0.4333`, `0.4520`, `0.4101`, `0.4428`).
- **Mean Accuracy:** **`0.5280 ± 0.0171`** (Fold Accuracies: `0.5110`, `0.5426`, `0.5467`, `0.5044`, `0.5351`).
- **Spatial Generalization Finding:** Moving from random stratified evaluation (`0.5298` Macro F1) to unseen neighborhoods (`0.4313`) and unseen boroughs (`0.4060`) reduces Macro F1 by `0.098–0.124`. Geographic coordinate features (`latitude`, `longitude`, `dist_nyc_centroid_km`) and borough/NTA density features learn strong local patterns that only partially transfer across borough boundaries (e.g., Staten Island vs Manhattan urban-forest profiles).

---

## 4. Explainability: SHAP (`n = 2,000` Test Subsample) & Native Feature Importances

`shap.TreeExplainer` was executed on the winning `XGBClassifier` over a deterministic test subsample (`n = 2,000, random_state = 42`). See [`04_shap_summary_bar.png`](model_visualizations/04_shap_summary_bar.png), [`05_shap_beeswarm_dead_and_poor.png`](model_visualizations/05_shap_beeswarm_dead_and_poor.png), and [`06_feature_importance_top20.png`](model_visualizations/06_feature_importance_top20.png).

### Top 15 Global Health Drivers by Mean |SHAP Value|

| Rank | Feature | Total Mean \|SHAP\| | `Dead` | `Excellent` | `Good` | `Poor` | Plain-Language Urban Forestry Interpretation |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `spc_latin_token_count` | **0.8903** | 0.5529 | 0.1472 | 0.1631 | 0.0272 | Trees with single-token `UNKNOWN` species (after `Unknown Dead` masking) vs full binomial/cultivar names strongly distinguish `Dead` trees (`0.553` Dead SHAP). |
| 2 | `trunk_dmg_is_missing` | **0.8241** | 0.1068 | 0.3273 | 0.0205 | 0.3695 | When physical trunk damage is documented (`== 0`), SHAP shifts sharply toward `Poor` (`0.369`) and away from `Excellent` (`0.327`). |
| 3 | `cen_year_is_2006` | **0.6611** | 0.3718 | 0.2378 | 0.0339 | 0.0176 | Captures systematic rating & mortality differences between the 2005 vs 2006 survey waves across NYC boroughs. |
| 4 | `spc_latin_grouped_idx` | **0.5047** | 0.2444 | 0.0652 | 0.0835 | 0.1116 | Species-specific resilience (e.g., London Planetree vs Norway Maple vs Callery Pear) drives mortality and `Poor` health risk. |
| 5 | `longitude` | **0.4697** | 0.1819 | 0.1151 | 0.0857 | 0.0870 | East-west urban corridor gradient across Manhattan, Brooklyn, Queens, and Staten Island. |
| 6 | `dbh_borough_ratio` | **0.4176** | 0.3039 | 0.0307 | 0.0291 | 0.0539 | Trees much smaller than their borough's average diameter (`low` ratio) face sharply elevated `Dead` risk (young-tree establishment mortality). |
| 7 | `latitude` | **0.3928** | 0.1394 | 0.1165 | 0.0810 | 0.0559 | North-south spatial variation (e.g., Bronx vs Staten Island neighborhoods). |
| 8 | `spc_genus_freq` | **0.3738** | 0.1544 | 0.0776 | 0.0236 | 0.1182 | Prevalence of a botanical genus signals adaptability to NYC street conditions. |
| 9 | `dist_nyc_centroid_km` | **0.3605** | 0.1158 | 0.1062 | 0.0885 | 0.0500 | Outer-borough residential corridors vs dense central Manhattan/Brooklyn streetscapes. |
| 10 | `dbh_species_ratio` | **0.3242** | 0.1628 | 0.0423 | 0.0418 | 0.0773 | Trees stunted or newly planted relative to their species' typical diameter show higher mortality and `Poor` condition. |
| 11 | `ohe_pit_type_Lawn` | **0.3040** | 0.0976 | 0.0467 | 0.0774 | 0.0823 | Lawn strips provide better root soil volume and moisture than constrained concrete sidewalk pits. |
| 12 | `dist_borough_centroid_km` | **0.3036** | 0.1134 | 0.0695 | 0.0659 | 0.0548 | Intra-borough spatial proximity and micro-climate effects. |
| 13 | `spc_latin_freq` | **0.2781** | 0.1140 | 0.0740 | 0.0519 | 0.0382 | Common street species vs rare/unusual plantings. |
| 14 | `zipcode_freq` | **0.2721** | 0.0932 | 0.0712 | 0.0564 | 0.0513 | Local planting density at ZIP-code scale. |
| 15 | `nta_freq` | **0.2431** | 0.0806 | 0.0771 | 0.0433 | 0.0421 | Neighborhood street tree density. |

*Additional key physical indicators:* `tree_dbh` (`0.1912`), `infra_issue_count` (`0.1476`), `wire_issue_count` (`0.1169`), and `ohe_trunk_dmg_Cavity` (ranked #6 by native XGBoost gain at `0.0211` and a top-12 `Poor` beeswarm driver) directly confirm that physical infrastructure conflict and trunk cavities push predictions toward `Poor` health.

---

## 5. Secondary Regression Task (Separate Exercise): Predicting Continuous `tree_dbh`

Completely separate from `status` classification, we predicted raw continuous trunk diameter (`tree_dbh` > 0 in `cleaned_tree_census.csv`, `n_train = 413,602`, `n_test = 177,227`, mean `12.82` in, std `8.99` in). All **`8` DBH-derived features** (`tree_dbh`, `tree_dbh_group`, `flag_tree_dbh_nonpositive`, `flag_tree_dbh_outlier_iqr`, `flag_tree_dbh_outlier_zscore`, `flag_tree_dbh_capped`, `dbh_borough_ratio`, `dbh_species_ratio`) were strictly excluded, leaving **`68` non-DBH features**.

| Regression Model | Train Rows | Test Rows | Features | Test RMSE (in) | Test MAE (in) | Test $R^2$ | Fit Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HistGradientBoostingRegressor`** (`max_leaf_nodes=127, lr=0.08, min_samples_leaf=50, max_iter=300`) | 413,602 | 177,227 | 68 | **6.0292** | **4.2770** | **0.5517** | 75.68 |
| **`Ridge`** (`StandardScaler + Ridge(alpha=10.0)`) | 413,602 | 177,227 | 68 | 7.7328 | 5.7442 | 0.2626 | 1.74 |

Non-linear interactions between species/genus, spatial neighborhood, sidewalk/infrastructure flags, and pit type explain **55.17%** of diameter variance (`RMSE = 6.03` in, `MAE = 4.28` in), compared to `26.26%` for linear `Ridge`. Residual diagnostics in [`07_secondary_regression_dbh.png`](model_visualizations/07_secondary_regression_dbh.png) show well-centered predictions for small/medium trees (`3–25` in) with mild under-prediction at extreme mature diameters (`40–60` in cap) where tree age is unobserved.

---

## 6. Verification & Handoff to Agents 7 & 8

- **Unit Tests:** `python -m pytest -v tests/test_model_training.py` passed (`5/5` tests on synthetic mini-data verifying split loading, alignment validation, collinear feature handling in `LogisticRegression`, all 5 model families, spatial `StratifiedGroupKFold`, DBH-leakage exclusion in regression, and `pickle`/`joblib` round-trip).
- **Notebook Execution:** `notebooks/06_model_training.ipynb` executed end-to-end via `nbclient` with `0` errors.
- **Handoff Notes for Agent 7 (`@evaluator`):** `models/best_model.pkl` (`XGBClassifier`), `models/second_best_model.pkl` (`HistGradientBoostingClassifier`), `models/top2_test_predictions.npz` (`y_test`, `best_pred`, `best_proba`, `second_best_pred`, `second_best_proba`), and `models/model_metadata.json` are ready for McNemar's test, 1,000-sample bootstrap confidence intervals, and probability threshold calibration.
- **Handoff Notes for Agent 8 (`@deployment-engineer`):** Both `.pkl` models accept the exact `76`-column `float32` feature order listed in `models/model_metadata.json["feature_names"]` (output by `data/processed/feature_transformer.joblib`) and load via either `pickle.load` or `joblib.load`.
