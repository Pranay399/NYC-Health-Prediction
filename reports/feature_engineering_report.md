# Feature Engineering & Data Transformation Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 4 — Feature Engineering & Data Transformation (`@feature-engineer`)  
**Input Dataset (Read-Only):** `data/processed/cleaned_tree_census.csv` (`592,372` rows × `62` columns)  
**Connector:** `ViyaConnector` (`src/data/viya_connector.py`, active backend: local `pandas` fallback)  
**Owned Deliverables:**
- Pipeline Module: [`src/features/feature_engineering.py`](../src/features/feature_engineering.py)
- Reusable Fitted Transformer: `data/processed/feature_transformer.joblib`
- Transformed Dataset: `data/processed/transformed_dataset.csv` (`592,372` rows × `80` columns; `192.83 MB` on disk; `142.87 MB` in memory)
- Feature Dictionary: [`reports/feature_dictionary.csv`](feature_dictionary.csv) (`80` rows: `76` model features + `3` target representations + `1` split indicator)
- Executed Notebook: [`notebooks/04_feature_engineering.ipynb`](../notebooks/04_feature_engineering.ipynb) (`5/5` code cells executed via `nbclient`, `0` errors)
- Unit Tests: [`tests/test_feature_engineering.py`](../tests/test_feature_engineering.py)

---

## 1. Executive Summary & Zero-Leakage Split Architecture

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Input Shape (`cleaned_tree_census.csv`)** | `592,372 × 62` | `189.01 MB` CSV / `162.07 MB` optimized RAM |
| **Output Shape (`transformed_dataset.csv`)** | `592,372 × 80` | `192.83 MB` CSV / `142.87 MB` RAM |
| **Model Feature Count (`X`)** | `76` | `19` `StandardScaler` continuous/count cols + `57` `int8`/`int16` cols |
| **Target & Split Metadata Columns** | `4` | `status`, `status_ord`, `status_label_enc`, `split` (excluded from `X`) |
| **Deterministic Stratified Split** | `70% / 30%` | `random_state=42`, stratified on `status` (`414,660` train / `177,712` test) |
| **Infinite VIF Columns** | `0` | Full column rank after dropping `23` redundant/reference columns |

### Zero-Leakage Protocol (Shared with Agents 6 & 8)
All stateful transformations inside `TreeFeaturePipeline.fit(X_train)` are fitted **strictly on the 414,660-row training split** (`split == "train"`):
- Train-only imputers: `tree_dbh` median (`11.0` in), borough-wise coordinate medians/means, NYC coordinate centroid, and train species/borough baseline stats (`dbh_borough_ratio`, `dbh_species_ratio`, `dist_nyc_centroid_km`, `dist_borough_centroid_km`).
- Train-only frequency & top-N vocabularies: `spc_latin` (top 20 covering `89.14%` of train rows), `spc_genus` (top 15 covering `95.51%` of train rows), `zipcode_freq`, `nta_freq`.
- Train-only scalers: both `StandardScaler` and `MinMaxScaler` fitted solely on `X_train` continuous/count features (`19` columns).
- Exact split distribution:
  - **Train (`414,660`):** `Good` (`275,424`), `Excellent` (`99,160`), `Poor` (`34,392`), `Dead` (`5,684`)
  - **Test (`177,712`):** `Good` (`118,040`), `Excellent` (`42,497`), `Poor` (`14,739`), `Dead` (`2,436`)

---

## 2. Categorical Encoding (Section A)

1. **Ordinal Encoding (genuine domain ordering):**
   - `status_ord`: `Dead (0) < Poor (1) < Good (2) < Excellent (3)`
   - `soil_lvl_ord`: `Below (0) < Level (1) < Above (2)`
   - `tree_dbh_group`: `Sapling <=3" (0) < Small 4–10" (1) < Medium 11–20" (2) < Large 21–35" (3) < Veteran >35" (4)`
2. **Label Encoding:**
   - Target `status_label_enc` (`sklearn.preprocessing.LabelEncoder`): `Dead=0, Excellent=1, Good=2, Poor=3` (saved on `pipeline.target_label_encoder_`).
   - Documented high-cardinality integer indices for tree-based / embedding models **only** (never treated as linear numeric features): `spc_latin_grouped_idx` (top 20 + `OTHER`, unseen `-> -1`) and `spc_genus_grouped_idx` (top 15 + `OTHER`, unseen `-> -1`). Nominal strings are **never** blindly label-encoded as linear features.
3. **One-Hot Encoding (`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`):**
   - Fitted on nominal low/medium-cardinality columns: `boroname` (5), `tree_loc` (9), `pit_type` (4), `trunk_dmg` (4), and extracted `address_street_type` (8).
   - Most-frequent reference categories (`ohe_boroname_Queens`, `ohe_tree_loc_Front`, `ohe_pit_type_Sidewalk_Pit`, `ohe_address_street_type_street`, `ohe_trunk_dmg_Unknown`, `ohe_trunk_dmg_Trunk_Wound`) are pruned in Stage F for full column rank.

---

## 3. Feature Scaling Comparison (Section B)

Both `StandardScaler` ($z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$) and `MinMaxScaler` ($x' = (x - \min_{\text{train}}) / (\max_{\text{train}} - \min_{\text{train}})$) were fitted on the `414,660` training rows across all `19` continuous/count features. `StandardScaler` is exported in `transformed_dataset.csv` because skewed diameter and count outliers (e.g., `tree_dbh` max `60.0` in, `dbh_species_ratio` max `11.22`) compress bulk values near `[0.08, 0.29]` under `MinMaxScaler`, whereas `StandardScaler` centers every feature at `mean = 0.0` and `std = 1.0`.

| Feature (Train Split, `n = 414,660`) | Scaling | Mean | Std | Min | Q25 | Median | Q75 | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree_dbh` | Raw (Imputed) | 12.8054 | 8.9719 | 1.0000 | 6.0000 | 11.0000 | 18.0000 | 60.0000 |
| `tree_dbh` | `StandardScaler` | 0.0000 | 1.0000 | -1.3158 | -0.7585 | -0.2012 | 0.5790 | 5.2602 |
| `tree_dbh` | `MinMaxScaler` | 0.2001 | 0.1521 | 0.0000 | 0.0847 | 0.1695 | 0.2881 | 1.0000 |
| `infra_issue_count` | Raw | 1.7568 | 1.5679 | 0.0000 | 1.0000 | 1.0000 | 3.0000 | 12.0000 |
| `infra_issue_count` | `StandardScaler` | 0.0000 | 1.0000 | -1.1205 | -0.4827 | -0.4827 | 0.7929 | 6.5331 |
| `infra_issue_count` | `MinMaxScaler` | 0.1464 | 0.1307 | 0.0000 | 0.0833 | 0.0833 | 0.2500 | 1.0000 |
| `dist_nyc_centroid_km` | Raw | 12.9800 | 7.0261 | 0.0155 | 7.5554 | 11.8870 | 17.1366 | 35.0179 |
| `dist_nyc_centroid_km` | `StandardScaler` | 0.0000 | 1.0000 | -1.8452 | -0.7721 | -0.1556 | 0.5916 | 3.1366 |
| `dist_nyc_centroid_km` | `MinMaxScaler` | 0.3704 | 0.2007 | 0.0000 | 0.2154 | 0.3392 | 0.4891 | 1.0000 |
| `dbh_borough_ratio` | Raw | 1.0000 | 0.6853 | 0.0710 | 0.4765 | 0.8519 | 1.3663 | 7.1473 |
| `dbh_borough_ratio` | `StandardScaler` | 0.0000 | 1.0000 | -1.3556 | -0.7639 | -0.2162 | 0.5345 | 8.9703 |
| `dbh_borough_ratio` | `MinMaxScaler` | 0.1313 | 0.0968 | 0.0000 | 0.0573 | 0.1104 | 0.1830 | 1.0000 |
| `dbh_species_ratio` | Raw | 1.0000 | 0.6093 | 0.0462 | 0.5646 | 0.9033 | 1.2846 | 11.2223 |
| `dbh_species_ratio` | `StandardScaler` | 0.0000 | 1.0000 | -1.5654 | -0.7146 | -0.1586 | 0.4670 | 16.7774 |
| `dbh_species_ratio` | `MinMaxScaler` | 0.0853 | 0.0545 | 0.0000 | 0.0464 | 0.0767 | 0.1108 | 1.0000 |

---

## 4. Engineered Domain Features, Text Preprocessing & Temporal Audit (Sections C–E)

### 4.1 Domain Features (Section C)
- **Diameter Bins (`tree_dbh_group`):** Saplings (`<=3"`, `3.59%` Dead, `28.93%` Excellent), Small (`4-10"`, `1.27%` Dead, `7.45%` Poor), Medium (`11-20"`, `9.40%` Poor, `1.34%` Dead), Large (`21-35"`, `7.95%` Poor, `0.36%` Dead), Veteran (`>35"`, `6.81%` Poor, `0.28%` Dead).
- **Infrastructure & Damage Counts:** `infra_issue_count` (all 22 binary flags), `vert_infra_count` (4 `vert_*`), `horz_infra_count` (4 `horz_*`), `wire_issue_count` (4 `wire_*`), `sidewalk_issue_count` (2 `sidw_*`), `has_any_infra_issue`, plus `trunk_dmg_is_missing` + `ohe_trunk_dmg_Cavity` + `ohe_trunk_dmg_Torn_Bark`.
- **Species & Genus Grouping (post `Unknown Dead` masking):** Extracted botanical genus from cleaned `spc_latin`; top 20 species cover `89.14%` of training trees and top 15 genera (out of `74`) cover `95.51%`. Added train-fitted `spc_latin_freq`, `spc_genus_freq`, `spc_is_cultivar`, and `dbh_species_ratio`.
- **Geographical & Borough-Relative Features:** Train-imputed `latitude`/`longitude` (borough median fallback), `is_valid_lat_lon`, `is_valid_state_plane`, Haversine distance to NYC train centroid (`dist_nyc_centroid_km`) and own-borough train centroid (`dist_borough_centroid_km`), train-fitted `zipcode_freq`, `nta_freq`, and non-linear `dbh_borough_ratio`.

### 4.2 Text Preprocessing (Section D)
Applied lowercase conversion, punctuation removal (`[^\w\s] -> " "`), whitespace normalization, tokenization, and English stop-word removal (`clean_text_tokens` / `normalize_text_series`) on `spc_common`, `spc_latin`, `trunk_dmg`, and `address` (via unique-value dictionary mapping for ~592k-row speed):
- Extracted `spc_latin_token_count`, `spc_common_token_count`, `spc_is_cultivar` (`>2` tokens), `address_token_count`, `address_has_number`, and grouped `ohe_address_street_type_*` (`avenue`, `boulevard`, `drive`, `parkway`, `place`, `road`, `other`). Raw `address` text is dropped after extraction.

### 4.3 Date and Time Feature Extraction (Section E)
- **Observed Temporal Fields:** Inspection of `cleaned_tree_census.csv` confirms **no observation dates, months, days, or hour timestamps exist** in the dataset — only survey year `cen_year` (`2005`: `381,943` rows; `2006`: `203,486` rows; `NaN`: `6,943` rows).
- **Extracted Features:** `cen_year_is_2006` and `cen_year_is_missing`. No synthetic timestamps were fabricated.

---

## 5. Feature Selection, Leakage Prevention & Train-Only Importance (Section F)

### 5.1 Leakage & Identifier Removal
- **Identifier / Raw Text Removal (7 columns dropped before modeling):** `OBJECTID`, `objectid_1`, `bin`, `bbl`, `address`, `Location 1`, and `flag_species_unknown_dead`.
- **`Unknown Dead` Leakage Control:** `4,612` rows in `cleaned_tree_census.csv` carry `spc_latin == 'Unknown Dead'` (`4,612 / 4,612 = 100.0%` `status == 'Dead'`). Both `spc_latin` and `spc_common` are masked `'Unknown Dead' -> 'UNKNOWN'` before any text or species encoding, and `flag_species_unknown_dead` is excluded from `X`.

### 5.2 Multicollinearity Audit (Train Split, `n = 100,000` sample for VIF)
- **23 redundant/reference columns removed** (`DEFAULT_REDUNDANT_DROP_COLS`): `x_sp`, `y_sp` (`r > 0.977` with `longitude`/`latitude`); `is_valid_zipcode` (`r = 0.9960` with `is_valid_lat_lon`); `ohe_trunk_dmg_Unknown`, `ohe_trunk_dmg_Trunk_Wound`, `trunk_dmg_token_count`, `has_known_trunk_dmg`; `general_inf_count`, `vert_other`, `horz_other`, `wire_other`, `inf_other`, `sidw_raise`; OHE reference categories `ohe_boroname_Queens`, `ohe_tree_loc_Front`, `ohe_pit_type_Sidewalk_Pit`, `ohe_address_street_type_street`; and collinear borough-constant aggregates (`boroname_freq`, `borough_mean_dbh`, `borough_mean_infra`, `borough_trunk_dmg_rate`, `dbh_borough_delta`, `borough_dbh_zscore`).
- **Post-Pruning VIF Result:** `0` infinite VIF columns; maximum finite VIF is `61.944` (`tree_dbh`), with `9` features having `VIF > 10` (`tree_dbh` `61.94`, `infra_issue_count` `56.75`, `dbh_borough_ratio` `53.46`, `wire_issue_count` `51.68`, `horz_infra_count` `16.48`, `ohe_boroname_Staten_Island` `15.99`, `spc_genus_grouped_idx` `14.49`, `sidewalk_issue_count` `12.53`, `spc_latin_grouped_idx` `12.49`). Only `3` pairs exceed `|r| >= 0.90` (`tree_dbh` vs `dbh_borough_ratio`: `0.9697`; `spc_latin_grouped_idx` vs `spc_genus_grouped_idx`: `0.9541`; `tree_dbh` vs `tree_dbh_group`: `0.9229`). Linear/logistic models in Agent 6 should apply L2/L1 regularization or drop one from those 3 pairs, whereas tree models (XGBoost/RandomForest) benefit from keeping both raw and relative features.

### 5.3 Top 15 Features by Train-Only Mutual Information & ExtraTrees Importance

| Rank | Feature | Mutual Info (Train `n=50k`) | ExtraTrees Importance (Train `n=50k`) | Combined Rank Score |
| :---: | :--- | ---: | ---: | ---: |
| 1 | `spc_latin_grouped_idx` | 0.039791 | 0.129532 | 0.9539 |
| 2 | `spc_genus_grouped_idx` | 0.038047 | 0.108587 | 0.9408 |
| 3 | `spc_genus_freq` | 0.040870 | 0.069619 | 0.9408 |
| 4 | `spc_latin_freq` | 0.041812 | 0.049414 | 0.9342 |
| 5 | `spc_latin_token_count` | 0.020500 | 0.155958 | 0.9211 |
| 6 | `longitude` | 0.048678 | 0.010360 | 0.9145 |
| 7 | `trunk_dmg_is_missing` | 0.024014 | 0.078432 | 0.9079 |
| 8 | `latitude` | 0.046719 | 0.009490 | 0.8947 |
| 9 | `dist_nyc_centroid_km` | 0.043707 | 0.009655 | 0.8882 |
| 10 | `spc_common_token_count` | 0.012305 | 0.069312 | 0.8750 |
| 11 | `cen_year_is_2006` | 0.007518 | 0.025168 | 0.8421 |
| 12 | `flag_tree_dbh_nonpositive` | 0.006438 | 0.027712 | 0.8355 |
| 13 | `dbh_species_ratio` | 0.046047 | 0.006710 | 0.8355 |
| 14 | `zipcode_freq` | 0.032134 | 0.008109 | 0.8355 |
| 15 | `ohe_trunk_dmg_Cavity` | 0.007273 | 0.020831 | 0.8289 |

---

## 6. Verification & Handoff to Agent 6 / Agent 8

- **Unit Tests:** `python -m pytest -v tests/test_feature_engineering.py` passed (`6/6` tests on synthetic data covering text preprocessing, `Unknown Dead` masking, zero-leakage split isolation, encodings/scalers, VIF/importance, and `joblib` round-trip).
- **Notebook Execution:** `notebooks/04_feature_engineering.ipynb` executed end-to-end (`5/5` code cells, `0` errors) with embedded comparison plots.
- **Downstream Usage:** Agent 6 (`@ml-engineer`) and Agent 8 (`@deployment-engineer`) can either read `data/processed/transformed_dataset.csv` directly (filtering on `split == "train"` / `split == "test"`, dropping `["status", "status_ord", "status_label_enc", "split"]`) or load `data/processed/feature_transformer.joblib` (`TreeFeaturePipeline.transform(df)`) for identical zero-leakage inference transformations.
