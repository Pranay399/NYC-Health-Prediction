# Data Understanding & Data Quality Audit Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 1 — Data Understanding & Data Quality (`@data-auditor`)  
**Dataset:** `data/raw/table_NYC_STREET_TREE_CENSUS_2005.csv` (324.26 MB on disk, read-only)  
**Connector:** `ViyaConnector` (`src/data/viya_connector.py`, active backend: local `pandas` fallback)  
**Supporting Artifacts:**
- Module: [`src/data/data_understanding.py`](../src/data/data_understanding.py)
- Unit Tests: [`tests/test_data_understanding.py`](../tests/test_data_understanding.py)
- Executed Notebook: [`notebooks/01_data_understanding.ipynb`](../notebooks/01_data_understanding.ipynb)
- Column Data Dictionary: [`reports/data_dictionary.csv`](data_dictionary.csv)
- Column Quality Report: [`reports/data_quality_report.csv`](data_quality_report.csv)

---

## 1. Dataset Structure & Memory Optimization

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Exact Row Count** | **592,372** | Verified on full CSV load |
| **Exact Column Count** | **54** | 53 features/identifiers + 1 target (`status`) |
| **Raw Pandas Memory Footprint** | **1,328.73 MB** | Standard `pd.read_csv(..., low_memory=False)` |
| **Optimized Memory Footprint** | **230.48 MB** | `optimize_memory_dtypes()` (`241,676,167` bytes) |
| **Memory Reduction** | **82.65%** | Critical for ~2–3 GB free local RAM constraint |

**Optimized Dtype Breakdown (54 columns):**
- `category`: 36 columns (low-cardinality categoricals, 22 binary `Yes`/`No` flags, `census tract`, `boro_ct`, etc.)
- `object`: 5 columns (`OBJECTID`, `address`, `bin`, `bbl`, `Location 1`)
- `int16`: 4 columns (`cen_year`, `tree_dbh`, `zipcode`, `cb_num`)
- `int8`: 4 columns (`borocode`, `cncldist`, `st_assem`, `st_senate`)
- `int32`: 3 columns (`x_sp`, `y_sp`, `objectid_1`)
- `float64`: 2 columns (`latitude`, `longitude` — kept in `float64` to preserve sub-meter GPS precision)

---

## 2. Semantic Column Classification (54 Columns)

| Semantic Category | Count | Columns |
| :--- | :---: | :--- |
| **Binary (`Yes`/`No`)** | **22** | `vert_other`, `vert_pgrd`, `vert_tgrd`, `vert_wall`, `horz_blck`, `horz_grate`, `horz_plant`, `horz_other`, `sidw_crack`, `sidw_raise`, `wire_htap`, `wire_prime`, `wire_2nd`, `wire_other`, `inf_canopy`, `inf_guard`, `inf_wires`, `inf_paving`, `inf_outlet`, `inf_shoes`, `inf_lights`, `inf_other` |
| **Geographical** | **18** | `zipcode`, `zip_city`, `cb_num`, `borocode`, `boroname`, `cncldist`, `st_assem`, `st_senate`, `nta`, `nta_name`, `boro_ct`, `state`, `latitude`, `longitude`, `x_sp`, `y_sp`, `census tract`, `Location 1` |
| **Categorical** | **7** | `tree_loc` (9), `pit_type` (3), `soil_lvl` (3), `status` (4, **target**), `spc_latin` (169), `spc_common` (169), `trunk_dmg` (3 non-null) |
| **Identifier / Potential Leakage** | **4** | `OBJECTID`, `objectid_1`, `bin`, `bbl` |
| **Numerical** | **2** | `cen_year`, `tree_dbh` |
| **Text** | **1** | `address` |

---

## 3. Target Variable (`status`) Distribution

- **Missing / Invalid Labels:** **0** missing (`0.0%`), **0** unexpected labels.
- **Class Imbalance:** Strongly imbalanced toward `Good` (`66.42%`) and `Excellent` (`23.91%`), with minority classes `Poor` (`8.29%`) and `Dead` (`1.37%`).

| `status` Class | Count | Percentage (%) |
| :--- | ---: | ---: |
| `Good` | 393,464 | 66.4218% |
| `Excellent` | 141,657 | 23.9135% |
| `Poor` | 49,131 | 8.2939% |
| `Dead` | 8,120 | 1.3708% |
| **Total** | **592,372** | **100.0000%** |

---

## 4. Data Quality Findings

### 4.1 Explicit & Disguised Missing Values

1. **Explicit `NaN` Missingness (4 columns):**
   - `trunk_dmg`: **433,220** missing (**73.1331%**). Non-null values are `Trunk Wound` (89,061), `Torn Bark` (38,731), and `Cavity` (31,360). Because all binary damage/infrastructure flags have 0 nulls, `NaN` in `trunk_dmg` likely represents "No trunk damage recorded / None" rather than true random missingness.
   - `nta` and `nta_name`: **24,027** missing each (**4.0561%**).
   - `zip_city`: **8,911** missing (**1.5043%**).
   - `pit_type`: **3** missing (**0.0005%**).
2. **Disguised SAS Missing-Value Placeholders (`'.'` padded with spaces, 4 columns):**
   - `boro_ct`: **105,310** rows (`17.7777%`) contain `'           .'`
   - `bin`: **49,625** rows (`8.3773%`) contain `'           .'`
   - `bbl`: **49,625** rows (`8.3773%`) contain `'           .'`
   - `census tract`: **22,914** rows (`3.8682%`) contain `'           .'`

### 4.2 Formatting, Whitespace, BOM & Categorical Inconsistencies

- **UTF-8 BOM & Quote Artifacts in `OBJECTID`:** **296** rows contain embedded UTF-8 BOM + quotes (e.g., `\ufeff"      641451"`), and **592,076** rows have leading whitespace. After stripping BOM/quotes/whitespace, `OBJECTID` still has **592,372** unique values.
- **Leading Whitespace on String-Numeric Codes:** **592,372** rows (100%) in `boro_ct`, `census tract`, `bin`, and `bbl` contain leading padding spaces.
- **`boroname` Numeric Label Bug:** **99,701** rows have `boroname == '5'` (matching `borocode == 5`) instead of `'Staten Island'`. All other boroughs (`Queens`: 240,008; `Brooklyn`: 142,852; `Bronx`: 59,925; `Manhattan`: 49,886) are named properly.
- **`address` Casing Variants:** **118** case-only variants (`335,628` raw unique vs `335,510` lowercased-stripped unique).
- **Constant Column:** `state` has only 1 unique value (`'New York'`).
- **Binary Columns (`22` columns):** All 22 `vert_*`, `horz_*`, `sidw_*`, `wire_*`, and `inf_*` columns have 0 missing values and strictly `{'Yes', 'No'}` values.

### 4.3 Invalid Values, Sentinel Zeros & Spatial Out-of-Bounds

- **`cen_year` Sentinel `0`:** `2005` (**381,943**), `2006` (**203,486**), `0` (**6,943**, `1.1721%`). `0` is an invalid sentinel census year.
- **`tree_dbh` (Diameter at Breast Height, inches):**
  - `min = -1.0` (**1** negative row)
  - `tree_dbh == 0`: **1,542** rows (`tree_dbh <= 0`: **1,543** rows)
  - `tree_dbh > 60`: **1,100** rows; `tree_dbh > 100`: **89** rows; `max = 2,100` inches (physically impossible street tree diameter; clear measurement/data-entry error).
  - Median = `11.0`, Mean = `12.8335`.
- **Zero / Out-of-Bounds Coordinates:**
  - `latitude` & `longitude`: **8,840** rows (`1.4923%`) have `(0.0, 0.0)` coordinates (and matching `Location 1 == '(0, 0)'` for all **8,840** rows). All non-zero rows lie cleanly inside NYC bounds (`lat` `[40.496898, 40.912572]`, `lon` `[-74.254886, -73.700719]`).
  - `x_sp` & `y_sp`: **23,993** rows (`4.0503%`) have `0` coordinates. Non-zero rows fall within `[913371, 1067185]` and `[120405, 271768]`.
- **Zero Administrative / Postal Codes:**
  - `zipcode == 0`: **8,911** rows (exact match to the `8,911` missing `zip_city` rows; all non-zero zipcodes fall within `[10001, 11697]`).
  - `cb_num == 0`: **24,027** rows; `cncldist == 0`: **24,027** rows; `st_assem == 0`: **24,028** rows; `st_senate == 0`: **24,032** rows (aligned with the `24,027` missing `nta`/`nta_name` geocoding cluster).

### 4.4 Duplicates & Near-Duplicates

- **Exact Full-Row Duplicates:** **0** rows.
- **Unique ID Integrity:** Both `OBJECTID` (raw and cleaned) and `objectid_1` (`0..592,371`) have **592,372** unique values (100% unique).
- **Near-Duplicates Excluding IDs (`OBJECTID`, `objectid_1`):** **35,559** redundant rows (`62,415` rows participating in multi-row groups). Inspection confirms these are **co-located trees sharing the same building address and parcel centroid coordinates** (e.g., identical species, DBH, and status along the same blockface such as `25 BROADWAY` or `800 RIVERSIDE DRIVE`) with distinct `OBJECTID`s. **Do not blindly drop these rows.**

### 4.5 Potential Outliers (IQR 1.5x & Z-Score `|z| > 3`)

| Column | IQR Outliers | IQR % | Z-Score Outliers | Z-Score % | Driver |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `tree_dbh` | 9,407 | 1.5880% | 3,622 | 0.6114% | Extreme right tail up to `2100` in + 1 negative |
| `cen_year` | 6,943 | 1.1721% | 6,943 | 1.1721% | Sentinel `0` rows |
| `latitude` | 8,840 | 1.4923% | 8,840 | 1.4923% | Sentinel `0.0` rows |
| `longitude` | 15,114 | 2.5514% | 8,840 | 1.4923% | Sentinel `0.0` + far Staten Island/Queens tail |
| `x_sp` | 27,037 | 4.5642% | 23,993 | 4.0503% | Sentinel `0` rows + outer borough range |
| `y_sp` | 23,993 | 4.0503% | 23,993 | 4.0503% | Sentinel `0` rows |
| `zipcode` | 8,911 | 1.5043% | 8,911 | 1.5043% | Sentinel `0` rows |
| `cb_num` | 72,614 | 12.2582% | 0 | 0.0000% | Skewed discrete borough-community code (`101..595` + `0`) |
| `borocode` | 49,886 | 8.4214% | 0 | 0.0000% | Categorical code (`1` = Manhattan flagged by IQR) |

### 4.6 Identifier Columns & Critical Target Leakage Findings

1. **Identifier Columns to Drop Before Modeling:** `OBJECTID`, `objectid_1`, `bin`, `bbl` (plus redundant coordinate string `Location 1` and high-cardinality raw `address` unless used for spatial grouping).
2. **CRITICAL TARGET LEAKAGE IN `spc_latin` & `spc_common`:**
   - **4,612** rows have `spc_latin == 'Unknown Dead'` and `spc_common == 'Unknown Dead'`.
   - **100.0% (`4,612 / 4,612`)** of those rows have `status == 'Dead'`, accounting for **56.80%** of all `8,120` `Dead` trees in the dataset!
   - Because surveyors recorded `'Unknown Dead'` *because* the tree was already dead, leaving `'Unknown Dead'` as a distinct species level leaks the target label at training time (artificially inflating `Dead` recall/F1) and fails on pre-death or live-tree inspection inputs.

---

## 5. Actionable Handoff Notes for Agent 2 (Data Preprocessing)

1. **Memory-Efficient Loading:** Load via `ViyaConnector` and apply `optimize_memory_dtypes()` (or explicit dtype map keeping `latitude`/`longitude` as `float64`) to stay around ~230 MB instead of 1.33 GB.
2. **Convert Disguised Missing Values & Strip Artifacts:**
   - Strip whitespace and `\ufeff"` BOM/quote artifacts on `OBJECTID` (if retained only as row key outside features).
   - Strip whitespace and replace `'.'` with `NaN` in `boro_ct`, `census tract`, `bin`, and `bbl`.
   - Replace sentinel zeros (`0` / `0.0`) with `NaN` in `cen_year`, `latitude`, `longitude`, `x_sp`, `y_sp`, `zipcode`, `cb_num`, `cncldist`, `st_assem`, `st_senate`, and `'(0, 0)'` in `Location 1`.
3. **Standardize Categoricals & Drop Constants:**
   - Map `boroname == '5'` -> `'Staten Island'`.
   - Drop constant `state` (`'New York'`).
   - Recode `trunk_dmg` `NaN` -> `'None'` (and/or add a `has_trunk_damage` binary indicator), since `NaN` denotes absence of reported trunk damage rather than MCAR missingness.
   - Impute the 3 missing `pit_type` rows (mode or `'Unknown'`), and handle missing `nta`/`nta_name`/`zip_city` cleanly (or rely on valid `borocode` + cleaned coordinates).
4. **Clean `tree_dbh` Outliers & Invalid Values:**
   - Treat `tree_dbh < 0` (1 row) and `tree_dbh == 0` (1,542 rows) as invalid/missing (`NaN`) + add missingness indicator, and cap or flag extreme `tree_dbh > 60` (1,100 rows, up to `2,100` in) depending on tree-based vs linear model sensitivity.
5. **Prevent Target Leakage (`Unknown Dead`):**
   - Explicitly remap `spc_latin == 'Unknown Dead'` / `spc_common == 'Unknown Dead'` -> `'UNKNOWN'` (or exclude `'Unknown Dead'` in a sensitivity branch / document clearly with Agent 5 & Agent 6) so models do not memorize a post-outcome label.
6. **Preserve Multi-Tree Parcel Rows:**
   - Do **not** deduplicate on non-ID columns (`35,559` co-located street trees share address/parcel coordinates with unique `OBJECTID`s).
7. **Target Encoding & Stratification:**
   - Stratified train/validation/test split on `status` is mandatory due to `1.37%` `Dead` class prevalence.
