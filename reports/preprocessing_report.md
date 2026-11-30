# Data Cleaning & Preprocessing Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 2 — Data Cleaning & Preprocessing (`@preprocessor-2`)  
**Raw Input (Untouched):** `data/raw/table_NYC_STREET_TREE_CENSUS_2005.csv` (324.26 MB on disk)  
**Cleaned Output:** `data/processed/cleaned_tree_census.csv` (189.01 MB on disk)  
**Connector:** `ViyaConnector` (`src/data/viya_connector.py`, active backend: local `pandas` fallback)  
**Supporting Artifacts:**
- Pipeline Module: [`src/preprocessing/preprocessing_pipeline.py`](../src/preprocessing/preprocessing_pipeline.py)
- Executed Notebook: [`notebooks/02_data_preprocessing.ipynb`](../notebooks/02_data_preprocessing.ipynb)
- Unit Tests: [`tests/test_preprocessing_pipeline.py`](../tests/test_preprocessing_pipeline.py)
- Metrics JSON: [`reports/preprocessing_metrics.json`](preprocessing_metrics.json)

---

## 1. Executive Before / After Summary

| Metric | Before (Raw CSV) | After (Cleaned Dataset) | Notes |
| :--- | ---: | ---: | :--- |
| **Rows** | **592,372** | **592,372** | 0 exact duplicates; co-located parcel trees preserved |
| **Columns** | **54** | **62** | Dropped constant `state` (-1); added 9 explicit quality/leakage flags (+9) |
| **Pandas In-Memory Footprint** | **1,328.73 MB** raw / **230.48 MB** opt. | **162.07 MB** | 29.68% smaller than Agent 1's optimized frame; 87.80% below raw |
| **CSV File Size on Disk** | **324.26 MB** | **189.01 MB** | 41.71% disk reduction (padded strings & `.0` floats eliminated) |
| **SAS `.` Placeholders** | **227,474** cells across 4 cols | **0** | Converted to proper `NaN` (`pd.NA`) |
| **Target `status` Missingness** | **0** | **0** | Exact 4 classes preserved (`Good`, `Excellent`, `Poor`, `Dead`) |

---

## 2. Step-by-Step Transformations & Exact Counts

### 2.1 SAS `.` Placeholder Conversion (Executed First)
SAS-exported padded `'.'` strings were converted to proper `NaN` before any stripping or type casting:

| Column | Raw SAS `'.'` Count | Raw % | Post-Cleaning SAS `'.'` Count |
| :--- | ---: | ---: | ---: |
| `boro_ct` | 105,310 | 17.7777% | 0 |
| `bin` | 49,625 | 8.3773% | 0 |
| `bbl` | 49,625 | 8.3773% | 0 |
| `census tract` | 22,914 | 3.8682% | 0 |

### 2.2 BOM, Quote, Whitespace & String Normalization
- **`OBJECTID`:** Stripped embedded UTF-8 BOM (`\ufeff`) and stray double-quotes (`"`) on **296** rows, and stripped leading/trailing padding whitespace on **592,076** rows. Verified **592,372** unique IDs after normalization.
- **`address`:** Collapsed internal multi-spaces and normalized casing to uppercase across **71,384** affected rows, consolidating **149** whitespace/case-only variants (**335,628** raw unique -> **335,479** cleaned unique).
- **`spc_latin`:** Collapsed internal multi-space runs in **10,630** rows across 3 cultivar labels (`ACER PLATANOIDES CRIMSON KING`, `PRUNUS VIRGINIANA SHUBERT`, `PRUNUS SERRULATA KWANZAN`).
- **Padded Digit Codes:** Stripped leading padding whitespace across all valid non-dot rows in `boro_ct` (**487,062**), `census tract` (**569,458**), `bin` (**542,747**), and `bbl` (**542,747**).

### 2.3 Categorical Reconciliation & Constant Column Removal
- **`boroname` vs `borocode`:** Reconciled **99,701** rows where `boroname == '5'` (corresponding to `borocode == 5`) to `'Staten Island'`. Verified exact 1-to-1 mapping across all 5 boroughs (`Manhattan`, `Bronx`, `Brooklyn`, `Queens`, `Staten Island`).
- **`pit_type`:** Filled **3** missing values with explicit `'Unknown'` rather than assuming a pit structure.
- **`state`:** Dropped constant single-value column (`'New York'`, 0 variance across all 592,372 rows).

### 2.4 Non-Assumptive Handling of Missing `trunk_dmg`
- Rather than assuming missing `trunk_dmg` (`433,220` rows, `73.1331%`) means `"None"`, missing values were assigned to an explicit **`'Unknown'`** category and paired with a binary missingness indicator **`trunk_dmg_is_missing`** (`1` for `433,220` rows, `0` for `159,152` rows).
- Post-cleaning `trunk_dmg` distribution (**0** `NaN`s): `Unknown` (**433,220**), `Trunk Wound` (**89,061**), `Torn Bark` (**38,731**), `Cavity` (**31,360**).

### 2.5 Geographical Coordinate & Administrative Code Validation
All zero sentinels and out-of-NYC bounding-box values were replaced with `NaN` (`pd.NA`) and paired with explicit validity flags:

| Field(s) | Validation Rule | Invalid / Sentinel Rows Replaced | Validity Indicator Added |
| :--- | :--- | ---: | :--- |
| `latitude`, `longitude` | `lat` in `[40.47, 40.95]`, `lon` in `[-74.27, -73.68]` | **8,840** `(0.0, 0.0)` | `is_valid_lat_lon` (`583,532` valid / `8,840` invalid) |
| `Location 1` | Matches valid `lat`/`lon` (not `'(0, 0)'`) | **8,840** `'(0, 0)'` | Covered by `is_valid_lat_lon` |
| `x_sp`, `y_sp` | `x_sp` in `[910000, 1070000]`, `y_sp` in `[115000, 275000]` | **23,993** `(0, 0)` | `is_valid_state_plane` (`568,379` valid / `23,993` invalid) |
| `zipcode` | `[10001, 11697]` | **8,911** `0` | `is_valid_zipcode` (`583,461` valid / `8,911` invalid) |
| `cen_year` | `{2005, 2006}` | **6,943** `0` | — |
| `cb_num` | `> 0` | **24,027** `0` | — |
| `cncldist` | `> 0` | **24,027** `0` | — |
| `st_assem` | `> 0` | **24,028** `0` | — |
| `st_senate` | `> 0` | **24,032** `0` | — |

### 2.6 Duplicate Audit (Post-Normalization)
- **Exact Full-Row Duplicates After Normalization:** **0** rows (**0** deleted).
- **Near-Duplicates Excluding `OBJECTID` & `objectid_1`:** **35,658** rows (up by 99 from 35,559 raw due to `address`/`spc_latin` normalization). Preserved intact because these represent distinct co-located street trees sharing building/parcel coordinates.

---

## 3. Outlier Investigation (IQR & Z-Score) and `tree_dbh` Handling

### 3.1 `tree_dbh` Investigation
Raw `tree_dbh` ranged from **`-1.0`** to **`2,100.0`** inches (`mean = 12.8335`, `median = 11.0`, `std = 10.3165`):
- **Non-positive (`<= 0`):** **1,543** rows (**1** row `-1`, **1,542** rows `0`). Notably, **1,064 / 1,543 (68.96%)** have `status == 'Dead'` (`Good`: 228, `Excellent`: 202, `Poor`: 49). Because `<= 0` inches is physically impossible for a standing tree diameter, setting `<= 0` to `NaN` while adding **`flag_tree_dbh_nonpositive`** prevents impossible zero/negative diameters from distorting numeric distributions while retaining the strong missingness/dead signal.
- **Extreme upper tail (`> 60` in):** **1,100** rows (`0.1857%`), including **89** rows `> 100` in up to **`2,100.0`** in (`Good`: 560, `Excellent`: 403, `Poor`: 133, `Dead`: 4). Because `2,100` inches (175 ft diameter) is a clear data-entry/unit error, `tree_dbh` was non-destructively winsorized/capped at **`60.0`** inches (`flag_tree_dbh_capped == 1`), lowering `std` from `10.3165` to `8.9895` without deleting a single row.
- **Both IQR (`1.5 x IQR`) and Z-score (`|z| > 3`) indicators retained:** **`flag_tree_dbh_outlier_iqr`** (`9,407` raw IQR outliers outside `[-12.0, 36.0]`) and **`flag_tree_dbh_outlier_zscore`** (`3,622` raw `|z| > 3` outliers).

### 3.2 Before vs. After Numeric Outlier Table (IQR 1.5x & Z-Score `|z| > 3`)

| Column | Raw IQR Outliers | Raw IQR % | Clean IQR Outliers | Clean IQR % | Raw Z-Score Outliers | Raw Z % | Clean Z-Score Outliers | Clean Z % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree_dbh` | 9,407 | 1.5880% | 9,407 | 1.5922% | 3,622 | 0.6114% | 6,211 | 1.0512% |
| `cen_year` | 6,943 | 1.1721% | 0 | 0.0000% | 6,943 | 1.1721% | 0 | 0.0000% |
| `latitude` | 8,840 | 1.4923% | 0 | 0.0000% | 8,840 | 1.4923% | 0 | 0.0000% |
| `longitude` | 15,114 | 2.5514% | 6,443 | 1.1041% | 8,840 | 1.4923% | 0 | 0.0000% |
| `x_sp` | 27,037 | 4.5642% | 6,384 | 1.1232% | 23,993 | 4.0503% | 0 | 0.0000% |
| `y_sp` | 23,993 | 4.0503% | 0 | 0.0000% | 23,993 | 4.0503% | 0 | 0.0000% |
| `zipcode` | 8,911 | 1.5043% | 0 | 0.0000% | 8,911 | 1.5043% | 0 | 0.0000% |
| `cb_num` | 72,614 | 12.2582% | 48,587 | 8.5489% | 0 | 0.0000% | 0 | 0.0000% |
| `cncldist` | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% |
| `st_assem` | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% |
| `st_senate` | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% | 0 | 0.0000% |

*Note: Clean `tree_dbh` Z-score count rises from 3,622 to 6,211 only because capping the extreme `2,100` in typo reduced `std` from `10.3165` to `8.9895` (`mean = 12.8167`, `median = 11.0`, `min = 1.0`, `max = 60.0`). Remaining `longitude` (6,443), `x_sp` (6,384), and `cb_num` (48,587) IQR counts reflect true NYC geography (eastern Queens / western Staten Island tails and borough-encoded community board numbers).*

---

## 4. Data Types & Target / Leakage Verification

- **Data Type Corrections (62 columns in memory):**
  - `int8` (31 cols): all 22 `vert_*`, `horz_*`, `sidw_*`, `wire_*`, `inf_*` binary flags (`Yes`/`No` -> `1`/`0`) plus 9 binary quality/outlier/leakage flags (`trunk_dmg_is_missing`, `is_valid_lat_lon`, `is_valid_state_plane`, `is_valid_zipcode`, `flag_tree_dbh_nonpositive`, `flag_tree_dbh_outlier_iqr`, `flag_tree_dbh_outlier_zscore`, `flag_tree_dbh_capped`, `flag_species_unknown_dead`).
  - `Int8` (1 col): `borocode`.
  - `Int16` (7 cols): `cen_year`, `tree_dbh`, `zipcode`, `cb_num`, `cncldist`, `st_assem`, `st_senate`.
  - `Int32` (3 cols): `objectid_1`, `x_sp`, `y_sp`.
  - `Int64` (5 cols): `OBJECTID`, `bin`, `bbl`, `boro_ct`, `census tract` (nullable integer preserves exact IDs without `.0` float artifacts).
  - `float64` (2 cols): `latitude`, `longitude`.
  - `category` (11 cols): `tree_loc`, `pit_type`, `soil_lvl`, `status`, `spc_latin`, `spc_common`, `trunk_dmg`, `boroname`, `zip_city`, `nta`, `nta_name`.
  - `object` (2 cols): `address`, `Location 1`.
- **Target `status` Verification:** **0** missing values; exact classes `Good` (`393,464`), `Excellent` (`141,657`), `Poor` (`49,131`), `Dead` (`8,120`).
- **Target Leakage Preservation & Flagging (Handoff to Agents 3, 4, 5, 6):**
  - `spc_latin == 'Unknown Dead'` and `spc_common == 'Unknown Dead'` occur on **4,612** rows, **100.0%** of which have `status == 'Dead'`.
  - Values are **preserved** in `cleaned_tree_census.csv` for Agent 4's statistical audit and flagged explicitly via **`flag_species_unknown_dead`** (`1` for those 4,612 rows). **Agent 3 & Agent 5 must remap `'Unknown Dead'` -> `'UNKNOWN'` (or exclude `flag_species_unknown_dead`) and drop `flag_species_unknown_dead`, `OBJECTID`, `objectid_1`, `bin`, `bbl`, `address`, and `Location 1` before training predictive models.**
