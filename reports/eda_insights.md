# Exploratory Data Analysis (EDA) Insights Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 3 — Exploratory Data Analysis (`@eda-analyst`)  
**Dataset Analyzed (Read-Only):** [`data/processed/cleaned_tree_census.csv`](../data/processed/cleaned_tree_census.csv) (`592,372` rows × `62` columns)  
**Supporting Artifacts:**
- EDA Module: [`src/data/eda_analysis.py`](../src/data/eda_analysis.py)
- Executed Notebook: [`notebooks/03_eda.ipynb`](../notebooks/03_eda.ipynb) (`6/6` code cells executed cleanly, `0` errors)
- Unit Tests: [`tests/test_eda_analysis.py`](../tests/test_eda_analysis.py)
- Visualizations (`12` PNG charts): [`reports/eda_visualizations/`](eda_visualizations/)

---

## Executive Summary — Business Questions Answered

### 1. Which borough has the highest proportion of unhealthy (`Poor` + `Dead`, and separately `Poor` and `Dead`) trees?
- **Bronx** has the highest proportion across **all three** unhealthy metrics:
  - **Highest Unhealthy (`Poor` + `Dead`) rate:** **Bronx** at **`12.0167%`** (`7,201` of `59,925` trees), followed by Manhattan (**`11.2537%`**, `5,614 / 49,886`), Queens (**`10.5738%`**, `25,378 / 240,008`), Brooklyn (**`9.0954%`**, `12,993 / 142,852`), and Staten Island (**`6.0832%`**, `6,065 / 99,701`).
  - **Highest `Poor` rate:** **Bronx** at **`10.0709%`** (`6,035` trees), narrowly ahead of Manhattan (**`9.9246%`**, `4,951`), Queens (**`9.1218%`**, `21,893`), Brooklyn (**`8.0244%`**, `11,463`), and Staten Island (**`4.8034%`**, `4,789`).
  - **Highest `Dead` rate:** **Bronx** at **`1.9458%`** (`1,166` trees), followed by Queens (**`1.4520%`**, `3,485`), Manhattan (**`1.3290%`**, `663`), Staten Island (**`1.2798%`**, `1,276`), and Brooklyn (**`1.0710%`**, `1,530`).
- **Volume note:** Because Queens contains `40.5164%` (`240,008`) of NYC's street trees, Queens carries the largest absolute count of `Poor` (`21,893`) and `Dead` (`3,485`) trees (`25,378` unhealthy total).

### 2. Which tree species are most frequently classified as `Poor` (both count and rate, with minimum count threshold noted)?
- **By `Poor` tree count (absolute volume):**
  1. **`MAPLE, NORWAY` (`ACER PLATANOIDES`)**: **`13,154`** `Poor` trees (out of `74,721` total; `17.6042%` `Poor` rate) — accounting for `26.7733%` of all `49,131` `Poor` trees citywide.
  2. **`LONDON PLANETREE` (`PLATANUS ACERIFOLIA`)**: **`6,850`** `Poor` trees (out of `89,529` total; `7.6512%` `Poor` rate).
  3. **`HONEYLOCUST` (`GLEDITSIA TRIACANTHOS`)**: **`3,214`** `Poor` trees (`6.1581%` `Poor` rate).
  4. **`PEAR, CALLERY` (`PYRUS CALLERYANA`)**: **`2,719`** `Poor` trees (`4.2756%` `Poor` rate).
  5. **`OAK, PIN` (`QUERCUS PALUSTRIS`)**: **`2,539`** `Poor` trees (`5.7843%` `Poor` rate).
- **By `Poor` rate with primary minimum count threshold `n >= 500` trees (to filter small-sample volatility):**
  1. **`MAPLE, NORWAY` (`ACER PLATANOIDES`)**: **`17.6042%`** (`13,154 / 74,721`)
  2. **`HORSECHESTNUT` (`AESCULUS HIPPOCASTANUM`)**: **`16.1227%`** (`163 / 1,011`)
  3. **`REDBUD, EASTERN` (`CERCIS CANADENSIS`)**: **`14.3084%`** (`90 / 629`)
  4. **`KATSURA TREE` (`CERCIDIPHYLLUM JAPONICUM`)**: **`13.9330%`** (`79 / 567`)
  5. **`MAPLE, SUGAR` (`ACER SACCHARUM`)**: **`13.7338%`** (`615 / 4,478`)
  6. **`MAPLE, SYCAMORE` (`ACER PSEUDOPLATANUS`)**: **`13.1777%`** (`542 / 4,113`)
- **By `Poor` rate with relaxed threshold `n >= 100` trees:**
  - `CATALPA` (`CATALPA`): **`22.3881%`** (`75 / 335`), `CHERRY, BLACK` (`PRUNUS SEROTINA`): **`22.0430%`** (`41 / 186`), and `HEMLOCK, EASTERN` (`TSUGA CANADENSIS`): **`19.7183%`** (`42 / 213`) exceed Norway Maple's rate on smaller populations (`n < 350`).
- **Target-leakage audit note:** `Unknown Dead` (`4,612` rows, `0.7786%` of census) is `100.0000%` `Dead` (`0` `Poor` trees), while `UNKNOWN` (`18,362` rows) has `1,899` `Poor` (`10.3420%`) and `856` `Dead` (`4.6618%`). Downstream modeling must remap `Unknown Dead` -> `UNKNOWN` and drop `flag_species_unknown_dead` to prevent leakage.

### 3. Does tree diameter (`tree_dbh`) have a relationship with tree health?
- **Yes — a strong, non-linear relationship (weak linear correlation `r = +0.0024` with `is_poor` and `r = -0.0197` with `is_unhealthy`, masking clear distributional & bin-level differences):**
  - **Dead trees are substantially smaller:** Valid `tree_dbh` for `Dead` trees averages **`7.9701` in** (median `6.0` in, Q1–Q3 `3.0–11.0` in), compared to `Excellent` (**`12.1893` in**, median `10.0`), `Good` (**`13.1204` in**, median `11.0`), and `Poor` (**`12.8880` in**, median `11.0`).
  - **Non-positive diameter (`<= 0` in -> `NaN`, `flag_tree_dbh_nonpositive == 1`, `n = 1,543`):** **`68.9566%`** (`1,064`) are `Dead` and **`72.1322%`** (`1,113`) are Unhealthy.
  - **Across valid diameter bins (`1–60` in):**
    - **Saplings (`1–4` in, `n = 100,489`):** Highest `Dead` rate (**`2.9605%`**) and highest Unhealthy rate (**`11.3575%`**) among valid bins (`8.3969%` `Poor`), reflecting establishment mortality.
    - **Young (`5–10` in, `n = 193,066`):** `7.4120%` `Poor`, `1.1452%` `Dead` (`8.5572%` Unhealthy).
    - **Mature (`11–20` in, `n = 188,390`):** Highest **`Poor`** rate (**`9.4533%`**, `17,809` trees), `0.7893%` `Dead` (`10.2426%` Unhealthy).
    - **Large (`21–35` in, `n = 97,077`):** `7.9535%` `Poor`, `0.3605%` `Dead` (`8.3140%` Unhealthy).
    - **Veteran (`36–60` in, `n = 11,807`):** Lowest `Poor` rate (**`6.8095%`**), lowest `Dead` rate (**`0.2795%`**), and highest Healthy rate (**`92.9110%`**) — reflecting survivorship bias of resilient mature specimens.

### 4. Which infrastructure-related conditions are associated with `Poor` tree health?
- Across all `22` binary infrastructure flags (`vert_*`, `horz_*`, `sidw_*`, `wire_*`, `inf_*`), **`inf_*` conflict indicators, `horz_grate`, and `sidw_crack`** show the strongest positive associations with `Poor` health (comparing Present=`1` vs Absent=`0`):
  1. **`inf_guard`** (tree guard interference, `n = 3,872`): **`13.7913%`** vs `8.2578%` (**`+5.5335` pp**, RR = `1.6701x`; Unhealthy = `15.5217%`)
  2. **`inf_canopy`** (canopy interference, `n = 7,304`): **`12.3768%`** vs `8.2430%` (**`+4.1338` pp**, RR = `1.5015x`; Unhealthy = `13.7048%`)
  3. **`horz_grate`** (metal grate, `n = 7,208`): **`12.2225%`** vs `8.2456%` (**`+3.9770` pp**, RR = `1.4823x`; Unhealthy = `14.2064%`)
  4. **`inf_shoes`** (`n = 416`): **`12.0192%`** vs `8.2913%` (**`+3.7279` pp**, RR = `1.4496x`)
  5. **`inf_outlet`** (`n = 1,827`): **`11.0564%`** vs `8.2854%` (**`+2.7710` pp**, RR = `1.3344x`)
  6. **`inf_wires`** (`n = 13,768`): **`10.6915%`** vs `8.2369%` (**`+2.4546` pp**, RR = `1.2980x`)
  7. **`inf_paving`** (`n = 42,840`, largest `inf_*` volume): **`10.6723%`** vs `8.1085%` (**`+2.5637` pp**, RR = `1.3162x`, `4,572` `Poor` trees)
  8. **`inf_lights`** (`n = 2,528`): **`10.4826%`** vs `8.2846%` (**`+2.1980` pp**, RR = `1.2653x`)
  9. **`inf_other`** (`n = 28,744`): **`10.4335%`** vs `8.1848%` (**`+2.2487` pp**, RR = `1.2747x`)
  10. **`sidw_crack`** (cracked sidewalk, `n = 108,206`): **`9.1233%`** vs `8.1086%` (**`+1.0148` pp**, RR = `1.1251x`, `9,872` `Poor` trees)
- By contrast, **`horz_plant`** (`7.2362%` vs `8.3903%`, `-1.1541` pp), **`vert_pgrd`** (`7.8740%` vs `8.3253%`, `-0.4513` pp), and **`sidw_raise`** (`8.0334%` vs `8.3457%`, `-0.3123` pp) exhibit slightly lower `Poor` rates when present.

### 5. What percentage of trees are `Excellent`, `Good`, `Poor`, and `Dead`?
Out of **`592,372`** total street trees (`0` missing target labels):
- **`Good`**: **`66.4218%`** (`393,464` trees)
- **`Excellent`**: **`23.9135%`** (`141,657` trees)
- **`Poor`**: **`8.2939%`** (`49,131` trees)
- **`Dead`**: **`1.3708%`** (`8,120` trees)
- *(Aggregate: **`90.3353%`** Healthy [`535,121`] vs **`9.6647%`** Unhealthy [`57,251`].)*

### 6. Which tree species are most common?
Among **`169`** unique `spc_common` / `spc_latin` labels:
1. **`LONDON PLANETREE` (`PLATANUS ACERIFOLIA`)**: **`89,529`** trees (**`15.1136%`**)
2. **`MAPLE, NORWAY` (`ACER PLATANOIDES`)**: **`74,721`** trees (**`12.6139%`**)
3. **`PEAR, CALLERY` (`PYRUS CALLERYANA`)**: **`63,593`** trees (**`10.7353%`**)
4. **`HONEYLOCUST` (`GLEDITSIA TRIACANTHOS`)**: **`52,191`** trees (**`8.8105%`**)
5. **`OAK, PIN` (`QUERCUS PALUSTRIS`)**: **`43,895`** trees (**`7.4100%`**)
6. **`LINDEN, LITTLE LEAF` (`TILIA CORDATA`)**: **`27,664`** trees (**`4.6700%`**)
7. **`ASH, GREEN` (`FRAXINUS PENNSYLVANICA`)**: **`20,624`** trees (**`3.4816%`**)
8. **`MAPLE, RED` (`ACER RUBRUM`)**: **`20,254`** trees (**`3.4191%`**)
9. **`MAPLE, SILVER` (`ACER SACCHARINUM`)**: **`18,666`** trees (**`3.1511%`**)
10. **`UNKNOWN` (`UNKNOWN`)**: **`18,362`** trees (**`3.0997%`**)
*(The top 5 identified species account for `54.6833%` of NYC's street tree canopy.)*

---

## A. Univariate Analysis

### A.1 Numerical Features Summary
Visualized in [`01_univariate_status_and_dbh.png`](eda_visualizations/01_univariate_status_and_dbh.png) and [`02_univariate_numerical_distributions.png`](eda_visualizations/02_univariate_numerical_distributions.png).

| Feature | Valid Count | Missing | Mean | Median | Mode | Min | Max | Variance | Std Dev | Q1 | Q3 | IQR | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree_dbh` | 590,829 | 1,543 | 12.8167 | 11.0000 | 3.0000 | 1.0000 | 60.0000 | 80.8115 | 8.9895 | 6.0000 | 18.0000 | 12.0000 | +1.2712 |
| `latitude` | 583,532 | 8,840 | 40.6964 | 40.6985 | 40.6937 | 40.4969 | 40.9126 | 0.0081 | 0.0901 | 40.6269 | 40.7568 | 0.1299 | +0.0726 |
| `longitude` | 583,532 | 8,840 | -73.9248 | -73.9109 | -73.9833 | -74.2549 | -73.7007 | 0.0166 | 0.1289 | -73.9845 | -73.8260 | 0.1585 | -0.5915 |
| `x_sp` | 568,379 | 23,993 | 1,005,137.00 | 1,008,920.00 | 1,032,648.00 | 913,371.00 | 1,067,185.00 | 1,272,377,000.00 | 35,670.39 | 988,619.00 | 1,032,420.00 | 43,801.00 | -0.5912 |
| `y_sp` | 568,379 | 23,993 | 192,954.00 | 193,730.00 | 208,809.00 | 120,405.00 | 271,768.00 | 1,066,774,000.00 | 32,661.51 | 167,770.00 | 214,817.50 | 47,047.50 | +0.0730 |
| `cen_year` | 585,429 | 6,943 | 2005.3476 | 2005.0000 | 2005.0000 | 2005.0000 | 2006.0000 | 0.2268 | 0.4762 | 2005.0000 | 2006.0000 | 1.0000 | +0.6401 |
| `zipcode` | 583,461 | 8,911 | 10,950.95 | 11,218.00 | 10,312.00 | 10,001.00 | 11,697.00 | 260,668.60 | 510.56 | 10,314.00 | 11,368.00 | 1,054.00 | -0.6139 |

- **Key univariate findings:** `tree_dbh` is strongly right-skewed (`skew = +1.2712`, `mode = 3.0"`, `median = 11.0"`, `mean = 12.8167"`), reflecting heavy recent sapling plantings alongside mature street canopy. Survey year `cen_year` is `64.4769%` `2005` (`381,943`), `34.3510%` `2006` (`203,486`), and `1.1721%` missing (`6,943`).

### A.2 Categorical Feature Distributions
Visualized in [`03_univariate_categorical_counts.png`](eda_visualizations/03_univariate_categorical_counts.png):
- **`boroname`:** Queens `240,008` (`40.5164%`), Brooklyn `142,852` (`24.1153%`), Staten Island `99,701` (`16.8308%`), Bronx `59,925` (`10.1161%`), Manhattan `49,886` (`8.4214%`).
- **`tree_loc`:** `Front` `406,007` (`68.5392%`), `Side` `89,166` (`15.0524%`), `Across` `40,298` (`6.8028%`), `Median` `16,973` (`2.8653%`), `Adjacent` `15,005` (`2.5330%`), `Rear` `8,372` (`1.4133%`), `Side/Across` `7,695` (`1.2990%`), `Assigned` `7,055` (`1.1910%`), `Side/Median` `1,801` (`0.3040%`).
- **`pit_type`:** `Sidewalk Pit` `293,630` (`49.5685%`), `Lawn` `234,482` (`39.5836%`), `Continuous Pit` `64,257` (`10.8474%`), `Unknown` `3` (`0.0005%`).
- **`soil_lvl`:** `Level` `476,678` (`80.4694%`), `Above` `68,294` (`11.5289%`), `Below` `47,400` (`8.0017%`).
- **`trunk_dmg`:** `Unknown` `433,220` (`73.1331%`), `Trunk Wound` `89,061` (`15.0346%`), `Torn Bark` `38,731` (`6.5383%`), `Cavity` `31,360` (`5.2940%`).

---

## B. Bivariate Analysis

### B.1 `tree_dbh` vs `status` ([`04_bivariate_dbh_vs_status.png`](eda_visualizations/04_bivariate_dbh_vs_status.png))
| Status | Total Trees | Valid DBH | Missing DBH (`<=0`) | Mean DBH | Median DBH | Std DBH | Q1 | Q3 | IQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Excellent` | 141,657 | 141,455 | 202 (0.1426%) | 12.1893 | 10.0 | 9.2800 | 5.0 | 17.0 | 12.0 |
| `Good` | 393,464 | 393,236 | 228 (0.0579%) | 13.1204 | 11.0 | 8.9165 | 6.0 | 18.0 | 12.0 |
| `Poor` | 49,131 | 49,082 | 49 (0.0997%) | 12.8880 | 11.0 | 8.6992 | 6.0 | 18.0 | 12.0 |
| `Dead` | 8,120 | 7,056 | 1,064 (13.1034%) | 7.9701 | 6.0 | 6.8188 | 3.0 | 11.0 | 8.0 |

### B.2 `boroname` vs `status` ([`06_bivariate_borough_vs_status.png`](eda_visualizations/06_bivariate_borough_vs_status.png))
| Borough | Total | Excellent (%) | Good (%) | Poor (%) | Dead (%) | Unhealthy (`Poor+Dead`) (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bronx` | 59,925 | 11,078 (18.4864%) | 41,646 (69.4969%) | **6,035 (10.0709%)** | **1,166 (1.9458%)** | **7,201 (12.0167%)** |
| `Manhattan` | 49,886 | 15,889 (31.8506%) | 28,383 (56.8957%) | 4,951 (9.9246%) | 663 (1.3290%) | 5,614 (11.2537%) |
| `Queens` | 240,008 | 59,016 (24.5892%) | 155,614 (64.8370%) | 21,893 (9.1218%) | 3,485 (1.4520%) | 25,378 (10.5738%) |
| `Brooklyn` | 142,852 | 33,799 (23.6602%) | 96,060 (67.2444%) | 11,463 (8.0244%) | 1,530 (1.0710%) | 12,993 (9.0954%) |
| `Staten Island` | 99,701 | 21,875 (21.9406%) | 71,761 (71.9762%) | 4,789 (4.8034%) | 1,276 (1.2798%) | 6,065 (6.0832%) |

### B.3 Species (`spc_common`) vs `status` ([`05_bivariate_species_vs_status.png`](eda_visualizations/05_bivariate_species_vs_status.png))
- Among major urban species (`n >= 500`), **`MAPLE, NORWAY`** stands out as both the **#2 most planted** species (`74,721` trees) and the **#1 worst in both `Poor` count (`13,154`) and `Poor` rate (`17.6042%`)**, alongside elevated `Poor` rates in `HORSECHESTNUT` (`16.1227%`), `REDBUD, EASTERN` (`14.3084%`), `KATSURA TREE` (`13.9330%`), `MAPLE, SUGAR` (`13.7338%`), `MAPLE, SYCAMORE` (`13.1777%`), and `MAPLE, RED` (`10.5954%`).
- Conversely, top-planted **`PEAR, CALLERY`** (`4.2756%` `Poor`), **`ZELKOVA, JAPANESE`** (`4.2872%` `Poor`), **`SWEETGUM`** (`3.8998%` `Poor`), **`OAK, PIN`** (`5.7843%` `Poor`), and **`HONEYLOCUST`** (`6.1581%` `Poor`) demonstrate substantially stronger urban street-tree resilience.

### B.4 Infrastructure Indicators vs `status` ([`07_bivariate_infrastructure_vs_status.png`](eda_visualizations/07_bivariate_infrastructure_vs_status.png))
Top infrastructure indicators ordered by percentage-point lift in `Poor` rate (`Flag=1` minus `Flag=0`):

| Indicator | Group | Present Count | Prevalence (%) | Poor Rate (1) | Poor Rate (0) | Diff (pp) | Relative Risk | Unhealthy Rate (1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `inf_guard` | `inf` | 3,872 | 0.6536% | 13.7913% | 8.2578% | +5.5335 | 1.6701x | 15.5217% |
| `inf_canopy` | `inf` | 7,304 | 1.2330% | 12.3768% | 8.2430% | +4.1338 | 1.5015x | 13.7048% |
| `horz_grate` | `horz` | 7,208 | 1.2168% | 12.2225% | 8.2456% | +3.9770 | 1.4823x | 14.2064% |
| `inf_shoes` | `inf` | 416 | 0.0702% | 12.0192% | 8.2913% | +3.7279 | 1.4496x | 14.1827% |
| `inf_outlet` | `inf` | 1,827 | 0.3084% | 11.0564% | 8.2854% | +2.7710 | 1.3344x | 12.1511% |
| `inf_paving` | `inf` | 42,840 | 7.2319% | 10.6723% | 8.1085% | +2.5637 | 1.3162x | 11.2068% |
| `inf_wires` | `inf` | 13,768 | 2.3242% | 10.6915% | 8.2369% | +2.4546 | 1.2980x | 12.5145% |
| `inf_other` | `inf` | 28,744 | 4.8524% | 10.4335% | 8.1848% | +2.2487 | 1.2747x | 11.4598% |
| `inf_lights` | `inf` | 2,528 | 0.4268% | 10.4826% | 8.2846% | +2.1980 | 1.2653x | 11.9462% |
| `sidw_crack` | `sidw` | 108,206 | 18.2666% | 9.1233% | 8.1086% | +1.0148 | 1.1251x | 10.2619% |
| `horz_plant` | `horz` | 49,446 | 8.3471% | 7.2362% | 8.3903% | -1.1541 | 0.8624x | 8.0876% |

### B.5 Trunk Damage (`trunk_dmg` & `trunk_dmg_is_missing`) vs `status` ([`08_bivariate_trunk_damage_vs_status.png`](eda_visualizations/08_bivariate_trunk_damage_vs_status.png))
- **`Cavity`** (`31,360` trees): **`23.9318%` `Poor`** (`24.5504%` Unhealthy) — nearly 3× the overall `Poor` rate (`8.2939%`).
- **`Trunk Wound`** (`89,061` trees): **`14.9044%` `Poor`** (`15.5040%` Unhealthy).
- **`Torn Bark`** (`38,731` trees): **`11.3398%` `Poor`** (`11.9000%` Unhealthy).
- **Observed Damage (`trunk_dmg_is_missing == 0`, `159,152` trees):** **`15.8157%` `Poor`** (`16.4095%` Unhealthy, `12.3926%` `Excellent`).
- **Missing (`Unknown`, `trunk_dmg_is_missing == 1`, `433,220` trees):** **`5.5307%` `Poor`** (`7.1869%` Unhealthy, `28.1460%` `Excellent`), though `1.6562%` `Dead` (`7,175` of `8,120` dead trees have `trunk_dmg == 'Unknown'`).

### B.6 Tree Location, Pit Type, and Soil Level vs `status` ([`09_bivariate_location_pit_soil_vs_status.png`](eda_visualizations/09_bivariate_location_pit_soil_vs_status.png))
- **`pit_type`:** `Lawn` trees are healthiest (**`91.9546%`** Healthy; `6.9157%` `Poor`, `1.1297%` `Dead`), followed by `Continuous Pit` (**`90.3964%`** Healthy; `8.3368%` `Poor`), while confined **`Sidewalk Pit`** trees show the worst outcomes (**`10.9713%`** Unhealthy; `9.3853%` `Poor`, `1.5860%` `Dead`).
- **`soil_lvl`:** **`Below`**-grade pits exhibit the highest `Poor` (`11.0232%`) and Unhealthy (`12.2426%`) rates, compared to `Above` (`8.9188%` `Poor`, `10.0360%` Unhealthy) and `Level` (`7.9330%` `Poor`, `9.3552%` Unhealthy).
- **`tree_loc`:** Median plantings (`Side/Median` `13.5480%` Unhealthy / `3.1094%` `Dead`; `Median` `13.1856%` Unhealthy / `3.3111%` `Dead`) and `Rear` (`10.1409%` `Poor`) experience substantially higher stress and mortality than `Front` (`9.2789%` Unhealthy) and `Side` (`9.3948%` Unhealthy) locations.

---

## C. Multivariate & Spatial Analysis

Visualized in [`10_multivariate_correlation_heatmap.png`](eda_visualizations/10_multivariate_correlation_heatmap.png), [`11_multivariate_pairplot.png`](eda_visualizations/11_multivariate_pairplot.png), and [`12_multivariate_spatial_health_map.png`](eda_visualizations/12_multivariate_spatial_health_map.png):
- **Correlation structure:** Individual binary/continuous features have modest linear correlations with `is_poor` and `health_score` (confirming non-linear and categorical interactions dominate):
  - Strongest linear associations with **`is_poor`**: `trunk_dmg_is_missing` (`r = -0.1653`, meaning observed trunk damage strongly increases `Poor` probability), `y_sp` (`+0.0520`), `x_sp` (`+0.0516`), `latitude` (`+0.0513`), `longitude` (`+0.0506`), `inf_total_count` (`+0.0370`), and `inf_paving` (`+0.0241`).
  - Strongest linear associations with **`is_unhealthy`**: `trunk_dmg_is_missing` (`-0.1384`), `flag_tree_dbh_nonpositive` (`+0.1080`), `y_sp` (`+0.0547`), `latitude` (`+0.0533`), `inf_total_count` (`+0.0295`), and `tree_dbh` (`-0.0197`).
  - Strongest linear associations with **`health_score`** (`Dead=0`..`Excellent=3`): `trunk_dmg_is_missing` (`+0.1766`), `flag_tree_dbh_nonpositive` (`-0.1199`), `wire_total_count` (`-0.0575`), `horz_plant` (`+0.0563`), and `inf_total_count` (`-0.0517`).
- **Pairplot (`n = 15,000` deterministic sample, `random_state = 42`):** Confirms multi-modal spatial clustering across boroughs (`latitude`/`longitude`), right-skewed `tree_dbh` across all statuses, and elevated `Poor`/`Dead` share as `inf_total_count` rises above `0`.
- **Spatial health patterns (`583,532` valid lat/lon rows; `8,840` invalid/NaN):**
  - Northern/central-west Bronx and eastern/central Queens corridors show higher spatial concentrations of unhealthy trees (`y_sp`/`latitude` positive correlation with `is_poor`).
  - Highest-unhealthy NTAs (`n >= 500` trees): **Kingsbridge Heights** (`23.5736%` Unhealthy; `21.7718%` `Poor`), **University Heights-Morris Heights** (`22.0297%` Unhealthy; `4.8680%` `Dead`), **Mount Hope** (`19.7697%`), **East Tremont** (`19.3152%`), **West Concourse** (`18.2497%`), **Bedford Park-Fordham North** (`17.6236%`), **Yorkville** (`17.4404%`), and **Mott Haven-Port Morris** (`17.3034%`).

---

## D. Implications for Feature Engineering & Predictive Modeling

1. **Prioritize non-linear & interaction features:** Observed trunk damage (`trunk_dmg` categories + `trunk_dmg_is_missing`), species identity (excluding `Unknown Dead` leakage), DBH size bins + `flag_tree_dbh_nonpositive`, borough/NTA geography, `pit_type`/`soil_lvl`/`tree_loc`, and aggregated infrastructure stress counts (`inf_total_count`, `inf_guard`, `inf_paving`, `horz_grate`, `sidw_crack`).
2. **Respect class imbalance:** `Poor` (`8.2939%`) and `Dead` (`1.3708%`) represent only `9.6647%` of all rows — models will require stratified splitting, class weights or resampling, and macro-F1 / PR-AUC evaluation rather than raw accuracy.
3. **Preserve leakage boundaries:** Remap `Unknown Dead` -> `UNKNOWN` and drop `flag_species_unknown_dead` + IDs (`OBJECTID`, `objectid_1`, `bin`, `bbl`, `address`, `Location 1`) prior to training.
