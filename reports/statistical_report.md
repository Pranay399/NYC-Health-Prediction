# Statistical Analysis & Inference Report — NYC Street Tree Census (2005)

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 5 — Statistical Analysis (`@statistician`)  
**Input Dataset (Read-Only):** [`data/processed/cleaned_tree_census.csv`](../data/processed/cleaned_tree_census.csv) (`592,372` rows × `62` columns, loaded via `ViyaConnector` local `pandas` backend)  
**Supporting Deliverables:**
- Statistical Module: [`src/statistics/statistical_analysis.py`](../src/statistics/statistical_analysis.py)
- Executed Notebook: [`notebooks/05_statistical_analysis.ipynb`](../notebooks/05_statistical_analysis.ipynb)
- Unit Tests: [`tests/test_statistical_analysis.py`](../tests/test_statistical_analysis.py)
- Full Hypothesis Testing Table: [`reports/hypothesis_testing_results.csv`](hypothesis_testing_results.csv)
- Visualization Suite: [`reports/statistical_visualizations/`](statistical_visualizations/)

---

## Executive Summary

1. **Non-Normality Confirmed:** `tree_dbh` (`N = 590,829` valid, `1,543` non-positive values flagged as `NaN`) is strongly right-skewed (`skewness = +1.2712`, `excess kurtosis = +2.2052`; mean `12.82` in > median `11.0` in > mode `3.0` in). Formal D'Agostino-Pearson ($K^2 = 129,045.86$, $p < 10^{-300}$), subsampled Shapiro-Wilk ($W = 0.8959$, $p = 6.90 \times 10^{-50}$), and Kolmogorov-Smirnov ($D = 0.1200$, $p < 10^{-300}$) tests reject normality across all continuous variables. Consequently, parametric tests are always paired with **Welch's $t$-test** (unequal variance) and **non-parametric Mann-Whitney $U$** rank tests.
2. **Statistical Significance vs. Practical Effect Size ($N \approx 592\text{k}$):** All **31** hypothesis tests remain statistically significant after both **Bonferroni** and **Benjamini-Hochberg FDR** corrections ($\alpha = 0.05$). However, massive sample size makes tiny differences significant: comparing `Healthy` vs. `Unhealthy` DBH yields $p = 2.07 \times 10^{-55}$ with a **negligible** Cohen's $d = 0.0672$ (`12.87` vs `12.27` in), whereas comparing `Living` vs. `Dead` trees reveals a **medium** effect ($d = 0.5466$, `12.88` vs `7.97` in; median `11.0` vs `6.0` in) — newly planted/small-caliper trees experience substantially elevated mortality.
3. **Strongest Categorical & Infrastructure Health Signals:** Reported trunk damage (`trunk_dmg_is_missing`, Cramér's $V = 0.2198$; `trunk_dmg`, $V = 0.1359$) shows the strongest association with `status`: trees with `Cavity` have a **`24.55%` Unhealthy (`Poor`+`Dead`) rate** vs **`7.19%`** when trunk damage is `Unknown`. Meanwhile, raised sidewalks (`sidw_raise`) strongly correlate with larger trunk diameter ($d = 0.6435$, `17.51` vs `11.88` in; Spearman $\rho = +0.2578$).
4. **Borough Disparities (95% Wilson CIs):** Citywide, **`8.29%`** (`[8.22%, 8.36%]`) of trees are `Poor` and **`1.37%`** (`[1.34%, 1.40%]`) are `Dead` (`9.66%` Unhealthy). The **Bronx** has the highest Unhealthy rate (**`12.02%`**, 95% CI `[11.76%, 12.28%]`; Dead **`1.95%`**), followed by **Manhattan** (**`11.25%`**), **Queens** (**`10.57%`**), **Brooklyn** (**`9.10%`**), and **Staten Island** (**`6.08%`**).
5. **Spatial Simple Linear Regression (`OLS`):** `tree_dbh ~ longitude` (`n = 582,032`) yields a positive slope of **`+10.70` in per degree east** ($p < 10^{-300}$, 95% CI `[10.53, 10.88]`), but explains only **`R² = 2.36%`** of diameter variance (`RMSE = 8.88` in) and exhibits right-skewed, heteroscedastic residuals (Breusch-Pagan $p = 1.22 \times 10^{-122}$). Geographic coordinates reflect neighborhood urban-forest structure and planting history, not a causal physical mechanism.

---

## A. Descriptive Statistics

Computed across all numerical variables in `cleaned_tree_census.csv` (`592,372` rows):

| Variable | Valid $N$ | Missing | Mean | Median (Q2) | Mode | Variance | Std Dev | Min | Q1 | Q3 | IQR | Max | Skewness | Excess Kurtosis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree_dbh` | 590,829 | 1,543 | 12.8167 | 11.0000 | 3.0000 | 80.8114 | 8.9895 | 1.0000 | 6.0000 | 18.0000 | 12.0000 | 60.0000 | 1.2712 | 2.2052 |
| `latitude` | 583,532 | 8,840 | 40.6964 | 40.6985 | 40.6937 | 0.0081 | 0.0900 | 40.4969 | 40.6269 | 40.7568 | 0.1299 | 40.9126 | 0.0726 | -0.5482 |
| `longitude` | 583,532 | 8,840 | -73.9248 | -73.9108 | -73.9833 | 0.0166 | 0.1289 | -74.2549 | -73.9845 | -73.8260 | 0.1585 | -73.7007 | -0.5915 | -0.3116 |
| `x_sp` | 568,379 | 23,993 | 1,005,137.21 | 1,008,920.00 | 1,032,648.00 | 1,272,376,705.85 | 35,670.39 | 913,371.00 | 988,619.00 | 1,032,420.00 | 43,801.00 | 1,067,185.00 | -0.5912 | -0.2963 |
| `y_sp` | 568,379 | 23,993 | 192,954.03 | 193,730.00 | 208,809.00 | 1,066,774,261.51 | 32,661.51 | 120,405.00 | 167,770.00 | 214,817.50 | 47,047.50 | 271,768.00 | 0.0730 | -0.5351 |
| `cen_year` | 585,429 | 6,943 | 2005.3476 | 2005.0 | 2005.0 | 0.2268 | 0.4762 | 2005.0 | 2005.0 | 2006.0 | 1.0 | 2006.0 | 0.6401 | -1.5902 |
| `zipcode` | 583,461 | 8,911 | 10,950.95 | 11,218.0 | 10,312.0 | 260,668.64 | 510.56 | 10,001.0 | 10,314.0 | 11,368.0 | 1,054.0 | 11,697.0 | -0.6139 | -1.3040 |
| `cb_num` | 568,345 | 24,027 | 354.75 | 405.0 | 503.0 | 12,682.53 | 112.62 | 101.0 | 306.0 | 412.0 | 106.0 | 595.0 | -0.7174 | -0.1879 |
| `cncldist` | 568,345 | 24,027 | 30.57 | 30.0 | 51.0 | 203.24 | 14.26 | 1.0 | 20.0 | 44.0 | 24.0 | 51.0 | -0.1281 | -1.0200 |
| `st_assem` | 568,344 | 24,028 | 49.04 | 48.0 | 62.0 | 346.23 | 18.61 | 23.0 | 31.0 | 63.0 | 32.0 | 87.0 | 0.2488 | -1.1410 |
| `st_senate` | 568,340 | 24,032 | 20.01 | 20.0 | 24.0 | 52.63 | 7.25 | 10.0 | 14.0 | 24.0 | 10.0 | 36.0 | 0.3912 | -0.8142 |

### `tree_dbh` Breakdown by Health Status and Borough

| Group | Valid $N$ | Mean (in) | Median (in) | Std Dev (in) | Q1 (in) | Q3 (in) | IQR (in) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Status: Excellent** | 141,455 | 12.1893 | 10.0 | 9.2800 | 5.0 | 17.0 | 12.0 |
| **Status: Good** | 393,236 | 13.1204 | 11.0 | 8.9165 | 6.0 | 18.0 | 12.0 |
| **Status: Poor** | 49,082 | 12.8880 | 11.0 | 8.6992 | 6.0 | 18.0 | 12.0 |
| **Status: Dead** | 7,056 | 7.9701 | 6.0 | 6.8188 | 3.0 | 11.0 | 8.0 |
| **Borough: Manhattan** | 49,730 | 8.3741 | 7.0 | 5.2091 | 5.0 | 11.0 | 6.0 |
| **Borough: Bronx** | 59,615 | 12.0229 | 10.0 | 7.9290 | 6.0 | 16.0 | 10.0 |
| **Borough: Brooklyn** | 142,469 | 13.9307 | 12.0 | 9.3629 | 6.0 | 20.0 | 14.0 |
| **Borough: Queens** | 239,513 | 14.0925 | 12.0 | 9.2542 | 7.0 | 20.0 | 13.0 |
| **Borough: Staten Island** | 99,502 | 10.8464 | 8.0 | 8.7829 | 5.0 | 14.0 | 9.0 |

*Note on `Dead` trees:* Of the `8,120` `Dead` trees in the census, `1,064` had raw `tree_dbh <= 0` (converted to `NaN` during preprocessing), leaving `7,056` valid positive-DBH dead trees with a substantially smaller median (`6.0` in) than living trees (`10.0`–`11.0` in).

---

## B. Probability Distributions & Normality Checks

### Target `status` Distribution ($N = 592,372$, 0 missing)
- **Good:** `393,464` (`66.4218%`)
- **Excellent:** `141,657` (`23.9135%`)
- **Poor:** `49,131` (`8.2939%`)
- **Dead:** `8,120` (`1.3708%`)

### Formal Normality Assessment
Because normality must never be assumed without checking, we tested `tree_dbh`, `log1p(tree_dbh)`, and spatial coordinates using three complementary diagnostics: D'Agostino-Pearson omnibus $K^2$ (full non-null sample), Shapiro-Wilk $W$ (deterministic subsample $n = 5,000$ due to Shapiro-Wilk's $N \le 5,000$ range), and one-sample Kolmogorov-Smirnov $D$:

| Variable | $N$ | Skewness | Excess Kurtosis | D'Agostino $K^2$ ($p$) | Shapiro-Wilk $W$ ($n=5,000$, $p$) | KS $D$ ($p$) | Conclusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tree_dbh` | 590,829 | +1.2712 | +2.2052 | 129,045.86 ($p=0.0$) | 0.8959 ($6.90 \times 10^{-50}$) | 0.1200 ($0.0$) | **Non-normal** (strongly right-skewed) |
| `log1p_tree_dbh` | 590,829 | -0.1825 | -0.6211 | 24,507.07 ($p=0.0$) | 0.9863 ($1.23 \times 10^{-21}$) | 0.0556 ($0.0$) | **Non-normal** (near-symmetric, integer heaping) |
| `latitude` | 583,532 | +0.0726 | -0.5482 | 15,014.21 ($p=0.0$) | 0.9883 ($6.15 \times 10^{-20}$) | 0.0354 ($0.0$) | **Non-normal** (platykurtic spatial distribution) |
| `longitude` | 583,532 | -0.5915 | -0.3116 | 32,679.67 ($p=0.0$) | 0.9536 ($3.54 \times 10^{-37}$) | 0.0726 ($0.0$) | **Non-normal** (left-skewed spatial distribution) |
| `x_sp` | 568,379 | -0.5912 | -0.2963 | 31,434.72 ($p=0.0$) | 0.9524 ($1.52 \times 10^{-37}$) | 0.0730 ($0.0$) | **Non-normal** (left-skewed spatial distribution) |
| `y_sp` | 568,379 | +0.0730 | -0.5351 | 13,683.30 ($p=0.0$) | 0.9888 ($1.90 \times 10^{-19}$) | 0.0352 ($0.0$) | **Non-normal** (platykurtic spatial distribution) |

Visual comparison in [`01_tree_dbh_distribution.png`](statistical_visualizations/01_tree_dbh_distribution.png) and [`02_dbh_by_health_and_damage.png`](statistical_visualizations/02_dbh_by_health_and_damage.png) confirms a heavy right tail in `tree_dbh` (large mature street trees up to the 60-inch cap) and a pronounced young-tree peak at 3 inches (`mode = 3.0`), whereas `log1p(tree_dbh)` is much closer to symmetric (`skew = -0.18`).

---

## C. Hypothesis Testing ($\alpha = 0.05$) & Multiple-Testing Correction

A total of **31 hypothesis tests** (15 two-group DBH comparisons across 5 biological/infrastructure contrasts × 3 methods, plus 16 Pearson $\chi^2$ independence tests against `status`) were executed and corrected via both **Bonferroni** and **Benjamini-Hochberg FDR**. Complete results—including exact $H_0$/$H_a$, assumptions checked, test statistics, raw/corrected $p$-values, and effect sizes—are archived in [`reports/hypothesis_testing_results.csv`](hypothesis_testing_results.csv).

### C.1 Two-Group `tree_dbh` Comparisons (Parametric + Non-Parametric)

Because normality is rejected and Levene's test rejects equal variance across every comparison ($p \le 6.30 \times 10^{-15}$), **Welch's $t$-test** and **Mann-Whitney $U$** are the authoritative tests alongside Student's $t$-test:

| Comparison (`tree_dbh`) | Group A ($n$, Mean / Med) | Group B ($n$, Mean / Med) | Levene $F$ ($p$) | Welch $t$ ($p$-value) | Mann-Whitney $U$ ($p$-value) | Effect Size (Cohen's $d$ / Rank-biserial $r$) | FDR $p$-value (BH) | Business Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Healthy** (`Excellent`/`Good`) vs **Unhealthy** (`Poor`/`Dead`) | $534,691$, `12.87` / `11.0` | $56,138$, `12.27` / `11.0` | 72.82 ($1.43\times 10^{-17}$) | `15.69` ($2.07\times 10^{-55}$) | `1.553e10` ($3.45\times 10^{-42}$) | $d = 0.0672$, $r = +0.0348$ (**negligible**) | $2.56\times 10^{-55}$ (Welch) | Statistically significant due to $N=591\text{k}$, but negligible practical difference because `Poor` trees are mature (`12.89` in) while `Dead` trees are small (`7.97` in). |
| **Living** (`Exc`/`Good`/`Poor`) vs **Dead** | $583,773$, `12.88` / `11.0` | $7,056$, `7.97` / `6.0` | 778.02 ($4.20\times 10^{-171}$) | `59.80` ($<10^{-300}$) | `2.831e9` ($<10^{-300}$) | $d = 0.5466$, $r = +0.3744$ (**medium**) | $<10^{-300}$ | **Strong mortality signal:** Dead trees are nearly 5 inches smaller on average (`7.97` vs `12.88` in), reflecting higher vulnerability of newly planted young trees. |
| **Reported Trunk Damage** vs **Unknown** | $159,069$, `13.30` / `11.0` | $431,760$, `12.64` / `10.0` | 60.81 ($6.30\times 10^{-15}$) | `25.33` ($2.33\times 10^{-141}$) | `3.642e10` ($8.50\times 10^{-282}$) | $d = 0.0735$, $r = +0.0607$ (**negligible**) | $3.29\times 10^{-141}$ (Welch) | Trees with recorded trunk damage are slightly larger on average (`+0.66` in), consistent with cumulative exposure over age, though the magnitude is negligible. |
| **Sidewalk Raised** (`sidw_raise=1` vs `0`) | $98,020$, `17.51` / `16.0` | $492,809$, `11.88` / `10.0` | 589.88 ($3.08\times 10^{-130}$) | `179.20` ($<10^{-300}$) | `3.381e10` ($<10^{-300}$) | $d = 0.6435$, $r = +0.3997$ (**medium**) | $<10^{-300}$ | Trees associated with raised sidewalks are **`+5.63` inches larger** on average (`16.0` vs `10.0` in median), reflecting root expansion in mature trees. |
| **Sidewalk Cracked** (`sidw_crack=1` vs `0`) | $107,970$, `15.02` / `13.0` | $482,859$, `12.32` / `10.0` | 1,676.34 ($<10^{-300}$) | `85.18` ($<10^{-300}$) | `3.078e10` ($<10^{-300}$) | $d = 0.3015$, $r = +0.1807$ (**small**) | $<10^{-300}$ | Cracked sidewalks co-occur with larger trees (`+2.69` in mean DBH). |

### C.2 Chi-Square Tests of Independence Against `status` ($N = 592,372$)

| Feature vs `status` | Table Shape | $\chi^2$ Statistic | $df$ | Raw $p$-value | BH FDR $p$-value | Cramér's $V$ | Magnitude | Min Expected Cell | Key Business Pattern (`Poor` + `Dead` Rate) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `trunk_dmg_is_missing` | 2×4 | 28,629.71 | 3 | $<10^{-300}$ | $<10^{-300}$ | **0.2198** | small | 2,181.6 | `16.41%` when trunk damage reported (`0`) vs `7.19%` when `Unknown` (`1`) |
| `trunk_dmg` | 4×4 | 32,798.18 | 9 | $<10^{-300}$ | $<10^{-300}$ | **0.1359** | small | 429.9 | `24.55%` (`Cavity`) vs `7.19%` (`Unknown`) |
| `horz_plant` | 2×4 | 2,504.79 | 3 | $<10^{-300}$ | $<10^{-300}$ | 0.0650 | negligible | 677.8 | `8.09%` (`Yes`) vs `9.81%` (`No`) |
| `sidw_raise` | 2×4 | 2,102.26 | 3 | $<10^{-300}$ | $<10^{-300}$ | 0.0596 | negligible | 1,345.1 | `8.68%` (`Yes`) vs `9.86%` (`No`) — larger trees survive better |
| `boroname` | 5×4 | 5,919.39 | 12 | $<10^{-300}$ | $<10^{-300}$ | 0.0577 | negligible | 683.8 | `6.08%` (`Staten Island`) to `12.02%` (`Bronx`) |
| `sidw_crack` | 2×4 | 1,359.33 | 3 | $1.97\times 10^{-294}$ | $3.39\times 10^{-294}$ | 0.0479 | negligible | 1,483.2 | `9.53%` (`No`) vs `10.26%` (`Yes`) |
| `soil_lvl` | 3×4 | 2,539.82 | 6 | $<10^{-300}$ | $<10^{-300}$ | 0.0463 | negligible | 649.7 | `9.36%` (`Level`) vs `12.24%` (`Below`) |
| `inf_paving` | 2×4 | 1,116.74 | 3 | $8.52\times 10^{-242}$ | $1.32\times 10^{-241}$ | 0.0434 | negligible | 587.2 | `9.54%` (`No`) vs `11.21%` (`Yes`) |
| `wire_prime` | 2×4 | 994.06 | 3 | $3.50\times 10^{-215}$ | $5.17\times 10^{-215}$ | 0.0410 | negligible | 1,538.7 | `9.66%` (`Yes`) vs `9.67%` (`No`) (differs across `Excellent`/`Good`) |
| `pit_type` | 4×4 | 1,991.80 | 9 | $<10^{-300}$ | $<10^{-300}$ | 0.0335 | negligible | 0.0* | `0.00%` (`Unknown`, $n=3$) to `10.97%` (`Sidewalk Pit`) |
| `tree_loc` | 9×4 | 1,960.77 | 24 | $<10^{-300}$ | $<10^{-300}$ | 0.0332 | negligible | 24.7 | `9.28%` (`Front`) to `13.55%` (`Side/Median`) |
| `vert_wall` | 2×4 | 483.01 | 3 | $2.29\times 10^{-104}$ | $2.96\times 10^{-104}$ | 0.0286 | negligible | 167.0 | `9.59%` (`Yes`) vs `9.67%` (`No`) |
| `horz_blck` | 2×4 | 231.23 | 3 | $7.50\times 10^{-50}$ | $8.61\times 10^{-50}$ | 0.0198 | negligible | 1,776.0 | `9.53%` (`No`) vs `10.16%` (`Yes`) |
| `inf_wires` | 2×4 | 214.22 | 3 | $3.56\times 10^{-46}$ | $3.94\times 10^{-46}$ | 0.0190 | negligible | 188.7 | `9.60%` (`No`) vs `12.51%` (`Yes`) |
| `horz_grate` | 2×4 | 177.44 | 3 | $3.15\times 10^{-38}$ | $3.26\times 10^{-38}$ | 0.0173 | negligible | 98.8 | `9.61%` (`No`) vs `14.21%` (`Yes`) |
| `inf_guard` | 2×4 | 171.91 | 3 | $4.91\times 10^{-37}$ | $4.91\times 10^{-37}$ | 0.0170 | negligible | 53.1 | `9.63%` (`No`) vs `15.52%` (`Yes`) |

*\*Note on `pit_type`: `25.0%` of cells had expected count `< 5` because `pit_type == 'Unknown'` contains only `3` rows; all other 15 chi-square tests satisfy expected-count assumptions (`0.0%` cells `< 5`).*

See [`06_chi_square_cramers_v_summary.png`](statistical_visualizations/06_chi_square_cramers_v_summary.png).

---

## D. 95% Confidence Intervals

Mean `tree_dbh` intervals use two-sided Student-$t$ intervals; health proportion intervals use **Wilson score intervals** (recommended for binomial proportions, especially near 1–2%).

### D.1 Citywide Estimates (95% CI)

| Scope | Metric | Method | $N$ | Estimate | 95% CI Lower | 95% CI Upper |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Citywide | Mean `tree_dbh` (inches) | Student-$t$ CI | 590,829 | **12.8167** | 12.7937 | 12.8396 |
| Citywide | Proportion `Poor` | Wilson score CI | 592,372 | **8.2939%** (`0.082939`) | 8.2240% | 8.3644% |
| Citywide | Proportion `Dead` | Wilson score CI | 592,372 | **1.3708%** (`0.013708`) | 1.3415% | 1.4007% |
| Citywide | Proportion `Unhealthy` (`Poor`+`Dead`) | Wilson score CI | 592,372 | **9.6647%** (`0.096647`) | 9.5897% | 9.7402% |
| Citywide | Proportion `Healthy` (`Excellent`+`Good`) | Wilson score CI | 592,372 | **90.3353%** (`0.903353`) | 90.2598% | 90.4103% |

### D.2 Borough-Level `Poor`, `Dead`, and `Unhealthy` Proportions (95% Wilson Score CI)

| Borough | Total Trees ($N$) | `Poor` % (95% Wilson CI) | `Dead` % (95% Wilson CI) | `Unhealthy` (`Poor`+`Dead`) % (95% Wilson CI) |
| :--- | ---: | :--- | :--- | :--- |
| **Bronx** | 59,925 | **10.07%** `[9.83%, 10.31%]` | **1.95%** `[1.84%, 2.06%]` | **12.02%** `[11.76%, 12.28%]` |
| **Manhattan** | 49,886 | **9.92%** `[9.67%, 10.19%]` | **1.33%** `[1.23%, 1.43%]` | **11.25%** `[10.98%, 11.53%]` |
| **Queens** | 240,008 | **9.12%** `[9.01%, 9.24%]` | **1.45%** `[1.40%, 1.50%]` | **10.57%** `[10.45%, 10.70%]` |
| **Brooklyn** | 142,852 | **8.02%** `[7.88%, 8.17%]` | **1.07%** `[1.02%, 1.13%]` | **9.10%** `[8.95%, 9.25%]` |
| **Staten Island** | 99,701 | **4.80%** `[4.67%, 4.94%]` | **1.28%** `[1.21%, 1.35%]` | **6.08%** `[5.94%, 6.23%]` |

Visualized in [`03_borough_health_proportions_ci.png`](statistical_visualizations/03_borough_health_proportions_ci.png).

---

## E. Correlation Analysis (Pearson & Spearman)

Side-by-side Pearson linear and Spearman rank correlations across numerical and binary infrastructure/damage indicators are visualized in [`04_correlation_heatmaps.png`](statistical_visualizations/04_correlation_heatmaps.png).

### Top Correlates with `tree_dbh`

| Feature | Pearson $r$ | Spearman $\rho$ | Interpretation |
| :--- | ---: | ---: | :--- |
| `inf_paving` | **+0.2412** | **+0.2340** | Larger trees have stronger root systems that conflict with surrounding paving. |
| `sidw_raise` | **+0.2328** | **+0.2578** | Larger trunk diameter corresponds monotonically to raised sidewalk slabs. |
| `horz_blck` | **-0.2002** | **-0.2098** | Belgian-block horizontal pit installations are disproportionately used on smaller/younger trees. |
| `longitude` | **+0.1536** | **+0.1700** | Eastern boroughs (Queens/Brooklyn) host larger-diameter street trees than Manhattan/Staten Island. |
| `x_sp` | **+0.1511** | **+0.1678** | State-plane easting mirrors the `longitude` spatial gradient. |
| `wire_htap` | **+0.1479** | **+0.1552** | Taller, larger-diameter trees reach overhead high-tension tap lines more often. |
| `sidw_crack` | **+0.1157** | **+0.1211** | Larger trees are moderately associated with cracked sidewalks. |
| `vert_pgrd` | **-0.0965** | **-0.0963** | Pit guards are more commonly installed around smaller/younger street trees. |

### Top Correlates with `is_unhealthy` (`Poor` or `Dead` = 1)

| Feature | Pearson $r$ | Spearman $\rho$ | Interpretation |
| :--- | ---: | ---: | :--- |
| `trunk_dmg_is_missing` | **-0.1384** | **-0.1384** | When trunk damage is absent/unreported (`1`), unhealthy status is substantially less likely (and conversely, reported damage correlates positively with poor/dead health). |
| `y_sp` / `latitude` | **+0.0547** / **+0.0533** | **+0.0528** / **+0.0515** | Northern boroughs (Bronx/northern Manhattan/northern Queens) show higher unhealthy rates than Staten Island. |
| `x_sp` / `longitude` | **+0.0511** / **+0.0494** | **+0.0442** / **+0.0425** | Reflects lower unhealthy rates in western Staten Island compared with Queens/Bronx. |
| `tree_dbh` | **-0.0197** | **-0.0177** | Very weak overall monotonic link because `Dead` trees are small while `Poor` trees are average-sized. |
| `horz_grate` | **+0.0171** | **+0.0171** | Slight positive association between metal grates and unhealthy status. |

---

## F. Simple Linear Regression (`statsmodels.api.OLS`)

To evaluate whether continuous spatial geography predicts tree diameter, we fitted a primary simple linear regression `tree_dbh ~ longitude` (and a secondary comparison `tree_dbh ~ latitude`) on all **`n = 582,032`** rows with valid `tree_dbh` and coordinates.

### Primary Model: `tree_dbh ~ longitude`

- **Regression Equation:** $\widehat{\text{tree\_dbh}} = 804.1591 + 10.7047 \times \text{longitude}$
- **Model Fit:** $R^2 = \mathbf{0.023603}$ (**2.36%**), Adjusted $R^2 = \mathbf{0.023601}$, $F(1, 582030) = 14,069.82$ ($p < 10^{-300}$), $\text{RMSE} = 8.8785\text{ in}$, $\text{AIC} = 4,193,621.5$, $\text{BIC} = 4,193,644.0$.

| Term | Coefficient | Std. Error | $t$-statistic | $p$-value | 95% CI Lower | 95% CI Upper |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `intercept` | 804.1591 | 6.6715 | 120.54 | $<10^{-300}$ | 791.0832 | 817.2350 |
| `longitude` | **+10.7047** | 0.0902 | 118.62 | $<10^{-300}$ | 10.5279 | 10.8816 |

### Secondary Comparison: `tree_dbh ~ latitude`
- Slope $= +0.8680$ in per degree north (95% CI `[0.6116, 1.1244]`, $t = 6.63$, $p = 3.25 \times 10^{-11}$), **$R^2 = 0.000076$ (`0.0076%`)** — practically zero explanatory power despite statistical significance at $N = 582,032$.

### Residual Diagnostics & Assumptions (`tree_dbh ~ longitude`)
Diagnostic plots are shown in [`05_ols_regression_diagnostics.png`](statistical_visualizations/05_ols_regression_diagnostics.png):
- **Residual Distribution:** Mean $\approx 0$, SD $= 8.8785$ in, **skewness $= +1.2907$**, **excess kurtosis $= +2.4735$** — residuals remain strongly right-skewed (non-normal Q-Q upper tail).
- **Heteroscedasticity:** Breusch-Pagan test yields $\text{LM} = 554.65$ ($p = 1.22 \times 10^{-122}$), rejecting homoscedasticity (variance in DBH is wider in Queens/Brooklyn than Manhattan).
- **Autocorrelation:** Durbin-Watson $= 1.4737$, indicating positive spatial/row-order autocorrelation (adjacent rows in census order share street blocks/neighborhoods).

### Statistical Association vs. Causation
Although moving eastward across NYC is associated with an average `+10.70` inches per degree of longitude (`~1.07` inches per `0.10°` east, roughly Staten Island $\rightarrow$ Brooklyn $\rightarrow$ Queens), **longitude does not cause trees to grow thicker**. Rather, `longitude` acts as an urban-geography proxy capturing:
1. **Planting environment & pit space:** Suburban residential curb strips in Queens and outer Brooklyn support larger mature shade trees than narrow concrete sidewalk pits in Manhattan.
2. **Historical planting waves & borough demographics:** Different boroughs underwent street-tree planting campaigns in different decades and use different species palettes.
3. **Low $R^2$ (`2.36%`):** Over `97.6%` of trunk-diameter variance lies within neighborhoods (driven by tree age, species, soil volume, and maintenance), confirming that single-predictor spatial OLS is unsuitable for individual tree prediction and motivating multivariate non-linear ML models in downstream stages.

---

## Verification & Reproducibility

- **Unit Tests:** `python -m pytest -v tests/test_statistical_analysis.py` passed (`8/8` synthetic-data tests).
- **Notebook Execution:** `notebooks/05_statistical_analysis.ipynb` executed end-to-end via `nbclient` on the full `592,372`-row dataset with saved cell outputs and rendered figures.
- **Read-Only Data Integrity:** `data/processed/cleaned_tree_census.csv`, `data/raw/`, `src/data/`, `src/preprocessing/`, and `src/features/` were not modified.
