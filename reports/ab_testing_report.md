# Paired Model Comparison & Prospective A/B Testing Design Report

**Project:** NYC Street Tree Health Prediction  
**Agent:** Agent 7 — A/B Testing & Model Comparison (`@ab-tester`)  
**Evaluation Dataset (Untouched Test Split):** `N = 177,712` observations (`Dead`: `2,436`, `Excellent`: `42,497`, `Good`: `118,040`, `Poor`: `14,739`)  
**Candidate Models Compared:**
- **Model A (Champion Candidate):** `XGBClassifier` (`models/best_model.pkl`, `tree_method="hist"`, balanced sample weights)
- **Model B (Challenger):** `HistGradientBoostingClassifier` (`models/second_best_model.pkl`, `class_weight="balanced"`)  
**Owned Deliverables:**
- Evaluation Module: [`src/evaluation/model_ab_testing.py`](../src/evaluation/model_ab_testing.py)
- Unit Tests: [`tests/test_model_ab_testing.py`](../tests/test_model_ab_testing.py)
- Executed Notebook: [`notebooks/07_model_comparison.ipynb`](../notebooks/07_model_comparison.ipynb)
- Results CSV: [`reports/ab_testing_results.csv`](ab_testing_results.csv)
- Visualization Suite: [`reports/ab_testing_visualizations/`](ab_testing_visualizations/)

---

> [!IMPORTANT]
> **Scientific Integrity Statement (Observational Paired Comparison vs. Causal A/B Testing):**  
> The 2005 NYC Street Tree Census dataset is purely observational and contains **no randomized treatment/control groups**, no intervention assignments, and no longitudinal post-treatment outcomes. Accordingly, **no real-world causal A/B experiment was executed**. All empirical comparisons in Sections 1–5 are **paired model comparisons** evaluated on the exact same untouched `177,712` test trees (verified bit-for-bit between `models/top2_test_predictions.npz` and reloaded `.pkl` artifacts on `data/processed/transformed_dataset.csv`). Section 6 specifies the prospective randomized field experiment design that would be required to test causal operational impact in production.

---

## 1. Executive Summary & Recommendation

1. **Recommended Production Model — `XGBClassifier` (`models/best_model.pkl`):**
   - **Primary Metric (`Macro F1`):** `XGBClassifier` achieves **`0.5298`** (`95% CI: [0.5261, 0.5333]`) vs `HistGradientBoostingClassifier` **`0.5071`** (`95% CI: [0.5036, 0.5108]`), a paired improvement of **`+0.0227`** (`95% CI: [+0.0211, +0.0244]`, paired bootstrap $p < 0.001$).
   - **Overall Correctness (McNemar's Test):** Across `177,712` paired predictions, `102,347` rows (`57.59%`) are correct under both models and `57,798` (`32.52%`) are wrong under both. On the `17,567` discordant pairs, `XGBClassifier` gets **`11,187`** right where `HistGradientBoostingClassifier` fails ($b = 11,187$), whereas `HistGradientBoostingClassifier` gets **`6,380`** right where `XGBClassifier` fails ($c = 6,380$) — an odds ratio of **`1.753:1`** (`net accuracy +2.70 pp`, continuity-corrected $\chi^2 = 1,314.83$, exact binomial $p = 1.44 \times 10^{-291}$).
   - **Minority-Class Trade-Off (`Dead` & `Poor`):** `HistGradientBoostingClassifier` attains higher recall on `Dead` (`73.07%` vs `70.98%`, `-2.09 pp` diff, McNemar exact $p = 2.77 \times 10^{-7}$) and `Poor` (`62.09%` vs `60.57%`, `-1.51 pp` diff, $p = 9.51 \times 10^{-10}$), **but** does so with lower precision (`Dead`: `24.06%` vs `27.04%`; `Poor`: `23.78%` vs `26.22%`), causing thousands more false alarms on healthy trees. Consequently, **`XGBClassifier` outperforms on F1 across all four classes** (`Dead`: `+0.0296`, `Poor`: `+0.0221`, `Excellent`: `+0.0123`, `Good`: `+0.0267`) and achieves higher `Macro OvR ROC-AUC` (`0.8574` vs `0.8495`).
   - **Inference Latency:** `XGBClassifier` is **`2.62×` to `4.32×` faster at test inference** (`5.84s` recorded / `9.06s` live `predict` vs `25.22s` recorded / `23.74s` live `predict` for HGB) and **`5.09×` faster per tree** (`8.15 ms/tree` vs `41.50 ms/tree` live batch), despite running nearly twice as many trees (`1,112` vs `572`).

---

## 2. Paired Metric Comparison & 95% Bootstrap Confidence Intervals (`n_boot = 1,000`, `random_state = 42`)

Live artifact parity check confirmed exact equivalence (`pred_a_exact_match = True`, `pred_b_exact_match = True`) between `models/top2_test_predictions.npz` and reloaded `models/best_model.pkl` / `models/second_best_model.pkl` on `X_test` (`177,712 × 76` `float32`).

### 2.1 Overall Multiclass Metrics

| Metric | `XGBClassifier` (Model A) [95% Boot CI] | `HistGradientBoosting` (Model B) [95% Boot CI] | Paired Diff (`A − B`) [95% Boot CI] | Boot $p$-value | CI Excludes 0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro F1 (Primary)** | **0.5298** `[0.5261, 0.5333]` | 0.5071 `[0.5036, 0.5108]` | **+0.0227** `[+0.0211, +0.0244]` | `< 0.001` | Yes |
| **Accuracy** | **0.6389** `[0.6367, 0.6410]` | 0.6118 `[0.6095, 0.6139]` | **+0.0270** `[+0.0257, +0.0285]` | `< 0.001` | Yes |
| **Macro Precision** | **0.4961** `[0.4931, 0.4991]` | 0.4802 `[0.4774, 0.4832]` | **+0.0159** `[+0.0146, +0.0173]` | `< 0.001` | Yes |
| **Macro Recall** | **0.6707** `[0.6657, 0.6757]` | 0.6653 `[0.6603, 0.6704]` | **+0.0054** `[+0.0029, +0.0079]` | `< 0.001` | Yes |
| **Weighted F1** | **0.6643** `[0.6622, 0.6663]` | 0.6414 `[0.6392, 0.6434]` | **+0.0229** `[+0.0216, +0.0243]` | `< 0.001` | Yes |
| **Weighted Precision** | **0.7528** `[0.7507, 0.7549]` | 0.7467 `[0.7446, 0.7488]` | **+0.0060** `[+0.0048, +0.0072]` | `< 0.001` | Yes |
| **Macro OvR ROC-AUC** | **0.8574** | 0.8495 | **+0.0078** | — | — |
| **Weighted OvR ROC-AUC** | **0.8269** | 0.8162 | **+0.0106** | — | — |

### 2.2 Per-Class Recall, Precision & F1 with 95% Paired Bootstrap CIs

| Class (Support) | Metric | `XGBClassifier` [95% CI] | `HistGradientBoosting` [95% CI] | Paired Diff (`A − B`) [95% CI] | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Dead`** (`2,436`) | Recall | 0.7098 `[0.6919, 0.7272]` | **0.7307** `[0.7132, 0.7479]` | **-0.0209** `[-0.0305, -0.0131]` | HGB |
| **`Dead`** (`2,436`) | Precision | **0.2704** `[0.2600, 0.2819]` | 0.2406 `[0.2312, 0.2502]` | **+0.0298** `[+0.0260, +0.0336]` | XGB |
| **`Dead`** (`2,436`) | F1 | **0.3916** `[0.3795, 0.4044]` | 0.3620 `[0.3500, 0.3740]` | **+0.0296** `[+0.0244, +0.0343]` | XGB |
| **`Excellent`** (`42,497`) | Recall | **0.7749** `[0.7708, 0.7789]` | 0.7519 `[0.7477, 0.7561]` | **+0.0230** `[+0.0202, +0.0257]` | XGB |
| **`Excellent`** (`42,497`) | Precision | **0.5578** `[0.5539, 0.5618]` | 0.5516 `[0.5475, 0.5556]` | **+0.0062** `[+0.0043, +0.0081]` | XGB |
| **`Excellent`** (`42,497`) | F1 | **0.6487** `[0.6453, 0.6519]` | 0.6364 `[0.6326, 0.6397]` | **+0.0123** `[+0.0105, +0.0142]` | XGB |
| **`Good`** (`118,040`) | Recall | **0.5926** `[0.5897, 0.5953]` | 0.5578 `[0.5550, 0.5603]` | **+0.0348** `[+0.0330, +0.0366]` | XGB |
| **`Good`** (`118,040`) | Precision | **0.8941** `[0.8919, 0.8964]` | 0.8910 `[0.8888, 0.8933]` | **+0.0031** `[+0.0017, +0.0045]` | XGB |
| **`Good`** (`118,040`) | F1 | **0.7128** `[0.7105, 0.7149]` | 0.6861 `[0.6838, 0.6883]` | **+0.0267** `[+0.0252, +0.0283]` | XGB |
| **`Poor`** (`14,739`) | Recall | 0.6057 `[0.5977, 0.6136]` | **0.6209** `[0.6129, 0.6290]` | **-0.0151** `[-0.0198, -0.0104]` | HGB |
| **`Poor`** (`14,739`) | Precision | **0.2622** `[0.2574, 0.2667]` | 0.2378 `[0.2333, 0.2424]` | **+0.0244** `[+0.0224, +0.0264]` | XGB |
| **`Poor`** (`14,739`) | F1 | **0.3659** `[0.3605, 0.3710]` | 0.3439 `[0.3383, 0.3493]` | **+0.0221** `[+0.0194, +0.0248]` | XGB |

Visuals: [`01_bootstrap_ci_overall_metrics.png`](ab_testing_visualizations/01_bootstrap_ci_overall_metrics.png) and [`02_bootstrap_ci_per_class_metrics.png`](ab_testing_visualizations/02_bootstrap_ci_per_class_metrics.png).

---

## 3. McNemar's Paired Classification Error Analysis

McNemar's test evaluates whether discordant classification errors ($b = n_{10}$: `XGBClassifier` correct & `HistGradientBoosting` wrong; $c = n_{01}$: `XGBClassifier` wrong & `HistGradientBoosting` correct) deviate significantly from a $50:50$ coin flip.

| Test Scope | $N$ | Both Right ($n_{11}$) | $b$ (XGB✓, HGB✗) | $c$ (XGB✗, HGB✓) | Both Wrong ($n_{00}$) | Discordant ($b+c$) | Net Diff ($A-B$) | Odds Ratio ($b/c$) | Cohen's $g$ | Continuity $\chi^2$ | Exact Binomial $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Overall Accuracy (All Rows)** | 177,712 | 102,347 | **11,187** | 6,380 | 57,798 | 17,567 | **+2.705%** | **1.753** | 0.1368 | 1,314.83 | `1.44e-291` |
| **Per-Class Recall: `Dead`** | 2,436 | 1,705 | 24 | **75** | 632 | 99 | -2.094% | 0.320 | 0.2576 | 25.25 | `2.77e-07` |
| **OvR Accuracy: `Dead`** | 177,712 | 170,963 | **1,377** | 475 | 4,897 | 1,852 | +0.508% | 2.899 | 0.2435 | 438.34 | `1.71e-101` |
| **Per-Class Recall: `Excellent`** | 42,497 | 30,816 | **2,116** | 1,138 | 8,427 | 3,254 | +2.301% | 1.859 | 0.1503 | 293.34 | `9.45e-67` |
| **OvR Accuracy: `Excellent`** | 177,712 | 135,792 | **6,250** | 5,400 | 30,270 | 11,650 | +0.478% | 1.157 | 0.0365 | 61.87 | `3.57e-15` |
| **Per-Class Recall: `Good`** | 118,040 | 61,448 | **8,497** | 4,394 | 43,701 | 12,891 | +3.476% | 1.934 | 0.1591 | 1,305.28 | `8.26e-291` |
| **OvR Accuracy: `Good`** | 177,712 | 111,010 | **10,326** | 6,449 | 49,927 | 16,775 | +2.182% | 1.601 | 0.1156 | 895.58 | `1.53e-198` |
| **Per-Class Recall: `Poor`** | 14,739 | 8,378 | 550 | **773** | 5,038 | 1,323 | -1.513% | 0.712 | 0.0843 | 37.25 | `9.51e-10` |
| **OvR Accuracy: `Poor`** | 177,712 | 139,351 | **7,423** | 3,438 | 27,500 | 10,861 | +2.242% | 2.159 | 0.1835 | 1,461.40 | `< 1e-300` |

Visual: [`03_mcnemar_discordant_pairs.png`](ab_testing_visualizations/03_mcnemar_discordant_pairs.png).

---

## 4. Statistical Significance vs. Practical Magnitude

With $N = 177,712$ test observations, statistical power is extraordinarily high—almost any non-zero difference yields $p < 10^{-6}$. Distinguishing **statistical certainty** from **operational magnitude** is therefore essential:

1. **Overall Performance Gain is Both Statistically Certain and Practically Meaningful:**
   - A `+0.0227` (`+2.27 pp`) gain in `Macro F1` and `+0.0270` (`+2.70 pp`) gain in `Accuracy` means **`4,807` net additional correctly classified street trees** (`11,187 - 6,380`) on the `30%` test holdout alone (~`16,000` trees citywide across the full 592k-tree census).
   - Cohen's $g = 0.1368$ (`odds ratio = 1.753`) on overall accuracy reflects a **small-to-medium** practical paired advantage (by contrast, `Excellent` OvR accuracy has $p = 3.57 \times 10^{-15}$ yet a negligible $g = 0.0365$, `+0.48 pp`).
2. **Interpreting the Minority-Class Recall vs. Precision Trade-Off:**
   - Although `HistGradientBoostingClassifier` catches **`51` more `Dead` trees** (`1,780` vs `1,729`) and **`223` more `Poor` trees** (`9,151` vs `8,928`), it flags **`902` extra healthy trees as `Dead`** (`7,398` total `Dead` predictions vs `6,394` for XGBoost) and **`3,872` extra non-`Poor` trees as `Poor`** (`38,486` total vs `34,055` for XGBoost).
   - In NYC Parks field dispatch, sending arborist crews to inspect false-positive `Dead`/`Poor` flags wastes limited crew capacity. Because `XGBClassifier` dominates `OvR ROC-AUC` (`0.8574` vs `0.8495`), probability threshold calibration on `XGBClassifier` can recover the extra ~2% `Dead` recall whenever budget permits, whereas `HistGradientBoostingClassifier` lacks the ranking separation to match `XGBClassifier` precision.

---

## 5. Computational Efficiency & Model Complexity

| Dimension | `XGBClassifier` (Model A) | `HistGradientBoostingClassifier` (Model B) | Relative Ratio (`A / B`) |
| :--- | ---: | ---: | :---: |
| **Serialized `.pkl` Size** | `28,919,899` bytes (`27.58 MiB`) | `8,191,812` bytes (`7.81 MiB`) | `3.53×` larger |
| **Boosting Rounds / Iterations** | `278` rounds (`max_depth=10`, `lr=0.06`, `subsample=0.8`, `colsample=0.8`) | `143` iterations (`max_leaf_nodes=127`, `lr=0.08`, `min_samples_leaf=50`) | `1.94×` rounds |
| **Total Decision Trees (4 classes)** | `1,112` trees (`278 × 4`) | `572` trees (`143 × 4`) | `1.94×` trees |
| **Training Fit Time (`train=414,660`)** | `110.31 s` | `80.90 s` | `1.36×` slower fit |
| **Test Predict Time (Recorded, Agent 6)** | **`5.84 s`** | `25.22 s` | **`4.32×` faster** |
| **Live Reloaded `predict()` (`177,712` rows)** | **`9.06 s`** (`51.01 ms / 1k rows`) | `23.74 s` (`133.59 ms / 1k rows`) | **`2.62×` faster** |
| **Live Reloaded `predict_proba()` (`177,712` rows)** | **`10.18 s`** | `44.55 s` | **`4.38×` faster** |
| **Live Batch Latency per Tree (`ms / tree`)** | **`8.15 ms / tree`** (`5.26 ms` recorded) | `41.50 ms / tree` (`44.09 ms` recorded) | **`5.09×` faster / tree** |

Visual: [`04_latency_complexity_tradeoff.png`](ab_testing_visualizations/04_latency_complexity_tradeoff.png).

### Explicit Selection Criteria Decision Matrix

1. **Primary — Macro F1:** **Winner: `XGBClassifier`** (`+0.0227`, 95% CI `[+0.0211, +0.0244]`).
2. **Secondary — Minority-Class Detection & False-Alarm Balance:** **Winner: `XGBClassifier`** (wins `Dead` F1 `0.3916` vs `0.3620` and `Poor` F1 `0.3659` vs `0.3439`, with higher `Macro OvR ROC-AUC`; `HGB` wins raw recall by `1.5–2.1 pp` only via higher false-positive volume).
3. **Operational — Inference Latency:** **Winner: `XGBClassifier`** (`2.6×–4.3×` faster batch `predict()` and `4.4×` faster `predict_proba()`), comfortably meeting FastAPI serving SLAs despite its `27.58 MiB` artifact size.

**Final Recommendation:** **Deploy `XGBClassifier` (`models/best_model.pkl`)** to MLflow / FastAPI production serving, with `HistGradientBoostingClassifier` retained as a lightweight (`7.81 MiB`) backup candidate.

---

## 6. Prospective Causal A/B Experiment Design (For Future Production Deployment)

To evaluate whether deploying `XGBClassifier`-prioritized arborist inspections actually improves real-world tree survival or inspection efficiency (a causal question that the static 2005 census cannot answer), NYC Parks would need to run a **prospective cluster-randomized controlled trial**:

1. **Additional Randomized Treatment / Control Data Required:**
   - Timestamped randomization assignment log (`arm`, `cluster_id`, `assignment_date`).
   - Verified post-assignment arborist inspection outcomes (`confirmed_status`, work orders issued, pruning/removal cost, and 6–12 month tree survival status).
   - Crew dispatch telemetry (inspection completion timestamps, travel distance, backlog queue length).
2. **Randomization Unit & Stratification:**
   - **Unit:** Geographic clusters—specifically **Neighborhood Tabulation Areas (`nta`)** or **Community Boards (`cb_num`)**—rather than individual trees, to prevent spatial and crew spillover (inspecting one tree on a block often triggers visual checks of neighboring trees).
   - **Stratification:** Stratify clusters by **borough (`boroname`)** and baseline unhealthy-tree rate (since Bronx `12.02%` and Manhattan `11.25%` differ sharply from Staten Island `6.08%`).
   - **Arms (1:1):** **Control** = status-quo reactive 311 + routine block-pruning schedule; **Treatment** = `XGBClassifier`-ranked proactive dispatch for high-risk `Dead`/`Poor` predictions.
3. **Primary & Guardrail Metrics:**
   - **Primary Metric:** Confirmed `Poor`/`Dead` detection yield per 100 dispatched inspections (baseline proxy = `XGBClassifier` `Dead` precision `27.04%` or combined unhealthy precision).
   - **Guardrail Metrics:**
     - Healthy-tree false-alarm rate (trips dispatching crews to `Good`/`Excellent` trees).
     - Median inspection SLA / 311 backlog wait time (ensure proactive routing does not delay emergency calls).
     - Inter-borough equity parity (inspection coverage and recall across Bronx, Brooklyn, Manhattan, Queens, Staten Island).
     - API inference latency (`p95 < 100 ms` per request).
4. **Cluster-Adjusted Power & Sample-Size Design (`alpha = 0.05`, `power = 0.80`, two-sided, `ICC = 0.02`, avg cluster size `m = 250` trees, `DEFF = 1 + (250 - 1) × 0.02 = 5.98`):**

| Baseline Yield | Target Yield | MDE (Abs.) | Cohen's $h$ | Indiv. $N$ / Arm | Cluster-Adj. $N$ / Arm | Total Trees (Both Arms) | Clusters / Arm (`m=250`) | Total Clusters |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 0.2704 | 0.2904 | +2.0 pp | 0.0445 | 7,917 | 47,344 | 94,688 | 190 | 380 |
| 0.2704 | 0.3004 | +3.0 pp | 0.0664 | 3,556 | 21,265 | 42,530 | 86 | 172 |
| 0.2704 | 0.3204 | +5.0 pp | 0.1097 | 1,305 | 7,804 | 15,608 | 32 | 64 |

Because NYC contains ~`195` populated NTAs (see Agent 6 NTA CV), detecting a `+3.0 pp` yield improvement at `80%` power requires `172` NTA clusters (`86` per arm, `42,530` total tree inspections), whereas detecting `+5.0 pp` requires only `64` NTA clusters (`15,608` inspections).

---

## 7. Verification Summary

- **Unit Tests:** `python -m pytest -v tests/test_model_ab_testing.py` passed `4/4` tests verifying deterministic paired bootstrap reproducibility, exact McNemar counts and binomial p-values, prospective power monotonicity, and end-to-end synthetic pipeline execution.
- **Notebook Execution:** `notebooks/07_model_comparison.ipynb` executed end-to-end via `nbclient` with `0` errors.
