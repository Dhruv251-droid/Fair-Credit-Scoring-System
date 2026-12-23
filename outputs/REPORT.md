# Explainable and Fairness-Aware Credit Scoring (MCDA Framework) — Execution Summary

This file summarizes the verified end-to-end execution of the Olabanjo, Owunwanne, and Idemudia (*IEEE Access*, Vol. 14, pp. 172821–172848, 2026) methodology on `gig_worker_credit_scoring_30000-v2.csv`.

## 1. Dataset Audit & Zero-Leakage Cleaning
- **Raw dimensions:** `30,000` observations × `82` columns (`0` missing values).
- **Target balance (`default_flag`):** `8,339` defaults (`27.80%`) and `21,661` non-defaults (`72.20%`).
- **Removed leakage / redundant columns (6):**
  - `user_id`, `source_worker_template_id` (unique identifiers)
  - `loan_approved` (`1 - default_flag`, exact inverse target leak)
  - `gig_credit_score` (`< 534` maps deterministically 100% to `default_flag == 1`)
  - `age_group` (discretized `age` that would leak `age` during protected-attribute ablation)
  - `phone_os` (`100%` identical to `upi_device_type`)
- **Normalized categories:** `'yes' -> 'Yes'` in `multiple_instagram_profiles`.
- **Clean predictors retained:** `75` (`61` numeric, `14` categorical).
- **Protected attributes:** `gender` (`Male`, `Female`, descriptive `Non Binary` audit with `16` test rows) and `age` (operational split `Age >= 30` vs. `< 30`; cutoff sensitivity evaluated at `c in {26, 28, 30, 32, 35}`).

## 2. Held-Out Predictive Performance, Calibration, Timing & SHAP Complexity
*(Stratified 80:20 split, `seed = 42`, threshold `tau = 0.50`; full CSVs in `outputs/tables/`)*

| Model | Acc | F1 | ROC-AUC | PR-AUC | Brier | ECE | Train Med (s) | Infer Med (ms/obs) | K90 | H_SHAP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR** | **0.8575** | **0.7255** | **0.9206** | **0.8260** | **0.0999** | **0.0127** | **0.700** | 0.00346 | 25 | 0.7912 |
| **DT** | 0.7438 | 0.5413 | 0.6823 | 0.4199 | 0.2562 | 0.2562 | 3.471 | 0.00387 | 42 | 0.8231 |
| **RF** | 0.8185 | 0.5904 | 0.8808 | 0.7499 | 0.1293 | 0.0802 | 6.855 | 0.02284 | 45 | 0.8535 |
| **ET** | 0.8117 | 0.5473 | 0.8787 | 0.7410 | 0.1341 | 0.0922 | 4.372 | 0.03018 | 46 | 0.8753 |
| **GB** | 0.8377 | 0.6558 | 0.9066 | 0.7958 | 0.1122 | 0.0562 | 72.839 | 0.00722 | **17** | **0.6885** |
| **HGB** | 0.8475 | 0.6965 | 0.9126 | 0.8095 | 0.1051 | 0.0202 | 3.318 | 0.01402 | 22 | 0.7613 |
| **XGB** | 0.8392 | 0.6902 | 0.9011 | 0.7898 | 0.1132 | 0.0424 | 3.073 | 0.00462 | 39 | 0.8277 |
| **LGBM** | 0.8460 | 0.6953 | 0.9134 | 0.8087 | 0.1046 | 0.0208 | 2.399 | 0.01096 | 22 | 0.7485 |
| **SVM** | 0.8515 | 0.7106 | 0.9139 | 0.8146 | 0.1030 | 0.0135 | 378.247 | 2.68311 | 39 | 0.8417 |
| **MLP** | 0.8030 | 0.6376 | 0.8556 | 0.7208 | 0.1748 | 0.1640 | 127.389 | **0.00193** | 57 | 0.9479 |

## 3. Fairness, Repeated CV (50 Splits), Ablation & Proxy Audit
- **Held-Out Gender Fairness (`table05_fairness_heldout.csv`):** `LGBM` minimizes `Gender_Delta_DP` (`0.0006`) and `Gender_Delta_EO` (`0.0006`); `RF` minimizes `Gender_Delta_FPR` (`0.0001`). `ET` minimizes `Age_Delta_DP` (`0.0009`), `HGB` minimizes `Age_Delta_EO` (`0.0011`), and `LGBM` minimizes `Age_Delta_FPR` (`0.0016`).
- **Repeated 5-Fold × 10-Repeat CV (`table03_repeated_cv.csv` & `cv_split_mcda_summary.csv`):** `LR` maintains top `ROC_AUC` (`0.9199 ± 0.0032`); split-wise Balanced MCDA yields `GB` (`2.50 ± 1.30`, `28.0%` Rank 1) and `LGBM` (`2.50 ± 1.27`, `26.0%` Rank 1) ahead of `HGB` (`2.62`) and `LR` (`3.14`); agreement with held-out Balanced MCDA is Spearman `0.8296` / Kendall `0.6818`.
- **Protected-Attribute Ablation (`table07_xgb_gender_ablation.csv`, `table08_repeated_cv_no_protected.csv`, `ablation_all10_comparison.csv`):**
  - Dropping `gender` in XGBoost across 50 CV splits shifts `Gender_Delta_EO` from `0.0204` to `0.0170` (`-0.0034`) and `ROC_AUC` from `0.9015` to `0.9021` (`+0.0006`).
  - Dropping both `gender` and `age` across all 10 models preserves high 50-split `ROC_AUC` (`LR` `0.9199 -> 0.9199`, `LGBM` `0.9119 -> 0.9119`, `GB` `0.9052 -> 0.9052`), while non-zero disparities remain (`LR` Gender DP `0.0077`, Age DP `0.0190`; `LGBM` Gender DP `0.0067`, Age DP `0.0179`), explained by proxy associations led by `weekend_to_weekday_social_ratio` (`MutualInfo_Gender = 0.41034`).

## 4. 14-Criterion MCDA, Sensitivity & Gains Over Baselines
- **Primary Balanced MCDA (`tau = 0.50`, `table11_mcda_balanced_ranks.csv`):** `#1 LR (Mean Rank 1.25; WSM/TOPSIS/VIKOR/PROM = 1/2/1/1)`, `#2 HGB (2.75)`, `#3 LGBM (3.00)`, `#4 GB (4.00)`, `#5 ET (4.75)`, `#6 RF (5.75)`, `#7 XGB (7.00)`, `#8 SVM (8.25)`, `#9 MLP (9.00)`, `#10 DT (9.25)`. Borda ranks match 1–10 identically.
- **Scenario & Preference Sensitivity (`mcda_all_scenarios_ranks.csv`, `promethee_sensitivity.csv`):** `LR` ranks #1 in Balanced, Performance-first, Fairness-first, and Efficiency-first; `GB` leads Explanation-first; PROMETHEE Usual and Threshold modes both place `LR` at #1.
- **Threshold Trajectory (`table14_threshold_mcda_leaders.csv`):** `tau = 0.30 -> GB`, `tau = 0.40 -> HGB`, `tau in {0.50, 0.60, 0.70} -> LR`.
- **Monte Carlo 10,000 Dirichlet Draws (`table13_mcda_rank1_frequencies.csv`):** Consensus Rank-1 frequencies are `LGBM` (`36.72%`), `HGB` (`25.17%`), `LR` (`24.51%`), `GB` (`18.80%`), and `ET` (`5.10%`).
- **Reduced 8-Criterion Sensitivity (`table16_reduced8_sensitivity.csv`):** Top-5 consensus rankings (`LR=1, HGB=2, LGBM=3, GB=4, ET=5`) remain invariant (`Change = 0`).
- **Gain vs. Baselines:** Compared to internal Decision Tree (`0.6823` AUC, `0.4199` PR-AUC, `0.2562` Brier) and Random Forest (`0.8808` AUC, `0.5904` F1) baselines, top model `LR` improves ROC-AUC by `+23.83 pp` / `+3.97 pp`, PR-AUC by `+40.61 pp` / `+7.61 pp`, and reduces Brier by `-61.0%` vs. DT; compared to Olabanjo et al. (2026) on UCI Credit Card (`0.7808` best ROC-AUC, `0.5525` best PR-AUC, `0.4809` best F1), our gig-worker implementation achieves `+13.98 pp` ROC-AUC, `+27.35 pp` PR-AUC, and `+24.46 pp` F1.

## 5. Delivered Files
- **30-Page Project Report (Word & PDF):** `DTU_Alternative_Credit_Scoring_Project_Report.docx`, `DTU_Alternative_Credit_Scoring_Project_Report.pdf`
- **All Quantitative CSV Tables:** `outputs/tables/*.csv`
- **All Publication Figures:** `outputs/figures/*.png` (including core EDA outputs `fig02`, `fig03`, `fig04`)
