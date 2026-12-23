# Explainable and Fairness-Aware Credit Scoring (MCDA Framework)

Implementation of the multi-criteria decision-making (MCDA) model-selection framework from:

> Olabanjo, O., Owunwanne, D., & Idemudia, E. (2026). *Explainable and Fairness-Aware Credit Scoring: A Multi-Criteria Decision Framework for Machine Learning Model Selection*. IEEE Access, Vol. 14, pp. 172821–172848.

Adapted and executed end-to-end on `gig_worker_credit_scoring_30000-v2.csv` ($N = 30{,}000$).

## Prerequisites & Setup

A local Python virtual environment (`.venv`) is pre-configured in this folder with all required packages (`requirements.txt`). To recreate it from scratch:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the Pipeline

Execute all 7 stages (EDA, primary 80:20 evaluation & bootstrap, timing & standardized SHAP, 50-split repeated CV, protected-attribute ablation & proxy analysis, 14-criterion MCDA & sensitivity analyses, and figure generation):

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```

Or run specific stages selectively:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --stages 1,2,3,6
```

## Project Structure

- `src/config.py`: Model hyperparameters (Table 1), MCDA criteria, weighting scenarios, thresholds, and age cutoffs.
- `src/data_prep.py`: Leakage removal (`loan_approved`, `gig_credit_score`, IDs, duplicate `phone_os`, discretized `age_group`), category normalization, leak-free preprocessing pipelines, and 10 classifier definitions.
- `src/metrics.py`: Predictive metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC), calibration diagnostics (Brier score, ECE), gender/age fairness metrics (DP, EO, FPR, EOD), and 2,000-resample stratified bootstrap confidence intervals.
- `src/mcda.py`: WSM, TOPSIS, VIKOR, PROMETHEE II (linear, usual, threshold), mean-rank consensus & Borda aggregation, and 10,000-draw Dirichlet Monte Carlo weight sensitivity.
- `src/plotting.py`: Publication figures mirroring Figures 2–9 of the paper plus calibration curves and Monte Carlo rank-acceptability heatmaps.
- `run_pipeline.py`: End-to-end pipeline orchestrator saving all tables (`outputs/tables/`), figures (`outputs/figures/`), checkpoints (`outputs/checkpoints/`), and analysis report (`outputs/REPORT.md`).
