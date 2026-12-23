"""Configuration constants aligned with Olabanjo et al. (2026) MCDA framework."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "gig_worker_credit_scoring_30000-v2.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"

RANDOM_STATE = 42

MODEL_ORDER = ["LR", "DT", "RF", "ET", "GB", "HGB", "XGB", "LGBM", "SVM", "MLP"]
SCALE_SENSITIVE_MODELS = {"LR", "SVM", "MLP"}

# Columns excluded from modeling: identifiers, target, direct target leaks, and exact duplicate
DROP_COLUMNS = [
    "user_id",
    "source_worker_template_id",
    "age_group",       # discretized duplicate of continuous `age`
    "phone_os",        # exact 1:1 duplicate of `upi_device_type`
    "gig_credit_score",  # target leak (score < 534 deterministically implies default_flag == 1)
    "loan_approved",     # direct target leak (= 1 - default_flag)
    "default_flag",      # binary target Y
]

TARGET_COL = "default_flag"
GENDER_COL = "gender"
AGE_COL = "age"

# Primary operational demographic dichotomizations
# Gender: Female vs Male (99.7% of dataset; Non Binary n=89 audited descriptively)
# Age: < 30 vs >= 30 (median split for gig workers aged 19-40; sensitivity tested over {26, 28, 30, 32, 35})
PRIMARY_AGE_CUTOFF = 30
AGE_CUTOFFS = [26, 28, 30, 32, 35]

# Operating classification thresholds
PRIMARY_THRESHOLD = 0.50
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

# 14 MCDA criteria and dimension mapping
CRITERIA_14 = [
    "Accuracy",
    "F1",
    "ROC_AUC",
    "PR_AUC",
    "Gender_DP",
    "Gender_EO",
    "Gender_FPR",
    "Age_DP",
    "Age_EO",
    "Age_FPR",
    "K90",
    "H_SHAP",
    "T_train",
    "T_infer",
]

CRITERIA_8 = [
    "F1",
    "ROC_AUC",
    "Gender_DP",
    "Gender_EO",
    "Age_DP",
    "Age_EO",
    "K90",
    "T_train",
]

CRITERION_DIMENSION = {
    "Accuracy": "Perf",
    "F1": "Perf",
    "ROC_AUC": "Perf",
    "PR_AUC": "Perf",
    "Gender_DP": "GenderFair",
    "Gender_EO": "GenderFair",
    "Gender_FPR": "GenderFair",
    "Age_DP": "AgeFair",
    "Age_EO": "AgeFair",
    "Age_FPR": "AgeFair",
    "K90": "Expl",
    "H_SHAP": "Expl",
    "T_train": "Eff",
    "T_infer": "Eff",
}

BENEFIT_CRITERIA = {"Accuracy", "F1", "ROC_AUC", "PR_AUC"}

DIMENSION_ORDER = ["Perf", "GenderFair", "AgeFair", "Expl", "Eff"]

# Five named decision-priority scenarios (Eq. 60, Table 12)
WEIGHT_SCENARIOS = {
    "Balanced": (0.35, 0.20, 0.20, 0.15, 0.10),
    "Performance-first": (0.60, 0.10, 0.10, 0.10, 0.10),
    "Fairness-first": (0.25, 0.275, 0.275, 0.10, 0.10),
    "Explanation-first": (0.25, 0.15, 0.15, 0.35, 0.10),
    "Efficiency-first": (0.30, 0.15, 0.15, 0.10, 0.30),
}

# Experimental protocol parameters
TEST_SIZE = 0.20
BOOTSTRAP_N = 2000
CV_SPLITS = 5
CV_REPEATS = 10          # 50 total evaluations per model
MONTE_CARLO_N = 10000

# Standardized SHAP PermutationExplainer parameters
SHAP_BG_SAMPLES = 100
SHAP_EVAL_SAMPLES = 200
SHAP_SEED = 42

# Computational timing protocol
TRAIN_TIMING_REPEATS = 3
INFER_WARMUP_REPEATS = 5
INFER_TIMING_REPEATS = 20
