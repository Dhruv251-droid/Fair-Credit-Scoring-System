"""End-to-end execution of Olabanjo et al. (2026) Explainable & Fairness-Aware MCDA Framework
on the Gig Worker Credit Scoring Dataset (n = 30,000).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
import warnings

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, pointbiserialr, spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AGE_CUTOFFS,
    BOOTSTRAP_N,
    CHECKPOINTS_DIR,
    CRITERIA_8,
    CRITERIA_14,
    CV_REPEATS,
    CV_SPLITS,
    FIGURES_DIR,
    INFER_TIMING_REPEATS,
    INFER_WARMUP_REPEATS,
    MODEL_ORDER,
    MONTE_CARLO_N,
    OUTPUT_DIR,
    PRIMARY_AGE_CUTOFF,
    PRIMARY_THRESHOLD,
    RANDOM_STATE,
    SCALE_SENSITIVE_MODELS,
    SHAP_BG_SAMPLES,
    SHAP_EVAL_SAMPLES,
    SHAP_SEED,
    TABLES_DIR,
    TEST_SIZE,
    THRESHOLDS,
    TRAIN_TIMING_REPEATS,
    WEIGHT_SCENARIOS,
)
from src.data_prep import (
    PreparedDataset,
    load_and_prepare_dataset,
    make_classifier,
    subset_features,
)
from src.mcda import evaluate_mcda, run_monte_carlo_weights
from src.metrics import (
    bootstrap_fairness_ci,
    compute_binary_fairness,
    compute_fairness_bundle,
    compute_multigroup_max_gap,
    compute_predictive_metrics,
)
from src.plotting import (
    plot_calibration_curves,
    plot_correlation_heatmap,
    plot_eda_distributions,
    plot_fairness_ablation_proxy,
    plot_mcda_rank_acceptability,
    plot_operating_sensitivity,
    plot_performance_calibration_efficiency,
    plot_shap_complexity,
    plot_target_distribution,
    plot_threshold_mcda_trajectories,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def ensure_dirs() -> None:
    for d in [OUTPUT_DIR, TABLES_DIR, FIGURES_DIR, CHECKPOINTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


class FastTransformer:
    """Fast NumPy-only StandardScaler + OneHotEncoder wrapper matching ColumnTransformer outputs."""

    def __init__(self, num_idx: list[int], cat_idx: list[int], scale_numeric: bool):
        self.num_idx = num_idx
        self.cat_idx = cat_idx
        self.scale_numeric = scale_numeric
        self.scaler = StandardScaler() if (scale_numeric and len(num_idx) > 0) else None
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if len(cat_idx) > 0 else None

    def fit(self, X: np.ndarray) -> "FastTransformer":
        if self.scaler is not None:
            self.scaler.fit(X[:, self.num_idx])
        if self.ohe is not None:
            self.ohe.fit(X[:, self.cat_idx])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        parts = []
        if len(self.num_idx) > 0:
            xn = X[:, self.num_idx]
            if self.scaler is not None:
                xn = self.scaler.transform(xn)
            parts.append(xn)
        if self.ohe is not None:
            parts.append(self.ohe.transform(X[:, self.cat_idx]))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def fit_and_predict_single(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    num_idx: list[int],
    cat_idx: list[int],
    parallel_jobs: int = -1,
    svm_cache_mb: int = 500,
):
    scale = model_name in SCALE_SENSITIVE_MODELS
    xf = FastTransformer(num_idx, cat_idx, scale_numeric=scale)
    X_tr_enc = xf.fit_transform(X_train)
    X_te_enc = xf.transform(X_test)
    clf = make_classifier(model_name, parallel_jobs=parallel_jobs, svm_cache_mb=svm_cache_mb)
    clf.fit(X_tr_enc, y_train)
    y_prob = clf.predict_proba(X_te_enc)[:, 1]
    return clf, xf, y_prob


# ---------------------------------------------------------------------------
# STAGE 1: EDA & Preprocessing Summary
# ---------------------------------------------------------------------------
def stage1_eda(ds: PreparedDataset) -> None:
    print("[Stage 1] Running EDA & dataset preprocessing summary...")
    df = ds.df_clean
    summary = {
        "n_observations": int(len(df)),
        "n_raw_columns": int(df.shape[1]),
        "n_predictors_primary": int(len(ds.feature_names)),
        "n_numeric_predictors": int(len(ds.num_cols)),
        "n_categorical_predictors": int(len(ds.cat_cols)),
        "missing_values_total": int(df.isnull().sum().sum()),
        "default_count": int((ds.y == 1).sum()),
        "non_default_count": int((ds.y == 0).sum()),
        "default_rate": float((ds.y == 1).mean()),
        "primary_age_cutoff": PRIMARY_AGE_CUTOFF,
        "age_cutoffs": AGE_CUTOFFS,
        "gender_counts": pd.Series(ds.gender_raw).value_counts().to_dict(),
    }
    (CHECKPOINTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Full dataset protected group breakdown
    rows_full = []
    for g in ["Male", "Female", "Non Binary"]:
        m = ds.gender_raw == g
        rows_full.append({
            "Group": f"Gender = {g}",
            "N": int(m.sum()),
            "Default": int(ds.y[m].sum()),
            "Non_Default": int((1 - ds.y[m]).sum()),
            "Default_Rate": float(ds.y[m].mean()),
        })
    for label, m in [
        (f"Age < {PRIMARY_AGE_CUTOFF}", ds.age_raw < PRIMARY_AGE_CUTOFF),
        (f"Age >= {PRIMARY_AGE_CUTOFF}", ds.age_raw >= PRIMARY_AGE_CUTOFF),
        ("Age < 35", ds.age_raw < 35),
        ("Age >= 35", ds.age_raw >= 35),
    ]:
        rows_full.append({
            "Group": label,
            "N": int(m.sum()),
            "Default": int(ds.y[m].sum()),
            "Non_Default": int((1 - ds.y[m]).sum()),
            "Default_Rate": float(ds.y[m].mean()),
        })
    pd.DataFrame(rows_full).to_csv(TABLES_DIR / "protected_groups_full_dataset.csv", index=False)

    plot_target_distribution(ds.y, FIGURES_DIR / "fig02_target_distribution.png")
    plot_eda_distributions(df, FIGURES_DIR / "fig03_eda_distributions.png")
    plot_correlation_heatmap(df, FIGURES_DIR / "fig04_correlation_matrix.png")
    print("[Stage 1] Completed.")


# ---------------------------------------------------------------------------
# STAGE 2: Primary 80:20 Training, Held-Out Evaluation, Fairness, Bootstrap, Sensitivity
# ---------------------------------------------------------------------------
def stage2_primary_eval(ds: PreparedDataset) -> None:
    print("[Stage 2] Fitting 10 primary models (80:20 stratified split, seed=42)...")
    idx_all = np.arange(len(ds.y))
    idx_tr, idx_te = train_test_split(idx_all, test_size=TEST_SIZE, stratify=ds.y, random_state=RANDOM_STATE)
    X_train, X_test = ds.X[idx_tr], ds.X[idx_te]
    y_train, y_test = ds.y[idx_tr], ds.y[idx_te]
    gender_te = ds.gender_raw[idx_te]
    age_te = ds.age_raw[idx_te]

    probs_test: dict[str, np.ndarray] = {}
    perf_rows = []
    fair_rows = []

    for m in MODEL_ORDER:
        t0 = time.perf_counter()
        _, _, y_prob = fit_and_predict_single(m, X_train, y_train, X_test, ds.num_idx, ds.cat_idx, parallel_jobs=-1)
        dt = time.perf_counter() - t0
        probs_test[m] = y_prob

        pm = compute_predictive_metrics(y_test, y_prob, threshold=PRIMARY_THRESHOLD, include_calibration=True)
        pm["Model"] = m
        perf_rows.append(pm)

        fm = compute_fairness_bundle(
            y_test, y_prob, gender_te, age_te, age_cutoff=PRIMARY_AGE_CUTOFF, threshold=PRIMARY_THRESHOLD
        )
        mg = compute_multigroup_max_gap(y_test, (y_prob >= PRIMARY_THRESHOLD).astype(np.int64), gender_te)
        fm.update(mg)
        fm["Model"] = m
        fair_rows.append(fm)
        print(f"  {m:5s}: AUC={pm['ROC_AUC']:.4f}, PR-AUC={pm['PR_AUC']:.4f}, F1={pm['F1']:.4f}, Acc={pm['Accuracy']:.4f} ({dt:.1f}s)")

    # Save held-out split indices and probabilities
    np.savez(
        CHECKPOINTS_DIR / "primary_heldout_preds.npz",
        idx_tr=idx_tr,
        idx_te=idx_te,
        y_test=y_test,
        gender_te=gender_te,
        age_te=age_te,
        **{f"prob_{m}": probs_test[m] for m in MODEL_ORDER},
    )

    perf_df = pd.DataFrame(perf_rows)[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Brier", "ECE"]]
    perf_df.to_csv(TABLES_DIR / "table02_predictive_calibration.csv", index=False)

    fair_cols = [
        "Model",
        "Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR", "Gender_Delta_EOD",
        "Gender_D_DP", "Gender_D_EO", "Gender_D_FPR",
        "Multi_Delta_DP", "Multi_Delta_EO", "Multi_Delta_FPR", "Multi_Delta_EOD",
        "Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR", "Age_Delta_EOD",
        "Age_D_DP", "Age_D_EO", "Age_D_FPR",
    ]
    fair_df = pd.DataFrame(fair_rows)[fair_cols]
    fair_df.to_csv(TABLES_DIR / "table05_fairness_heldout.csv", index=False)

    # Table 6: Protected group composition of held-out test set
    rows_te = []
    for g in ["Male", "Female", "Non Binary"]:
        mg = gender_te == g
        rows_te.append({
            "Group": f"Gender = {g}",
            "N": int(mg.sum()),
            "Default": int(y_test[mg].sum()),
            "Non_Default": int((1 - y_test[mg]).sum()),
            "Default_Rate": float(y_test[mg].mean()),
        })
    for label, ma in [
        (f"Age < {PRIMARY_AGE_CUTOFF}", age_te < PRIMARY_AGE_CUTOFF),
        (f"Age >= {PRIMARY_AGE_CUTOFF}", age_te >= PRIMARY_AGE_CUTOFF),
        ("Age < 35", age_te < 35),
        ("Age >= 35", age_te >= 35),
    ]:
        rows_te.append({
            "Group": label,
            "N": int(ma.sum()),
            "Default": int(y_test[ma].sum()),
            "Non_Default": int((1 - y_test[ma]).sum()),
            "Default_Rate": float(y_test[ma].mean()),
        })
    pd.DataFrame(rows_te).to_csv(TABLES_DIR / "table06_protected_group_composition.csv", index=False)

    # Bootstrap uncertainty (B = 2000)
    print(f"[Stage 2] Computing stratified bootstrap CIs (B={BOOTSTRAP_N})...")
    boot_df = bootstrap_fairness_ci(
        y_test,
        probs_test,
        gender_te,
        age_te,
        age_cutoff=PRIMARY_AGE_CUTOFF,
        threshold=PRIMARY_THRESHOLD,
        n_bootstrap=BOOTSTRAP_N,
        seed=RANDOM_STATE,
    )
    boot_df.to_csv(TABLES_DIR / "bootstrap_fairness_ci_2000.csv", index=False)

    # Threshold sensitivity across tau in {0.30, 0.40, 0.50, 0.60, 0.70}
    thresh_rows = []
    for tau in THRESHOLDS:
        for m in MODEL_ORDER:
            pm = compute_predictive_metrics(y_test, probs_test[m], threshold=tau, include_calibration=False)
            fm = compute_fairness_bundle(
                y_test, probs_test[m], gender_te, age_te, age_cutoff=PRIMARY_AGE_CUTOFF, threshold=tau
            )
            row = {"Threshold": tau, "Model": m}
            row.update(pm)
            row.update(fm)
            thresh_rows.append(row)
    pd.DataFrame(thresh_rows).to_csv(TABLES_DIR / "threshold_metrics_all.csv", index=False)

    # Age cutoff sensitivity across c in {26, 28, 30, 32, 35}
    age_rows = []
    for c in AGE_CUTOFFS:
        for m in MODEL_ORDER:
            y_pred = (probs_test[m] >= PRIMARY_THRESHOLD).astype(np.int64)
            af = compute_binary_fairness(y_test, y_pred, group_b_mask=(age_te >= c), group_a_mask=(age_te < c))
            age_rows.append({
                "Cutoff": c,
                "Model": m,
                "N_Below": int((age_te < c).sum()),
                "N_AtOrAbove": int((age_te >= c).sum()),
                "Age_Delta_DP": af["Delta_DP"],
                "Age_Delta_EO": af["Delta_EO"],
                "Age_Delta_FPR": af["Delta_FPR"],
                "Age_Delta_EOD": af["Delta_EOD"],
            })
    pd.DataFrame(age_rows).to_csv(TABLES_DIR / "age_cutoff_sensitivity.csv", index=False)
    print("[Stage 2] Completed.")


# ---------------------------------------------------------------------------
# STAGE 3: Timing Protocol & Standardized Model-Agnostic SHAP
# ---------------------------------------------------------------------------
def _compute_shap_metrics_for_model(
    model_name: str,
    clf,
    xf: FastTransformer,
    bg_arr: np.ndarray,
    ev_arr: np.ndarray,
    n_features: int,
) -> np.ndarray:
    max_evals = 2 * n_features + 1

    def pred_fn(arr):
        return clf.predict_proba(xf.transform(arr))[:, 1]

    if model_name == "SVM":
        # Parallelize across 10 workers for SVM to keep runtime tractable while using exact same protocol
        def _run_chunk(chunk):
            masker = shap.maskers.Independent(bg_arr, max_samples=SHAP_BG_SAMPLES)
            expl = shap.PermutationExplainer(pred_fn, masker, seed=SHAP_SEED)
            return expl(chunk, max_evals=max_evals, silent=True).values

        chunks = np.array_split(ev_arr, 10)
        parts = Parallel(n_jobs=10)(delayed(_run_chunk)(c) for c in chunks)
        return np.vstack(parts)
    else:
        masker = shap.maskers.Independent(bg_arr, max_samples=SHAP_BG_SAMPLES)
        expl = shap.PermutationExplainer(pred_fn, masker, seed=SHAP_SEED)
        return expl(ev_arr, max_evals=max_evals, silent=True).values


def summarize_shap_attributions(
    shap_values_by_model: dict[str, np.ndarray],
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute K90, normalized SHAP entropy (Eqs. 19-22), and normalized global shares."""
    summary_rows = []
    share_dict = {}
    M = len(feature_names)
    for m in MODEL_ORDER:
        sv = shap_values_by_model[m]
        imp = np.mean(np.abs(sv), axis=0)
        total = imp.sum()
        shares = imp / total if total > 0 else np.ones(M) / M
        share_dict[m] = shares

        order = np.argsort(shares)[::-1]
        sorted_shares = shares[order]
        cum_shares = np.cumsum(sorted_shares)
        k90 = int(np.searchsorted(cum_shares, 0.90, side="left") + 1)
        k90 = min(k90, M)

        nz = shares[shares > 0]
        h_shap = float(-np.sum(nz * np.log(nz)) / np.log(M))

        top_feat = feature_names[int(order[0])]
        top_share = float(sorted_shares[0])

        # Also track protected attribute ranks if present
        rank_map = {feature_names[idx]: r + 1 for r, idx in enumerate(order)}
        summary_rows.append({
            "Model": m,
            "K90": k90,
            "H_SHAP": h_shap,
            "Top1_Feature": top_feat,
            "Top1_Share": top_share,
            "Gender_SHAP_Rank": rank_map.get("gender", np.nan),
            "Age_SHAP_Rank": rank_map.get("age", np.nan),
        })

    summary_df = pd.DataFrame(summary_rows)
    shares_df = pd.DataFrame(share_dict, index=feature_names)
    return summary_df, shares_df


def stage3_timing_and_shap(ds: PreparedDataset) -> None:
    print("[Stage 3] Running repeated computational efficiency timing & standardized SHAP...")
    saved = np.load(CHECKPOINTS_DIR / "primary_heldout_preds.npz", allow_pickle=True)
    idx_tr, idx_te = saved["idx_tr"], saved["idx_te"]
    X_train, X_test = ds.X[idx_tr], ds.X[idx_te]
    y_train = ds.y[idx_tr]

    # Record hardware & environment metadata
    env_meta = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "shap_version": shap.__version__,
        "train_timing_repeats": TRAIN_TIMING_REPEATS,
        "infer_warmup_repeats": INFER_WARMUP_REPEATS,
        "infer_timing_repeats": INFER_TIMING_REPEATS,
        "shap_bg_samples": SHAP_BG_SAMPLES,
        "shap_eval_samples": SHAP_EVAL_SAMPLES,
        "shap_max_evals_per_row": 2 * len(ds.feature_names) + 1,
        "shap_seed": SHAP_SEED,
    }
    (CHECKPOINTS_DIR / "environment_metadata.json").write_text(json.dumps(env_meta, indent=2), encoding="utf-8")

    # 1. Repeated timing (sequentially for uncontended timing)
    timing_rows = []
    fitted_models = {}
    for m in MODEL_ORDER:
        train_times = []
        last_clf, last_xf = None, None
        scale = m in SCALE_SENSITIVE_MODELS
        for _ in range(TRAIN_TIMING_REPEATS):
            t0 = time.perf_counter()
            xf = FastTransformer(ds.num_idx, ds.cat_idx, scale_numeric=scale)
            X_tr_enc = xf.fit_transform(X_train)
            clf = make_classifier(m, parallel_jobs=-1)
            clf.fit(X_tr_enc, y_train)
            train_times.append(time.perf_counter() - t0)
            last_clf, last_xf = clf, xf

        fitted_models[m] = (last_clf, last_xf)

        # Inference warm-up + timed runs on full held-out batch
        for _ in range(INFER_WARMUP_REPEATS):
            _ = last_clf.predict_proba(last_xf.transform(X_test))[:, 1]

        infer_ms_obs = []
        n_test = len(X_test)
        for _ in range(INFER_TIMING_REPEATS):
            t0 = time.perf_counter()
            _ = last_clf.predict_proba(last_xf.transform(X_test))[:, 1]
            elapsed = time.perf_counter() - t0
            infer_ms_obs.append((elapsed * 1000.0) / n_test)

        row = {
            "Model": m,
            "Train_Median_s": float(np.median(train_times)),
            "Train_Mean_s": float(np.mean(train_times)),
            "Train_Std_s": float(np.std(train_times, ddof=1)) if len(train_times) > 1 else 0.0,
            "Infer_Median_ms_per_obs": float(np.median(infer_ms_obs)),
            "Infer_Mean_ms_per_obs": float(np.mean(infer_ms_obs)),
            "Infer_Std_ms_per_obs": float(np.std(infer_ms_obs, ddof=1)) if len(infer_ms_obs) > 1 else 0.0,
        }
        timing_rows.append(row)
        print(f"  Timing {m:5s}: Train_med={row['Train_Median_s']:.4f}s, Infer_med={row['Infer_Median_ms_per_obs']:.5f} ms/obs")

    pd.DataFrame(timing_rows).to_csv(TABLES_DIR / "table04_timing.csv", index=False)

    # 2. Standardized model-agnostic SHAP PermutationExplainer
    rng = np.random.RandomState(SHAP_SEED)
    bg_idx = rng.choice(len(X_train), size=SHAP_BG_SAMPLES, replace=False)
    ev_idx = rng.choice(len(X_test), size=SHAP_EVAL_SAMPLES, replace=False)
    bg_arr = X_train[bg_idx]
    ev_arr = X_test[ev_idx]

    shap_vals = {}
    for m in MODEL_ORDER:
        t0 = time.perf_counter()
        clf, xf = fitted_models[m]
        sv = _compute_shap_metrics_for_model(m, clf, xf, bg_arr, ev_arr, len(ds.feature_names))
        shap_vals[m] = sv
        print(f"  SHAP {m:5s}: done in {time.perf_counter() - t0:.2f}s")

    np.savez(
        CHECKPOINTS_DIR / "shap_primary_values.npz",
        bg_idx=bg_idx,
        ev_idx=ev_idx,
        feature_names=np.array(ds.feature_names),
        **{f"shap_{m}": shap_vals[m] for m in MODEL_ORDER},
    )
    shap_summary_df, shares_df = summarize_shap_attributions(shap_vals, ds.feature_names)
    shap_summary_df.to_csv(TABLES_DIR / "table09_shap_complexity.csv", index=False)
    shares_df.to_csv(TABLES_DIR / "shap_global_importance_shares.csv")
    print("[Stage 3] Completed.")


# ---------------------------------------------------------------------------
# STAGE 4: Repeated Stratified 5-Fold x 10-Repeat CV (50 Splits) + Split-wise MCDA
# ---------------------------------------------------------------------------
def _run_cv_fold_for_model(
    split_id: int,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    gender_raw: np.ndarray,
    age_raw: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    num_idx: list[int],
    cat_idx: list[int],
) -> dict[str, float]:
    # Parallel_jobs=1 inside parallel CV worker to avoid CPU oversubscription
    _, _, y_prob = fit_and_predict_single(
        model_name, X[tr_idx], y[tr_idx], X[te_idx], num_idx, cat_idx, parallel_jobs=1
    )
    pm = compute_predictive_metrics(y[te_idx], y_prob, threshold=PRIMARY_THRESHOLD, include_calibration=True)
    fm = compute_fairness_bundle(
        y[te_idx], y_prob, gender_raw[te_idx], age_raw[te_idx],
        age_cutoff=PRIMARY_AGE_CUTOFF, threshold=PRIMARY_THRESHOLD,
    )
    row = {"Split_ID": split_id, "Model": model_name}
    row.update(pm)
    row.update(fm)
    return row


def _cv_workers_for_model(model_name: str) -> int:
    if model_name == "SVM":
        return 4
    if model_name == "MLP":
        return 6
    if model_name == "GB":
        return 8
    return 10


def stage4_repeated_cv(ds: PreparedDataset) -> None:
    print(f"[Stage 4] Running Repeated Stratified {CV_SPLITS}-Fold x {CV_REPEATS}-Repeat CV (50 splits)...")
    rskf = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    splits = list(rskf.split(ds.X, ds.y))

    all_rows = []
    for m in MODEL_ORDER:
        ckpt_path = CHECKPOINTS_DIR / f"cv_50_{m}.csv"
        if ckpt_path.exists():
            df_m = pd.read_csv(ckpt_path)
            all_rows.extend(df_m.to_dict("records"))
            print(f"  CV {m:5s}: loaded cached {len(df_m)} splits (AUC={df_m['ROC_AUC'].mean():.4f}±{df_m['ROC_AUC'].std(ddof=1):.4f})")
            continue
        t0 = time.perf_counter()
        n_workers = _cv_workers_for_model(m)
        res = Parallel(n_jobs=n_workers)(
            delayed(_run_cv_fold_for_model)(
                split_id, m, ds.X, ds.y, ds.gender_raw, ds.age_raw, tr, te, ds.num_idx, ds.cat_idx
            )
            for split_id, (tr, te) in enumerate(splits)
        )
        df_m = pd.DataFrame(res)
        df_m.to_csv(ckpt_path, index=False)
        all_rows.extend(res)
        print(f"  CV {m:5s}: AUC={df_m['ROC_AUC'].mean():.4f}±{df_m['ROC_AUC'].std(ddof=1):.4f} ({time.perf_counter()-t0:.1f}s)")

    cv_df = pd.DataFrame(all_rows)
    cv_df.to_csv(CHECKPOINTS_DIR / "cv_50_all_models.csv", index=False)

    # Table 3 summary: mean ± std across 50 evaluations
    stat_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Brier", "ECE",
                 "Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR",
                 "Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR"]
    summary_rows = []
    for m in MODEL_ORDER:
        sub = cv_df[cv_df["Model"] == m]
        row = {"Model": m}
        for c in stat_cols:
            row[f"{c}_Mean"] = float(sub[c].mean())
            row[f"{c}_Std"] = float(sub[c].std(ddof=1))
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "table03_repeated_cv.csv", index=False)

    # Partial sampling-sensitivity MCDA across all 50 splits (fixed held-out SHAP + Timing)
    shap_df = pd.read_csv(TABLES_DIR / "table09_shap_complexity.csv").set_index("Model")
    timing_df = pd.read_csv(TABLES_DIR / "table04_timing.csv").set_index("Model")
    primary_mcda_path = TABLES_DIR / "table11_mcda_balanced_ranks.csv"
    primary_ranks = None
    if primary_mcda_path.exists():
        primary_ranks = pd.read_csv(primary_mcda_path).set_index("Model").loc[MODEL_ORDER, "Consensus_Rank"].to_numpy()

    fair_rename = {
        "Gender_Delta_DP": "Gender_DP",
        "Gender_Delta_EO": "Gender_EO",
        "Gender_Delta_FPR": "Gender_FPR",
        "Age_Delta_DP": "Age_DP",
        "Age_Delta_EO": "Age_EO",
        "Age_Delta_FPR": "Age_FPR",
    }
    split_ranks = []
    spearmans, kendalls = [], []
    for sid in range(len(splits)):
        sub = cv_df[cv_df["Split_ID"] == sid].set_index("Model").loc[MODEL_ORDER].rename(columns=fair_rename).copy()
        sub["K90"] = shap_df.loc[MODEL_ORDER, "K90"]
        sub["H_SHAP"] = shap_df.loc[MODEL_ORDER, "H_SHAP"]
        sub["T_train"] = timing_df.loc[MODEL_ORDER, "Train_Median_s"]
        sub["T_infer"] = timing_df.loc[MODEL_ORDER, "Infer_Median_ms_per_obs"]
        mcda_s = evaluate_mcda(sub, CRITERIA_14, WEIGHT_SCENARIOS["Balanced"]).set_index("Model").loc[MODEL_ORDER]
        for m in MODEL_ORDER:
            split_ranks.append({
                "Split_ID": sid,
                "Model": m,
                "Consensus_Rank": int(mcda_s.loc[m, "Consensus_Rank"]),
                "Mean_Rank": float(mcda_s.loc[m, "Mean_Rank"]),
            })
        if primary_ranks is not None:
            r_s = mcda_s["Consensus_Rank"].to_numpy()
            spearmans.append(float(spearmanr(primary_ranks, r_s).statistic))
            kendalls.append(float(kendalltau(primary_ranks, r_s).statistic))

    sr_df = pd.DataFrame(split_ranks)
    sr_df.to_csv(CHECKPOINTS_DIR / "cv_split_mcda_ranks.csv", index=False)

    mcda_cv_summary = []
    for m in MODEL_ORDER:
        vals = sr_df[sr_df["Model"] == m]["Consensus_Rank"].to_numpy()
        mcda_cv_summary.append({
            "Model": m,
            "Mean_Consensus_Rank": float(vals.mean()),
            "Std_Consensus_Rank": float(vals.std(ddof=1)),
            "Min_Rank": int(vals.min()),
            "Max_Rank": int(vals.max()),
            "Rank1_Count": int((vals == 1).sum()),
            "Rank1_Pct": float((vals == 1).mean() * 100.0),
        })
    pd.DataFrame(mcda_cv_summary).sort_values("Mean_Consensus_Rank").to_csv(
        TABLES_DIR / "cv_split_mcda_summary.csv", index=False
    )
    if spearmans:
        corr_info = {
            "mean_spearman_with_primary": float(np.mean(spearmans)),
            "mean_kendall_with_primary": float(np.mean(kendalls)),
        }
        (CHECKPOINTS_DIR / "cv_mcda_agreement.json").write_text(json.dumps(corr_info, indent=2), encoding="utf-8")
    print("[Stage 4] Completed.")


# ---------------------------------------------------------------------------
# STAGE 5: Protected-Attribute Ablation & Quantitative Proxy Analysis
# ---------------------------------------------------------------------------
def stage5_ablation_and_proxy(ds: PreparedDataset) -> None:
    print("[Stage 5] Running quantitative proxy analysis & protected-attribute ablation...")

    # --- 1. Quantitative Proxy Analysis (point-biserial, Spearman, mutual information with Gender) ---
    proxy_path = TABLES_DIR / "proxy_analysis_gender.csv"
    if not proxy_path.exists():
        print("  Running quantitative proxy analysis...")
        fm_mask = np.isin(ds.gender_raw, ["Female", "Male"])
        gender_bin = (ds.gender_raw[fm_mask] == "Female").astype(np.int64)
        X_fm = ds.X[fm_mask]
        age_bin = (ds.age_raw >= PRIMARY_AGE_CUTOFF).astype(np.int64)

        proxy_rows = []
        for j, feat in enumerate(ds.feature_names):
            if feat != "gender":
                col_fm = X_fm[:, j]
                pb_r, _ = pointbiserialr(gender_bin, col_fm)
                sp_r, _ = spearmanr(gender_bin, col_fm)
                mi_g = mutual_info_classif(col_fm.reshape(-1, 1), gender_bin, discrete_features=(feat in ds.cat_cols), random_state=RANDOM_STATE)[0]
            else:
                pb_r, sp_r, mi_g = np.nan, np.nan, np.nan

            if feat != "age":
                col_all = ds.X[:, j]
                sp_age, _ = spearmanr(ds.age_raw, col_all)
                mi_age = mutual_info_classif(col_all.reshape(-1, 1), age_bin, discrete_features=(feat in ds.cat_cols), random_state=RANDOM_STATE)[0]
            else:
                sp_age, mi_age = np.nan, np.nan

            if feat != "gender":
                proxy_rows.append({
                    "Feature": feat,
                    "PointBiserial_Gender": float(pb_r),
                    "Abs_PointBiserial": float(abs(pb_r)),
                    "Spearman_Gender": float(sp_r),
                    "Abs_Spearman_Gender": float(abs(sp_r)),
                    "MutualInfo_Gender": float(mi_g),
                    "Spearman_Age": float(sp_age) if not np.isnan(sp_age) else np.nan,
                    "MutualInfo_AgeGroup": float(mi_age) if not np.isnan(mi_age) else np.nan,
                })

        proxy_df = pd.DataFrame(proxy_rows).sort_values("MutualInfo_Gender", ascending=False).reset_index(drop=True)
        proxy_df.to_csv(proxy_path, index=False)
        print("  Quantitative proxy analysis completed.")

    # --- 2. Ablation Exp 1: XGBoost without `gender` across exact same 50 CV splits (Table 7) ---
    rskf = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    splits = list(rskf.split(ds.X, ds.y))
    xgb_full = pd.read_csv(CHECKPOINTS_DIR / "cv_50_XGB.csv") if (CHECKPOINTS_DIR / "cv_50_XGB.csv").exists() else pd.read_csv(CHECKPOINTS_DIR / "cv_50_all_models.csv")
    xgb_full = xgb_full[xgb_full["Model"] == "XGB"].sort_values("Split_ID").reset_index(drop=True)

    t7_path = TABLES_DIR / "table07_xgb_gender_ablation.csv"
    if not t7_path.exists():
        X_nogender, names_ng, num_ng, cat_ng = subset_features(ds, ["gender"])
        xgb_ng_rows = Parallel(n_jobs=10)(
            delayed(_run_cv_fold_for_model)(
                sid, "XGB", X_nogender, ds.y, ds.gender_raw, ds.age_raw, tr, te, num_ng, cat_ng
            )
            for sid, (tr, te) in enumerate(splits)
        )
        xgb_ng = pd.DataFrame(xgb_ng_rows).sort_values("Split_ID").reset_index(drop=True)
        xgb_ng.to_csv(CHECKPOINTS_DIR / "cv_50_xgb_nogender.csv", index=False)

        paired_measures = [
            "Accuracy", "F1", "ROC_AUC", "PR_AUC", "Brier", "ECE",
            "Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR",
            "Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR",
        ]
        abl1_rows = []
        for meas in paired_measures:
            diff = xgb_ng[meas].to_numpy() - xgb_full[meas].to_numpy()
            ci_lo, ci_hi = np.percentile(diff, [2.5, 97.5])
            abl1_rows.append({
                "Measure": meas,
                "Full_Mean": float(xgb_full[meas].mean()),
                "Ablated_Mean": float(xgb_ng[meas].mean()),
                "Mean_Change": float(diff.mean()),
                "CI_95_Low": float(ci_lo),
                "CI_95_High": float(ci_hi),
            })
        pd.DataFrame(abl1_rows).to_csv(t7_path, index=False)
        print("  Ablation 1 (XGBoost without gender across 50 CV splits) completed.")

    # --- 3. Ablation Exp 2: All 10 models without `gender` AND `age` (80:20 MCDA + Repeated CV) ---
    X_no_pa, names_npa, num_npa, cat_npa = subset_features(ds, ["gender", "age"])
    saved = np.load(CHECKPOINTS_DIR / "primary_heldout_preds.npz", allow_pickle=True)
    idx_tr, idx_te = saved["idx_tr"], saved["idx_te"]
    X_tr_npa, X_te_npa = X_no_pa[idx_tr], X_no_pa[idx_te]
    y_train, y_test = ds.y[idx_tr], ds.y[idx_te]
    gender_te, age_te = ds.gender_raw[idx_te], ds.age_raw[idx_te]

    rng = np.random.RandomState(SHAP_SEED)
    bg_idx = rng.choice(len(X_tr_npa), size=SHAP_BG_SAMPLES, replace=False)
    ev_idx = rng.choice(len(X_te_npa), size=SHAP_EVAL_SAMPLES, replace=False)
    bg_npa, ev_npa = X_tr_npa[bg_idx], X_te_npa[ev_idx]

    primary_perf = pd.read_csv(TABLES_DIR / "table02_predictive_calibration.csv").set_index("Model")
    primary_fair = pd.read_csv(TABLES_DIR / "table05_fairness_heldout.csv").set_index("Model")

    npa_matrix_rows = []
    npa_cmp_rows = []
    for m in MODEL_ORDER:
        ckpt_m = CHECKPOINTS_DIR / f"abl2_heldout_{m}.json"
        if ckpt_m.exists():
            saved_m = json.loads(ckpt_m.read_text(encoding="utf-8"))
            npa_matrix_rows.append(saved_m["matrix_row"])
            npa_cmp_rows.append(saved_m["cmp_row"])
            print(f"  Restricted {m:5s}: loaded cached heldout ablation")
            continue

        t0 = time.perf_counter()
        clf, xf, y_prob = fit_and_predict_single(m, X_tr_npa, y_train, X_te_npa, num_npa, cat_npa, parallel_jobs=-1)
        t_train = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        _ = clf.predict_proba(xf.transform(X_te_npa))[:, 1]
        t_infer = ((time.perf_counter() - t_inf0) * 1000.0) / len(X_te_npa)

        sv = _compute_shap_metrics_for_model(m, clf, xf, bg_npa, ev_npa, len(names_npa))
        imp = np.mean(np.abs(sv), axis=0)
        shares = imp / imp.sum()
        sorted_s = np.sort(shares)[::-1]
        k90 = int(min(np.searchsorted(np.cumsum(sorted_s), 0.90, side="left") + 1, len(names_npa)))
        nz = shares[shares > 0]
        h_shap = float(-np.sum(nz * np.log(nz)) / np.log(len(names_npa)))

        pm = compute_predictive_metrics(y_test, y_prob, threshold=PRIMARY_THRESHOLD, include_calibration=True)
        fm = compute_fairness_bundle(
            y_test, y_prob, gender_te, age_te, age_cutoff=PRIMARY_AGE_CUTOFF, threshold=PRIMARY_THRESHOLD
        )

        row_m = {"Model": m, "K90": k90, "H_SHAP": h_shap, "T_train": t_train, "T_infer": t_infer}
        row_m.update(pm)
        row_m.update(fm)
        npa_matrix_rows.append(row_m)

        cmp_row = {
            "Model": m,
            "Full_AUC": float(primary_perf.loc[m, "ROC_AUC"]),
            "Restricted_AUC": pm["ROC_AUC"],
            "Full_Gender_DP": float(primary_fair.loc[m, "Gender_Delta_DP"]),
            "Restricted_Gender_DP": fm["Gender_Delta_DP"],
            "Full_Age_DP": float(primary_fair.loc[m, "Age_Delta_DP"]),
            "Restricted_Age_DP": fm["Age_Delta_DP"],
        }
        npa_cmp_rows.append(cmp_row)
        ckpt_m.write_text(json.dumps({"matrix_row": row_m, "cmp_row": cmp_row}, indent=2), encoding="utf-8")
        print(f"  Restricted {m:5s}: AUC={pm['ROC_AUC']:.4f}, Gender_DP={fm['Gender_Delta_DP']:.4f}, Age_DP={fm['Age_Delta_DP']:.4f}")

    npa_df = pd.DataFrame(npa_matrix_rows).set_index("Model").loc[MODEL_ORDER]
    npa_df.to_csv(TABLES_DIR / "ablation_all10_heldout_metrics.csv")
    npa_for_mcda = npa_df.rename(columns={
        "Gender_Delta_DP": "Gender_DP",
        "Gender_Delta_EO": "Gender_EO",
        "Gender_Delta_FPR": "Gender_FPR",
        "Age_Delta_DP": "Age_DP",
        "Age_Delta_EO": "Age_EO",
        "Age_Delta_FPR": "Age_FPR",
    })
    npa_mcda = evaluate_mcda(npa_for_mcda, CRITERIA_14, WEIGHT_SCENARIOS["Balanced"])
    npa_mcda.to_csv(TABLES_DIR / "ablation_all10_heldout_mcda.csv", index=False)
    pd.DataFrame(npa_cmp_rows).to_csv(TABLES_DIR / "ablation_all10_comparison.csv", index=False)

    # Repeated-CV for Ablation 2 (Table 8: 5-fold x 10-repeat without gender & age)
    print("  Running Repeated CV (50 splits) for Ablation 2 (without gender & age, Table 8)...")
    abl2_cv_rows = []
    for m in MODEL_ORDER:
        ckpt_cv = CHECKPOINTS_DIR / f"abl2_cv50_{m}.csv"
        if ckpt_cv.exists():
            df_m = pd.read_csv(ckpt_cv)
            abl2_cv_rows.extend(df_m.to_dict("records"))
            print(f"  Abl2 CV {m:5s}: loaded cached {len(df_m)} splits")
            continue
        t0 = time.perf_counter()
        n_workers = _cv_workers_for_model(m)
        res = Parallel(n_jobs=n_workers)(
            delayed(_run_cv_fold_for_model)(
                sid, m, X_no_pa, ds.y, ds.gender_raw, ds.age_raw, tr, te, num_npa, cat_npa
            )
            for sid, (tr, te) in enumerate(splits)
        )
        df_m = pd.DataFrame(res)
        df_m.to_csv(ckpt_cv, index=False)
        abl2_cv_rows.extend(res)
        print(f"  Abl2 CV {m:5s}: done in {time.perf_counter()-t0:.1f}s")
    abl2_cv_df = pd.DataFrame(abl2_cv_rows)
    abl2_cv_df.to_csv(CHECKPOINTS_DIR / "cv_50_ablation_no_protected.csv", index=False)

    t8_cols = ["Accuracy", "F1", "ROC_AUC", "PR_AUC", "Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR",
               "Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR"]
    t8_rows = []
    for m in MODEL_ORDER:
        sub = abl2_cv_df[abl2_cv_df["Model"] == m]
        row = {"Model": m}
        for c in t8_cols:
            row[c] = float(sub[c].mean())
        t8_rows.append(row)
    pd.DataFrame(t8_rows).to_csv(TABLES_DIR / "table08_repeated_cv_no_protected.csv", index=False)
    print("[Stage 5] Completed.")


# ---------------------------------------------------------------------------
# STAGE 6: Full 14-Criterion MCDA, Scenarios, PROMETHEE Sensitivity, Monte Carlo, Threshold & Reduced Matrix
# ---------------------------------------------------------------------------
def stage6_mcda_and_sensitivity() -> None:
    print("[Stage 6] Running full 14-criterion MCDA & all sensitivity analyses...")
    perf_df = pd.read_csv(TABLES_DIR / "table02_predictive_calibration.csv").set_index("Model")
    fair_df = pd.read_csv(TABLES_DIR / "table05_fairness_heldout.csv").set_index("Model")
    shap_df = pd.read_csv(TABLES_DIR / "table09_shap_complexity.csv").set_index("Model")
    timing_df = pd.read_csv(TABLES_DIR / "table04_timing.csv").set_index("Model")

    # Table 10: 10 x 14 decision matrix
    D_df = pd.DataFrame(index=MODEL_ORDER)
    D_df.index.name = "Model"
    D_df["Accuracy"] = perf_df.loc[MODEL_ORDER, "Accuracy"]
    D_df["F1"] = perf_df.loc[MODEL_ORDER, "F1"]
    D_df["ROC_AUC"] = perf_df.loc[MODEL_ORDER, "ROC_AUC"]
    D_df["PR_AUC"] = perf_df.loc[MODEL_ORDER, "PR_AUC"]
    D_df["Gender_DP"] = fair_df.loc[MODEL_ORDER, "Gender_Delta_DP"]
    D_df["Gender_EO"] = fair_df.loc[MODEL_ORDER, "Gender_Delta_EO"]
    D_df["Gender_FPR"] = fair_df.loc[MODEL_ORDER, "Gender_Delta_FPR"]
    D_df["Age_DP"] = fair_df.loc[MODEL_ORDER, "Age_Delta_DP"]
    D_df["Age_EO"] = fair_df.loc[MODEL_ORDER, "Age_Delta_EO"]
    D_df["Age_FPR"] = fair_df.loc[MODEL_ORDER, "Age_Delta_FPR"]
    D_df["K90"] = shap_df.loc[MODEL_ORDER, "K90"]
    D_df["H_SHAP"] = shap_df.loc[MODEL_ORDER, "H_SHAP"]
    D_df["T_train"] = timing_df.loc[MODEL_ORDER, "Train_Median_s"]
    D_df["T_infer"] = timing_df.loc[MODEL_ORDER, "Infer_Median_ms_per_obs"]
    D_df.to_csv(TABLES_DIR / "table10_decision_matrix_14.csv")

    # Table 11: Balanced 0.50-threshold MCDA ranks
    bal_res = evaluate_mcda(D_df, CRITERIA_14, WEIGHT_SCENARIOS["Balanced"], promethee_mode="linear")
    bal_res.to_csv(TABLES_DIR / "table11_mcda_balanced_ranks.csv", index=False)

    # Table 12 & Named Weighting Scenarios
    scen_meta = []
    scen_ranks = []
    for sname, omega in WEIGHT_SCENARIOS.items():
        scen_meta.append({
            "Scenario": sname,
            "Perf": omega[0],
            "GenderFair": omega[1],
            "AgeFair": omega[2],
            "Expl": omega[3],
            "Eff": omega[4],
        })
        res = evaluate_mcda(D_df, CRITERIA_14, omega, promethee_mode="linear")
        res.insert(0, "Scenario", sname)
        scen_ranks.append(res)
    pd.DataFrame(scen_meta).to_csv(TABLES_DIR / "table12_weight_scenarios.csv", index=False)
    pd.concat(scen_ranks, ignore_index=True).to_csv(TABLES_DIR / "mcda_all_scenarios_ranks.csv", index=False)

    # PROMETHEE II Preference-Function Sensitivity (linear, usual, threshold)
    prom_rows = []
    for mode in ["linear", "usual", "threshold"]:
        res = evaluate_mcda(D_df, CRITERIA_14, WEIGHT_SCENARIOS["Balanced"], promethee_mode=mode)
        for _, r in res.iterrows():
            prom_rows.append({
                "Preference_Function": mode,
                "Model": r["Model"],
                "PROMETHEE_Score": r["PROMETHEE_Score"],
                "PROMETHEE_Rank": r["PROMETHEE_Rank"],
                "Consensus_Rank": r["Consensus_Rank"],
            })
    pd.DataFrame(prom_rows).to_csv(TABLES_DIR / "promethee_sensitivity.csv", index=False)

    # Table 13: Monte Carlo 10,000 Dirichlet(1,1,1,1,1) weight configurations
    rank1_df, acceptability_df, _ = run_monte_carlo_weights(
        D_df, CRITERIA_14, n_samples=MONTE_CARLO_N, seed=RANDOM_STATE
    )
    rank1_df.to_csv(TABLES_DIR / "table13_mcda_rank1_frequencies.csv", index=False)
    acceptability_df.to_csv(TABLES_DIR / "mcda_rank_acceptability_matrix.csv", index=False)

    # Table 14: Threshold-propagated MCDA across tau in {0.30, 0.40, 0.50, 0.60, 0.70}
    thresh_all = pd.read_csv(TABLES_DIR / "threshold_metrics_all.csv")
    thresh_mcda_rows = []
    leader_rows = []
    for tau in THRESHOLDS:
        sub = thresh_all[thresh_all["Threshold"] == tau].set_index("Model").loc[MODEL_ORDER]
        D_tau = pd.DataFrame(index=MODEL_ORDER)
        D_tau["Accuracy"] = sub["Accuracy"]
        D_tau["F1"] = sub["F1"]
        D_tau["ROC_AUC"] = sub["ROC_AUC"]
        D_tau["PR_AUC"] = sub["PR_AUC"]
        D_tau["Gender_DP"] = sub["Gender_Delta_DP"]
        D_tau["Gender_EO"] = sub["Gender_Delta_EO"]
        D_tau["Gender_FPR"] = sub["Gender_Delta_FPR"]
        D_tau["Age_DP"] = sub["Age_Delta_DP"]
        D_tau["Age_EO"] = sub["Age_Delta_EO"]
        D_tau["Age_FPR"] = sub["Age_Delta_FPR"]
        D_tau["K90"] = D_df["K90"]
        D_tau["H_SHAP"] = D_df["H_SHAP"]
        D_tau["T_train"] = D_df["T_train"]
        D_tau["T_infer"] = D_df["T_infer"]

        res_tau = evaluate_mcda(D_tau, CRITERIA_14, WEIGHT_SCENARIOS["Balanced"], promethee_mode="linear")
        res_tau.insert(0, "Threshold", tau)
        thresh_mcda_rows.append(res_tau)

        top = res_tau.iloc[0]
        leader_rows.append({
            "Threshold": tau,
            "Leader": top["Model"],
            "WSM": int(top["WSM_Rank"]),
            "TOPSIS": int(top["TOPSIS_Rank"]),
            "VIKOR": int(top["VIKOR_Rank"]),
            "PROMETHEE": int(top["PROMETHEE_Rank"]),
            "Consensus": int(top["Consensus_Rank"]),
        })
    pd.concat(thresh_mcda_rows, ignore_index=True).to_csv(TABLES_DIR / "threshold_mcda_all_ranks.csv", index=False)
    pd.DataFrame(leader_rows).to_csv(TABLES_DIR / "table14_threshold_mcda_leaders.csv", index=False)

    # Table 15: Largest absolute Spearman correlations among primary 14 criteria
    corr_pairs = []
    for i in range(len(CRITERIA_14)):
        for j in range(i + 1, len(CRITERIA_14)):
            c1, c2 = CRITERIA_14[i], CRITERIA_14[j]
            rho = float(spearmanr(D_df[c1], D_df[c2]).statistic)
            corr_pairs.append({"Criterion_1": c1, "Criterion_2": c2, "Spearman_rho": rho, "Abs_rho": abs(rho)})
    pd.DataFrame(corr_pairs).sort_values("Abs_rho", ascending=False).to_csv(
        TABLES_DIR / "table15_criterion_correlations.csv", index=False
    )

    # Table 16: Reduced 8-criterion sensitivity at tau = 0.50
    red8_res = evaluate_mcda(D_df[CRITERIA_8], CRITERIA_8, WEIGHT_SCENARIOS["Balanced"], promethee_mode="linear")
    cmp16 = (
        bal_res[["Model", "Consensus_Rank"]]
        .rename(columns={"Consensus_Rank": "Rank_14_Criteria"})
        .merge(
            red8_res[["Model", "Consensus_Rank"]].rename(columns={"Consensus_Rank": "Rank_8_Criteria"}),
            on="Model",
        )
    )
    cmp16["Change"] = cmp16["Rank_8_Criteria"] - cmp16["Rank_14_Criteria"]
    cmp16.to_csv(TABLES_DIR / "table16_reduced8_sensitivity.csv", index=False)
    print("[Stage 6] Completed.")


# ---------------------------------------------------------------------------
# STAGE 7: Generate All Figures (Figures 2-10)
# ---------------------------------------------------------------------------
def stage7_figures() -> None:
    print("[Stage 7] Generating all publication figures...")
    saved = np.load(CHECKPOINTS_DIR / "primary_heldout_preds.npz", allow_pickle=True)
    y_test = saved["y_test"]
    probs_by_model = {m: saved[f"prob_{m}"] for m in MODEL_ORDER}

    perf_df = pd.read_csv(TABLES_DIR / "table02_predictive_calibration.csv")
    timing_df = pd.read_csv(TABLES_DIR / "table04_timing.csv")
    fair_df = pd.read_csv(TABLES_DIR / "table05_fairness_heldout.csv")
    xgb_abl = pd.read_csv(TABLES_DIR / "table07_xgb_gender_ablation.csv")
    all10_cmp = pd.read_csv(TABLES_DIR / "ablation_all10_comparison.csv")
    proxy_df = pd.read_csv(TABLES_DIR / "proxy_analysis_gender.csv")
    shap_summary = pd.read_csv(TABLES_DIR / "table09_shap_complexity.csv")
    shap_shares = pd.read_csv(TABLES_DIR / "shap_global_importance_shares.csv", index_col=0)
    thresh_ranks = pd.read_csv(TABLES_DIR / "threshold_mcda_all_ranks.csv")
    thresh_metrics = pd.read_csv(TABLES_DIR / "threshold_metrics_all.csv")
    age_cutoff_df = pd.read_csv(TABLES_DIR / "age_cutoff_sensitivity.csv")
    acceptability_df = pd.read_csv(TABLES_DIR / "mcda_rank_acceptability_matrix.csv")

    plot_performance_calibration_efficiency(perf_df, timing_df, FIGURES_DIR / "fig05_performance_calibration_efficiency.png")
    plot_calibration_curves(y_test, probs_by_model, FIGURES_DIR / "fig05b_calibration_curves.png")
    plot_fairness_ablation_proxy(fair_df, xgb_abl, all10_cmp, proxy_df, FIGURES_DIR / "fig06_fairness_ablation_proxy.png")
    plot_shap_complexity(shap_summary, shap_shares, FIGURES_DIR / "fig07_shap_complexity.png")
    plot_threshold_mcda_trajectories(thresh_ranks, FIGURES_DIR / "fig08_threshold_mcda_trajectories.png")
    plot_operating_sensitivity(thresh_metrics, age_cutoff_df, FIGURES_DIR / "fig09_operating_sensitivity.png")
    plot_mcda_rank_acceptability(acceptability_df, FIGURES_DIR / "fig10_mcda_rank_acceptability.png")
    print("[Stage 7] Completed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fairness-Aware Explainable MCDA Credit Scoring Pipeline")
    parser.add_argument(
        "--stages",
        type=str,
        default="1,2,3,4,5,6,7",
        help="Comma-separated list of stages to run (1..7)",
    )
    args = parser.parse_args()
    stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}

    ensure_dirs()
    ds = load_and_prepare_dataset()

    if 1 in stages:
        stage1_eda(ds)
    if 2 in stages:
        stage2_primary_eval(ds)
    if 3 in stages:
        stage3_timing_and_shap(ds)
    if 4 in stages:
        stage4_repeated_cv(ds)
    if 5 in stages:
        stage5_ablation_and_proxy(ds)
    if 6 in stages:
        stage6_mcda_and_sensitivity()
    if 7 in stages:
        stage7_figures()

    print("Requested pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
