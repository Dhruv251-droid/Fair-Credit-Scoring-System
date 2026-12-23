"""Predictive performance, probability calibration, fairness disparities, and bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (Eq. 4) using uniform probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_predictive_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    include_calibration: bool = True,
) -> dict[str, float]:
    """Compute classification, discrimination, and optional calibration metrics."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
    }
    if include_calibration:
        out["Brier"] = float(brier_score_loss(y_true, y_prob))
        out["ECE"] = compute_ece(y_true, y_prob, n_bins=10)
    return out


def compute_binary_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_b_mask: np.ndarray,
    group_a_mask: np.ndarray,
) -> dict[str, float]:
    """Compute signed and absolute DP, EO, FPR, and descriptive EOD (Eqs. 5-11)."""
    # Group b minus Group a
    pos_b = y_pred[group_b_mask]
    pos_a = y_pred[group_a_mask]
    dp_b = float(np.mean(pos_b)) if len(pos_b) > 0 else np.nan
    dp_a = float(np.mean(pos_a)) if len(pos_a) > 0 else np.nan
    d_dp = dp_b - dp_a

    mask_b1 = group_b_mask & (y_true == 1)
    mask_a1 = group_a_mask & (y_true == 1)
    tpr_b = float(np.mean(y_pred[mask_b1])) if np.any(mask_b1) else np.nan
    tpr_a = float(np.mean(y_pred[mask_a1])) if np.any(mask_a1) else np.nan
    d_eo = tpr_b - tpr_a

    mask_b0 = group_b_mask & (y_true == 0)
    mask_a0 = group_a_mask & (y_true == 0)
    fpr_b = float(np.mean(y_pred[mask_b0])) if np.any(mask_b0) else np.nan
    fpr_a = float(np.mean(y_pred[mask_a0])) if np.any(mask_a0) else np.nan
    d_fpr = fpr_b - fpr_a

    abs_dp = abs(d_dp)
    abs_eo = abs(d_eo)
    abs_fpr = abs(d_fpr)
    abs_eod = max(abs_eo, abs_fpr)

    return {
        "D_DP": float(d_dp),
        "D_EO": float(d_eo),
        "D_FPR": float(d_fpr),
        "Delta_DP": float(abs_dp),
        "Delta_EO": float(abs_eo),
        "Delta_FPR": float(abs_fpr),
        "Delta_EOD": float(abs_eod),
    }


def compute_multigroup_max_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_labels: np.ndarray,
) -> dict[str, float]:
    """Compute descriptive max-minus-min disparities across all unique subgroups (e.g., Male/Female/Non Binary)."""
    groups = np.unique(group_labels)
    dps, eos, fprs = [], [], []
    for g in groups:
        mg = group_labels == g
        if np.any(mg):
            dps.append(float(np.mean(y_pred[mg])))
        mg1 = mg & (y_true == 1)
        if np.any(mg1):
            eos.append(float(np.mean(y_pred[mg1])))
        mg0 = mg & (y_true == 0)
        if np.any(mg0):
            fprs.append(float(np.mean(y_pred[mg0])))
    dp_gap = max(dps) - min(dps) if len(dps) >= 2 else np.nan
    eo_gap = max(eos) - min(eos) if len(eos) >= 2 else np.nan
    fpr_gap = max(fprs) - min(fprs) if len(fprs) >= 2 else np.nan
    eod_gap = max(eo_gap, fpr_gap) if not (np.isnan(eo_gap) or np.isnan(fpr_gap)) else np.nan
    return {
        "Multi_Delta_DP": float(dp_gap),
        "Multi_Delta_EO": float(eo_gap),
        "Multi_Delta_FPR": float(fpr_gap),
        "Multi_Delta_EOD": float(eod_gap),
    }


def compute_fairness_bundle(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    gender_raw: np.ndarray,
    age_raw: np.ndarray,
    age_cutoff: int = 30,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute full gender (Female vs Male) and age (< cutoff vs >= cutoff) fairness metrics."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    gf = compute_binary_fairness(
        y_true, y_pred, group_b_mask=(gender_raw == "Female"), group_a_mask=(gender_raw == "Male")
    )
    af = compute_binary_fairness(
        y_true, y_pred, group_b_mask=(age_raw >= age_cutoff), group_a_mask=(age_raw < age_cutoff)
    )
    out = {}
    for k, v in gf.items():
        out[f"Gender_{k}"] = v
    for k, v in af.items():
        out[f"Age_{k}"] = v
    return out


def bootstrap_fairness_ci(
    y_true: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    gender_raw: np.ndarray,
    age_raw: np.ndarray,
    age_cutoff: int = 30,
    threshold: float = 0.50,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Stratified non-parametric bootstrap (B=2000, Eq. 12) for gender & age fairness disparities."""
    rng = np.random.RandomState(seed)

    # Stratify by outcome Y to preserve exact default prevalence in every bootstrap replicate
    idx_pos = np.where(y_true == 1)[0]
    idx_neg = np.where(y_true == 0)[0]
    n_pos = len(idx_pos)
    n_neg = len(idx_neg)

    boot_idx = np.empty((n_bootstrap, len(y_true)), dtype=np.int64)
    for b in range(n_bootstrap):
        b_pos = rng.choice(idx_pos, size=n_pos, replace=True)
        b_neg = rng.choice(idx_neg, size=n_neg, replace=True)
        boot_idx[b] = np.concatenate([b_pos, b_neg])

    is_female = (gender_raw == "Female")
    is_male = (gender_raw == "Male")
    is_age_hi = (age_raw >= age_cutoff)
    is_age_lo = (age_raw < age_cutoff)

    y_b = y_true[boot_idx]
    fem_b = is_female[boot_idx]
    male_b = is_male[boot_idx]
    age_hi_b = is_age_hi[boot_idx]
    age_lo_b = is_age_lo[boot_idx]

    fem1, fem0 = fem_b & (y_b == 1), fem_b & (y_b == 0)
    male1, male0 = male_b & (y_b == 1), male_b & (y_b == 0)
    age_hi1, age_hi0 = age_hi_b & (y_b == 1), age_hi_b & (y_b == 0)
    age_lo1, age_lo0 = age_lo_b & (y_b == 1), age_lo_b & (y_b == 0)

    def _safe_rate(pred_b: np.ndarray, mask: np.ndarray) -> np.ndarray:
        denom = mask.sum(axis=1)
        num = (pred_b & mask).sum(axis=1)
        return np.where(denom > 0, num / np.maximum(denom, 1), np.nan)

    rows = []
    for model_name, y_prob in probs_by_model.items():
        y_pred = (y_prob >= threshold)
        pred_b = y_pred[boot_idx]

        g_ddp = _safe_rate(pred_b, fem_b) - _safe_rate(pred_b, male_b)
        g_deo = _safe_rate(pred_b, fem1) - _safe_rate(pred_b, male1)
        g_dfpr = _safe_rate(pred_b, fem0) - _safe_rate(pred_b, male0)

        a_ddp = _safe_rate(pred_b, age_hi_b) - _safe_rate(pred_b, age_lo_b)
        a_deo = _safe_rate(pred_b, age_hi1) - _safe_rate(pred_b, age_lo1)
        a_dfpr = _safe_rate(pred_b, age_hi0) - _safe_rate(pred_b, age_lo0)

        metrics_map = {
            "Gender_D_DP": g_ddp,
            "Gender_Delta_DP": np.abs(g_ddp),
            "Gender_D_EO": g_deo,
            "Gender_Delta_EO": np.abs(g_deo),
            "Gender_D_FPR": g_dfpr,
            "Gender_Delta_FPR": np.abs(g_dfpr),
            "Gender_Delta_EOD": np.maximum(np.abs(g_deo), np.abs(g_dfpr)),
            "Age_D_DP": a_ddp,
            "Age_Delta_DP": np.abs(a_ddp),
            "Age_D_EO": a_deo,
            "Age_Delta_EO": np.abs(a_deo),
            "Age_D_FPR": a_dfpr,
            "Age_Delta_FPR": np.abs(a_dfpr),
            "Age_Delta_EOD": np.maximum(np.abs(a_deo), np.abs(a_dfpr)),
        }
        for metric_name, vals in metrics_map.items():
            ci_low, ci_high = np.nanpercentile(vals, [2.5, 97.5])
            rows.append(
                {
                    "Model": model_name,
                    "Metric": metric_name,
                    "Boot_Mean": float(np.nanmean(vals)),
                    "Boot_Std": float(np.nanstd(vals, ddof=1)),
                    "CI_Low": float(ci_low),
                    "CI_High": float(ci_high),
                }
            )
    return pd.DataFrame(rows)
