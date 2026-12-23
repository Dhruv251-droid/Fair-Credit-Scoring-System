"""Multi-Criteria Decision Analysis (WSM, TOPSIS, VIKOR, PROMETHEE II, Consensus, Borda, Monte Carlo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.config import BENEFIT_CRITERIA, CRITERION_DIMENSION, DIMENSION_ORDER


def dimension_to_criterion_weights(
    omega: tuple[float, float, float, float, float] | np.ndarray,
    criteria_names: list[str],
) -> np.ndarray:
    """Split five dimension weights equally across constituent criteria (Eqs. 29 & 61)."""
    dim_map = dict(zip(DIMENSION_ORDER, omega))
    dim_counts: dict[str, int] = {}
    for c in criteria_names:
        d = CRITERION_DIMENSION[c]
        dim_counts[d] = dim_counts.get(d, 0) + 1
    w = np.array([dim_map[CRITERION_DIMENSION[c]] / dim_counts[CRITERION_DIMENSION[c]] for c in criteria_names], dtype=np.float64)
    return w / w.sum()


def minmax_utilities(D: np.ndarray, is_benefit: np.ndarray) -> np.ndarray:
    """Compute min-max utilities r_ij in [0, 1] where larger is better (Eqs. 31-32)."""
    cmin = D.min(axis=0)
    cmax = D.max(axis=0)
    span = cmax - cmin
    R = np.zeros_like(D, dtype=np.float64)
    for j in range(D.shape[1]):
        if span[j] <= 1e-15:
            R[:, j] = 1.0
        elif is_benefit[j]:
            R[:, j] = (D[:, j] - cmin[j]) / span[j]
        else:
            R[:, j] = (cmax[j] - D[:, j]) / span[j]
    return R


def rank_min_convention(scores: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    """Assign integer ranks 1..n using minimum-rank convention for ties (Eq. 57)."""
    vals = -np.round(scores, 12) if higher_is_better else np.round(scores, 12)
    return rankdata(vals, method="min").astype(np.int64)


def score_wsm(D: np.ndarray, weights: np.ndarray, is_benefit: np.ndarray) -> np.ndarray:
    """Weighted Sum Model utility S^WSM (Eq. 33)."""
    R = minmax_utilities(D, is_benefit)
    return R @ weights


def score_topsis(D: np.ndarray, weights: np.ndarray, is_benefit: np.ndarray) -> np.ndarray:
    """TOPSIS closeness coefficient C* (Eqs. 34-40)."""
    norms = np.sqrt(np.sum(D ** 2, axis=0))
    norms = np.where(norms <= 1e-15, 1.0, norms)
    R = D / norms
    V = R * weights
    v_plus = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
    v_minus = np.where(is_benefit, V.min(axis=0), V.max(axis=0))
    d_plus = np.sqrt(np.sum((V - v_plus) ** 2, axis=1))
    d_minus = np.sqrt(np.sum((V - v_minus) ** 2, axis=1))
    denom = d_plus + d_minus
    return np.where(denom <= 1e-15, 0.5, d_minus / np.maximum(denom, 1e-15))


def score_vikor(D: np.ndarray, weights: np.ndarray, is_benefit: np.ndarray, v: float = 0.5) -> np.ndarray:
    """VIKOR preference score 1 - Q_i so larger indicates stronger compromise (Eqs. 41-48)."""
    f_star = np.where(is_benefit, D.max(axis=0), D.min(axis=0))
    f_minus = np.where(is_benefit, D.min(axis=0), D.max(axis=0))
    span = np.abs(f_star - f_minus)
    q_mat = np.zeros_like(D, dtype=np.float64)
    for j in range(D.shape[1]):
        if span[j] > 1e-15:
            q_mat[:, j] = weights[j] * np.abs(f_star[j] - D[:, j]) / span[j]
    S = q_mat.sum(axis=1)
    R = q_mat.max(axis=1)
    S_star, S_minus = S.min(), S.max()
    R_star, R_minus = R.min(), R.max()
    term_s = (S - S_star) / (S_minus - S_star) if (S_minus - S_star) > 1e-15 else np.zeros_like(S)
    term_r = (R - R_star) / (R_minus - R_star) if (R_minus - R_star) > 1e-15 else np.zeros_like(R)
    Q = v * term_s + (1.0 - v) * term_r
    return 1.0 - Q


def score_promethee_ii(
    D: np.ndarray,
    weights: np.ndarray,
    is_benefit: np.ndarray,
    pref_mode: str = "linear",
    q_thresh: float = 0.05,
    p_thresh: float = 0.25,
) -> np.ndarray:
    """PROMETHEE II net flow phi (Eqs. 49-56) using min-max utilities."""
    n = D.shape[0]
    R = minmax_utilities(D, is_benefit)
    # Pairwise differences: diff[a, b, j] = R[a, j] - R[b, j]
    diff = R[:, None, :] - R[None, :, :]
    if pref_mode == "linear":
        P = np.clip(diff, 0.0, 1.0)
    elif pref_mode == "usual":
        P = (diff > 0.0).astype(np.float64)
    elif pref_mode == "threshold":
        P = np.where(
            diff <= q_thresh,
            0.0,
            np.where(diff >= p_thresh, 1.0, (diff - q_thresh) / (p_thresh - q_thresh)),
        )
    else:
        raise ValueError(f"Unknown PROMETHEE preference mode: {pref_mode}")

    pi_mat = np.tensordot(P, weights, axes=([2], [0]))  # shape (n, n)
    np.fill_diagonal(pi_mat, 0.0)
    phi_plus = pi_mat.sum(axis=1) / (n - 1)
    phi_minus = pi_mat.sum(axis=0) / (n - 1)
    return phi_plus - phi_minus


def evaluate_mcda(
    decision_df: pd.DataFrame,
    criteria_names: list[str],
    omega: tuple[float, float, float, float, float] | np.ndarray,
    promethee_mode: str = "linear",
) -> pd.DataFrame:
    """Run all 4 MCDA methods, consensus mean-rank, and Borda check on a decision matrix DataFrame."""
    D = decision_df[criteria_names].to_numpy(dtype=np.float64)
    is_benefit = np.array([c in BENEFIT_CRITERIA for c in criteria_names], dtype=bool)
    weights = dimension_to_criterion_weights(omega, criteria_names)

    s_wsm = score_wsm(D, weights, is_benefit)
    s_topsis = score_topsis(D, weights, is_benefit)
    s_vikor = score_vikor(D, weights, is_benefit)
    s_prom = score_promethee_ii(D, weights, is_benefit, pref_mode=promethee_mode)

    r_wsm = rank_min_convention(s_wsm, higher_is_better=True)
    r_topsis = rank_min_convention(s_topsis, higher_is_better=True)
    r_vikor = rank_min_convention(s_vikor, higher_is_better=True)
    r_prom = rank_min_convention(s_prom, higher_is_better=True)

    mean_rank = 0.25 * (r_wsm + r_topsis + r_vikor + r_prom)
    consensus_rank = rank_min_convention(mean_rank, higher_is_better=False)

    # Borda aggregation check (higher Borda points = better)
    n_alt = len(decision_df)
    borda_points = (n_alt - r_wsm) + (n_alt - r_topsis) + (n_alt - r_vikor) + (n_alt - r_prom)
    borda_rank = rank_min_convention(borda_points.astype(np.float64), higher_is_better=True)

    out = pd.DataFrame(
        {
            "Model": decision_df.index.tolist(),
            "WSM_Score": s_wsm,
            "TOPSIS_Score": s_topsis,
            "VIKOR_Score": s_vikor,
            "PROMETHEE_Score": s_prom,
            "WSM_Rank": r_wsm,
            "TOPSIS_Rank": r_topsis,
            "VIKOR_Rank": r_vikor,
            "PROMETHEE_Rank": r_prom,
            "Mean_Rank": mean_rank,
            "Consensus_Rank": consensus_rank,
            "Borda_Points": borda_points,
            "Borda_Rank": borda_rank,
        }
    )
    return out.sort_values(["Consensus_Rank", "Mean_Rank", "Model"]).reset_index(drop=True)


def run_monte_carlo_weights(
    decision_df: pd.DataFrame,
    criteria_names: list[str],
    n_samples: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Sample 10,000 Dirichlet(1,1,1,1,1) dimension weights and track rank-1 & rank-acceptability (Eqs. 62-65)."""
    rng = np.random.RandomState(seed)
    omegas = rng.dirichlet(np.ones(5), size=n_samples)

    D = decision_df[criteria_names].to_numpy(dtype=np.float64)
    is_benefit = np.array([c in BENEFIT_CRITERIA for c in criteria_names], dtype=bool)
    models = decision_df.index.tolist()
    n_models = len(models)

    # Precompute constant parts across weight draws for high speed
    R_mm = minmax_utilities(D, is_benefit)

    norms = np.sqrt(np.sum(D ** 2, axis=0))
    norms = np.where(norms <= 1e-15, 1.0, norms)
    R_vec = D / norms

    f_star = np.where(is_benefit, D.max(axis=0), D.min(axis=0))
    f_minus = np.where(is_benefit, D.min(axis=0), D.max(axis=0))
    span = np.abs(f_star - f_minus)
    q_unit = np.zeros_like(D, dtype=np.float64)
    for j in range(D.shape[1]):
        if span[j] > 1e-15:
            q_unit[:, j] = np.abs(f_star[j] - D[:, j]) / span[j]

    diff = R_mm[:, None, :] - R_mm[None, :, :]
    P_lin = np.clip(diff, 0.0, 1.0)
    # Net preference kernel per criterion j: shape (n_models, n_crit)
    # phi(M_i) = sum_j w_j * (sum_{k!=i} P_j(i,k) - P_j(k,i)) / (n - 1)
    P_net_kernel = (P_lin.sum(axis=1) - P_lin.sum(axis=0)) / (n_models - 1)

    rank1_counts = {k: np.zeros(n_models, dtype=np.int64) for k in ["WSM", "TOPSIS", "VIKOR", "PROMETHEE", "Consensus"]}
    acceptability_counts = np.zeros((n_models, n_models), dtype=np.int64)

    for b in range(n_samples):
        w = dimension_to_criterion_weights(omegas[b], criteria_names)

        # WSM
        s_wsm = R_mm @ w
        r_wsm = rank_min_convention(s_wsm, True)

        # TOPSIS
        V = R_vec * w
        v_plus = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
        v_minus = np.where(is_benefit, V.min(axis=0), V.max(axis=0))
        d_plus = np.sqrt(np.sum((V - v_plus) ** 2, axis=1))
        d_minus = np.sqrt(np.sum((V - v_minus) ** 2, axis=1))
        denom = d_plus + d_minus
        s_top = np.where(denom <= 1e-15, 0.5, d_minus / np.maximum(denom, 1e-15))
        r_top = rank_min_convention(s_top, True)

        # VIKOR
        q_mat = q_unit * w
        S = q_mat.sum(axis=1)
        R = q_mat.max(axis=1)
        S_star, S_minus = S.min(), S.max()
        R_star, R_minus = R.min(), R.max()
        ts = (S - S_star) / (S_minus - S_star) if (S_minus - S_star) > 1e-15 else np.zeros_like(S)
        tr = (R - R_star) / (R_minus - R_star) if (R_minus - R_star) > 1e-15 else np.zeros_like(R)
        s_vik = 1.0 - (0.5 * ts + 0.5 * tr)
        r_vik = rank_min_convention(s_vik, True)

        # PROMETHEE II (exact algebraic shortcut via linearity of phi)
        s_prom = P_net_kernel @ w
        r_prom = rank_min_convention(s_prom, True)

        mean_r = 0.25 * (r_wsm + r_top + r_vik + r_prom)
        r_cons = rank_min_convention(mean_r, False)

        rank1_counts["WSM"] += (r_wsm == 1)
        rank1_counts["TOPSIS"] += (r_top == 1)
        rank1_counts["VIKOR"] += (r_vik == 1)
        rank1_counts["PROMETHEE"] += (r_prom == 1)
        rank1_counts["Consensus"] += (r_cons == 1)

        for i in range(n_models):
            acceptability_counts[i, r_cons[i] - 1] += 1

    rank1_df = pd.DataFrame(
        {
            "Model": models,
            "WSM": rank1_counts["WSM"] / n_samples,
            "TOPSIS": rank1_counts["TOPSIS"] / n_samples,
            "VIKOR": rank1_counts["VIKOR"] / n_samples,
            "PROMETHEE": rank1_counts["PROMETHEE"] / n_samples,
            "Consensus": rank1_counts["Consensus"] / n_samples,
        }
    ).sort_values("Consensus", ascending=False).reset_index(drop=True)

    acc_cols = [f"Rank_{r}" for r in range(1, n_models + 1)]
    acceptability_df = pd.DataFrame(acceptability_counts / n_samples, columns=acc_cols)
    acceptability_df.insert(0, "Model", models)

    return rank1_df, acceptability_df, omegas
