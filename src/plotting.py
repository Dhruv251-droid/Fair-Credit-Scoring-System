"""Publication-quality visualizations mirroring all figures in Olabanjo et al. (2026)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve

from src.config import MODEL_ORDER, PRIMARY_AGE_CUTOFF

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    }
)


def plot_target_distribution(y: np.ndarray, out_path: Path) -> None:
    """Figure 2: Distribution of default and non-default observations."""
    counts = pd.Series(y).value_counts().sort_index()
    labels = ["Non-default (0)", "Default (1)"]
    vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    colors = ["#1f77b4", "#d62728"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax1.pie(
        vals,
        labels=[f"{l}\n{v:,} ({v/sum(vals)*100:.2f}%)" for l, v in zip(labels, vals)],
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax1.set_title("Default Outcome Share (N = 30,000)")

    bars = ax2.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,}\n({v/sum(vals)*100:.2f}%)", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.set_ylabel("Count")
    ax2.set_title("Class Counts after Cleaning")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_eda_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3: Selected demographic, gig-work, UPI, and telecom distributions."""
    specs = [
        ("age", "Age (years)", 22),
        ("total_deliveries", "Total Deliveries", 25),
        ("delivery_person_rating_mean", "Mean Delivery Rating", 25),
        ("upi_total_amount_inr", "UPI Total Amount (INR)", 30),
        ("upi_failure_rate", "UPI Failure Rate", 25),
        ("telecom_bill_ontime_ratio", "Telecom Bill On-Time Ratio", 25),
        ("monthly_total_calls", "Monthly Total Calls", 25),
        ("default_flag", "Default Outcome (0/1)", 2),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, (col, title, bins) in zip(axes.flat, specs):
        if col == "default_flag":
            vc = df[col].value_counts().sort_index()
            ax.bar(["0 (Non-def)", "1 (Default)"], [vc.get(0, 0), vc.get(1, 0)], color=["#1f77b4", "#d62728"], width=0.5)
        else:
            ax.hist(df[col].dropna(), bins=bins, color="#2a6f97", edgecolor="white", linewidth=0.4)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel("Frequency", fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    plt.suptitle("Distributions of Selected Gig-Worker Financial, Operational, and Demographic Variables", y=1.01, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 4: Pearson correlation matrix of top selected predictors + default_flag."""
    selected = [
        "age",
        "total_deliveries",
        "delivery_person_rating_mean",
        "delivery_person_rating_std",
        "avg_delivery_time_min",
        "upi_total_transactions",
        "upi_total_amount_inr",
        "upi_failure_rate",
        "upi_essential_spend_ratio",
        "telecom_bill_ontime_ratio",
        "telecom_autodebit_active",
        "monthly_total_calls",
        "unique_call_contacts_30d",
        "customer_service_calls_90d",
        "monthly_bank_sms_count",
        "default_flag",
    ]
    cols = [c for c in selected if c in df.columns]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1,
        vmax=1,
        annot_kws={"size": 7},
        cbar_kws={"label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Structure Among Selected Gig-Worker Variables and Default Outcome", fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_performance_calibration_efficiency(
    perf_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 5: 4-panel (a) ROC/PR-AUC, (b) Acc/F1, (c) Brier/ECE, (d) Train time vs Infer latency."""
    df = perf_df.set_index("Model").loc[MODEL_ORDER].reset_index()
    tdf = timing_df.set_index("Model").loc[MODEL_ORDER].reset_index()
    x = np.arange(len(MODEL_ORDER))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) Discrimination
    ax = axes[0, 0]
    ax.bar(x - w / 2, df["ROC_AUC"], width=w, label="ROC-AUC", color="#1f77b4")
    ax.bar(x + w / 2, df["PR_AUC"], width=w, label="PR-AUC", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("(a) Predictive Discrimination (ROC-AUC & PR-AUC)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # (b) Classification performance
    ax = axes[0, 1]
    ax.bar(x - w / 2, df["Accuracy"], width=w, label="Accuracy", color="#1f77b4")
    ax.bar(x + w / 2, df["F1"], width=w, label="F1-score", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("(b) Classification Performance at tau = 0.50")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # (c) Calibration quality
    ax = axes[1, 0]
    ax.bar(x - w / 2, df["Brier"], width=w, label="Brier score", color="#2ca02c")
    ax.bar(x + w / 2, df["ECE"], width=w, label="ECE", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylabel("Error (lower is better)")
    ax.set_title("(c) Probability Calibration Diagnostics")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # (d) Computational efficiency (log-log scatter)
    ax = axes[1, 1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(MODEL_ORDER)))
    for idx, m in enumerate(MODEL_ORDER):
        tx = max(float(tdf.loc[tdf["Model"] == m, "Train_Median_s"].values[0]), 1e-4)
        ty = max(float(tdf.loc[tdf["Model"] == m, "Infer_Median_ms_per_obs"].values[0]), 1e-5)
        ax.scatter(tx, ty, color=colors[idx], s=60)
        ax.annotate(m, (tx, ty), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Median Training Time (s, log scale)")
    ax.set_ylabel("Median Inference Time (ms/obs, log scale)")
    ax.set_title("(d) Computational Efficiency Profile")
    ax.grid(True, which="both", alpha=0.25)

    plt.suptitle("Predictive Performance, Calibration, and Computational Efficiency", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curves(
    y_test: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Reliability / Calibration curves for all 10 classifiers."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    colors = plt.cm.tab10(np.linspace(0, 1, len(MODEL_ORDER)))
    for idx, m in enumerate(MODEL_ORDER):
        prob_true, prob_pred = calibration_curve(y_test, probs_by_model[m], n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, marker="o", markersize=4, linewidth=1.4, color=colors[idx], label=m)
    ax.set_xlabel("Mean Predicted Default Probability")
    ax.set_ylabel("Observed Default Frequency")
    ax.set_title("Probability Calibration (Reliability) Curves on Held-Out Test Set", fontweight="bold")
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fairness_ablation_proxy(
    fairness_df: pd.DataFrame,
    xgb_ablation_df: pd.DataFrame,
    all10_ablation_cmp: pd.DataFrame,
    proxy_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 6: (a) Gender disparities, (b) Age disparities, (c) XGB ablation, (d) All-10 ablation, (e) Proxy associations."""
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.15], hspace=0.42, wspace=0.25)

    fdf = fairness_df.set_index("Model").loc[MODEL_ORDER]

    # (a) Gender disparities heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    g_mat = fdf[["Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR"]]
    g_mat.columns = ["DP", "TPR/EO", "FPR"]
    sns.heatmap(g_mat, annot=True, fmt=".3f", cmap="viridis", ax=ax1, cbar_kws={"label": "Absolute gap"})
    ax1.set_title("(a) Gender-Associated Disparities (Female vs Male)")

    # (b) Age disparities heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    a_mat = fdf[["Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR"]]
    a_mat.columns = ["DP", "TPR/EO", "FPR"]
    sns.heatmap(a_mat, annot=True, fmt=".3f", cmap="viridis", ax=ax2, cbar_kws={"label": "Absolute gap"})
    ax2.set_title(f"(b) Age-Associated Disparities (Age >= {PRIMARY_AGE_CUTOFF} vs < {PRIMARY_AGE_CUTOFF})")

    # (c) XGBoost paired CV fairness after excluding gender
    ax3 = fig.add_subplot(gs[1, 0])
    metrics = ["Gender_Delta_DP", "Gender_Delta_EO", "Gender_Delta_FPR"]
    labels = ["DP", "TPR/EO", "FPR"]
    sub = xgb_ablation_df.set_index("Measure").loc[metrics]
    ax3.plot(labels, sub["Full_Mean"], "o-", label="With Gender", linewidth=2, color="#1f77b4")
    ax3.plot(labels, sub["Ablated_Mean"], "s-", label="Without Gender", linewidth=2, color="#ff7f0e")
    ax3.set_ylabel("Mean Absolute Disparity (50 CV splits)")
    ax3.set_title("(c) XGBoost Gender Fairness After Excluding Gender")
    ax3.legend()
    ax3.grid(alpha=0.25)

    # (d) Full vs Without Gender+Age dumbbell (Gender DP gap)
    ax4 = fig.add_subplot(gs[1, 1])
    cmp_df = all10_ablation_cmp.set_index("Model").loc[MODEL_ORDER]
    y_pos = np.arange(len(MODEL_ORDER))
    for i, m in enumerate(MODEL_ORDER):
        v_full = cmp_df.loc[m, "Full_Gender_DP"]
        v_abl = cmp_df.loc[m, "Restricted_Gender_DP"]
        ax4.plot([v_full, v_abl], [i, i], color="gray", linewidth=1.2, zorder=1)
    ax4.scatter(cmp_df["Full_Gender_DP"], y_pos, color="#1f77b4", label="Full model", s=45, zorder=2)
    ax4.scatter(cmp_df["Restricted_Gender_DP"], y_pos, color="#d62728", marker="s", label="Without Gender + Age", s=45, zorder=2)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(MODEL_ORDER)
    ax4.set_xlabel("Gender Demographic-Parity Disparity")
    ax4.set_title("(d) Full Model vs Exclusion of Gender and Age")
    ax4.legend(fontsize=8)
    ax4.grid(axis="x", alpha=0.25)

    # (e) Top 15 univariate associations with gender
    ax5 = fig.add_subplot(gs[2, :])
    top_p = proxy_df.sort_values("Abs_PointBiserial", ascending=True).tail(15)
    ax5.barh(top_p["Feature"], top_p["Abs_PointBiserial"], color="#1f77b4")
    ax5.set_xlabel("Absolute Point-Biserial Association with Gender (Female vs Male)")
    ax5.set_title("(e) Strongest Univariate Associations Between Remaining Predictors and Gender")
    ax5.grid(axis="x", alpha=0.25)

    plt.suptitle("Fairness, Protected-Attribute Ablation, and Quantitative Proxy Associations", fontsize=12, fontweight="bold", y=0.995)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_shap_complexity(
    shap_summary_df: pd.DataFrame,
    global_imp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 7: Standardized SHAP complexity (K90, normalized entropy) and Top-15 global drivers."""
    sdf = shap_summary_df.set_index("Model").loc[MODEL_ORDER].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    ax1.scatter(MODEL_ORDER, sdf["K90"], color="#111111", s=65, zorder=3)
    for i, row in sdf.iterrows():
        ax1.annotate(f"{int(row['K90'])}\n(H={row['H_SHAP']:.3f})", (i, row["K90"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax1.set_ylabel("K90 (Features for 90% Absolute SHAP Attribution)")
    ax1.set_xlabel("Candidate Configuration")
    ax1.set_title("(a) Standardized SHAP Explanation Complexity (Lower = More Concentrated)")
    ax1.set_ylim(min(sdf["K90"]) - 3, max(sdf["K90"]) + 5)
    ax1.grid(axis="y", alpha=0.25)

    mean_share = global_imp_df.mean(axis=1).sort_values(ascending=True).tail(15)
    ax2.barh(mean_share.index, mean_share.values, color="#2a6f97")
    ax2.set_xlabel("Mean Normalized Attribution Share Across 10 Models")
    ax2.set_title("(b) Top-15 Global Default Drivers (Model-Agnostic SHAP)")
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_mcda_trajectories(thresh_ranks_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 8: Consensus-rank trajectories across classification thresholds tau."""
    focus_models = ["LR", "GB", "HGB", "LGBM", "XGB", "SVM"]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    markers = {"LR": "o", "GB": "s", "HGB": "^", "LGBM": "D", "XGB": "P", "SVM": "v"}
    for m in focus_models:
        sub = thresh_ranks_df[thresh_ranks_df["Model"] == m].sort_values("Threshold")
        ax.plot(sub["Threshold"], sub["Consensus_Rank"], marker=markers[m], linewidth=2, markersize=6, label=m)
    ax.invert_yaxis()
    ax.set_yticks(range(1, 11))
    ax.set_xticks(sorted(thresh_ranks_df["Threshold"].unique()))
    ax.set_xlabel("Classification Threshold, tau")
    ax.set_ylabel("Consensus Rank (1 is best)")
    ax.set_title("Consensus-Rank Trajectories Across Operating Thresholds", fontweight="bold")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_operating_sensitivity(
    thresh_metrics_df: pd.DataFrame,
    age_cutoff_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 9: Threshold sensitivity (F1, Gender DP, Age DP) and Age-cutoff sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = plt.cm.tab10(np.linspace(0, 1, len(MODEL_ORDER)))

    # (a) Threshold vs F1-score
    ax = axes[0, 0]
    for idx, m in enumerate(MODEL_ORDER):
        sub = thresh_metrics_df[thresh_metrics_df["Model"] == m].sort_values("Threshold")
        ax.plot(sub["Threshold"], sub["F1"], marker="o", markersize=3.5, linewidth=1.4, color=colors[idx], label=m)
    ax.set_title("(a) Classification Threshold vs. F1-Score")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("F1-score")
    ax.grid(alpha=0.25)

    # (b) Threshold vs Gender DP disparity
    ax = axes[0, 1]
    for idx, m in enumerate(MODEL_ORDER):
        sub = thresh_metrics_df[thresh_metrics_df["Model"] == m].sort_values("Threshold")
        ax.plot(sub["Threshold"], sub["Gender_Delta_DP"], marker="o", markersize=3.5, linewidth=1.4, color=colors[idx], label=m)
    ax.set_title("(b) Classification Threshold vs. Gender-Based DP Disparity")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Gender DP disparity")
    ax.grid(alpha=0.25)

    # (c) Threshold vs Age DP disparity
    ax = axes[1, 0]
    for idx, m in enumerate(MODEL_ORDER):
        sub = thresh_metrics_df[thresh_metrics_df["Model"] == m].sort_values("Threshold")
        ax.plot(sub["Threshold"], sub["Age_Delta_DP"], marker="o", markersize=3.5, linewidth=1.4, color=colors[idx], label=m)
    ax.set_title("(c) Classification Threshold vs. Age-Based DP Disparity")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Age DP disparity")
    ax.grid(alpha=0.25)

    # (d) Age cutoff vs mean absolute age-based fairness across models
    ax = axes[1, 1]
    grp = age_cutoff_df.groupby("Cutoff")[["Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR"]].mean().reset_index()
    ax.plot(grp["Cutoff"], grp["Age_Delta_DP"], "o-", label="DP", linewidth=2)
    ax.plot(grp["Cutoff"], grp["Age_Delta_EO"], "s-", label="EO", linewidth=2)
    ax.plot(grp["Cutoff"], grp["Age_Delta_FPR"], "^-", label="FPR", linewidth=2)
    ax.axvline(PRIMARY_AGE_CUTOFF, linestyle="--", color="gray", linewidth=1.2)
    ax.text(PRIMARY_AGE_CUTOFF + 0.15, grp[["Age_Delta_DP", "Age_Delta_EO", "Age_Delta_FPR"]].values.max() * 0.78, "Primary cutoff", rotation=90, va="top", color="gray", fontsize=8)
    ax.set_title("(d) Age Cutoff vs. Mean Age-Based Fairness Measures")
    ax.set_xlabel("Age cutoff (years)")
    ax.set_ylabel("Mean absolute disparity")
    ax.legend()
    ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    plt.suptitle("Sensitivity to Operating Definitions (Classification Threshold and Age Cutoff)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_mcda_rank_acceptability(acceptability_df: pd.DataFrame, out_path: Path) -> None:
    """Monte Carlo Dirichlet(1,1,1,1,1) rank acceptability heatmap across 10,000 weight draws."""
    mat = acceptability_df.set_index("Model").loc[MODEL_ORDER]
    mat.columns = [c.replace("Rank_", "R") for c in mat.columns]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.heatmap(mat * 100.0, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Acceptability (%)"}, ax=ax)
    ax.set_title("Monte Carlo Weight Sensitivity: Consensus Rank Acceptability (% across 10,000 Dirichlet Draws)", fontweight="bold")
    ax.set_xlabel("Consensus Rank (R1 = Best)")
    ax.set_ylabel("Candidate Configuration")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
