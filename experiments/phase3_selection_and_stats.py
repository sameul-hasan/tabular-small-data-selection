"""Phase 3: Data-Dependent Model Selection (LODO CV) & Demšar Statistical Validation.

Evaluates two lightweight, training-set-only selectors on the 20-dataset Phase 2
benchmark (480 problem instances x 5 model families = 2,400 rows):
  1. Simple If-Else Rule  : DecisionTreeRegressor(max_depth=3, min_samples_leaf=20)
  2. Smart Meta-Predictor : RandomForestRegressor(n_estimators=200, max_depth=6)

Both predict the 5-dimensional zero-centered ROC-AUC advantage vector strictly
from 13 cheap training-set meta-features under 20-fold Leave-One-Dataset-Out
(LODO) cross-validation (COSEAL 2025 standard).

Compares against:
  - Always-CatBoost, Always-Random Forest, Always-XGBoost, Always-MLP, Always-Linear
  - Conventional Inner-CV Selection (picks argmax inner_cv_auc, pays all 5 HPOs)
  - Oracle Upper Bound

Runs Demšar (2006) statistical tests across N = 20 independent datasets:
  - Friedman chi-square + Nemenyi Critical Difference (alpha = 0.05)
  - Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor, export_text

RESULTS_DIR = Path(__file__).resolve().parent / "results"
BENCH_CSV = RESULTS_DIR / "phase2_benchmark.csv"
META_CSV = RESULTS_DIR / "phase2_metafeatures.csv"

LODO_SUMMARY_CSV = RESULTS_DIR / "phase3_lodo_summary.csv"
STATS_CSV = RESULTS_DIR / "phase3_stats_tests.csv"
RULES_TXT = RESULTS_DIR / "phase3_decision_rules.txt"
FIG1_PATH = RESULTS_DIR / "phase3_fig1_crossovers_and_noise.png"
FIG2_PATH = RESULTS_DIR / "phase3_fig2_cd_and_pareto.png"

MODEL_ORDER = [
    "CatBoost",
    "Random Forest",
    "XGBoost",
    "MLP",
    "Linear (LogReg)",
]

META_FEATURES = [
    "n_train",
    "p_raw",
    "p_num",
    "p_cat",
    "p_over_n",
    "minority_rate",
    "missing_pct",
    "median_abs_skew",
    "linear_cv_auc",
    "tree3_cv_auc",
    "nonlinearity_gap",
    "linear_cv_std",
    "tree3_cv_std",
]

INSTANCE_KEYS = [
    "data_id",
    "dataset",
    "domain",
    "experiment",
    "n_train",
    "noise_type",
    "noise_level",
    "seed",
]


def load_joined_instances() -> pd.DataFrame:
    """Load and join Phase 2 benchmark results and meta-features into 480 instances."""
    bench = pd.read_csv(BENCH_CSV)
    meta = pd.read_csv(META_CSV)

    pivots = {}
    for metric in ("roc_auc", "inner_cv_auc", "hpo_time_ms", "fit_time_ms", "model_size_kb"):
        p = bench.pivot(index=INSTANCE_KEYS, columns="model", values=metric)
        p.columns = [f"{metric}__{m}" for m in p.columns]
        pivots[metric] = p

    wide = pd.concat(pivots.values(), axis=1).reset_index()
    join_keys = ["data_id", "dataset", "domain", "experiment", "n_train", "noise_type", "noise_level", "seed"]
    merged = wide.merge(meta[join_keys + META_FEATURES[1:] + ["meta_time_ms"]], on=join_keys, how="inner")
    if len(merged) != 480:
        raise ValueError(f"Expected 480 joined instances, got {len(merged)}")
    return merged


def run_lodo_selection(df: pd.DataFrame) -> pd.DataFrame:
    """Run 20-fold Leave-One-Dataset-Out CV for Simple If-Else Rule and Smart Meta-Predictor."""
    auc_cols = [f"roc_auc__{m}" for m in MODEL_ORDER]
    inner_cols = [f"inner_cv_auc__{m}" for m in MODEL_ORDER]

    auc_mat = df[auc_cols].to_numpy()
    inner_mat = df[inner_cols].to_numpy()
    # Zero-centered advantage vector per instance
    adv_mat = auc_mat - auc_mat.mean(axis=1, keepdims=True)
    X_meta = df[META_FEATURES].to_numpy()
    data_ids = df["data_id"].to_numpy()

    tree_preds = np.zeros_like(adv_mat)
    rf_preds = np.zeros_like(adv_mat)

    for held_out_id in np.unique(data_ids):
        test_mask = data_ids == held_out_id
        train_mask = ~test_mask

        tree_sel = DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=20,
            random_state=42,
        )
        tree_sel.fit(X_meta[train_mask], adv_mat[train_mask])
        tree_preds[test_mask] = tree_sel.predict(X_meta[test_mask])

        rf_sel = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=1,
        )
        rf_sel.fit(X_meta[train_mask], adv_mat[train_mask])
        rf_preds[test_mask] = rf_sel.predict(X_meta[test_mask])

    out = df[INSTANCE_KEYS + ["meta_time_ms"]].copy()
    oracle_idx = np.argmax(auc_mat, axis=1)
    inner_idx = np.argmax(inner_mat, axis=1)
    tree_idx = np.argmax(tree_preds, axis=1)
    rf_idx = np.argmax(rf_preds, axis=1)

    hpo_mat = df[[f"hpo_time_ms__{m}" for m in MODEL_ORDER]].to_numpy()
    fit_mat = df[[f"fit_time_ms__{m}" for m in MODEL_ORDER]].to_numpy()
    row_idx = np.arange(len(df))

    out["Oracle (Upper Bound)"] = auc_mat[row_idx, oracle_idx]
    out["Inner-CV Selection"] = auc_mat[row_idx, inner_idx]
    out["Smart Meta-Predictor (LODO)"] = auc_mat[row_idx, rf_idx]
    out["Simple If-Else Rule (LODO)"] = auc_mat[row_idx, tree_idx]

    out["choice__Oracle"] = [MODEL_ORDER[i] for i in oracle_idx]
    out["choice__Inner-CV"] = [MODEL_ORDER[i] for i in inner_idx]
    out["choice__SmartMeta"] = [MODEL_ORDER[i] for i in rf_idx]
    out["choice__IfElse"] = [MODEL_ORDER[i] for i in tree_idx]

    # Total CPU cost (ms)
    out["cpu_ms__Oracle (Upper Bound)"] = hpo_mat[row_idx, oracle_idx] + fit_mat[row_idx, oracle_idx]
    out["cpu_ms__Inner-CV Selection"] = hpo_mat.sum(axis=1) + fit_mat.sum(axis=1)
    out["cpu_ms__Smart Meta-Predictor (LODO)"] = (
        df["meta_time_ms"].to_numpy() + hpo_mat[row_idx, rf_idx] + fit_mat[row_idx, rf_idx]
    )
    out["cpu_ms__Simple If-Else Rule (LODO)"] = (
        df["meta_time_ms"].to_numpy() + hpo_mat[row_idx, tree_idx] + fit_mat[row_idx, tree_idx]
    )

    for m_idx, m in enumerate(MODEL_ORDER):
        col = f"Always {m}"
        out[col] = auc_mat[:, m_idx]
        out[f"cpu_ms__{col}"] = hpo_mat[:, m_idx] + fit_mat[:, m_idx]

    return out


def summarize_strategies(lodo_df: pd.DataFrame) -> pd.DataFrame:
    """Compute overall ROC-AUC, Regret vs Oracle, CPU time, and speedup vs Inner-CV."""
    strategies = [
        "Oracle (Upper Bound)",
        "Inner-CV Selection",
        "Smart Meta-Predictor (LODO)",
        "Simple If-Else Rule (LODO)",
    ] + [f"Always {m}" for m in MODEL_ORDER]

    inner_median_cpu = float(lodo_df["cpu_ms__Inner-CV Selection"].median())
    oracle_auc = lodo_df["Oracle (Upper Bound)"]

    rows = []
    for strat in strategies:
        auc = lodo_df[strat]
        cpu = lodo_df[f"cpu_ms__{strat}"]
        rows.append(
            {
                "strategy": strat,
                "mean_roc_auc": round(float(auc.mean()), 5),
                "mean_regret_vs_oracle": round(float((oracle_auc - auc).mean()), 5),
                "median_cpu_ms": round(float(cpu.median()), 1),
                "mean_cpu_ms": round(float(cpu.mean()), 1),
                "speedup_vs_inner_cv": round(inner_median_cpu / float(cpu.median()), 2),
            }
        )
    return pd.DataFrame(rows)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a list of raw p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    prev_max = 0.0
    for rank_pos, orig_idx in enumerate(order):
        adj = min(1.0, p_values[orig_idx] * (m - rank_pos))
        prev_max = max(prev_max, adj)
        adjusted[orig_idx] = prev_max
    return adjusted.tolist()


def run_demsar_tests(
    df: pd.DataFrame,
    lodo_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    """Run Friedman + Nemenyi CD + paired Wilcoxon-Holm tests over N=20 datasets."""
    stat_rows: list[dict[str, object]] = []

    # 1. Per-regime Friedman tests across the 5 base models (N = 20 datasets)
    regimes = [
        ("n=100 (0% noise)", (df["experiment"] == "sample_size") & (df["n_train"] == 100)),
        ("n=250 (0% noise)", (df["experiment"] == "sample_size") & (df["n_train"] == 250)),
        ("n=500 (0% noise)", (df["experiment"] == "sample_size") & (df["n_train"] == 500)),
        ("n=1000 (0% noise)", (df["experiment"] == "sample_size") & (df["n_train"] == 1000)),
        ("20% Label Noise (n=500)", (df["noise_type"] == "label_noise") & (df["noise_level"] == 0.20)),
        ("20% Feature Noise (n=500)", (df["noise_type"] == "feature_noise") & (df["noise_level"] == 0.20)),
    ]
    base_cols = [f"roc_auc__{m}" for m in MODEL_ORDER]
    for label, mask in regimes:
        ds_means = df.loc[mask].groupby("data_id")[base_cols].mean()
        n_ds, k = ds_means.shape
        stat, p_val = friedmanchisquare(*[ds_means[c].to_numpy() for c in base_cols])
        # Average rank (1 = highest AUC)
        ranks = np.mean([rankdata(-ds_means.iloc[i].to_numpy()) for i in range(n_ds)], axis=0)
        q_alpha = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
        cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_ds))
        stat_rows.append(
            {
                "scope": f"Base Models: {label}",
                "test": "Friedman",
                "comparison": "All 5 models",
                "statistic": round(float(stat), 4),
                "p_value": float(p_val),
                "p_holm": np.nan,
                "nemenyi_cd_005": round(float(cd), 4),
                "detail": "; ".join(f"{m}={r:.2f}" for m, r in zip(MODEL_ORDER, ranks)),
            }
        )

    # 2. Overall Friedman + Nemenyi CD across all 8 deployable strategies (N = 20 datasets)
    deployable = [
        "Inner-CV Selection",
        "Smart Meta-Predictor (LODO)",
        "Simple If-Else Rule (LODO)",
    ] + [f"Always {m}" for m in MODEL_ORDER]

    ds_strat = lodo_df.groupby("data_id")[deployable].mean()
    n_ds, k = ds_strat.shape
    f_stat, f_p = friedmanchisquare(*[ds_strat[c].to_numpy() for c in deployable])
    avg_ranks_arr = np.mean([rankdata(-ds_strat.iloc[i].to_numpy()) for i in range(n_ds)], axis=0)
    avg_ranks = dict(zip(deployable, avg_ranks_arr))
    q_alpha = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
    overall_cd = float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_ds)))

    stat_rows.append(
        {
            "scope": "Deployable Strategies (Overall 480 instances)",
            "test": "Friedman",
            "comparison": "All 8 strategies",
            "statistic": round(float(f_stat), 4),
            "p_value": float(f_p),
            "p_holm": np.nan,
            "nemenyi_cd_005": round(overall_cd, 4),
            "detail": "; ".join(f"{s}={avg_ranks[s]:.2f}" for s in deployable),
        }
    )

    # 3. Pairwise Wilcoxon signed-rank + Holm-Bonferroni for Smart Meta & If-Else Rule
    comparators = ["Inner-CV Selection"] + [f"Always {m}" for m in MODEL_ORDER]
    for selector in ("Smart Meta-Predictor (LODO)", "Simple If-Else Rule (LODO)"):
        raw_ps: list[float] = []
        temp_rows: list[dict[str, object]] = []
        for comp in comparators:
            diff = ds_strat[selector].to_numpy() - ds_strat[comp].to_numpy()
            if np.allclose(diff, 0.0):
                w_stat, p_val = 0.0, 1.0
            else:
                w_stat, p_val = wilcoxon(ds_strat[selector], ds_strat[comp])
            wins = int(np.sum(diff > 0))
            raw_ps.append(float(p_val))
            temp_rows.append(
                {
                    "scope": f"Pairwise vs {selector}",
                    "test": "Wilcoxon",
                    "comparison": f"{selector} vs {comp}",
                    "statistic": round(float(w_stat), 4),
                    "p_value": float(p_val),
                    "p_holm": 0.0,
                    "nemenyi_cd_005": np.nan,
                    "detail": f"wins={wins}/20, mean_diff={diff.mean():+.5f}",
                }
            )
        adj_ps = holm_bonferroni(raw_ps)
        for r, adj in zip(temp_rows, adj_ps):
            r["p_holm"] = float(adj)
        stat_rows.extend(temp_rows)

    return pd.DataFrame(stat_rows), avg_ranks, deployable


def export_human_readable_rules(df: pd.DataFrame) -> None:
    """Fit depth-3 tree on all 480 instances to export the practitioner If-Else rule."""
    auc_cols = [f"roc_auc__{m}" for m in MODEL_ORDER]
    auc_mat = df[auc_cols].to_numpy()
    adv_mat = auc_mat - auc_mat.mean(axis=1, keepdims=True)
    X_meta = df[META_FEATURES].to_numpy()

    tree_full = DecisionTreeRegressor(
        max_depth=3,
        min_samples_leaf=20,
        random_state=42,
    )
    tree_full.fit(X_meta, adv_mat)

    tree_text = export_text(tree_full, feature_names=META_FEATURES, decimals=3)
    leaf_ids = tree_full.apply(X_meta)
    pred_adv = tree_full.predict(X_meta)

    lines = [
        "INTERPRETABLE DEPTH-3 DECISION RULE (Trained on all 480 instances for interpretation)",
        "Note: All generalization metrics in Phase 3 were evaluated strictly via 20-fold LODO CV.",
        "=" * 84,
        tree_text,
        "=" * 84,
        "LEAF SUMMARY (Predicted Best Model per Leaf):",
    ]
    for leaf_id in sorted(np.unique(leaf_ids)):
        mask = leaf_ids == leaf_id
        mean_vec = pred_adv[mask].mean(axis=0)
        best_idx = int(np.argmax(mean_vec))
        adv_str = ", ".join(f"{m}={v:+.4f}" for m, v in zip(MODEL_ORDER, mean_vec))
        lines.append(
            f"  Leaf {leaf_id:>2} (n={int(mask.sum()):>3}): Recommend -> {MODEL_ORDER[best_idx]:<15} | {adv_str}"
        )

    RULES_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_fig1_crossovers_and_noise(df: pd.DataFrame) -> None:
    """Save 20-dataset sample-size crossover curves and noise robustness curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), sharey=True)
    colors = {
        "CatBoost": "#F28E2B",
        "Random Forest": "#59A14F",
        "XGBoost": "#E15759",
        "MLP": "#B07AA1",
        "Linear (LogReg)": "#4E79A7",
    }
    markers = {
        "CatBoost": "D",
        "Random Forest": "s",
        "XGBoost": "^",
        "MLP": "v",
        "Linear (LogReg)": "o",
    }

    # Left: Sample Size
    ax0 = axes[0]
    ss = df[df["experiment"] == "sample_size"]
    for m in MODEL_ORDER:
        col = f"roc_auc__{m}"
        ds_means = ss.groupby(["data_id", "n_train"])[col].mean().reset_index()
        stats = ds_means.groupby("n_train")[col].agg(["mean", "sem"]).reset_index()
        ax0.errorbar(
            stats["n_train"],
            stats["mean"],
            yerr=stats["sem"],
            label=m,
            color=colors[m],
            marker=markers[m],
            linewidth=2.0,
            capsize=3,
        )
    ax0.set_title("A. Sample Size Effect (20 OpenML Datasets, 0% Noise)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Training Sample Size (n_train)", fontsize=10)
    ax0.set_ylabel("Mean Clean Holdout Test ROC-AUC (+/- SE)", fontsize=10)
    ax0.set_xticks([100, 250, 500, 1000])
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: Label Noise vs Feature Noise at n=500
    ax1 = axes[1]
    n500 = df[df["n_train"] == 500].copy()
    cond_order = [
        ("none", 0.0, "0%\nClean"),
        ("label_noise", 0.10, "10%\nLabel"),
        ("label_noise", 0.20, "20%\nLabel"),
        ("feature_noise", 0.10, "10%\nFeature"),
        ("feature_noise", 0.20, "20%\nFeature"),
    ]
    x_pos = np.arange(len(cond_order))
    for m in MODEL_ORDER:
        col = f"roc_auc__{m}"
        means, sems = [], []
        for nt, nl, _ in cond_order:
            sub = n500[(n500["noise_type"] == nt) & (n500["noise_level"] == nl)]
            ds_m = sub.groupby("data_id")[col].mean()
            means.append(float(ds_m.mean()))
            sems.append(float(ds_m.sem()))
        ax1.errorbar(
            x_pos,
            means,
            yerr=sems,
            label=m,
            color=colors[m],
            marker=markers[m],
            linewidth=2.0,
            capsize=3,
        )
    ax1.axvline(2.5, color="gray", linestyle=":", linewidth=1.2)
    ax1.set_title("B. Label Noise vs. Feature Noise (n_train=500)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Training-Set Corruption Regime", fontsize=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([c[2] for c in cond_order], fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Phase 3: 20-Dataset Generalization Across Sample Sizes & Noise (Mean +/- SE)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG1_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_cd_and_pareto(
    summary_df: pd.DataFrame,
    avg_ranks: dict[str, float],
    cd: float,
) -> None:
    """Save Critical Difference (CD) rank plot and Accuracy-CPU Pareto frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: Horizontal Average Rank + Nemenyi CD Bar
    ax0 = axes[0]
    sorted_items = sorted(avg_ranks.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_items]
    ranks = [x[1] for x in sorted_items]
    y_pos = np.arange(len(names))

    bar_colors = []
    for n in names:
        if "Smart Meta" in n or "If-Else" in n:
            bar_colors.append("#2A9D8F")
        elif "Inner-CV" in n:
            bar_colors.append("#E76F51")
        else:
            bar_colors.append("#5C7AEA")

    ax0.barh(y_pos, ranks, color=bar_colors, alpha=0.88, height=0.6)
    ax0.axvline(ranks[0] + cd, color="crimson", linestyle="--", linewidth=1.6, label=f"Best + Nemenyi CD ({cd:.2f})")
    for idx, r in enumerate(ranks):
        ax0.text(r + 0.08, idx, f"{r:.2f}", va="center", fontsize=9)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(names, fontsize=9)
    ax0.invert_yaxis()
    ax0.set_xlim(0, max(ranks) + 1.1)
    ax0.set_xlabel("Average Friedman Rank across 20 Datasets (Lower = Better)", fontsize=10)
    ax0.set_title("A. Demšar Rank Comparison (N=20, alpha=0.05)", fontsize=11, fontweight="bold")
    ax0.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax0.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: Accuracy vs CPU Pareto Frontier
    ax1 = axes[1]
    deploy_df = summary_df[summary_df["strategy"] != "Oracle (Upper Bound)"].copy()
    for _, row in deploy_df.iterrows():
        strat = str(row["strategy"])
        x_val = float(row["median_cpu_ms"])
        y_val = float(row["mean_roc_auc"])
        if "Smart Meta" in strat or "If-Else" in strat:
            color, marker, size = "#2A9D8F", "*", 170
        elif "Inner-CV" in strat:
            color, marker, size = "#E76F51", "X", 110
        else:
            color, marker, size = "#5C7AEA", "o", 80
        ax1.scatter(x_val, y_val, color=color, marker=marker, s=size, zorder=4)
        short_name = strat.replace(" (LODO)", "").replace("Always ", "")
        ax1.annotate(
            short_name,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("Median Total CPU Time per Task (ms, log scale)", fontsize=10)
    ax1.set_ylabel("Mean Clean Holdout Test ROC-AUC (480 tasks)", fontsize=10)
    ax1.set_title("B. Accuracy–Compute Pareto Trade-off", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Phase 3: LODO Selector Validation — Statistical Ranks & Compute Efficiency",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG2_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Execute Phase 3 LODO CV, Demšar statistical tests, and figure generation."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_joined_instances()
    lodo_df = run_lodo_selection(df)
    summary_df = summarize_strategies(lodo_df)
    stats_df, avg_ranks, _ = run_demsar_tests(df, lodo_df)

    summary_df.to_csv(LODO_SUMMARY_CSV, index=False)
    stats_df.to_csv(STATS_CSV, index=False)
    export_human_readable_rules(df)

    overall_cd = float(
        stats_df.loc[
            stats_df["scope"] == "Deployable Strategies (Overall 480 instances)",
            "nemenyi_cd_005",
        ].iloc[0]
    )
    plot_fig1_crossovers_and_noise(df)
    plot_fig2_cd_and_pareto(summary_df, avg_ranks, overall_cd)

    print("=" * 84)
    print("1. LODO MODEL SELECTION SUMMARY (480 INSTANCES ACROSS 20 OPENML DATASETS)")
    print("=" * 84)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 84)
    print("2. SELECTION FREQUENCY ACROSS 480 LODO INSTANCES")
    print("=" * 84)
    for col in ("choice__Oracle", "choice__Inner-CV", "choice__SmartMeta", "choice__IfElse"):
        counts = lodo_df[col].value_counts().to_dict()
        print(f"  {col:<20}: {counts}")

    print("\n" + "=" * 84)
    print("3. DEMŠAR (2006) STATISTICAL TESTS (N = 20 INDEPENDENT DATASETS)")
    print("=" * 84)
    print(stats_df.to_string(index=False))

    print(f"\nSaved LODO summary : {LODO_SUMMARY_CSV}")
    print(f"Saved stats tests  : {STATS_CSV}")
    print(f"Saved rules text   : {RULES_TXT}")
    print(f"Saved Figure 1     : {FIG1_PATH}")
    print(f"Saved Figure 2     : {FIG2_PATH}")


if __name__ == "__main__":
    main()
