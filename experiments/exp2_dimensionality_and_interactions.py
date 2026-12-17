"""Experiment 2: Dimensionality (p/n) and Feature Interaction Stress Tests.

Tests H2 and H3 across five tabular model families on CPU (n_train = 250,
locked clean holdout test set n_test = 1,000, 3 random seeds):
  - Exp 2A (Dimensionality p/n): Fixed 8-feature informative signal with
    uninformative Gaussian noise columns appended to reach p in {10, 25, 50, 100, 200}.
  - Exp 2B (Feature Interactions, p = 10):
      1. Linear Additive target
      2. Pairwise Multiplicative Interactions target
      3. Axis-Aligned Threshold Rules target
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_SEED = 42
SEEDS = (0, 1, 2)
N_TRAIN = 250
N_TEST = 1000
DIM_LIST = (10, 25, 50, 100, 200)
INTERACTION_REGIMES = (
    "Linear Additive",
    "Pairwise Interactions",
    "Threshold Rules",
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_PATH = RESULTS_DIR / "exp2_results.csv"
PLOT_PATH = RESULTS_DIR / "exp2_dim_and_interactions.png"

MODEL_ORDER = [
    "Linear (LogReg)",
    "Random Forest",
    "XGBoost",
    "CatBoost",
    "MLP",
]


def build_models(seed: int) -> dict[str, object]:
    """Instantiate the five model families with matched CPU threading and seed."""
    return {
        "Linear (LogReg)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            depth=4,
            learning_rate=0.1,
            random_seed=seed,
            thread_count=1,
            verbose=0,
        ),
        "MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-3,
                        max_iter=500,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def evaluate_pool_and_test(
    experiment: str,
    condition_name: str,
    condition_value: float | str,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict[str, object]]:
    """Subsample n_train=250 across SEEDS and evaluate all 5 models on locked X_test."""
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        X_tr, _, y_tr, _ = train_test_split(
            X_pool,
            y_pool,
            train_size=N_TRAIN,
            stratify=y_pool,
            random_state=seed,
        )
        for model_name, model in build_models(seed).items():
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            fit_time_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            y_prob = model.predict_proba(X_test)[:, 1]
            infer_time_ms = (time.perf_counter() - t1) * 1000.0

            y_pred = (y_prob >= 0.5).astype(int)
            rows.append(
                {
                    "experiment": experiment,
                    "condition_name": condition_name,
                    "condition_value": condition_value,
                    "n_train": N_TRAIN,
                    "n_features": X_pool.shape[1],
                    "seed": seed,
                    "model": model_name,
                    "roc_auc": float(roc_auc_score(y_test, y_prob)),
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "fit_time_ms": fit_time_ms,
                    "infer_time_ms": infer_time_ms,
                }
            )
    return rows


def run_dimensionality_sweep() -> list[dict[str, object]]:
    """Exp 2A: Keep 8 informative features fixed and append uninformative noise columns."""
    X_base, y_base = make_classification(
        n_samples=2000,
        n_features=8,
        n_informative=8,
        n_redundant=0,
        n_clusters_per_class=2,
        class_sep=1.0,
        flip_y=0.0,
        random_state=DATA_SEED,
    )
    X_pool_base, X_test_base, y_pool, y_test = train_test_split(
        X_base,
        y_base,
        test_size=N_TEST,
        stratify=y_base,
        random_state=DATA_SEED,
    )

    rows: list[dict[str, object]] = []
    for p in DIM_LIST:
        n_noise_cols = p - 8
        rng = np.random.default_rng(DATA_SEED + p)
        pool_noise = rng.normal(0.0, 1.0, size=(X_pool_base.shape[0], n_noise_cols))
        test_noise = rng.normal(0.0, 1.0, size=(X_test_base.shape[0], n_noise_cols))
        X_pool = np.hstack([X_pool_base, pool_noise])
        X_test = np.hstack([X_test_base, test_noise])
        rows.extend(
            evaluate_pool_and_test(
                experiment="exp2a_dimensionality",
                condition_name="p",
                condition_value=p,
                X_pool=X_pool,
                y_pool=y_pool,
                X_test=X_test,
                y_test=y_test,
            )
        )
    return rows


def run_interaction_sweep() -> list[dict[str, object]]:
    """Exp 2B: Compare Linear Additive, Pairwise Interactions, and Threshold Rules."""
    rng = np.random.default_rng(DATA_SEED)
    X = rng.normal(0.0, 1.0, size=(2000, 10))
    eps = rng.normal(0.0, 0.5, size=2000)

    latent_scores = {
        "Linear Additive": (
            1.5 * X[:, 0] - 1.2 * X[:, 1] + 1.0 * X[:, 2] - 0.8 * X[:, 3] + eps
        ),
        "Pairwise Interactions": (
            1.8 * X[:, 0] * X[:, 1]
            - 1.5 * X[:, 2] * X[:, 3]
            + 1.2 * X[:, 4] * X[:, 5]
            + eps
        ),
        "Threshold Rules": (
            2.0 * ((X[:, 0] > 0.0) & (X[:, 1] > 0.0)).astype(float)
            - 2.0 * ((X[:, 2] < 0.0) & (X[:, 3] > 0.0)).astype(float)
            + 1.5 * (X[:, 4] > 0.5).astype(float)
            + eps
        ),
    }

    rows: list[dict[str, object]] = []
    for regime in INTERACTION_REGIMES:
        z = latent_scores[regime]
        y = (z > np.median(z)).astype(int)
        X_pool, X_test, y_pool, y_test = train_test_split(
            X,
            y,
            test_size=N_TEST,
            stratify=y,
            random_state=DATA_SEED,
        )
        rows.extend(
            evaluate_pool_and_test(
                experiment="exp2b_interactions",
                condition_name="regime",
                condition_value=regime,
                X_pool=X_pool,
                y_pool=y_pool,
                X_test=X_test,
                y_test=y_test,
            )
        )
    return rows


def print_summary_table(
    df: pd.DataFrame,
    col_order: list | tuple,
    title: str,
) -> None:
    """Print mean +/- std ROC-AUC and mean fit time table to stdout."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    summary = (
        df.groupby(["model", "condition_value"], observed=True)
        .agg(
            auc_mean=("roc_auc", "mean"),
            auc_std=("roc_auc", "std"),
            fit_ms=("fit_time_ms", "mean"),
        )
        .reset_index()
    )
    summary["auc_str"] = summary.apply(
        lambda r: f"{r['auc_mean']:.3f}+/-{r['auc_std']:.3f}", axis=1
    )
    auc_pivot = summary.pivot(
        index="model", columns="condition_value", values="auc_str"
    ).loc[MODEL_ORDER, list(col_order)]
    print("Test ROC-AUC (mean +/- std over 3 seeds):")
    print(auc_pivot.to_string())

    fit_pivot = (
        summary.pivot(index="model", columns="condition_value", values="fit_ms")
        .loc[MODEL_ORDER, list(col_order)]
        .round(1)
    )
    print("\nMean CPU Fit Time (ms, single-threaded):")
    print(fit_pivot.to_string())


def save_two_panel_plot(df: pd.DataFrame) -> None:
    """Create and save the 2-panel Dimensionality & Feature Interaction figure."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), sharey=True)
    colors = {
        "Linear (LogReg)": "#4E79A7",
        "Random Forest": "#59A14F",
        "XGBoost": "#E15759",
        "CatBoost": "#F28E2B",
        "MLP": "#B07AA1",
    }
    markers = {
        "Linear (LogReg)": "o",
        "Random Forest": "s",
        "XGBoost": "^",
        "CatBoost": "D",
        "MLP": "v",
    }

    # Left panel: Dimensionality p sweep
    ax0 = axes[0]
    dim_df = df[df["experiment"] == "exp2a_dimensionality"].copy()
    dim_df["condition_value"] = dim_df["condition_value"].astype(int)
    dim_stats = (
        dim_df.groupby(["model", "condition_value"], observed=True)["roc_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    for model_name in MODEL_ORDER:
        m_df = dim_stats[dim_stats["model"] == model_name].sort_values(
            "condition_value"
        )
        x_vals = m_df["condition_value"].to_numpy()
        means = m_df["mean"].to_numpy()
        stds = m_df["std"].to_numpy()
        ax0.plot(
            x_vals,
            means,
            label=model_name,
            color=colors[model_name],
            marker=markers[model_name],
            linewidth=2.0,
        )
        ax0.fill_between(
            x_vals,
            means - stds,
            means + stds,
            color=colors[model_name],
            alpha=0.12,
        )
    ax0.set_title("Exp 2A: Dimensionality (n_train=250, 8 signal cols)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Total Features p (p/n from 0.04 to 0.80)", fontsize=10)
    ax0.set_ylabel("Clean Holdout Test ROC-AUC", fontsize=10)
    ax0.set_xticks(list(DIM_LIST))
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Right panel: Grouped bars across interaction regimes
    ax1 = axes[1]
    int_df = df[df["experiment"] == "exp2b_interactions"]
    int_stats = (
        int_df.groupby(["model", "condition_value"], observed=True)["roc_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    x_pos = np.arange(len(INTERACTION_REGIMES))
    width = 0.15
    for idx, model_name in enumerate(MODEL_ORDER):
        offset = (idx - 2) * width
        m_sub = int_stats[int_stats["model"] == model_name].set_index("condition_value")
        means = [m_sub.loc[reg, "mean"] for reg in INTERACTION_REGIMES]
        stds = [m_sub.loc[reg, "std"] for reg in INTERACTION_REGIMES]
        ax1.bar(
            x_pos + offset,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=model_name,
            color=colors[model_name],
            alpha=0.9,
        )
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Chance (0.50)")
    ax1.set_title("Exp 2B: Feature Interaction Complexity (n_train=250, p=10)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Target Structure", fontsize=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(INTERACTION_REGIMES, fontsize=9.5)
    ax1.set_ylim(0.45, 1.02)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Experiment 2: Dimensionality (p/n) & Feature Interactions (n_test=1000, 3 seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Experiment 2A (dimensionality) and 2B (feature interactions)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = run_dimensionality_sweep() + run_interaction_sweep()
    df = pd.DataFrame(all_rows)
    df.to_csv(CSV_PATH, index=False)
    save_two_panel_plot(df)

    dim_df = df[df["experiment"] == "exp2a_dimensionality"].copy()
    dim_df["condition_value"] = dim_df["condition_value"].astype(int)
    print_summary_table(
        dim_df,
        col_order=DIM_LIST,
        title="EXP 2A: DIMENSIONALITY p/n SWEEP (n_train=250, 8 informative cols)",
    )
    print_summary_table(
        df[df["experiment"] == "exp2b_interactions"],
        col_order=INTERACTION_REGIMES,
        title="EXP 2B: FEATURE INTERACTION COMPLEXITY (n_train=250, p=10)",
    )
    print(f"\nSaved raw results CSV : {CSV_PATH}")
    print(f"Saved summary plot    : {PLOT_PATH}")


if __name__ == "__main__":
    main()
