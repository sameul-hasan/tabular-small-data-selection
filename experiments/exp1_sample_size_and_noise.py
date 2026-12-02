"""Experiment 1: Sample Size and Noise Robustness Across Five Tabular Model Families.

Tests two core research hypotheses on a controlled synthetic classification benchmark
with a locked, clean holdout test set (n_test = 1,000):
  - Exp 1A (Sample Size): n_train in {100, 250, 500, 1000} with 0% noise.
  - Exp 1B (Noise Robustness at n_train = 500):
      * Label noise: flip {0%, 10%, 20%} of training labels at random.
      * Feature noise: corrupt {0%, 10%, 20%} of training cells with N(0, (2 * std_j)^2)
        computed strictly from X_train (no test leakage).

Models compared (CPU-only, single-threaded for fair timing):
  1. Regularized Linear (StandardScaler + LogisticRegression)
  2. Random Forest
  3. XGBoost
  4. CatBoost
  5. MLP (StandardScaler + MLPClassifier)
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
SAMPLE_SIZES = (100, 250, 500, 1000)
NOISE_LEVELS = (0.0, 0.10, 0.20)
NOISE_SAMPLE_SIZE = 500

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_PATH = RESULTS_DIR / "exp1_results.csv"
PLOT_PATH = RESULTS_DIR / "exp1_learning_curves.png"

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


def make_benchmark_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic tabular dataset and lock away a clean holdout test set."""
    X, y = make_classification(
        n_samples=3000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        n_clusters_per_class=2,
        class_sep=1.0,
        flip_y=0.0,
        random_state=DATA_SEED,
    )
    X_pool, X_test, y_pool, y_test = train_test_split(
        X,
        y,
        test_size=1000,
        stratify=y,
        random_state=DATA_SEED,
    )
    return X_pool, X_test, y_pool, y_test


def inject_label_noise(y_train: np.ndarray, level: float, seed: int) -> np.ndarray:
    """Flip `level` fraction of training labels randomly; test labels stay clean."""
    y_noisy = y_train.copy()
    if level <= 0.0:
        return y_noisy
    rng = np.random.default_rng(seed + 1000)
    n_flip = int(round(level * len(y_noisy)))
    flip_idx = rng.choice(len(y_noisy), size=n_flip, replace=False)
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
    return y_noisy


def inject_feature_noise(X_train: np.ndarray, level: float, seed: int) -> np.ndarray:
    """Corrupt `level` fraction of training cells with N(0, (2 * std_j)^2) noise."""
    X_noisy = X_train.copy()
    if level <= 0.0:
        return X_noisy
    rng = np.random.default_rng(seed + 2000)
    feat_std = np.std(X_noisy, axis=0)
    feat_std = np.where(feat_std > 0.0, feat_std, 1.0)
    mask = rng.random(X_noisy.shape) < level
    noise = rng.normal(loc=0.0, scale=2.0 * feat_std, size=X_noisy.shape)
    X_noisy[mask] += noise[mask]
    return X_noisy


def evaluate_condition(
    experiment: str,
    n_train: int,
    noise_type: str,
    noise_level: float,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict[str, object]]:
    """Run all 5 models across SEEDS for one (n_train, noise_type, noise_level) cell."""
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        X_sub, _, y_sub, _ = train_test_split(
            X_pool,
            y_pool,
            train_size=n_train,
            stratify=y_pool,
            random_state=seed,
        )
        if noise_type == "label_noise":
            X_tr = X_sub
            y_tr = inject_label_noise(y_sub, noise_level, seed)
        elif noise_type == "feature_noise":
            X_tr = inject_feature_noise(X_sub, noise_level, seed)
            y_tr = y_sub
        else:
            X_tr = X_sub
            y_tr = y_sub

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
                    "n_train": n_train,
                    "noise_type": noise_type,
                    "noise_level": noise_level,
                    "seed": seed,
                    "model": model_name,
                    "roc_auc": float(roc_auc_score(y_test, y_prob)),
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "fit_time_ms": fit_time_ms,
                    "infer_time_ms": infer_time_ms,
                }
            )
    return rows


def print_summary_table(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    col_formatter=None,
) -> None:
    """Print mean +/- std ROC-AUC and mean fit time table to stdout."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    summary = (
        df.groupby(["model", group_col], observed=True)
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
    auc_pivot = summary.pivot(index="model", columns=group_col, values="auc_str").loc[
        MODEL_ORDER
    ]
    if col_formatter is not None:
        auc_pivot.columns = [col_formatter(c) for c in auc_pivot.columns]
    print("Test ROC-AUC (mean +/- std over 3 seeds):")
    print(auc_pivot.to_string())

    fit_pivot = (
        summary.pivot(index="model", columns=group_col, values="fit_ms")
        .loc[MODEL_ORDER]
        .round(1)
    )
    if col_formatter is not None:
        fit_pivot.columns = [col_formatter(c) for c in fit_pivot.columns]
    print("\nMean CPU Fit Time (ms, single-threaded):")
    print(fit_pivot.to_string())


def save_three_panel_plot(df: pd.DataFrame) -> None:
    """Create and save the 3-panel learning curve & noise robustness figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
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

    panels = [
        (
            axes[0],
            df[df["experiment"] == "exp1a_sample_size"],
            "n_train",
            "Exp 1A: Sample Size (0% Noise)",
            "Training Samples (n_train)",
            None,
        ),
        (
            axes[1],
            df[
                (df["experiment"] == "exp1b_noise")
                & (df["noise_type"] == "label_noise")
            ],
            "noise_level",
            "Exp 1B: Label Noise (n_train=500)",
            "Flipped Training Labels (%)",
            lambda x: f"{int(round(x * 100))}%",
        ),
        (
            axes[2],
            df[
                (df["experiment"] == "exp1b_noise")
                & (df["noise_type"] == "feature_noise")
            ],
            "noise_level",
            "Exp 1B: Feature Noise (n_train=500)",
            "Corrupted Feature Cells (%)",
            lambda x: f"{int(round(x * 100))}%",
        ),
    ]

    for ax, sub_df, x_col, title, xlabel, x_fmt in panels:
        stats = (
            sub_df.groupby(["model", x_col], observed=True)["roc_auc"]
            .agg(["mean", "std"])
            .reset_index()
        )
        for model_name in MODEL_ORDER:
            m_df = stats[stats["model"] == model_name].sort_values(x_col)
            x_vals = m_df[x_col].to_numpy()
            means = m_df["mean"].to_numpy()
            stds = m_df["std"].to_numpy()
            ax.plot(
                x_vals,
                means,
                label=model_name,
                color=colors[model_name],
                marker=markers[model_name],
                linewidth=2.0,
            )
            ax.fill_between(
                x_vals,
                means - stds,
                means + stds,
                color=colors[model_name],
                alpha=0.12,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ticks = sorted(sub_df[x_col].unique())
        ax.set_xticks(ticks)
        if x_fmt is not None:
            ax.set_xticklabels([x_fmt(t) for t in ticks])

    axes[0].set_ylabel("Clean Holdout Test ROC-AUC", fontsize=10)
    axes[2].legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.suptitle(
        "Experiment 1: Sample Efficiency & Noise Robustness (n_test=1000, 3 seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Experiment 1A (sample size) and 1B (label & feature noise)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_pool, X_test, y_pool, y_test = make_benchmark_split()

    all_rows: list[dict[str, object]] = []

    # Exp 1A: Sample size sweep with 0% noise
    for n_train in SAMPLE_SIZES:
        all_rows.extend(
            evaluate_condition(
                experiment="exp1a_sample_size",
                n_train=n_train,
                noise_type="none",
                noise_level=0.0,
                X_pool=X_pool,
                y_pool=y_pool,
                X_test=X_test,
                y_test=y_test,
            )
        )

    # Exp 1B: Controlled label noise & feature noise at n_train = 500
    for noise_type in ("label_noise", "feature_noise"):
        for level in NOISE_LEVELS:
            all_rows.extend(
                evaluate_condition(
                    experiment="exp1b_noise",
                    n_train=NOISE_SAMPLE_SIZE,
                    noise_type=noise_type,
                    noise_level=level,
                    X_pool=X_pool,
                    y_pool=y_pool,
                    X_test=X_test,
                    y_test=y_test,
                )
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(CSV_PATH, index=False)
    save_three_panel_plot(df)

    print_summary_table(
        df[df["experiment"] == "exp1a_sample_size"],
        group_col="n_train",
        title="EXP 1A: SAMPLE SIZE EFFECT (0% NOISE, CLEAN TEST n=1000)",
    )
    print_summary_table(
        df[(df["experiment"] == "exp1b_noise") & (df["noise_type"] == "label_noise")],
        group_col="noise_level",
        title="EXP 1B-1: LABEL NOISE ROBUSTNESS (n_train=500, CLEAN TEST n=1000)",
        col_formatter=lambda x: f"{int(round(x * 100))}%",
    )
    print_summary_table(
        df[(df["experiment"] == "exp1b_noise") & (df["noise_type"] == "feature_noise")],
        group_col="noise_level",
        title="EXP 1B-2: FEATURE NOISE ROBUSTNESS (n_train=500, CLEAN TEST n=1000)",
        col_formatter=lambda x: f"{int(round(x * 100))}%",
    )
    print(f"\nSaved raw results CSV : {CSV_PATH}")
    print(f"Saved summary plot    : {PLOT_PATH}")


if __name__ == "__main__":
    main()
