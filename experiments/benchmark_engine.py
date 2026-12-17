"""Phase 2 Benchmark Engine: Fair Nested-CV Tuning, Noise Sweeps, and Meta-Features.

Evaluates the five core model families on the 20-dataset OpenML suite under:
  - Sample-size curves: n_train in {100, 250, 500, 1000} (0% noise)
  - Controlled noise sweeps at n_train = 500:
      * label_noise in {10%, 20%}
      * feature_noise in {10%, 20%}
    (0% noise at n_train = 500 is shared from the sample-size sweep.)

Guarantees:
  - Locked, clean holdout test set (never touched during tuning or noise injection)
  - Leakage-free ColumnTransformer + Pipeline (imputation, OHE, scaling inside CV)
  - Equal 25-trial RandomizedSearchCV budget per model via 3-fold inner StratifiedKFold
  - Incremental auto-save checkpointing for safe pause/resume on CPU
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import skew
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.dataset_catalog import SUMMARY_CSV, load_openml_binary

DATA_SEED = 42
SAMPLE_SIZES = (100, 250, 500, 1000)
NOISE_N_TRAIN = 500
NOISE_LEVELS = (0.10, 0.20)
MODEL_ORDER = [
    "Linear (LogReg)",
    "Random Forest",
    "XGBoost",
    "CatBoost",
    "MLP",
]

DEFAULT_OUT_CSV = Path(__file__).resolve().parent / "results" / "phase2_benchmark.csv"
DEFAULT_META_CSV = Path(__file__).resolve().parent / "results" / "phase2_metafeatures.csv"

BENCH_KEY_COLS = [
    "data_id",
    "experiment",
    "n_train",
    "noise_type",
    "noise_level",
    "seed",
    "model",
]
META_KEY_COLS = ["data_id", "experiment", "n_train", "noise_type", "noise_level", "seed"]


def build_preprocessor(X_df: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer for mixed numeric/categorical frames."""
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        max_categories=30,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_model_specs(
    X_df: pd.DataFrame,
    seed: int,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return base Pipeline and 25-trial hyperparameter search space per model family."""
    C_grid = np.logspace(-3, 2, 12).tolist()
    return {
        "Linear (LogReg)": (
            Pipeline(
                [
                    ("prep", build_preprocessor(X_df, scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            solver="saga",
                            max_iter=1000,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {
                "clf__C": C_grid,
                "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("prep", build_preprocessor(X_df, scale_numeric=False)),
                    ("clf", RandomForestClassifier(random_state=seed, n_jobs=1)),
                ]
            ),
            {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [None, 4, 6, 10, 16],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__max_features": ["sqrt", "log2", 0.5, 0.8],
            },
        ),
        "XGBoost": (
            Pipeline(
                [
                    ("prep", build_preprocessor(X_df, scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=1,
                            verbosity=0,
                        ),
                    ),
                ]
            ),
            {
                "clf__n_estimators": [50, 100, 200, 300],
                "clf__max_depth": [2, 3, 4, 6, 8],
                "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0],
                "clf__reg_lambda": [0.1, 1.0, 5.0, 10.0],
                "clf__min_child_weight": [1, 3, 5, 10],
            },
        ),
        "CatBoost": (
            Pipeline(
                [
                    ("prep", build_preprocessor(X_df, scale_numeric=False)),
                    (
                        "clf",
                        CatBoostClassifier(
                            random_seed=seed,
                            thread_count=1,
                            verbose=0,
                        ),
                    ),
                ]
            ),
            {
                "clf__iterations": [50, 100, 200, 300],
                "clf__depth": [3, 4, 5, 6, 8],
                "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                "clf__l2_leaf_reg": [1.0, 3.0, 7.0, 15.0],
                "clf__subsample": [0.7, 0.85, 1.0],
            },
        ),
        "MLP": (
            Pipeline(
                [
                    ("prep", build_preprocessor(X_df, scale_numeric=True)),
                    ("clf", MLPClassifier(max_iter=400, random_state=seed)),
                ]
            ),
            {
                "clf__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
                "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                "clf__learning_rate_init": [5e-4, 1e-3, 3e-3, 1e-2],
                "clf__activation": ["relu", "tanh"],
                "clf__early_stopping": [False, True],
            },
        ),
    }


def sanitize_dataframe(X: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean columns to int and categoricals to object for safe manipulation."""
    X_clean = X.copy()
    for col in X_clean.columns:
        if pd.api.types.is_bool_dtype(X_clean[col]):
            X_clean[col] = X_clean[col].astype(int)
        elif isinstance(X_clean[col].dtype, pd.CategoricalDtype):
            X_clean[col] = X_clean[col].astype(object)
    return X_clean


def inject_mixed_noise(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    noise_type: str,
    noise_level: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Inject controlled label or mixed-feature noise into training data only."""
    X_out = X_tr.copy()
    y_out = y_tr.copy()
    if noise_level <= 0.0 or noise_type == "none":
        return X_out, y_out

    rng = np.random.default_rng(seed + 5000)
    if noise_type == "label_noise":
        n_flip = int(round(noise_level * len(y_out)))
        flip_pos = rng.choice(len(y_out), size=n_flip, replace=False)
        y_arr = y_out.to_numpy().copy()
        y_arr[flip_pos] = 1 - y_arr[flip_pos]
        return X_out, pd.Series(y_arr, index=y_out.index)

    if noise_type == "feature_noise":
        num_cols = X_out.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X_out.columns if c not in num_cols]

        for col in num_cols:
            col_vals = X_out[col].to_numpy(dtype=float, copy=True)
            valid = ~np.isnan(col_vals)
            std_val = float(np.nanstd(col_vals)) if valid.any() else 1.0
            if std_val <= 0.0 or np.isnan(std_val):
                std_val = 1.0
            mask = (rng.random(len(col_vals)) < noise_level) & valid
            col_vals[mask] += rng.normal(0.0, 2.0 * std_val, size=int(mask.sum()))
            X_out[col] = col_vals

        for col in cat_cols:
            col_vals = X_out[col].to_numpy(copy=True)
            non_null = pd.Series(col_vals).dropna().unique()
            if len(non_null) < 2:
                continue
            valid = ~pd.isna(col_vals)
            mask = (rng.random(len(col_vals)) < noise_level) & valid
            for idx in np.where(mask)[0]:
                choices = [v for v in non_null if v != col_vals[idx]]
                if choices:
                    col_vals[idx] = choices[int(rng.integers(0, len(choices)))]
            X_out[col] = col_vals

        return X_out, y_out

    raise ValueError(f"Unknown noise_type: {noise_type}")


def extract_meta_features(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    seed: int,
) -> dict[str, float]:
    """Compute cheap, leakage-free dataset meta-features strictly from (X_tr, y_tr)."""
    t0 = time.perf_counter()
    n_train, p_raw = X_tr.shape
    num_cols = X_tr.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_tr.columns if c not in num_cols]

    skews: list[float] = []
    for col in num_cols:
        vals = X_tr[col].dropna().to_numpy(dtype=float)
        if len(vals) >= 4 and np.std(vals) > 1e-12:
            val_skew = float(abs(skew(vals, bias=False)))
            if np.isfinite(val_skew):
                skews.append(val_skew)
    median_abs_skew = float(np.median(skews)) if skews else 0.0

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    lin_pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_tr, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    tree_pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_tr, scale_numeric=False)),
            ("clf", DecisionTreeClassifier(max_depth=3, random_state=seed)),
        ]
    )

    lin_scores = cross_val_score(lin_pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    tree_scores = cross_val_score(tree_pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")

    lin_mean = float(np.mean(lin_scores))
    tree_mean = float(np.mean(tree_scores))
    meta_time_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "n_train": int(n_train),
        "p_raw": int(p_raw),
        "p_num": len(num_cols),
        "p_cat": len(cat_cols),
        "p_over_n": round(float(p_raw / n_train), 5),
        "minority_rate": round(float(y_tr.mean()), 5),
        "missing_pct": round(float(X_tr.isna().mean().mean() * 100.0), 3),
        "median_abs_skew": round(median_abs_skew, 4),
        "linear_cv_auc": round(lin_mean, 5),
        "tree3_cv_auc": round(tree_mean, 5),
        "nonlinearity_gap": round(tree_mean - lin_mean, 5),
        "linear_cv_std": round(float(np.std(lin_scores, ddof=1)), 5),
        "tree3_cv_std": round(float(np.std(tree_scores, ddof=1)), 5),
        "meta_time_ms": round(meta_time_ms, 2),
    }


def load_completed_keys(csv_path: Path, key_cols: list[str]) -> set[tuple[Any, ...]]:
    """Load existing checkpoint keys from CSV so interrupted runs resume cleanly."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(csv_path)
    if df.empty:
        return set()
    return {tuple(row) for row in df[key_cols].itertuples(index=False, name=None)}


def append_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a single completed row to CSV immediately."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    pd.DataFrame([row]).to_csv(csv_path, mode="a", header=write_header, index=False)


def run_dataset(
    data_id: int,
    name: str,
    domain: str,
    seeds: tuple[int, ...],
    n_iter: int,
    search_jobs: int,
    out_csv: Path,
    meta_csv: Path,
    done_bench: set[tuple[Any, ...]],
    done_meta: set[tuple[Any, ...]],
) -> None:
    """Run all sample-size and noise conditions for one OpenML dataset."""
    X_raw, y_raw, _ = load_openml_binary(data_id)
    X_clean = sanitize_dataframe(X_raw)

    # Lock away a clean holdout test set (at least 300 rows, up to 1,000 rows)
    n_test = min(1000, len(y_raw) - 1050)
    if n_test < 300:
        raise ValueError(f"Dataset {name} too small for n_train=1000 + test set: {len(y_raw)}")

    X_pool, X_test, y_pool, y_test = train_test_split(
        X_clean,
        y_raw,
        test_size=n_test,
        stratify=y_raw,
        random_state=DATA_SEED,
    )

    conditions: list[tuple[str, int, str, float]] = [
        ("sample_size", n_tr, "none", 0.0) for n_tr in SAMPLE_SIZES
    ]
    for noise_type in ("label_noise", "feature_noise"):
        for level in NOISE_LEVELS:
            conditions.append(("noise", NOISE_N_TRAIN, noise_type, level))

    for experiment, n_train, noise_type, noise_level in conditions:
        for seed in seeds:
            meta_key = (data_id, experiment, n_train, noise_type, noise_level, seed)
            all_models_done = all(
                (data_id, experiment, n_train, noise_type, noise_level, seed, m) in done_bench
                for m in MODEL_ORDER
            )
            if all_models_done and meta_key in done_meta:
                continue

            X_sub, _, y_sub, _ = train_test_split(
                X_pool,
                y_pool,
                train_size=n_train,
                stratify=y_pool,
                random_state=seed,
            )
            X_tr, y_tr = inject_mixed_noise(X_sub, y_sub, noise_type, noise_level, seed)

            if meta_key not in done_meta:
                meta = extract_meta_features(X_tr, y_tr, seed)
                meta_row = {
                    "data_id": data_id,
                    "dataset": name,
                    "domain": domain,
                    "experiment": experiment,
                    "noise_type": noise_type,
                    "noise_level": noise_level,
                    "seed": seed,
                    **meta,
                }
                append_row(meta_csv, meta_row)
                done_meta.add(meta_key)

            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            specs = get_model_specs(X_tr, seed)

            for model_name in MODEL_ORDER:
                bench_key = (
                    data_id,
                    experiment,
                    n_train,
                    noise_type,
                    noise_level,
                    seed,
                    model_name,
                )
                if bench_key in done_bench:
                    continue

                base_pipe, param_grid = specs[model_name]
                search = RandomizedSearchCV(
                    estimator=base_pipe,
                    param_distributions=param_grid,
                    n_iter=n_iter,
                    cv=inner_cv,
                    scoring="roc_auc",
                    n_jobs=search_jobs,
                    random_state=seed,
                    refit=False,
                )
                t_hpo = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    search.fit(X_tr, y_tr)
                hpo_time_ms = (time.perf_counter() - t_hpo) * 1000.0

                # Refit fresh single-threaded best pipeline for clean CPU timing & size
                best_pipe = clone(base_pipe).set_params(**search.best_params_)
                t_fit = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    best_pipe.fit(X_tr, y_tr)
                fit_time_ms = (time.perf_counter() - t_fit) * 1000.0

                t_inf = time.perf_counter()
                y_prob = best_pipe.predict_proba(X_test)[:, 1]
                infer_time_ms = ((time.perf_counter() - t_inf) * 1000.0) * (1000.0 / len(X_test))

                y_pred = (y_prob >= 0.5).astype(int)
                model_size_kb = len(pickle.dumps(best_pipe)) / 1024.0

                row = {
                    "data_id": data_id,
                    "dataset": name,
                    "domain": domain,
                    "experiment": experiment,
                    "n_train": n_train,
                    "noise_type": noise_type,
                    "noise_level": noise_level,
                    "seed": seed,
                    "model": model_name,
                    "inner_cv_auc": round(float(search.best_score_), 5),
                    "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 5),
                    "balanced_acc": round(float(balanced_accuracy_score(y_test, y_pred)), 5),
                    "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 5),
                    "log_loss": round(float(log_loss(y_test, y_prob, labels=[0, 1])), 5),
                    "hpo_time_ms": round(hpo_time_ms, 1),
                    "fit_time_ms": round(fit_time_ms, 2),
                    "infer_time_ms_per_1k": round(infer_time_ms, 2),
                    "model_size_kb": round(model_size_kb, 2),
                    "n_test": len(X_test),
                }
                append_row(out_csv, row)
                done_bench.add(bench_key)

            print(
                f"  [{name}] {experiment:<11} n={n_train:<4} "
                f"noise={noise_type}:{noise_level:.0%} seed={seed} -> done"
            )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for flexible batching and checkpoint resume."""
    parser = argparse.ArgumentParser(description="Phase 2 Fair Nested-CV Benchmark Engine")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help="OpenML data_ids to run, or 'all' for all 20 datasets in dataset_summary.csv",
    )
    parser.add_argument("--n-iter", type=int, default=25, help="RandomizedSearchCV trials")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Random seeds")
    parser.add_argument("--search-jobs", type=int, default=-1, help="RandomizedSearchCV n_jobs")
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--meta-csv", type=Path, default=DEFAULT_META_CSV)
    return parser.parse_args()


def main() -> None:
    """Execute Phase 2 benchmark with incremental checkpointing."""
    args = parse_args()
    manifest = pd.read_csv(SUMMARY_CSV)

    if args.datasets != ["all"]:
        target_ids = {int(x) for x in args.datasets}
        manifest = manifest[manifest["data_id"].isin(target_ids)]
        if manifest.empty:
            raise ValueError(f"No matching datasets found for {args.datasets}")

    done_bench = load_completed_keys(args.out_csv, BENCH_KEY_COLS)
    done_meta = load_completed_keys(args.meta_csv, META_KEY_COLS)
    print(
        f"Starting Phase 2 benchmark | datasets={len(manifest)} | n_iter={args.n_iter} | "
        f"seeds={args.seeds} | cached_rows={len(done_bench)}"
    )

    t_start = time.perf_counter()
    for _, rec in manifest.iterrows():
        print(f"\n>>> Dataset: {rec['name']} (id={rec['data_id']}, {rec['domain']})")
        run_dataset(
            data_id=int(rec["data_id"]),
            name=str(rec["name"]),
            domain=str(rec["domain"]),
            seeds=tuple(args.seeds),
            n_iter=args.n_iter,
            search_jobs=args.search_jobs,
            out_csv=args.out_csv,
            meta_csv=args.meta_csv,
            done_bench=done_bench,
            done_meta=done_meta,
        )

    elapsed = time.perf_counter() - t_start
    print(f"\nFinished in {elapsed:.1f}s | Results -> {args.out_csv}")


if __name__ == "__main__":
    main()
