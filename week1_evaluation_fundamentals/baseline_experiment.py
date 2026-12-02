"""Week 1 Milestone: Reproducible, Leakage-Free Baseline Evaluation.

This script demonstrates the four foundational evaluation concepts needed
before comparing tabular ML models under small and noisy data:
1. Dataset inspection (scale differences, class balance, missing values).
2. Stratified train/test splitting ("locking the test vault").
3. Data leakage trap vs. leakage-free Pipeline fix on pure random noise.
4. Stratified K-Fold cross-validation on the training set only.
5. One-time evaluation on the untouched holdout test set + reproducibility check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def print_header(title: str) -> None:
    """Print a clean section banner."""
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def class_summary(y: pd.Series | np.ndarray, target_names: np.ndarray) -> str:
    """Format class counts and proportions in a single readable string."""
    counts = pd.Series(y).value_counts().sort_index()
    total = len(y)
    parts = [
        f"{target_names[cls]}={count} ({count / total:.1%})"
        for cls, count in counts.items()
    ]
    return f"n={total} | " + ", ".join(parts)


def inspect_dataset() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Load and inspect the Breast Cancer Wisconsin diagnostic dataset."""
    print_header("1. DATASET INSPECTION (Breast Cancer Wisconsin)")
    dataset = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target
    target_names: np.ndarray = dataset.target_names

    print(f"Samples x Features : {X.shape[0]} x {X.shape[1]} (small-to-medium tabular)")
    print(f"Missing values     : {int(X.isna().sum().sum())}")
    print(f"Class distribution : {class_summary(y, target_names)}")

    example_cols = ["mean smoothness", "mean radius", "worst area"]
    print("\nFeature scale comparison (why scaling matters for linear models & MLPs):")
    for col in example_cols:
        print(
            f"  - {col:<16}: min={X[col].min():.5f}, "
            f"max={X[col].max():.2f}, std={X[col].std():.5f}"
        )
    return X, y, target_names


def demonstrate_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    target_names: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create an 80/20 stratified holdout split and contrast with unstratified small splits."""
    print_header("2. STRATIFIED TRAIN / TEST SPLIT (Locking the Test Vault)")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"Full dataset : {class_summary(y, target_names)}")
    print(f"Train (80%)  : {class_summary(y_train, target_names)}")
    print(f"Test  (20%)  : {class_summary(y_test, target_names)}")

    # Small-data demonstration: take 60 samples and compare stratified vs. unstratified
    X_small, _, y_small, _ = train_test_split(
        X, y, train_size=60, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"\nSmall-data stability check (n=60 subset, true benign rate = {y_small.mean():.1%}):"
    )
    for seed in (0, 1, 2, 7, 13):
        _, _, _, y_te_unstrat = train_test_split(
            X_small, y_small, test_size=0.25, stratify=None, random_state=seed
        )
        _, _, _, y_te_strat = train_test_split(
            X_small, y_small, test_size=0.25, stratify=y_small, random_state=seed
        )
        print(
            f"  seed={seed:<2} -> unstratified test benign rate: {y_te_unstrat.mean():.1%} "
            f"| stratified: {y_te_strat.mean():.1%}"
        )

    return X_train, X_test, y_train, y_test


def demonstrate_data_leakage() -> None:
    """Show how pre-CV feature selection fakes accuracy on pure random noise."""
    print_header("3. DATA LEAKAGE DEMONSTRATION (Pure Random Noise: True Accuracy = 50%)")
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples, n_features = 150, 500
    # X and y are completely independent: no real signal exists.
    X_noise = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
    y_noise = rng.integers(0, 2, size=n_samples)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

    # TRAP: Fit scaler and feature selector on ALL samples + labels BEFORE CV.
    # This lets CV test folds influence which 10 "best" noise features get picked.
    X_leaky = StandardScaler().fit_transform(X_noise)
    X_leaky = SelectKBest(score_func=f_classif, k=10).fit_transform(X_leaky, y_noise)
    leaky_scores = cross_validate(clf, X_leaky, y_noise, cv=cv, scoring="accuracy")[
        "test_score"
    ]

    # FIX: Wrap scaling, feature selection, and classifier inside a Pipeline.
    # Each CV fold fits scaler + SelectKBest ONLY on its 4 training folds.
    honest_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_classif, k=10)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    honest_scores = cross_validate(honest_pipe, X_noise, y_noise, cv=cv, scoring="accuracy")[
        "test_score"
    ]

    print(
        f"Dataset: n={n_samples} samples, p={n_features} random Gaussian features, binary y"
    )
    print(
        f"Leaky workflow (SelectKBest before CV) : "
        f"{leaky_scores.mean():.3f} +/- {leaky_scores.std(ddof=1):.3f}  <-- FAKE SIGNAL!"
    )
    print(
        f"Honest Pipeline (SelectKBest inside CV): "
        f"{honest_scores.mean():.3f} +/- {honest_scores.std(ddof=1):.3f}  <-- Honest (~50%)"
    )


def build_baseline_pipeline() -> Pipeline:
    """Create the leakage-free baseline Pipeline for Breast Cancer classification."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def run_stratified_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, np.ndarray]:
    """Evaluate the baseline Pipeline via 5-fold Stratified CV on X_train ONLY."""
    print_header("4. STRATIFIED 5-FOLD CROSS-VALIDATION (Training Set Only)")
    pipe = build_baseline_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ("accuracy", "roc_auc", "f1")

    results = cross_validate(
        estimator=pipe,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
    )

    print("Fold-by-fold validation scores (trained on 4/5 of X_train, evaluated on 1/5):")
    for fold_idx in range(cv.get_n_splits()):
        print(
            f"  Fold {fold_idx + 1}: "
            f"Accuracy={results['test_accuracy'][fold_idx]:.4f} | "
            f"ROC-AUC={results['test_roc_auc'][fold_idx]:.4f} | "
            f"F1={results['test_f1'][fold_idx]:.4f}"
        )

    print("\nSummary across 5 folds (mean +/- sample std):")
    for metric in scoring:
        train_vals = results[f"train_{metric}"]
        val_vals = results[f"test_{metric}"]
        print(
            f"  {metric.upper():<8} -> "
            f"Train: {train_vals.mean():.4f} +/- {train_vals.std(ddof=1):.4f} | "
            f"CV Val: {val_vals.mean():.4f} +/- {val_vals.std(ddof=1):.4f}"
        )
    return results


def evaluate_holdout_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_names: np.ndarray,
) -> None:
    """Fit on full training set once and evaluate once on the locked test set."""
    print_header("5. FINAL ONE-TIME HOLDOUT TEST EVALUATION + REPRODUCIBILITY CHECK")
    model_a = build_baseline_pipeline()
    model_a.fit(X_train, y_train)

    y_pred_a = model_a.predict(X_test)
    y_prob_a = model_a.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred_a)
    auc = roc_auc_score(y_test, y_prob_a)
    f1 = f1_score(y_test, y_pred_a)
    cm = confusion_matrix(y_test, y_pred_a)

    print(f"Holdout Test Accuracy : {acc:.4f}")
    print(f"Holdout Test ROC-AUC  : {auc:.4f}")
    print(f"Holdout Test F1-Score : {f1:.4f}")
    print("\nConfusion Matrix (rows = true, cols = predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=[f"True {name}" for name in target_names],
        columns=[f"Pred {name}" for name in target_names],
    )
    print(cm_df.to_string())

    # Reproducibility check: a fresh pipeline with the same seed must match bit-for-bit.
    model_b = build_baseline_pipeline()
    model_b.fit(X_train, y_train)
    y_pred_b = model_b.predict(X_test)
    y_prob_b = model_b.predict_proba(X_test)[:, 1]

    assert np.array_equal(y_pred_a, y_pred_b), "Predictions are not reproducible!"
    assert np.allclose(y_prob_a, y_prob_b), "Predicted probabilities are not reproducible!"
    print("\nReproducibility check: PASSED (identical predictions across repeated runs).")


def main() -> None:
    """Run all five Week 1 evaluation modules in order."""
    X, y, target_names = inspect_dataset()
    X_train, X_test, y_train, y_test = demonstrate_train_test_split(X, y, target_names)
    demonstrate_data_leakage()
    run_stratified_cv(X_train, y_train)
    evaluate_holdout_test(X_train, X_test, y_train, y_test, target_names)


if __name__ == "__main__":
    main()
