"""Curate, cache locally, and verify 20 OpenML binary classification datasets.

Each dataset is checked to ensure:
  - Binary target (n_classes == 2), encoded with minority class = 1
  - At least 1,300 rows (supports locked clean test set + n_train up to 1,000)
  - At most 100 raw features (keeps low-compute CPU runtime tractable)
  - Minority class rate >= 6% (avoids degenerate single-class small subsamples)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

CACHE_DIR = Path(__file__).resolve().parent / "openml_cache"
SUMMARY_CSV = Path(__file__).resolve().parent / "dataset_summary.csv"

MIN_ROWS = 1300
MAX_FEATURES = 100
MIN_MINORITY_RATE = 0.06
TARGET_COUNT = 20

CANDIDATE_DATASETS: list[tuple[int, str, str]] = [
    (1590, "adult", "Census/Income"),
    (42178, "telco-customer-churn", "Telecom"),
    (38, "sick", "Medical"),
    (4534, "phishing-websites", "Cybersecurity"),
    (3, "kr-vs-kp", "Games/Logic"),
    (24, "mushroom", "Biology"),
    (44157, "eye-movements", "Cognitive Science"),
    (44162, "compass", "Social/Justice"),
    (42477, "credit-card-default", "Finance/Credit"),
    (44089, "credit", "Finance/Credit"),
    (1120, "magic-telescope", "Physics"),
    (44, "spambase", "Email/Text"),
    (1489, "phoneme", "Acoustics"),
    (1462, "banknote-auth", "Finance/Image"),
    (1471, "eeg-eye-state", "Medical/EEG"),
    (1504, "steel-plates-fault", "Manufacturing"),
    (1067, "kc1", "Software Eng."),
    (1053, "jm1", "Software Eng."),
    (1049, "pc4", "Software Eng."),
    (1050, "pc3", "Software Eng."),
]


def load_openml_binary(
    data_id: int,
    cache_dir: Path = CACHE_DIR,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Fetch an OpenML dataset from local cache (or download) and encode binary y."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        data_id=data_id,
        as_frame=True,
        parser="liac-arff",
        data_home=str(cache_dir),
    )
    X: pd.DataFrame = bunch.data.copy()
    y_raw: pd.Series = bunch.target.copy()

    valid_mask = y_raw.notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y_raw = y_raw.loc[valid_mask].reset_index(drop=True)

    counts = y_raw.value_counts()
    if len(counts) != 2:
        raise ValueError(f"Expected 2 classes, found {len(counts)}")

    # Map minority class -> 1, majority class -> 0 for consistent F1/ROC-AUC semantics
    minority_label = counts.index[-1]
    y = (y_raw == minority_label).astype(int)

    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    missing_pct = float(X.isna().mean().mean() * 100.0)
    minority_rate = float(y.mean())

    meta = {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols),
        "missing_pct": round(missing_pct, 2),
        "minority_rate": round(minority_rate, 4),
    }
    return X, y, meta


def main() -> None:
    """Download, verify, and save manifest for 20 OpenML binary classification datasets."""
    verified_rows: list[dict[str, Any]] = []
    skipped: list[str] = []

    for data_id, name, domain in CANDIDATE_DATASETS:
        if len(verified_rows) >= TARGET_COUNT:
            break
        try:
            _, _, meta = load_openml_binary(data_id)
        except Exception as exc:
            skipped.append(f"{data_id} ({name}): fetch/parse error -> {exc}")
            continue

        if meta["n_rows"] < MIN_ROWS:
            skipped.append(
                f"{data_id} ({name}): n_rows={meta['n_rows']} < {MIN_ROWS}"
            )
            continue
        if meta["n_features"] > MAX_FEATURES:
            skipped.append(
                f"{data_id} ({name}): n_features={meta['n_features']} > {MAX_FEATURES}"
            )
            continue
        if meta["minority_rate"] < MIN_MINORITY_RATE:
            skipped.append(
                f"{data_id} ({name}): minority_rate={meta['minority_rate']:.4f} < {MIN_MINORITY_RATE}"
            )
            continue

        verified_rows.append(
            {
                "data_id": data_id,
                "name": name,
                "domain": domain,
                **meta,
            }
        )
        print(
            f"[{len(verified_rows):02d}/{TARGET_COUNT}] Verified {name} (id={data_id}): "
            f"{meta['n_rows']}x{meta['n_features']} "
            f"(num={meta['n_numeric']}, cat={meta['n_categorical']}, "
            f"minority={meta['minority_rate']:.1%})"
        )

    summary_df = pd.DataFrame(verified_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    print("\n" + "=" * 78)
    print(f"VERIFIED DATASETS SAVED ({len(summary_df)}/{TARGET_COUNT}) -> {SUMMARY_CSV}")
    print("=" * 78)
    print(summary_df.to_string(index=False))

    if skipped:
        print("\nSkipped candidates:")
        for msg in skipped:
            print(f"  - {msg}")

    if len(summary_df) < TARGET_COUNT:
        raise RuntimeError(
            f"Only verified {len(summary_df)} datasets; need {TARGET_COUNT}."
        )


if __name__ == "__main__":
    main()
