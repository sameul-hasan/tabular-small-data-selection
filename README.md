# Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data

**Suggested GitHub Repository Slug:** `tabular-small-data-selection`  
**Short Alternatives:** `TabRegime` | `SmallTabSelect`

> A low-compute, CPU-reproducible research codebase investigating **when and why** tree ensembles, neural networks, and regularized linear models cross over in generalization performance under shrinking training sample sizes, varying dimensionality and interaction complexity, and controlled feature vs. label noise—and deriving a lightweight, interpretable, data-dependent model-selection framework.

---

## 1. Core Research Motivation

Standard tabular ML advice often defaults to *"always use XGBoost or CatBoost."* However, under **small training samples (`n = 100–1,000`)** and **noisy data**, that rule breaks down:
- High-capacity models can overfit small samples or memorize flipped labels.
- Conventional $K$-fold cross-validation across many candidate models becomes noisy on tiny validation folds and multiplies CPU cost.

Rather than publishing another static leaderboard, this project tests falsifiable mechanistic hypotheses and builds an interpretable, CPU-cheap selector validated under strict out-of-dataset protocols.

---

## 2. Four-Pillar Novelty

1. **Within-Dataset Sample-Size Crossover Curves (`n = 100 → 1,000+`):** Subsamples inside the same datasets against a locked clean holdout test set to decouple sample size from dataset domain (addressing a blind spot in fixed-size benchmarks).
2. **Feature Noise vs. Label Noise Across Five Classical Families:** Systematically isolates controlled **label flipping (`0%, 10%, 20%`)** from **feature cell corruption (`0%, 10%, 20%`)** in small-data regimes.
3. **Dual Lightweight Selection Framework:** Compares a human-readable **If-Else Decision Rule** and a **Smart Meta-Predictor** (built strictly from fast training-set meta-features) against *"always pick best single family"* and standard 5-fold CV selection via **Leave-One-Dataset-Out (LODO) CV**.
4. **Zero-Foundation-Model, Low-Compute Rigor:** Follows [COSEAL (2025/2026)](https://arxiv.org/abs/2512.16491) guidelines (avoiding pre-trained benchmark-contamination risks) and [Demšar (2006)](https://jmlr.org/papers/v7/demsar06a.html) non-parametric statistical testing on standard CPU hardware.

---

## 3. Experimental Protocol Overview

- **Model Families (5):**
  1. Regularized Linear (`LogisticRegression` inside `Pipeline` with `StandardScaler`)
  2. Bagging Tree Ensemble (`RandomForestClassifier`)
  3. Gradient Boosting 1 (`XGBClassifier`)
  4. Gradient Boosting 2 (`CatBoostClassifier`)
  5. Neural Network Baseline (`MLPClassifier` inside `Pipeline` with `StandardScaler`)
- **Benchmark Suites:**
  - **20 diverse mixed numerical + categorical** public OpenML-CC18 / Grinsztajn-benchmark binary classification datasets (`N >= 1,200`, preprocessed via leakage-free `ColumnTransformer` pipelines).
  - **Controlled synthetic stress tests** isolating dimensionality ratio (`p / n`) and additive linear vs. nonlinear/interaction structure.
- **Fair Tuning & Reproducibility:** Equal **25–30 configuration inner Stratified CV** tuning budget across all 5 model families with incremental checkpointing and multi-seed evaluation (`mean ± std`).
- **Metrics Tracked:** ROC-AUC (primary), Balanced Accuracy, F1-Score, Log-Loss, CPU training time (ms), inference latency (ms / 1k rows), and serialized model size (KB).

---

## 4. Repository Structure

```text
tabular-small-data-selection/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── JOURNAL_BLUEPRINT.md          # Locked Option A + Choice 1 journal protocol
│   ├── LITERATURE_REVIEW.md          # 2006–2026 verified literature synthesis & links
│   ├── RESEARCH_MEMORY.md            # Researcher profile, core questions & integrity rules
│   └── RESEARCH_LOG.md               # Chronological experiment & decision log
├── references/
│   └── 2207.08815v1.pdf              # Grinsztajn et al. (2022) reference PDF
├── week1_evaluation_fundamentals/
│   └── baseline_experiment.py        # Leakage-free baseline, CV & pure-noise leakage demo
└── experiments/
    └── exp1_sample_size_and_noise.py # Phase 1 pilot: sample size & noise sweeps
```

---

## 5. Quick Environment Setup (CPU-Only)

Requires Python 3.11 and [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`):

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
```

Run the Week 1 leakage-free baseline demonstration:

```bash
.venv/bin/python week1_evaluation_fundamentals/baseline_experiment.py
```

---

## 6. Documentation Index

- **[Journal Blueprint](docs/JOURNAL_BLUEPRINT.md)** — Full experimental design, tuning budget, meta-features, and LODO/Demšar validation plan.
- **[Literature Review (2006–2026)](docs/LITERATURE_REVIEW.md)** — Verified synthesis of 19 papers with direct links, novelty gaps, and reviewer defenses.
- **[Research Project Memory](docs/RESEARCH_MEMORY.md)** — Research identity, hypotheses, and scientific integrity rules.
- **[Research Log](docs/RESEARCH_LOG.md)** — Timestamped record of every completed milestone, environment version, and decision.

---

## 7. Research Integrity Commitments

- Never tune, scale, or select features on the locked holdout test set.
- Never claim statistical significance without multi-dataset non-parametric testing (Friedman, Nemenyi CD, Wilcoxon + Holm-Bonferroni).
- Never fabricate results, citations, or universal claims from a single dataset.
- Clearly separate exploratory synthetic pilots from confirmatory 20-dataset findings.
