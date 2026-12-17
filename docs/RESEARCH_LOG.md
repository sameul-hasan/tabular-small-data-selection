# Research Log

This log records experimental protocols, environment versions, decisions, observed results, and limitations throughout the project.

---

## Entry 001 — Week 1: Leakage-Free Baseline Evaluation Protocol

- **Date:** 2026-12-02
- **Script:** `week1_evaluation_fundamentals/baseline_experiment.py`
- **Environment:** Python 3.11.15 (`.venv`), `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `scipy==1.17.1`
- **Random Seed:** `RANDOM_STATE = 42`

### 1. Protocol & Design Decisions
- **Dataset:** `sklearn.datasets.load_breast_cancer(as_frame=True)` (569 samples, 30 numeric features, 0 missing values; 212 malignant [37.3%], 357 benign [62.7%]).
- **Holdout Split:** 80% train (`n=455`) / 20% test (`n=114`) using `train_test_split(..., stratify=y, random_state=42)`. The test set is locked away and evaluated only once at the end.
- **Cross-Validation:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` run strictly on `(X_train, y_train)`.
- **Model Pipeline:** `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])`, ensuring scaling parameters (`mean`, `std`) are estimated solely inside each training fold.

### 2. Observed Results

#### A. Small-Data Stratification Stability (`n=60` subset, true benign rate = 63.3%)
Across 5 random seeds (`0, 1, 2, 7, 13`) with a 25% test split (`n=15`):
- Unstratified test benign rate ranged from **46.7% to 80.0%**.
- Stratified test benign rate stayed between **60.0% and 66.7%**.

#### B. Data Leakage Demonstration (Pure Random Noise: `n=150`, `p=500`, independent binary `y`)
True generalization accuracy = 50%.
- **Leaky workflow** (`StandardScaler` + `SelectKBest(f_classif, k=10)` fit on full dataset *before* 5-fold CV): **0.760 ± 0.072** (artificially inflated ~26 percentage points by leakage).
- **Honest workflow** (`StandardScaler` + `SelectKBest(f_classif, k=10)` + `LogisticRegression` inside `Pipeline`): **0.533 ± 0.071** (consistent with chance).

#### C. Breast Cancer Baseline (`LogisticRegression` + `StandardScaler`)
5-fold Stratified CV on `X_train` (`n=455`, mean ± sample std):
- **Accuracy:** Train `0.9890 ± 0.0000` | CV Val `0.9780 ± 0.0110` (fold scores: `0.9670, 0.9890, 0.9780, 0.9890, 0.9670`)
- **ROC-AUC:** Train `0.9976 ± 0.0010` | CV Val `0.9959 ± 0.0055`
- **F1-Score:** Train `0.9913 ± 0.0000` | CV Val `0.9825 ± 0.0087`

One-time Holdout Test Evaluation (`n=114`):
- **Accuracy:** `0.9825`
- **ROC-AUC:** `0.9954`
- **F1-Score:** `0.9861`
- **Confusion Matrix:** 41 true malignant predicted malignant, 1 malignant predicted benign, 1 benign predicted malignant, 71 true benign predicted benign.
- **Reproducibility check:** Repeated fit/predict with `RANDOM_STATE = 42` produced identical predictions and probabilities.

### 3. Key Takeaways & Limitations
- **Takeaway:** Under small-sample, high-dimensional conditions (`n=150, p=500`), preprocessing before CV creates severe false optimism (+26% accuracy on pure noise). Putting all preprocessing inside a `Pipeline` prevents this completely.
- **Limitations:**
  - Evaluates only one clean, linearly well-separated dataset (`load_breast_cancer`) and one linear model family (`LogisticRegression`).
  - No hyperparameter tuning or multi-seed statistical testing yet (planned for Weeks 2–4).

---

## Entry 002 — Literature Review & Novelty Confirmation (No Experiments Run)

- **Date:** 2026-12-02
- **Artifact:** `LITERATURE_REVIEW.md`
- **Action Taken:** Paused execution of Experiment 1 per researcher instruction to complete literature verification and confirm genuine novelty before running benchmarks.

### 1. Key Literature Verified (2006–2026)
- **Foundational & Large-Scale Tabular Benchmarks:** Grinsztajn et al. (2022), Shwartz-Ziv & Armon (2022), Gorishniy et al. (2021), McElfresh et al. (2023 — *TabZilla*, 176 datasets + `PyMFE`), Uddin & Lu (2024, *PLOS ONE*, 200 datasets), Ye et al. (2024 — *TALENT*, 300+ datasets), Zabërgja et al. (2024/2025).
- **Modern Simple MLPs (2024–2025):** Holzmüller, Grinsztajn & Steinwart (NeurIPS 2024 — *RealMLP* & meta-tuned defaults across 118 datasets), Gorishniy, Kotelnikov & Babenko (ICLR 2025 — *TabM* parameter-efficient MLP ensembling).
- **Tabular Foundation Models & Living Benchmarks (2025):** Hollmann et al. (*Nature* 2025 — *TabPFN*), *TabArena* (NeurIPS 2025 living benchmark), *TabICL* (ICML 2025), Wu et al. (ICML/arXiv 2025 — *APT*).
- **Noise Robustness (2024–2026):** Eisenbürger et al. (2024, `arXiv:2409.08647`, gradient-based label noise detection for GBDTs), MDPI *Noise-Dependent Robustness of XGBoost, LightGBM, and CatBoost* (CatBoost vs. XGBoost vs. LightGBM under label noise), and *Noise Immunity in In-Context Tabular Learning* (`arXiv:2604.04868`, TabPFN under label noise).
- **Meta-Learning & Rigor:** Demšar (2006, *JMLR*), Dagan et al. (2024 — *AutoIRAD*, CNN meta-learning), and *COSEAL Guidelines* (2025/2026, benchmark data contamination in pre-trained selectors/FMs).

### 2. Confirmed 4-Pillar Novelty & Reviewer Defenses
1. **Within-dataset sample-size crossover curves** (`n = 100 → 5,000`) decoupled from dataset domain, jointly crossed with `p/n` and interaction complexity.
2. **Unified feature-noise vs. label-noise (`0%–20%`) comparison** across all 5 classical families (Regularized Linear, RF, XGBoost, CatBoost, MLP) under small `n`.
3. **Lightweight, interpretable, CPU-cheap model-selection rule** validated via Leave-One-Dataset-Out CV against "always pick best single family" and noisy small-sample CV selection.
4. **Zero-foundation-model, zero-contamination low-compute positioning** directly answering TabPFN/TabICL, RealMLP/TabM, and COSEAL reviewer objections.

### 3. Next Decision Required
- Researcher to review `LITERATURE_REVIEW.md`, confirm RQ1–RQ4 and the 4-pillar novelty positioning, and give the go-ahead before resolving macOS `libomp` for XGBoost and running Experiment 1.

---

## Entry 003 — Finalized Journal Blueprint (Option A + Choice 1)

- **Date:** 2026-12-02
- **Artifact:** `JOURNAL_BLUEPRINT.md`
- **Decision Locked:** Proceed with **Option A (Regime-Crossover Analysis + Lightweight Interpretable CPU Selection Rule)** + **Choice 1 (20 diverse public OpenML/UCI binary classification datasets + controlled synthetic stress tests)**.
- **Key Journal Standards Adopted:**
  - Fair light nested-CV hyperparameter tuning across all 5 model families (`LogisticRegression`, `RandomForest`, `XGBoost`, `CatBoost`, `MLP`).
  - Both predictive metrics (ROC-AUC, Balanced Accuracy, F1, Log-Loss) and CPU efficiency metrics (fit time, inference latency, model size).
  - Demšar (2006) statistical validation (Friedman, Nemenyi CD diagram, Wilcoxon signed-rank + Holm-Bonferroni) and COSEAL (2025) Leave-One-Dataset-Out (LODO) validation against always-best-family and standard 5-fold CV selection.
- **Next Step:** Await researcher approval to begin Phase 1 (resolving macOS `libomp` for XGBoost and running Experiment 1).

---

## Entry 004 — Repository Organization & GitHub Setup

- **Date:** 2026-12-03
- **Repository Slug:** `tabular-small-data-selection`
- **Action Taken:** Standardized the repository layout in English and prepared the initial commit for GitHub (`https://github.com/sameul-hasan/tabular-small-data-selection.git`) without running experiments:
  - Created root `README.md` and `.gitignore` (excluding `.venv/`, `references/*.pdf`, caches, and generated plots).
  - Organized `docs/JOURNAL_BLUEPRINT.md`, `docs/LITERATURE_REVIEW.md`, `docs/RESEARCH_MEMORY.md`, and `docs/RESEARCH_LOG.md` with clean relative links.
  - Kept `references/2207.08815v1.pdf` local.
- **Next Step:** Ready to begin Phase 1 (resolving macOS `libomp` for XGBoost and running `experiments/exp1_sample_size_and_noise.py`) once approved by the researcher.

---

## Entry 004 — Repository Organization & English Documentation Standardization

- **Date:** 2026-12-03
- **Proposed Repo Slug:** `tabular-small-data-selection`
- **Action Taken:** Reorganized workspace into a clean, publication-grade English repository layout without running any experiments:
  - Created root `README.md` and `.gitignore`.
  - Moved all planning and review documents into `docs/` (`JOURNAL_BLUEPRINT.md`, `LITERATURE_REVIEW.md`, `RESEARCH_MEMORY.md`, `RESEARCH_LOG.md`) and synchronized all relative links.
  - Moved `2207.08815v1.pdf` into `references/`.
- **Next Step:** Ready to begin Phase 1 (resolving macOS `libomp` for XGBoost and running `experiments/exp1_sample_size_and_noise.py`) once approved by the researcher.

---

## Entry 004 — Repository Reorganization & English Documentation Standardization

- **Date:** 2026-12-03
- **Suggested Repository Slug:** `tabular-small-data-selection`
- **Action Taken:** Reorganized workspace into a clean, publication-ready GitHub repository layout without running any experiments:
  - Created `README.md` and `.gitignore` at repository root.
  - Moved research documentation (`JOURNAL_BLUEPRINT.md`, `LITERATURE_REVIEW.md`, `RESEARCH_MEMORY.md`, `RESEARCH_LOG.md`) into `docs/`.
  - Moved `2207.08815v1.pdf` (Grinsztajn et al., 2022) into `references/`.
  - Standardized internal relative links across `README.md` and `docs/*.md`, synchronized `docs/RESEARCH_MEMORY.md` with the locked Option A + Choice 1 protocol, and ensured all 19 references in `docs/LITERATURE_REVIEW.md` have verified URLs.

---

## Entry 005 — Phase 1 Pilot: Experiment 1 (Sample Size & Noise Robustness)

- **Date:** 2026-12-12
- **Script:** `experiments/exp1_sample_size_and_noise.py`
- **Artifacts:** `experiments/results/exp1_results.csv` (15 KB), `experiments/results/exp1_learning_curves.png` (319 KB)
- **Environment:** Python 3.11.15 (`.venv`), `xgboost==3.2.0`, `catboost==1.2.10`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==3.1.2`
- **macOS OpenMP Note:** `brew install libomp` hit an SSL certificate error; resolved cleanly inside the workspace by setting `DYLD_LIBRARY_PATH=.venv/lib/python3.11/site-packages/sklearn/.dylibs`.
- **Protocol:** Synthetic `make_classification` (`n_samples=3000`, `n_features=20`, `n_informative=8`, `n_redundant=4`, `n_clusters_per_class=2`), locked clean holdout test set (`n_test=1000`), 3 random seeds (`0, 1, 2`), single-threaded CPU timing.

### 1. Observed Results — Exp 1A: Sample Size Effect (0% Noise, Clean Test `n=1000`)
Test ROC-AUC (`mean ± std` over 3 seeds):
- `n_train=100`: **CatBoost** `0.840±0.018` > **Random Forest** `0.830±0.024` > **XGBoost** `0.823±0.004` > **MLP** `0.811±0.019` > **Linear (LogReg)** `0.769±0.027`
- `n_train=250`: **MLP** `0.901±0.016` > **CatBoost** `0.897±0.018` > **XGBoost** `0.891±0.024` > **Random Forest** `0.883±0.011` > **Linear (LogReg)** `0.830±0.010`
- `n_train=500`: **MLP** `0.937±0.005` > **CatBoost** `0.932±0.012` > **XGBoost** `0.927±0.008` > **Random Forest** `0.921±0.007` > **Linear (LogReg)** `0.848±0.005`
- `n_train=1000`: **MLP** `0.957±0.008` > **CatBoost** `0.950±0.002` > **XGBoost** `0.948±0.003` > **Random Forest** `0.938±0.004` > **Linear (LogReg)** `0.857±0.002`

Mean CPU Fit Time (ms, single-threaded, `n_train = 100 / 250 / 500 / 1000`):
- Linear: `3.6 / 1.2 / 1.3 / 1.4 ms`
- XGBoost: `12.3 / 25.0 / 42.9 / 39.5 ms`
- Random Forest: `38.8 / 47.6 / 66.9 / 112.0 ms`
- CatBoost: `72.1 / 89.5 / 105.2 / 103.7 ms`
- MLP: `45.3 / 102.2 / 163.5 / 278.3 ms`

### 2. Observed Results — Exp 1B-1: Label Noise Robustness (`n_train=500`, Clean Test `n=1000`)
Test ROC-AUC (`mean ± std` over 3 seeds at `0% / 10% / 20%` flipped training labels):
- **Random Forest:** `0.921±0.007` → `0.899±0.007` → **`0.870±0.007`** (strongest at 10% and 20% label noise)
- **CatBoost:** `0.932±0.012` → `0.897±0.012` → `0.852±0.016`
- **XGBoost:** `0.927±0.008` → `0.886±0.004` → `0.842±0.005`
- **Linear (LogReg):** `0.848±0.005` → `0.833±0.009` → `0.820±0.007` (smallest relative drop `-0.028`, overtakes MLP at 20%)
- **MLP:** `0.937±0.005` → `0.870±0.009` → `0.807±0.019` (largest drop `-0.130`, from #1 to #5)

### 3. Observed Results — Exp 1B-2: Feature Noise Robustness (`n_train=500`, Clean Test `n=1000`)
Test ROC-AUC (`mean ± std` over 3 seeds at `0% / 10% / 20%` corrupted training cells with `N(0, (2*std)^2)`):
- **XGBoost:** `0.927±0.008` → `0.916±0.004` → **`0.902±0.004`**
- **CatBoost:** `0.932±0.012` → `0.916±0.012` → **`0.902±0.005`**
- **Random Forest:** `0.921±0.007` → `0.911±0.007` → `0.895±0.005`
- **MLP:** `0.937±0.005` → `0.909±0.012` → `0.876±0.016`
- **Linear (LogReg):** `0.848±0.005` → `0.839±0.004` → `0.828±0.005`

### 4. Key Exploratory Takeaways & Limitations
- **Crossovers observed:** (1) Under 0% noise, tree ensembles (`CatBoost`/`RF`) beat `MLP` at `n=100`, while `MLP` overtakes all models by `n=500–1000` on this smooth synthetic dataset. (2) Under **label noise**, `MLP` collapses from #1 (`0.937`) to #5 (`0.807`), and **Random Forest (bagging)** overtakes both `CatBoost` and `XGBoost` at 10%–20% label noise. (3) Under **feature noise**, `XGBoost` and `CatBoost` remain tied at #1 (`0.902`).
- **Limitations:** Single synthetic Gaussian dataset, 3 seeds, fixed light configs (no nested-CV HPO yet). Exploratory pilot only — no statistical significance claims made.

---

## Entry 006 — Phase 1 Pilot: Experiment 2 (Dimensionality `p/n` & Feature Interactions)

- **Date:** 2026-12-12
- **Script:** `experiments/exp2_dimensionality_and_interactions.py`
- **Artifacts:** `experiments/results/exp2_results.csv` (13 KB), `experiments/results/exp2_dim_and_interactions.png` (209 KB)
- **Protocol:** `n_train = 250`, locked clean holdout test set (`n_test = 1,000`), 3 random seeds (`0, 1, 2`), single-threaded CPU timing.
  - **Exp 2A (Dimensionality):** Fixed 8-feature informative signal (`make_classification`) + uninformative `N(0, 1)` columns up to `p ∈ {10, 25, 50, 100, 200}`.
  - **Exp 2B (Interactions, `p = 10`):** `Linear Additive`, `Pairwise Interactions` ($x_0 x_1, x_2 x_3, x_4 x_5$), and `Threshold Rules` ($\mathbb{1}(x_0 > 0 \land x_1 > 0)$, etc.).

### 1. Observed Results — Exp 2A: Dimensionality `p/n` Sweep (`n_train = 250`)
Test ROC-AUC (`mean ± std` over 3 seeds at `p = 10 / 25 / 50 / 100 / 200`):
- **XGBoost:** `0.863±0.013` → `0.840±0.010` → **`0.812±0.009`** → `0.787±0.027` → **`0.772±0.018`**
- **CatBoost:** `0.863±0.010` → **`0.848±0.006`** → **`0.812±0.014`** → **`0.792±0.025`** → `0.770±0.022`
- **Random Forest:** `0.870±0.008` → `0.825±0.005` → `0.797±0.020` → `0.762±0.032` → `0.688±0.060`
- **Linear (LogReg):** `0.780±0.007` → `0.751±0.003` → `0.719±0.014` → `0.678±0.010` → `0.605±0.023`
- **MLP:** **`0.921±0.007`** → `0.805±0.012` → `0.725±0.029` → `0.660±0.014` → **`0.595±0.011`**

### 2. Observed Results — Exp 2B: Feature Interaction Complexity (`n_train = 250`, `p = 10`)
Test ROC-AUC (`mean ± std` over 3 seeds):
- **Linear Additive:** **Linear (LogReg)** **`0.978±0.002`** (1.1 ms) > **MLP** `0.964±0.005` > **CatBoost** `0.949±0.004` > **XGBoost** `0.939±0.002` > **Random Forest** `0.937±0.008`
- **Pairwise Interactions:** **MLP** **`0.877±0.014`** > **CatBoost** `0.836±0.009` > **XGBoost** `0.772±0.032` > **Random Forest** `0.722±0.026` > **Linear (LogReg)** `0.506±0.007`
- **Threshold Rules:** **XGBoost** **`0.901±0.006`** = **CatBoost** **`0.901±0.006`** > **Random Forest** `0.878±0.006` > **Linear (LogReg)** `0.782±0.005` > **MLP** `0.776±0.020`

### 3. Key Exploratory Takeaways & Limitations
- **Why one model cannot rule them all:**
  - **MLP** wins when `p` is small and clean (`0.921` at `p=10`) or when targets are smooth multiplicative products (`0.877`), but collapses under irrelevant noise columns (`0.595` at `p=200`) and axis-aligned threshold rules (`0.776`).
  - **Linear (LogReg)** dominates purely additive targets (`0.978` in `1.1 ms`) but drops to chance (`0.506`) on pure pairwise interactions.
  - **XGBoost & CatBoost** are the most resilient under high `p/n` (`0.772` / `0.770` at `p=200`) and dominate axis-aligned threshold rules (`0.901`).
- **Note:** `MLPClassifier` raised `ConvergenceWarning` at `max_iter=500` on some splits; Phase 2 nested-CV tuning will explore regularization, learning rate, and early stopping / iteration budgets fairly.
- **Limitations:** Synthetic datasets, 3 seeds, fixed light configs. Exploratory pilot only.

---

## Entry 007 — Phase 2 Step 1: 20-Dataset OpenML Benchmark Curation

- **Date:** 2026-12-12
- **Script:** `data/dataset_catalog.py`
- **Manifest:** `data/dataset_summary.csv` (20 verified binary classification datasets, cached locally in `data/openml_cache/`)
- **Parser Compatibility Note:** Under `pandas==3.1.2` + `scikit-learn==1.9.1`, `fetch_openml(..., parser="auto")` triggered false cache invalidations; switching to `parser="liac-arff"` loads all 20 cached ARFF datasets deterministically offline.

### Suite Summary (20 Verified OpenML Binary Classification Datasets)
- **Feature composition:** 5 mixed numerical + categorical (`adult`, `telco-customer-churn`, `sick`, `eye-movements`, `compass`), 3 pure categorical (`phishing-websites`, `kr-vs-kp`, `mushroom`), and 12 pure numerical (`credit-card-default`, `credit`, `magic-telescope`, `spambase`, `phoneme`, `banknote-auth`, `eeg-eye-state`, `steel-plates-fault`, `kc1`, `jm1`, `pc4`, `pc3`).
- **Scale & Imbalance Ranges:**
  - Sample size `N`: `1,372` (`banknote-auth`) to `48,842` (`adult`)
  - Raw features `p`: `4` (`banknote-auth`) to `57` (`spambase`)
  - Minority class rate: `6.12%` (`sick`) to `50.00%` (`eye-movements`, `compass`, `credit`)
  - Missingness: `0.00%` to `5.54%` (`sick`), with `1.39%` (`mushroom`), `0.95%` (`adult`), and `0.01%` (`jm1`)
- **Next Step:** Phase 2 Step 2 — build the leakage-free `ColumnTransformer` + 25–30 trial fair nested-CV benchmark engine with incremental auto-save checkpointing.

---

## Entry 008 — Phase 2 Step 2: Benchmark Engine & `adult` Smoke Test

- **Date:** 2026-12-12
- **Script:** `experiments/benchmark_engine.py`
- **Artifacts:** `experiments/results/phase2_benchmark.csv` (40 rows), `experiments/results/phase2_metafeatures.csv` (8 rows)
- **Architecture:**
  - Leakage-free `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for Linear/MLP; `SimpleImputer` + `OneHotEncoder(max_categories=30)` for categoricals) inside `Pipeline`.
  - Equal **25-trial `RandomizedSearchCV`** (3-fold inner `StratifiedKFold`, `scoring="roc_auc"`, `n_jobs=-1`) across all 5 model families (`LogisticRegression`, `RandomForest`, `XGBoost`, `CatBoost`, `MLP`).
  - Fresh single-threaded refit of best pipeline to measure clean `fit_time_ms`, `infer_time_ms_per_1k`, and `model_size_kb`, evaluated on locked clean `X_test` (`n_test = 1,000`).
  - Incremental auto-save checkpointing per completed model row.

### Observed Smoke Test (`adult`, `id=1590`, `n_iter=25`, `seed=0`, runtime `48.9s`)
- **Checkpoint resume verification:** Re-running skipped all 40 cached rows in `0.4s`.
- **Sample Size ROC-AUC (`0%` noise, `n_train = 100 / 250 / 500 / 1000`):**
  - `CatBoost`: `0.8741` / `0.8613` / **`0.8969`** / **`0.9071`**
  - `XGBoost`: `0.8416` / **`0.8695`** / `0.8940` / `0.9067`
  - `Random Forest`: `0.8712` / `0.8624` / `0.8928` / `0.8976`
  - `Linear (LogReg)`: `0.8285` / `0.8389` / `0.8931` / `0.8974`
  - `MLP`: `0.8054` / `0.8227` / `0.8744` / `0.8938`
- **20% Label Noise (`n_train = 500`) ROC-AUC:** `MLP` `0.8828` > `Linear` `0.8656` > `Random Forest` `0.8585` > `CatBoost` `0.8450` > `XGBoost` `0.8009` (`XGBoost` dropped `-0.0931` from `0.8940`).
- **Model Sizes (`n_train = 500`, `0%` noise):** `Linear` `5.02 KB`, `CatBoost` `46.35 KB`, `XGBoost` `92.65 KB`, `MLP` `192.27 KB`, `Random Forest` `879.25 KB`.
- **Projected Full 20-Dataset Runtime (`3 seeds`):** `~48.9s × 3 × 20 ≈ 49 minutes` on CPU (safely resumable via checkpointing).
- **Limitations:** Single dataset (`adult`) and single seed (`0`) smoke test only.

---

## Entry 009 — Phase 2 Complete: Full 20-Dataset Fair Nested-CV Benchmark

- **Date:** 2026-12-13
- **Script:** `experiments/benchmark_engine.py`
- **Artifacts:** `experiments/results/phase2_benchmark.csv` (`2,400` rows, `0` NaNs across `20` OpenML datasets), `experiments/results/phase2_metafeatures.csv` (`480` rows across `20` OpenML datasets)
- **Runtime:** `3512.0s` (`58m 34s`) on CPU with 25-trial inner Stratified CV per model per condition across 3 seeds (`0, 1, 2`).

### 1. 20-Dataset Mean ROC-AUC — Sample Size Sweep (`0%` Noise)
- `n=100`: **CatBoost** `0.8383` > **Random Forest** `0.8266` > **XGBoost** `0.8251` > **Linear (LogReg)** `0.8232` > **MLP** `0.8078`
- `n=250`: **CatBoost** `0.8621` > **Random Forest** `0.8580` > **XGBoost** `0.8550` > **MLP** `0.8412` > **Linear (LogReg)** `0.8394`
- `n=500`: **CatBoost** `0.8737` > **Random Forest** `0.8734` > **XGBoost** `0.8707` > **MLP** `0.8614` > **Linear (LogReg)** `0.8447`
- `n=1000`: **CatBoost** `0.8869` > **Random Forest** `0.8850` > **XGBoost** `0.8837` > **MLP** `0.8731` > **Linear (LogReg)** `0.8482`

### 2. 20-Dataset Mean ROC-AUC — Noise Sweeps (`n_train=500`: `0%` / `10%` / `20%`)
- **Label Noise:**
  - `CatBoost`: `0.8737` → `0.8593` → `0.8333` (`-0.0404`)
  - `Random Forest`: `0.8734` → **`0.8594`** → `0.8323` (`-0.0411`)
  - `XGBoost`: `0.8707` → `0.8542` → `0.8239` (`-0.0468`)
  - `MLP`: `0.8614` → `0.8357` → `0.8107` (`-0.0507`)
  - `Linear (LogReg)`: `0.8447` → `0.8348` → `0.8205` (`-0.0242`, smallest drop)
- **Feature Noise:**
  - `Random Forest`: `0.8734` → `0.8672` → **`0.8594`**
  - `XGBoost`: `0.8707` → `0.8655` → **`0.8594`**
  - `CatBoost`: `0.8737` → **`0.8689`** → `0.8589`
  - `MLP`: `0.8614` → `0.8421` → `0.8296`
  - `Linear (LogReg)`: `0.8447` → `0.8317` → `0.8268`

### 3. Per-Dataset Winner Diversity (20 Datasets)
- At `n=100` (`0%` noise): `CatBoost` (7), `Random Forest` (6), `Linear` (3), `XGBoost` (2), `MLP` (2).
- At `n=500` with **`20%` Label Noise**: **`Linear (LogReg)` wins 7/20 datasets** (more than any other family), `Random Forest` (5), `CatBoost` (4), `XGBoost` (2), `MLP` (2).
- At `n=500` with **`20%` Feature Noise**: `XGBoost` (8), `CatBoost` (7), `Random Forest` (4), `MLP` (1), `Linear` (0).

### 4. Median Efficiency (Across All 2,400 Runs)
- `Linear (LogReg)`: HPO `318.45 ms`, Fit `13.06 ms`, Infer `1.96 ms/1k`, Size `4.08 KB`
- `XGBoost`: HPO `290.90 ms`, Fit `14.68 ms`, Infer `2.64 ms/1k`, Size `117.58 KB`
- `MLP`: HPO `974.80 ms`, Fit `57.14 ms`, Infer `2.27 ms/1k`, Size `160.21 KB`
- `Random Forest`: HPO `1513.10 ms`, Fit `120.05 ms`, Infer `11.84 ms/1k`, Size `689.62 KB`
- `CatBoost`: HPO `3024.65 ms`, Fit `102.92 ms`, Infer `2.52 ms/1k`, Size `69.47 KB`

### 5. Next Step
- **Phase 3:** Build the **Simple If-Else Decision Rule** and **Smart Meta-Predictor**, validate both via **Leave-One-Dataset-Out (LODO) CV** against *"always pick best single family"* and standard 5-fold CV selection, and run **Demšar (2006)** statistical significance tests (Friedman, Nemenyi CD diagram, Wilcoxon + Holm-Bonferroni).

---

## Entry 010 — Phase 3 Complete: LODO Selection & Demšar Statistical Validation

- **Date:** 2026-12-17
- **Script:** `experiments/phase3_selection_and_stats.py`
- **Artifacts:** `experiments/results/phase3_lodo_summary.csv`, `experiments/results/phase3_stats_tests.csv`, `experiments/results/phase3_decision_rules.txt`, `experiments/results/phase3_fig1_crossovers_and_noise.png`, `experiments/results/phase3_fig2_cd_and_pareto.png`
- **Scope:** `480` problem instances (`20` OpenML datasets × `8` conditions × `3` seeds), 20-fold LODO CV using only the `13` training-set meta-features (zero noise-label leakage).

### 1. LODO Model Selection Summary (`480` Instances)
- `Oracle (Upper Bound)`: Mean ROC-AUC `0.86809`, Regret `0.00000`, Median CPU `1460.1 ms`
- `Always CatBoost`: Mean ROC-AUC **`0.86016`**, Regret `0.00793`, Median CPU `3214.9 ms` (`2.18×` vs Inner-CV)
- `Simple If-Else Rule (LODO)`: Mean ROC-AUC **`0.85875`**, Regret `0.00935`, Median CPU `2733.2 ms` (**`2.56×` speedup vs Inner-CV**)
- `Inner-CV Selection`: Mean ROC-AUC `0.85842`, Regret `0.00967`, Median CPU `7009.7 ms` (`1.00×`)
- `Always Random Forest`: Mean ROC-AUC `0.85766`, Regret `0.01044`, Median CPU `1631.2 ms` (`4.30×`)
- `Smart Meta-Predictor (LODO)`: Mean ROC-AUC `0.85689`, Regret `0.01120`, Median CPU `2862.4 ms` (`2.45×`)
- `Always XGBoost`: Mean ROC-AUC `0.85470`, Regret `0.01340`, Median CPU **`309.0 ms`** (`22.68×`)
- `Always MLP`: Mean ROC-AUC `0.83769`, Regret `0.03041`, Median CPU `1067.8 ms` (`6.56×`)
- `Always Linear (LogReg)`: Mean ROC-AUC `0.83365`, Regret `0.03444`, Median CPU `341.8 ms` (`20.51×`)

### 2. Demšar (2006) Statistical Tests (`N = 20` Independent Datasets)
- **Regime-Level Friedman Tests (all significant, `Nemenyi CD = 1.3639` at $\alpha = 0.05$):**
  - `n=100` (0% noise): $\chi^2 = 18.56, p = 9.59 \times 10^{-4}$ (`CatBoost=2.05, RF=2.45, Linear=3.05, XGBoost=3.55, MLP=3.90`)
  - `n=250` (0% noise): $\chi^2 = 14.60, p = 5.61 \times 10^{-3}$ (`CatBoost=2.00, RF=2.65, Linear=3.30, XGBoost=3.35, MLP=3.70`)
  - `n=500` (0% noise): $\chi^2 = 14.15, p = 6.85 \times 10^{-3}$ (`CatBoost=2.15, RF=2.55, XGBoost=3.02, MLP=3.52, Linear=3.75`)
  - `n=1000` (0% noise): $\chi^2 = 45.28, p = 3.47 \times 10^{-9}$ (`CatBoost=1.90, XGBoost=2.27, RF=2.35, MLP=3.83, Linear=4.65`)
  - `20% Label Noise (n=500)`: $\chi^2 = 15.08, p = 4.54 \times 10^{-3}$ (**`RF=2.40`**, `CatBoost=2.45`, **`Linear=2.75`**, `XGBoost=3.40`, `MLP=4.00`)
  - `20% Feature Noise (n=500)`: $\chi^2 = 33.80, p = 8.19 \times 10^{-7}$ (`CatBoost=2.20, RF=2.25, XGBoost=2.30, MLP=4.10, Linear=4.15`)
- **Overall Deployable Strategies Friedman Test:** $\chi^2 = 56.90, p = 6.27 \times 10^{-10}$, `CD = 2.3477` (`Always CatBoost=2.67, Smart Meta=3.23, Simple If-Else=3.45, Always RF=3.90, Inner-CV=4.10, Always Linear=5.75, Always XGBoost=5.80, Always MLP=7.10`).
- **Pairwise Wilcoxon + Holm-Bonferroni (`Simple If-Else Rule (LODO)`):**
  - Significantly beats `Always XGBoost` ($p_{\text{holm}} = 0.0035$, `18/20` wins), `Always MLP` ($p_{\text{holm}} = 0.00022$, `17/20` wins), and `Always Linear` ($p_{\text{holm}} = 0.0377$, `15/20` wins).
  - Matches `Inner-CV Selection` (`0.85875` vs `0.85842`, `14/20` wins, $p_{\text{holm}} = 0.861$) at **`2.56×` faster median CPU time** (`2,733.2 ms` vs `7,009.7 ms`).
  - Does **not** beat `Always CatBoost` on overall mean ROC-AUC (`0.85875` vs `0.86016`, `0/20` dataset-mean wins, $p_{\text{holm}} = 0.0831$), though it reduces median CPU cost by `~15%` (`2,733.2 ms` vs `3,214.9 ms`).

### 3. Honest Interpretation & Limitations
- **Confirmed:** Sample size and label-vs-feature noise produce statistically significant rank shifts (`p < 0.01`), with `Random Forest` taking rank #1 under `20%` label noise and `Linear` outranking `XGBoost` and `MLP` both at `n=100` and under `20%` label noise.
- **Confirmed:** The lightweight `Simple If-Else Rule` matches `Inner-CV Selection` accuracy (`0.85875` vs `0.85842`) while saving **`61%` of median CPU time** (`2.56×` speedup).
- **Limitation:** Because `Always CatBoost` is strong across most real datasets and training-set meta-features alone do not directly observe hidden label corruption, LODO selectors do not surpass `Always CatBoost` on overall mean ROC-AUC. Future work / Phase 4 discussion should frame the selector as a **compute-saving alternative to Inner-CV** and highlight **noisy-label detection** as the key missing meta-feature.

---

## Entry 011 — Phase 4 Complete: Manuscript Draft & Reproducible Repository Release

- **Date:** 2026-12-17
- **Artifacts:** `paper/manuscript.md`, updated `README.md`
- **Action Taken:**
  - Wrote full journal-ready manuscript draft (`paper/manuscript.md`) integrating all verified Phase 1–3 empirical results, tables, figures (`phase3_fig1_crossovers_and_noise.png`, `phase3_fig2_cd_and_pareto.png`), statistical tests, honest limitations, and all 19 verified references.
  - Updated `README.md` with complete findings summary, repository structure, and end-to-end CPU reproduction commands.
- **Next Step:** Commit and push the completed repository (`Phases 1–4`) to GitHub (`origin main`).
