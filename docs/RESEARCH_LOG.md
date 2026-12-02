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
