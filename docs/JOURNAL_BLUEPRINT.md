# Journal Research Blueprint (Option A + Choice 1)

**Working Title:** Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data  
**Target Venues:** Executed to Q1 journal standards first; exact target (*IEEE Access*, *PLOS ONE*, or Elsevier Q1 such as *Applied Soft Computing* / *Expert Systems with Applications* / *Information Sciences*) selected once final empirical results are complete  
**Compute Constraint:** 100% CPU-compatible, reproducible low-compute workflow (zero GPU requirement)

---

## 1. Locked Novelty Positioning (Option A)

Grounded in [LITERATURE_REVIEW.md](./LITERATURE_REVIEW.md), this paper delivers **four unified, publishable contributions**:

1. **Within-Dataset Sample-Size Crossover Curves (`n = 100 → 1,000+`):**  
   By subsampling inside each dataset against a locked clean holdout test set, we decouple training sample size from dataset domain (addressing a limitation of fixed-size benchmarks such as TabZilla, TALENT, and TabArena).
2. **Feature Noise vs. Label Noise Across Five Classical Model Families:**  
   We systematically separate controlled **label flipping (`0%, 10%, 20%`)** from **feature corruption (`0%, 10%, 20%`)** under small sample sizes across Linear, Random Forest, XGBoost, CatBoost, and MLP.
3. **Lightweight, Interpretable, CPU-Cheap Model-Selection Rule:**  
   Instead of heavy CNN meta-learners (AutoIRAD) or 100+ `PyMFE` features, we derive a transparent decision rule from fast dataset properties and validate it via **Leave-One-Dataset-Out (LODO) CV** against *"always pick best single model family"* and standard 5-fold CV selection.
4. **Zero-Foundation-Model, Zero-Contamination Low-Compute Rigor:**  
   Following COSEAL (2025/2026) guidelines, we avoid pre-trained foundation model benchmark-contamination risks and focus on fast, deployable CPU models.

---

## 2. Locked Experimental Protocol (Choice 1)

### A. Benchmark Suites
1. **Real Public Benchmark Suite (20 Datasets):**
   - 20 diverse **mixed numerical + categorical** public OpenML-CC18 / Grinsztajn-benchmark **binary classification** tabular datasets spanning medical, financial, industrial, and scientific domains.
   - Preprocessed cleanly via a leakage-free `ColumnTransformer` inside each `scikit-learn` `Pipeline`.
   - Selection criterion: `N >= 1,200` total rows so every dataset supports a **locked clean holdout test set** plus within-dataset training subsamples `n_train ∈ {100, 250, 500, 1,000}`.
2. **Controlled Synthetic Stress Suite:**
   - Isolates **H2 (Dimensionality `p/n`)** by varying uninformative features alongside informative ones.
   - Isolates **H3 (Feature Interactions)** by contrasting purely additive linear targets against nonlinear / multiplicative interaction targets.

### B. Five Core Model Families
All preprocessing (`StandardScaler`, imputation/encoding when applicable) stays strictly inside `scikit-learn` `Pipeline` objects to guarantee zero data leakage:
1. **Regularized Linear:** `LogisticRegression` (inside `Pipeline` with `StandardScaler`)
2. **Bagging Tree Ensemble:** `RandomForestClassifier`
3. **Gradient Boosting 1:** `XGBClassifier`
4. **Gradient Boosting 2:** `CatBoostClassifier`
5. **Neural Network Baseline:** `MLPClassifier` (inside `Pipeline` with `StandardScaler`)

### C. Noise Injection Protocol (Training Set Only)
The locked holdout test set is **never** altered or contaminated:
- **Label Noise (`0%, 10%, 20%`):** Randomly flip `0%, 10%, 20%` of training labels `y_train`.
- **Feature Noise (`0%, 10%, 20%`):** Randomly corrupt `0%, 10%, 20%` of training feature cells `X_train` using zero-mean Gaussian noise scaled to each feature's training-set standard deviation.

### D. Fair Hyperparameter Tuning & Multi-Seed Reproducibility
- **Heavy Fair Tuning Budget:** **25–30 hyperparameter configurations per model** via inner Stratified CV random/Bayesian search with an equal evaluation budget across all 5 model families (removing any reviewer objection about under-tuned MLPs or GBDTs).
- **Auto-Save Checkpointing:** Every `(dataset, n_train, noise_type, noise_level, seed, model)` run is saved incrementally to disk so long CPU runs can safely pause and resume without losing progress.
- **Repeated Seeds:** Multiple fixed random seeds per condition, reporting `mean ± std`.

### E. Evaluation Metrics (Generalization + Efficiency)
- **Predictive Metrics:** ROC-AUC (primary), Balanced Accuracy, F1-Score, Log-Loss.
- **Efficiency Metrics:** CPU training time (ms), inference latency (ms per 1,000 rows), and serialized model size (KB).

### F. Cheap Dataset Meta-Features for the Selection Rule
Computed strictly from `(X_train, y_train)` in milliseconds:
- `n_train` (sample size), `p` (dimensionality), and `p / n_train` ratio
- Class imbalance ratio and missing-value ratio
- Median absolute feature skewness / heavy-tail summary
- **Nonlinearity proxy:** performance gap between a regularized linear pilot and a shallow depth-3 decision tree inside `X_train` CV
- **Noise / instability proxy:** small-sample CV fold variance and boundary-disagreement rate

### G. Dual Selector Comparison & Statistical Validation
- **Two Selectors Compared Head-to-Head:**
  1. **Simple If-Else Decision Rule:** A shallow, human-readable decision tree rule derived from cheap dataset meta-features (publishable as a clear practitioner flowchart).
  2. **Smart Meta-Predictor:** A lightweight meta-learner predicting expected model performance/ranking from the same meta-features.
- **Multi-Dataset Hypothesis Testing (Demšar 2006):** Friedman test across the 20 datasets, Nemenyi post-hoc Critical Difference (CD) diagrams, and paired Wilcoxon signed-rank tests with Holm-Bonferroni correction.
- **Selector Validation (COSEAL 2025):** **Leave-One-Dataset-Out (LODO) CV** comparing both proposed selectors against:
  1. **Single-Family Baselines** (e.g., always CatBoost, always XGBoost, always Random Forest, always Linear), and
  2. **Conventional 5-Fold CV Selection** (comparing both final test ROC-AUC and total CPU runtime).

---

## 3. Four-Phase Execution Roadmap

1. **Phase 1 — Synthetic Hypothesis Pilots (`H1–H4`):**
   - Resolve macOS `libomp` for XGBoost and run Experiment 1 (Sample Size + Feature/Label Noise).
   - Build and run Experiment 2 (Dimensionality `p/n` + Linear vs. Interaction stress tests).
2. **Phase 2 — 20-Dataset Real-World Benchmark:**
   - Curate, document, and cache 20 OpenML/UCI binary classification datasets (`N >= 1,200`).
   - Run the fair nested-CV subsampling (`n_train ∈ {100, 250, 500, 1,000}`) and noise (`0%, 10%, 20%`) benchmark suite on CPU with checkpointing.
3. **Phase 3 — Selection Rule & Statistical Validation:**
   - Extract cheap meta-features on all training regimes.
   - Train/derive the interpretable selection rule and evaluate via LODO CV + Demšar statistical tests.
4. **Phase 4 — Manuscript & Reproducibility Package:**
   - Generate publication-grade CD diagrams, crossover heatmaps, Pareto accuracy–CPU plots, LaTeX/Markdown tables, and full manuscript draft.
