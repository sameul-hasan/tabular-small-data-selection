# Research Project Memory

## 1. Research Identity

- **Working Title:** Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data
- **Repository Slug:** `tabular-small-data-selection`
- **Researcher Profile:** Software Engineering undergraduate student at Daffodil International University (DIU), Bangladesh, interested in AI/ML research, algorithms, and reproducible software engineering.
- **Target Publication Standard:** Q1/Q2 peer-reviewed journal (*IEEE Access*, *PLOS ONE*, or Elsevier Q1 such as *Applied Soft Computing*, *Expert Systems with Applications*, or *Information Sciences*), selected once final empirical results are complete.

---

## 2. Core Research Idea & Locked Direction (Option A + Choice 1)

Investigate **when and why** tree ensembles, neural networks, and regularized linear models cross over in generalization performance as tabular training data shrink (`n = 100–1,000`) or become noisy (`0%–20%` feature corruption vs. label flipping), and derive a lightweight, interpretable **data-dependent model-selection framework** for low-compute CPU environments.

- **Five Model Families:** Regularized Linear (`LogisticRegression`), `RandomForestClassifier`, `XGBClassifier`, `CatBoostClassifier`, and `MLPClassifier`.
- **Benchmark Design:** 20 diverse **mixed numerical + categorical** public OpenML-CC18 / Grinsztajn binary classification datasets (`N >= 1,200`) preprocessed via leakage-free `ColumnTransformer` pipelines, plus controlled synthetic stress tests isolating dimensionality (`p / n`) and feature interactions.
- **Fair Tuning & Validation:** Heavy fair tuning (25–30 configs per model via inner Stratified CV with incremental auto-save checkpointing), Demšar (2006) statistical tests (Friedman, Nemenyi CD, Wilcoxon + Holm-Bonferroni), and COSEAL (2025) Leave-One-Dataset-Out (LODO) CV comparing a **Simple If-Else Decision Rule** and a **Smart Meta-Predictor** against always-best-family and standard 5-fold CV selection.

See [JOURNAL_BLUEPRINT.md](./JOURNAL_BLUEPRINT.md) and [LITERATURE_REVIEW.md](./LITERATURE_REVIEW.md) for full details.

---

## 3. Research Integrity Rules

- Never fabricate experimental results, metrics, or paper citations.
- Never claim statistical significance without proper multi-dataset non-parametric testing.
- Never treat a single dataset's result as universally applicable.
- Prevent data leakage strictly: fit all scalers, encoders, imputers, and selectors inside training folds (`scikit-learn` `Pipeline`); never alter or inspect the locked holdout test set during model selection.
- Separate exploratory synthetic pilots from confirmatory 20-dataset conclusions.
- Document all random seeds, package versions, limitations, and CPU compute costs transparently in [RESEARCH_LOG.md](./RESEARCH_LOG.md).
