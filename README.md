# Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data

**Repository:** `tabular-small-data-selection`  
**Author:** Sameul Hasan (Department of Software Engineering, Daffodil International University, Bangladesh)  
**Status:** Phases 1–4 Complete (Synthetic Pilots, 20-Dataset Nested-CV Benchmark, LODO & Demšar Validation, Manuscript Draft)

> A low-compute, CPU-reproducible research codebase investigating **when and why** tree ensembles, neural networks, and regularized linear models cross over in generalization performance under shrinking training sample sizes, varying dimensionality and interaction complexity, and controlled feature vs. label noise—and evaluating lightweight, data-dependent model selection under strict Leave-One-Dataset-Out (LODO) cross-validation.

---

## 1. Key Verified Findings

1. **Controlled Synthetic Crossovers (Phase 1):**
   - **Sample Size & Label Noise (`Exp 1`):** Tree ensembles (`CatBoost` `0.840`, `Random Forest` `0.830`) outperform `MLP` (`0.811`) at `n = 100`, while `MLP` leads clean smooth clusters at `n = 500–1000` (`0.937 → 0.957`). Under `20%` label noise, `MLP` collapses (`0.937 → 0.807`) and `Random Forest` takes `#1` (`0.870`).
   - **Dimensionality & Interactions (`Exp 2`):** Adding uninformative columns (`p = 10 → 200` at `n = 250`) collapses `MLP` (`0.921 → 0.595`) while `XGBoost` (`0.772`) and `CatBoost` (`0.770`) stay resilient. `Linear (LogReg)` dominates additive targets (`0.978` in `1.1 ms`), `MLP` leads pairwise multiplicative interactions (`0.877`), and `XGBoost`/`CatBoost` lead threshold rules (`0.901`).
2. **20-Dataset OpenML Benchmark (`2,400` Evaluations, Phase 2):**
   - Statistically significant rank shifts across all regimes (Friedman $p < 0.01$, Nemenyi `CD = 1.3639`).
   - Under `20%` **label noise** (`n = 500`), **`Random Forest` ranks `#1` (`2.40`)** and **`Linear (LogReg)` (`2.75`)** outranks both `XGBoost` (`3.40`) and `MLP` (`4.00`), winning `7/20` datasets.
   - Under `20%` **feature noise**, `XGBoost` (`8/20` wins) and `CatBoost` (`7/20` wins) dominate.
3. **LODO Selection & Compute Efficiency (`480` Instances, Phase 3):**
   - An interpretable depth-3 **If-Else Decision Rule** achieves **`0.85875`** mean ROC-AUC under 20-fold LODO CV—matching conventional `Inner-CV Selection` (`0.85842`, `14/20` dataset wins) at **`2.56×` lower median CPU time** (`2,733.2 ms` vs. `7,009.7 ms`), and significantly outperforming `Always XGBoost` ($p_{\text{holm}} = 0.0035$), `Always MLP` ($p_{\text{holm}} = 0.00022$), and `Always Linear` ($p_{\text{holm}} = 0.0377$).
   - `Always CatBoost` retains the highest overall mean ROC-AUC (`0.86016`), highlighting training-set label-noise estimation as the key missing meta-feature for future selectors.

---

## 2. Repository Structure

```text
tabular-small-data-selection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── dataset_catalog.py                   # OpenML loader & 20-dataset validator
│   └── dataset_summary.csv                  # Verified 20-dataset manifest
├── docs/
│   ├── JOURNAL_BLUEPRINT.md                 # Locked Option A + Choice 1 protocol
│   ├── LITERATURE_REVIEW.md                 # 2006–2026 verified synthesis (19 papers)
│   ├── RESEARCH_MEMORY.md                   # Research identity & integrity rules
│   └── RESEARCH_LOG.md                      # Chronological log (Entries 001–011)
├── experiments/
│   ├── exp1_sample_size_and_noise.py        # Phase 1: sample size & noise sweeps
│   ├── exp2_dimensionality_and_interactions.py # Phase 1: p/n & interaction stress tests
│   ├── benchmark_engine.py                  # Phase 2: 25-trial nested-CV benchmark engine
│   ├── phase3_selection_and_stats.py        # Phase 3: LODO CV & Demšar (2006) tests
│   └── results/                             # Saved CSVs, decision rules & figures
├── paper/
│   └── manuscript.md                        # Complete journal manuscript draft
├── references/                              # Local reference PDFs (git-ignored)
└── week1_evaluation_fundamentals/
    └── baseline_experiment.py               # Leakage-free baseline, CV & leakage demo
```

---

## 3. Quick Environment Setup & Reproduction (CPU-Only)

Requires Python 3.11 and [`uv`](https://docs.astral.sh/uv/) (or `venv` + `pip`):

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
```

On macOS, if `libomp` is not installed system-wide, load `scikit-learn`'s bundled OpenMP runtime for `xgboost`:

```bash
export DYLD_LIBRARY_PATH=.venv/lib/python3.11/site-packages/sklearn/.dylibs
```

Reproduce the full pipeline end-to-end:

```bash
.venv/bin/python week1_evaluation_fundamentals/baseline_experiment.py
.venv/bin/python experiments/exp1_sample_size_and_noise.py
.venv/bin/python experiments/exp2_dimensionality_and_interactions.py
.venv/bin/python data/dataset_catalog.py
.venv/bin/python experiments/benchmark_engine.py --datasets all --n-iter 25 --seeds 0 1 2 --search-jobs -1
.venv/bin/python experiments/phase3_selection_and_stats.py
```

---

## 4. Documentation & Manuscript Links

- **[Manuscript Draft](paper/manuscript.md)** — Full journal manuscript with Abstract, Introduction, Related Work (19 citations), Methodology, Results, Discussion, and Limitations.
- **[Journal Blueprint](docs/JOURNAL_BLUEPRINT.md)** — Locked experimental protocol, tuning budget, and validation plan.
- **[Literature Review (2006–2026)](docs/LITERATURE_REVIEW.md)** — Verified synthesis of 19 papers with direct URLs.
- **[Research Log](docs/RESEARCH_LOG.md)** — Timestamped record of all 11 project entries.
