# Literature Review & Novelty Positioning (2006–2026)

**Working Title:** Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data  

This review synthesizes the verified literature from **2006 through 2026** across classical GBDTs, modern tabular deep learning, tabular foundation models, noise robustness, and automated algorithm selection—so we can defend genuine novelty against peer reviewers.

---

## 1. Thematic Synthesis of the Field (2021–2026)

### Theme A — Classical GBDTs vs. Tabular Deep Learning (2021–2024)
- **Shwartz-Ziv & Armon (2022, *Information Fusion*, [arXiv:2106.03253](https://arxiv.org/abs/2106.03253))** tested early specialized tabular deep models (TabNet, NODE, DNF-Net) against XGBoost and showed XGBoost consistently won, trained faster, and required far less hyperparameter tuning.
- **Gorishniy et al. (2021, NeurIPS, [arXiv:2106.11959](https://arxiv.org/abs/2106.11959))** introduced stronger tabular DL baselines (ResNet-like, FT-Transformer) that narrowed the gap after tuning, though GBDTs remained a formidable default.
- **Grinsztajn et al. (2022, NeurIPS, [arXiv:2207.08815](https://arxiv.org/abs/2207.08815), [Local PDF](../references/2207.08815v1.pdf))** moved past leaderboard scores to identify *why* trees beat NNs on typical tabular data: (1) trees learn irregular/non-smooth target functions while NNs favor smooth functions, (2) trees naturally ignore uninformative columns, and (3) tabular features are not rotation-invariant.
- **McElfresh et al. (2023, NeurIPS — *TabZilla*, [arXiv:2305.02997](https://arxiv.org/abs/2305.02997))** evaluated 19 algorithms across 176 OpenML datasets using `PyMFE` meta-features. They found performance differences between NNs and GBDTs are small on ~2/3 of datasets, light tuning beats switching model families on ~1/3, GBDTs dominate skewed/heavy-tailed distributions, and **TabPFN** excelled on smaller regimes ($N \le 3{,}000$).
- **Uddin & Lu (2024, *PLOS ONE* 19(4): e0301541, [DOI](https://doi.org/10.1371/journal.pone.0301541))** used paired statistical tests across 200 datasets to confirm statistically significant superiority of tree-based classifiers over non-tree counterparts (SVM, Logistic Regression, k-NN).
- **Ye et al. (2024, *TALENT*, [arXiv:2407.00956](https://arxiv.org/abs/2407.00956))** and **Zabërgja et al. (2024/2025, [arXiv:2402.03970](https://arxiv.org/abs/2402.03970))** scaled comparisons to 300+ datasets and 17 classical/DL/AutoML methods, reinforcing GBDT robustness while highlighting how tuning and ensembling affect rankings.

### Theme B — The 2024–2025 Simple-MLP Revival
- **Holzmüller, Grinsztajn & Steinwart (2024, NeurIPS — *Better by Default* / *RealMLP*, [arXiv:2407.04491](https://arxiv.org/abs/2407.04491))** challenged unfair HPO comparisons by introducing **RealMLP** (with robust scaling/smooth clipping, numerical embeddings, and learnable feature-selection scaling) plus **meta-tuned defaults** learned across 118 datasets—making out-of-the-box MLPs much more competitive with GBDTs.
- **Gorishniy, Kotelnikov & Babenko (2025, ICLR — *TabM*, [arXiv:2410.24210](https://arxiv.org/abs/2410.24210))** showed that complex attention/retrieval tabular NNs are often over-engineered; instead, **TabM** applies parameter-efficient BatchEnsemble-style ensembling to MLPs with lightweight rank-one perturbations, achieving strong efficiency and accuracy.

### Theme C — Tabular Foundation Models & Living Benchmarks (2025–2026)
- **Hollmann et al. (2025, *Nature*, [arXiv:2207.01848](https://arxiv.org/abs/2207.01848) — *TabPFN*)** shifted small-data tabular learning ($N \le 10{,}000$) from per-dataset gradient training to **in-context learning (ICL)** in a transformer pre-trained on millions of synthetic datasets.
- **Erickson et al. (2025, NeurIPS — *TabArena*, [arXiv:2506.16791](https://arxiv.org/abs/2506.16791))** introduced a continuously maintained ("living") benchmark enforcing strict validation, tuning limits, and post-hoc ensembling—confirming that while GBDTs/ensembles dominate larger budgets and tables, **tabular foundation models excel on smaller datasets**.
- **TabICL (2025, ICML, [arXiv:2502.05564](https://arxiv.org/abs/2502.05564))** introduced a two-stage column-then-row attention architecture pre-trained on synthetic tables up to 60K rows and scalable at inference, overcoming earlier TabPFN scaling limits.
- **Wu et al. (2025, ICML — *APT*, [arXiv:2502.04573](https://arxiv.org/abs/2502.04573))** added adversarial synthetic data generation during PFN pre-training to strengthen zero-shot performance on small classification tasks.

### Theme D — Noise Robustness on Tabular Data (2024–2026)
- **Eisenbürger et al. (2024, [arXiv:2409.08647](https://arxiv.org/abs/2409.08647))** studied label noise in GBDTs and proposed gradient-based label-noise detection and relabeling methods for tabular classification.
- **Morampudi et al. (MDPI *Algorithms*, [DOI: 10.3390/a19090730](https://doi.org/10.3390/a19090730))** evaluated XGBoost, LightGBM, and CatBoost under symmetric, asymmetric pair-flip, and instance-dependent label noise—showing library-specific divergence (e.g., at 40% symmetric/asymmetric label noise, **CatBoost** degraded significantly less than LightGBM, with XGBoost intermediate, whereas gaps narrowed under instance-dependent noise).
- **Noise Immunity in In-Context Tabular Learning (2026, [arXiv:2604.04868](https://arxiv.org/abs/2604.04868))** empirically examined how TabPFN's attention mechanisms retain feature rankings and ROC-AUC stability under target contamination.

### Theme E — Meta-Learning, Algorithm Selection & Evaluation Rigor (2006–2026)
- **Demšar (2006, *JMLR* 7: 1–30, [Paper Link](https://jmlr.org/papers/v7/demsar06a.html))** established standard non-parametric multi-dataset testing (Friedman test, Nemenyi post-hoc critical difference, Wilcoxon signed-rank test).
- **Dagan et al. (2024, *Information Fusion* 105: 102210 — *AutoIRAD*, [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253523005262))** converted tabular datasets into images to feed pre-trained CNNs (e.g., VGG) for automated algorithm selection.
- **COSEAL Research Network (2025/2026, [arXiv:2512.16491](https://arxiv.org/abs/2512.16491))** published *Best Practices For Empirical Meta-Algorithmic Research*, highlighting Leave-One-Problem-Out (LOPO) validation and **benchmark data contamination** risks when pre-trained foundation models or LLMs have seen evaluation benchmarks during pre-training.

---

## 2. Master Verified Reference Table

| Reference | Year & Venue / Link | Core Scope | Key Verified Finding | Gap Left Open |
| :--- | :--- | :--- | :--- | :--- |
| **Grinsztajn et al.** | 2022, NeurIPS ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)) | Trees vs. DL on tabular data | Trees win via irregular splits, robustness to useless columns, non-rotation invariance. | Fixed dataset sizes; did not separate *feature corruption* vs. *label noise* across shrinking `n`. |
| **Shwartz-Ziv & Armon** | 2022, *Info. Fusion* ([arXiv:2106.03253](https://arxiv.org/abs/2106.03253)) | XGBoost vs. early tabular DL | XGBoost wins faster with less tuning. | No sample-size crossover curves or selection rule. |
| **Gorishniy et al.** | 2021, NeurIPS ([arXiv:2106.11959](https://arxiv.org/abs/2106.11959)) | ResNet / FT-Transformer vs. GBDTs | Tuned DL narrows gap, GBDTs stay strong. | Focuses on large/medium tables and GPU tuning. |
| **McElfresh et al. (TabZilla)** | 2023, NeurIPS ([arXiv:2305.02997](https://arxiv.org/abs/2305.02997)) | 19 models × 176 OpenML datasets + `PyMFE` | GBDTs beat NNs on skewed data; tuning often beats switching families; TabPFN wins at $N \le 3{,}000$. | Evaluates each dataset at fixed `N` (domain confounded with `N`); uses hundreds of `PyMFE` features. |
| **Uddin & Lu** | 2024, *PLOS ONE* ([DOI](https://doi.org/10.1371/journal.pone.0301541)) | 200 datasets (trees vs. non-trees) | Statistically significant superiority of tree models over SVM/LogReg/k-NN. | Global ranking only; no regime-crossover or noise-dependent selector. |
| **Ye et al. (TALENT)** | 2024 ([arXiv:2407.00956](https://arxiv.org/abs/2407.00956)) | 300+ tabular datasets (DL vs. trees) | Large-scale architectural and ensembling benchmark. | Not focused on ultra-low-compute small/noisy regime rules. |
| **Zabërgja et al.** | 2024/2025 ([arXiv:2402.03970](https://arxiv.org/abs/2402.03970)) | 17 classical, DL & AutoML models | Benchmarks whether DL beats GBDTs across datasets. | Leaderboard comparison rather than mechanistic crossover rules. |
| **Holzmüller et al. (RealMLP)** | 2024, NeurIPS ([arXiv:2407.04491](https://arxiv.org/abs/2407.04491)) | Meta-tuned MLPs & GBDTs (118 datasets) | Pre-tuned MLP defaults + embeddings greatly improve out-of-the-box MLP accuracy. | Does not derive small-`n` feature/label noise crossover rules. |
| **Gorishniy et al. (TabM)** | 2025, ICLR ([arXiv:2410.24210](https://arxiv.org/abs/2410.24210)) | Parameter-efficient MLP ensembling | Implicit MLP ensembles outperform heavier tabular transformers efficiently. | Evaluated in standard DL settings, not ultra-small noisy CPU selection. |
| **Hollmann et al. (TabPFN)** | 2025, *Nature* ([arXiv:2207.01848](https://arxiv.org/abs/2207.01848)) | In-context transformer pre-trained on synthetic priors | Top accuracy on small data ($N \le 10{,}000$) without per-dataset training. | Heavy foundation model; pre-training/compute dependency vs. tiny classical CPU models. |
| **Erickson et al. (TabArena)** | 2025, NeurIPS ([arXiv:2506.16791](https://arxiv.org/abs/2506.16791)) | Living tabular benchmark | Confirms tabular foundation models excel on small data; GBDTs lead on large budgets. | Evaluates models, not lightweight interpretable selection rules under injected noise. |
| **TabICL** | 2025, ICML ([arXiv:2502.05564](https://arxiv.org/abs/2502.05564)) | Scalable two-stage tabular ICL | Scales ICL beyond early TabPFN limits via column-then-row attention. | Transformer foundation paradigm; not a classical CPU model-selection rule. |
| **Wu et al. (APT)** | 2025, ICML ([arXiv:2502.04573](https://arxiv.org/abs/2502.04573)) | Adversarially pre-trained tabular transformer | Improves zero-shot small-data classification robustness. | Transformer foundation paradigm; not a classical CPU model-selection rule. |
| **Eisenbürger et al.** | 2024 ([arXiv:2409.08647](https://arxiv.org/abs/2409.08647)) | Label noise detection in GBDTs | Gradient-based noise detection & relabeling for tabular classification. | Focuses on GBDTs/cleaning rather than cross-family selection (`Linear` vs. `RF` vs. `GBDT` vs. `MLP`). |
| **Morampudi et al.** | MDPI *Algorithms* ([DOI](https://doi.org/10.3390/a19090730)) | XGBoost vs. LightGBM vs. CatBoost under label noise | CatBoost shows lower degradation than LightGBM at 40% symmetric/asymmetric noise. | GBDTs only; omits Regularized Linear, Random Forest, MLP, and feature-vs-label noise comparison. |
| **TabPFN Noise Immunity** | 2026 ([arXiv:2604.04868](https://arxiv.org/abs/2604.04868)) | TabPFN under target/data corruption | Attention-based ICL shows resilience to label noise. | Studies TabPFN specifically, not low-compute classical model selection. |
| **Dagan et al. (AutoIRAD)** | 2024, *Info. Fusion* ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253523005262)) | CNN meta-learning for algorithm selection | Converts tables to images and runs VGG CNNs to select models. | Heavy vision-CNN overhead; opaque compared to simple statistical rules. |
| **COSEAL Guidelines** | 2025/2026 ([arXiv:2512.16491](https://arxiv.org/abs/2512.16491)) | Algorithm selection evaluation standards | Details LOPO validation and warns against benchmark data contamination in pre-trained selectors/FMs. | Methodological guideline rather than empirical tabular study. |
| **Demšar** | 2006, *JMLR* ([Paper](https://jmlr.org/papers/v7/demsar06a.html)) | Multi-dataset statistical comparisons | Friedman + Nemenyi / Wilcoxon testing standards. | Statistical toolkit used to validate our framework. |

---

## 3. Confirmed 2026 Novelty Gaps (4 Sharp Pillars)

1. **Gap 1 — Within-Dataset Sample-Size Crossover Curves (`n = 100 → 1,000+`) Decoupled from Domain:**  
   Existing benchmarks (TabZilla, TALENT, TabArena) test each dataset at a fixed `N`, confounding sample size with dataset domain. Subsampling *within the same datasets* against a locked clean holdout test set isolates exact crossover thresholds across `n`, `p/n`, and interaction complexity.
2. **Gap 2 — Joint Feature Noise vs. Label Noise Across All 5 Classical Families:**  
   Grinsztajn (2022) tested *uninformative columns*; Morampudi et al. tested *GBDTs only* under label noise; Eisenbürger (2024) focused on *cleaning GBDTs*. None systematically compare **Regularized Linear, Random Forest, XGBoost, CatBoost, and MLP** across controlled **feature noise vs. label noise (`0%–20%`)** as `n` shrinks.
3. **Gap 3 — Lightweight, Interpretable, CPU-Cheap Selection Rule:**  
   AutoIRAD (2024) uses heavy CNNs on table-to-image encodings and TabZilla uses hundreds of `PyMFE` features. On very low compute and small `n` (where 5-fold CV has tiny, noisy validation folds), a **fast, human-readable selection rule** (compared alongside a lightweight meta-predictor) derived from a handful of cheap dataset properties—and validated via **Leave-One-Dataset-Out CV** against *"always pick CatBoost/XGBoost"* and standard CV—is genuinely useful and testable.
4. **Gap 4 — Zero-Foundation-Model, Zero-Contamination Low-Compute Baseline:**  
   Per **COSEAL (2025/2026)**, pre-trained foundation models carry benchmark-contamination and transformer-memory overhead concerns. Focusing strictly on **5 lightweight classical models on CPU** yields an ultra-fast, reproducible, deployment-ready decision framework for resource-constrained settings.

---

## 4. Likely 2026 Reviewer Objections & How We Answer Them

- **Objection 1: *"Why not just use TabPFN or TabICL for small tabular data?"***  
  **Answer:** TabPFN/TabICL are transformer foundation models requiring large pre-trained weights and heavier inference/memory footprints (plus COSEAL 2025/2026 data-contamination caveats on public benchmarks). Our study targets **ultra-low-compute CPU environments**, **interpretable classical models**, and **controlled noise/dimensionality diagnostics**. *(Optional later extension: compare our classical selector against TabPFN on a small subset purely as a reference ceiling.)*
- **Objection 2: *"Didn't Grinsztajn (2022) and TabZilla (2023) already explain when trees beat NNs?"***  
  **Answer:** Yes at fixed dataset sizes and without separating feature corruption vs. label flipping. We extend their work by isolating **within-dataset `n` crossovers**, **feature vs. label noise (`0%–20%`)**, and translating those insights into a **validated, lightweight LODO selection rule**.
- **Objection 3: *"Didn't RealMLP (2024) and TabM (2025) fix tabular MLPs?"***  
  **Answer:** RealMLP and TabM improved tabular deep learning using meta-tuned defaults and implicit ensembling. Including a well-scaled regularized MLP baseline (and acknowledging RealMLP/TabM as modern DL advances) keeps our claims honest: we test *standard low-compute MLPs* vs. tree ensembles and linear models under extreme small/noisy regimes, without overclaiming against every 2025 DL variant.
- **Objection 4: *"Why not just run 5-fold CV on all 5 models and pick the winner?"***  
  **Answer:** When `n = 100`–`250`, each validation fold has only 20–50 rows—making CV model selection high-variance and prone to overfitting the validation split—while costing $5 \times K$ fits. We **explicitly benchmark our dataset-characteristic selectors against standard CV selection** in both accuracy and CPU time.

---

## 5. Finalized Research Questions & Falsifiable Hypotheses

- **RQ1 (Sample Size):** At what training sizes `n` do Regularized Linear models or Random Forests outperform Gradient Boosting (XGBoost/CatBoost) and MLPs, and where do crossovers occur within the same dataset?
- **RQ2 (Dimensionality & Interactions):** How do feature-to-sample ratio (`p/n`) and linear vs. nonlinear feature interactions shift those crossovers?
- **RQ3 (Noise Robustness):** How differently do feature corruption vs. label flipping (`0%–20%`) degrade Linear, RF, XGBoost, CatBoost, and MLP under small `n`?
- **RQ4 (Model-Selection Framework):** Can a lightweight, interpretable selection rule (and a compact meta-predictor) built from cheap dataset meta-features outperform *"always pick the best single family"* and standard small-sample CV selection under Leave-One-Dataset-Out evaluation and strict CPU budgets?

---

## 6. Direct Reference Links (All Verified Sources)

1. Grinsztajn et al. (2022, NeurIPS): https://arxiv.org/abs/2207.08815 ([Local PDF](../references/2207.08815v1.pdf))
2. Shwartz-Ziv & Armon (2022, *Information Fusion*): https://arxiv.org/abs/2106.03253
3. Gorishniy et al. (2021, NeurIPS): https://arxiv.org/abs/2106.11959
4. McElfresh et al. (2023, NeurIPS — *TabZilla*): https://arxiv.org/abs/2305.02997
5. Uddin & Lu (2024, *PLOS ONE*): https://doi.org/10.1371/journal.pone.0301541
6. Ye et al. (2024 — *TALENT*): https://arxiv.org/abs/2407.00956
7. Zabërgja et al. (2024/2025): https://arxiv.org/abs/2402.03970
8. Holzmüller, Grinsztajn & Steinwart (2024, NeurIPS — *RealMLP*): https://arxiv.org/abs/2407.04491
9. Gorishniy, Kotelnikov & Babenko (2025, ICLR — *TabM*): https://arxiv.org/abs/2410.24210
10. Hollmann et al. (2025, *Nature* — *TabPFN*): https://arxiv.org/abs/2207.01848
11. Erickson et al. (2025, NeurIPS — *TabArena*): https://arxiv.org/abs/2506.16791
12. TabICL (2025, ICML): https://arxiv.org/abs/2502.05564
13. Wu et al. (2025, ICML — *APT*): https://arxiv.org/abs/2502.04573
14. Eisenbürger et al. (2024 — GBDT Label Noise): https://arxiv.org/abs/2409.08647
15. Morampudi et al. (MDPI *Algorithms* — GBDT Noise Robustness): https://doi.org/10.3390/a19090730
16. *Noise Immunity in In-Context Tabular Learning* (2026 — TabPFN): https://arxiv.org/abs/2604.04868
17. Dagan et al. (2024, *Information Fusion* — *AutoIRAD*): https://www.sciencedirect.com/science/article/abs/pii/S1566253523005262
18. COSEAL Research Network (2025/2026 — Empirical Meta-Algorithmic Guidelines): https://arxiv.org/abs/2512.16491
19. Demšar (2006, *JMLR*): https://jmlr.org/papers/v7/demsar06a.html
