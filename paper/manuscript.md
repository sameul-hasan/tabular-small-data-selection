# Beyond Benchmark Accuracy: A Data-Dependent Model Selection Framework for Tabular Learning Under Limited and Noisy Data

**Author:** Sameul Hasan  
**Affiliation:** Department of Software Engineering, Daffodil International University, Bangladesh  
**Repository:** https://github.com/sameul-hasan/tabular-small-data-selection  

---

## Abstract

Practitioners frequently default to gradient-boosted decision trees (GBDTs) for tabular classification, yet it remains unclear when this heuristic breaks down under shrinking sample sizes, rising dimensionality, differing feature-interaction structures, and controlled feature versus label noise. Furthermore, running multi-model cross-validation across all candidate families is computationally expensive and prone to high variance when training samples are scarce (`n = 100–500`). In this study, we investigate five classical, CPU-efficient model families—Regularized Logistic Regression, Random Forest, XGBoost, CatBoost, and Multi-Layer Perceptron (MLP)—across two controlled synthetic stress suites and 20 diverse mixed numerical/categorical OpenML binary classification datasets (`2,400` evaluated pipelines with equal 25-trial inner Stratified CV tuning against locked clean holdout test sets). First, synthetic stress tests confirm sharp regime crossovers: MLP leads on clean low-dimensional (`p = 10`, `0.921` ROC-AUC) and pairwise multiplicative tasks (`0.877`) but collapses under uninformative noise columns (`0.595` at `p = 200`), axis-aligned threshold rules (`0.776`), and `20%` label noise (`0.937 → 0.807`), whereas Regularized Linear dominates additive tasks (`0.978` in `1.1 ms`) and CatBoost/XGBoost lead under high `p/n` (`0.770–0.772`). Second, across the 20 real OpenML datasets, Friedman tests confirm statistically significant rank differences in every regime ($p < 0.01$, Nemenyi `CD = 1.3639`): CatBoost ranks first on clean data (`2.05` at `n = 100`, `1.90` at `n = 1000`), whereas Random Forest takes rank `#1` (`2.40`) and Regularized Linear (`2.75`) outranks both XGBoost (`3.40`) and MLP (`4.00`) under `20%` label noise (`Linear` winning `7/20` datasets). Third, under strict 20-fold Leave-One-Dataset-Out (LODO) evaluation using 13 cheap training-set meta-features, an interpretable depth-3 **If-Else Decision Rule** achieves `0.85875` mean ROC-AUC—matching conventional Inner-CV selection (`0.85842`, `14/20` dataset wins) at **`2.56×` lower median CPU time** (`2,733.2 ms` vs. `7,009.7 ms`) and significantly outperforming Always-XGBoost ($p_{\text{holm}} = 0.0035$), Always-MLP ($p_{\text{holm}} = 0.00022$), and Always-Linear ($p_{\text{holm}} = 0.0377$). While `Always CatBoost` retains the highest overall mean ROC-AUC (`0.86016`), our results establish clear, data-dependent accuracy–compute trade-offs and highlight training-set label-noise estimation as the key missing signal for future meta-selectors.

---

## 1. Introduction

Tabular data remain ubiquitous across healthcare, finance, software defect prediction, cybersecurity, and industrial manufacturing. Over the past several years, large-scale empirical benchmarks have established that tree-based ensembles—especially Gradient-Boosted Decision Trees (GBDTs) such as XGBoost and CatBoost—routinely outperform standard neural networks on typical tabular datasets [1–7]. However, most prior benchmarks evaluate each dataset at a single fixed sample size `N`, confounding training sample size with dataset domain, and rarely separate **measurement noise in features** from **label corruption in targets** under small-data regimes.

In real-world low-resource settings, practitioners face two practical challenges:
1. **Regime Uncertainty:** When `n` is small (`100–500` rows), dimensionality `p/n` is high, or training labels/features are noisy, *"always use XGBoost or CatBoost"* is not universally optimal, and running 25-trial hyperparameter optimization (HPO) across five model families via $K$-fold cross-validation (`Inner-CV Selection`) multiplies CPU cost while relying on small, noisy validation folds.
2. **Low-Compute & Contamination Constraints:** Although tabular foundation models such as TabPFN [10] and TabICL [12] excel on clean small datasets, they require large pre-trained transformer weights and raise benchmark-contamination concerns highlighted by the COSEAL Research Network [18]. Classical, interpretable CPU models remain essential in resource-constrained environments.

To address these gaps, we investigate four research questions:
- **RQ1 (Sample Size):** How do generalization rankings across Regularized Linear, Random Forest, XGBoost, CatBoost, and MLP shift as training size shrinks (`n = 100 → 1,000`) within the same datasets?
- **RQ2 (Dimensionality & Interactions):** How do feature-to-sample ratio (`p/n`) and target interaction structure (additive, pairwise multiplicative, axis-aligned thresholds) shift model crossovers?
- **RQ3 (Feature vs. Label Noise):** How differently do `0%–20%` label flipping and feature cell corruption degrade each model family at small sample sizes?
- **RQ4 (Data-Dependent Model Selection):** Can a lightweight, interpretable selection rule (and a compact meta-predictor) built strictly from cheap training-set meta-features match or outperform single-family defaults and conventional Inner-CV selection under Leave-One-Dataset-Out (LODO) evaluation and strict CPU budgets?

Our **four contributions** are:
1. **Controlled Mechanistic Crossovers (Phase 1):** Synthetic stress experiments isolating `n`, `p/n`, interaction complexity, and feature vs. label noise against locked clean test sets (`n_test = 1,000`).
2. **Within-Dataset 20-Dataset OpenML Benchmark (Phase 2):** `2,400` leakage-free nested-CV evaluations (`20` mixed numerical/categorical OpenML datasets × `8` conditions × `3` seeds × `5` models) with equal 25-trial HPO budgets, tracking ROC-AUC, Balanced Accuracy, F1, Log-Loss, CPU time, and model size.
3. **Dual LODO Meta-Selection Evaluation (Phase 3):** Head-to-head LODO comparison of an interpretable depth-3 **If-Else Decision Rule** and a **Smart Meta-Predictor** (`RandomForestRegressor`) against all five single-family baselines and conventional Inner-CV selection.
4. **Statistical Rigor & Honest Boundary Analysis:** Multi-dataset Friedman, Nemenyi Critical Difference (CD), and Holm-Bonferroni corrected Wilcoxon tests [19], explicitly separating statistically significant regime shifts and `2.56×` CPU speedups from remaining gaps against `Always CatBoost`.

---

## 2. Related Work

### 2.1 Tree Ensembles vs. Tabular Deep Learning
Shwartz-Ziv and Armon [2] showed that XGBoost consistently outperformed early tabular deep learning architectures (TabNet, NODE, DNF-Net) while requiring less tuning and compute. Gorishniy et al. [3] introduced stronger baselines (ResNet-like, FT-Transformer) that narrowed the gap after tuning. Grinsztajn et al. [1] identified three structural inductive biases explaining why trees outperform neural networks on typical tabular data: robustness to uninformative features, ability to fit irregular/non-smooth functions, and lack of rotation invariance. Subsequent large-scale studies—TabZilla [4] (`19` algorithms across `176` datasets), Uddin and Lu [5] (`200` datasets), TALENT [6] (`300+` datasets), and Zabërgja et al. [7]—confirmed the broad superiority of tree ensembles. More recently, Holzmüller et al. [8] introduced **RealMLP** with meta-tuned defaults across `118` datasets, and Gorishniy et al. [9] proposed **TabM**, demonstrating that parameter-efficient MLP ensembling rivals heavier tabular transformers.

### 2.2 Tabular Foundation Models and Living Benchmarks
Hollmann et al. [10] introduced **TabPFN**, a transformer pre-trained on millions of synthetic datasets that performs in-context learning on small tables ($N \le 10{,}000$) without per-dataset gradient training. Living benchmarks such as **TabArena** [11] confirm that tabular foundation models excel on small clean datasets while GBDTs lead on larger tuning budgets and tables, and scalable variants such as **TabICL** [12] and **APT** [13] extend in-context learning to larger and adversarially shifted tasks. Unlike these transformer foundation approaches, our study targets zero-pretraining, low-memory classical CPU pipelines free of benchmark-contamination risks [18].

### 2.3 Noise Robustness and Automated Algorithm Selection
Eisenbürger et al. [14] proposed gradient-based label-noise detection for GBDTs, while Morampudi et al. [15] compared XGBoost, LightGBM, and CatBoost under symmetric, asymmetric, and instance-dependent label noise (observing lower degradation for CatBoost than LightGBM at `40%` noise). Recent work has also examined TabPFN attention immunity under target corruption [16]. However, prior noise studies rarely compare **Regularized Linear, Random Forest, XGBoost, CatBoost, and MLP** jointly across **both feature corruption and label flipping** under small `n`. In algorithm selection, McElfresh et al. [4] correlated `PyMFE` meta-features with GBDT vs. NN rankings, and AutoIRAD [17] converted tables into images for VGG CNNs. Following COSEAL guidelines [18] and Demšar [19], we instead evaluate ultra-fast, interpretable training-set meta-features under strict 20-fold LODO validation.

---

## 3. Methodology

### 3.1 Phase 1: Controlled Synthetic Stress Tests (`H1–H4`)
All synthetic experiments lock away a clean holdout test set (`n_test = 1,000`) and repeat training subsampling over 3 random seeds (`0, 1, 2`) on single-threaded CPU:
- **Experiment 1 (Sample Size & Noise):** `make_classification` (`n_samples=3000`, `p=20`, `8` informative, `4` redundant, `2` clusters/class). Exp 1A varies `n_train ∈ {100, 250, 500, 1000}` (`0%` noise). Exp 1B fixes `n_train = 500` and injects `0%, 10%, 20%` **label noise** (random label flips in `y_train`) or **feature noise** (corrupting `0%, 10%, 20%` of `X_train` cells with $\mathcal{N}(0, (2\sigma_j)^2)$ where $\sigma_j$ is computed strictly on `X_train`).
- **Experiment 2 (Dimensionality & Interactions, `n_train = 250`):** Exp 2A fixes `8` informative features and appends independent $\mathcal{N}(0, 1)$ noise columns to reach `p ∈ {10, 25, 50, 100, 200}` (`p/n ∈ [0.04, 0.80]`). Exp 2B fixes `p = 10` (`X ~ N(0, I)`, noise $\varepsilon \sim \mathcal{N}(0, 0.5^2)$, median-binarized) across three target functions: **Linear Additive** ($1.5 x_0 - 1.2 x_1 + 1.0 x_2 - 0.8 x_3 + \varepsilon$), **Pairwise Interactions** ($1.8 x_0 x_1 - 1.5 x_2 x_3 + 1.2 x_4 x_5 + \varepsilon$), and **Threshold Rules** ($2.0 \mathbb{1}(x_0 > 0 \land x_1 > 0) - 2.0 \mathbb{1}(x_2 < 0 \land x_3 > 0) + 1.5 \mathbb{1}(x_4 > 0.5) + \varepsilon$).

### 3.2 Phase 2: 20-Dataset OpenML Benchmark & Fair Nested-CV Tuning
We curated and locally cached **20 diverse OpenML binary classification datasets** (`N` from `1,372` [`banknote-auth`] to `48,842` [`adult`]; `p` from `4` to `57`; minority rate `6.12%` [`sick`] to `50.00%`; missingness `0.00%` to `5.54%`), spanning 5 mixed numerical/categorical, 3 pure categorical, and 12 pure numerical datasets.

For each dataset, a clean holdout test set (`n_test = min(1000, N - 1050)`) is locked away once (`DATA_SEED = 42`). Across 3 seeds (`0, 1, 2`), we evaluate 8 conditions: `n_train ∈ {100, 250, 500, 1000}` (`0%` noise) plus `label_noise` and `feature_noise` at `{10%, 20%}` (`n_train = 500`). Categorical feature noise replaces corrupted entries with another observed category from the same training column.

All preprocessing (`SimpleImputer`, `OneHotEncoder(max_categories=30)`, and `StandardScaler` for Linear/MLP) is encapsulated in `ColumnTransformer` inside `scikit-learn` `Pipeline`. Every model receives an **equal 25-trial `RandomizedSearchCV` budget** (3-fold inner `StratifiedKFold`, `scoring="roc_auc"`), followed by a single-threaded refit to record exact `fit_time_ms`, `infer_time_ms_per_1k`, and `model_size_kb` alongside `roc_auc`, `balanced_acc`, `f1`, and `log_loss` on the locked test set (`2,400` total runs, `0` NaNs).

### 3.3 Phase 3: LODO Model Selection & Demšar Statistical Tests
For each of the `480` `(dataset, condition, seed)` instances, we extract **13 cheap meta-features strictly from `(X_tr, y_tr)`** (never exposing `noise_type` or `noise_level`): `n_train`, `p_raw`, `p_num`, `p_cat`, `p_over_n`, `minority_rate`, `missing_pct`, `median_abs_skew`, `linear_cv_auc`, `tree3_cv_auc`, `nonlinearity_gap` (`tree3_cv_auc - linear_cv_auc`), `linear_cv_std`, and `tree3_cv_std`.

Under **20-fold Leave-One-Dataset-Out (LODO) CV**, two selectors are trained on 19 datasets to predict the 5-dimensional zero-centered ROC-AUC advantage vector $a_{i,m} = \text{AUC}_{i,m} - \frac{1}{5}\sum_k \text{AUC}_{i,k}$ and select $\arg\max_m \hat{a}_{i,m}$ on the held-out dataset:
1. **Simple If-Else Rule:** `DecisionTreeRegressor(max_depth=3, min_samples_leaf=20)`
2. **Smart Meta-Predictor:** `RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10)`

We compare both against **Oracle**, **Inner-CV Selection** (paying all 5 models' HPO + fit CPU time), and all five **Always-X** single-family baselines. Statistical significance over the $N = 20$ independent datasets is assessed using the **Friedman test**, **Nemenyi post-hoc Critical Difference (`CD`, $\alpha = 0.05$)**, and paired **Wilcoxon signed-rank tests with Holm-Bonferroni correction** [19].

---

## 4. Results

### 4.1 Phase 1 Synthetic Stress Tests (`H1–H4`)
In **Experiment 1**, tree ensembles (`CatBoost` `0.840`, `Random Forest` `0.830`) outperform `MLP` (`0.811`) and `Linear` (`0.769`) at `n = 100`, whereas `MLP` overtakes all models by `n = 500–1000` (`0.937 → 0.957`) on clean smooth Gaussian clusters. However, at `n = 500` with **`20%` label noise**, `MLP` collapses by `-0.130` (`0.937 → 0.807`, worst of all five families), while **`Random Forest` (`0.870`)** takes `#1` ahead of `CatBoost` (`0.852`), `XGBoost` (`0.842`), and `Linear` (`0.820`, smallest drop `-0.028`). Under `20%` feature noise, `XGBoost` and `CatBoost` tie for `#1` (`0.902`).

In **Experiment 2 (`n_train = 250`)**, `MLP` leads at `p = 10` (`0.921`), drops sharply at `p = 25` (`0.805`), and collapses to `0.595` at `p = 200`, where **`XGBoost` (`0.772`)** and **`CatBoost` (`0.770`)** remain resilient. Across target structures (`p = 10`), **`Linear` (`0.978` in `1.1 ms`)** dominates Linear Additive, **`MLP` (`0.877`)** leads Pairwise Interactions (where `Linear` drops to `0.506`), and **`XGBoost` / `CatBoost` (`0.901`)** tie for `#1` on Threshold Rules (where `MLP` drops to `0.776`).

### 4.2 Phase 2: 20-Dataset Real-World Benchmark (`2,400` Evaluations)

**Table 1: 20-Dataset Mean Clean Holdout Test ROC-AUC Across Sample Sizes (`0%` Noise) and Noise Regimes (`n_train = 500`)**

| Model Family | `n=100` | `n=250` | `n=500` | `n=1000` | `10%` Label | `20%` Label | `10%` Feature | `20%` Feature | Median HPO (ms) | Median Size (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | **0.8383** | **0.8621** | **0.8737** | **0.8869** | 0.8593 | **0.8333** | **0.8689** | 0.8589 | 3,024.7 | 69.5 |
| **Random Forest** | 0.8266 | 0.8580 | 0.8734 | 0.8850 | **0.8594** | 0.8323 | 0.8672 | **0.8594** | 1,513.1 | 689.6 |
| **XGBoost** | 0.8251 | 0.8550 | 0.8707 | 0.8837 | 0.8542 | 0.8239 | 0.8655 | **0.8594** | **290.9** | 117.6 |
| **MLP** | 0.8078 | 0.8412 | 0.8614 | 0.8731 | 0.8357 | 0.8107 | 0.8421 | 0.8296 | 974.8 | 160.2 |
| **Linear (LogReg)** | 0.8232 | 0.8394 | 0.8447 | 0.8482 | 0.8348 | 0.8205 | 0.8317 | 0.8268 | 318.5 | **4.1** |

Every regime exhibits statistically significant differences across the five families (Friedman $p < 0.01$, Nemenyi `CD = 1.3639`):
- At `n = 100` ($\chi^2 = 18.56, p = 9.59 \times 10^{-4}$), ranks are `CatBoost (2.05)`, `RF (2.45)`, `Linear (3.05)`, `XGBoost (3.55)`, `MLP (3.90)`.
- At `n = 1000` ($\chi^2 = 45.28, p = 3.47 \times 10^{-9}$), ranks are `CatBoost (1.90)`, `XGBoost (2.27)`, `RF (2.35)`, `MLP (3.83)`, `Linear (4.65)`.
- Under **`20%` label noise** ($\chi^2 = 15.08, p = 4.54 \times 10^{-3}$), **`Random Forest` takes rank `#1` (`2.40`)** ahead of `CatBoost` (`2.45`), **`Linear` (`2.75`, winning `7/20` datasets)**, `XGBoost` (`3.40`), and `MLP` (`4.00`).
- Under **`20%` feature noise** ($\chi^2 = 33.80, p = 8.19 \times 10^{-7}$), `CatBoost` (`2.20`), `RF` (`2.25`), and `XGBoost` (`2.30`, winning `8/20` datasets) cluster tightly at the top.

![Phase 3 Crossovers and Noise](../experiments/results/phase3_fig1_crossovers_and_noise.png)

### 4.3 Phase 3: LODO Model Selection & Demšar Validation (`480` Instances)

**Table 2: 20-Fold LODO Model Selection Performance and Compute Efficiency (`480` Problem Instances)**

| Strategy | Mean ROC-AUC | Regret vs. Oracle | Median CPU Time (ms) | Mean CPU Time (ms) | Speedup vs. Inner-CV |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Oracle (Upper Bound)* | *0.86809* | *0.00000* | *1,460.1* | *1,912.5* | *4.80×* |
| **Always CatBoost** | **0.86016** | **0.00793** | 3,214.9 | 3,696.8 | 2.18× |
| **Simple If-Else Rule (LODO)** | **0.85875** | **0.00935** | **2,733.2** | **3,437.5** | **2.56×** |
| **Inner-CV Selection** | 0.85842 | 0.00967 | 7,009.7 | 7,317.6 | 1.00× |
| **Always Random Forest** | 0.85766 | 0.01044 | 1,631.2 | 1,698.1 | 4.30× |
| **Smart Meta-Predictor (LODO)** | 0.85689 | 0.01120 | 2,862.4 | 3,501.8 | 2.45× |
| **Always XGBoost** | 0.85470 | 0.01340 | **309.0** | **310.2** | **22.68×** |
| **Always MLP** | 0.83769 | 0.03041 | 1,067.8 | 1,133.0 | 6.56× |
| **Always Linear (LogReg)** | 0.83365 | 0.03444 | 341.8 | 479.5 | 20.51× |

Across the 8 deployable strategies, the overall Friedman test is highly significant ($\chi^2 = 56.90, p = 6.27 \times 10^{-10}$, Nemenyi `CD = 2.3477`). Pairwise Wilcoxon signed-rank tests with Holm-Bonferroni correction show that **`Simple If-Else Rule (LODO)`** significantly outperforms `Always XGBoost` ($p_{\text{holm}} = 0.0035$, `18/20` wins), `Always MLP` ($p_{\text{holm}} = 0.00022$, `17/20` wins), and `Always Linear` ($p_{\text{holm}} = 0.0377$, `15/20` wins), while matching `Inner-CV Selection` (`0.85875` vs. `0.85842`, `14/20` wins, $p_{\text{holm}} = 0.861$) at **`2.56×` faster median CPU time** (`2,733.2 ms` vs. `7,009.7 ms`). However, it does not beat `Always CatBoost` on overall mean ROC-AUC (`0.85875` vs. `0.86016`, $p_{\text{holm}} = 0.0831$), though it reduces median CPU time by `~15%`.

The extracted practitioner depth-3 rule (`experiments/results/phase3_decision_rules.txt`) recommends **Random Forest** when `p_raw <= 15.5`, `p_num <= 12.0`, and `nonlinearity_gap > -0.016` (`n=51`, `+0.0229` advantage), and **CatBoost** across the remaining five leaves (`+0.0044` to `+0.0455` advantage).

![Phase 3 CD Rank and Pareto Frontier](../experiments/results/phase3_fig2_cd_and_pareto.png)

---

## 5. Discussion and Limitations

Our findings confirm that **no single model family dominates every tabular regime** (`Oracle` achieves `0.86809` vs. `0.86016` for `Always CatBoost`, with `Random Forest`, `XGBoost`, `Linear`, and `MLP` winning `118`, `76`, `64`, and `46` of `480` instances respectively). Specifically:
1. **Why Label Noise Hurts Boosting & MLPs More Than Bagging & Linear:** Under `20%` label noise, sequential gradient boosting and overparameterized MLPs chase corrupted targets, whereas Random Forest averages independent trees and L2-regularized Logistic Regression constrains decision-boundary variance.
2. **Compute-Saving Value of the If-Else Rule:** When `Inner-CV Selection` is used to choose among five tuned models, it costs `7,009.7 ms` median CPU time per task. Our depth-3 **If-Else Rule** achieves slightly higher mean ROC-AUC (`0.85875` vs. `0.85842`) while cutting median CPU time by `61%` (`2.56×` speedup).
3. **Honest Limitation Against `Always CatBoost`:** Because CatBoost's symmetric trees already act as strong built-in regularization and our 13 clean training-set meta-features cannot directly detect hidden label-flipping rates, LODO meta-selectors default heavily to CatBoost and do not beat `Always CatBoost` on overall mean ROC-AUC. Incorporating fast training-set **label-noise estimators** (e.g., out-of-fold confident-learning scores or k-NN label disagreement) is a clear next step.
4. **Scope Boundaries:** Our benchmark evaluates binary classification over 20 OpenML datasets across 3 random seeds on CPU; regression tasks, multi-class problems, and 2025 tabular foundation models (TabPFN/TabICL) are left for future comparative extensions.

---

## 6. Conclusion

We presented a controlled, leakage-free investigation of tabular generalization across shrinking sample sizes, rising dimensionality, interaction complexity, and feature vs. label noise. Across synthetic stress suites and 20 OpenML datasets, we demonstrated statistically significant regime crossovers—most notably Random Forest and Regularized Linear overtaking XGBoost and MLP under `20%` label noise—and validated a lightweight LODO If-Else selection rule that matches full Inner-CV selection accuracy at `2.56×` lower CPU cost.

---

## References

1. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS*. https://arxiv.org/abs/2207.08815
2. Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81, 84–90. https://arxiv.org/abs/2106.03253
3. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *NeurIPS*. https://arxiv.org/abs/2106.11959
4. McElfresh, D., et al. (2023). When do neural nets outperform boosted trees on tabular data? *NeurIPS (TabZilla)*. https://arxiv.org/abs/2305.02997
5. Uddin, S., & Lu, H. (2024). Confirming the statistically significant superiority of tree-based machine learning algorithms over their counterparts for tabular data. *PLOS ONE*, 19(4), e0301541. https://doi.org/10.1371/journal.pone.0301541
6. Ye, H.-J., et al. (2024). A closer look at deep learning methods on tabular datasets (TALENT). https://arxiv.org/abs/2407.00956
7. Zabërgja, G., et al. (2024/2025). Tabular data: Is deep learning all you need? https://arxiv.org/abs/2402.03970
8. Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by default: Strong pre-tuned MLPs and boosted trees on tabular data (RealMLP). *NeurIPS*. https://arxiv.org/abs/2407.04491
9. Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). TabM: Advancing tabular deep learning with parameter-efficient ensembling. *ICLR*. https://arxiv.org/abs/2410.24210
10. Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model (TabPFN). *Nature*. https://arxiv.org/abs/2207.01848
11. Erickson, N., et al. (2025). TabArena: A living benchmark for machine learning on tabular data. *NeurIPS*. https://arxiv.org/abs/2506.16791
12. Qu, J., et al. (2025). TabICL: A tabular foundation model for in-context learning on large data. *ICML*. https://arxiv.org/abs/2502.05564
13. Wu, Y., et al. (2025). Zero-shot meta-learning for tabular prediction tasks with adversarially pre-trained transformer (APT). *ICML*. https://arxiv.org/abs/2502.04573
14. Eisenbürger, L., et al. (2024). Training gradient boosted decision trees on tabular data containing label noise for classification tasks. https://arxiv.org/abs/2409.08647
15. Morampudi, A., Padi, P., Kakitapelli, P. K. D., & Surapani, R. K. Noise-dependent robustness of XGBoost, LightGBM, and CatBoost. *Algorithms (MDPI)*. https://doi.org/10.3390/a19090730
16. Noise immunity in in-context tabular learning: An empirical robustness analysis of TabPFN's attention mechanisms (2026). https://arxiv.org/abs/2604.04868
17. Dagan, I., Vainshtein, R., Katz, G., & Rokach, L. (2024). Automated algorithm selection using meta-learning and pre-trained deep convolution neural networks (AutoIRAD). *Information Fusion*, 105, 102210. https://www.sciencedirect.com/science/article/abs/pii/S1566253523005262
18. COSEAL Research Network (2025). Best practices for empirical meta-algorithmic research: Guidelines from the COSEAL Research Network. https://arxiv.org/abs/2512.16491
19. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30. https://jmlr.org/papers/v7/demsar06a.html
