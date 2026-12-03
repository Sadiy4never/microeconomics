# Predicting and Pricing Subscriber Churn for Uzbekistan's Converged Telecom–Fintech Operators

**A transfer-learning and tuned-ensemble approach in R — Econometrics & ML/DL, Problem Set 2**

*Salimov Diyorbek · Group 114-25 · Faculty of Economics and Management in ICT, Tashkent University of Information Technologies (TUIT)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME/blob/main/Uzbekistan_Econometrics_ML_PS2.ipynb)

> Replace `YOUR_GITHUB_USERNAME/YOUR_REPO_NAME` in the badge link above with your own repository path after you push.

---

## 1. What this project does

This project takes an open-source **binary-classification business model** from GitHub (IBM's telecom churn predictor), replicates its untuned baseline in R, and **transfers** the pipeline to Uzbekistan's telecom/fintech environment:

- monetary values converted to **UZS** at the CBU rate and calibrated to Uzbek tariff levels;
- simulated regional strata (**Tashkent City, Samarkand, Fergana Valley**) with regional tariff multipliers;
- billing channels relabelled to **Click/Payme wallets, Uzcard/Humo autodebit and cash at dealer offices**;
- customer lifetime value discounted at the **CBU policy rate (14%) plus a risk premium**, with **CPI indexation (6.5%)**.

It then compares five models and proves optimality with the **One-Standard-Error rule** and **expected-payoff threshold optimisation in UZS**. It tests discrimination formally (**DeLong**, McNemar) and interprets the results with **Average Marginal Effects** (`marginaleffects::avg_slopes`), permutation importance and partial dependence.

| Model | Description |
|---|---|
| **M0** Untuned GitHub baseline | Faithful R replication of IBM's Spark MLlib `RandomForestClassifier` defaults (20 trees, depth 5, ⌈√18⌉ features per split) on the repo's 18 label-encoded features |
| **M1a / M1b** Econometric baseline | `glm(binomial(link = "logit"))` and LASSO logit (`glmnet`, λ by 5-fold CV + 1-SE rule) |
| **M2** Single-tree benchmark | Cost-complexity-pruned CART (`rpart`, `cp` by 5-fold CV + 1-SE rule) |
| **M3** Transferred and tuned ensemble | Gradient-boosted trees (`xgboost`): tree-ensemble family and covariate pipeline transferred; `tree_depth`, `learn_rate`, `mtry`, `min_n` re-tuned with `tune_grid()` on 80 candidate vectors × 5 folds |

## 2. Upstream benchmark repository (citation)

| Item | Detail |
|---|---|
| Repository | <https://github.com/IBM/telco-customer-churn-on-icp4d> |
| Author / organisation | IBM (IBM Developer Code Patterns) |
| Licence | Apache License 2.0 |
| Raw data URL (read directly by the code) | <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv> |
| Original objective | Predict customer churn (`Churn = Yes/No`) to target retention, deployed through Watson Machine Learning on Cloud Pak for Data |
| Baseline architecture | Notebook `notebooks/Telco-customer-churn-ICP4D.ipynb`: drop `customerID`; mean-impute `TotalCharges`; `StringIndexer` on 15 categoricals + `SeniorCitizen`, `TotalCharges`, `MonthlyCharges` (18 features, **`tenure` not used**); Spark MLlib `RandomForestClassifier()` with **default hyperparameters**; `randomSplit([0.8, 0.2], 24)`; AUC computed from hard 0/1 predictions |

The dataset is **not** redistributed in this repository. It is downloaded at run time from IBM's repository. Use is subject to IBM's Apache-2.0 licence.

## 3. Repository structure

```
.
├── README.md                              <- this file
├── uzbekistan_transfer_analysis.Rmd       <- master R Markdown report (Knit -> HTML / PDF)
├── uzbekistan_transfer_analysis.R         <- standalone R script (same code, generated with knitr::purl)
├── uzbekistan_transfer_analysis.html      <- knitted report from the reference run
├── Uzbekistan_Econometrics_ML_PS2.ipynb   <- Google Colab / Jupyter notebook, R kernel ("ir")
├── figures/                               <- 300-dpi ggplot2 figures (re-created on every run)
│   ├── fig1_cv_tuning_curve.png           <- CV log-loss profiles, theta*, 1-SE bound
│   ├── fig2_roc_pr_curves.png             <- ROC + Precision-Recall curves, all models
│   ├── fig3_interpretability_pdp.png      <- permutation importance (vip) + PDPs (pdp), top-3 drivers
│   ├── fig4_economic_payoff.png           <- expected net payoff (mln UZS) vs threshold tau
│   └── figS1_calibration.png              <- reliability diagram (supplementary)
├── outputs/                               <- CSV tables (re-created on every run)
│   ├── table_test_metrics.csv             <- ROC-AUC, PR-AUC, log-loss, Brier, F1, MCC
│   ├── table_cv_optimality_1se.csv        <- 1-SE rule summary per model
│   ├── table_xgb_full_cv_grid.csv         <- full XGBoost CV grid
│   ├── table_delong_tests.csv             <- DeLong paired ROC tests
│   ├── table_economic_payoff.csv          <- payoff at tau*, at 0.5, and under the individual Bayes rule
│   ├── table_permutation_importance.csv
│   ├── table_ame_logit.csv                <- marginaleffects::avg_slopes on the base glm
│   └── table_ame_logit_vs_xgb.csv         <- logit AME vs ensemble finite-difference effects
└── .gitignore
```

All three code files (`.Rmd`, `.R`, `.ipynb`) contain **identical code**. The `.Rmd` is the master copy; the other two are generated from it, so the outputs cannot drift apart.

## 4. How to run

### Option A — Google Colab (R kernel)

1. Push this repository to GitHub (public).
2. Edit the badge link at the top of this README so it points to your repository, then click **Open in Colab**. Alternatively, open `https://colab.research.google.com/github/<user>/<repo>/blob/main/Uzbekistan_Econometrics_ML_PS2.ipynb`.
3. The notebook metadata declares the **R kernel (`ir`)**, so Colab starts an R runtime. If it shows Python instead, use **Runtime → Change runtime type → R**.
4. **Runtime → Run all.** The first cell installs any missing packages from Posit Package Manager **binaries** (about 3–6 minutes on a fresh runtime). The analysis itself takes about 3–5 minutes.
5. Figures appear inline and are saved to `figures/`; tables are saved to `outputs/` (Colab file browser, left sidebar).
6. **For submission:** *File → Save a copy in Drive*, then *Share → General access: Anyone with the link → Viewer/Commenter*. Send that link with the report to `bgchoy@tuit.uz` and upload it to the LMS.

### Option B — RStudio (R ≥ 4.1)

```r
# 1. Clone the repo and open the folder as an RStudio project (or setwd() into it)
# 2. Knit the report (HTML is the default output format):
rmarkdown::render("uzbekistan_transfer_analysis.Rmd")
#    For PDF output a LaTeX installation is required:  tinytex::install_tinytex()
rmarkdown::render("uzbekistan_transfer_analysis.Rmd", output_format = "pdf_document")
# 3. Or run the standalone script:
source("uzbekistan_transfer_analysis.R")
```

From a terminal: `Rscript uzbekistan_transfer_analysis.R`.

Required packages (installed automatically if missing): `tidyverse`, `tidymodels`, `caret`, `glmnet`, `rpart`, `ranger`, `xgboost`, `pROC`, `marginaleffects`, `ggplot2`, `vip`, `pdp`. To knit, `rmarkdown` and `knitr` are also needed; RStudio ships with them.

**Offline fallback:** if the GitHub download fails, the code looks for `data/Telco-Customer-Churn.csv`.

## 5. Reproducibility and engineering guarantees

- `set.seed(2026)` is set globally and again before every stochastic step: regional simulation, train/test split, CV folds, every `tune_grid()` / `fit_resamples()`, the final XGBoost fit, permutation importance and the PDP background sample. `ranger` receives `seed = 2026`.
- **Positive class is fixed:** `churn` has levels `c("Yes", "No")`, and `event_level = "first"` is passed explicitly to every `yardstick` metric. `pROC::roc()` receives `levels = c("No", "Yes"), direction = "<"`. The code asserts that yardstick and pROC AUCs agree to 1e-8, so no curve can be inverted.
- **Dummy-variable trap:** redundant `"No internet service"` / `"No phone service"` levels are merged, and every factor has an explicit reference level. `caret::findLinearCombos()` confirms 0 exact linear dependencies in the treatment-coded design (versus 17 under full one-hot coding with an intercept). Train and test factor levels are asserted to be identical.
- **AMEs without wrapper conflicts:** `marginaleffects::avg_slopes()` runs on a clean `stats::glm(..., family = binomial(link = "logit"))` fitted on the calibrated training frame. The code asserts that its predictions equal the tidymodels logit's to 1e-6.
- **Namespace safety:** only `tidyverse` and `tidymodels` are attached. All other packages are called as `pkg::fun()`, which avoids clashes such as `pdp::partial` vs `purrr::partial` or `pROC::roc/auc` vs `yardstick`.
- **No test-set snooping:** hyperparameters are selected by 5-fold CV and τ\* on **out-of-fold** training predictions. The test set is used only for final evaluation.
- **Nothing is hard-coded:** every table, test statistic, AME, figure and every number in the written interpretation is computed at run time.
- **Verified:** the reference run executed the `.R` script, knitted the `.Rmd` and executed the `.ipynb` under an `ir` Jupyter kernel, all without errors, with R 4.3.3, tidymodels 1.5.0, tune 2.1.0, xgboost 3.2.1.1, marginaleffects 1.0.0 and ggplot2 4.0.4. Minor numeric differences can occur with other package versions.

## 6. Headline results (reference run, held-out test set, n = 1,409)

| Model | ROC-AUC | PR-AUC | Log-loss | Brier | F1 @0.5 | MCC @0.5 | τ\* (OOF) | Payoff at τ\* |
|---|---|---|---|---|---|---|---|---|
| M0 GitHub RF (untuned) | 0.831 | 0.642 | 0.435 | 0.140 | 0.522 | 0.421 | 0.500 | 35.2 mln UZS |
| M1a Logit (glm) | 0.831 | 0.652 | 0.435 | 0.138 | 0.597 | 0.479 | 0.155 | 55.9 mln UZS |
| M1b LASSO logit | 0.831 | 0.651 | 0.434 | 0.139 | 0.562 | 0.453 | 0.175 | 55.8 mln UZS |
| M2 Pruned CART | 0.803 | 0.647 | 0.451 | 0.144 | 0.569 | 0.446 | 0.220 | 54.2 mln UZS |
| M3 Tuned XGBoost | **0.832** | 0.645 | **0.432** | 0.139 | 0.553 | 0.438 | 0.205 | 55.2 mln UZS |

Key findings:

- The 1-SE rule selects depth-1 stumps for XGBoost (θ\* = depth 1, η = 0.05, mtry = 8, min_n = 40). This means churn is close to additive on the log-odds scale.
- DeLong tests show no significant AUC difference between M3 and M0 or the logit (p ≈ 0.78). The difference from CART is significant (p < 0.001).
- The economic gain comes mainly from the **decision rule**: moving from 0.5 to the payoff-optimal τ\* adds about 15 mln UZS on the test set, while the tuned models differ by under 2 mln UZS.
- The IBM forest's published hard-label "AUC" (0.676) badly understates its true ranking ability (0.831). Although it omits `tenure`, it recovers it implicitly from TotalCharges ÷ MonthlyCharges (r ≈ 0.999).

See the knitted report for AMEs, threshold effects, recommendations for Uzbek operators and the CBU, and the model limitations.

## 7. Calibration parameters (edit in one place: the `UZ` list in the code)

| Parameter | Value | Source / rationale |
|---|---|---|
| UZS per USD | 11,975 | CBU official rate, Nov 2026 (≈ 11,970–11,990) |
| Telecom price-level ratio | 0.20 | Converts US bundle prices into realistic Uzbek bundle prices (≈ 150k UZS/month typical) |
| Regional tariff multipliers | Tashkent 1.25 / Samarkand 0.95 / Fergana 0.85 | Capital income and tariff premium (assumption) |
| Discount rate | 14% + 4 pp | CBU key rate held at 14% in 2026, plus customer risk premium |
| CPI indexation | 6.5% | National Statistics Committee, Oct 2026 y/y |
| Margin / horizon / retention success | 0.45 / 12 months / 0.30 | Assumptions; sensitivity of τ\* to success rate is reported |
| Contact cost / incentive | 8,000 UZS / 25% of one monthly bill | Assumptions |

**Important caveat:** the source data come from a US fixed-line operator, and the `region` covariate is *simulated*. The project transfers the architecture, pipeline and decision rule, not causal parameter values. Results should be re-estimated on Uzbek operator data before any operational use.
