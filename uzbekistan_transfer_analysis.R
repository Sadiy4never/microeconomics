#' ---
#' title: "Predicting and Pricing Subscriber Churn for Uzbekistan's Converged Telecom–Fintech Operators"
#' subtitle: "Transfer Learning from an IBM GitHub Benchmark, Hyperparameter Optimisation and Economic Inference in R — Econometrics & ML/DL Problem Set 2"
#' author: "Salimov Diyorbek — Group 114-25, Faculty of Economics and Management in ICT, TUIT"
#' date: "`r format(Sys.Date(), '%d %B %Y')`"
#' output:
#'   html_document:
#'     toc: true
#'     toc_float: true
#'     toc_depth: 3
#'     number_sections: true
#'     code_folding: show
#'     theme: flatly
#'   pdf_document:
#'     toc: true
#'     number_sections: true
#'     latex_engine: xelatex
#' ---
#' 
#' # Part A — GitHub Business Model Selection & Uzbekistan Domain Transfer
#' 
#' ## A.1 Benchmark GitHub repository
#' 
#' | Item | Detail |
#' |---|---|
#' | Repository | <https://github.com/IBM/telco-customer-churn-on-icp4d> |
#' | Author / organisation | IBM (IBM Developer Code Patterns) |
#' | Licence | Apache License 2.0 |
#' | Raw data URL used here | <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv> |
#' | Business objective | Predict whether a telecom subscriber will churn (`Churn = Yes/No`) so that the operator can target retention offers |
#' | Data | 7,043 subscribers × 21 columns (demographics, service bundle, contract, billing channel, monthly and total charges) |
#' | Baseline architecture | Notebook `notebooks/Telco-customer-churn-ICP4D.ipynb`: drop `customerID`; coerce `TotalCharges` to numeric and **mean-impute** it; 15 `StringIndexer` label-encoded categoricals + `SeniorCitizen`, `TotalCharges`, `MonthlyCharges` (18 features — **`tenure` is not used**); Spark MLlib `RandomForestClassifier(featuresCol="features")` with **all default hyperparameters** (20 trees, max depth 5, √p features per split); `randomSplit([0.8, 0.2], seed = 24)`; AUC computed from hard 0/1 `prediction` column |
#' 
#' This is a **binary classification** problem about a commercial decision (whom to target with a retention offer). It does not overlap with Assignment 1 (continuous price regression on Kaggle housing data): the target, data source and business question are all different.
#' 
#' ## A.2 Project title and Uzbekistan rationale
#' 
#' **Project title:** *Predicting and Pricing Subscriber Churn for Uzbekistan's Converged Telecom–Fintech Operators: A Transfer-Learning and Tuned-Ensemble Approach in R.*
#' 
#' Uzbekistan's telecom sector is one of the fastest-growing in the CIS. Preliminary 2025 data put the market at about UZS 24.9 trillion, up 18.3% year on year, with internet access and mobile services the two largest revenue streams ([Kun.uz, Apr 2026](https://kun.uz/en/news/2026/04/22/uzbekistan-leads-cis-in-telecom-growth-as-market-nears-uzs-285-trillion)). By 1 January 2026 the country had 33.3 million mobile-internet subscribers ([Statistics Agency](https://stat.uz/en/press-center/news-of-committee/69655-zbekistonda-mobil-internet-abonentlari-soni-10-jilda-4-3-barobarga-oshgan-4)), shared between four network operators (Beeline, Ucell, Mobiuz and Uztelecom/Uzmobile). In a saturated, price-competitive market where blended mobile ARPU is still low by international standards, keeping an existing subscriber is usually much cheaper than acquiring a new one. A churn model that is *priced in soum* and *tells management whom to target* therefore has direct value.
#' 
#' The model is also a fintech problem. Subscriptions are increasingly paid through Click and Payme wallets and through Uzcard/Humo card autodebits, so the billing channel is both a churn signal and a policy lever: moving customers from manual wallet top-ups to autodebit lowers involuntary churn. The macro environment matters for the economics. The Central Bank of Uzbekistan (CBU) held its policy rate at **14%** through 2026 ([CBU, 29 July 2026](https://cbu.uz/upload/iblock/da1/ylribzquz71e5nqrsfnwht0t0cswjmby/Key_rate_decision_rationale_29_07_2026_EN.pdf)), and annual CPI inflation was **6.5%** in October 2026 ([UzDaily](https://www.uzdaily.uz/en/uzbekistans-annual-inflation-reaches-65-in-october/)). Both enter the customer-lifetime-value (CLV) discounting below. The official exchange rate was about **11,970–11,990 UZS/USD** in November 2026 ([Zamin.uz/CBU](https://zamin.uz/en/economy/227007-exchange-rates-for-november-13-announced.html)), and it is a single parameter in the code.
#' 
#' # Part B — Data Ingestion, Pre-processing & Domain Calibration
#' 
#' ## B.0 Environment, packages and reproducibility
#' 
#' The chunk below installs any missing package. On Linux (Google Colab) it uses the Posit Package Manager **binary** repository, so a fresh runtime installs in minutes instead of compiling from source. Only `tidyverse` and `tidymodels` are attached; every other package is called through its namespace (`pROC::roc`, `pdp::partial`, `marginaleffects::avg_slopes`, …). This avoids masking conflicts such as `pdp::partial` vs `purrr::partial`, `pROC::roc/auc` vs `yardstick`, and `caret::precision/recall` vs `yardstick`.
#' 
## ----setup, include=FALSE-----------------------------------------------------
if (isTRUE(getOption("knitr.in.progress"))) {
  knitr::opts_chunk$set(echo = TRUE, message = FALSE, warning = FALSE,
                        fig.width = 11, fig.height = 6.5, dpi = 110, comment = "#>",
                        results = "asis")
}

#' 
## ----packages-----------------------------------------------------------------
required_pkgs <- c("tidyverse", "tidymodels", "caret", "glmnet", "rpart", "ranger",
                   "xgboost", "pROC", "marginaleffects", "ggplot2", "vip", "pdp")

install_if_missing <- function(pkgs) {
  is_missing <- function(p) !requireNamespace(p, quietly = TRUE)
  missing <- pkgs[vapply(pkgs, is_missing, logical(1))]
  if (length(missing) == 0) return(invisible(character(0)))
  message("Installing missing packages: ", paste(missing, collapse = ", "))
  repos <- c(CRAN = "https://cloud.r-project.org")
  # Linux (e.g. Google Colab): use Posit Package Manager pre-compiled binaries
  if (Sys.info()[["sysname"]] == "Linux" && file.exists("/etc/os-release")) {
    os_info <- readLines("/etc/os-release")
    codename <- sub("^VERSION_CODENAME=", "", grep("^VERSION_CODENAME=", os_info, value = TRUE))
    if (length(codename) == 1 && nzchar(codename)) {
      options(HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
                                      paste(getRversion(), R.version$platform,
                                            R.version$arch, R.version$os)))
      repos <- c(CRAN = sprintf("https://packagemanager.posit.co/cran/__linux__/%s/latest", codename))
    }
  }
  try(install.packages(missing, repos = repos), silent = FALSE)
  still <- missing[vapply(missing, is_missing, logical(1))]
  if (length(still) > 0) try(install.packages(still, repos = "https://cloud.r-project.org"), silent = FALSE)
  still <- missing[vapply(missing, is_missing, logical(1))]
  # Fallback for packages missing from the CRAN index (vip was archived on CRAN in Dec 2025):
  # install the released CRAN source from the read-only GitHub mirror of CRAN (github.com/cran)
  gh_fallback <- c(vip = "https://github.com/cran/vip/archive/refs/tags/0.4.6.tar.gz")
  for (p in intersect(still, names(gh_fallback))) {
    deps <- c("foreach", "yardstick", "tibble", "ggplot2")
    deps <- deps[vapply(deps, is_missing, logical(1))]
    if (length(deps) > 0) install.packages(deps, repos = repos)
    try(install.packages(gh_fallback[[p]], repos = NULL, type = "source"), silent = FALSE)
  }
  still <- missing[vapply(missing, is_missing, logical(1))]
  if (length(still) > 0) stop("Could not install: ", paste(still, collapse = ", "))
  invisible(missing)
}
install_if_missing(required_pkgs)

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
})
options(dplyr.summarise.inform = FALSE, pillar.width = 140, width = 140, scipen = 6)

SEED <- 2026
set.seed(SEED)                                  # global seed
N_THREADS <- max(1L, suppressWarnings(parallel::detectCores()), na.rm = TRUE)

dir.create("figures", showWarnings = FALSE)
dir.create("outputs", showWarnings = FALSE)

pkg_versions <- tibble(package = required_pkgs,
                       version = vapply(required_pkgs, function(p) as.character(packageVersion(p)), ""))

#' 
#' Helpers for displaying tables, markdown and figures. They behave correctly whether the code is knitted, run in a Jupyter/Colab R kernel, or run with `Rscript`.
#' 
## ----helpers------------------------------------------------------------------
in_knitr   <- function() isTRUE(getOption("knitr.in.progress"))
in_jupyter <- function() "IRkernel" %in% loadedNamespaces()

show_table <- function(df, caption = NULL, digits = 4) {
  if (in_knitr()) {
    cat("\n\n")
    print(knitr::kable(df, caption = caption, digits = digits, format.args = list(big.mark = ",")))
    cat("\n\n")
  } else {
    if (!is.null(caption)) cat("\n==", caption, "==\n")
    print(as.data.frame(dplyr::mutate(df, dplyr::across(where(is.double), ~ signif(.x, max(digits, 4) + 2)))),
          row.names = FALSE)
  }
  invisible(df)
}

say <- function(...) {
  txt <- paste0(...)
  if (!in_knitr() && in_jupyter() && requireNamespace("IRdisplay", quietly = TRUE)) {
    IRdisplay::display_markdown(txt)
  } else {
    cat(txt, "\n\n")
  }
}

show_verbatim <- function(x) {
  if (in_knitr()) { cat("\n\n```\n"); print(x); cat("```\n\n") } else print(x)
  invisible(x)
}

show_plot <- function(p) if (in_knitr() || in_jupyter() || interactive()) print(p)

fmt_uzs <- function(x, digits = 1) paste0(formatC(x / 1e6, format = "f", digits = digits, big.mark = ","), " mln UZS")
fmt_num <- function(x, digits = 3) formatC(x, format = "f", digits = digits, big.mark = ",")

# Okabe–Ito colour-blind-safe palette, one fixed colour per model across all figures
MODEL_LEVELS <- c("M0: GitHub RF baseline (untuned)", "M1a: Logit (glm)",
                  "M1b: LASSO logit (glmnet)", "M2: Pruned CART (rpart)",
                  "M3: Tuned XGBoost (transferred)")
MODEL_COLS <- setNames(c("#999999", "#0072B2", "#56B4E9", "#E69F00", "#D55E00"), MODEL_LEVELS)
theme_ps2 <- theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"), legend.position = "bottom",
        panel.grid.minor = element_blank(), plot.caption = element_text(colour = "grey40"))

show_table(pkg_versions, "Package versions used in this run")
if (in_jupyter()) options(repr.plot.width = 14, repr.plot.height = 8, repr.plot.res = 110)

#' 
#' ## B.1 Reproducible data ingestion from GitHub
#' 
## ----ingest-------------------------------------------------------------------
DATA_URL <- "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
LOCAL_FALLBACK <- file.path("data", "Telco-Customer-Churn.csv")

read_raw <- function(path) readr::read_csv(path, col_types = readr::cols(.default = readr::col_character()),
                                           show_col_types = FALSE, progress = FALSE)
raw <- tryCatch(read_raw(DATA_URL), error = function(e) {
  message("Remote download failed (", conditionMessage(e), "). Trying local copy: ", LOCAL_FALLBACK)
  read_raw(LOCAL_FALLBACK)
})

expected_cols <- c("customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                   "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                   "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                   "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn")
stopifnot(all(expected_cols %in% names(raw)), nrow(raw) > 7000)

telco <- raw %>%
  mutate(SeniorCitizen  = as.integer(SeniorCitizen),
         tenure         = as.integer(tenure),
         MonthlyCharges = as.numeric(MonthlyCharges),
         TotalCharges   = suppressWarnings(as.numeric(TotalCharges)),  # blank strings -> NA
         row_id         = dplyr::row_number())

say(sprintf("Loaded **%s** subscribers and **%d** raw columns from the IBM GitHub repository. Raw churn rate: **%.1f%%**.",
            format(nrow(telco), big.mark = ","), ncol(raw), 100 * mean(telco$Churn == "Yes")))

#' 
#' ## B.2 Missing-value audit and imputation rule
#' 
## ----missing------------------------------------------------------------------
missing_audit <- tibble(variable = names(telco),
                        n_missing = map_int(telco, ~ sum(is.na(.x))),
                        pct_missing = 100 * n_missing / nrow(telco)) %>%
  filter(n_missing > 0)
show_table(missing_audit, "Variables with missing values (raw data)")

na_tc_tenure <- telco$tenure[is.na(telco$TotalCharges)]
stopifnot(all(na_tc_tenure == 0))   # every missing TotalCharges belongs to a brand-new subscriber
say(sprintf("All **%d** missing `TotalCharges` values belong to subscribers with `tenure = 0`, who have not been billed yet. ",
            length(na_tc_tenure)),
    "These are **structural zeros**, not random missingness, so the calibrated pipeline sets them to 0 UZS. ",
    "The IBM baseline (Model 0) mean-imputes them, and we keep that choice to replicate it faithfully. ",
    "`recipes::step_impute_median()` is kept inside every tidymodels recipe as a defensive fallback.")

#' 
#' ## B.3 Uzbekistan domain calibration
#' 
#' The calibration is a documented, parameterised transformation. **Every parameter is defined in one place**, so it can be updated (for example, the exchange rate) without touching the rest of the code.
#' 
## ----calibration-params-------------------------------------------------------
UZ <- list(
  fx_uzs_per_usd   = 11975,   # CBU official rate, Nov 2026 (~11,970-11,990). The 12,800 often quoted is the late-2024 level
  price_level      = 0.20,    # telecom price-level ratio UZ/US: converts US tariffs into Uzbek-realistic tariffs
  region_mult      = c("Tashkent City" = 1.25, "Samarkand" = 0.95, "Fergana Valley" = 0.85),  # income/tariff gradient
  policy_rate      = 0.14,    # CBU key rate (held at 14% through 2026)
  risk_premium     = 0.04,    # customer-level credit/collection risk premium over the policy rate
  inflation        = 0.065,   # CPI y/y, Oct 2026 -> tariff indexation in CLV
  gross_margin     = 0.45,    # operator contribution margin on ARPU
  horizon_months   = 12,      # retained-revenue horizon for CLV
  retention_success = 0.30,   # P(offer prevents churn | true churner targeted)
  contact_cost     = 8000,    # UZS per targeted customer (call-centre/SMS + handling)
  incentive_share  = 0.25     # retention discount = 25% of one month's bill, paid to every targeted customer
)

PAYMENT_MAP <- c("Mailed check"              = "Cash at dealer",
                 "Electronic check"          = "Click-Payme wallet",
                 "Bank transfer (automatic)" = "Uzcard autodebit",
                 "Credit card (automatic)"   = "Humo card autodebit")
REGION_LEVELS <- names(UZ$region_mult)

calib_tbl <- tibble(
  parameter = c("Exchange rate (UZS per USD)", "Telecom price-level ratio (UZ / US)",
                "Regional tariff multipliers", "Annual discount rate (policy rate + premium)",
                "Tariff indexation (CPI)", "Contribution margin", "CLV horizon (months)",
                "Retention success rate", "Contact cost per targeted customer",
                "Incentive (share of one monthly bill)"),
  value = c(format(UZ$fx_uzs_per_usd, big.mark = ","), UZ$price_level,
            paste(names(UZ$region_mult), UZ$region_mult, sep = " = ", collapse = "; "),
            sprintf("%.0f%% + %.0f%% = %.0f%%", 100 * UZ$policy_rate, 100 * UZ$risk_premium,
                    100 * (UZ$policy_rate + UZ$risk_premium)),
            sprintf("%.1f%%", 100 * UZ$inflation), UZ$gross_margin, UZ$horizon_months,
            UZ$retention_success, format(UZ$contact_cost, big.mark = ","), UZ$incentive_share))
show_table(calib_tbl, "Uzbekistan calibration parameters")

#' 
#' **Economic justification of each step.**
#' 
#' 1. **Currency and price level.** US-dollar tariffs are converted at the CBU rate and then multiplied by a telecom price-level ratio of 0.20. Converting at the market rate alone would give a typical bundle of ~780,000 UZS/month, which is unrealistic for Uzbek households. After the price-level adjustment the typical converged bundle (mobile + home internet + TV) is ~150,000 UZS/month, consistent with Uzbek fixed-broadband pricing.
#' 2. **Regional stratification.** The IBM data has no geography. We **simulate** a region covariate (Tashkent City, Samarkand, Fergana Valley) whose probabilities depend on observed internet technology: fibre is concentrated in the capital, and non-internet (voice-only) users are more common in the Fergana Valley. Regional tariff multipliers reflect the capital's income premium. *This is a calibration device, not observed data, and Part F treats it as such.*
#' 3. **Interest and inflation premia.** Future margins are discounted at the CBU policy rate plus a 4 pp customer-risk premium, and tariffs are indexed to 6.5% CPI inflation. Both enter the CLV annuity factor.
#' 4. **Billing channels.** The four US payment methods are relabelled to their Uzbek equivalents: manual electronic payment → Click/Payme wallet; automatic bank transfer → Uzcard autodebit; automatic credit card → Humo card autodebit; mailed cheque → cash at a dealer office.
#' 5. **Dummy-variable trap / perfect multicollinearity.** The levels `"No internet service"` (six add-on variables) and `"No phone service"` (`MultipleLines`) are exact duplicates of `InternetService == "No"` and `PhoneService == "No"`. Left as separate levels, they create perfectly collinear dummies and aliased (`NA`) logit coefficients. They are recoded to `"No"`. Every factor then gets an **explicit reference level** (first level), which treatment coding omits.
#' 
## ----calibration--------------------------------------------------------------
set.seed(SEED)   # stochastic step: simulated regional assignment
region_probs <- tribble(
  ~InternetService, ~p_tashkent, ~p_samarkand,
  "Fiber optic",    0.55,        0.22,
  "DSL",            0.35,        0.33,
  "No",             0.20,        0.35)
u_region <- runif(nrow(telco))

yes_no <- function(x) factor(if_else(x == "Yes", "Yes", "No"), levels = c("No", "Yes"))

uz_data <- telco %>%
  mutate(u_region = u_region) %>%
  left_join(region_probs, by = "InternetService") %>%
  mutate(region = case_when(u_region < p_tashkent ~ "Tashkent City",
                            u_region < p_tashkent + p_samarkand ~ "Samarkand",
                            TRUE ~ "Fergana Valley"),
         region_mult = unname(UZ$region_mult[region]),
         uzs_factor  = UZ$fx_uzs_per_usd * UZ$price_level * region_mult) %>%
  transmute(
    row_id, customer_id = customerID,
    churn              = factor(Churn, levels = c("Yes", "No")),        # positive class FIRST
    gender             = factor(gender, levels = c("Female", "Male")),
    senior_citizen     = factor(if_else(SeniorCitizen == 1L, "Yes", "No"), levels = c("No", "Yes")),
    partner            = yes_no(Partner),
    dependents         = yes_no(Dependents),
    tenure_months      = tenure,
    phone_service      = yes_no(PhoneService),
    multiple_lines     = yes_no(MultipleLines),         # "No phone service" -> "No"
    internet_service   = factor(InternetService, levels = c("DSL", "Fiber optic", "No")),
    online_security    = yes_no(OnlineSecurity),        # "No internet service" -> "No"
    online_backup      = yes_no(OnlineBackup),
    device_protection  = yes_no(DeviceProtection),
    tech_support       = yes_no(TechSupport),
    streaming_tv       = yes_no(StreamingTV),
    streaming_movies   = yes_no(StreamingMovies),
    contract           = factor(Contract, levels = c("Month-to-month", "One year", "Two year")),
    paperless_billing  = yes_no(PaperlessBilling),
    payment_channel    = factor(unname(PAYMENT_MAP[PaymentMethod]), levels = unname(PAYMENT_MAP)),
    region             = factor(region, levels = REGION_LEVELS),
    monthly_charge_uzs = MonthlyCharges * uzs_factor,
    total_charges_uzs  = if_else(is.na(TotalCharges) & tenure == 0L, 0, TotalCharges) * uzs_factor,
    monthly_charge_100k = monthly_charge_uzs / 1e5)

stopifnot(!anyNA(uz_data), nrow(uz_data) == nrow(telco))

reference_levels <- uz_data %>% select(where(is.factor), -churn) %>%
  map_chr(~ levels(.x)[1]) %>% enframe("factor", "reference_level (omitted dummy)")
show_table(reference_levels, "Explicit reference categories (treatment coding)")

uz_data %>% group_by(region) %>%
  summarise(subscribers = n(), churn_rate = mean(churn == "Yes"),
            median_bill_uzs = median(monthly_charge_uzs), fibre_share = mean(internet_service == "Fiber optic")) %>%
  show_table("Calibrated regional strata")

#' 
#' ## B.4 Outlier diagnostics
#' 
## ----outliers-----------------------------------------------------------------
tukey_diag <- function(x, v) {
  q <- quantile(x, c(.25, .5, .75)); iqr <- q[3] - q[1]
  lo <- q[1] - 1.5 * iqr; hi <- q[3] + 1.5 * iqr
  tibble(variable = v, min = min(x), q1 = q[1], median = q[2], q3 = q[3], max = max(x),
         lower_fence = lo, upper_fence = hi, n_below = sum(x < lo), n_above = sum(x > hi))
}
outlier_tbl <- map_dfr(c("tenure_months", "monthly_charge_uzs", "total_charges_uzs"),
                       ~ tukey_diag(uz_data[[.x]], .x))
show_table(outlier_tbl, "Tukey (1.5 x IQR) outlier diagnostics", digits = 0)
n_flagged <- sum(outlier_tbl$n_below + outlier_tbl$n_above)
say(sprintf("Tukey fences flag **%d** observations in total. ", n_flagged),
    if (n_flagged == 0) "No winsorisation is needed: monetary variables are bounded by the tariff menu and tenure is bounded at 72 months. Tree models are invariant to monotone outliers in any case."
    else paste0("Only `", paste(outlier_tbl$variable[(outlier_tbl$n_below + outlier_tbl$n_above) > 0], collapse = "`, `"),
                "` is flagged. Its long right tail comes from combining long tenure with the Tashkent tariff multiplier, so these are genuine high-value customers, not data errors. ",
                "Flagged variables are capped at the 1st/99th percentiles of the *training* set only (next chunk), so no information leaks from the test set."))

#' 
#' ## B.5 Train/test split, multicollinearity control and dummy-trap verification
#' 
## ----split--------------------------------------------------------------------
set.seed(SEED)   # stochastic step: stratified 80/20 split (same proportions as the IBM notebook)
split_obj  <- initial_split(uz_data, prop = 0.80, strata = churn)
train_full <- training(split_obj)
test_full  <- testing(split_obj)

cap_outliers <- function(train, test, vars) {
  for (v in vars) {
    lim <- quantile(train[[v]], c(.01, .99))
    train[[v]] <- pmin(pmax(train[[v]], lim[1]), lim[2])
    test[[v]]  <- pmin(pmax(test[[v]],  lim[1]), lim[2])
  }
  list(train = train, test = test)
}
if (n_flagged > 0) {
  capped <- cap_outliers(train_full, test_full, outlier_tbl$variable[(outlier_tbl$n_below + outlier_tbl$n_above) > 0])
  train_full <- capped$train; test_full <- capped$test
}

PREDICTORS <- c("gender", "senior_citizen", "partner", "dependents", "tenure_months", "phone_service",
                "multiple_lines", "internet_service", "online_security", "online_backup",
                "device_protection", "tech_support", "streaming_tv", "streaming_movies", "contract",
                "paperless_billing", "payment_channel", "region", "monthly_charge_100k")
train_model <- train_full %>% select(churn, all_of(PREDICTORS))
test_model  <- test_full  %>% select(churn, all_of(PREDICTORS))

# Factor levels must be identical in train and test (no unseen / dropped levels)
fac_vars <- names(train_model)[map_lgl(train_model, is.factor)]
stopifnot(all(map_lgl(fac_vars, ~ identical(levels(train_model[[.x]]), levels(test_model[[.x]])))))
stopifnot(all(map_lgl(fac_vars, ~ all(table(train_model[[.x]]) > 0))))

tibble(set = c("train", "test"), n = c(nrow(train_model), nrow(test_model)),
       churn_rate = c(mean(train_model$churn == "Yes"), mean(test_model$churn == "Yes"))) %>%
  show_table("Stratified split")

#' 
#' **Variance Inflation Factors.** VIFs are computed on the treatment-coded design matrix of the training set. The candidate set includes total charges.
#' 
## ----vif----------------------------------------------------------------------
vif_manual <- function(X) {
  X <- as.matrix(X)
  map_dfr(seq_len(ncol(X)), function(j) {
    fit <- lm.fit(cbind(1, X[, -j, drop = FALSE]), X[, j])
    r2  <- 1 - sum(fit$residuals^2) / sum((X[, j] - mean(X[, j]))^2)
    tibble(term = colnames(X)[j], vif = 1 / (1 - r2))
  }) %>% arrange(desc(vif))
}
X_with_total <- model.matrix(~ . - churn, data = train_full %>% select(churn, all_of(PREDICTORS), total_charges_uzs))[, -1]
X_final      <- model.matrix(~ . - churn, data = train_model)[, -1]
vif_compare <- full_join(vif_manual(X_with_total) %>% rename(vif_with_total_charges = vif),
                         vif_manual(X_final) %>% rename(vif_final_set = vif), by = "term") %>%
  arrange(desc(vif_with_total_charges))
show_table(head(vif_compare, 10), "Top-10 VIFs: candidate set vs final set", digits = 2)

# Dummy-variable trap check with caret: full one-hot + intercept vs treatment coding
X_trap <- model.matrix(~ ., data = train_model %>% select(-churn),
                       contrasts.arg = lapply(train_model %>% select(where(is.factor), -churn),
                                              contrasts, contrasts = FALSE))
trap_combos <- caret::findLinearCombos(X_trap)
ok_combos   <- caret::findLinearCombos(cbind(`(Intercept)` = 1, X_final))
say(sprintf("**Dummy-trap verification (`caret::findLinearCombos`).** Full one-hot coding with an intercept has **%d** exact linear dependencies (the trap). ",
            length(trap_combos$linearCombos)),
    sprintf("The treatment-coded design with omitted reference categories has **%d**. ", length(ok_combos$linearCombos)),
    sprintf("`total_charges_uzs` (≈ tenure × monthly bill) has VIF = %.1f, so it is excluded from the modelling set. ",
            vif_compare$vif_with_total_charges[vif_compare$term == "total_charges_uzs"]),
    sprintf("The largest remaining VIF is %.1f (`%s`). The monthly bill is largely determined by the service bundle. Predictions are unaffected, but the bill's own logit coefficient and AME are estimated imprecisely (wide confidence interval). Model 1b's LASSO penalty and the ensemble are the formal remedies.",
            max(vif_compare$vif_final_set, na.rm = TRUE),
            vif_compare$term[which.max(vif_compare$vif_final_set)]))

#' 
#' ## B.6 Pre-processing recipes
#' 
## ----recipes------------------------------------------------------------------
rec_linear <- recipe(churn ~ ., data = train_model) %>%
  step_impute_median(all_numeric_predictors()) %>%     # defensive; no NAs remain after calibration
  step_dummy(all_nominal_predictors()) %>%             # treatment coding: reference level omitted
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())             # needed for the glmnet penalty

rec_tree <- recipe(churn ~ ., data = train_model) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors())

rec_cart <- recipe(churn ~ ., data = train_model) %>%  # rpart splits factors natively
  step_impute_median(all_numeric_predictors())

n_design_cols <- ncol(bake(prep(rec_tree), new_data = NULL)) - 1
say(sprintf("After treatment coding the design matrix has **%d** predictors (from %d raw covariates).", n_design_cols, length(PREDICTORS)))

#' 
#' # Part C — Transfer Learning & Hyperparameter Tuning
#' 
#' ## C.0 Transfer map: what is carried over from the IBM baseline and what is re-tuned
#' 
## ----transfer-map-------------------------------------------------------------
grid_xgb <- expand_grid(tree_depth = c(1, 2, 3, 4, 6),
                        learn_rate = c(0.02, 0.05, 0.10, 0.20),
                        mtry       = c(8, 16),
                        min_n      = c(10, 40))
set_txt <- function(x) paste0("{", paste(sort(unique(x)), collapse = ", "), "}")
transfer_map <- tribble(
  ~component,                 ~ibm_github_baseline,                                ~this_project_m3,                                         ~status,
  "Hypothesis class",         "Tree ensemble (Spark RandomForestClassifier)",      "Tree ensemble (gradient-boosted trees, xgboost)",        "Transferred (tree-ensemble family)",
  "Raw covariates",           "18 covariates; tenure omitted",                     "Same 18 covariates + tenure + simulated region",        "Transferred + extended",
  "TotalCharges",             "Mean-imputed, used as feature",                     "Structural zero; excluded from model (VIF)",            "Adapted",
  "Categorical encoding",     "StringIndexer ordinal codes (frequency order)",     "Treatment-coded dummies, explicit reference levels",    "Adapted (prevents spurious ordering)",
  "Monetary units",           "USD",                                               "UZS (FX x price level x regional multiplier)",          "Adapted (domain calibration)",
  "Validation protocol",      "Single 80/20 random split",                         "Stratified 80/20 split + 5-fold stratified CV",         "Transferred + strengthened",
  "Depth prior",              "maxDepth = 5 (default)",                            paste("tree_depth in", set_txt(grid_xgb$tree_depth), "around the prior"), "Re-tuned (CV, 1-SE)",
  "Learning rate",            "n/a (bagging)",                                     paste("learn_rate in", set_txt(grid_xgb$learn_rate), "(300 trees)"),     "Re-tuned (CV, 1-SE)",
  "Features per split",       "sqrt(p) = 5 of 18",                                 paste("mtry in", set_txt(grid_xgb$mtry), "of the dummy-coded columns"), "Re-tuned (CV, 1-SE)",
  "Minimum node size",        "minInstancesPerNode = 1",                           paste("min_n in", set_txt(grid_xgb$min_n)),                              "Re-tuned (CV, 1-SE)",
  "Decision threshold",       "0.5 (implicit)",                                    "tau* maximising expected UZS payoff",                   "Re-optimised (economic)")
show_table(transfer_map, "Parameter-transfer map (IBM GitHub baseline to Uzbekistan model)")

#' 
#' ## C.1 Model 0 — untuned GitHub baseline (faithful replication)
#' 
#' The IBM notebook is replicated in R. TotalCharges is mean-imputed on the full data, as the notebook does; the 15 categoricals are label-encoded in frequency order (Spark `StringIndexer`); the same 18 features are used; and `ranger` is set to Spark MLlib's defaults (`numTrees = 20`, `maxDepth = 5`, `featureSubsetStrategy = "auto"` → ⌈√18⌉ = 5, `minInstancesPerNode = 1`, bootstrap sampling, Gini impurity). The baseline sees the same training rows as every other model.
#' 
## ----model0-------------------------------------------------------------------
base_cats <- c("gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
               "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod")
base_df <- telco %>%
  mutate(TotalCharges = if_else(is.na(TotalCharges), mean(TotalCharges, na.rm = TRUE), TotalCharges),
         Churn = factor(Churn, levels = c("Yes", "No")))
base_train <- base_df %>% filter(row_id %in% train_full$row_id) %>% arrange(match(row_id, train_full$row_id))
base_test  <- base_df %>% filter(row_id %in% test_full$row_id)  %>% arrange(match(row_id, test_full$row_id))
stopifnot(identical(base_test$row_id, test_full$row_id))

string_indexer <- function(train_col, new_col) {           # Spark StringIndexer: most frequent label -> 0
  freq <- table(train_col)
  lv <- names(freq)[order(-as.integer(freq), names(freq))]
  as.numeric(match(new_col, lv) - 1)
}
encode_base <- function(df, ref) {
  out <- df %>% select(Churn, SeniorCitizen, TotalCharges, MonthlyCharges)
  for (v in base_cats) out[[paste0(v, "_IX")]] <- string_indexer(ref[[v]], df[[v]])
  out
}
base_train_enc <- encode_base(base_train, base_train)
base_test_enc  <- encode_base(base_test,  base_train)
stopifnot(ncol(base_train_enc) - 1 == 18, !anyNA(base_test_enc))

fit_m0 <- ranger::ranger(dependent.variable.name = "Churn", data = base_train_enc,
                         num.trees = 20, mtry = ceiling(sqrt(18)), max.depth = 5, min.node.size = 1,
                         replace = TRUE, sample.fraction = 1, splitrule = "gini",
                         probability = TRUE, seed = SEED, num.threads = 1)
p_test_m0 <- predict(fit_m0, data = base_test_enc)$predictions[, "Yes"]

#' 
#' ## C.2 Cross-validation design and metric set
#' 
## ----cv-design----------------------------------------------------------------
set.seed(SEED)   # stochastic step: CV folds
folds <- vfold_cv(train_model, v = 5, strata = churn)
cv_metrics <- metric_set(mn_log_loss, roc_auc)   # log-loss (proper scoring rule) is the selection criterion
ctrl_grid <- control_grid(save_pred = TRUE, verbose = FALSE)

#' 
#' ## C.3 Model 1 — econometric baseline: logit (glm) and LASSO logit (glmnet)
#' 
## ----model1-------------------------------------------------------------------
wf_glm <- workflow() %>% add_recipe(rec_linear) %>%
  add_model(logistic_reg() %>% set_engine("glm") %>% set_mode("classification"))
set.seed(SEED)
res_glm <- fit_resamples(wf_glm, resamples = folds, metrics = cv_metrics,
                         control = control_resamples(save_pred = TRUE))

wf_glmnet <- workflow() %>% add_recipe(rec_linear) %>%
  add_model(logistic_reg(penalty = tune(), mixture = 1) %>% set_engine("glmnet") %>% set_mode("classification"))
grid_glmnet <- tibble(penalty = 10^seq(-4, -0.5, length.out = 30))
set.seed(SEED)
res_glmnet <- tune_grid(wf_glmnet, resamples = folds, grid = grid_glmnet, metrics = cv_metrics, control = ctrl_grid)

#' 
#' ## C.4 Model 2 — cost-complexity-pruned CART
#' 
## ----model2-------------------------------------------------------------------
wf_cart <- workflow() %>% add_recipe(rec_cart) %>%
  add_model(decision_tree(cost_complexity = tune(), tree_depth = 30, min_n = 20) %>%
              set_engine("rpart") %>% set_mode("classification"))
grid_cart <- tibble(cost_complexity = 10^seq(-4, -1, length.out = 25))
set.seed(SEED)
res_cart <- tune_grid(wf_cart, resamples = folds, grid = grid_cart, metrics = cv_metrics, control = ctrl_grid)

#' 
#' ## C.5 Model 3 — transferred and re-tuned gradient-boosted ensemble
#' 
## ----model3-------------------------------------------------------------------
wf_xgb <- workflow() %>% add_recipe(rec_tree) %>%
  add_model(boost_tree(trees = 300, tree_depth = tune(), learn_rate = tune(),
                       mtry = tune(), min_n = tune()) %>%
              set_engine("xgboost", nthread = N_THREADS) %>% set_mode("classification"))
stopifnot(max(grid_xgb$mtry) <= n_design_cols)
set.seed(SEED)
t0 <- Sys.time()
res_xgb <- tune_grid(wf_xgb, resamples = folds, grid = grid_xgb, metrics = cv_metrics, control = ctrl_grid)
say(sprintf("XGBoost grid: **%d** candidate vectors × 5 folds = %d fits, completed in %.1f minutes.",
            nrow(grid_xgb), 5 * nrow(grid_xgb), as.numeric(difftime(Sys.time(), t0, units = "mins"))))

#' 
#' # Part D — Quantitative Metrics & Proof of Optimality
#' 
#' ## D.1 One-Standard-Error rule on the cross-validated loss profiles
#' 
#' For each tuned model we take the configuration with minimum CV log-loss, $\hat\theta_{\min}$, and its standard error across folds. The **1-SE rule** then picks the *most parsimonious* configuration whose loss is no worse than $\text{CV}(\hat\theta_{\min}) + \text{SE}(\hat\theta_{\min})$. Parsimony is the largest λ for the LASSO, the largest `cp` for CART, and the shallowest, slowest-learning, most regularised configuration for XGBoost. Within that band the candidates cannot be statistically distinguished from the optimum, so the simplest one dominates: it has the same expected loss and lower variance and complexity.
#' 
## ----one-se-------------------------------------------------------------------
sel_glmnet <- select_by_one_std_err(res_glmnet, desc(penalty), metric = "mn_log_loss")
sel_cart   <- select_by_one_std_err(res_cart, desc(cost_complexity), metric = "mn_log_loss")
sel_xgb    <- select_by_one_std_err(res_xgb, tree_depth, learn_rate, mtry, desc(min_n), metric = "mn_log_loss")

describe_params <- function(row, params) paste(sprintf("%s = %s", params, signif(unlist(row[params]), 3)), collapse = ", ")
one_se_summary <- function(res, sel, model, params) {
  m <- collect_metrics(res)
  ll <- m %>% filter(.metric == "mn_log_loss")
  best <- ll %>% slice_min(mean, n = 1, with_ties = FALSE)
  ceiling_1se <- best$mean + best$std_err
  chosen <- ll %>% filter(.config == sel$.config)
  auc_chosen <- m %>% filter(.metric == "roc_auc", .config == sel$.config)
  tibble(model = model, n_candidates = nrow(ll),
         theta_min = describe_params(best, params), cv_logloss_min = best$mean, se_at_min = best$std_err,
         one_se_ceiling = ceiling_1se, n_within_1se = sum(ll$mean <= ceiling_1se),
         theta_star = describe_params(chosen, params), cv_logloss_theta_star = chosen$mean,
         cv_auc_theta_star = auc_chosen$mean)
}
glm_cv <- collect_metrics(res_glm)
optimality_tbl <- bind_rows(
  tibble(model = "M1a: Logit (glm)", n_candidates = 1, theta_min = "(no tuning parameter)",
         cv_logloss_min = glm_cv$mean[glm_cv$.metric == "mn_log_loss"],
         se_at_min = glm_cv$std_err[glm_cv$.metric == "mn_log_loss"],
         one_se_ceiling = NA_real_, n_within_1se = NA_integer_, theta_star = "(no tuning parameter)",
         cv_logloss_theta_star = glm_cv$mean[glm_cv$.metric == "mn_log_loss"],
         cv_auc_theta_star = glm_cv$mean[glm_cv$.metric == "roc_auc"]),
  one_se_summary(res_glmnet, sel_glmnet, "M1b: LASSO logit (glmnet)", "penalty"),
  one_se_summary(res_cart, sel_cart, "M2: Pruned CART (rpart)", "cost_complexity"),
  one_se_summary(res_xgb, sel_xgb, "M3: Tuned XGBoost (transferred)", c("tree_depth", "learn_rate", "mtry", "min_n")))
show_table(optimality_tbl, "Cross-validated loss profiles and 1-SE selection (5-fold CV, log-loss)")
readr::write_csv(optimality_tbl, "outputs/table_cv_optimality_1se.csv")
readr::write_csv(collect_metrics(res_xgb), "outputs/table_xgb_full_cv_grid.csv")

#' 
#' ## D.2 Final fits on the full training set and test-set predictions
#' 
## ----final-fits---------------------------------------------------------------
fit_glm    <- fit(wf_glm, data = train_model)
fit_glmnet <- fit(finalize_workflow(wf_glmnet, sel_glmnet), data = train_model)
fit_cart   <- fit(finalize_workflow(wf_cart, sel_cart), data = train_model)
set.seed(SEED)
fit_xgb    <- fit(finalize_workflow(wf_xgb, sel_xgb), data = train_model)

prob_yes <- function(fit, newdata) predict(fit, new_data = newdata, type = "prob")$.pred_Yes
truth_test <- test_model$churn
preds_test <- tibble(
  `M0: GitHub RF baseline (untuned)` = p_test_m0,
  `M1a: Logit (glm)`                 = prob_yes(fit_glm, test_model),
  `M1b: LASSO logit (glmnet)`        = prob_yes(fit_glmnet, test_model),
  `M2: Pruned CART (rpart)`          = prob_yes(fit_cart, test_model),
  `M3: Tuned XGBoost (transferred)`  = prob_yes(fit_xgb, test_model))
stopifnot(all(map_lgl(preds_test, ~ all(.x >= 0 & .x <= 1))))

#' 
#' ## D.3 Out-of-sample metric comparison (held-out test set)
#' 
#' All probability metrics are defined for the **positive class `Yes` (churn)**. It is the *first* factor level, so `event_level = "first"` is passed explicitly to every `yardstick` call. `pROC::roc()` receives `levels = c("No", "Yes")` and `direction = "<"` (controls < cases), so no curve can be inverted. F1 and MCC use the conventional 0.5 cut-off here; the economically optimal threshold is derived in D.5.
#' 
## ----metrics------------------------------------------------------------------
EPS <- 1e-15
eval_model <- function(p, truth, model, thr = 0.5) {
  p <- pmin(pmax(p, EPS), 1 - EPS)
  y <- as.integer(truth == "Yes")
  est <- factor(if_else(p >= thr, "Yes", "No"), levels = c("Yes", "No"))
  roc_obj <- pROC::roc(response = truth, predictor = p, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  ci <- as.numeric(pROC::ci.auc(roc_obj, method = "delong"))
  tibble(model = model,
         roc_auc  = yardstick::roc_auc_vec(truth, p, event_level = "first"),
         auc_95ci = sprintf("[%.3f, %.3f]", ci[1], ci[3]),
         pr_auc   = yardstick::pr_auc_vec(truth, p, event_level = "first"),
         log_loss = yardstick::mn_log_loss_vec(truth, p, event_level = "first"),
         brier    = mean((p - y)^2),
         f1       = yardstick::f_meas_vec(truth, est, event_level = "first"),
         mcc      = yardstick::mcc_vec(truth, est),
         threshold = thr)
}
metrics_tbl <- imap_dfr(preds_test, ~ eval_model(.x, truth_test, .y))
stopifnot(all(abs(metrics_tbl$roc_auc -
                  map_dbl(preds_test, ~ as.numeric(pROC::auc(pROC::roc(truth_test, .x, levels = c("No", "Yes"),
                                                                       direction = "<", quiet = TRUE))))) < 1e-8))
show_table(metrics_tbl, "Held-out test-set performance (n = 1,409; positive class = churn)")
readr::write_csv(metrics_tbl, "outputs/table_test_metrics.csv")

# The IBM notebook computed "AUC" from hard 0/1 predictions. Reproduce that number for transparency
auc_as_published <- yardstick::roc_auc_vec(truth_test, as.numeric(p_test_m0 >= 0.5), event_level = "first")
best_auc_model <- metrics_tbl$model[which.max(metrics_tbl$roc_auc)]
best_ll_model  <- metrics_tbl$model[which.min(metrics_tbl$log_loss)]
say(sprintf("The **IBM baseline** reaches a probabilistic ROC-AUC of %.3f. Its AUC computed the way the original notebook computes it (from hard 0/1 labels) is only **%.3f**, which understates its ranking ability and shows why probability-based metrics are required. ",
            metrics_tbl$roc_auc[1], auc_as_published),
    sprintf("Best test ROC-AUC: **%s** (%.3f). Best (lowest) test log-loss: **%s** (%.4f).",
            best_auc_model, max(metrics_tbl$roc_auc), best_ll_model, min(metrics_tbl$log_loss)))

#' 
#' ## D.4 Formal discrimination tests: DeLong (paired ROC) and McNemar
#' 
## ----delong-------------------------------------------------------------------
roc_list <- map(preds_test, ~ pROC::roc(response = truth_test, predictor = .x, levels = c("No", "Yes"),
                                        direction = "<", quiet = TRUE))
m3 <- "M3: Tuned XGBoost (transferred)"
delong_tbl <- map_dfr(setdiff(names(roc_list), m3), function(other) {
  tt <- pROC::roc.test(roc_list[[m3]], roc_list[[other]], method = "delong", paired = TRUE)
  tibble(comparison = paste(m3, "vs", other),
         auc_m3 = as.numeric(pROC::auc(roc_list[[m3]])), auc_other = as.numeric(pROC::auc(roc_list[[other]])),
         delta_auc = auc_m3 - auc_other, z = unname(tt$statistic), p_value = tt$p.value)
})
show_table(delong_tbl, "DeLong tests for paired ROC curves (H0: equal AUC)")
readr::write_csv(delong_tbl, "outputs/table_delong_tests.csv")

mcnemar_vs <- function(a, b) {
  pa <- if_else(preds_test[[a]] >= 0.5, "Yes", "No") == truth_test
  pb <- if_else(preds_test[[b]] >= 0.5, "Yes", "No") == truth_test
  tab <- table(factor(pa, levels = c(TRUE, FALSE)), factor(pb, levels = c(TRUE, FALSE)))
  tt <- stats::mcnemar.test(tab)
  tibble(comparison = paste(a, "vs", b), only_m3_correct = tab["TRUE", "FALSE"],
         only_other_correct = tab["FALSE", "TRUE"], chi_sq = unname(tt$statistic), p_value = tt$p.value)
}
mcnemar_tbl <- map_dfr(c("M0: GitHub RF baseline (untuned)", "M1a: Logit (glm)"), ~ mcnemar_vs(m3, .x))
show_table(mcnemar_tbl, "McNemar tests on 0.5-threshold classifications")

p_base <- delong_tbl$p_value[str_detect(delong_tbl$comparison, "M0")]
p_logit <- delong_tbl$p_value[str_detect(delong_tbl$comparison, "M1a")]
say(sprintf("**DeLong vs untuned GitHub baseline:** ΔAUC = %+.3f, p = %.4f, so H0 of equal discrimination is %s at the 5%% level. ",
            delong_tbl$delta_auc[str_detect(delong_tbl$comparison, "M0")], p_base,
            if (p_base < 0.05) "**rejected**" else "**not rejected**"),
    sprintf("**DeLong vs econometric logit:** ΔAUC = %+.3f, p = %.4f, so it is %s. ",
            delong_tbl$delta_auc[str_detect(delong_tbl$comparison, "M1a")], p_logit,
            if (p_logit < 0.05) "**rejected**" else "**not rejected**: the well-specified logit is statistically as good a ranker as the tuned ensemble on this sample. That is a substantive finding: the churn signal here is largely captured by additive log-odds structure"))

#' 
#' ## D.5 Economic expected-payoff threshold optimisation (UZS)
#' 
#' For subscriber $i$ with predicted churn probability $\hat p_i$, monthly bill $A_i$ (UZS) and retention success rate $s$, define the 12-month CLV and the targeting cost:
#' 
#' $$\text{CLV}_i = m\,A_i\sum_{t=1}^{12}\left(\frac{1+g_m}{1+r_m}\right)^{t},\qquad c_i = c_0 + \delta A_i .$$
#' 
#' Here $r_m$ is the monthly equivalent of the policy rate plus the risk premium, and $g_m$ is the monthly CPI indexation. Targeting $i$ is worth $\hat p_i\, s\,\text{CLV}_i - c_i$, so the Bayes-optimal rule targets $i$ iff $\hat p_i > \tau_i^{*} = c_i/(s\,\text{CLV}_i)$. Operations need a single cut-off, so we choose a uniform $\tau^{*} \in [0,1]$ that maximises total payoff **on out-of-fold training predictions**, never on the test set, and then evaluate it on the held-out test set.
#' 
## ----payoff-------------------------------------------------------------------
r_m <- (1 + UZ$policy_rate + UZ$risk_premium)^(1 / 12) - 1
g_m <- (1 + UZ$inflation)^(1 / 12) - 1
annuity <- sum(((1 + g_m) / (1 + r_m))^(1:UZ$horizon_months))
clv_of  <- function(bill) UZ$gross_margin * bill * annuity
cost_of <- function(bill) UZ$contact_cost + UZ$incentive_share * bill

total_payoff <- function(p, y, bill, tau) {
  tgt <- p >= tau
  sum(tgt * (y * UZ$retention_success * clv_of(bill) - cost_of(bill)))
}
TAU_GRID <- seq(0, 1, by = 0.005)
payoff_curve <- function(p, y, bill) tibble(tau = TAU_GRID, payoff = map_dbl(TAU_GRID, ~ total_payoff(p, y, bill, .x)))

# Out-of-fold predictions at theta* -> choose tau* without touching the test set
oof_for <- function(res, sel = NULL) {
  pr <- if (is.null(sel)) collect_predictions(res) else collect_predictions(res, parameters = dplyr::select(sel, -.config))
  pr %>% arrange(.row) %>%
    transmute(.row, p = .pred_Yes, y = as.integer(churn == "Yes"),
              bill = train_full$monthly_charge_uzs[.row])
}
oof <- list(`M1a: Logit (glm)`                = oof_for(res_glm),
            `M1b: LASSO logit (glmnet)`       = oof_for(res_glmnet, sel_glmnet),
            `M2: Pruned CART (rpart)`         = oof_for(res_cart, sel_cart),
            `M3: Tuned XGBoost (transferred)` = oof_for(res_xgb, sel_xgb))
tau_star <- map_dbl(oof, function(d) {
  cv_curve <- payoff_curve(d$p, d$y, d$bill)
  cv_curve$tau[which.max(cv_curve$payoff)]
})
tau_star <- c(`M0: GitHub RF baseline (untuned)` = 0.5, tau_star)  # untuned baseline keeps its default cut-off

y_test <- as.integer(truth_test == "Yes")
bill_test <- test_full$monthly_charge_uzs
payoff_test_curves <- imap_dfr(preds_test, ~ payoff_curve(.x, y_test, bill_test) %>% mutate(model = .y))
tau_i_star <- cost_of(bill_test) / (UZ$retention_success * clv_of(bill_test))

payoff_tbl <- imap_dfr(preds_test, function(p, nm) {
  tibble(model = nm, tau_star_oof = tau_star[[nm]],
         payoff_at_tau_star = total_payoff(p, y_test, bill_test, tau_star[[nm]]),
         payoff_at_0.5 = total_payoff(p, y_test, bill_test, 0.5),
         payoff_individual_rule = sum((p > tau_i_star) * (y_test * UZ$retention_success * clv_of(bill_test) - cost_of(bill_test))),
         n_targeted_at_tau_star = sum(p >= tau_star[[nm]]),
         precision_at_tau_star = mean(y_test[p >= tau_star[[nm]]]))
}) %>%
  mutate(payoff_per_100k_subs = payoff_at_tau_star / length(y_test) * 1e5)
benchmarks <- tibble(
  policy = c("No campaign", "Target everyone", "Perfect foresight (target only true churners)"),
  payoff = c(0, total_payoff(rep(1, length(y_test)), y_test, bill_test, 0),
             total_payoff(y_test, y_test, bill_test, 0.5)))
show_table(payoff_tbl, "Expected net retention payoff on the test set (UZS)", digits = 3)
show_table(benchmarks, "Benchmark policies (UZS, test set)", digits = 0)
readr::write_csv(payoff_tbl, "outputs/table_economic_payoff.csv")

# Robustness: how tau* responds to the retention success rate (OOF, tuned XGBoost)
sens_tbl <- map_dfr(c(0.20, 0.30, 0.40), function(s) {
  d <- oof[[m3]]
  pay <- map_dbl(TAU_GRID, function(tau) {
    tgt <- d$p >= tau
    sum(tgt * (d$y * s * clv_of(d$bill) - cost_of(d$bill)))
  })
  tibble(retention_success = s, tau_star = TAU_GRID[which.max(pay)],
         median_closed_form_tau = median(cost_of(d$bill) / (s * clv_of(d$bill))))
})
show_table(sens_tbl, "Sensitivity of tau* to the retention success rate (tuned XGBoost, OOF)")

m3_pay <- payoff_tbl %>% filter(model == m3)
m0_pay <- payoff_tbl %>% filter(model == "M0: GitHub RF baseline (untuned)")
say(sprintf("The CLV annuity factor is %.2f months of margin. The closed-form individual thresholds $\\tau_i^*$ have median **%.3f** (range %.3f–%.3f). ",
            annuity, median(tau_i_star), min(tau_i_star), max(tau_i_star)),
    sprintf("For the tuned XGBoost, the payoff-maximising uniform cut-off chosen on out-of-fold data is **τ\\* = %.3f**. On the test set it yields **%s** across %d targeted subscribers (%.0f%% of whom are true churners), ",
            m3_pay$tau_star_oof, fmt_uzs(m3_pay$payoff_at_tau_star), m3_pay$n_targeted_at_tau_star, 100 * m3_pay$precision_at_tau_star),
    sprintf("compared with %s at the naive 0.5 cut-off and %s for the untuned GitHub baseline. ",
            fmt_uzs(m3_pay$payoff_at_0.5), fmt_uzs(m0_pay$payoff_at_tau_star)),
    sprintf("Scaled to an operator base of 100,000 subscribers, the campaign is worth about **%s** per cycle.",
            fmt_uzs(m3_pay$payoff_per_100k_subs, 0)))

#' 
#' # Part E — Publication-Grade Visualisations (ggplot2, 300 dpi)
#' 
#' ## Figure 1 — CV loss profiles with $\theta^{*}$ and the 1-SE bound
#' 
## ----fig1, fig.height=6.5-----------------------------------------------------
profile_1d <- function(res, sel, param, label, xform = log10) {
  ll <- collect_metrics(res) %>% filter(.metric == "mn_log_loss")
  best <- ll %>% slice_min(mean, n = 1, with_ties = FALSE)
  ll %>% transmute(panel = label, x = xform(.data[[param]]), mean, std_err,
                   series = label, is_star = .config == sel$.config,
                   is_min = .config == best$.config, ceiling_1se = best$mean + best$std_err)
}
ll_xgb <- collect_metrics(res_xgb) %>% filter(.metric == "mn_log_loss")
best_xgb <- ll_xgb %>% slice_min(mean, n = 1, with_ties = FALSE)
xgb_slice <- ll_xgb %>%
  filter(mtry == sel_xgb$mtry, min_n == sel_xgb$min_n) %>%
  transmute(panel = sprintf("M3 XGBoost: max tree depth (mtry = %d, min_n = %d)", sel_xgb$mtry, sel_xgb$min_n),
            x = tree_depth, mean, std_err, series = sprintf("XGBoost, learn_rate = %.2f", learn_rate),
            is_star = .config == sel_xgb$.config, is_min = .config == best_xgb$.config,
            ceiling_1se = best_xgb$mean + best_xgb$std_err)
prof <- bind_rows(profile_1d(res_glmnet, sel_glmnet, "penalty", "M1b LASSO logit: log10(lambda)"),
                  profile_1d(res_cart, sel_cart, "cost_complexity", "M2 CART: log10(cp)"),
                  xgb_slice)
ceil_df <- prof %>% distinct(panel, ceiling_1se)
xgb_series <- sort(unique(xgb_slice$series))
fig1_cols <- c("M1b LASSO logit: log10(lambda)" = "#56B4E9", "M2 CART: log10(cp)" = "#E69F00",
               setNames(grDevices::colorRampPalette(c("#F4B69C", "#7F2704"))(length(xgb_series)), xgb_series))

fig1 <- ggplot(prof, aes(x, mean, colour = series, group = series)) +
  geom_hline(data = ceil_df, aes(yintercept = ceiling_1se), linetype = "dashed", colour = "firebrick") +
  geom_ribbon(aes(ymin = mean - std_err, ymax = mean + std_err, fill = series), alpha = 0.12, colour = NA) +
  geom_line(linewidth = 0.8) + geom_point(size = 1.4) +
  geom_point(data = filter(prof, is_min), shape = 4, size = 4, stroke = 1.3, colour = "black") +
  geom_point(data = filter(prof, is_star), shape = 21, size = 5, stroke = 1.5, colour = "firebrick", fill = NA) +
  facet_wrap(~ panel, scales = "free") +
  scale_colour_manual(values = fig1_cols, aesthetics = c("colour", "fill")) +
  labs(title = "Figure 1. Cross-validated log-loss profiles and the One-Standard-Error rule",
       subtitle = "Lines: 5-fold CV mean log-loss; bands: +/- 1 SE; dashed red line: min + 1 SE ceiling; X = loss minimiser; red circle = selected theta* (most parsimonious within 1 SE)",
       x = "Tuning parameter (see panel title)", y = "CV mean log-loss (cross-entropy, lower = better)",
       colour = NULL, fill = NULL, caption = "Data: IBM Telco churn (GitHub), calibrated to Uzbekistan. Grid sizes: 30 (lambda), 25 (cp), %d (XGBoost). The XGBoost panel is a slice at theta*'s mtry/min_n; the global minimiser may lie outside it (see outputs/table_xgb_full_cv_grid.csv)." |> sprintf(nrow(grid_xgb))) +
  theme_ps2 + theme(plot.subtitle = element_text(size = 9.5))
ggsave("figures/fig1_cv_tuning_curve.png", fig1, width = 14, height = 6.5, dpi = 300, bg = "white")
show_plot(fig1)

#' 
#' ## Figure 2 — ROC and Precision–Recall curves (test set)
#' 
## ----fig2, fig.height=6.5-----------------------------------------------------
auc_lab <- metrics_tbl %>% transmute(model, lab = sprintf("%s  (ROC-AUC %.3f | PR-AUC %.3f)", model, roc_auc, pr_auc))
lab_map <- setNames(auc_lab$lab, auc_lab$model)
roc_df <- imap_dfr(roc_list, ~ tibble(model = .y, x = 1 - .x$specificities, y = .x$sensitivities)) %>%
  arrange(model, x, y) %>% mutate(curve = "ROC curve  (x = false-positive rate, y = true-positive rate)")
pr_df <- imap_dfr(preds_test, ~ yardstick::pr_curve(tibble(truth = truth_test, p = .x), truth, p, event_level = "first") %>%
                    transmute(model = .y, x = recall, y = precision)) %>%
  filter(is.finite(y)) %>% mutate(curve = "Precision-Recall curve  (x = recall, y = precision)")
curves <- bind_rows(roc_df, pr_df) %>%
  mutate(model = factor(lab_map[model], levels = lab_map[MODEL_LEVELS]),
         curve = factor(curve, levels = c(unique(roc_df$curve), unique(pr_df$curve))))
ref_lines <- tibble(curve = c("ROC curve  (x = false-positive rate, y = true-positive rate)",
                              "Precision-Recall curve  (x = recall, y = precision)"),
                    intercept = c(0, mean(truth_test == "Yes")), slope = c(1, 0)) %>%
  mutate(curve = factor(curve, levels = levels(curves$curve)))

fig2 <- ggplot(curves, aes(x, y, colour = model)) +
  geom_abline(data = ref_lines, aes(intercept = intercept, slope = slope), linetype = "dotted", colour = "grey50") +
  geom_path(linewidth = 0.85) +
  facet_wrap(~ curve) + coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_colour_manual(values = setNames(MODEL_COLS, lab_map[MODEL_LEVELS])) +
  guides(colour = guide_legend(ncol = 2)) +
  labs(title = "Figure 2. Out-of-sample discrimination: ROC and Precision-Recall curves",
       subtitle = sprintf("Held-out test set, n = %s; positive class = churn. Dotted lines: random classifier (ROC) and churn prevalence = %.3f (PR).",
                          format(length(truth_test), big.mark = ","), mean(truth_test == "Yes")),
       x = "False-positive rate (ROC)  |  Recall (PR)", y = "True-positive rate (ROC)  |  Precision (PR)", colour = NULL) +
  theme_ps2 + theme(legend.text = element_text(size = 9))
ggsave("figures/fig2_roc_pr_curves.png", fig2, width = 13, height = 7.5, dpi = 300, bg = "white")
show_plot(fig2)

#' 
#' Supplementary calibration check. The payoff rule $\hat p_i > \tau_i^{*}$ is only valid if probabilities are calibrated.
#' 
## ----fig-calibration, fig.height=5--------------------------------------------
calib_df <- imap_dfr(preds_test, ~ tibble(model = .y, p = .x, y = y_test) %>%
                       mutate(bin = ntile(p, 10)) %>% group_by(model, bin) %>%
                       summarise(mean_pred = mean(p), obs_rate = mean(y), n = n(), .groups = "drop"))
fig_calib <- ggplot(calib_df, aes(mean_pred, obs_rate, colour = factor(model, levels = MODEL_LEVELS))) +
  geom_abline(linetype = "dotted", colour = "grey50") + geom_line() + geom_point(aes(size = n)) +
  scale_colour_manual(values = MODEL_COLS) + scale_size_continuous(range = c(1, 3), guide = "none") +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(title = "Supplementary Figure S1. Reliability (calibration) diagram, test set deciles",
       x = "Mean predicted churn probability", y = "Observed churn rate", colour = NULL) + theme_ps2
ggsave("figures/figS1_calibration.png", fig_calib, width = 9, height = 7, dpi = 300, bg = "white")
show_plot(fig_calib)

#' 
#' ## Figure 3 — Permutation importance (vip) and partial dependence (pdp) for the top-3 drivers
#' 
#' Permutation importance is the out-of-sample drop in ROC-AUC on the **test set** when one raw covariate is randomly shuffled (10 repetitions). Partial dependence is computed on a 1,500-subscriber training sample. The logit's partial dependence is overlaid so that the linear-index model can be compared directly with the non-linear ensemble.
#' 
## ----fig3-compute-------------------------------------------------------------
pred_wrapper_xgb <- function(object, newdata) predict(object, new_data = newdata, type = "prob")$.pred_Yes
auc_metric <- function(truth, estimate) yardstick::roc_auc_vec(truth, estimate, event_level = "first")
set.seed(SEED)   # stochastic step: permutations
vi_xgb <- vip::vi_permute(fit_xgb, feature_names = PREDICTORS, train = as.data.frame(test_model),
                          target = "churn", metric = auc_metric, smaller_is_better = FALSE,
                          pred_wrapper = pred_wrapper_xgb, nsim = 10)
vi_tbl <- tibble::as_tibble(vi_xgb) %>% arrange(desc(Importance))
show_table(vi_tbl, "Permutation importance (drop in test ROC-AUC), tuned XGBoost")
readr::write_csv(vi_tbl, "outputs/table_permutation_importance.csv")
top3 <- vi_tbl$Variable[1:3]

# Base-R glm on the calibrated (un-normalised) training frame: used for PDP overlay and AMEs (Part F)
train_glm <- train_model %>% mutate(churn01 = as.integer(churn == "Yes")) %>% select(-churn)
glm_formula <- as.formula(paste("churn01 ~", paste(PREDICTORS, collapse = " + ")))
glm_fit <- stats::glm(glm_formula, family = binomial(link = "logit"), data = train_glm)
# Same likelihood, same predictions as the tidymodels workflow (normalisation does not change the MLE fit)
stopifnot(max(abs(predict(glm_fit, newdata = test_model, type = "response") -
                    preds_test[["M1a: Logit (glm)"]])) < 1e-6)

set.seed(SEED)   # stochastic step: PDP background sample
pdp_bg <- train_model %>% slice_sample(n = 1500) %>% select(-churn) %>% as.data.frame()
pd_xgb <- function(object, newdata) mean(predict(object, new_data = newdata, type = "prob")$.pred_Yes)
pd_glm <- function(object, newdata) mean(predict(object, newdata = newdata, type = "response"))
pdp_one <- function(v) {
  a <- pdp::partial(fit_xgb, pred.var = v, pred.fun = pd_xgb, train = pdp_bg, grid.resolution = 25)
  b <- pdp::partial(glm_fit, pred.var = v, pred.fun = pd_glm, train = pdp_bg, grid.resolution = 25)
  bind_rows(tibble(value = a[[v]], yhat = a$yhat, model = "M3: Tuned XGBoost (transferred)"),
            tibble(value = b[[v]], yhat = b$yhat, model = "M1a: Logit (glm)")) %>% mutate(variable = v)
}
pdp_list <- map(top3, pdp_one) %>% set_names(top3)

#' 
## ----fig3, fig.height=9-------------------------------------------------------
pretty_name <- c(tenure_months = "Tenure (months)", monthly_charge_100k = "Monthly bill (100,000 UZS)",
                 contract = "Contract type", internet_service = "Internet technology",
                 payment_channel = "Billing channel", tech_support = "Tech support add-on",
                 online_security = "Online security add-on", paperless_billing = "Paperless billing",
                 region = "Region", senior_citizen = "Senior citizen", dependents = "Has dependents",
                 partner = "Has partner", multiple_lines = "Multiple lines", streaming_tv = "Streaming TV",
                 streaming_movies = "Streaming movies", online_backup = "Online backup",
                 device_protection = "Device protection", phone_service = "Phone service", gender = "Gender")
lbl <- function(v) ifelse(v %in% names(pretty_name), pretty_name[v], v)

p_vip <- vi_tbl %>% slice_head(n = 12) %>%
  mutate(Variable = fct_reorder(lbl(Variable), Importance), top3 = Variable %in% lbl(top3)) %>%
  ggplot(aes(Importance, Variable, fill = top3)) +
  geom_col(width = 0.7) +
  geom_errorbar(aes(xmin = Importance - StDev, xmax = Importance + StDev), width = 0.25, colour = "grey30") +
  scale_fill_manual(values = c(`TRUE` = "#D55E00", `FALSE` = "grey70"), guide = "none") +
  labs(title = "(a) Permutation importance, tuned XGBoost", x = "Drop in test ROC-AUC when permuted (+/- 1 SD, 10 reps)", y = NULL) +
  theme_ps2

pdp_plot <- function(d, tag) {
  v <- unique(d$variable)
  base <- ggplot(d, aes(value, yhat, colour = model, group = model)) +
    scale_colour_manual(values = MODEL_COLS) +
    scale_y_continuous(labels = scales::label_percent(accuracy = 1)) +
    labs(title = sprintf("(%s) Partial dependence: %s", tag, lbl(v)), x = lbl(v),
         y = "Average predicted P(churn)", colour = NULL) + theme_ps2
  if (is.numeric(d$value)) base + geom_line(linewidth = 1) + geom_rug(data = tibble(value = pdp_bg[[v]]), aes(value), inherit.aes = FALSE, alpha = 0.05)
  else base + geom_point(size = 3, position = position_dodge(width = 0.4)) +
    geom_linerange(aes(ymin = 0, ymax = yhat), position = position_dodge(width = 0.4), linewidth = 1)
}
fig3_panels <- c(list(p_vip), map2(pdp_list, c("b", "c", "d"), pdp_plot))

draw_grid <- function(plots, title, ncol = 2) {
  nrow <- ceiling(length(plots) / ncol)
  grid::grid.newpage()
  lay <- grid::grid.layout(nrow + 1, ncol, heights = grid::unit(c(0.5, rep(1, nrow)), c("in", rep("null", nrow))))
  grid::pushViewport(grid::viewport(layout = lay))
  grid::grid.text(title, gp = grid::gpar(fontsize = 16, fontface = "bold"),
                  vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1:ncol))
  for (i in seq_along(plots)) {
    print(plots[[i]], vp = grid::viewport(layout.pos.row = (i - 1) %/% ncol + 2, layout.pos.col = (i - 1) %% ncol + 1))
  }
}
fig3_title <- "Figure 3. What drives churn? Permutation importance and partial dependence of the top-3 drivers (XGBoost vs logit)"
grDevices::png("figures/fig3_interpretability_pdp.png", width = 15, height = 11, units = "in", res = 300, bg = "white")
draw_grid(fig3_panels, fig3_title)
invisible(grDevices::dev.off())
if (in_knitr() || in_jupyter() || interactive()) draw_grid(fig3_panels, fig3_title)

#' 
#' ## Figure 4 — Expected net economic payoff across thresholds $\tau \in [0,1]$ (UZS)
#' 
## ----fig4, fig.height=6.5-----------------------------------------------------
star_pts <- payoff_tbl %>% transmute(model, tau = tau_star_oof, payoff = payoff_at_tau_star)
fig4 <- ggplot(payoff_test_curves %>% mutate(model = factor(model, levels = MODEL_LEVELS)),
               aes(tau, payoff / 1e6, colour = model)) +
  geom_hline(yintercept = 0, colour = "grey40") +
  geom_hline(yintercept = benchmarks$payoff[3] / 1e6, linetype = "dotted", colour = "grey40") +
  annotate("text", x = 0.98, y = benchmarks$payoff[3] / 1e6, label = "perfect foresight", hjust = 1, vjust = -0.5, size = 3.3, colour = "grey30") +
  geom_vline(xintercept = median(tau_i_star), linetype = "dashed", colour = "grey55") +
  annotate("text", x = median(tau_i_star), y = 0, label = sprintf(" median closed-form tau_i* = %.2f", median(tau_i_star)),
           hjust = 0, vjust = 1.4, size = 3.3, colour = "grey30") +
  geom_line(linewidth = 0.9) +
  geom_point(data = star_pts %>% mutate(model = factor(model, levels = MODEL_LEVELS)), size = 3.2, shape = 21, fill = "white", stroke = 1.4) +
  geom_vline(xintercept = tau_star[[m3]], colour = MODEL_COLS[[m3]], linetype = "longdash") +
  annotate("label", x = tau_star[[m3]] + 0.02, y = (max(payoff_test_curves$payoff) + benchmarks$payoff[3]) / 2e6,
           label = sprintf("tau* (XGBoost, chosen out-of-fold) = %.3f\ntest payoff at tau* = %s", tau_star[[m3]], fmt_uzs(m3_pay$payoff_at_tau_star)),
           hjust = 0, size = 3.6, colour = MODEL_COLS[[m3]]) +
  scale_colour_manual(values = MODEL_COLS) +
  scale_x_continuous(breaks = seq(0, 1, 0.1)) +
  labs(title = "Figure 4. Expected net retention payoff across probability thresholds",
       subtitle = sprintf("Test set (n = %s). Payoff = sum over targeted subscribers of [y x s x CLV - cost]; s = %.2f; 12-month CLV discounted at %.0f%% (CBU 14%% + 4 pp risk premium) with %.1f%% CPI indexation.\nCircles: each model's tau* chosen on out-of-fold training predictions (M0 keeps its default 0.5). Dashed grey line: median closed-form threshold c/(s x CLV).",
                          format(length(y_test), big.mark = ","), UZ$retention_success, 100 * (UZ$policy_rate + UZ$risk_premium), 100 * UZ$inflation),
       x = "Decision threshold tau (target subscriber if predicted churn probability >= tau)",
       y = "Net expected payoff (million UZS)", colour = NULL) +
  theme_ps2 + theme(plot.subtitle = element_text(size = 9)) + guides(colour = guide_legend(nrow = 2))
ggsave("figures/fig4_economic_payoff.png", fig4, width = 13, height = 7, dpi = 300, bg = "white")
show_plot(fig4)

#' 
#' # Part F — Economic & Managerial Interpretation
#' 
#' ## F.1 Average Marginal Effects of the econometric logit (`marginaleffects::avg_slopes`)
#' 
#' The AMEs come from a plain `stats::glm(…, family = binomial(link = "logit"))` fitted on the calibrated training frame in natural units, so there are no workflow-wrapper conflicts. Its predictions are verified above to be identical to the tidymodels logit. For numeric covariates the AME is the sample-average derivative $\frac{1}{n}\sum_i \partial \Pr(\text{churn}_i)/\partial x_i$. For factors it is the average discrete change relative to the reference level.
#' 
## ----ame----------------------------------------------------------------------
ame <- marginaleffects::avg_slopes(glm_fit)
ame_tbl <- tibble::as_tibble(as.data.frame(ame)) %>%
  select(any_of(c("term", "contrast", "estimate", "std.error", "statistic", "p.value", "conf.low", "conf.high"))) %>%
  mutate(sig = case_when(p.value < 0.001 ~ "***", p.value < 0.01 ~ "**", p.value < 0.05 ~ "*", p.value < 0.1 ~ ".", TRUE ~ "")) %>%
  arrange(p.value)
show_table(ame_tbl, "Average Marginal Effects on P(churn), logit (probability scale)")
readr::write_csv(ame_tbl, "outputs/table_ame_logit.csv")

ame_region <- marginaleffects::avg_slopes(glm_fit, variables = c("tenure_months", "monthly_charge_100k"), by = "region")
ame_region_tbl <- tibble::as_tibble(as.data.frame(ame_region)) %>%
  select(any_of(c("term", "region", "estimate", "std.error", "p.value")))
show_table(ame_region_tbl, "Heterogeneity: AMEs of tenure and monthly bill by region")

logodds_tbl <- broom::tidy(glm_fit) %>%
  mutate(odds_ratio = exp(estimate)) %>% select(term, log_odds = estimate, std.error, odds_ratio, p.value)
show_table(logodds_tbl, "Logit coefficients on the log-odds scale (for contrast with probability-scale AMEs)")

pay_pairs <- tibble::as_tibble(as.data.frame(
  marginaleffects::avg_comparisons(glm_fit, variables = list(payment_channel = "pairwise")))) %>%
  select(any_of(c("term", "contrast", "estimate", "std.error", "p.value")))
show_table(pay_pairs, "Pairwise billing-channel contrasts (average change in P(churn))")

#' 
#' ## F.2 Linear-index AMEs vs non-linear ensemble effects
#' 
#' The ensemble's analogue of the AME is the average finite-difference effect, $\frac1n\sum_i[\hat f(x_i+h)-\hat f(x_i)]/h$ for numeric covariates and the average level contrast for factors, on the same training sample. Threshold structure is revealed by **piecewise PDP slopes**.
#' 
## ----ame-compare--------------------------------------------------------------
avg_fd <- function(predict_fun, data, v, h) {
  d1 <- data; d1[[v]] <- d1[[v]] + h
  mean((predict_fun(d1) - predict_fun(data)) / h)
}
avg_contrast <- function(predict_fun, data, v, level, ref) {
  d1 <- data; d0 <- data
  d1[[v]] <- factor(rep(level, nrow(data)), levels = levels(data[[v]]))
  d0[[v]] <- factor(rep(ref,   nrow(data)), levels = levels(data[[v]]))
  mean(predict_fun(d1) - predict_fun(d0))
}
f_xgb <- function(d) predict(fit_xgb, new_data = d, type = "prob")$.pred_Yes
f_glm <- function(d) predict(glm_fit, newdata = d, type = "response")

compare_rows <- list(
  list(v = "tenure_months", kind = "num", h = 1, unit = "per +1 month of tenure"),
  list(v = "monthly_charge_100k", kind = "num", h = 0.1, unit = "per +100,000 UZS monthly bill"),
  list(v = "contract", kind = "fac", level = "One year", unit = "One-year vs month-to-month"),
  list(v = "contract", kind = "fac", level = "Two year", unit = "Two-year vs month-to-month"),
  list(v = "internet_service", kind = "fac", level = "Fiber optic", unit = "Fibre vs DSL"),
  list(v = "payment_channel", kind = "fac", level = "Click-Payme wallet", unit = "Click/Payme wallet vs cash"),
  list(v = "payment_channel", kind = "fac", level = "Uzcard autodebit", unit = "Uzcard autodebit vs cash"),
  list(v = "tech_support", kind = "fac", level = "Yes", unit = "Tech support add-on vs none"))
ame_compare <- map_dfr(compare_rows, function(r) {
  if (r$kind == "num") {
    tibble(variable = r$v, effect = r$unit,
           logit_ame = avg_fd(f_glm, pdp_bg, r$v, r$h), xgb_ame = avg_fd(f_xgb, pdp_bg, r$v, r$h))
  } else {
    ref <- levels(pdp_bg[[r$v]])[1]
    tibble(variable = r$v, effect = r$unit,
           logit_ame = avg_contrast(f_glm, pdp_bg, r$v, r$level, ref),
           xgb_ame = avg_contrast(f_xgb, pdp_bg, r$v, r$level, ref))
  }
}) %>% mutate(ratio_xgb_to_logit = xgb_ame / logit_ame)
show_table(ame_compare, "Average marginal effects on P(churn): logit vs tuned XGBoost (same sample)")
readr::write_csv(ame_compare, "outputs/table_ame_logit_vs_xgb.csv")

# Piecewise PDP slopes for tenure: threshold effect in the first year
pd_ten <- function(model_fun, t) map_dbl(t, function(x) { d <- pdp_bg; d$tenure_months <- x; mean(model_fun(d)) })
ten_pts <- c(1, 6, 12, 24, 48, 72)
ten_tbl <- tibble(tenure_months = ten_pts, xgb_pd = pd_ten(f_xgb, ten_pts), logit_pd = pd_ten(f_glm, ten_pts))
seg <- tibble(segment = c("months 1-12", "months 12-24", "months 24-72"),
              xgb_slope_pp_per_month = 100 * c(diff(ten_tbl$xgb_pd[c(1, 3)]) / 11, diff(ten_tbl$xgb_pd[c(3, 4)]) / 12, diff(ten_tbl$xgb_pd[c(4, 6)]) / 48),
              logit_slope_pp_per_month = 100 * c(diff(ten_tbl$logit_pd[c(1, 3)]) / 11, diff(ten_tbl$logit_pd[c(3, 4)]) / 12, diff(ten_tbl$logit_pd[c(4, 6)]) / 48))
show_table(seg, "Piecewise partial-dependence slopes of tenure (percentage points per month)")

#' 
#' ## F.3 Interpretation, recommendations and limitations
#' 
## ----narrative, results='asis'------------------------------------------------
get_ame <- function(term_, contrast_pattern = NULL) {
  d <- ame_tbl %>% filter(term == term_)
  if (!is.null(contrast_pattern)) d <- d %>% filter(str_detect(contrast, stringr::fixed(contrast_pattern)))
  d[1, ]
}
sig_txt <- function(p) if (p < 0.05) sprintf("statistically significant (p = %.3g)", p) else sprintf("not statistically significant (p = %.2f)", p)
a_ten <- get_ame("tenure_months"); a_bill <- get_ame("monthly_charge_100k")
a_c2  <- get_ame("contract", "Two year"); a_c1 <- get_ame("contract", "One year")
a_fib <- get_ame("internet_service", "Fiber"); a_wal <- get_ame("payment_channel", "Click-Payme")
a_reg <- get_ame("region", "Fergana")
cmp_ten  <- ame_compare %>% filter(variable == "tenure_months")
cmp_bill <- ame_compare %>% filter(variable == "monthly_charge_100k")
m3_metrics <- metrics_tbl %>% filter(model == m3)
m1_metrics <- metrics_tbl %>% filter(model == "M1a: Logit (glm)")
m0_metrics <- metrics_tbl %>% filter(model == "M0: GitHub RF baseline (untuned)")
d_m0 <- delong_tbl %>% filter(str_detect(comparison, "M0"))
d_m1 <- delong_tbl %>% filter(str_detect(comparison, "M1a"))
xgb_sel_txt <- optimality_tbl$theta_star[optimality_tbl$model == m3]
tenure_proxy_r <- with(telco %>% filter(tenure > 0), cor(tenure, TotalCharges / MonthlyCharges))
best_pay <- payoff_tbl %>% slice_max(payoff_at_tau_star, n = 1, with_ties = FALSE)
tuned_pay <- payoff_tbl %>% filter(model != "M0: GitHub RF baseline (untuned)")
model_spread <- diff(range(tuned_pay$payoff_at_tau_star))
threshold_gain <- m3_pay$payoff_at_tau_star - m3_pay$payoff_at_0.5
xgb_drop <- 100 * (ten_tbl$xgb_pd[1] - ten_tbl$xgb_pd[nrow(ten_tbl)])
glm_drop <- 100 * (ten_tbl$logit_pd[1] - ten_tbl$logit_pd[nrow(ten_tbl)])
region_imp <- vi_tbl$Importance[vi_tbl$Variable == "region"]
wal_uz <- pay_pairs %>% filter(str_detect(contrast, "Click-Payme"), str_detect(contrast, "Uzcard"))
wal_uz_est <- if (startsWith(wal_uz$contrast[1], "Click-Payme")) wal_uz$estimate[1] else -wal_uz$estimate[1]

say("### Results that matter for decision-makers\n")
say(sprintf("1. **What the transfer actually improved.** The re-tuned ensemble (θ* = {%s}) changes test ROC-AUC from %.3f (untuned IBM forest) to %.3f. The difference is %s by DeLong's test. Log-loss changes from %.4f to %.4f and the Brier score from %.4f to %.4f. ",
            xgb_sel_txt, m0_metrics$roc_auc, m3_metrics$roc_auc, sig_txt(d_m0$p_value),
            m0_metrics$log_loss, m3_metrics$log_loss, m0_metrics$brier, m3_metrics$brier),
    sprintf("The IBM forest ranks far better than its published hard-label 'AUC' of %.3f suggests. It omits `tenure`, but tenure is almost exactly recoverable as TotalCharges ÷ MonthlyCharges (r = %.3f), so the forest learns it implicitly. ",
            auc_as_published, tenure_proxy_r),
    sprintf("The decisive gain from the transfer is therefore **economic, not discriminatory**. The untuned baseline at its default cut-off earns %s on the test set, against %s for the re-tuned model at its payoff-optimal threshold.",
            fmt_uzs(m0_pay$payoff_at_tau_star), fmt_uzs(m3_pay$payoff_at_tau_star)))
say(sprintf("2. **The econometric logit is as good a ranker as the ensemble.** Test AUC is %.3f (logit) vs %.3f (XGBoost); the difference is %s. Log-loss is %.4f vs %.4f. ",
            m1_metrics$roc_auc, m3_metrics$roc_auc, sig_txt(d_m1$p_value), m1_metrics$log_loss, m3_metrics$log_loss),
    if (sel_xgb$tree_depth == 1) "Cross-validation itself selects **depth-1 stumps**, an *additive* model on the log-odds scale. That is direct evidence that interactions between covariates carry little extra signal in these data. " else
      sprintf("Cross-validation selects trees of depth %d, so some interaction structure is present. ", sel_xgb$tree_depth),
    "For a CBU-supervised institution that must explain automated decisions, a transparent logit therefore gives up almost nothing.")
say(sprintf("3. **Contract lock-in is the largest lever.** Relative to month-to-month plans, a two-year contract changes churn probability by **%+.1f pp** (AME, 95%% CI %+.1f to %+.1f pp) and a one-year contract by **%+.1f pp**. The ensemble's equivalent effects are %+.1f and %+.1f pp, so both model classes agree on this lever.",
            100 * a_c2$estimate, 100 * a_c2$conf.low, 100 * a_c2$conf.high, 100 * a_c1$estimate,
            100 * ame_compare$xgb_ame[ame_compare$effect == "Two-year vs month-to-month"],
            100 * ame_compare$xgb_ame[ame_compare$effect == "One-year vs month-to-month"]))
say(sprintf("4. **The tenure effect has a threshold that the logit smooths away.** The logit AME is %+.2f pp per month (p = %.2g). Between month 1 and month 72, the predicted churn probability falls by %.1f pp in the ensemble and %.1f pp in the logit, a similar total. The *shape* differs. In months 1–12 the ensemble's partial dependence falls by **%.2f pp per month** against %.2f for the logit. After month 24 it falls by only %.2f pp per month, against %.2f for the logit. The logit spreads the effect along one S-curve, while the ensemble finds that risk is concentrated in the **first year**. As a result the ensemble's average finite-difference effect (%+.2f pp per month) is %.1f× the logit AME: %.0f%% of subscribers are in their first year, where the ensemble's curve is steepest (the very first months contribute most).",
            100 * a_ten$estimate, a_ten$p.value, xgb_drop, glm_drop,
            -seg$xgb_slope_pp_per_month[1], -seg$logit_slope_pp_per_month[1],
            -seg$xgb_slope_pp_per_month[3], -seg$logit_slope_pp_per_month[3],
            100 * cmp_ten$xgb_ame, cmp_ten$ratio_xgb_to_logit, 100 * mean(pdp_bg$tenure_months <= 12)))
say(sprintf("5. **Billing channel and technology.** Manual Click/Payme wallet payers have a **%+.1f pp** higher churn probability than cash payers (p = %.2g) and %+.1f pp higher than Uzcard-autodebit payers (p = %.2g). Fibre subscribers churn %+.1f pp more than DSL users (p = %.2g), consistent with price and quality competition in fibre-dense Tashkent. ",
            100 * a_wal$estimate, a_wal$p.value, 100 * wal_uz_est, wal_uz$p.value[1], 100 * a_fib$estimate, a_fib$p.value),
    sprintf("The pure price effect is weak and imprecise. Holding services constant, +100,000 UZS on the monthly bill changes churn by %+.1f pp in the logit (95%% CI %+.1f to %+.1f) and by only %+.1f pp in the ensemble. The bill is almost a linear function of the service bundle (VIF ≈ %.0f), so the price signal is absorbed by the service dummies.",
            100 * a_bill$estimate, 100 * a_bill$conf.low, 100 * a_bill$conf.high, 100 * cmp_bill$xgb_ame,
            vif_compare$vif_final_set[vif_compare$term == "monthly_charge_100k"]))
say(sprintf("6. **The decision rule matters more than the algorithm.** Missing a churner (lost discounted CLV) costs far more than contacting a loyal customer (contact cost plus a deadweight discount), so the payoff-optimal cut-off for XGBoost is τ* = %.3f, not 0.5. Moving from 0.5 to τ* adds %s on the test set. The spread in payoff across the four tuned models at their own τ* is only %s, and the highest payoff comes from **%s** (%s).",
            m3_pay$tau_star_oof, fmt_uzs(threshold_gain), fmt_uzs(model_spread), best_pay$model, fmt_uzs(best_pay$payoff_at_tau_star)))
say(sprintf("7. **A built-in validity check on the simulated region.** The logit reports a Fergana Valley vs Tashkent City AME of %+.1f pp (p = %.2g), yet the ensemble's permutation importance for `region` is %.4f. The region labels were simulated with no behavioural signal. The logit picks up a mechanical artefact: the regional tariff multiplier changes the bill for an identical service bundle. This shows why calibration covariates must never be read as behavioural evidence.",
            100 * a_reg$estimate, a_reg$p.value, region_imp))

say("### Operational recommendations for Uzbek operators, fintech partners and the Central Bank of Uzbekistan\n")
say(paste0(
  sprintf("* **Score subscribers regularly and target at τ\\* ≈ %.2f, not 0.5.** τ\\* is close to the closed-form cost/benefit ratio c/(s·CLV) (median %.2f). It must be recomputed whenever the CBU policy rate, CPI, campaign cost or measured retention success changes (see the sensitivity table: τ\\* ranges from %.2f to %.2f as success varies from 40%% to 20%%).\n",
          m3_pay$tau_star_oof, median(tau_i_star), min(sens_tbl$tau_star), max(sens_tbl$tau_star)),
  "* **Concentrate retention spending on the first 12 months of tenure.** The ensemble's threshold effect implies that onboarding-period actions (installation follow-ups, first-bill reviews, bonus data in months 2–6) are worth more per UZS than flat loyalty discounts for long-tenure users.\n",
  "* **Prioritise contract migration.** Converting month-to-month users to 12- or 24-month plans has the largest AME. The discount offered for migrating should not exceed the expected CLV saved, i.e. the AME times the 12-month CLV.\n",
  "* **Use the billing channel as a fintech lever.** Offer a small incentive to move manual Click/Payme payers to Uzcard/Humo autodebit; payment partners can co-fund it because autodebit also reduces failed payments. Run it as a randomised pilot first: the AME is a *predictive* association, not yet a causal effect.\n",
  "* **For the CBU and consumer-protection supervisors.** Because the transparent logit ranks as well as the ensemble here, a champion–challenger set-up (logit in production for explainability, XGBoost as monitored challenger) is a defensible governance standard for retention and credit-adjacent scoring that uses payment-channel data."))

say("### Limitations and external-validity risks\n")
say(paste0(
  "* **Source population.** The IBM data describe a US operator selling fixed-line bundles. Uzbek churn is mostly prepaid **mobile** SIM switching with widespread dual-SIM use, which these data cannot represent. Coefficients are *structural priors* to be re-estimated on local operator data: the transfer is of architecture, pipeline and decision rule, not of parameter values.\n",
  "* **Simulated and assumed inputs.** `region` is simulated, and the price-level ratio, margin, retention success rate and incentive cost are assumptions. Payoff *levels* scale with them, while τ\\* depends only on the cost-to-benefit ratio. Retention success must be measured with a randomised hold-out before any roll-out.\n",
  "* **Macro instability.** Changes in the policy rate, inflation or the UZS exchange rate shift CLV discounting and real tariffs. Every such input is a single parameter in `UZ`, so the analysis can be re-run when conditions change.\n",
  "* **Prediction is not uplift.** The models predict *who* will churn, not *who can be persuaded to stay*. The next step is an uplift (heterogeneous-treatment-effect) model estimated from randomised campaign data.\n",
  "* **Sampling uncertainty.** With 1,409 test subscribers, AUC confidence intervals are about ±0.025 wide, which is larger than the differences between the top models. Conclusions about ranking ability should be read through the DeLong tests, not the point estimates."))

#' 
#' # Reproducibility record
#' 
## ----session------------------------------------------------------------------
say(sprintf("Run completed with seed %d. Figures saved to `figures/`, tables to `outputs/`.", SEED))
say("**Figures:** ", paste0("`", list.files("figures"), "`", collapse = ", "))
say("**Tables:** ", paste0("`", list.files("outputs"), "`", collapse = ", "))
show_verbatim(sessionInfo())

