# Part B Stage 1 — Delivery-Time (ETA) Regression Model

All numbers in this report are printed by `scripts/partB_eta.py`
(run from the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_eta.py`,
seed 42 everywhere). Environment: python 3.12.3,
pandas 2.1.4, numpy 1.26.4, scipy 1.11.4,
scikit-learn 1.9.1, xgboost 3.4.1, joblib 1.6.0.
The script prints every number quoted here, and ends with
`PART B STAGE 1 COMPLETE — all assertions passed.`

## 1. Problem framing

The business brief is "show customers a delivery time they can trust".
Translated into a precise ML problem:

| element | definition |
|---|---|
| target | `delivery_time_min` — the actual delivery time in minutes |
| problem type | supervised regression (a continuous number of minutes) |
| success metric | RMSE, in minutes — the typical size of the prediction error |
| baseline | predict the training-set mean (53.9166 minutes) for every order |
| success criterion | the final model must reduce test RMSE by **at least 30%** relative to the baseline |

The baseline's test RMSE is **14.7496 minutes** (test MAE 11.3617 minutes,
test R-squared −0.0001 — a constant prediction explains none of the
variance, as expected). Thirty percent below that is a target test RMSE
of **10.3247 minutes**. The final model (section 6) reaches a test RMSE of
**6.1115 minutes — a 58.56% reduction — so the criterion is met.**

## 2. Feature engineering and leakage register

`src/features.py` holds `build_features(df, freq_counts)`, the single code
path that turns a raw orders frame into model features. It is the **first
step of every saved pipeline**, wrapped as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts},
validate=False)`, so the restaurant frequency counts travel inside the
pickled pipeline and are never recomputed from new data. It:

- (a) joins `restaurants.csv` on `restaurant_id` (adds `cuisine`,
  `rating`, `avg_prep_min`, `price_tier`);
- (b) extracts `hour` and a peak-hour flag (19 to 21 inclusive) from
  `order_ts`;
- (c) encodes the cyclical hour with sine and cosine;
- (d) frequency-encodes `restaurant_id` from `freq_counts`, a dictionary
  `{restaurant_id: number of training orders}` computed once from the
  training set (`train["restaurant_id"].value_counts().to_dict()`); an id
  absent from the training set gets 0;
- (e) creates the interaction feature `distance_x_rain` (`distance_km`
  times a rain indicator, 1 when `weather` is `rain` or `heavy_rain`)
  and the binned feature `distance_band` (short ≤ 2 km, medium 2–5 km,
  long > 5 km).

The counts use no target, so computing them once on the whole training
set is acceptable. The builder returns 17 columns: 12 numeric (`items`,
`order_value_inr`, `distance_km`, `promo_used`, `peak_hour`, `hour_sin`,
`hour_cos`, `restaurant_freq`, `distance_x_rain`, `rating`,
`avg_prep_min`, `price_tier`) and 5 categorical (`city`, `weather`,
`payment_mode`, `cuisine`, `distance_band`).

Preprocessing (a `ColumnTransformer` after the feature step, fitted on
training data only) imputes numeric features with the training median and
scales them, and imputes categorical features with the training mode and
one-hot encodes them. Linear-family models use
`OneHotEncoder(drop="first", handle_unknown="ignore")`; tree-based models
keep the full one-hot encoding. Every preprocessing statistic —
imputation values, scaling parameters, frequency counts, one-hot
categories — is learned from training data only, and the pipeline is the
single code path that transforms data.

**Rank check.** With `drop="first"` the linear-family design matrix has
28 columns; with an intercept column added the rank is **29, equal to
28 + 1**, so the design matrix has full column rank and every
coefficient is identifiable. (Keeping every dummy next to an intercept
would make the dummies of one variable sum to 1 and the matrix
rank-deficient.)

### Leakage register

Every column of `orders.csv` excluded from the feature set, with the
reason. The feature set itself is `city`, `items`, `order_value_inr`,
`distance_km`, `weather`, `payment_mode`, `promo_used`, plus the derived
features and the `restaurants.csv` columns above.

| column | decision | reason |
|---|---|---|
| `order_id` | excluded | identifier; unique per order, no predictive meaning |
| `customer_id` | excluded | identifier; no per-customer history features are built in this stage |
| `restaurant_id` (raw) | excluded | high-cardinality label; used only through its training-set frequency encoding (`restaurant_freq`) and the restaurant reference join |
| `order_ts` (raw) | excluded | the timestamp itself is not a feature; only `hour`, the peak-hour flag and the sine/cosine encodings derived from it |
| `prep_time_min` | **excluded — not known at estimate time** | the kitchen's *actual* prep time is only realised after the order is placed, so it is not known at the moment the ETA is shown to the customer. The restaurant's historical `avg_prep_min` from `restaurants.csv` is the known-at-order-time proxy and is used instead |
| `rider_load` | **excluded — not known at estimate time** | the rider is only assigned after the order is placed, so their current load is not known at the moment the ETA is shown |
| `delivery_time_min` | excluded | the target itself |
| `cancelled` | excluded | happens after delivery; it is the Stage 2 target, not known at order time |
| `refund_issued` | excluded | recorded after the order outcome; not known at order time |

The serving feature list in Part E follows these decisions: the API will
ask only for what is known when the order is placed, never for
`prep_time_min` or `rider_load`.

## 3. Linear and distance-based models

**Linear regression.** The three largest coefficients by absolute value
(one-hot dummies are differences from the baseline category, not absolute
effects; numeric coefficients are per standard deviation of the feature):

| feature | coefficient | meaning |
|---|---|---|
| `weather_heavy_rain` | +14.0043 min | a heavy-rain order takes about 14.0 minutes longer than a clear-weather order (the baseline category) |
| `distance_km` | +11.2468 min per SD (+4.1480 min per km) | each extra kilometre adds about 4.1 minutes |
| `weather_rain` | +5.9118 min | a rain order takes about 5.9 minutes longer than a clear-weather order (the baseline category) |

The weather effects line up with Part A (mean delivery 51.5 min in clear
weather, 57.5 min in rain, about 65 min in heavy rain).

**K-nearest neighbours** (features scaled by the pipeline). `k` was chosen
from the odd values 3 to 31 by 5-fold cross-validation on the training set
(shuffle, seed 42):

| k | mean CV RMSE | std |
|---|---|---|
| 3 | 8.3502 | 0.1452 |
| 5 | 7.8966 | 0.1688 |
| 7 | 7.7002 | 0.1757 |
| 9 | 7.6194 | 0.2093 |
| 11 | 7.5550 | 0.2181 |
| 13 | **7.5386** | 0.2061 |
| 15 | 7.5450 | 0.2109 |
| 17 | 7.5389 | 0.2122 |
| 19 | 7.5452 | 0.2177 |
| 21 | 7.5535 | 0.2049 |
| 23 | 7.5657 | 0.2058 |
| 25 | 7.5820 | 0.2101 |
| 27 | 7.5904 | 0.2101 |
| 29 | 7.5929 | 0.2167 |
| 31 | 7.6100 | 0.2173 |

Best `k = 13` (mean CV RMSE 7.5386). KNN is clearly worse than the linear
model (CV RMSE 5.9942): the signal is mostly additive in distance and
weather, which a linear model captures directly, while local averaging in
28 dimensions is a noisier way to use the same information.

## 4. Regularisation

Ridge, Lasso and ElasticNet were each tuned by cross-validation over a
logarithmic grid of 10 penalty strengths
(0.01, 0.0359, 0.1292, 0.4642, 1.6681, 5.9948, 21.5443, 77.4264,
278.2559, 1000.0); ElasticNet also varied `l1_ratio` over
(0.2, 0.5, 0.8).

**Ridge** (mean CV RMSE per alpha; best alpha **0.4642**, CV RMSE 5.9942):

| alpha | CV RMSE |
|---|---|
| 0.01 | 5.9942 |
| 0.0359 | 5.9942 |
| 0.1292 | 5.9942 |
| 0.4642 | 5.9942 |
| 1.6681 | 5.9942 |
| 5.9948 | 5.9945 |
| 21.5443 | 5.9984 |
| 77.4264 | 6.0331 |
| 278.2559 | 6.1868 |
| 1000.0 | 6.5281 |

Ridge barely changes anything at small penalties: the design is
well-conditioned (28 columns, 9,568 rows), so the unregularised fit is
already stable and only very large penalties hurt.

**Lasso** (mean CV RMSE per alpha; best alpha **0.01**, CV RMSE 5.9916):

| alpha | CV RMSE |
|---|---|
| 0.01 | 5.9916 |
| 0.0359 | 5.9967 |
| 0.1292 | 6.0617 |
| 0.4642 | 6.4686 |
| 1.6681 | 7.3478 |
| 5.9948 | 10.8749 |
| 21.5443 | 14.5551 |
| 77.4264 | 14.5551 |
| 278.2559 | 14.5551 |
| 1000.0 | 14.5551 |

At the chosen strength (alpha 0.01) Lasso sets **5 coefficients exactly
to zero**: `city_Mumbai`, `city_Pune`, `payment_mode_cod`,
`payment_mode_wallet`, `distance_band_medium`. A zeroed dummy means "no
different from the baseline category": Mumbai and Pune deliveries are no
different from the baseline city (Bengaluru), cash-on-delivery and wallet
payments are no different from the baseline payment mode (card), and a
medium-distance order is no different from the baseline distance band
(long). (At large alphas Lasso collapses to the intercept-only model,
CV RMSE 14.5551 — the target's own standard deviation.)

**ElasticNet** best: alpha **0.01**, `l1_ratio` **0.8** (CV RMSE 5.9955).

**Why Lasso can zero coefficients while Ridge cannot:** Lasso penalises
the sum of the *absolute* coefficients, whose constraint region is a
diamond with corners on the axes, so the best fit can land exactly on a
corner where a coefficient is zero; Ridge penalises the sum of the
*squared* coefficients, whose constraint region is a smooth circle, so
coefficients shrink toward zero but (almost) never reach exactly zero.

## 5. Tree ensembles

The ETA validation split is defined once in `src/features.py` and reused
everywhere: an 80/20 random split of the training set
(7,654 fit rows / 1,914 validation rows, seed 42; no stratification,
since this is a regression target).

**Random forest** (200 trees, out-of-bag scoring enabled, fit on the
80% part): out-of-bag R-squared **0.8071**, ETA validation split
R-squared **0.8029** (RMSE 6.3517). The two agree closely — the forest
generalises about as well to unseen orders as its own out-of-bag estimate
claims — and the test R-squared, shown only as a reporting figure, is
**0.8041**. Its 5-fold CV RMSE on the training set is 6.3794.

**XGBoost** with early stopping evaluated on the same ETA validation
split: **best iteration 44** (of up to 1,000), validation RMSE **6.1640**
(R-squared 0.8144). Early stopping was used only for this
validation-split fit; the cross-validated XGBoost estimator used a fixed
300 trees (CV RMSE 6.4243), because `early_stopping_rounds` must never be
set on an estimator inside `cross_validate`, `GridSearchCV` or
`RandomizedSearchCV` — the cross-validation folds carry no validation
set, and XGBoost raises an error there.

**Random forest feature importances** (top 5, both methods, on the
80%-part fit; permutation importance is the mean drop in R-squared on
the ETA validation split over 5 repeats):

| rank | impurity-based | value | permutation | value |
|---|---|---|---|---|
| 1 | `distance_km` | 0.6334 | `distance_km` | 1.0433 |
| 2 | `avg_prep_min` | 0.1295 | `avg_prep_min` | 0.2090 |
| 3 | `distance_x_rain` | 0.0557 | `distance_x_rain` | 0.0876 |
| 4 | `peak_hour` | 0.0234 | `peak_hour` | 0.0487 |
| 5 | `order_value_inr` | 0.0228 | `weather_clear` | 0.0207 |

The two rankings agree on the top four. They may disagree in general
because impurity-based importance is computed on the training data and
rewards features the trees split on often (including continuous features
with many possible split points), while permutation importance is measured
on held-out data and records how much predictive performance is actually
lost when a feature's signal is destroyed — so a feature can rank high on
impurity yet matter little for held-out accuracy, and vice versa.

## 6. Validation protocol, tuning and experiment tracking

Protocol: the test set was never used to choose anything. Model choice
used 5-fold cross-validation on the training set (shuffle, seed 42) and
the single ETA validation split (fit on the other 80% of the training
set, evaluated on the 20% split). Tuning was an exhaustive grid search
for the regularised linear family (section 4) and a randomised search
for the random forest (6 sampled configurations, seed 42):

| # | n_estimators | max_depth | min_samples_leaf | max_features | CV RMSE | val RMSE |
|---|---|---|---|---|---|---|
| 1 | 200 | 24 | 10 | 1.0 | 6.2684 | 6.2394 |
| 2 | 200 | 12 | 1 | 0.7 | 6.2736 | 6.2452 |
| 3 | 100 | 24 | 5 | 0.7 | 6.2695 | 6.2223 |
| 4 | 100 | 24 | 1 | 1.0 | 6.3954 | 6.3723 |
| 5 | **100** | **12** | **10** | **0.7** | **6.2462** | **6.1942** |
| 6 | 200 | 24 | 1 | 1.0 | 6.3773 | 6.3492 |

Best random-forest configuration is #5 (CV RMSE 6.2462) — still worse
than the linear family.

Every run is recorded in `experiments/experiment_log.csv` (23 runs).
`data_version` is the SHA-256 hash of `data/train.csv` in every row:
`0373176de1fef31c75a8bc81501333d03ffda9187d6c91db98e1e7c2960dd171`.
Test metrics appear only in the single `FINAL` row; the baseline RMSE
and the random forest's test R-squared above are reporting figures and
are not in the log.

| run_id | model | params (short) | CV RMSE | val RMSE | test RMSE | test MAE | test R2 |
|---|---|---|---|---|---|---|---|
| run_01 | linear_regression | — | 5.9942 | 6.0182 | | | |
| run_02 | knn | k=13 | 7.5386 | 7.4119 | | | |
| run_03 | ridge | alpha=0.01 | 5.9942 | 6.0182 | | | |
| run_04 | ridge | alpha=0.0359 | 5.9942 | 6.0181 | | | |
| run_05 | ridge | alpha=0.1292 | 5.9942 | 6.0181 | | | |
| run_06 | ridge | alpha=0.4642 | 5.9942 | 6.0179 | | | |
| run_07 | ridge | alpha=1.6681 | 5.9942 | 6.0173 | | | |
| run_08 | ridge | alpha=5.9948 | 5.9945 | 6.0154 | | | |
| run_09 | ridge | alpha=21.5443 | 5.9984 | 6.0122 | | | |
| run_10 | ridge | alpha=77.4264 | 6.0331 | 6.0281 | | | |
| run_11 | ridge | alpha=278.2559 | 6.1868 | 6.1522 | | | |
| run_12 | ridge | alpha=1000.0 | 6.5281 | 6.4683 | | | |
| run_13 | lasso | alpha=0.01 | 5.9916 | 6.0142 | | | |
| run_14 | elasticnet | alpha=0.01, l1_ratio=0.8 | 5.9955 | 6.0115 | | | |
| run_15 | random_forest | 200 trees, OOB | 6.3794 | 6.3517 | | | |
| run_16 | xgboost | 300 trees (CV); best iter 44 | 6.4243 | 6.1640 | | | |
| run_17 | random_forest_random | 200 trees, depth 24, leaf 10, feat 1.0 | 6.2684 | 6.2394 | | | |
| run_18 | random_forest_random | 200 trees, depth 12, leaf 1, feat 0.7 | 6.2736 | 6.2452 | | | |
| run_19 | random_forest_random | 100 trees, depth 24, leaf 5, feat 0.7 | 6.2695 | 6.2223 | | | |
| run_20 | random_forest_random | 100 trees, depth 24, leaf 1, feat 1.0 | 6.3954 | 6.3723 | | | |
| run_21 | random_forest_random | 100 trees, depth 12, leaf 10, feat 0.7 | 6.2462 | 6.1942 | | | |
| run_22 | random_forest_random | 200 trees, depth 24, leaf 1, feat 1.0 | 6.3773 | 6.3492 | | | |
| **FINAL** | **elasticnet** | alpha=0.01, l1_ratio=0.8 | 5.9955 | **6.0115** | **6.1115** | **4.6512** | **0.8283** |

**Choice.** The final model was chosen by the lowest `val_rmse` among
all logged runs: **ElasticNet (alpha 0.01, l1_ratio 0.8)**, val RMSE
6.0115. The differences among the top linear models are tiny
(6.0115–6.0182), i.e. within noise — the choice among them barely
matters, and the pre-declared rule (lowest validation RMSE) picks
ElasticNet. The chosen configuration was refit on the 80% part (the
`val_rmse` the FINAL row reports) and then refit on the whole training
set before the test set was evaluated once: test RMSE **6.1115** minutes,
test MAE **4.6512** minutes, test R-squared **0.8283**.

**Result against the criterion: the final model reduces test RMSE by
58.56% relative to the baseline (14.7496 → 6.1115 minutes), comfortably
more than the required 30% — the criterion is met.** The linear family
beats the trees here because the underlying signal is close to additive
in distance and weather (Part A: distance correlates 0.80 with delivery
time; weather shifts the mean by about 6 and 14 minutes), so the extra
flexibility of forests and boosting buys nothing on this data.

## 7. Residual and segment analysis

On the test set, residuals are actual minus predicted delivery time:
mean **0.0087 minutes** (essentially unbiased) and standard deviation
**6.1128 minutes**.

**RMSE by city:**

| city | n | RMSE | residual std |
|---|---|---|---|
| Bengaluru | 518 | 5.8710 | 5.8758 |
| Delhi | 450 | 5.9766 | 5.9800 |
| Hyderabad | 426 | 5.8810 | 5.8870 |
| Mumbai | 525 | 6.0943 | 6.0998 |
| Pune | 473 | 6.6918 | 6.6856 |

Errors are similar across cities (Pune is a little worse), which fits
Part A's finding that mean delivery time does not differ across cities.

**RMSE by distance band** (cut points 2 km and 5 km):

| band | n | RMSE | residual std |
|---|---|---|---|
| short (≤ 2 km) | 540 | 5.0239 | 5.0168 |
| medium (2–5 km) | 1075 | 5.3710 | 5.3693 |
| long (> 5 km) | 686 | 6.1819 | 6.1857 |
| distance missing | 91 | 14.2528 | 14.2629 |

**The spread of errors grows with distance:** residual standard
deviation rises from 5.02 minutes (short) to 5.37 (medium) to 6.19
(long). That is a widening pattern, so a long trip's ETA should be
shown as a wider range than a short trip's, not as a single minute
figure with the same confidence. The 91 test orders with a missing
`distance_km` (the reference run's figure; they fall in no band) are far
worse — RMSE 14.2528 minutes — because the model then has no distance
signal at all and must fall back on the imputed median distance.

**In business language: a typical estimate is off by about 4.7 minutes**
(test MAE 4.6512), and a typical large error (one standard deviation) is
about 6.1 minutes.

**Limitations.** The model is least reliable exactly where its strongest
signal is absent: orders with a missing distance are off by 14.3 minutes
RMSE, more than double the overall figure, and long trips over 5 km are
the next-weakest segment, so ETAs there should be shown as ranges and
flagged as less certain. It also cannot see the kitchen's actual prep
time or the assigned rider's load (both deliberately excluded as
not-known-at-estimate-time), so an unusually slow kitchen or an
overloaded rider will still surprise it.

## 8. Artefact

The final pipeline is saved as `models/eta_pipeline.joblib`
(joblib, `compress=3`): **3.3 KB** (0.00 MB, far under the 25 MB limit),
SHA-256
`1c66bf136f8ec2d86fff0536f3337c0ddd6c49f627fced4830e019519ace3c21`.
Its first step is `FunctionTransformer(build_features, kw_args=
{"freq_counts": ...})`, so it carries the restaurant frequency counts
with it. It was reloaded from disk and used to predict five rows of
`data/test.csv`: 51.82, 49.20, 59.30, 40.92, 49.17 minutes.

**A model file must never be loaded from an untrusted source:** a
pickled pipeline can run arbitrary code when it is loaded, so only load
`models/eta_pipeline.joblib` files that come from this repository's own
builds.

## 9. Files produced

- `src/features.py` — `build_features`, the ETA validation split, the
  preprocessing and pipeline builders used by every later stage.
- `scripts/partB_eta.py` — the Stage 1 script (tasks 1–8).
- `experiments/experiment_log.csv` — 23 runs; test metrics only in the
  single `FINAL` row.
- `models/eta_pipeline.joblib` — the final ElasticNet pipeline (3.3 KB).
- `reports/partB_eta_model.md` — this report.
