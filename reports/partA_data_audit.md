# Part A — Data Audit: Data Foundation and Statistical Audit

All numbers in this report are printed by `scripts/partA_data_audit.py`
(run from the repository root with `PYTHONPATH=. python scripts/partA_data_audit.py`,
seed 42 everywhere). Environment: python 3.12.3,
pandas 2.1.4, numpy 1.26.4, scipy 1.11.4,
scikit-learn 1.9.1.

## 1. Cleaning log

The raw orders were loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`
and cleaned by `src.cleaning.clean_orders`, which applies four steps in order —
(1) remove exact duplicates keeping the first, (2) standardise strings (strip
whitespace, city to title case, "Bangalore" → "Bengaluru", and the text `NA` in
`weather` becomes a true missing value), (3) correct types (`order_value_inr`
from text such as "INR 1,240" to float; `order_ts` parsed value-by-value with
the two explicit format strings `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M` — never
`format="mixed"`), and (4) remove impossible rows (`items == 0` or negative
`distance_km`). Remaining missing values are deliberately left in place, and
the extremes of `order_value_inr` and `items` are not altered.

| stage | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| step1_dedupe | 12000 | 1200 |
| step2_standardise | 12000 | 1440 |
| step3_correct_types | 12000 | 1440 |
| step4_remove_impossible | 11960 | 1437 |

The log matches the brief's reference run exactly. The missing-cell count
(total missing across `distance_km`, `prep_time_min`, `rider_load`, `weather`)
falls by 45 at step 1 (missing cells that sat in duplicated rows), rises by
240 at step 2 (the 240 text `NA` weather values becoming true missing), is
unchanged by the type corrections at step 3, and falls by 3 at step 4 (missing
cells in the 40 impossible rows removed). Post-cleaning assertions all pass:
11,960 rows, no duplicate rows or order ids, cities exactly Bengaluru, Mumbai,
Delhi, Hyderabad and Pune, `items >= 1`, `distance_km > 0` wherever present,
`order_ts` parsed and entirely within 2026-01-01 to 2026-04-30 23:59, and
`order_value_inr` numeric.

## 2. Train/test split

The split was made BEFORE any statistics were computed: an 80/20 split of the
11,960 cleaned orders, stratified on `cancelled`, seed 42.

| set | rows | cancelled | cancelled % | missing cells (4 audited columns) |
|---|---|---|---|---|
| train | 9568 | 626 | 6.54 | 1148 |
| test | 2392 | 157 | 6.56 | 289 |

Saved as `data/train.csv` and `data/test.csv`. Both keep their missing values;
imputation produces separate files (section 3).

## 3. Outlier flagging and imputation

Outliers were flagged, never removed. IQR fences for `order_value_inr` were
fitted on the TRAINING split only (Q1 = 404.00, Q3 = 1066.00,
IQR = 662.00), giving fences [-589.00, 2059.00].
`src.cleaning.flag_outliers` applies those train-fitted fences to each split:
124 of 9568 train orders (1.30%) and 30 of
2392 test orders (1.25%) carry `is_value_outlier = True`.
These are the deliberately injected high-value orders; they stay in the data
for Part C's anomaly work.

Imputation (`src.cleaning.impute_train_test`) uses training statistics only,
so nothing about the test set leaks into the filled values:

| column | imputation rule | value used |
|---|---|---|
| distance_km | train median | 3.5600 |
| prep_time_min | train median | 18.2000 |
| rider_load | train median | 2.0000 |
| weather | train mode | clear |

The results are saved as `data/train_imputed.csv` and `data/test_imputed.csv`
and contain zero missing values (asserted in the script).

## 4. Merge validation

The imputed train set was left-joined with `restaurants.csv` on
`restaurant_id` (indicator `_merge_restaurant`) and with `customers.csv` on
`customer_id` (indicator `_merge_customer`). Every train row matched:
`_merge_restaurant` counts {'both': 9568, 'left_only': 0, 'right_only': 0} and `_merge_customer` counts {'both': 9568, 'left_only': 0, 'right_only': 0},
with no `left_only` rows in either join (asserted in the script), and the
merged frame still has 9568 rows — the joins added reference columns
without dropping or duplicating a single order.

## 5. pandas groupby vs NumPy cross-checks

Two aggregations were computed twice on the cleaned orders: once with pandas
`groupby`, and once with NumPy boolean masks (loops run over the 5 cities /
15 city×weather cells, never over rows). They must agree within 1e-6.

Percentage of orders with `delivery_time_min > 60`, by city:

| city | pandas_pct_gt60 | numpy_pct_gt60 | abs_diff |
|---|---|---|---|
| Bengaluru | 30.1245 | 30.1245 | 0.0000 |
| Delhi | 29.9308 | 29.9308 | 0.0000 |
| Hyderabad | 28.1149 | 28.1149 | 0.0000 |
| Mumbai | 30.0303 | 30.0303 | 0.0000 |
| Pune | 30.3901 | 30.3901 | 0.0000 |

Mean `delivery_time_min` by city × weather (missing weather excluded, so the
table is 5 × 3):

| city | pandas_clear | numpy_clear | abs_diff_clear | pandas_rain | numpy_rain | abs_diff_rain | pandas_heavy_rain | numpy_heavy_rain | abs_diff_heavy_rain |
|---|---|---|---|---|---|---|---|---|---|
| Bengaluru | 51.6167 | 51.6167 | 0.0000 | 57.6483 | 57.6483 | 0.0000 | 65.2795 | 65.2795 | 0.0000 |
| Delhi | 51.2690 | 51.2690 | 0.0000 | 56.9460 | 56.9460 | 0.0000 | 64.6925 | 64.6925 | 0.0000 |
| Hyderabad | 51.2080 | 51.2080 | 0.0000 | 56.9293 | 56.9293 | 0.0000 | 66.0510 | 66.0510 | 0.0000 |
| Mumbai | 51.6226 | 51.6226 | 0.0000 | 57.6066 | 57.6066 | 0.0000 | 64.6573 | 64.6573 | 0.0000 |
| Pune | 51.6546 | 51.6546 | 0.0000 | 57.3578 | 57.3578 | 0.0000 | 67.7080 | 67.7080 | 0.0000 |

Maximum absolute difference across the 15 cells: 7.105e-15 —
both cross-checks pass the 1e-6 tolerance.

## 6. Exploratory analysis

Skewness of the two money/time variables, before and after a log transform
(computed on the cleaned orders):

| variable | skew_before_log | skew_after_log |
|---|---|---|
| delivery_time_min | 0.7543 | -0.0876 |
| order_value_inr | 10.4566 | 0.6822 |

`order_value_inr` is strongly right-skewed and the log transform removes most
of that skew; `delivery_time_min` is only mildly skewed and the log transform
slightly over-corrects it. The strong skew of order value matters later: it
is why Part C's z-score anomaly rule is expected to struggle (masking).

Strongest correlations with `delivery_time_min` (Pearson, cleaned orders):

| index | correlation_with_delivery_time |
|---|---|
| distance_km | 0.8005 |
| prep_time_min | 0.3705 |
| rider_load | 0.1896 |

## 7. Data quality

| dimension | what was measured | before cleaning | after cleaning |
|---|---|---|---|
| accuracy | rows breaking a validity rule (items == 0 or distance_km < 0) | 40 of 12400 raw rows | 0 of 11,960 cleaned rows (the 40 impossible rows were removed at step 4) |
| consistency | distinct city spellings / weather values / value formats | 21 city spellings; weather values ['NA', 'clear', 'heavy_rain', 'rain']; 1254 values stored as 'INR ...' text; timestamps in 2 formats (9916 ISO, 2484 dd/mm/YYYY) | 5 cities only (Bengaluru, Mumbai, Delhi, Hyderabad, Pune); weather in {clear, rain, heavy_rain} plus true missing; order_value_inr numeric float; order_ts a single parsed datetime column |
| completeness | missing cells across distance_km, prep_time_min, rider_load, weather | 1245 of 49600 cells missing as loaded (2.51%) — understated, because the 240 text 'NA' weather values only become missing at step 2 (missing = 1,440 after step 2) | 1,437 of 47840 cells missing (3.00%), left in train/test on purpose; the imputed train/test files have 0 missing cells |
| timeliness | order timestamps inside the Jan-Apr 2026 study window and parseable | stored as text in two formats; not comparable as dates until parsed | 100% parsed with the two explicit format strings; range 2026-01-01 11:03:00 to 2026-04-30 23:04:00, all inside 2026-01-01 to 2026-04-30 23:59 |

## 8. Hypothesis tests (imputed train set, alpha = 0.05)

### Test 1 — Does delivery time differ between clear and rain weather?

- H0: delivery times for clear-weather and rain-weather orders come from the
  same distribution (no systematic difference).
- H1: the two distributions differ.
- Normality check: Shapiro-Wilk on 500-row samples gave p = 2.175e-09
  (clear) and p = 9.235e-06 (rain), so the test used was the
  **Mann-Whitney U test** (statistic = 5216525.0000, p = 3.27e-65).
- Decision: **reject H0** at alpha = 0.05. In business language: average
  delivery time was 51.52 minutes over 6759 clear-weather orders and
  57.47 minutes over 2053 rain orders in the training data, and the test
  confirms this gap is real rather than sampling noise — rain genuinely slows deliveries, so ETAs and rider planning should treat rainy orders as slower.
- Error types for this test: a **Type I error** would mean concluding rain
  changes delivery time when it actually does not — the business would pad
  ETAs and staff for a problem that is not there, making quotes slower than
  needed. A **Type II error** would mean missing a real rain slowdown —
  customers would keep getting optimistic ETAs and late deliveries in rain
  would look like surprises instead of a predictable pattern. Alpha = 0.05
  caps the Type I risk at 5%; the Type II risk falls as sample size grows.

### Test 2 — Does delivery time differ across the five cities?

- H0: delivery times come from the same distribution in all five cities.
- H1: at least one city's delivery-time distribution differs.
- Normality check: Shapiro-Wilk on 500-row samples per city gave
  Bengaluru p = 4.115e-09, Delhi p = 4.152e-08, Hyderabad p = 1.174e-05, Mumbai p = 2.111e-07, Pune p = 2.122e-10, so the test
  used was the **Kruskal-Wallis H test** (statistic = 2.9936, p = 0.5589).
- Decision: **fail to reject H0** at alpha = 0.05. Mean delivery times by city
  (minutes): Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.00, Pune 54.17. In business
  language: the city-to-city differences we see are small enough to be sampling noise, so a single national delivery model is a reasonable starting point.

### Test 3 — Is payment mode associated with cancellation?

- H0: `payment_mode` and `cancelled` are independent.
- H1: `payment_mode` and `cancelled` are associated.
- Chi-square test of independence: chi2 = 182.2249, degrees of freedom
  = 3, p = 2.917e-39. Decision: **reject H0** at alpha = 0.05.
  In business language: the way a customer pays is statistically associated with whether the order is cancelled, which makes payment mode a useful signal for the cancellation-risk work in Part B.

Observed counts (rows = payment mode, columns = cancelled):

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under H0 (independence):

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

Note: an association here would NOT prove that the payment mode *causes*
cancellations. Both could be driven by something else (for example, the kind
of customer or order that chooses cash on delivery may differ in other ways),
and association alone never establishes causation.

### Test 4 — 95% confidence interval for mean delivery time

Using x-bar ± 1.96 * s / sqrt(n) on the 9568 imputed training orders:
mean = 53.9166 minutes, s = 14.5575, margin = 0.2917, so the 95%
confidence interval is **(53.6249, 54.2083) minutes**.

Interpretation: the interval was built by a procedure that captures the true
average delivery time in 95% of repeated samples; in plain terms, we are 95%
confident the true mean delivery time for orders like these lies between
53.62 and 54.21 minutes. It is a statement about where the *average*
sits, not a promise that 95% of individual deliveries fall inside it —
individual orders vary far more widely than the mean does.

## 9. Files produced

- `data/train.csv`, `data/test.csv` — cleaned split, missing values kept.
- `data/train_imputed.csv`, `data/test_imputed.csv` — same split, outliers
  flagged with `is_value_outlier`, missing values imputed from train only.
