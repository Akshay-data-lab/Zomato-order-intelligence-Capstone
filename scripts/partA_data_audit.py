"""Part A — data foundation and statistical audit.

Run from the repository root:

    PYTHONPATH=. python scripts/partA_data_audit.py

Loads the raw orders with the exact call from the brief, cleans them with
``src.cleaning.clean_orders``, checks the cleaning log against the brief's
reference run, splits BEFORE any statistics are computed, flags outliers
and imputes using training data only, validates the restaurant/customer
merges, cross-checks pandas groupby results against a NumPy recomputation,
runs the exploratory analysis and the four hypothesis tests, prints every
number it reports, and writes ``reports/partA_data_audit.md``.
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

import src.cleaning as cleaning
from src.cleaning import clean_orders, compute_iqr_fences, flag_outliers, impute_train_test

SEED = 42
ALPHA = 0.05
MISSING_COLS = cleaning.MISSING_COLS

# Reference cleaning log from the brief (stage, rows, missing cells).
EXPECTED_LOG = [
    ("raw", 12400, 1245),
    ("step1_dedupe", 12000, 1200),
    ("step2_standardise", 12000, 1440),
    ("step3_correct_types", 12000, 1440),
    ("step4_remove_impossible", 11960, 1437),
]

np.random.seed(SEED)


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def _cell(v):
    if isinstance(v, float):
        return fmt(v) if pd.notna(v) else ""
    return str(v)


def md_table(df, index=True):
    """Render a DataFrame as a GitHub markdown table (no extra deps)."""
    d = df.copy()
    cols = ([str(d.index.name or "index")] if index else []) + [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "---|" * len(cols)]
    for idx, row in d.iterrows():
        cells = ([_cell(idx)] if index else []) + [_cell(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    print("=" * 72)
    print("PART A — DATA FOUNDATION AND STATISTICAL AUDIT")
    print("=" * 72)
    import platform
    import scipy
    import sklearn
    print(f"python {platform.python_version()} | pandas {pd.__version__} | "
          f"numpy {np.__version__} | scipy {scipy.__version__} | "
          f"scikit-learn {sklearn.__version__}")

    # ------------------------------------------------------------------
    # Load raw (exact call from the brief) and record "before" measures
    # ------------------------------------------------------------------
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    print(f"\nRaw orders loaded: {raw.shape[0]} rows x {raw.shape[1]} columns")

    before = {
        "duplicate_rows": int(raw.duplicated().sum()),
        "city_variants": int(raw["city"].nunique()),
        "weather_values": sorted(str(v) for v in raw["weather"].unique()),
        "value_as_text": int(raw["order_value_inr"].astype(str).str.contains("INR").sum()),
        "ts_slash_format": int(raw["order_ts"].astype(str).str.match(r"\d{2}/\d{2}/\d{4}").sum()),
        "ts_iso_format": int(raw["order_ts"].astype(str).str.match(r"\d{4}-\d{2}-\d{2}").sum()),
        "items_zero": int((raw["items"] == 0).sum()),
        "distance_negative": int((pd.to_numeric(raw["distance_km"], errors="coerce") < 0).sum()),
        "missing_cells": int(raw[MISSING_COLS].isna().sum().sum()),
    }
    print(f"Before cleaning: duplicates={before['duplicate_rows']}, "
          f"distinct city spellings={before['city_variants']}, "
          f"weather values={before['weather_values']}, "
          f"order_value stored as 'INR ...' text={before['value_as_text']}, "
          f"timestamps dd/mm/YYYY={before['ts_slash_format']}, "
          f"YYYY-mm-dd={before['ts_iso_format']}, "
          f"items==0: {before['items_zero']}, distance<0: {before['distance_negative']}, "
          f"missing cells (4 audited cols)={before['missing_cells']}")

    # ------------------------------------------------------------------
    # Clean and verify the cleaning log against the reference run
    # ------------------------------------------------------------------
    print("\n--- Cleaning ---")
    cleaned = clean_orders(raw)
    log = cleaning.get_cleaning_log()
    log_df = pd.DataFrame(log)
    print(log_df.to_string(index=False))

    actual_log = [(r.stage, int(r.rows), int(r.missing_cells)) for r in log_df.itertuples()]
    if actual_log != EXPECTED_LOG:
        print("\nSTOP: cleaning log does NOT match the brief's reference run.")
        print(f"  expected: {EXPECTED_LOG}")
        print(f"  actual:   {actual_log}")
        sys.exit(1)
    print("Cleaning log matches the brief's reference run exactly.")

    # Cleaned-data assertions from the brief.
    assert cleaned["order_id"].duplicated().sum() == 0, "duplicate order_id remains"
    assert cleaned.duplicated().sum() == 0, "duplicate rows remain"
    assert set(cleaned["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, \
        f"unexpected cities: {sorted(cleaned['city'].unique())}"
    assert (cleaned["items"] >= 1).all(), "items < 1 remains"
    assert (cleaned.loc[cleaned["distance_km"].notna(), "distance_km"] > 0).all(), \
        "non-positive distance remains"
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_ts"]), "order_ts not parsed"
    assert cleaned["order_ts"].between("2026-01-01", "2026-04-30 23:59").all(), \
        "order_ts outside Jan-Apr 2026"
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"]), "order_value_inr not numeric"
    assert len(cleaned) == 11960, f"cleaned rows {len(cleaned)} != 11960"
    print("All cleaned-data assertions pass: 11,960 rows, no duplicates, "
          "5 standardised cities, items >= 1, distance > 0 where present, "
          "order_ts parsed and within 2026-01-01 to 2026-04-30 23:59, "
          "order_value_inr numeric.")

    # ------------------------------------------------------------------
    # Stratified split BEFORE any statistics
    # ------------------------------------------------------------------
    train, test = train_test_split(
        cleaned, test_size=0.2, random_state=SEED, stratify=cleaned["cancelled"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    assert len(train) == 9568 and len(test) == 2392, (len(train), len(test))
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print(f"\n--- Split (80/20, seed {SEED}, stratified on cancelled, done before any statistics) ---")
    print(f"train: {len(train)} rows, cancelled={int(train['cancelled'].sum())} "
          f"({train['cancelled'].mean() * 100:.2f}%)")
    print(f"test:  {len(test)} rows, cancelled={int(test['cancelled'].sum())} "
          f"({test['cancelled'].mean() * 100:.2f}%)")
    print(f"train missing cells (4 audited cols): {int(train[MISSING_COLS].isna().sum().sum())} "
          f"(train/test keep their missing values)")
    print(f"test missing cells (4 audited cols): {int(test[MISSING_COLS].isna().sum().sum())}")

    # ------------------------------------------------------------------
    # Outlier flagging (train-fitted IQR fences) and imputation
    # ------------------------------------------------------------------
    fences = compute_iqr_fences(train["order_value_inr"])
    train_flagged = flag_outliers(train, fences)
    test_flagged = flag_outliers(test, fences)
    n_out_train = int(train_flagged["is_value_outlier"].sum())
    n_out_test = int(test_flagged["is_value_outlier"].sum())
    print(f"\n--- Outliers (IQR fences on order_value_inr, fitted on TRAIN only) ---")
    print(f"Q1={fmt(fences['q1'], 2)}, Q3={fmt(fences['q3'], 2)}, IQR={fmt(fences['iqr'], 2)}, "
          f"fences=[{fmt(fences['lower'], 2)}, {fmt(fences['upper'], 2)}]")
    print(f"flagged in train: {n_out_train} ({n_out_train / len(train) * 100:.2f}%), "
          f"flagged in test: {n_out_test} ({n_out_test / len(test) * 100:.2f}%) — rows are KEPT, only flagged")

    impute_values = {}
    for col in MISSING_COLS:
        if pd.api.types.is_numeric_dtype(train[col]):
            impute_values[col] = ("train median", float(train[col].median()))
        else:
            impute_values[col] = ("train mode", str(train[col].mode(dropna=True).iloc[0]))
    train_imp, test_imp = impute_train_test(train_flagged, test_flagged)
    assert train_imp.isna().sum().sum() == 0, "train_imputed still has missing values"
    assert test_imp.isna().sum().sum() == 0, "test_imputed still has missing values"
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)
    print("\n--- Imputation (statistics from TRAIN only) ---")
    for col, (kind, val) in impute_values.items():
        print(f"{col}: filled with {kind} = {val}")
    print("train_imputed and test_imputed contain zero missing values; "
          "data/train.csv and data/test.csv keep their missing values.")

    # ------------------------------------------------------------------
    # Merge validation on the imputed train set
    # ------------------------------------------------------------------
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    merged = train_imp.merge(restaurants, on="restaurant_id", how="left",
                             indicator="_merge_restaurant")
    rest_counts = merged["_merge_restaurant"].value_counts().to_dict()
    assert rest_counts.get("left_only", 0) == 0, f"unmatched restaurants: {rest_counts}"
    merged = merged.merge(customers, on="customer_id", how="left",
                          indicator="_merge_customer")
    cust_counts = merged["_merge_customer"].value_counts().to_dict()
    assert cust_counts.get("left_only", 0) == 0, f"unmatched customers: {cust_counts}"
    print(f"\n--- Merge validation (imputed train, left joins) ---")
    print(f"restaurants merge: {rest_counts} — no left_only")
    print(f"customers merge:   {cust_counts} — no left_only")
    print(f"merged shape: {merged.shape[0]} rows x {merged.shape[1]} columns "
          f"(row count unchanged by the joins: {len(merged) == len(train_imp)})")

    # ------------------------------------------------------------------
    # groupby vs NumPy cross-checks (on the cleaned orders)
    # ------------------------------------------------------------------
    print("\n--- pandas groupby vs NumPy recomputation (cleaned orders) ---")
    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    weathers = ["clear", "rain", "heavy_rain"]
    city_arr = cleaned["city"].to_numpy()
    weather_arr = cleaned["weather"].astype(object).to_numpy()
    delivery_arr = cleaned["delivery_time_min"].to_numpy(dtype=float)

    # (a) per-city percentage of orders with delivery_time > 60
    pd_pct = (cleaned.assign(slow=cleaned["delivery_time_min"] > 60)
              .groupby("city")["slow"].mean() * 100).reindex(cities)
    np_pct = {}
    for c in cities:  # loop over the 5 groups, never over rows
        mask = city_arr == c
        np_pct[c] = float(np.mean(delivery_arr[mask] > 60) * 100)
    np_pct = pd.Series(np_pct).reindex(cities)
    pct_check = pd.DataFrame({"pandas_pct_gt60": pd_pct, "numpy_pct_gt60": np_pct})
    pct_check["abs_diff"] = (pct_check["pandas_pct_gt60"] - pct_check["numpy_pct_gt60"]).abs()
    print(pct_check.to_string())
    assert pct_check["abs_diff"].max() < 1e-6, "groupby/NumPy mismatch (pct > 60)"

    # (b) 5 x 3 mean delivery time by city x weather (missing weather excluded)
    pd_mean = (cleaned.groupby(["city", "weather"])["delivery_time_min"]
               .mean().unstack()).reindex(index=cities, columns=weathers)
    np_mean = pd.DataFrame(index=cities, columns=weathers, dtype=float)
    for c in cities:  # loops over the 15 group cells, never over rows
        for w in weathers:
            mask = (city_arr == c) & (weather_arr == w)
            np_mean.loc[c, w] = float(np.mean(delivery_arr[mask]))
    mean_diff = (pd_mean - np_mean).abs()
    print("pandas mean delivery_time_min by city x weather:")
    print(pd_mean.round(4).to_string())
    print(f"max |pandas - numpy| across the 15 cells: {mean_diff.max().max():.3e}")
    assert mean_diff.max().max() < 1e-6, "groupby/NumPy mismatch (city x weather means)"
    print("Both cross-checks agree within 1e-6.")

    # ------------------------------------------------------------------
    # EDA: skewness, correlations, data quality
    # ------------------------------------------------------------------
    print("\n--- EDA ---")
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        s = cleaned[col].dropna()
        skew_rows.append({
            "variable": col,
            "skew_before_log": float(s.skew()),
            "skew_after_log": float(np.log(s).skew()),
        })
    skew_df = pd.DataFrame(skew_rows)
    print("Skewness before/after log transform:")
    print(skew_df.round(4).to_string(index=False))

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    corr_with_delivery = (cleaned[numeric_cols].corr()["delivery_time_min"]
                          .drop(labels=["delivery_time_min"]))
    top3 = corr_with_delivery.reindex(
        corr_with_delivery.abs().sort_values(ascending=False).index).head(3)
    top3_df = top3.rename("correlation_with_delivery_time").reset_index()
    print("Top 3 correlations with delivery_time_min:")
    print(top3_df.round(4).to_string(index=False))

    n_raw_cells = len(raw) * len(MISSING_COLS)
    n_clean_cells = len(cleaned) * len(MISSING_COLS)
    dq = {
        "accuracy": (
            "rows breaking a validity rule (items == 0 or distance_km < 0)",
            f"{before['items_zero'] + before['distance_negative']} of {len(raw)} raw rows",
            "0 of 11,960 cleaned rows (the 40 impossible rows were removed at step 4)",
        ),
        "consistency": (
            "distinct city spellings / weather values / value formats",
            f"{before['city_variants']} city spellings; weather values {before['weather_values']}; "
            f"{before['value_as_text']} values stored as 'INR ...' text; "
            f"timestamps in 2 formats ({before['ts_iso_format']} ISO, {before['ts_slash_format']} dd/mm/YYYY)",
            "5 cities only (Bengaluru, Mumbai, Delhi, Hyderabad, Pune); weather in "
            "{clear, rain, heavy_rain} plus true missing; order_value_inr numeric float; "
            "order_ts a single parsed datetime column",
        ),
        "completeness": (
            "missing cells across distance_km, prep_time_min, rider_load, weather",
            f"{before['missing_cells']} of {n_raw_cells} cells missing as loaded "
            f"({before['missing_cells'] / n_raw_cells * 100:.2f}%) — understated, because the 240 "
            "text 'NA' weather values only become missing at step 2 (missing = 1,440 after step 2)",
            f"1,437 of {n_clean_cells} cells missing ({1437 / n_clean_cells * 100:.2f}%), left in "
            "train/test on purpose; the imputed train/test files have 0 missing cells",
        ),
        "timeliness": (
            "order timestamps inside the Jan-Apr 2026 study window and parseable",
            "stored as text in two formats; not comparable as dates until parsed",
            f"100% parsed with the two explicit format strings; range "
            f"{cleaned['order_ts'].min()} to {cleaned['order_ts'].max()}, all inside "
            "2026-01-01 to 2026-04-30 23:59",
        ),
    }
    for dim, (measure, b, a) in dq.items():
        print(f"[data quality: {dim}] measured: {measure}\n  before: {b}\n  after:  {a}")

    # ------------------------------------------------------------------
    # Hypothesis tests on the IMPUTED train set (alpha = 0.05)
    # ------------------------------------------------------------------
    print("\n--- Hypothesis tests (imputed train, alpha = 0.05) ---")
    tests = {}

    # Test 1 — delivery time, clear vs rain weather.
    clear = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    shapiro_clear = stats.shapiro(clear.sample(n=500, random_state=SEED))
    shapiro_rain = stats.shapiro(rain.sample(n=500, random_state=SEED))
    print(f"Test 1 Shapiro-Wilk (500-row samples): clear W={shapiro_clear.statistic:.4f}, "
          f"p={shapiro_clear.pvalue:.4g}; rain W={shapiro_rain.statistic:.4f}, "
          f"p={shapiro_rain.pvalue:.4g}")
    if shapiro_clear.pvalue > ALPHA and shapiro_rain.pvalue > ALPHA:
        t1 = stats.ttest_ind(clear, rain)
        t1_name = "independent two-sample t-test"
    else:
        t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        t1_name = "Mann-Whitney U test"
    t1_reject = bool(t1.pvalue < ALPHA)
    tests["t1"] = {
        "name": t1_name, "stat": float(t1.statistic), "p": float(t1.pvalue),
        "reject": t1_reject, "clear_n": int(len(clear)), "rain_n": int(len(rain)),
        "clear_mean": float(clear.mean()), "rain_mean": float(rain.mean()),
        "shapiro_clear_p": float(shapiro_clear.pvalue),
        "shapiro_rain_p": float(shapiro_rain.pvalue),
    }
    print(f"Test 1 ({t1_name}): statistic={t1.statistic:.4f}, p={t1.pvalue:.4g} -> "
          f"{'REJECT' if t1_reject else 'FAIL TO REJECT'} H0 "
          f"(clear mean {clear.mean():.2f} min, n={len(clear)}; rain mean {rain.mean():.2f} min, n={len(rain)})")

    # Test 2 — delivery time across the 5 cities.
    city_groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"] for c in cities]
    city_shapiro_p = {}
    for c, g in zip(cities, city_groups):
        city_shapiro_p[c] = float(stats.shapiro(g.sample(n=500, random_state=SEED)).pvalue)
    print(f"Test 2 Shapiro-Wilk p-values per city (500-row samples): "
          + ", ".join(f"{c}={p:.4g}" for c, p in city_shapiro_p.items()))
    if all(p > ALPHA for p in city_shapiro_p.values()):
        t2 = stats.f_oneway(*city_groups)
        t2_name = "one-way ANOVA"
    else:
        t2 = stats.kruskal(*city_groups)
        t2_name = "Kruskal-Wallis H test"
    t2_reject = bool(t2.pvalue < ALPHA)
    city_means = train_imp.groupby("city")["delivery_time_min"].mean().reindex(cities)
    tests["t2"] = {"name": t2_name, "stat": float(t2.statistic), "p": float(t2.pvalue),
                   "reject": t2_reject, "shapiro": city_shapiro_p, "means": city_means}
    print(f"Test 2 ({t2_name}): statistic={t2.statistic:.4f}, p={t2.pvalue:.4g} -> "
          f"{'REJECT' if t2_reject else 'FAIL TO REJECT'} H0")
    print("Mean delivery time by city (imputed train):")
    print(city_means.round(4).to_string())

    # Test 3 — payment_mode vs cancelled (chi-square).
    observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2, chi_p, dof, expected_arr = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected_arr, index=observed.index, columns=observed.columns)
    t3_reject = bool(chi_p < ALPHA)
    tests["t3"] = {"chi2": float(chi2), "p": float(chi_p), "dof": int(dof), "reject": t3_reject}
    print(f"Test 3 (chi-square): chi2={chi2:.4f}, dof={dof}, p={chi_p:.4g} -> "
          f"{'REJECT' if t3_reject else 'FAIL TO REJECT'} H0")
    print("Observed counts (payment_mode x cancelled):")
    print(observed.to_string())
    print("Expected counts under H0:")
    print(expected.round(2).to_string())

    # Test 4 — 95% confidence interval for mean delivery time.
    x = train_imp["delivery_time_min"]
    xbar, s, n = float(x.mean()), float(x.std(ddof=1)), int(len(x))
    half = 1.96 * s / np.sqrt(n)
    ci_low, ci_high = xbar - half, xbar + half
    tests["t4"] = {"mean": xbar, "sd": s, "n": n, "half": float(half),
                   "low": float(ci_low), "high": float(ci_high)}
    print(f"Test 4 (95% CI): mean={xbar:.4f}, sd={s:.4f}, n={n}, "
          f"margin=1.96*s/sqrt(n)={half:.4f}, CI=({ci_low:.4f}, {ci_high:.4f})")

    # ------------------------------------------------------------------
    # Write the report — every number below comes from the objects above
    # ------------------------------------------------------------------
    t1, t2, t3, t4 = tests["t1"], tests["t2"], tests["t3"], tests["t4"]
    decision1 = ("reject" if t1["reject"] else "fail to reject")
    decision2 = ("reject" if t2["reject"] else "fail to reject")
    decision3 = ("reject" if t3["reject"] else "fail to reject")

    pct_table = pct_check.reset_index().rename(columns={"index": "city"})
    mean_check = pd.DataFrame({
        "city": cities,
    })
    for w in weathers:
        mean_check[f"pandas_{w}"] = [pd_mean.loc[c, w] for c in cities]
        mean_check[f"numpy_{w}"] = [np_mean.loc[c, w] for c in cities]
        mean_check[f"abs_diff_{w}"] = [mean_diff.loc[c, w] for c in cities]

    impute_rows = "\n".join(
        f"| {col} | {kind} | {val if kind == 'train mode' else fmt(float(val), 4)} |"
        for col, (kind, val) in impute_values.items()
    )

    dq_rows = "\n".join(
        f"| {dim} | {measure} | {b} | {a} |" for dim, (measure, b, a) in dq.items()
    )

    report = f"""# Part A — Data Audit: Data Foundation and Statistical Audit

All numbers in this report are printed by `scripts/partA_data_audit.py`
(run from the repository root with `PYTHONPATH=. python scripts/partA_data_audit.py`,
seed {SEED} everywhere). Environment: python {platform.python_version()},
pandas {pd.__version__}, numpy {np.__version__}, scipy {scipy.__version__},
scikit-learn {sklearn.__version__}.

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

{md_table(log_df, index=False)}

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
11,960 cleaned orders, stratified on `cancelled`, seed {SEED}.

| set | rows | cancelled | cancelled % | missing cells (4 audited columns) |
|---|---|---|---|---|
| train | {len(train)} | {int(train['cancelled'].sum())} | {train['cancelled'].mean() * 100:.2f} | {int(train[MISSING_COLS].isna().sum().sum())} |
| test | {len(test)} | {int(test['cancelled'].sum())} | {test['cancelled'].mean() * 100:.2f} | {int(test[MISSING_COLS].isna().sum().sum())} |

Saved as `data/train.csv` and `data/test.csv`. Both keep their missing values;
imputation produces separate files (section 3).

## 3. Outlier flagging and imputation

Outliers were flagged, never removed. IQR fences for `order_value_inr` were
fitted on the TRAINING split only (Q1 = {fmt(fences['q1'], 2)}, Q3 = {fmt(fences['q3'], 2)},
IQR = {fmt(fences['iqr'], 2)}), giving fences [{fmt(fences['lower'], 2)}, {fmt(fences['upper'], 2)}].
`src.cleaning.flag_outliers` applies those train-fitted fences to each split:
{n_out_train} of {len(train)} train orders ({n_out_train / len(train) * 100:.2f}%) and {n_out_test} of
{len(test)} test orders ({n_out_test / len(test) * 100:.2f}%) carry `is_value_outlier = True`.
These are the deliberately injected high-value orders; they stay in the data
for Part C's anomaly work.

Imputation (`src.cleaning.impute_train_test`) uses training statistics only,
so nothing about the test set leaks into the filled values:

| column | imputation rule | value used |
|---|---|---|
{impute_rows}

The results are saved as `data/train_imputed.csv` and `data/test_imputed.csv`
and contain zero missing values (asserted in the script).

## 4. Merge validation

The imputed train set was left-joined with `restaurants.csv` on
`restaurant_id` (indicator `_merge_restaurant`) and with `customers.csv` on
`customer_id` (indicator `_merge_customer`). Every train row matched:
`_merge_restaurant` counts {rest_counts} and `_merge_customer` counts {cust_counts},
with no `left_only` rows in either join (asserted in the script), and the
merged frame still has {len(merged)} rows — the joins added reference columns
without dropping or duplicating a single order.

## 5. pandas groupby vs NumPy cross-checks

Two aggregations were computed twice on the cleaned orders: once with pandas
`groupby`, and once with NumPy boolean masks (loops run over the 5 cities /
15 city×weather cells, never over rows). They must agree within 1e-6.

Percentage of orders with `delivery_time_min > 60`, by city:

{md_table(pct_table, index=False)}

Mean `delivery_time_min` by city × weather (missing weather excluded, so the
table is 5 × 3):

{md_table(mean_check, index=False)}

Maximum absolute difference across the 15 cells: {mean_diff.max().max():.3e} —
both cross-checks pass the 1e-6 tolerance.

## 6. Exploratory analysis

Skewness of the two money/time variables, before and after a log transform
(computed on the cleaned orders):

{md_table(skew_df, index=False)}

`order_value_inr` is strongly right-skewed and the log transform removes most
of that skew; `delivery_time_min` is only mildly skewed and the log transform
slightly over-corrects it. The strong skew of order value matters later: it
is why Part C's z-score anomaly rule is expected to struggle (masking).

Strongest correlations with `delivery_time_min` (Pearson, cleaned orders):

{md_table(top3_df, index=False)}

## 7. Data quality

| dimension | what was measured | before cleaning | after cleaning |
|---|---|---|---|
{dq_rows}

## 8. Hypothesis tests (imputed train set, alpha = 0.05)

### Test 1 — Does delivery time differ between clear and rain weather?

- H0: delivery times for clear-weather and rain-weather orders come from the
  same distribution (no systematic difference).
- H1: the two distributions differ.
- Normality check: Shapiro-Wilk on 500-row samples gave p = {t1['shapiro_clear_p']:.4g}
  (clear) and p = {t1['shapiro_rain_p']:.4g} (rain), so the test used was the
  **{t1['name']}** (statistic = {t1['stat']:.4f}, p = {t1['p']:.4g}).
- Decision: **{decision1} H0** at alpha = 0.05. In business language: average
  delivery time was {t1['clear_mean']:.2f} minutes over {t1['clear_n']} clear-weather orders and
  {t1['rain_mean']:.2f} minutes over {t1['rain_n']} rain orders in the training data, and the test
  {'confirms this gap is real rather than sampling noise — rain genuinely slows deliveries, so ETAs and rider planning should treat rainy orders as slower' if t1['reject'] else 'does not give us enough evidence that rain changes delivery time, so we should not promise customers different ETAs for rain on this evidence alone'}.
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
  {', '.join(f'{c} p = {p:.4g}' for c, p in t2['shapiro'].items())}, so the test
  used was the **{t2['name']}** (statistic = {t2['stat']:.4f}, p = {t2['p']:.4g}).
- Decision: **{decision2} H0** at alpha = 0.05. Mean delivery times by city
  (minutes): {', '.join(f'{c} {v:.2f}' for c, v in t2['means'].items())}. In business
  language: {'where a customer orders from is associated with how long delivery takes, so city-level operations (rider supply, restaurant density) deserve separate attention rather than one national average' if t2['reject'] else 'the city-to-city differences we see are small enough to be sampling noise, so a single national delivery model is a reasonable starting point'}.

### Test 3 — Is payment mode associated with cancellation?

- H0: `payment_mode` and `cancelled` are independent.
- H1: `payment_mode` and `cancelled` are associated.
- Chi-square test of independence: chi2 = {t3['chi2']:.4f}, degrees of freedom
  = {t3['dof']}, p = {t3['p']:.4g}. Decision: **{decision3} H0** at alpha = 0.05.
  In business language: {'the way a customer pays is statistically associated with whether the order is cancelled, which makes payment mode a useful signal for the cancellation-risk work in Part B' if t3['reject'] else 'we found no reliable evidence that how a customer pays has anything to do with cancelling, so payment mode should not be treated as a cancellation signal on this evidence'}.

Observed counts (rows = payment mode, columns = cancelled):

{md_table(observed)}

Expected counts under H0 (independence):

{md_table(expected)}

Note: an association here would NOT prove that the payment mode *causes*
cancellations. Both could be driven by something else (for example, the kind
of customer or order that chooses cash on delivery may differ in other ways),
and association alone never establishes causation.

### Test 4 — 95% confidence interval for mean delivery time

Using x-bar ± 1.96 * s / sqrt(n) on the {t4['n']} imputed training orders:
mean = {t4['mean']:.4f} minutes, s = {t4['sd']:.4f}, margin = {t4['half']:.4f}, so the 95%
confidence interval is **({t4['low']:.4f}, {t4['high']:.4f}) minutes**.

Interpretation: the interval was built by a procedure that captures the true
average delivery time in 95% of repeated samples; in plain terms, we are 95%
confident the true mean delivery time for orders like these lies between
{t4['low']:.2f} and {t4['high']:.2f} minutes. It is a statement about where the *average*
sits, not a promise that 95% of individual deliveries fall inside it —
individual orders vary far more widely than the mean does.

## 9. Files produced

- `data/train.csv`, `data/test.csv` — cleaned split, missing values kept.
- `data/train_imputed.csv`, `data/test_imputed.csv` — same split, outliers
  flagged with `is_value_outlier`, missing values imputed from train only.
"""

    with open("reports/partA_data_audit.md", "w") as fh:
        fh.write(report)
    print("\nReport written to reports/partA_data_audit.md")
    print("PART A AUDIT COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
