"""Part A cleaning utilities for the Zomato Order Intelligence capstone.

The raw orders file must be loaded exactly as the brief specifies::

    pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

``clean_orders`` then applies the four cleaning steps IN ORDER and logs the
row count and the total number of missing cells across the four audited
columns (``distance_km``, ``prep_time_min``, ``rider_load``, ``weather``)
for the raw frame and after every step.  The log of the most recent call is
available as ``LAST_CLEANING_LOG`` (a list of dicts with keys ``stage``,
``rows`` and ``missing_cells``).
"""

import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# Log of the most recent clean_orders() call.
LAST_CLEANING_LOG = []


def _missing_cells(df):
    """Total missing cells across the four audited columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, stage, df):
    entry = {"stage": stage, "rows": int(len(df)), "missing_cells": _missing_cells(df)}
    log.append(entry)
    print(f"[clean_orders] {stage}: rows={entry['rows']}, "
          f"missing_cells={entry['missing_cells']}")
    return entry


def _parse_order_ts(series):
    """Parse order timestamps using the two explicit format strings.

    Each value is parsed with ``%Y-%m-%d %H:%M`` first and, where that
    fails, with ``%d/%m/%Y %H:%M``.  ``format="mixed"`` is deliberately
    NOT used (in pandas 3.x it can swap day/month on some values).
    """
    parsed = pd.to_datetime(series, format="%Y-%m-%d %H:%M", errors="coerce")
    still_missing = parsed.isna()
    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(
            series.loc[still_missing], format="%d/%m/%Y %H:%M", errors="coerce"
        )
    return parsed


def _parse_order_value(series):
    """Convert order values such as ``"INR 1,240"`` (text) to float."""
    if series.dtype == object:
        cleaned = (
            series.astype(str)
            .str.replace("INR", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def clean_orders(df):
    """Clean the raw orders frame with the four brief steps, in order.

    Steps:
        1. Remove exact duplicate rows, keeping the first occurrence.
        2. Standardise strings: strip whitespace, city to title case,
           ``"Bangalore"`` -> ``"Bengaluru"``, and the text ``"NA"`` in
           ``weather`` becomes a true missing value (the missing-cell
           count rises at this step).
        3. Correct types: ``order_value_inr`` to float, ``order_ts``
           parsed with the two explicit datetime format strings.
        4. Remove impossible rows: ``items == 0`` or ``distance_km < 0``.
           Remaining missing values are left in place, and the extremes
           of ``order_value_inr`` / ``items`` are NOT altered (they are
           needed later, e.g. Part C anomaly work).

    Returns the cleaned DataFrame.  The cleaning log is stored in the
    module-level ``LAST_CLEANING_LOG`` list.
    """
    global LAST_CLEANING_LOG
    log = []
    out = df.copy()

    _log(log, "raw", out)

    # Step 1 — remove exact duplicates, keeping the first occurrence.
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "step1_dedupe", out)

    # Step 2 — standardise strings.
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace({"NA": np.nan})
    _log(log, "step2_standardise", out)

    # Step 3 — correct types.
    out["order_value_inr"] = _parse_order_value(out["order_value_inr"])
    out["order_ts"] = _parse_order_ts(out["order_ts"])
    _log(log, "step3_correct_types", out)

    # Step 4 — remove impossible rows (missing distance is kept: the
    # comparison with NaN is False, so those rows survive).
    impossible = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out.loc[~impossible].reset_index(drop=True)
    _log(log, "step4_remove_impossible", out)

    LAST_CLEANING_LOG = log
    return out


def get_cleaning_log():
    """Return the cleaning log produced by the last clean_orders() call."""
    return list(LAST_CLEANING_LOG)


def compute_iqr_fences(train_series):
    """IQR fences for ``order_value_inr`` fitted on the TRAINING data only.

    Returns a dict with q1, q3, iqr, lower and upper fences.
    """
    q1 = float(train_series.quantile(0.25))
    q3 = float(train_series.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower": float(q1 - 1.5 * iqr),
        "upper": float(q3 + 1.5 * iqr),
    }


def flag_outliers(df, fences=None):
    """Add an ``is_value_outlier`` column using IQR fences on order value.

    ``fences`` must come from :func:`compute_iqr_fences` fitted on the
    training split only, so no information from the frame being flagged
    leaks into the fences.  If ``fences`` is None the fences are computed
    from ``df`` itself — only correct when ``df`` IS the training split.
    Rows are kept; they are only flagged.
    """
    if fences is None:
        fences = compute_iqr_fences(df["order_value_inr"])
    out = df.copy()
    out["is_value_outlier"] = (
        (out["order_value_inr"] < fences["lower"])
        | (out["order_value_inr"] > fences["upper"])
    )
    return out


def impute_train_test(train, test):
    """Impute missing values in train and test using TRAIN statistics only.

    Numeric columns are filled with the training median and categorical
    columns with the training mode, so no test-set information leaks into
    the imputation values.  Returns ``(train_imputed, test_imputed)``.
    """
    train_imp = train.copy()
    test_imp = test.copy()
    for col in train.columns:
        if train[col].isna().any() or test[col].isna().any():
            if pd.api.types.is_numeric_dtype(train[col]):
                fill_value = train[col].median()
            else:
                fill_value = train[col].mode(dropna=True).iloc[0]
            train_imp[col] = train_imp[col].fillna(fill_value)
            test_imp[col] = test_imp[col].fillna(fill_value)
    return train_imp, test_imp
