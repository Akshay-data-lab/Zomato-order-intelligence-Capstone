"""Part E task 5 — drift detection (KS test and Population Stability Index).

For each of six numeric inputs — ``items``, ``order_value_inr``,
``distance_km``, ``prep_time_min``, ``rider_load``, ``promo_used``
(missing values ignored) — this module computes, against the
reference ``data/train.csv``:

- the two-sample Kolmogorov-Smirnov test (statistic and p-value);
- the Population Stability Index over 10 bins whose edges are the
  reference quantiles, with 1e-4 added to empty bins:
  ``PSI = sum over bins of (actual share - expected share)
  * ln(actual share / expected share)``.

``prep_time_min`` and ``rider_load`` are excluded from the model by
the Part B leakage register (neither is known when the ETA is
shown), but they are still monitored as data inputs and marked
"not a model feature" in every table: drift in an excluded input
is an early warning about the data pipeline even though the model
never sees it.

Features with few distinct values (``items``, ``rider_load``,
``promo_used``) have coinciding quantile edges; duplicate edges are
dropped and the actual number of bins used is reported for every
feature. ``promo_used`` collapses to a single bin, whose PSI is 0
by definition (both shares are 1). Values outside the reference
range fall into the outermost bins.

For ``weather`` PSI is computed over its four categories ``clear``,
``rain``, ``heavy_rain`` and ``missing`` — missing is its own
category (193 of 9,568 reference training rows and 46 of 2,392
test rows have missing weather), so a rising missing rate is
itself visible as drift.

Two comparisons are reported: (a) ``data/test.csv`` as it is, and
(b) a shifted copy of the test set in which ``distance_km`` is
increased by 4 and rows of every other weather value, including
missing, are relabelled ``heavy_rain`` (random choice, seed 42)
until ``heavy_rain`` makes up exactly 25 percent of the rows,
rounded to the nearest whole row (598 of 2,392; 184 already are,
so 414 rows are relabelled). Each feature is flagged no drift
(PSI below 0.1), monitor (0.1 to 0.2) or significant drift (above
0.2).

Retraining rule: if any model feature shows significant drift
(PSI above 0.2), or two or more features sit in the monitor band
for two consecutive weekly checks, the team retrains on the most
recent window, re-runs the Part E release gates, and only promotes
the new model if it passes them and beats the served model on the
drifted window. A single monitor-band feature triggers investigation
of the data pipeline first, not an automatic retrain, because
retraining on a broken feed would bake the fault into the model.

Run from the repository root:

    PYTHONPATH=. python -m mlops.drift
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent

#: The six numeric inputs monitored in every case, in brief order.
NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

#: Monitored inputs the model does not use (Part B leakage register).
NOT_MODEL_FEATURES = {"prep_time_min", "rider_load"}

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]

EPSILON = 1e-4
SEED = 42


def psi_from_shares(expected_shares, actual_shares):
    """PSI from bin shares, adding 1e-4 to empty bins."""
    expected = np.asarray(expected_shares, dtype=float)
    actual = np.asarray(actual_shares, dtype=float)
    expected = np.where(expected == 0.0, EPSILON, expected)
    actual = np.where(actual == 0.0, EPSILON, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference, actual, n_bins=10):
    """PSI of ``actual`` against ``reference`` over quantile bins.

    Bin edges are the reference quantiles; duplicate edges are
    dropped. Returns ``(psi, bins_used)``. A single remaining bin
    (``promo_used``) has PSI 0 by definition.
    """
    reference = np.asarray(reference, dtype=float)
    reference = reference[~np.isnan(reference)]
    actual = np.asarray(actual, dtype=float)
    actual = actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    bins_used = len(edges) - 1
    if bins_used <= 1:
        return 0.0, 1
    interior_edges = edges[1:-1]
    reference_bins = np.digitize(reference, interior_edges)
    actual_bins = np.digitize(actual, interior_edges)
    expected_shares = np.bincount(
        reference_bins, minlength=bins_used) / len(reference)
    actual_shares = np.bincount(
        actual_bins, minlength=bins_used) / len(actual)
    return psi_from_shares(expected_shares, actual_shares), bins_used


def weather_psi(reference_weather, actual_weather):
    """PSI over clear / rain / heavy_rain / missing (4 categories)."""
    def shares(weather):
        filled = weather.fillna("missing")
        counts = filled.value_counts()
        return np.array(
            [counts.get(category, 0) for category in WEATHER_CATEGORIES],
            dtype=float,
        ) / len(weather)

    return psi_from_shares(shares(reference_weather), shares(actual_weather))


def drift_flag(psi):
    """no drift below 0.1, monitor 0.1 to 0.2, significant above 0.2."""
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def drift_table(reference, actual):
    """One row per monitored input: bins, KS statistic/p, PSI, flag."""
    rows = []
    for column in NUMERIC_INPUTS:
        ref = reference[column].dropna()
        act = actual[column].dropna()
        ks = ks_2samp(ref, act)
        psi, bins_used = numeric_psi(ref, act)
        rows.append({
            "feature": column,
            "model_feature": column not in NOT_MODEL_FEATURES,
            "bins": bins_used,
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
            "psi": psi,
            "flag": drift_flag(psi),
        })
    psi = weather_psi(reference["weather"], actual["weather"])
    rows.append({
        "feature": "weather",
        "model_feature": True,
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": None,
        "ks_p_value": None,
        "psi": psi,
        "flag": drift_flag(psi),
    })
    return rows


def shifted_test_set(test, seed=SEED):
    """The brief's shifted copy of the test set.

    ``distance_km`` increased by 4; rows of every other weather
    value, including missing, relabelled ``heavy_rain`` (random
    choice, seed 42) until ``heavy_rain`` is exactly 25 percent
    of the rows, rounded to the nearest whole row.
    """
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target_heavy = int(round(0.25 * len(shifted)))
    already_heavy = int((shifted["weather"] == "heavy_rain").sum())
    to_relabel = target_heavy - already_heavy
    candidates = shifted.index[shifted["weather"] != "heavy_rain"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=to_relabel, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted, target_heavy, already_heavy, to_relabel


def print_table(title, rows):
    print(title)
    print("| feature | model feature | bins | KS statistic | KS p-value "
          "| PSI | flag |")
    print("|---|---|---:|---:|---:|---:|---|")
    for row in rows:
        ks_stat = ("n/a" if row["ks_statistic"] is None
                   else f"{row['ks_statistic']:.4f}")
        ks_p = ("n/a" if row["ks_p_value"] is None
                else f"{row['ks_p_value']:.4g}")
        marker = "yes" if row["model_feature"] else "not a model feature"
        print(f"| {row['feature']} | {marker} | {row['bins']} | {ks_stat} "
              f"| {ks_p} | {row['psi']:.4f} | {row['flag']} |")


def main():
    reference = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    print(f"reference: data/train.csv ({len(reference)} rows, "
          f"missing weather {int(reference['weather'].isna().sum())})")
    print(f"actual:    data/test.csv ({len(test)} rows, "
          f"missing weather {int(test['weather'].isna().sum())})")

    unshifted_rows = drift_table(reference, test)
    print_table("\n(a) train (reference) vs test (unshifted):", unshifted_rows)

    shifted, target_heavy, already_heavy, relabelled = shifted_test_set(test)
    print(f"\nshifted copy: distance_km + 4; heavy_rain target "
          f"{target_heavy} of {len(test)} rows (25%), already "
          f"{already_heavy}, relabelled {relabelled} rows of every other "
          f"weather value including missing (seed {SEED}); "
          f"heavy_rain now {int((shifted['weather'] == 'heavy_rain').sum())}, "
          f"missing weather now {int(shifted['weather'].isna().sum())}")
    shifted_rows = drift_table(reference, shifted)
    print_table("\n(b) train (reference) vs shifted test copy:", shifted_rows)

    by_feature = {row["feature"]: row for row in unshifted_rows}
    shifted_by_feature = {row["feature"]: row for row in shifted_rows}
    # promo_used collapses to a single bin, PSI 0 by definition.
    assert by_feature["promo_used"]["bins"] == 1
    assert by_feature["promo_used"]["psi"] == 0.0
    assert shifted_by_feature["promo_used"]["bins"] == 1
    assert shifted_by_feature["promo_used"]["psi"] == 0.0
    # Acceptance: shifted distance_km significant, unshifted none > 0.2.
    assert shifted_by_feature["distance_km"]["psi"] > 0.2, shifted_rows
    assert all(row["psi"] <= 0.2 for row in unshifted_rows), unshifted_rows
    print(f"\nshifted distance_km PSI "
          f"{shifted_by_feature['distance_km']['psi']:.4f} > 0.2 "
          f"(significant drift); unshifted maximum PSI "
          f"{max(row['psi'] for row in unshifted_rows):.4f} "
          f"({max(unshifted_rows, key=lambda r: r['psi'])['feature']}), "
          f"none above 0.2")
    print("Retraining rule: if any model feature shows significant drift "
          "(PSI above 0.2), or two or more features sit in the monitor "
          "band for two consecutive weekly checks, the team retrains on "
          "the most recent window, re-runs the Part E release gates, and "
          "only promotes the new model if it passes them and beats the "
          "served model on the drifted window. A single monitor-band "
          "feature triggers investigation of the data pipeline first, "
          "not an automatic retrain, because retraining on a broken "
          "feed would bake the fault into the model.")
    print("PART E TASK 5 DRIFT COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
