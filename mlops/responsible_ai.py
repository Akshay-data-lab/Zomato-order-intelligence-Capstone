"""Part E task 6 — responsible AI: fairness, segment metrics, oversight.

This module computes every number quoted in the responsible-AI
section of ``reports/partE_serving_and_responsible_ai.md`` and in the
two model cards (``docs/model_card_eta.md`` and
``docs/model_card_cancel_risk.md``):

- **Fairness by city** for the served cancellation-risk model at the
  chosen threshold 0.10 on ``data/test.csv``: per city the number of
  orders, the number of actual cancellations (positives), the number
  flagged, the selection rate (share flagged), the true-positive
  rate, the false-positive rate and precision; then the demographic
  parity difference (highest minus lowest selection rate), the
  equal-opportunity difference (highest minus lowest true-positive
  rate) and the selection ratio (lowest selection rate divided by
  highest; below 0.80 is flagged, the four-fifths rule).
- **Segment metrics** for both served models (ETA error by city,
  distance band and weather; cancellation metrics by city, payment
  mode and weather) so the model cards can quote overall and
  by-segment performance from one run.
- **Human-oversight bands** for cancel risk. The band edges come
  from the Part B Stage 2 cost logic: a missed cancellation costs
  120 INR and a false alarm 15 INR, so flagging breaks even at
  p = 15 / (120 + 15) = 0.111..., and the out-of-fold sweep chose
  the nearby threshold 0.10. Below 0.10 no action is taken; from
  0.10 to below 0.30 a proactive confirmation message is sent; at
  0.30 and above a human support call is made, because there the
  expected cost of a miss (0.30 x 120 = 36 INR) is 2.4 times the
  15 INR false-alarm cost, which is where expensive human time is
  concentrated. Volumes per 1,000 orders and the cost implication
  under the same 120/15 cost model are computed from the test set.
  The 0.30 edge is a policy choice derived from that cost ratio,
  not a swept optimum: a real deployment must re-derive it from
  the measured cost and effectiveness of a support call.
- **Privacy inventory**: every column of every generated data file
  (the six CSV files by column, the two JSON files by key) plus the
  derived files, printed so the privacy classification table in the
  report can be checked for completeness against the files on disk.

Run from the repository root:

    PYTHONPATH=. python -m mlops.responsible_ai
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

#: Part B Stage 2 costs, INR: a missed cancellation and a false alarm.
COST_FN_INR = 120.0
COST_FP_INR = 15.0

#: Human-oversight band edges (see module docstring for derivation).
MESSAGE_THRESHOLD = 0.10
CALL_THRESHOLD = 0.30

#: The six generated CSV files and two generated JSON files.
GENERATED_CSVS = [
    "restaurants.csv",
    "customers.csv",
    "orders.csv",
    "anomaly_truth.csv",
    "interactions.csv",
    "tickets.csv",
]
GENERATED_JSONS = ["help_center.json", "golden_set.json"]
#: Derived files written by later parts, inventoried so that no
#: column is silently omitted from the privacy table.
DERIVED_CSVS = ["train.csv", "test.csv", "train_imputed.csv",
                "test_imputed.csv"]
DERIVED_JSONS = ["oos_questions.json"]


def confusion(y_true, flagged):
    """TP, FP, FN, TN for a boolean flag array."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged, dtype=bool)
    return {
        "tp": int((flagged & (y_true == 1)).sum()),
        "fp": int((flagged & (y_true == 0)).sum()),
        "fn": int((~flagged & (y_true == 1)).sum()),
        "tn": int((~flagged & (y_true == 0)).sum()),
    }


def rate(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def fairness_table(test, probability, threshold):
    """Per-city fairness rows at the chosen threshold."""
    flagged = probability >= threshold
    rows = []
    for city in sorted(test["city"].unique()):
        mask = (test["city"] == city).to_numpy()
        y_city = test.loc[mask, "cancelled"].to_numpy()
        cells = confusion(y_city, flagged[mask])
        orders = int(mask.sum())
        positives = int(y_city.sum())
        flagged_count = cells["tp"] + cells["fp"]
        rows.append({
            "city": city,
            "orders": orders,
            "positives": positives,
            "flagged": flagged_count,
            "selection_rate": rate(flagged_count, orders),
            "true_positive_rate": rate(cells["tp"], positives),
            "false_positive_rate": rate(
                cells["fp"], cells["fp"] + cells["tn"]),
            "precision": rate(cells["tp"], flagged_count),
            **cells,
        })
    return rows


def segment_cancel_rows(test, probability, threshold, column):
    """Cancellation metrics per value of ``column`` (missing kept)."""
    flagged = probability >= threshold
    values = test[column].fillna("missing")
    rows = []
    for value in sorted(values.unique()):
        mask = (values == value).to_numpy()
        y_segment = test.loc[mask, "cancelled"].to_numpy()
        cells = confusion(y_segment, flagged[mask])
        flagged_count = cells["tp"] + cells["fp"]
        rows.append({
            "segment": value,
            "orders": int(mask.sum()),
            "positives": int(y_segment.sum()),
            "selection_rate": rate(flagged_count, int(mask.sum())),
            "true_positive_rate": rate(cells["tp"], int(y_segment.sum())),
            "false_positive_rate": rate(
                cells["fp"], cells["fp"] + cells["tn"]),
            "precision": rate(cells["tp"], flagged_count),
            "pr_auc": float(average_precision_score(
                y_segment, probability[mask])),
        })
    return rows


def segment_eta_rows(test, eta_prediction, labels):
    """ETA RMSE / MAE / mean residual per segment label."""
    residual = test["delivery_time_min"].to_numpy() - eta_prediction
    rows = []
    for value in sorted(pd.Series(labels).unique()):
        mask = (pd.Series(labels).to_numpy() == value)
        rows.append({
            "segment": value,
            "orders": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean(residual[mask] ** 2))),
            "mae": float(np.mean(np.abs(residual[mask]))),
            "mean_residual": float(np.mean(residual[mask])),
        })
    return rows


def oversight_bands(test, probability):
    """Three cancel-risk bands with volumes and cost per 1,000 orders.

    Cost uses the Part B Stage 2 accounting only: inside the
    no-action band a cancellation is a false negative (120 INR);
    inside the two action bands a flagged order that does not
    cancel is a false positive (15 INR). It is the cost of the
    flagging policy, not a claim about how many cancellations a
    message or a call would prevent.
    """
    y_true = test["cancelled"].to_numpy()
    definitions = [
        ("p < 0.10", "no action", probability < MESSAGE_THRESHOLD),
        ("0.10 <= p < 0.30", "proactive confirmation message",
         (probability >= MESSAGE_THRESHOLD)
         & (probability < CALL_THRESHOLD)),
        ("p >= 0.30", "human support call",
         probability >= CALL_THRESHOLD),
    ]
    rows = []
    for band, action, mask in definitions:
        orders = int(mask.sum())
        positives = int(y_true[mask].sum())
        false_alarms = orders - positives if action != "no action" else 0
        missed = positives if action == "no action" else 0
        cost_inr = missed * COST_FN_INR + false_alarms * COST_FP_INR
        rows.append({
            "band": band,
            "action": action,
            "orders": orders,
            "positives": positives,
            "orders_per_1000": orders / len(test) * 1000,
            "positives_per_1000": positives / len(test) * 1000,
            "false_alarms_per_1000": false_alarms / len(test) * 1000,
            "cost_per_1000_inr": cost_inr / len(test) * 1000,
            "cancellation_share": rate(positives, orders),
        })
    return rows


def privacy_inventory():
    """Columns/keys of every generated and derived data file."""
    inventory = []
    for name in GENERATED_CSVS + DERIVED_CSVS:
        frame = pd.read_csv(ROOT / "data" / name, nrows=0)
        inventory.append((name, list(frame.columns)))
    for name in GENERATED_JSONS + DERIVED_JSONS:
        records = json.loads((ROOT / "data" / name).read_text())
        keys = sorted({key for record in records for key in record})
        inventory.append((name, keys))
    return inventory


def main():
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    threshold_payload = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text())
    threshold = float(threshold_payload["threshold"])
    eta_pipeline = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(
        ROOT / "models" / "cancel_pipeline.joblib")

    print(f"seed: {SEED}")
    print(f"train: data/train.csv ({len(train)} rows, "
          f"{int(train['cancelled'].sum())} cancelled, "
          f"positive rate {train['cancelled'].mean():.4f})")
    print(f"test: data/test.csv ({len(test)} rows, "
          f"{int(test['cancelled'].sum())} cancelled, "
          f"positive rate {test['cancelled'].mean():.4f})")
    print(f"cancel threshold: {threshold:.2f} "
          f"(models/cancel_threshold.json; cost_fn "
          f"{threshold_payload['cost_fn_inr']:.0f} INR, cost_fp "
          f"{threshold_payload['cost_fp_inr']:.0f} INR)")
    print(f"ETA model: {eta_pipeline.named_steps['model']!r}")
    print(f"cancel model: {cancel_pipeline.named_steps['model']!r}")
    print(f"numeric features ({len(NUMERIC_FEATURES)}): "
          f"{NUMERIC_FEATURES}")
    print(f"categorical features ({len(CATEGORICAL_FEATURES)}): "
          f"{CATEGORICAL_FEATURES}")

    probability = cancel_pipeline.predict_proba(test)[:, 1]
    eta_prediction = eta_pipeline.predict(test)
    y_true = test["cancelled"].to_numpy()
    flagged = probability >= threshold
    cells = confusion(y_true, flagged)
    precision = rate(cells["tp"], cells["tp"] + cells["fp"])
    recall = rate(cells["tp"], cells["tp"] + cells["fn"])
    f1 = 2 * precision * recall / (precision + recall)
    cost_per_1000 = ((COST_FN_INR * cells["fn"]
                      + COST_FP_INR * cells["fp"]) / len(test) * 1000)
    print("\ncancel-risk overall on test at threshold "
          f"{threshold:.2f}: TP={cells['tp']} FP={cells['fp']} "
          f"FN={cells['fn']} TN={cells['tn']}, "
          f"precision {precision:.4f}, recall {recall:.4f}, "
          f"F1 {f1:.4f}, PR-AUC "
          f"{average_precision_score(y_true, probability):.4f}, "
          f"ROC-AUC {roc_auc_score(y_true, probability):.4f}, "
          f"cost {cost_per_1000:.2f} INR per 1,000 orders")

    # --- Fairness by city -------------------------------------------
    rows = fairness_table(test, probability, threshold)
    print(f"\nfairness by city at threshold {threshold:.2f} "
          f"(test set, {len(test)} orders):")
    print("| city | orders | positives | flagged | selection rate "
          "| true-positive rate | false-positive rate | precision |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(f"| {row['city']} | {row['orders']} | "
              f"{row['positives']} | {row['flagged']} | "
              f"{row['selection_rate']:.4f} | "
              f"{row['true_positive_rate']:.4f} | "
              f"{row['false_positive_rate']:.4f} | "
              f"{row['precision']:.4f} |")
    selection = {row["city"]: row["selection_rate"] for row in rows}
    tpr = {row["city"]: row["true_positive_rate"] for row in rows}
    parity_difference = max(selection.values()) - min(selection.values())
    opportunity_difference = max(tpr.values()) - min(tpr.values())
    selection_ratio = min(selection.values()) / max(selection.values())
    lowest_city = min(selection, key=selection.get)
    highest_city = max(selection, key=selection.get)
    lowest_tpr_city = min(tpr, key=tpr.get)
    highest_tpr_city = max(tpr, key=tpr.get)
    positives = [row["positives"] for row in rows]
    print(f"demographic parity difference: {parity_difference:.4f} "
          f"(highest selection rate {highest_city} "
          f"{max(selection.values()):.4f} minus lowest {lowest_city} "
          f"{min(selection.values()):.4f})")
    print(f"equal-opportunity difference: {opportunity_difference:.4f} "
          f"(highest true-positive rate {highest_tpr_city} "
          f"{max(tpr.values()):.4f} minus lowest {lowest_tpr_city} "
          f"{min(tpr.values()):.4f})")
    print(f"selection ratio: {selection_ratio:.4f} "
          f"(lowest {lowest_city} {min(selection.values()):.4f} / "
          f"highest {highest_city} {max(selection.values()):.4f}); "
          f"below 0.80 is flagged: "
          f"{'FLAGGED' if selection_ratio < 0.80 else 'not flagged'}")
    print(f"positives per city range from {min(positives)} to "
          f"{max(positives)}, so one more or fewer caught "
          f"cancellation moves a city's true-positive rate by "
          f"{1 / max(positives):.4f} to {1 / min(positives):.4f}")

    # --- Segment metrics for the model cards ------------------------
    residual = test["delivery_time_min"].to_numpy() - eta_prediction
    baseline_rmse = float(np.sqrt(np.mean(
        (test["delivery_time_min"] - train["delivery_time_min"].mean())
        ** 2)))
    eta_rmse = float(np.sqrt(np.mean(residual ** 2)))
    print(f"\nETA overall on test: RMSE {eta_rmse:.4f} minutes, "
          f"MAE {np.mean(np.abs(residual)):.4f} minutes, "
          f"mean residual {np.mean(residual):.4f} minutes, "
          f"train-mean baseline RMSE {baseline_rmse:.4f} minutes, "
          f"{(1 - eta_rmse / baseline_rmse) * 100:.2f}% below baseline")
    distance_band = pd.cut(
        test["distance_km"], bins=[-np.inf, 2.0, 5.0, np.inf],
        labels=["short (<= 2 km)", "medium (2-5 km)", "long (> 5 km)"],
    ).astype(object)
    distance_band = distance_band.where(
        test["distance_km"].notna(), "distance missing")
    for title, labels in [
            ("ETA by city", test["city"]),
            ("ETA by distance band", distance_band),
            ("ETA by weather", test["weather"].fillna("missing"))]:
        print(f"\n{title}:")
        print("| segment | orders | RMSE (min) | MAE (min) "
              "| mean residual (min) |")
        print("|---|---:|---:|---:|---:|")
        for row in segment_eta_rows(test, eta_prediction, labels):
            print(f"| {row['segment']} | {row['orders']} | "
                  f"{row['rmse']:.4f} | {row['mae']:.4f} | "
                  f"{row['mean_residual']:.4f} |")
    for column in ["payment_mode", "weather"]:
        print(f"\ncancel-risk by {column} at threshold "
              f"{threshold:.2f}:")
        print("| segment | orders | positives | selection rate "
              "| true-positive rate | false-positive rate | precision "
              "| PR-AUC |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in segment_cancel_rows(
                test, probability, threshold, column):
            print(f"| {row['segment']} | {row['orders']} | "
                  f"{row['positives']} | {row['selection_rate']:.4f} | "
                  f"{row['true_positive_rate']:.4f} | "
                  f"{row['false_positive_rate']:.4f} | "
                  f"{row['precision']:.4f} | {row['pr_auc']:.4f} |")

    # --- Human-oversight bands --------------------------------------
    break_even = COST_FP_INR / (COST_FN_INR + COST_FP_INR)
    print(f"\nhuman oversight: cost_fn {COST_FN_INR:.0f} INR, "
          f"cost_fp {COST_FP_INR:.0f} INR, break-even probability "
          f"{COST_FP_INR:.0f} / ({COST_FN_INR:.0f} + "
          f"{COST_FP_INR:.0f}) = {break_even:.4f}; chosen threshold "
          f"{threshold:.2f}; call edge {CALL_THRESHOLD:.2f} where "
          f"expected miss cost {CALL_THRESHOLD:.2f} x "
          f"{COST_FN_INR:.0f} = {CALL_THRESHOLD * COST_FN_INR:.0f} "
          f"INR is {CALL_THRESHOLD * COST_FN_INR / COST_FP_INR:.1f} "
          f"times the false-alarm cost")
    bands = oversight_bands(test, probability)
    print("| cancel-risk band | action | orders in test "
          "| orders per 1,000 | cancellations per 1,000 "
          "| false alarms per 1,000 | cancellation share in band "
          "| cost per 1,000 orders (INR) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in bands:
        print(f"| {row['band']} | {row['action']} | {row['orders']} "
              f"| {row['orders_per_1000']:.2f} | "
              f"{row['positives_per_1000']:.2f} | "
              f"{row['false_alarms_per_1000']:.2f} | "
              f"{row['cancellation_share']:.4f} | "
              f"{row['cost_per_1000_inr']:.2f} |")
    print(f"band orders sum to {sum(row['orders'] for row in bands)} "
          f"of {len(test)}; band costs sum to "
          f"{sum(row['cost_per_1000_inr'] for row in bands):.2f} INR "
          f"per 1,000 orders, the overall cost at threshold "
          f"{threshold:.2f}")

    # --- Privacy inventory ------------------------------------------
    inventory = privacy_inventory()
    print("\nprivacy inventory (every column/key the privacy table "
          "must classify):")
    for name, columns in inventory:
        print(f"data/{name}: {len(columns)} columns/keys: {columns}")
    generated_columns = sum(
        len(columns) for name, columns in inventory
        if name in GENERATED_CSVS + GENERATED_JSONS)
    print(f"generated files: {len(GENERATED_CSVS)} CSV + "
          f"{len(GENERATED_JSONS)} JSON, {generated_columns} "
          f"columns/keys in total; derived files inventoried "
          f"separately: {DERIVED_CSVS + DERIVED_JSONS}")

    # --- Assertions --------------------------------------------------
    assert threshold == MESSAGE_THRESHOLD, threshold
    assert len(rows) == 5, rows
    assert sum(row["orders"] for row in rows) == len(test)
    assert sum(row["positives"] for row in rows) == int(y_true.sum())
    assert sum(row["flagged"] for row in rows) == int(flagged.sum())
    assert cells["tp"] + cells["fn"] == int(y_true.sum())
    assert abs(parity_difference
               - (max(selection.values())
                  - min(selection.values()))) < 1e-12
    assert abs(selection_ratio
               - min(selection.values())
               / max(selection.values())) < 1e-12
    assert len(bands) == 3
    assert sum(row["orders"] for row in bands) == len(test)
    assert abs(sum(row["orders_per_1000"] for row in bands)
               - 1000.0) < 1e-9
    assert abs(sum(row["cost_per_1000_inr"] for row in bands)
               - cost_per_1000) < 1e-9
    assert [name for name, _ in inventory] == (
        GENERATED_CSVS + DERIVED_CSVS
        + GENERATED_JSONS + DERIVED_JSONS)
    assert all(columns for _, columns in inventory)
    print("\nPART E TASK 6 RESPONSIBLE AI COMPLETE — "
          "all assertions passed.")


if __name__ == "__main__":
    main()
