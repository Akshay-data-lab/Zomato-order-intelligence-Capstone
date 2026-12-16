"""Part E task 3 — release gates.

Three gates decide whether the current data and saved models may be
released. Each gate returns ``(passed, reasons)`` where ``reasons``
names every check with its measured value, pass or fail, so a
failing run says exactly what broke. The script exits non-zero if
any gate fails:

    PYTHONPATH=. python -m mlops.pipeline_gates

- **Data-quality gate** on ``data/train.csv``: no missing values
  after the pipeline's imputation, the exact expected feature
  count, a binary ``cancelled`` target, no constant feature, and a
  minority-class share of at least 5 percent. The 5 percent
  threshold is configurable (``--min-minority-share``) and relaxed
  because cancellation is a naturally rare event (about 6.5 percent
  here), so a balanced-classes rule would fail good data and force
  destructive resampling just to pass the gate.
- **Model gate**: ETA test RMSE at least 30 percent below the
  train-mean baseline; cancel-risk precision-recall AUC at least
  twice the test positive rate; predicted probabilities contain
  no NaN.
- **Output gate**: cancel-risk labels (probability at or above the
  saved threshold) are only 0 or 1, and ETA predictions are all
  positive.

A deliberately failing run feeds a copy of the training data in
which one feature column is all constant:

    python -c "import pandas as pd; d = pd.read_csv('data/train.csv'); \\
        d['items'] = 3; d.to_csv('/tmp/train_constant.csv', index=False)"
    PYTHONPATH=. python -m mlops.pipeline_gates \\
        --train /tmp/train_constant.csv   # exits 1, naming the reason
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXPECTED_FEATURE_COUNT = len(EXPECTED_FEATURES)  # 12 numeric + 5 categorical

#: Default minority-class floor for the data-quality gate.
DEFAULT_MIN_MINORITY_SHARE = 0.05


def data_quality_gate(train, eta_pipeline,
                      min_minority_share=DEFAULT_MIN_MINORITY_SHARE):
    """Check the training frame the models were (re)built from.

    ``train`` is the raw orders frame; the feature frame is built
    with the same ``build_features`` and the same training-set
    frequency counts the saved pipeline carries, and imputation is
    the saved pipeline's own preprocessing step, so the gate checks
    exactly what serving would see.
    """
    reasons = []
    passed = True

    def check(ok, reason):
        nonlocal passed
        reasons.append(("PASS" if ok else "FAIL") + f" data-quality: {reason}")
        passed = passed and ok

    freq_counts = eta_pipeline.steps[0][1].kw_args["freq_counts"]
    try:
        features = build_features(train, freq_counts)
    except Exception as error:  # missing column, bad join, ...
        check(False, f"build_features failed on the training data: {error}")
        return False, reasons

    # Exact expected feature count (and the exact feature set).
    check(
        list(features.columns) != [] and
        set(features.columns) == set(EXPECTED_FEATURES) and
        len(features.columns) == EXPECTED_FEATURE_COUNT,
        f"feature count is {len(features.columns)}, expected exactly "
        f"{EXPECTED_FEATURE_COUNT} ({len(NUMERIC_FEATURES)} numeric + "
        f"{len(CATEGORICAL_FEATURES)} categorical)",
    )

    # No missing values after the pipeline's imputation.
    preprocessed = eta_pipeline.named_steps["preprocess"].transform(features)
    missing_after = int(np.isnan(np.asarray(preprocessed, dtype=float)).sum())
    check(
        missing_after == 0,
        f"missing values after the pipeline's imputation: "
        f"{missing_after} (preprocessed shape {preprocessed.shape})",
    )

    # Binary cancelled target, both classes present.
    target_values = sorted(train["cancelled"].dropna().unique().tolist())
    check(
        set(target_values) == {0, 1},
        f"cancelled target values are {target_values}, expected binary [0, 1]",
    )

    # No constant feature.
    constant = [
        column for column in features.columns
        if features[column].nunique(dropna=True) <= 1
    ]
    check(
        not constant,
        "constant features: "
        + (", ".join(constant) if constant else "none"),
    )

    # Minority-class share at least the configured floor.
    counts = train["cancelled"].value_counts(normalize=True)
    minority_share = float(counts.min()) if len(counts) else 0.0
    check(
        minority_share >= min_minority_share,
        f"minority-class share is {minority_share:.4f}, floor is "
        f"{min_minority_share:.4f} (configurable; relaxed for a "
        f"naturally rare event)",
    )
    return passed, reasons


def model_gate(train, test, eta_pipeline, cancel_pipeline):
    """Check the saved models still beat their release bars on test."""
    reasons = []
    passed = True

    def check(ok, reason):
        nonlocal passed
        reasons.append(("PASS" if ok else "FAIL") + f" model: {reason}")
        passed = passed and ok

    baseline_rmse = float(np.sqrt(
        ((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)
        .mean()
    ))
    eta_predictions = eta_pipeline.predict(test)
    eta_rmse = float(mean_squared_error(
        test["delivery_time_min"], eta_predictions) ** 0.5)
    improvement = 1.0 - eta_rmse / baseline_rmse
    check(
        improvement >= 0.30,
        f"ETA test RMSE {eta_rmse:.4f} min vs train-mean baseline "
        f"{baseline_rmse:.4f} min is {improvement:.2%} below baseline, "
        f"required at least 30%",
    )

    probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    positive_rate = float(test["cancelled"].mean())
    pr_auc = float(average_precision_score(test["cancelled"], probabilities))
    check(
        pr_auc >= 2.0 * positive_rate,
        f"cancel-risk test PR-AUC {pr_auc:.4f} vs twice the positive "
        f"rate 2 x {positive_rate:.4f} = {2.0 * positive_rate:.4f}",
    )
    nan_count = int(np.isnan(probabilities).sum())
    check(
        nan_count == 0,
        f"predicted probabilities containing NaN: {nan_count} of "
        f"{len(probabilities)}",
    )
    return passed, reasons


def output_gate(test, eta_pipeline, cancel_pipeline, threshold):
    """Check the shape of what the models would actually output."""
    reasons = []
    passed = True

    def check(ok, reason):
        nonlocal passed
        reasons.append(("PASS" if ok else "FAIL") + f" output: {reason}")
        passed = passed and ok

    probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    labels = (probabilities >= threshold).astype(int)
    label_values = sorted(np.unique(labels).tolist())
    check(
        set(label_values) <= {0, 1},
        f"cancel-risk labels at threshold {threshold:.2f} are "
        f"{label_values} (flagged {int(labels.sum())} of {len(labels)}), "
        f"expected only 0 or 1",
    )

    eta_predictions = eta_pipeline.predict(test)
    check(
        bool(np.all(eta_predictions > 0)),
        f"ETA predictions all positive: min {eta_predictions.min():.4f} "
        f"min, max {eta_predictions.max():.4f} min over "
        f"{len(eta_predictions)} test rows",
    )
    return passed, reasons


def run_gates(train_path, test_path,
              min_minority_share=DEFAULT_MIN_MINORITY_SHARE):
    """Run all three gates; return (all_passed, all_reasons)."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    eta_pipeline = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    with open(ROOT / "models" / "cancel_threshold.json",
              encoding="utf-8") as handle:
        threshold = float(json.load(handle)["threshold"])

    print(f"train: {train_path} ({len(train)} rows) | "
          f"test: {test_path} ({len(test)} rows) | "
          f"cancel threshold: {threshold:.2f}")
    all_passed = True
    all_reasons = []
    for name, (passed, reasons) in (
        ("data-quality gate",
         data_quality_gate(train, eta_pipeline, min_minority_share)),
        ("model gate",
         model_gate(train, test, eta_pipeline, cancel_pipeline)),
        ("output gate",
         output_gate(test, eta_pipeline, cancel_pipeline, threshold)),
    ):
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
        for reason in reasons:
            print(f"  {reason}")
        all_passed = all_passed and passed
        all_reasons.extend(reasons)
    return all_passed, all_reasons


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Part E release gates (exit non-zero on failure).")
    parser.add_argument("--train", default=str(ROOT / "data" / "train.csv"),
                        help="training CSV to gate (default data/train.csv)")
    parser.add_argument("--test", default=str(ROOT / "data" / "test.csv"),
                        help="test CSV to gate (default data/test.csv)")
    parser.add_argument("--min-minority-share", type=float,
                        default=DEFAULT_MIN_MINORITY_SHARE,
                        help="minority-class floor (default 0.05)")
    args = parser.parse_args(argv)

    passed, _ = run_gates(args.train, args.test, args.min_minority_share)
    if passed:
        print("PART E TASK 3 RELEASE GATES: ALL GATES PASS")
        return 0
    print("PART E TASK 3 RELEASE GATES: FAILED — release blocked")
    return 1


if __name__ == "__main__":
    sys.exit(main())
