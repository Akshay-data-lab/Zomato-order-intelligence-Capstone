"""Part E task 4 — structured prediction logging and monitoring metrics.

Every prediction request made to ``app/main.py`` writes exactly one
JSON line to ``logs/predictions.jsonl`` (listed in ``.gitignore``, so
the log itself is never committed; sample lines are pasted into
``docs/verification_log.md`` instead). Each line carries only:

- ``timestamp``     ISO-8601 UTC time of the prediction;
- ``model_version`` the version string the endpoint returns;
- ``endpoint``      ``/predict/eta`` or ``/predict/cancel-risk``;
- ``prediction``    the prediction itself (ETA minutes, or the
  cancellation probability and flag);
- ``confidence``    a confidence value in [0, 1] (see below);
- ``latency_ms``    server-side latency of the prediction, in
  milliseconds.

The raw request body, personal data and any key are never logged:
this module is never handed the request, only the prediction.

Confidence definition. For cancel-risk the confidence is
``max(p, 1 - p)`` — how sure the model is about its flagged /
not-flagged decision. The ETA regressor outputs a point estimate
with no probability of its own, so its confidence is the approximate
probability, under a Gaussian residual distribution with standard
deviation equal to the Part B test RMSE (6.1115 minutes), that the
true delivery time lies within +/- 10 minutes of the prediction:
``erf(10 / (6.1115 * sqrt(2)))``, about 0.90. It is the same for
every ETA request and is labelled approximate wherever it is
reported; it is not a calibrated per-request probability.

The three monitoring metric types are maintained in
:class:`PredictionMetrics`:

- a **counter** — total predictions and total errors (only ever
  increases);
- a **gauge** — the share of the last 100 cancel-risk predictions
  that were flagged (a current value that moves up and down);
- a **latency distribution** — every observed latency, summarised
  as P50 / P95 / P99 percentiles and a fixed-bucket histogram.

Run from the repository root to send 200 simulated requests through
the test client and print the latency table:

    PYTHONPATH=. python -m mlops.monitoring

The simulation sends the first 100 complete rows of
``data/test.csv`` (no missing value in any column the API needs) to
both prediction endpoints — 100 ETA requests and 100 cancel-risk
requests, 200 in total — inside ``with TestClient(app) as client:``
so the start-up handler that loads the models actually runs.
Latencies in the printed table are measured around each test-client
call; the in-process metrics snapshot (server-side latencies) is
printed alongside.
"""

import json
import math
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Default log location, relative to the repository root. The
#: environment variable exists so tests can redirect the log; the
#: default is the path the brief requires.
DEFAULT_LOG_PATH = ROOT / "logs" / "predictions.jsonl"

#: Part B Stage 1 final test RMSE of the served ETA model, minutes.
ETA_TEST_RMSE_MIN = 6.1115
#: Half-width of the ETA confidence interval, minutes.
ETA_CONFIDENCE_HALF_WIDTH_MIN = 10.0

#: Latency histogram bucket upper bounds, milliseconds.
LATENCY_BUCKETS_MS = (5.0, 10.0, 20.0, 50.0, 100.0, float("inf"))


def log_path():
    """Where prediction log lines are written."""
    override = os.environ.get("PREDICTION_LOG_PATH")
    return Path(override) if override else DEFAULT_LOG_PATH


def eta_confidence():
    """Approximate ETA confidence (see module docstring)."""
    return math.erf(
        ETA_CONFIDENCE_HALF_WIDTH_MIN / (ETA_TEST_RMSE_MIN * math.sqrt(2.0))
    )


def cancel_confidence(probability):
    """Confidence in the flagged / not-flagged decision."""
    return max(probability, 1.0 - probability)


def log_prediction(endpoint, model_version, prediction, confidence,
                   latency_ms, path=None):
    """Append one structured JSON line for a prediction request.

    Only the six fields named in the module docstring are written —
    never the raw request body, personal data or any key. Returns
    the record that was written.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
    }
    target = Path(path) if path is not None else log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def percentile(values, q):
    """The q-th percentile (0-100) with linear interpolation.

    The same definition as ``numpy.percentile`` with its default
    linear method, implemented here so the monitoring module needs
    no third-party import.
    """
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    fraction = rank - low
    return float(
        ordered[low] * (1.0 - fraction) + ordered[high] * fraction
    )


class PredictionMetrics:
    """Counter, gauge and latency distribution for predictions.

    - Counter: ``total_predictions`` and ``total_errors``.
    - Gauge: share of the last 100 cancel-risk predictions flagged.
    - Latency distribution: all observed latencies, with percentile
      and histogram summaries.
    """

    def __init__(self, gauge_window=100):
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self._recent_cancel_flags = deque(maxlen=gauge_window)
        self._latencies_ms = []

    def record_prediction(self, endpoint, latency_ms, flagged=None):
        """Record one successful prediction.

        ``flagged`` is the cancel-risk flag (True/False) for
        ``/predict/cancel-risk`` and ``None`` for other endpoints;
        only cancel-risk predictions enter the gauge window.
        """
        with self._lock:
            self.total_predictions += 1
            self._latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self._recent_cancel_flags.append(bool(flagged))

    def record_error(self):
        """Record one failed prediction request."""
        with self._lock:
            self.total_errors += 1

    def flagged_share_gauge(self):
        """Share of the last 100 cancel-risk predictions flagged.

        Returns ``None`` before any cancel-risk prediction.
        """
        with self._lock:
            if not self._recent_cancel_flags:
                return None
            return (
                sum(self._recent_cancel_flags)
                / len(self._recent_cancel_flags)
            )

    def latency_percentiles(self):
        """P50 / P95 / P99 of the observed latencies, milliseconds."""
        with self._lock:
            values = list(self._latencies_ms)
        if not values:
            return {"p50": None, "p95": None, "p99": None}
        return {
            "p50": percentile(values, 50),
            "p95": percentile(values, 95),
            "p99": percentile(values, 99),
        }

    def latency_histogram(self):
        """Counts of observed latencies per fixed bucket (ms)."""
        with self._lock:
            values = list(self._latencies_ms)
        histogram = {}
        lower = 0.0
        for upper in LATENCY_BUCKETS_MS:
            label = (
                f">{lower:g}" if math.isinf(upper)
                else f"{lower:g}-{upper:g}"
            )
            histogram[label] = sum(
                1 for value in values if lower < value <= upper
            ) if lower > 0 else sum(
                1 for value in values if value <= upper
            )
            lower = upper
        return histogram

    def snapshot(self):
        """All three metric types as one plain dictionary."""
        with self._lock:
            total_predictions = self.total_predictions
            total_errors = self.total_errors
            gauge_window_size = len(self._recent_cancel_flags)
        return {
            "counter": {
                "total_predictions": total_predictions,
                "total_errors": total_errors,
            },
            "gauge": {
                "flagged_share_last_100_cancel_risk": (
                    self.flagged_share_gauge()
                ),
                "gauge_window_size": gauge_window_size,
            },
            "latency_distribution_ms": {
                **self.latency_percentiles(),
                "histogram": self.latency_histogram(),
            },
        }


#: The process-wide metrics registry the API records into.
METRICS = PredictionMetrics()


def simulate_requests(n_rows=100):
    """Send 200 simulated requests through the test client.

    The first ``n_rows`` complete rows of ``data/test.csv`` go to
    both prediction endpoints (2 * n_rows requests). Returns the
    client-observed latencies in milliseconds, in request order.
    """
    import pandas as pd
    from fastapi.testclient import TestClient

    from app.main import INPUT_FIELDS, app

    test = pd.read_csv(ROOT / "data" / "test.csv")
    complete = test.dropna(subset=INPUT_FIELDS).head(n_rows)
    assert len(complete) == n_rows, len(complete)

    latencies_ms = []
    with TestClient(app) as client:
        for _, row in complete.iterrows():
            body = {
                field: (
                    row[field].item()
                    if hasattr(row[field], "item")
                    else row[field]
                )
                for field in INPUT_FIELDS
            }
            for endpoint in ("/predict/eta", "/predict/cancel-risk"):
                start = time.perf_counter()
                response = client.post(endpoint, json=body)
                latencies_ms.append(
                    (time.perf_counter() - start) * 1000.0
                )
                assert response.status_code == 200, (
                    endpoint, response.status_code, response.text,
                )
    return latencies_ms


def main():
    """200 simulated requests, latency table and sample log lines."""
    target = log_path()
    lines_before = (
        len(target.read_text(encoding="utf-8").splitlines())
        if target.exists() else 0
    )
    print(f"prediction log: {target} ({lines_before} lines before)")

    latencies_ms = simulate_requests(n_rows=100)
    assert len(latencies_ms) == 200, len(latencies_ms)

    p50 = percentile(latencies_ms, 50)
    p95 = percentile(latencies_ms, 95)
    p99 = percentile(latencies_ms, 99)
    mean = sum(latencies_ms) / len(latencies_ms)
    print("200 simulated requests (100 ETA + 100 cancel-risk, "
          "first 100 complete test rows, test client):")
    print(f"  mean latency: {mean:.3f} ms")
    print(f"  P50 latency:  {p50:.3f} ms")
    print(f"  P95 latency:  {p95:.3f} ms")
    print(f"  P99 latency:  {p99:.3f} ms")
    print("P99 matters more than the average because the average "
          "hides the slow tail: P99 is the latency the slowest "
          "1 percent of requests actually experience, so it is the "
          "number a latency promise to users has to be kept against.")

    # Import the registry through the package name: when this file
    # runs as ``python -m mlops.monitoring`` it is loaded as
    # __main__, while app/main.py records into mlops.monitoring's
    # METRICS — the same registry only via the canonical import.
    from mlops.monitoring import METRICS as app_metrics

    snapshot = app_metrics.snapshot()
    print(f"metrics snapshot (server-side): {json.dumps(snapshot)}")
    assert snapshot["counter"]["total_predictions"] == 200, snapshot
    assert snapshot["counter"]["total_errors"] == 0, snapshot
    assert snapshot["gauge"]["gauge_window_size"] == 100, snapshot
    gauge = snapshot["gauge"]["flagged_share_last_100_cancel_risk"]
    print(f"gauge: flagged share of last 100 cancel-risk "
          f"predictions = {gauge:.4f}")

    lines = target.read_text(encoding="utf-8").splitlines()
    new_lines = lines[lines_before:]
    print(f"log lines written by this run: {len(new_lines)} "
          f"(total now {len(lines)})")
    assert len(new_lines) == 200, len(new_lines)
    for line in new_lines:
        record = json.loads(line)
        assert set(record) == {
            "timestamp", "model_version", "endpoint",
            "prediction", "confidence", "latency_ms",
        }, record
    print("first 20 log lines written by this run "
          "(no personal data, no request bodies):")
    for line in new_lines[:20]:
        print(line)
    print("PART E TASK 4 MONITORING COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
