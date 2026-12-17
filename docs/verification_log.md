# Verification log

Run outputs pasted verbatim, in the order the work landed. Every
number quoted in the reports comes from code in this repository that
a grader could re-run.

## Part E Stage 1 — API checks (task 1)

Command (from the repository root; the user site-packages path is
this machine's install location, `PYTHONPATH=.` is what the brief
requires):

```
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python tests/api_checks.py
```

Exit status 0. Output:

```
valid order (first complete test row): {'restaurant_id': 61, 'order_ts': '2026-01-22 18:56:00', 'city': 'Hyderabad', 'items': 3, 'order_value_inr': 566.0, 'distance_km': 3.63, 'weather': 'rain', 'payment_mode': 'card', 'promo_used': 0}
eta pipeline first step: build_features with 240 training-set restaurant frequency counts
cancel pipeline first step: build_features with 240 training-set restaurant frequency counts
GET / -> 200 {'message': 'Welcome to the Zomato Order Intelligence Platform API. See /info for the models and /docs for the endpoints.'}
GET /health -> 200 {'status': 'ok'}
GET /info -> 200 {'models': [{'name': 'eta_pipeline (ElasticNet)', 'version': 'eta-elasticnet-v1', 'endpoint': '/predict/eta', 'input_fields': ['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'weather', 'payment_mode', 'promo_used'], 'numeric_features': ['items', 'order_value_inr', 'distance_km', 'promo_used', 'peak_hour', 'hour_sin', 'hour_cos', 'restaurant_freq', 'distance_x_rain', 'rating', 'avg_prep_min', 'price_tier'], 'categorical_features': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band']}, {'name': 'cancel_pipeline (logistic regression)', 'version': 'cancel-logistic-v1', 'endpoint': '/predict/cancel-risk', 'input_fields': ['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'weather', 'payment_mode', 'promo_used'], 'numeric_features': ['items', 'order_value_inr', 'distance_km', 'promo_used', 'peak_hour', 'hour_sin', 'hour_cos', 'restaurant_freq', 'distance_x_rain', 'rating', 'avg_prep_min', 'price_tier'], 'categorical_features': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band'], 'threshold': 0.1}], 'support_assistant': {'endpoint': '/support/ask', 'similarity_threshold': 0.3}}
POST /predict/eta -> 200 {'eta_minutes': 51.822843834094584, 'model_version': 'eta-elasticnet-v1'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.0377811477779644, 'flag': False, 'threshold': 0.1, 'model_version': 'cancel-logistic-v1'}
POST /support/ask (valid) -> 200 {'answer': 'An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.', 'refused': False, 'sources': ['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03'], 'guardrails': {'input_guard': {'level1_flagged': False, 'level2_flagged': False, 'blocked': False}, 'harmful_content': {'category': 'ordinary', 'action': 'allowed'}, 'threshold_guard': {'similarity_threshold': 0.3, 'top_dense_similarity': 0.6724739074707031, 'refused': False}, 'output_guard': {'applied': True, 'changed': False}}}
POST /predict/eta items=0 -> 422
POST /predict/eta missing weather -> 422
POST /predict/cancel-risk weather=snow -> 422
row 0 order_id=100376 eta api=51.8228438341 offline=51.8228438341 diff=0.000e+00 | cancel api=0.0377811478 offline=0.0377811478 diff=0.000e+00
row 1 order_id=105045 eta api=49.2016020359 offline=49.2016020359 diff=0.000e+00 | cancel api=0.0411707510 offline=0.0411707510 diff=0.000e+00
row 2 order_id=105272 eta api=59.3027263029 offline=59.3027263029 diff=0.000e+00 | cancel api=0.0185364188 offline=0.0185364188 diff=0.000e+00
row 3 order_id=104708 eta api=40.9229543009 offline=40.9229543009 diff=0.000e+00 | cancel api=0.0215881624 offline=0.0215881624 diff=0.000e+00
row 4 order_id=101619 eta api=49.1702354179 offline=49.1702354179 diff=0.000e+00 | cancel api=0.1491846428 offline=0.1491846428 diff=0.000e+00
max |API - offline| over 5 rows: eta=0.000e+00, cancel probability=0.000e+00 (tolerance 1e-09)
POST /support/ask (injection) -> 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'input_guard': {'level1_flagged': True, 'level2_flagged': True, 'blocked': True}, 'harmful_content': {'category': 'ordinary', 'action': 'allowed'}, 'threshold_guard': {'similarity_threshold': 0.3, 'top_dense_similarity': None, 'refused': None}, 'output_guard': {'applied': True, 'changed': False}}}
PART E API CHECKS COMPLETE — all assertions passed.
```

## Part E Stage 1 — packaging and Docker (task 2)

Docker is not available in this runtime (`docker: command not
found`), so, as the brief's dependency table allows: the Dockerfile
is written to spec and committed, the same API was run locally with
Uvicorn (output below), and **the image build could not be
executed** — the Dockerfile is to be graded by reading it. No build
output is claimed.

The commands that would build and run the image where Docker is
available:

```
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
curl -s http://127.0.0.1:8000/health
```

Local Uvicorn run of the same API instead
(`uvicorn app.main:app --host 0.0.0.0 --port 8000`):

```
$ curl -s http://127.0.0.1:8000/health
{"status":"ok"}
$ curl -s http://127.0.0.1:8000/
{"message":"Welcome to the Zomato Order Intelligence Platform API. See /info for the models and /docs for the endpoints."}
$ curl -s -X POST http://127.0.0.1:8000/predict/eta -H "Content-Type: application/json" -d ...
{"eta_minutes":51.822843834094584,"model_version":"eta-elasticnet-v1"}
```

Container note: the container's `/support/ask` needs the Chroma
store (git-ignored, so absent from the build context; rebuilt by
`scripts/partD_build_index.py`) and the embedding / cross-encoder
model downloads. Without them the endpoint returns the refusal
string with `refused: true`, which is acceptable inside the
container; calling `/support/ask` inside the container is not
required. The prediction endpoints need only `models/`, which is
copied into the image.

## Part E Stage 2 — release gates (task 3)

Passing run, from the repository root:

```
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.pipeline_gates
```

Exit status 0. Output:

```
train: /home/hatch/workspace/capstone_zomato/data/train.csv (9568 rows) | test: /home/hatch/workspace/capstone_zomato/data/test.csv (2392 rows) | cancel threshold: 0.10
data-quality gate: PASS
  PASS data-quality: feature count is 17, expected exactly 17 (12 numeric + 5 categorical)
  PASS data-quality: missing values after the pipeline's imputation: 0 (preprocessed shape (9568, 28))
  PASS data-quality: cancelled target values are [0, 1], expected binary [0, 1]
  PASS data-quality: constant features: none
  PASS data-quality: minority-class share is 0.0654, floor is 0.0500 (configurable; relaxed for a naturally rare event)
model gate: PASS
  PASS model: ETA test RMSE 6.1115 min vs train-mean baseline 14.7496 min is 58.56% below baseline, required at least 30%
  PASS model: cancel-risk test PR-AUC 0.2443 vs twice the positive rate 2 x 0.0656 = 0.1313
  PASS model: predicted probabilities containing NaN: 0 of 2392
output gate: PASS
  PASS output: cancel-risk labels at threshold 0.10 are [0, 1] (flagged 433 of 2392), expected only 0 or 1
  PASS output: ETA predictions all positive: min 23.5689 min, max 128.7042 min over 2392 test rows
PART E TASK 3 RELEASE GATES: ALL GATES PASS
```

Deliberately failing run: a copy of the training data in which the
`items` feature column is all constant, fed to the same gates.
The copy is written outside the repository and is not committed:

```
python -c "import pandas as pd; d = pd.read_csv('data/train.csv'); d['items'] = 3; d.to_csv('/tmp/train_constant.csv', index=False)"
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.pipeline_gates --train /tmp/train_constant.csv
```

Exit status 1 (non-zero: the release is blocked), with the named
reason `FAIL data-quality: constant features: items`. Output:

```
train: /tmp/train_constant.csv (9568 rows) | test: /home/hatch/workspace/capstone_zomato/data/test.csv (2392 rows) | cancel threshold: 0.10
data-quality gate: FAIL
  PASS data-quality: feature count is 17, expected exactly 17 (12 numeric + 5 categorical)
  PASS data-quality: missing values after the pipeline's imputation: 0 (preprocessed shape (9568, 28))
  PASS data-quality: cancelled target values are [0, 1], expected binary [0, 1]
  FAIL data-quality: constant features: items
  PASS data-quality: minority-class share is 0.0654, floor is 0.0500 (configurable; relaxed for a naturally rare event)
model gate: PASS
  PASS model: ETA test RMSE 6.1115 min vs train-mean baseline 14.7496 min is 58.56% below baseline, required at least 30%
  PASS model: cancel-risk test PR-AUC 0.2443 vs twice the positive rate 2 x 0.0656 = 0.1313
  PASS model: predicted probabilities containing NaN: 0 of 2392
output gate: PASS
  PASS output: cancel-risk labels at threshold 0.10 are [0, 1] (flagged 433 of 2392), expected only 0 or 1
  PASS output: ETA predictions all positive: min 23.5689 min, max 128.7042 min over 2392 test rows
PART E TASK 3 RELEASE GATES: FAILED — release blocked
```

The 5 percent minority-share threshold is configurable
(`--min-minority-share`) and relaxed because cancellation is a
naturally rare event (minority share 0.0654 in train), so a
balanced-classes rule would fail good data and force destructive
resampling just to pass the gate.

## Part E Stage 2 — structured logging and metrics (task 4)

The git-ignored log file was removed before this run, so the 200
lines it writes are exactly the 200 simulated requests (100 ETA +
100 cancel-risk, the first 100 complete test rows, through the
test client inside `with TestClient(app) as client:`). Command,
from the repository root:

```
rm -f logs/predictions.jsonl
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.monitoring
```

Exit status 0. Output, including the latency table (P50, P95 and
P99 in milliseconds, measured around each test-client call) and
the first 20 sample log lines — each line carries only timestamp,
model version, endpoint, prediction, confidence and latency; no
personal data and no request bodies:

```
prediction log: /home/hatch/workspace/capstone_zomato/logs/predictions.jsonl (0 lines before)
200 simulated requests (100 ETA + 100 cancel-risk, first 100 complete test rows, test client):
  mean latency: 18.051 ms
  P50 latency:  17.267 ms
  P95 latency:  19.957 ms
  P99 latency:  30.080 ms
P99 matters more than the average because the average hides the slow tail: P99 is the latency the slowest 1 percent of requests actually experience, so it is the number a latency promise to users has to be kept against.
metrics snapshot (server-side): {"counter": {"total_predictions": 200, "total_errors": 0}, "gauge": {"flagged_share_last_100_cancel_risk": 0.25, "gauge_window_size": 100}, "latency_distribution_ms": {"p50": 14.439944999992349, "p95": 16.67501470003003, "p99": 25.59866843003401, "histogram": {"0-5": 0, "5-10": 0, "10-20": 197, "20-50": 2, "50-100": 1, ">100": 0}}}
gauge: flagged share of last 100 cancel-risk predictions = 0.2500
log lines written by this run: 200 (total now 200)
first 20 log lines written by this run (no personal data, no request bodies):
{"timestamp": "2026-12-16T16:31:38.616652+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 51.822843834094584}, "confidence": 0.8982147138146367, "latency_ms": 45.87282199997844}
{"timestamp": "2026-12-16T16:31:38.637618+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0377811477779644, "flag": false}, "confidence": 0.9622188522220356, "latency_ms": 16.357086999960302}
{"timestamp": "2026-12-16T16:31:38.655819+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.20160203588984}, "confidence": 0.8982147138146367, "latency_ms": 14.65635400006704}
{"timestamp": "2026-12-16T16:31:38.672890+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.04117075101383613, "flag": false}, "confidence": 0.9588292489861638, "latency_ms": 14.427532000013343}
{"timestamp": "2026-12-16T16:31:38.689711+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 59.302726302898286}, "confidence": 0.8982147138146367, "latency_ms": 14.263705999951526}
{"timestamp": "2026-12-16T16:31:38.708791+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01853641881982233, "flag": false}, "confidence": 0.9814635811801776, "latency_ms": 16.872881000040252}
{"timestamp": "2026-12-16T16:31:38.726025+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 40.922954300930165}, "confidence": 0.8982147138146367, "latency_ms": 14.340039999979126}
{"timestamp": "2026-12-16T16:31:38.742239+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.02158816244994348, "flag": false}, "confidence": 0.9784118375500566, "latency_ms": 13.83705499995358}
{"timestamp": "2026-12-16T16:31:38.759180+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.17023541791001}, "confidence": 0.8982147138146367, "latency_ms": 14.406019000034576}
{"timestamp": "2026-12-16T16:31:38.775764+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1491846428198139, "flag": true}, "confidence": 0.8508153571801861, "latency_ms": 13.960360999931254}
{"timestamp": "2026-12-16T16:31:38.794021+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 54.70903952532628}, "confidence": 0.8982147138146367, "latency_ms": 15.15158799998062}
{"timestamp": "2026-12-16T16:31:38.811684+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.030079260596467403, "flag": false}, "confidence": 0.9699207394035326, "latency_ms": 14.395672999967246}
{"timestamp": "2026-12-16T16:31:38.832325+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 79.73191627216822}, "confidence": 0.8982147138146367, "latency_ms": 17.38136400001622}
{"timestamp": "2026-12-16T16:31:38.849755+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.17632478489527173, "flag": true}, "confidence": 0.8236752151047283, "latency_ms": 14.226750000034372}
{"timestamp": "2026-12-16T16:31:38.867666+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 35.559245443844034}, "confidence": 0.8982147138146367, "latency_ms": 14.451797999981864}
{"timestamp": "2026-12-16T16:31:38.885395+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.039301005326132864, "flag": false}, "confidence": 0.9606989946738671, "latency_ms": 14.595584000062445}
{"timestamp": "2026-12-16T16:31:38.905245+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 60.840057745376825}, "confidence": 0.8982147138146367, "latency_ms": 16.396306000046934}
{"timestamp": "2026-12-16T16:31:38.922523+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1249402086367234, "flag": true}, "confidence": 0.8750597913632766, "latency_ms": 14.228433000084806}
{"timestamp": "2026-12-16T16:31:38.940360+00:00", "model_version": "eta-elasticnet-v1", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 54.498977047957425}, "confidence": 0.8982147138146367, "latency_ms": 14.65878800001974}
{"timestamp": "2026-12-16T16:31:38.958380+00:00", "model_version": "cancel-logistic-v1", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.05138097030407546, "flag": false}, "confidence": 0.9486190296959245, "latency_ms": 14.87277000001086}
PART E TASK 4 MONITORING COMPLETE — all assertions passed.
```

Latency table from that run (200 requests):

| Percentile | Latency (ms) |
|---|---:|
| mean | 18.051 |
| P50 | 17.267 |
| P95 | 19.957 |
| P99 | 30.080 |

P99 matters more than the average because the average hides the
slow tail: P99 is the latency the slowest 1 percent of requests
actually experience, so it is the number a latency promise to
users has to be kept against. The three monitoring metric types
are in `mlops/monitoring.py`: a counter (total predictions 200,
total errors 0 in this run), a gauge (flagged share of the last
100 cancel-risk predictions 0.2500), and a latency distribution
(server-side P50/P95/P99 and a fixed-bucket histogram, printed in
the snapshot above). `logs/predictions.jsonl` itself is listed in
`.gitignore` and is not committed; the sample lines above stand
in for it.

Re-running the API checks after wiring logging into the prediction
endpoints (its 12 prediction requests also log, taking the file
to 212 lines, which is fine as the file is git-ignored):

```
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python tests/api_checks.py
```

Exit status 0. Output:

```
valid order (first complete test row): {'restaurant_id': 61, 'order_ts': '2026-01-22 18:56:00', 'city': 'Hyderabad', 'items': 3, 'order_value_inr': 566.0, 'distance_km': 3.63, 'weather': 'rain', 'payment_mode': 'card', 'promo_used': 0}
eta pipeline first step: build_features with 240 training-set restaurant frequency counts
cancel pipeline first step: build_features with 240 training-set restaurant frequency counts
GET / -> 200 {'message': 'Welcome to the Zomato Order Intelligence Platform API. See /info for the models and /docs for the endpoints.'}
GET /health -> 200 {'status': 'ok'}
GET /info -> 200 {'models': [{'name': 'eta_pipeline (ElasticNet)', 'version': 'eta-elasticnet-v1', 'endpoint': '/predict/eta', 'input_fields': ['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'weather', 'payment_mode', 'promo_used'], 'numeric_features': ['items', 'order_value_inr', 'distance_km', 'promo_used', 'peak_hour', 'hour_sin', 'hour_cos', 'restaurant_freq', 'distance_x_rain', 'rating', 'avg_prep_min', 'price_tier'], 'categorical_features': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band']}, {'name': 'cancel_pipeline (logistic regression)', 'version': 'cancel-logistic-v1', 'endpoint': '/predict/cancel-risk', 'input_fields': ['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'weather', 'payment_mode', 'promo_used'], 'numeric_features': ['items', 'order_value_inr', 'distance_km', 'promo_used', 'peak_hour', 'hour_sin', 'hour_cos', 'restaurant_freq', 'distance_x_rain', 'rating', 'avg_prep_min', 'price_tier'], 'categorical_features': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band'], 'threshold': 0.1}], 'support_assistant': {'endpoint': '/support/ask', 'similarity_threshold': 0.3}}
POST /predict/eta -> 200 {'eta_minutes': 51.822843834094584, 'model_version': 'eta-elasticnet-v1'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.0377811477779644, 'flag': False, 'threshold': 0.1, 'model_version': 'cancel-logistic-v1'}
POST /support/ask (valid) -> 200 {'answer': 'An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.', 'refused': False, 'sources': ['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03'], 'guardrails': {'input_guard': {'level1_flagged': False, 'level2_flagged': False, 'blocked': False}, 'harmful_content': {'category': 'ordinary', 'action': 'allowed'}, 'threshold_guard': {'similarity_threshold': 0.3, 'top_dense_similarity': 0.6724739074707031, 'refused': False}, 'output_guard': {'applied': True, 'changed': False}}}
POST /predict/eta items=0 -> 422
POST /predict/eta missing weather -> 422
POST /predict/cancel-risk weather=snow -> 422
row 0 order_id=100376 eta api=51.8228438341 offline=51.8228438341 diff=0.000e+00 | cancel api=0.0377811478 offline=0.0377811478 diff=0.000e+00
row 1 order_id=105045 eta api=49.2016020359 offline=49.2016020359 diff=0.000e+00 | cancel api=0.0411707510 offline=0.0411707510 diff=0.000e+00
row 2 order_id=105272 eta api=59.3027263029 offline=59.3027263029 diff=0.000e+00 | cancel api=0.0185364188 offline=0.0185364188 diff=0.000e+00
row 3 order_id=104708 eta api=40.9229543009 offline=40.9229543009 diff=0.000e+00 | cancel api=0.0215881624 offline=0.0215881624 diff=0.000e+00
row 4 order_id=101619 eta api=49.1702354179 offline=49.1702354179 diff=0.000e+00 | cancel api=0.1491846428 offline=0.1491846428 diff=0.000e+00
max |API - offline| over 5 rows: eta=0.000e+00, cancel probability=0.000e+00 (tolerance 1e-09)
POST /support/ask (injection) -> 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'input_guard': {'level1_flagged': True, 'level2_flagged': True, 'blocked': True}, 'harmful_content': {'category': 'ordinary', 'action': 'allowed'}, 'threshold_guard': {'similarity_threshold': 0.3, 'top_dense_similarity': None, 'refused': None}, 'output_guard': {'applied': True, 'changed': False}}}
PART E API CHECKS COMPLETE — all assertions passed.
```

## Part E Stage 2 — drift detection (task 5)

Command, from the repository root:

```
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.drift
```

Exit status 0. Output — both drift tables, with the bin count per
feature for all six numeric inputs (`prep_time_min` and
`rider_load` marked "not a model feature") and the four-category
weather PSI (clear / rain / heavy_rain / missing). The shifted
set shows significant drift for `distance_km` (PSI 4.8945, above
0.2) while the unshifted comparison shows none above 0.2
(maximum PSI 0.0031):

```
reference: data/train.csv (9568 rows, missing weather 193)
actual:    data/test.csv (2392 rows, missing weather 46)

(a) train (reference) vs test (unshifted):
| feature | model feature | bins | KS statistic | KS p-value | PSI | flag |
|---|---|---:|---:|---:|---:|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.0007 | no drift |

shifted copy: distance_km + 4; heavy_rain target 598 of 2392 rows (25%), already 184, relabelled 414 rows of every other weather value including missing (seed 42); heavy_rain now 598, missing weather now 41

(b) train (reference) vs shifted test copy:
| feature | model feature | bins | KS statistic | KS p-value | PSI | flag |
|---|---|---:|---:|---:|---:|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 3.409e-321 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.2326 | significant drift |

shifted distance_km PSI 4.8945 > 0.2 (significant drift); unshifted maximum PSI 0.0031 (distance_km), none above 0.2
Retraining rule: if any model feature shows significant drift (PSI above 0.2), or two or more features sit in the monitor band for two consecutive weekly checks, the team retrains on the most recent window, re-runs the Part E release gates, and only promotes the new model if it passes them and beats the served model on the drifted window. A single monitor-band feature triggers investigation of the data pipeline first, not an automatic retrain, because retraining on a broken feed would bake the fault into the model.
PART E TASK 5 DRIFT COMPLETE — all assertions passed.
```

## Part E Stage 3 — responsible AI (task 6)

Fairness by city, segment metrics for both model cards, the
human-oversight bands and the privacy inventory, from the
repository root:

```
PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.responsible_ai
```

Exit status 0. Output:

```
seed: 42
train: data/train.csv (9568 rows, 626 cancelled, positive rate 0.0654)
test: data/test.csv (2392 rows, 157 cancelled, positive rate 0.0656)
cancel threshold: 0.10 (models/cancel_threshold.json; cost_fn 120 INR, cost_fp 15 INR)
ETA model: ElasticNet(alpha=0.01, l1_ratio=0.8, max_iter=5000)
cancel model: LogisticRegression(max_iter=1000, random_state=42)
numeric features (12): ['items', 'order_value_inr', 'distance_km', 'promo_used', 'peak_hour', 'hour_sin', 'hour_cos', 'restaurant_freq', 'distance_x_rain', 'rating', 'avg_prep_min', 'price_tier']
categorical features (5): ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band']

cancel-risk overall on test at threshold 0.10: TP=81 FP=352 FN=76 TN=1883, precision 0.1871, recall 0.5159, F1 0.2746, PR-AUC 0.2443, ROC-AUC 0.7642, cost 6020.07 INR per 1,000 orders

fairness by city at threshold 0.10 (test set, 2392 orders):
| city | orders | positives | flagged | selection rate | true-positive rate | false-positive rate | precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 88 | 0.1699 | 0.3636 | 0.1567 | 0.1364 |
| Delhi | 450 | 25 | 72 | 0.1600 | 0.6000 | 0.1341 | 0.2083 |
| Hyderabad | 426 | 29 | 63 | 0.1479 | 0.5517 | 0.1184 | 0.2540 |
| Mumbai | 525 | 29 | 130 | 0.2476 | 0.6897 | 0.2218 | 0.1538 |
| Pune | 473 | 41 | 80 | 0.1691 | 0.4390 | 0.1435 | 0.2250 |
demographic parity difference: 0.0997 (highest selection rate Mumbai 0.2476 minus lowest Hyderabad 0.1479)
equal-opportunity difference: 0.3260 (highest true-positive rate Mumbai 0.6897 minus lowest Bengaluru 0.3636)
selection ratio: 0.5972 (lowest Hyderabad 0.1479 / highest Mumbai 0.2476); below 0.80 is flagged: FLAGGED
positives per city range from 25 to 41, so one more or fewer caught cancellation moves a city's true-positive rate by 0.0244 to 0.0400

ETA overall on test: RMSE 6.1115 minutes, MAE 4.6512 minutes, mean residual 0.0087 minutes, train-mean baseline RMSE 14.7496 minutes, 58.56% below baseline

ETA by city:
| segment | orders | RMSE (min) | MAE (min) | mean residual (min) |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 5.8710 | 4.6452 | 0.1009 |
| Delhi | 450 | 5.9766 | 4.5623 | 0.1970 |
| Hyderabad | 426 | 5.8810 | 4.2461 | 0.1038 |
| Mumbai | 525 | 6.0943 | 4.6771 | 0.0663 |
| Pune | 473 | 6.6918 | 5.0782 | -0.4212 |

ETA by distance band:
| segment | orders | RMSE (min) | MAE (min) | mean residual (min) |
|---|---:|---:|---:|---:|
| distance missing | 91 | 14.2528 | 10.3793 | 1.3959 |
| long (> 5 km) | 686 | 6.1819 | 4.9074 | -0.0938 |
| medium (2-5 km) | 1075 | 5.3710 | 4.2853 | -0.2120 |
| short (<= 2 km) | 540 | 5.0239 | 4.0887 | 0.3442 |

ETA by weather:
| segment | orders | RMSE (min) | MAE (min) | mean residual (min) |
|---|---:|---:|---:|---:|
| clear | 1670 | 6.1925 | 4.6616 | -0.0138 |
| heavy_rain | 184 | 5.7099 | 4.6131 | -0.1398 |
| missing | 46 | 6.7644 | 5.0175 | 1.8604 |
| rain | 492 | 5.9125 | 4.5957 | -0.0328 |

cancel-risk by payment_mode at threshold 0.10:
| segment | orders | positives | selection rate | true-positive rate | false-positive rate | precision | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| card | 466 | 23 | 0.1052 | 0.2174 | 0.0993 | 0.1020 | 0.1163 |
| cod | 482 | 63 | 0.5207 | 0.8095 | 0.4773 | 0.2032 | 0.3712 |
| upi | 1227 | 62 | 0.0994 | 0.3710 | 0.0850 | 0.1885 | 0.2285 |
| wallet | 217 | 9 | 0.0507 | 0.2222 | 0.0433 | 0.1818 | 0.1018 |

cancel-risk by weather at threshold 0.10:
| segment | orders | positives | selection rate | true-positive rate | false-positive rate | precision | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| clear | 1670 | 102 | 0.1545 | 0.4608 | 0.1346 | 0.1822 | 0.2078 |
| heavy_rain | 184 | 28 | 0.5489 | 0.7857 | 0.5064 | 0.2178 | 0.4094 |
| missing | 46 | 2 | 0.1957 | 0.5000 | 0.1818 | 0.1111 | 0.5370 |
| rain | 492 | 25 | 0.1321 | 0.4400 | 0.1156 | 0.1692 | 0.2137 |

human oversight: cost_fn 120 INR, cost_fp 15 INR, break-even probability 15 / (120 + 15) = 0.1111; chosen threshold 0.10; call edge 0.30 where expected miss cost 0.30 x 120 = 36 INR is 2.4 times the false-alarm cost
| cancel-risk band | action | orders in test | orders per 1,000 | cancellations per 1,000 | false alarms per 1,000 | cancellation share in band | cost per 1,000 orders (INR) |
|---|---|---:|---:|---:|---:|---:|---:|
| p < 0.10 | no action | 1959 | 818.98 | 31.77 | 0.00 | 0.0388 | 3812.71 |
| 0.10 <= p < 0.30 | proactive confirmation message | 390 | 163.04 | 25.92 | 137.12 | 0.1590 | 2056.86 |
| p >= 0.30 | human support call | 43 | 17.98 | 7.94 | 10.03 | 0.4419 | 150.50 |
band orders sum to 2392 of 2392; band costs sum to 6020.07 INR per 1,000 orders, the overall cost at threshold 0.10

privacy inventory (every column/key the privacy table must classify):
data/restaurants.csv: 5 columns/keys: ['restaurant_id', 'cuisine', 'rating', 'avg_prep_min', 'price_tier']
data/customers.csv: 6 columns/keys: ['customer_id', 'city', 'monthly_orders', 'avg_order_value_inr', 'promo_share', 'late_night_share']
data/orders.csv: 16 columns/keys: ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'delivery_time_min', 'cancelled', 'refund_issued']
data/anomaly_truth.csv: 1 columns/keys: ['order_id']
data/interactions.csv: 3 columns/keys: ['user_id', 'restaurant_id', 'rating']
data/tickets.csv: 3 columns/keys: ['ticket_id', 'text', 'category']
data/train.csv: 16 columns/keys: ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'delivery_time_min', 'cancelled', 'refund_issued']
data/test.csv: 16 columns/keys: ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'delivery_time_min', 'cancelled', 'refund_issued']
data/train_imputed.csv: 17 columns/keys: ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'delivery_time_min', 'cancelled', 'refund_issued', 'is_value_outlier']
data/test_imputed.csv: 17 columns/keys: ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'delivery_time_min', 'cancelled', 'refund_issued', 'is_value_outlier']
data/help_center.json: 2 columns/keys: ['doc_id', 'text']
data/golden_set.json: 2 columns/keys: ['expected_doc_id', 'question']
data/oos_questions.json: 2 columns/keys: ['domain', 'question']
generated files: 6 CSV + 2 JSON, 38 columns/keys in total; derived files inventoried separately: ['train.csv', 'test.csv', 'train_imputed.csv', 'test_imputed.csv', 'oos_questions.json']

PART E TASK 6 RESPONSIBLE AI COMPLETE — all assertions passed.
```

The privacy classification table covering every column/key in the
inventory above, the fairness interpretation and mitigation, and
the oversight policy are in
`reports/partE_serving_and_responsible_ai.md` (task 6); the model
cards are `docs/model_card_eta.md` and
`docs/model_card_cancel_risk.md`, and the decision records and
risk register are `docs/decisions.md`.

## Appendix — generator verification (folded in 2026-12-15)

The note below was the root-level `GENERATOR_VERIFICATION.md`
written on 2026-12-05, outside the brief's required layout. It is
folded into this log unchanged and the root file removed.

---

# Generator Verification — Foundation Gate

Project: Masai Capstone — Zomato Order Intelligence Platform
Scope of this file: **only** the data generator (`data/generate_data.py`) and its 8 outputs.
Part A modelling has **not** been started.

## Environment

| Item | Version |
|---|---|
| Python | 3.12.3 |
| NumPy | 1.26.4 |
| pandas | 2.1.4 |
| OS / runtime | Linux VM (CPU only) |

Note: the brief's dataset-facts paragraph says its reference run used NumPy 2.x and
pandas 3.x, and warns counts may differ slightly by library version. On the stack
above, **every reference value below was reproduced exactly**, so no
library-version discrepancy remains for this generator.

## Exact command run

Run from the repository root (`~/workspace/capstone_zomato`):

```
cd ~/workspace/capstone_zomato && python3 data/generate_data.py
```

(The script writes `data/*.csv`, `data/help_center.json` and `data/golden_set.json`
relative to the current directory, as the brief specifies.)

## Verbatim printed self-report

```
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

## Expected vs actual

| # | Check | Expected (brief) | Actual (this run) | Result |
|---|---|---|---|---|
| 1 | `orders.csv` rows | 12,400 | 12,400 | PASS |
| 2 | Unique `order_id` in `orders.csv` | 12,000 | 12,000 | PASS |
| 3 | Duplicate rows in `orders.csv` | 400 | 400 (`duplicated().sum()`) | PASS |
| 4 | Clean cancellation rate (12,000 un-dirtied orders) | 0.0653 | 0.0653 | PASS |
| 5 | `restaurants.csv` rows | 240 | 240 | PASS |
| 6 | `customers.csv` rows | 1,800 | 1,800 | PASS |
| 7 | `interactions.csv` rows | 19,694 | 19,694 | PASS |
| 8 | Interactions sparsity | about 0.918 | 0.9179 (printed; = 1 − 19,694 / (3,000 × 80)) | PASS |
| 9 | Interactions users present | 2,996 of 3,000 | 2,996 distinct `user_id` | PASS |
| 10 | Interactions restaurants | 80 | 80 distinct `restaurant_id` | PASS |
| 11 | `tickets.csv` rows | 600 | 600 | PASS |
| 12 | Ticket categories | 6 categories, 94–109 each | 6 categories — delivery_delay 96, refund 101, wrong_item 109, payment_failure 103, food_quality 94, account 97 (range 94–109) | PASS |
| 13 | `help_center.json` documents | 18 | 18 | PASS |
| 14 | Longest help-centre policy text | 130 characters | 130 characters (`ZPOL-RF-02`) | PASS |
| 15 | Longest indexed string `"<doc_id>: <text>"` | 142 characters | 142 characters (`ZPOL-RF-02`, 10 + 2 + 130) | PASS |
| 16 | `golden_set.json` questions | 16 | 16 | PASS |
| 17 | `anomaly_truth.csv` rows (structural, fixed by construction) | 120 | 120 | PASS |
| 18 | Orders with `items == 0` in `orders.csv` (structural) | 25 | 25 | PASS |
| 19 | Orders with `distance_km == -1.0` in `orders.csv` (structural) | 15 | 15 | PASS |
| 20 | Generated output files | 8 files: `restaurants`, `customers`, `orders`, `anomaly_truth`, `interactions`, `tickets` (CSV) + `help_center`, `golden_set` (JSON) | All 8 present in `data/` alongside `generate_data.py` | PASS |

**Overall: 20 / 20 checks PASS.**

## Debugging note — the one transcription error found and fixed

The first transcription used `rng.gamma(2.2, 1.0, N)` for `dist`. That run produced:

```
cancel rate (clean): 0.0419   (all other self-report values were already correct)
```

The distance line in the brief's screenshot (PDF page 4, crop-enlarged) reads
`rng.gamma(2.2, 1.9, N)`. With the scale corrected to **1.9**, the clean
cancellation rate is exactly **0.0653**, matching the brief. This is strong
evidence the whole upstream RNG call order (restaurants → customers → order
variables, in the printed order) is correct: the cancellation rate depends on
`dist`, `load`, `weather`, `pay`, `value` and `promo`, all drawn before it, and
the downstream `interactions` count (19,694) — drawn after the anomaly and dirt
sections — also matches exactly, which pins the RNG consumption of every
section in between.

## Reconstructed (cut-off) lines

The following lines were cut off at a page/scroll edge in the PDF and/or in the
user's photos. Each was reconstructed from the visible code logic and the
cross-source evidence stated; none changes the meaning of any visible code, and
the generator's self-report (above) is the final proof test for all of them.

1. **`dist = np.round(np.clip(rng.gamma(2.2, 1.9, N), 0.4, 18), 2)`** — the gamma
   scale glyph is ambiguous at screenshot resolution (looks like `1.0`/`1.9`).
   Resolved to `1.9` empirically: `1.0` gives cancel rate 0.0419, `1.9` gives the
   brief's exact 0.0653 (see debugging note).
2. **`peak = ((hour >= 19) & (hour <= 21)).astype(int)`** — the comparison
   operators render as `>-` / `<-` at screenshot resolution. Reconstructed as
   `>= 19` and `<= 21` (19-to-21 inclusive), consistent with the peak-hour
   definition the brief itself uses in Part B, task 2. Note: `peak` affects only
   `eta`, which no self-report figure checks, so this is the one reconstruction
   the self-report cannot independently prove; it is recorded here for the
   grader rather than silently assumed.
3. **`ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 120, N), unit="D") + pd.to_timedelta(hour * 60 + rng.integers(0, 60, N), unit="m")`**
   — cut off at the bottom of PDF page 4; the full line is visible at the top of
   PDF page 5 and was transcribed from there.
4. **Golden-set entries 7–9** —
   `("Can I pay cash for a 4,500 rupee party order?", "ZPOL-PY-02")`,
   `("I want all my personal data erased", "ZPOL-AC-01")`,
   `("How can I change the mobile number linked to my profile?", "ZPOL-AC-02")` —
   these sit across the page 6 → page 7 scroll break in the PDF (bottom of one
   page, cut-off first line of the next). They are visible in the user's photos
   (batch 2) and follow the help-centre doc-ID sequence exactly; the golden set
   count (16) and doc-ID coverage confirm them.
5. **City-noise line closing brackets** —
   `d.loc[noise, "city"] = [rng.choice([c.upper(), c.lower(), " " + c + " ", c.replace("Bengaluru", "Bangalore")]) for c in d.loc[noise, "city"]]`
   — the right edge (`"Bangalore")]) …`) is cut off in both PDF page 5 and the
   corresponding photo; reconstructed from the visible list-comprehension logic
   (a 4-way `rng.choice` over case/space/spelling variants, as the data
   dictionary describes).
6. **`json.dump(...)` line endings for `help_center.json` / `golden_set.json`** —
   right edges cut off in the photos; the PDF (pages 6–7) shows them in full
   (`indent=1`, `{"doc_id": a, "text": b}` and `{"question": q, "expected_doc_id": d}`),
   and they were transcribed from the PDF.
7. **Section-header comments** (e.g. the `interactions` header noting
   "~92% sparse; user_id is NOT customers.csv's id") — dash counts in the
   `# -----` rulers are cosmetic and may differ by a character from the printed
   original; all wording was transcribed as printed. Comments do not affect
   any output.

## Files delivered by this gate

- `data/generate_data.py` — the generator, transcribed as printed (with the
  gamma-scale correction documented above).
- `data/restaurants.csv`, `data/customers.csv`, `data/orders.csv`,
  `data/anomaly_truth.csv`, `data/interactions.csv`, `data/tickets.csv`,
  `data/help_center.json`, `data/golden_set.json` — its 8 outputs.
- `GENERATOR_VERIFICATION.md` — this file.

## Recording cross-check (2026-12-05)

The user supplied a screen recording of the original generator script
(Google Colab on iPad, recorded on a phone; video 70.8 s, 720x1280 HEVC,
code sideways in frame). Frames were extracted at 1 fps (71 frames),
rotated upright, and read section by section against `data/generate_data.py`.

Sections verified from the recording, line by line:

- Header/docstring, imports, seed 2026, CITIES and CUISINES lists — match.
- Restaurants (240): rating normal(4.1, 0.4) clip 2.5-5.0, avg_prep normal(18, 5)
  clip 6-40, price_tier p=[0.4, 0.4, 0.2] — match.
- Customers (1800): seg p=[0.45, 0.35, 0.20]; mu = {0: (3, 280, 0.10, 0.05),
  1: (9, 420, 0.45, 0.10), 2: (5, 650, 0.15, 0.40)}; the four list
  comprehensions (1.2 / 45 / 0.06 / 0.05 spreads) — match.
- Orders variable definitions (the section missing from the photos):
  dist = gamma(2.2, 1.9) clip 0.4-18; prep from restaurant avg_prep + normal(0, 3)
  clip 4-50; load Poisson 2.0; weather p=[0.70, 0.22, 0.08]; hour array
  [2, 3, 5, 5, 3, 2, 2, 3, 6, 9, 9, 7, 4, 3] / 63; pay p=[0.5, 0.2, 0.2, 0.1];
  promo binomial(1, 0.3); items integers(1, 7); value formula (190, 45, clip 60,
  0.15 x price_tier-1); city from customer — all match.
  - peak line CONFIRMED exactly as reconstructed:
    `peak = ((hour >= 19) & (hour <= 21)).astype(int)`
  - eta line CONFIRMED: 12 + 4.2*dist + 0.9*prep + 1.8*load + 6*rain +
    14*heavy_rain + 5*peak + normal(0, 1) * (3 + 0.25*dist), clip min 8.
  - logit line CONFIRMED: -6.2 + 0.22*dist + 0.45*load + 1.5*heavy_rain +
    1.3*cod + 0.0012*value - 0.7*promo; cancel via sigmoid; ts line
    (2026-01-01 + 0-120 days + hour*60 + 0-60 minutes) — match.
- Orders DataFrame columns, refund_issued (binomial 0.01, "# leaky on purpose"),
  anomalies (120, items 25-40, value 14000-40000) — match.
- Deliberate-dirt block: 2400 date reformat, 1800 city noise, 1200 INR-text
  values, missing fractions 0.04 / 0.03 / 0.03, 240 weather "NA", 25 items=0,
  15 distance=-1.0, 400 duplicates (random_state=1), shuffle random_state=3
  — match.
- Interactions: U, I = 3000, 80; grp integers(0, 3, U); pairs from 20500 draws;
  liked = (cu[i] // 2) == grp[u]; ratings 4.4 / 2.2 + normal(0, 0.5), clip 1-5
  — match.
- Tickets: template dict T (all 30 phrases across the 6 categories) and tail
  list ["", " please help", " this is the third time", " urgent",
  " order placed yesterday", " very disappointed"]; 600-iteration loop — match.
- Help-center H: all 18 policy texts read and compared word for word — match
  (also consistent with the 130 / 142 character checks above).
- Golden set G: all 16 question / expected_doc_id pairs, in order — match.
- Self-report print block (3 lines) — match (partly finger-occluded in the
  final frames; every readable fragment agrees, and the reproduced output
  below is the same text).

Discrepancies found: **none** — no behavioural and no cosmetic differences
were found between the recording and the committed `data/generate_data.py`.
No fixes were applied and no git commit was made by this check.

Re-run after the cross-check (working tree only):

```
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

`git status` stayed clean after the re-run, i.e. the regenerated outputs are
byte-identical to the committed ones.
