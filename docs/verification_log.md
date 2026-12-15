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
