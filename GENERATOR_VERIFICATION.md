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
