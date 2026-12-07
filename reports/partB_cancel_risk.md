# Part B Stage 2 — Cancellation-Risk Classification Model

All numbers in this report are printed by `scripts/partB_cancel.py`
(run from the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_cancel.py`,
seed 42 everywhere). Environment: python 3.12.3,
pandas 2.1.4, numpy 1.26.4, scipy 1.11.4,
scikit-learn 1.9.1, xgboost 3.4.1, imbalanced-learn 0.14.2,
shap 0.54.1, joblib 1.6.0.
The script prints every number quoted here, and ends with
`PART B STAGE 2 COMPLETE — all assertions passed.`

## 1. Problem framing (task 9)

The business brief is "catch orders that are about to be cancelled, so
the platform can intervene while there is still time". Translated into
a precise ML problem:

| element | definition |
|---|---|
| target | `cancelled` — 1 if the order was cancelled, 0 otherwise |
| problem type | supervised binary classification (a rare positive class) |
| success metric | PR-AUC (average precision) — see below |
| business costs | a missed cancellation (false negative) costs **INR 120**; a false alarm (false positive) costs **INR 15** |
| features | the same order-time features as Stage 1 (`src/features.py`: `build_features`), so nothing known only after the outcome is used |

**Class counts.** About 1 in 15 orders is cancelled:

| split | cancelled | not cancelled | total | positive rate |
|---|---|---|---|---|
| train | 626 | 8,942 | 9,568 | 0.0654 |
| test | 157 | 2,235 | 2,392 | 0.0656 |

**The dummy "never cancelled" classifier** — predict 0 for every order
— already scores **0.9346 accuracy on train and 0.9344 on test** while
catching none of the cancellations. That is why accuracy is a poor
metric here: it rewards doing nothing, because the 93.5% majority
class dominates it. A no-skill ranker has PR-AUC equal to the positive
rate: **0.0654 (train) / 0.0656 (test)** — that is the floor every model
must beat.

**Why ROC-AUC is also poor here, and PR-AUC is preferred.** ROC-AUC
averages performance over all thresholds and is dominated by the huge
majority class, so it stays high (0.76 for the clean logistic model,
section 3) even when the ranking among the rare cancelled orders is
weak. PR-AUC (average precision) looks only at the precision–recall
trade-off on the rare positive class, so it measures exactly what the
business cares about: among the orders flagged as risky, how many
really cancel, and how many of the real cancellations get flagged. All
model selection in this stage uses mean cross-validated PR-AUC.

## 2. Leakage demonstration (task 10)

`refund_issued` and `delivery_time_min` are recorded only after the
order outcome, so neither exists at the moment a cancellation-risk
prediction must be made. `build_features` already excludes both (see
the leakage register in `reports/partB_eta_model.md`); this task shows
what happens if they are wrongly used anyway, with a logistic model
that adds them to the clean feature set:

| model | test ROC-AUC | test PR-AUC |
|---|---|---|
| WITH leak features (`refund_issued` + `delivery_time_min`) | **0.9976** | **0.9527** |
| WITHOUT leak features (clean logistic) | 0.7642 | 0.2443 |

The leak inflates test ROC-AUC by **+0.2334** (0.7642 → 0.9976). It is
not a better model, it is a cheat: `refund_issued` is 1.0 for every
cancelled train order and 0.0111 for non-cancelled ones — it is nearly
the target itself, written down after the outcome. The leaked model is
unusable at order time because neither feature exists yet when the
prediction must be made, so both stay excluded and every model from
here on uses only the clean feature set.

## 3. Logistic regression at the default 0.5 threshold (task 11)

Logistic regression (default settings, no class weights) on the clean
features, evaluated on the test set at the default threshold 0.5:

| | predicted not cancelled | predicted cancelled |
|---|---|---|
| actually not cancelled | TN = 2,231 | FP = 4 |
| actually cancelled | FN = 151 | TP = 6 |

Precision **0.6000**, recall **0.0382**, F1 **0.0719** — each computed
by hand from the confusion cells in the script
(precision = TP / (TP + FP), recall = TP / (TP + FN),
F1 = 2·TP / (2·TP + FP + FN)) and asserted to match scikit-learn's
values. Test ROC-AUC **0.7642**, test PR-AUC **0.2443**, and the test
cost at 0.5 is **7,600.33 INR per 1,000 orders**.

At 0.5 the model catches only 6 of the 157 test cancellations
(recall 0.0382): with only 6.5% positives, the default threshold is far
too high for a cost of INR 120 per miss versus INR 15 per false alarm.
That is why section 6 retunes the threshold instead of accepting 0.5.

## 4. Resampling comparison (task 12)

Five candidates compared on the **same** stratified 5-fold
cross-validation folds (shuffle, seed 42) on the training set only,
scored by mean PR-AUC. SMOTE and ADASYN run only inside the training
folds, through `imblearn.pipeline.Pipeline`, so no synthetic minority
sample ever leaks into a validation fold:

| candidate | mean CV PR-AUC | std | per-fold PR-AUC |
|---|---|---|---|
| (a) logistic, default | **0.2046** | 0.0213 | 0.2131, 0.2318, 0.2030, 0.2085, 0.1667 |
| (b) logistic, `class_weight="balanced"` | 0.1990 | 0.0226 | 0.1934, 0.2384, 0.1940, 0.2008, 0.1684 |
| (c) logistic + SMOTE (inside folds) | 0.1988 | 0.0184 | 0.1947, 0.2241, 0.1896, 0.2137, 0.1719 |
| (c-alt) logistic + ADASYN (inside folds) | 0.1976 | 0.0193 | 0.1881, 0.2224, 0.1848, 0.2186, 0.1741 |
| (d) random forest, `class_weight="balanced"` (200 trees) | 0.1845 | 0.0180 | 0.1915, 0.1946, 0.1704, 0.2081, 0.1579 |
| (e) XGBoost, `scale_pos_weight` = neg/pos = 8,942/626 = 14.2843 | 0.1529 | 0.0201 | 0.1481, 0.1775, 0.1253, 0.1741, 0.1394 |

**Winner by mean CV PR-AUC: (a) plain logistic regression, 0.2046**
— about three times the no-skill PR-AUC of 0.0654. The differences
among (a)–(c-alt) are small (0.198–0.205, within a standard deviation
of each other), but the ranking is clear on one point: class weights,
SMOTE, ADASYN and the tree ensembles do **not** improve the ranking.
That is expected — resampling changes the operating point (it shifts
probabilities upward so more positives cross a fixed threshold), not
the ordering of orders by risk, and PR-AUC measures the ordering. The
cost asymmetry is therefore handled where it belongs: by retuning the
decision threshold (section 6), not by resampling. The winning model
is the plain logistic regression, refit on the whole training set and
saved as `models/cancel_pipeline.joblib` (section 8).

## 5. Decision tree: unlimited vs pruned (task 13)

**Unlimited tree** (no depth limit): depth **28**, **803 leaves**, mean
CV PR-AUC **0.0835** (std 0.0032) — barely above the no-skill 0.0654.
It memorises the training set and generalises badly.

**Gini impurity at the root, hand-computed.** From the train class
counts (626 of 9,568 cancelled, p₁ = 0.0654): Gini = 1 − p₀² − p₁² =
**0.1222916096**, exactly equal to the fitted tree's
`tree_.impurity[0]` (asserted within 1e-9 in the script).

**Pruning.** Cost-complexity pruning gives 254 candidate alphas
(0.000000 to 0.002433). Every alpha whose refit tree has depth 1 to 4
was cross-validated (depth 0 is a single leaf with no rule to print,
so it is excluded):

| `ccp_alpha` | depth | mean CV PR-AUC | std |
|---|---|---|---|
| 0.000553 | 4 | 0.1389 | 0.0169 |
| **0.000555** | **4** | **0.1391** | 0.0166 |
| 0.000560 | 3 | 0.1391 | 0.0166 |
| 0.000649 | 3 | 0.1348 | 0.0156 |
| 0.000685 | 3 | 0.1348 | 0.0156 |
| 0.001258 | 2 | 0.1163 | 0.0084 |
| 0.001911 | 1 | 0.1015 | 0.0113 |

**Chosen pruned tree: `ccp_alpha` = 0.000555, depth 4, 7 leaves**,
mean CV PR-AUC **0.1391** (std 0.0166) versus 0.0835 unlimited —
pruning nearly doubles the tree's PR-AUC. Its test PR-AUC is 0.1679
(reporting figure) with test ROC-AUC 0.7164, still below the logistic
model's 0.2443, so the tree is kept as the interpretable model, not
the deployed one.

**Pruned rules as text (depth at most 4).** The tree splits on
standardised numerics (the pipeline scales them), so the rules are
shown here with numeric thresholds converted back to original units
(rupees and kilometres); one-hot dummies are 0/1 indicators, so
`payment_mode_cod <= 0.50` means "not cash on delivery":

```
|--- distance_km <= 8.27
|   |--- payment_mode_cod <= 0.50  (not payment_mode_cod)
|   |   |--- order_value_inr <= 1073.50
|   |   |   |--- class: 0 (n=5324, cancelled share 0.027)
|   |   |--- order_value_inr >  1073.50
|   |   |   |--- class: 0 (n=1779, cancelled share 0.076)
|   |--- payment_mode_cod >  0.50  (payment_mode_cod)
|   |   |--- order_value_inr <= 1150.00
|   |   |   |--- class: 0 (n=1353, cancelled share 0.092)
|   |   |--- order_value_inr >  1150.00
|   |   |   |--- order_value_inr <= 1160.50
|   |   |   |   |--- class: 1 (n=7, cancelled share 0.857)
|   |   |   |--- order_value_inr >  1160.50
|   |   |   |   |--- class: 0 (n=311, cancelled share 0.232)
|--- distance_km >  8.27
|   |--- weather_heavy_rain <= 0.50  (not weather_heavy_rain)
|   |   |--- class: 0 (n=734, cancelled share 0.163)
|   |--- weather_heavy_rain >  0.50  (weather_heavy_rain)
|   |   |--- class: 0 (n=60, cancelled share 0.400)
```

The tree's story is readable: cancellations concentrate in long
trips — orders over 8.27 km cancel at 16.3% even in normal weather and
40.0% in heavy rain (60 orders), against 2.7% for short, non-COD,
low-value orders. The single "cancelled" leaf is tiny (7 orders,
cash-on-delivery, order value between INR 1,150 and 1,160.50) and is a
memorised pocket, not a business rule — the tree is useful for the
distance and weather pattern, not for that leaf.

## 6. Threshold tuning (task 14)

The winning logistic model was scored out-of-fold on the training set
(stratified 5-fold CV, seed 42 — the threshold never sees the test
set). Thresholds 0.05 to 0.95 in steps of 0.01 were swept with cost =
(120·FN + 15·FP) / n, scaled to INR per 1,000 orders:

- Minimum out-of-fold cost **6,158.03 INR per 1,000 orders at
  threshold 0.10** (cost at 0.5: 7,755.54 — retuning saves 1,597.51
  per 1,000 orders on the training folds).
- The chosen threshold **0.10** is saved in
  `models/cancel_threshold.json` (with the model name, the two costs
  and the sweep definition).

**Final test metrics at the fixed threshold 0.10** (threshold chosen
on training out-of-fold probabilities only, then applied once to the
test set):

| | predicted not cancelled | predicted cancelled |
|---|---|---|
| actually not cancelled | TN = 1,883 | FP = 352 |
| actually cancelled | FN = 76 | TP = 81 |

Precision **0.1871**, recall **0.5159**, F1 **0.2746** (hand-computed
from the confusion cells, verified against scikit-learn). Test
PR-AUC **0.2443**, test ROC-AUC **0.7642** (threshold-free, so the
same as at 0.5).

| decision rule | test cost (INR per 1,000 orders) |
|---|---|
| tuned threshold 0.10 | **6,020.07** |
| default threshold 0.5 | 7,600.33 |
| dummy "never cancelled" | 7,876.25 |

Retuning saves **1,580.26 INR per 1,000 orders** against the 0.5
threshold and **1,856.18** against doing nothing. In plain terms: at
0.10 the model catches 81 of the 157 test cancellations (51.6%,
against 6 at 0.5) at the price of flagging 352 orders that do not
cancel — about 4.3 false alarms per caught cancellation. That is the
right trade at INR 120 per miss versus INR 15 per false alarm, but it
also sets the operating guidance: a flag should trigger a cheap
intervention (a confirmation call or message), never an automatic
order block, because four out of five flags are false alarms.

## 7. SHAP explanations for the tree model (task 15)

SHAP values were computed for the XGBoost tree model (the task 12(e)
configuration: 300 trees, depth 6, `scale_pos_weight` = 14.2843,
refit on the whole training set) with `shap.TreeExplainer`. Values are
in raw-margin units (the log-odds score before the sigmoid), so the
base value plus the SHAP values of one order reconstructs that order's
raw margin exactly: over all 2,392 test rows the largest error is
**6.20e-06**, within the required 1e-4 (asserted in the script). The
base value (expected raw margin) is **0.3479**.

**Global top 5 features** by mean |SHAP| over the test set:

| rank | feature | mean \|SHAP\| |
|---|---|---|
| 1 | `distance_km` | 0.8528 |
| 2 | `order_value_inr` | 0.7768 |
| 3 | `payment_mode_cod` | 0.4746 |
| 4 | `avg_prep_min` | 0.4348 |
| 5 | `promo_used` | 0.3150 |

Distance and order value dominate, matching the pruned tree's splits
(section 5) and the ETA model's findings (section 5 of the Stage 1
report): long, expensive orders are the risky ones, and cash on
delivery adds risk.

**Three test orders** (highest / median / lowest predicted risk by the
XGBoost model), with base value 0.3479 and their top-3 contributions:

| order | order_id | predicted risk | raw margin | top-3 contributions (SHAP) |
|---|---|---|---|---|
| highest risk (test row 2138) | 106784 | 0.9655 | 3.3314 = 0.3479 + 2.9835 | `distance_km` +1.4374, `payment_mode_cod` +1.1018, `avg_prep_min` −0.3300 |
| median risk (test row 249) | 100869 | 0.0413 | −3.1458 = 0.3479 + (−3.4937) | `order_value_inr` −1.4470, `avg_prep_min` −1.0070, `payment_mode_cod` +0.7490 |
| lowest risk (test row 412) | 100533 | 0.0001 | −9.2652 = 0.3479 + (−9.6131) | `order_value_inr` −2.5668, `distance_km` −1.9708, `rating` −1.4643 |

Read the highest-risk order as: a long trip paid cash on delivery
pushed the score up by 1.44 + 1.10, and only a short prep time pulled
it back slightly. The median order sits at 4.1% risk because a low
order value and short prep time push the score down, partly offset by
cash on delivery. The lowest-risk order is a short, cheap order from a
highly rated restaurant — every signal points the same way.

## 8. Artefact (task 16)

The final pipeline is saved as `models/cancel_pipeline.joblib`
(joblib, `compress=3`): **3.4 KB** (0.00 MB, far under the 25 MB
limit), SHA-256
`c6aece89481b10c8b76629ab44f433a1da27a94e754e6c1e09809c1817e1ac27`.
Its first step is `FunctionTransformer(build_features, kw_args=
{"freq_counts": ...})`, so it carries the restaurant frequency counts
with it. It was reloaded from disk and used to predict five rows of
`data/test.csv`: predicted risks 0.0378, 0.0412, 0.0185, 0.0216,
0.1492 — flagged at the saved threshold 0.10 as 0, 0, 0, 0, 1.
`models/cancel_threshold.json` holds the threshold 0.10 with the
out-of-fold cost it was chosen on (6,158.03 INR per 1,000 orders).

**A model file must never be loaded from an untrusted source:** a
pickled pipeline can run arbitrary code when it is loaded, so only load
`models/cancel_pipeline.joblib` files that come from this repository's
own builds.

**Limitations.** The cancellation signal in this data is weak: the best
model reaches PR-AUC 0.2443 against a no-skill 0.0656, which is a real
improvement but still means most flagged orders do not cancel
(precision 0.1871 at the tuned threshold). The model cannot see the
kitchen's actual prep time, the assigned rider's load, or anything
about the customer beyond this one order — all deliberately excluded
as not-known-at-order-time (section 2) — so a genuinely unpredictable
cancellation will still surprise it. The tuned threshold is only as
good as the stated costs: if a missed cancellation ever costs more or
less than INR 120, the threshold in `models/cancel_threshold.json`
must be re-derived from the same sweep, not hand-adjusted.

## 9. Files produced

- `src/features.py` — added `make_cancel_pipeline`, the same
  `build_features`-first pipeline builder as Stage 1, for classifiers.
- `scripts/partB_cancel.py` — the Stage 2 script (tasks 9–16).
- `models/cancel_pipeline.joblib` — the final logistic pipeline (3.4 KB).
- `models/cancel_threshold.json` — the tuned threshold 0.10 and its costs.
- `reports/partB_cancel_risk.md` — this report.
- `requirements.txt` — added `imbalanced-learn==0.14.2` and `shap==0.54.1`.
