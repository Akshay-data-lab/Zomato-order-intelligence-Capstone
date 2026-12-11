# Part C — Customer Intelligence: Segments, Anomalies and Recommendations

All numbers in sections 1–4 are printed by `scripts/partC_segments.py`
and all numbers in section 5 by `scripts/partC_recommender.py` (both
run from the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:.` in
front of the script path, seed 42 everywhere). Together they cover
brief Part C tasks 1–5: segmentation, segment profiles with PCA,
anomaly detection by three methods, the contamination sensitivity
with a deployment note, and the item-based restaurant recommender.
The scripts end with `PART C STAGE 1 COMPLETE — all assertions
passed.` and `PART C STAGE 2 COMPLETE — all assertions passed.`
respectively.

## 1. Segmentation: choosing K (task 1)

The four behavioural columns of `data/customers.csv` (1,800 customers)
— `monthly_orders`, `avg_order_value_inr`, `promo_share` and
`late_night_share` — are standardised (subtract the mean, divide by
the scale) so that no column dominates the distances just because of
its units:

| feature | mean | scale |
|---|---|---|
| monthly_orders | 5.4887 | 2.9008 |
| avg_order_value_inr | 397.9288 | 142.9643 |
| promo_share | 0.2306 | 0.1711 |
| late_night_share | 0.1344 | 0.1380 |

K-Means (10 initialisations, seed 42) is run for K from 2 to 7. Two
columns decide K: the within-cluster sum of squares (WCSS — how
tightly customers sit around their own segment centre; lower is
tighter, and the "elbow" is where extra segments stop buying much
tightness) and the Dunn index, computed from the brief's definition:
the minimum distance between points of different clusters divided by
the maximum distance between two points of the same cluster (higher
means compact, well-separated segments).

| K | WCSS | WCSS drop from previous K | Dunn | min inter-cluster distance | max intra-cluster distance | cluster sizes |
|---|---|---|---|---|---|---|
| 2 | 3587.0425 | — | 0.1740 | 1.0276 | 5.9042 | 958, 842 |
| 3 | 900.6426 | 74.89% | 0.3342 | 1.0276 | 3.0750 | 338, 842, 620 |
| 4 | 811.7905 | 9.87% | 0.0108 | 0.0333 | 3.0750 | 620, 427, 338, 415 |
| 5 | 741.7513 | 8.63% | 0.0138 | 0.0333 | 2.4213 | 433, 296, 338, 409, 324 |
| 6 | 702.1487 | 5.34% | 0.0282 | 0.0682 | 2.4213 | 292, 235, 338, 328, 322, 285 |
| 7 | 667.2131 | 4.98% | 0.0282 | 0.0682 | 2.4213 | 285, 171, 338, 241, 217, 340, 208 |

**Chosen K = 3, and both columns point to it.** The WCSS elbow is
unmistakable: going from K = 2 to K = 3 cuts WCSS by 74.89%
(3587.0425 → 900.6426), while K = 3 to K = 4 buys only a further
9.87%, and every later step buys less. The Dunn index agrees: it
peaks at K = 3 (0.3342, nearly double the K = 2 value of 0.1740) and
collapses at K = 4 (0.0108), because the fourth segment is carved out
of an existing one — the closest two customers in different segments
are then only 0.0333 apart, so the "new" segments touch each other.
Past K = 3 the extra segments split real groups rather than find new
ones, so K = 3 is the segmentation used below.

## 2. Segment profiles and PCA (task 2)

For K = 3, the size and the mean of every original (unscaled) feature
per segment, with a business name and one concrete action each:

| segment | business name | size | share | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|---|---|
| 0 | Late-night premium diners | 338 | 18.78% | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 1 | Occasional light spenders | 842 | 46.78% | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 2 | Frequent promo seekers | 620 | 34.44% | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

- **Late-night premium diners (338 customers, 18.78%).** They spend
  the most per order (INR 647.27 on average) and 40.16% of their
  ordering is late-night, far above the other segments. *Action:*
  protect late-night supply — guarantee rider cover and a curated
  late-night menu in their cities, since they spend the most per
  order and order after hours.
- **Occasional light spenders (842 customers, 46.78%).** The largest
  segment orders least often (3.06 orders a month), spends least per
  order (INR 280.62) and barely uses promos (0.1008) or orders late
  (0.0545). *Action:* reactivate gently — one low-cost reminder with
  a modest first-order-back offer, since they order rarely, spend
  least and rarely use promos.
- **Frequent promo seekers (620 customers, 34.44%).** They order by
  far the most (9.01 orders a month) at a mid-level basket
  (INR 421.31), and 45.08% of their orders use a promotion. *Action:*
  convert promo dependence into loyalty — replace blanket discounts
  with a points programme that rewards order frequency, since they
  order most but chase promotions.

**PCA.** Principal component analysis on the same four standardised
features finds the directions along which customers differ most:

| component | explained-variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The four ratios sum to 1.0000000000 (asserted within 1e-6 in the
script). **Three components are needed to keep 95% of the variance**
(cumulative 0.9724); two components keep 93.87%, just short. The
loadings show what the first two components mean:

| component | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|
| PC1 | 0.5505 | 0.5507 | 0.4816 | 0.4021 |
| PC2 | -0.4175 | 0.4267 | -0.5205 | 0.6105 |
| PC3 | 0.7218 | -0.1333 | -0.6791 | 0.0078 |
| PC4 | -0.0409 | 0.7048 | -0.1897 | -0.6823 |

PC1 loads positively on everything — it is an overall "engagement and
spend" axis. PC2 contrasts late-night, high-value ordering (positive
`late_night_share` 0.6105 and `avg_order_value_inr` 0.4267) against
frequent promo-driven ordering (negative `promo_share` -0.5205 and
`monthly_orders` -0.4175), which is exactly the late-night premium
versus frequent promo-seeker split. The two-dimensional PCA
coordinates of each cluster centroid:

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium diners | 1.4340 | 2.2305 |
| 1 | Occasional light spenders | -1.5106 | 0.0398 |
| 2 | Frequent promo seekers | 1.2697 | -1.2700 |

The centroids sit in three different corners of the PC1–PC2 plane —
occasional light spenders low on engagement (PC1 -1.5106), and the
two engaged segments separated by PC2 (late-night premium at 2.2305,
frequent promo seekers at -1.2700) — which is the same story the
profile table tells, compressed into two axes.

One limitation of PCA for these data: it only finds straight-line
(linear) combinations of the four features, so if the true segments
were curved or ring-shaped in feature space, the components would
mix them together instead of separating them. The components are
also chosen to maximise variance, not to separate segments, so a
low-variance feature that happened to be the one distinguishing two
segments could be pushed into PC3 or PC4 and lost in a
two-dimensional view.

## 3. Anomaly detection: three methods (task 3)

The cleaned orders (training and test together) hold 11,960 orders.
`data/anomaly_truth.csv` lists the 120 injected anomalous orders, and
all 120 are present in the cleaned orders; the truth file is used
only to score the methods, never to fit them. Missing numeric values
are imputed with the median (`distance_km` 479 missing, `prep_time_min`
360, `rider_load` 359; `items` and `order_value_inr` have none).

Order value is extreme by construction: mean INR 1,019.23, sample
standard deviation INR 2,721.49, median INR 710.00, skewness 10.4566
(the same figure Part A reported), maximum INR 39,937.00. Normal
orders reach at most INR 2,738.00 and 6 items, while the injected
anomalies start at INR 14,264.00 and 25 items — so on this labelled
set the abnormal baskets are separated from normal ones by a wide
gap, which the results below should be read against.

The three methods:

- **(a) z-score rule** on `order_value_inr`: flag absolute z above 3.
  With the inflated mean and standard deviation, that means flagging
  values above INR 9,183.68 (the lower cut, INR -7,145.23, flags
  nothing).
- **(b) IQR rule** on `order_value_inr`: Q1 = INR 405.00,
  Q3 = INR 1,064.00, IQR = INR 659.00, fences
  [INR -583.50, INR 2,052.50].
- **(c) Isolation forest** (contamination 0.01, seed 42) on the five
  features `items`, `order_value_inr`, `distance_km`,
  `prep_time_min` and `rider_load`.

Scored against `anomaly_truth.csv`:

| method | flagged | true positives | false positives | false negatives | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| z-score (\|z\| > 3 on order_value_inr) | 120 | 120 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences on order_value_inr | 156 | 120 | 36 | 0 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01) | 120 | 117 | 3 | 3 | 0.9750 | 0.9750 | 0.9750 |

The z-score rule is perfect on this labelled set — but only because
every injected anomaly (minimum INR 14,264.00) clears even its
masking-inflated threshold of INR 9,183.68, and no normal order
(maximum INR 2,738.00) comes close. The IQR rule also catches all
120 anomalies (recall 1.0000) but its upper fence of INR 2,052.50
sits inside the normal range, so it adds 36 false positives and
precision falls to 0.7692. The isolation forest flags exactly 120
orders and gets 117 of them right (precision, recall and F1 all
0.9750), using basket size alongside value rather than value alone.

## 4. Contamination sensitivity and deployment note (task 4)

Rerunning the isolation forest at contamination 0.005, 0.01 and 0.02
(same features, same seed):

| contamination | flagged | true positives | false positives | false negatives | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 0 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 3 | 3 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 120 | 0 | 0.5000 | 1.0000 | 0.6667 |

Contamination is effectively a flagging budget: 0.005 flags only 60
orders, all truly anomalous, but misses half of them (recall
0.5000); 0.02 catches all 120 but flags 240, so half the flags are
false alarms (precision 0.5000). The 0.01 setting balances the two
errors at F1 0.9750, and its row reproduces the task-3 isolation
forest row exactly (asserted in the script).

**Deployment note (92 words, limit 120):**

> Deploy the isolation forest at contamination 0.01 as the primary
> screen: it flags 120 orders at precision, recall and F1 of 0.975
> using basket size as well as value, while 0.005 halves recall and
> 0.02 halves precision. The z-score rule is perfect on this labelled
> set, but it is brittle here: order value is strongly right-skewed
> (skewness 10.4566), so the injected extremes inflate the mean and
> standard deviation and push the flagging threshold to INR 9,183.68
> — masking. Smaller abnormal baskets would slip under it; the forest
> has no such single-column threshold.

## 5. Item-based restaurant recommender (task 5)

The recommender works on `data/interactions.csv`: 19,694 ratings
from 2,996 users present (user_id 1–3000; four ids never rated
anything) over 80 restaurants (restaurant_id 1–80). The
user–restaurant matrix of users present is therefore 2,996 × 80 =
239,680 cells with 19,694 filled, so its **sparsity is 0.9178
(91.78% empty)**; counted over all 3,000 possible user ids the
sparsity is 0.9179 (91.79% empty). Each user rated only 6.5734
restaurants on average (median 6, minimum 1, maximum 17), and the
mean rating over all interactions is 2.9352. This panel's user_id
is its own rating panel, not the `customers.csv` id from sections
1–2.

**Hold-out evaluation.** 20 percent of the ratings are held out at
random (seed 42): 15,755 training ratings and 3,939 test ratings.
The user–restaurant matrix is built from the training ratings only
(2,991 users × 80 restaurants), each user's ratings are mean-centred
by that user's mean over their training ratings, and item–item
cosine similarity is computed between the mean-centred restaurant
columns, with an unrated entry counting as 0. The similarity matrix
is 80 × 80 with diagonal 1.0; off-diagonal similarities range from
-0.1081 to 0.0996 and only a 0.3487 share of them is positive —
the similarities are weak because, at 91.78% sparsity, any two
restaurants share very few users who rated both, so their centred
columns barely overlap.

**Neighbour rule.** To predict user u's rating of restaurant i,
take the restaurants u rated in the training data that have
*positive* similarity to i, keep the (at most) 10 with the highest
similarity (ties broken by smaller restaurant_id), and predict u's
mean plus the sum of (similarity × u's centred rating) over those
neighbours, divided by the sum of the absolute similarities of
those neighbours. If u has no neighbour with positive similarity,
the prediction is u's mean; if u has no training rating at all,
the prediction is the global training mean (2.9384). On the 3,939
held-out ratings, 3,356 predictions used neighbours, 573 fell back
to the user's mean and 10 fell back to the global mean — the
fallbacks are a direct consequence of the sparsity: with a median
of only 6 ratings per user and only a 0.3487 share of similarities
positive, many (user, restaurant) pairs have no usable neighbour.

| predictor | test RMSE |
|---|---|
| Global training mean (2.9384 for every rating) | 1.1751 |
| Item-based (neighbour rule above) | 1.0055 |

**The item-based predictor is lower**, by 0.1697 (14.44%). Even with
weak similarities and 583 of 3,939 predictions falling back to a
mean, knowing which restaurants a user rated above or below their
own average carries real signal about a held-out rating; the
global-mean predictor, by construction, knows nothing about the
user or the restaurant at all. The gain is bounded by the sparsity:
most of the matrix is empty, so most similarities rest on the few
users who happened to rate both restaurants.

**Final top-5 lists.** The same method is refitted on all 19,694
ratings (the held-out ratings then count as known), every
restaurant the user already rated anywhere in `interactions.csv`
is excluded, and candidates are ordered by predicted rating
compared after rounding to 6 decimals, ties broken by smaller
restaurant_id.

User 1 has 7 ratings (mean 2.1429; already rated 18, 33, 39, 45,
67, 75, 77):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

User 2 has 6 ratings (mean 3.0000; already rated 6, 7, 12, 23, 33,
39):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

User 3 has only 3 ratings (mean 2.6667; already rated 2, 28, 39,
with restaurant 28 the only one rated above his mean, at 4):

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

User 3's list is decided entirely by the tie-break: 21 of his 77
candidate restaurants tie at the top predicted rating of 4.000000
(rounded to 6 decimals), so the five smallest restaurant_ids among
the tied candidates — 1, 11, 12, 13, 14 — form the list. This is
the expected behaviour for a user with very few ratings: with only
one above-mean rating to learn from, the neighbour rule can say
"similar to the one restaurant he liked" about many candidates but
cannot rank among them. Users 1 and 2, with more ratings, get
strictly ordered lists (1 of 73 and 1 of 74 candidates tied at
their top predicted rating respectively). All three lists exclude
every restaurant the user already rated, and all three match the
brief's reference run exactly (asserted in the script).
