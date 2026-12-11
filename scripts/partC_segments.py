"""Part C Stage 1 — Customer segmentation and anomaly detection.

Covers brief Part C tasks 1-4 (the recommender, task 5, is Stage 2 and
is deliberately not built here).

Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \
        python scripts/partC_segments.py

Segmentation (tasks 1-2): the four behavioural columns of
``data/customers.csv`` are standardised, K-Means (10 initialisations,
seed 42) is run for K = 2..7, and K is chosen from the within-cluster
sum of squares (WCSS, the elbow) together with the Dunn index computed
from its definition: the minimum distance between points of different
clusters divided by the maximum distance between two points of the
same cluster. Segment profiles use the original (unscaled) features.
PCA is fitted on the same four standardised features.

Anomaly detection (tasks 3-4): on the cleaned orders (training and
test together, missing numeric values imputed with the median), three
methods flag abnormal baskets -- (a) the z-score rule on
``order_value_inr`` (absolute z above 3), (b) the interquartile-range
rule on ``order_value_inr``, and (c) an isolation forest
(contamination 0.01, seed 42) on ``items``, ``order_value_inr``,
``distance_km``, ``prep_time_min`` and ``rider_load``. Each method is
scored against ``data/anomaly_truth.csv``, which is used only for
scoring, never for fitting or threshold choice. The isolation forest
is then rerun at contamination 0.005, 0.01 and 0.02 (sensitivity).

All printed numbers are quoted in
``reports/partC_customer_intelligence.md`` (sections 1-4).
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42
CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def dunn_index(X, labels):
    """Dunn index from the definition in the brief.

    Minimum distance between points of different clusters, divided by
    the maximum distance between two points of the same cluster
    (the largest cluster diameter). Higher is better: compact,
    well-separated clusters.
    """
    distances = squareform(pdist(X))
    clusters = [np.where(labels == k)[0] for k in np.unique(labels)]
    min_inter = min(
        distances[np.ix_(clusters[i], clusters[j])].min()
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    )
    max_intra = max(
        distances[np.ix_(idx, idx)].max() for idx in clusters
    )
    return float(min_inter / max_intra), float(min_inter), float(max_intra)


def score_flags(name, flagged, is_truth):
    """Flagged count, true positives, precision, recall and F1."""
    flagged = np.asarray(flagged, dtype=bool)
    is_truth = np.asarray(is_truth, dtype=bool)
    tp = int((flagged & is_truth).sum())
    fp = int((flagged & ~is_truth).sum())
    fn = int((~flagged & is_truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    row = {
        "method": name,
        "flagged": int(flagged.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return row


def main():
    # ------------------------------------------------------------------
    # Task 1 — Segmentation: standardise, K-Means K=2..7, WCSS + Dunn
    # ------------------------------------------------------------------
    print("--- Task 1: customer segmentation (K-Means, K = 2..7) ---")
    customers = pd.read_csv("data/customers.csv")
    print(f"customers.csv rows: {len(customers)}")
    assert len(customers) == 1800
    assert customers[CUSTOMER_FEATURES].isna().sum().sum() == 0

    scaler = StandardScaler()
    X = scaler.fit_transform(customers[CUSTOMER_FEATURES])
    print("Standardisation (mean / scale of each behavioural column):")
    for feature, mean, scale in zip(
        CUSTOMER_FEATURES, scaler.mean_, scaler.scale_
    ):
        print(f"  {feature}: mean={mean:.4f}, scale={scale:.4f}")

    k_rows = []
    fits = {}
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        dunn, min_inter, max_intra = dunn_index(X, labels)
        fits[k] = (model, labels)
        k_rows.append(
            {
                "K": k,
                "WCSS": float(model.inertia_),
                "Dunn": dunn,
                "min_inter_cluster_distance": min_inter,
                "max_intra_cluster_distance": max_intra,
                "cluster_sizes": ", ".join(
                    str(int(n)) for n in np.bincount(labels)
                ),
            }
        )
    k_table = pd.DataFrame(k_rows)
    k_table["WCSS_drop_from_previous_pct"] = (
        -k_table["WCSS"].pct_change() * 100
    )
    print("\nK selection table (WCSS = within-cluster sum of squares):")
    print(k_table.round(4).to_string(index=False))

    # The choice must follow from both columns: the elbow is where the
    # WCSS drop collapses, and the Dunn index peaks at the same K.
    best_dunn_k = int(k_table.loc[k_table["Dunn"].idxmax(), "K"])
    drop_2_to_3 = float(
        k_table.loc[k_table["K"] == 3, "WCSS_drop_from_previous_pct"].iloc[0]
    )
    drop_3_to_4 = float(
        k_table.loc[k_table["K"] == 4, "WCSS_drop_from_previous_pct"].iloc[0]
    )
    print(f"\nK with the highest Dunn index: {best_dunn_k}")
    print(f"WCSS drop K=2 -> K=3: {drop_2_to_3:.2f}%")
    print(f"WCSS drop K=3 -> K=4: {drop_3_to_4:.2f}%")
    chosen_k = 3
    assert best_dunn_k == chosen_k, "Dunn peak is not at the chosen K"
    assert drop_2_to_3 > 5 * drop_3_to_4, "no clear elbow at K=3"
    print(f"Chosen K: {chosen_k} (elbow in WCSS and Dunn peak agree)")

    # ------------------------------------------------------------------
    # Task 2 — Segment profiles (unscaled) and PCA to 95% variance
    # ------------------------------------------------------------------
    print("\n--- Task 2: segment profiles and PCA ---")
    model, labels = fits[chosen_k]
    customers = customers.assign(segment=labels)
    profiles = customers.groupby("segment")[CUSTOMER_FEATURES].mean()
    sizes = customers.groupby("segment").size().rename("size")
    profile_table = pd.concat([sizes, profiles], axis=1)
    profile_table["share_pct"] = profile_table["size"] / len(customers) * 100
    print("Segment profiles (size and mean of every unscaled feature):")
    print(profile_table.round(4).to_string())

    # Business names follow the profiles, not the arbitrary label order:
    # highest late-night share, then highest order frequency, then rest.
    late_night_seg = int(profiles["late_night_share"].idxmax())
    remaining = [s for s in profiles.index if s != late_night_seg]
    frequent_seg = int(profiles.loc[remaining, "monthly_orders"].idxmax())
    occasional_seg = [s for s in remaining if s != frequent_seg][0]
    names = {
        late_night_seg: "Late-night premium diners",
        frequent_seg: "Frequent promo seekers",
        occasional_seg: "Occasional light spenders",
    }
    actions = {
        late_night_seg: (
            "Protect late-night supply: guarantee rider cover and a "
            "curated late-night menu in their cities, since they spend "
            "the most per order and order after hours."
        ),
        frequent_seg: (
            "Convert promo dependence into loyalty: replace blanket "
            "discounts with a points programme that rewards order "
            "frequency, since they order most but chase promotions."
        ),
        occasional_seg: (
            "Reactivate gently: one low-cost reminder with a modest "
            "first-order-back offer, since they order rarely, spend "
            "least and rarely use promos."
        ),
    }
    for seg in sorted(names):
        print(f"Segment {seg}: {names[seg]}")
        print(f"  action: {actions[seg]}")
    assert profile_table["size"].sum() == len(customers)

    pca = PCA(random_state=SEED)
    pca.fit(X)
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    n_95 = int(np.argmax(cumulative >= 0.95) + 1)
    print("\nPCA on the four standardised features:")
    for i, (ratio, cum) in enumerate(zip(ratios, cumulative), start=1):
        print(f"  PC{i}: explained_variance_ratio={ratio:.4f}, "
              f"cumulative={cum:.4f}")
    print(f"Sum of explained-variance ratios: {ratios.sum():.10f}")
    assert abs(ratios.sum() - 1.0) < 1e-6
    print(f"Components needed to keep 95% of the variance: {n_95} "
          f"(cumulative {cumulative[n_95 - 1]:.4f})")
    print("PCA loadings (rows = components, columns = features):")
    loadings = pd.DataFrame(
        pca.components_,
        index=[f"PC{i}" for i in range(1, 5)],
        columns=CUSTOMER_FEATURES,
    )
    print(loadings.round(4).to_string())

    centroid_pca = pca.transform(model.cluster_centers_)[:, :2]
    print("\nTwo-dimensional PCA coordinates of each cluster centroid:")
    for seg in range(chosen_k):
        print(f"  segment {seg} ({names[seg]}): "
              f"PC1={centroid_pca[seg, 0]:.4f}, "
              f"PC2={centroid_pca[seg, 1]:.4f}")

    # ------------------------------------------------------------------
    # Task 3 — Anomaly detection, three methods
    # ------------------------------------------------------------------
    print("\n--- Task 3: anomaly detection (three methods) ---")
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    orders = pd.concat([train, test], ignore_index=True)
    truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
    is_truth = orders["order_id"].isin(truth_ids).to_numpy()
    print(f"Cleaned orders (train + test together): {len(orders)}")
    print(f"Injected anomalies in anomaly_truth.csv: {len(truth_ids)}")
    print(f"Of those, present in the cleaned orders: {int(is_truth.sum())}")
    assert len(orders) == 11960
    assert int(is_truth.sum()) == len(truth_ids) == 120

    missing = orders[ANOMALY_FEATURES].isna().sum()
    print("Missing values per anomaly feature (median-imputed):")
    print(missing.to_string())
    anomaly_X = orders[ANOMALY_FEATURES].fillna(
        orders[ANOMALY_FEATURES].median()
    )
    assert anomaly_X.isna().sum().sum() == 0

    value = orders["order_value_inr"]
    print(f"\norder_value_inr: mean={value.mean():.2f}, "
          f"std (sample)={value.std():.2f}, median={value.median():.2f}, "
          f"skewness={value.skew():.4f}, max={value.max():.2f}")
    print(f"Normal orders: max order_value_inr="
          f"{value[~is_truth].max():.2f}, max items="
          f"{orders.loc[~is_truth, 'items'].max()}")
    print(f"Injected anomalies: min order_value_inr="
          f"{value[is_truth].min():.2f}, min items="
          f"{orders.loc[is_truth, 'items'].min()}")

    # (a) z-score rule on order_value_inr, absolute z above 3.
    z_scores = (value - value.mean()) / value.std()
    z_threshold = value.mean() + 3 * value.std()
    print(f"\nz-score rule: flag |z| > 3, i.e. order_value_inr above "
          f"{z_threshold:.2f} (or below {value.mean() - 3 * value.std():.2f})")
    z_flagged = (z_scores.abs() > 3).to_numpy()

    # (b) Interquartile-range rule on order_value_inr.
    q1, q3 = value.quantile(0.25), value.quantile(0.75)
    iqr = q3 - q1
    lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    print(f"IQR rule: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
          f"fences [{lower_fence:.2f}, {upper_fence:.2f}]")
    iqr_flagged = ((value < lower_fence) | (value > upper_fence)).to_numpy()

    # (c) Isolation forest, contamination 0.01, seed 42, five features.
    forest = IsolationForest(contamination=0.01, random_state=SEED)
    forest_flagged = forest.fit_predict(anomaly_X) == -1
    print(f"Isolation forest: contamination=0.01, seed={SEED}, "
          f"features={ANOMALY_FEATURES}")

    anomaly_rows = [
        score_flags("z-score (|z| > 3 on order_value_inr)",
                    z_flagged, is_truth),
        score_flags("IQR fences on order_value_inr", iqr_flagged, is_truth),
        score_flags("Isolation forest (contamination 0.01)",
                    forest_flagged, is_truth),
    ]
    anomaly_table = pd.DataFrame(anomaly_rows)
    print("\nAnomaly results scored against anomaly_truth.csv:")
    print(anomaly_table.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # Task 4 — Contamination sensitivity and deployment note
    # ------------------------------------------------------------------
    print("\n--- Task 4: isolation-forest sensitivity ---")
    sensitivity_rows = []
    for contamination in (0.005, 0.01, 0.02):
        model_if = IsolationForest(
            contamination=contamination, random_state=SEED
        )
        flagged = model_if.fit_predict(anomaly_X) == -1
        sensitivity_rows.append(
            score_flags(f"contamination {contamination}",
                        flagged, is_truth)
        )
    sensitivity_table = pd.DataFrame(sensitivity_rows)
    print(sensitivity_table.round(4).to_string(index=False))

    # The 0.01 row must reproduce the task-3 isolation-forest row.
    assert (
        sensitivity_rows[1]["flagged"] == anomaly_rows[2]["flagged"]
        and sensitivity_rows[1]["true_positives"]
        == anomaly_rows[2]["true_positives"]
    )
    print("Sensitivity check: contamination 0.01 reproduces the "
          "task-3 isolation-forest row.")

    deployment_note = (
        "Deploy the isolation forest at contamination 0.01 as the "
        "primary screen: it flags 120 orders at precision, recall "
        "and F1 of 0.975 using basket size as well as value, while "
        "0.005 halves recall and 0.02 halves precision. The "
        "z-score rule is perfect on this labelled set, but it is "
        "brittle here: order value is strongly right-skewed "
        "(skewness 10.4566), so the injected extremes inflate the "
        "mean and standard deviation and push the flagging "
        "threshold to INR 9,183.68 — masking. Smaller abnormal "
        "baskets would slip under it; the forest has no such "
        "single-column threshold."
    )
    n_words = len(deployment_note.split())
    print(f"\nDeployment note ({n_words} words, limit 120):")
    print(deployment_note)
    assert n_words <= 120, f"deployment note is {n_words} words, over 120"

    print("\nPART C STAGE 1 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
