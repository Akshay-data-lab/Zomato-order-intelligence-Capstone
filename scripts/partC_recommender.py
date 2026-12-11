"""Part C Stage 2 — Item-based restaurant recommender.

Covers brief Part C task 5 (item-based collaborative filtering),
completing Part C. Tasks 1-4 are in ``scripts/partC_segments.py``.

Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \
        python scripts/partC_recommender.py

Method, exactly as the brief states it: on ``data/interactions.csv``
report the matrix sparsity, hold out 20 percent of the ratings at
random (seed 42), build the user-restaurant matrix from the training
ratings and mean-centre each user's ratings (the user's mean over
that user's training ratings), and compute item-item cosine
similarity between the mean-centred restaurant columns (an unrated
entry counts as 0). The similarities and user means are fitted on
the 80 percent training ratings only for the two test RMSE values;
for the final top-5 lists the same method is refitted on all ratings
in ``data/interactions.csv`` (the held-out ratings then count as
known, so they are excluded from the lists as already rated).

Prediction for user u and restaurant i: take the restaurants u rated
in the training data that have positive similarity to i, keep the
(at most) 10 with the highest similarity (ties broken by smaller
restaurant_id), and predict u's mean plus the sum of (similarity
times u's centred rating) divided by the sum of the absolute
similarities of those neighbours. If u has no neighbour with
positive similarity, predict u's mean; if u has no training rating
at all, predict the global training mean. Top-5 lists are ordered
by predicted rating compared after rounding to 6 decimals, ties
broken by smaller restaurant_id.

All printed numbers are quoted in
``reports/partC_customer_intelligence.md``.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

SEED = 42
MAX_NEIGHBOURS = 10


def fit_recommender(ratings):
    """Fit user means and item-item cosine similarities on ratings.

    Returns a dict with the user-restaurant matrix (NaN = unrated),
    each user's mean over their ratings in ``ratings``, the
    mean-centred matrix with unrated entries as 0, the item-item
    cosine similarity matrix between the mean-centred restaurant
    columns, and the global mean of ``ratings``.
    """
    matrix = ratings.pivot(
        index="user_id", columns="restaurant_id", values="rating"
    ).sort_index(axis=0).sort_index(axis=1)
    user_means = matrix.mean(axis=1)
    centred = matrix.sub(user_means, axis=0).fillna(0.0)
    similarity = pd.DataFrame(
        cosine_similarity(centred.T),
        index=matrix.columns,
        columns=matrix.columns,
    )
    return {
        "matrix": matrix,
        "user_means": user_means,
        "centred": centred,
        "similarity": similarity,
        "global_mean": float(ratings["rating"].mean()),
    }


def predict(model, user_id, restaurant_id):
    """Predict one rating by the brief's neighbour rule.

    Returns (prediction, route) where route is "neighbours",
    "user_mean" (no positive-similarity neighbour) or "global_mean"
    (the user has no training rating at all).
    """
    if user_id not in model["user_means"].index:
        return model["global_mean"], "global_mean"
    user_mean = float(model["user_means"][user_id])
    rated = model["matrix"].loc[user_id].dropna().index
    neighbours = [
        (int(other), float(model["similarity"].loc[restaurant_id, other]))
        for other in rated
        if model["similarity"].loc[restaurant_id, other] > 0
    ]
    # Highest similarity first; ties broken by smaller restaurant_id.
    neighbours.sort(key=lambda pair: (-pair[1], pair[0]))
    neighbours = neighbours[:MAX_NEIGHBOURS]
    if not neighbours:
        return user_mean, "user_mean"
    numerator = sum(
        sim * float(model["centred"].loc[user_id, other])
        for other, sim in neighbours
    )
    denominator = sum(abs(sim) for _, sim in neighbours)
    return user_mean + numerator / denominator, "neighbours"


def main():
    # ------------------------------------------------------------------
    # Task 5 — Item-based collaborative filtering
    # ------------------------------------------------------------------
    print("--- Task 5: item-based collaborative filtering ---")
    interactions = pd.read_csv("data/interactions.csv")
    n_ratings = len(interactions)
    n_users = interactions["user_id"].nunique()
    n_restaurants = interactions["restaurant_id"].nunique()
    print(f"interactions.csv ratings: {n_ratings}")
    print(f"Users present: {n_users} "
          f"(user_id {interactions['user_id'].min()}.."
          f"{interactions['user_id'].max()})")
    print(f"Restaurants present: {n_restaurants} "
          f"(restaurant_id {interactions['restaurant_id'].min()}.."
          f"{interactions['restaurant_id'].max()})")
    assert n_ratings == 19694
    assert interactions.duplicated(["user_id", "restaurant_id"]).sum() == 0

    # Sparsity of the user-restaurant matrix: the share of empty cells.
    # Four of the 3,000 possible user ids never rated anything, so the
    # matrix of users present is 2,996 x 80; both figures are printed.
    sparsity_present = 1 - n_ratings / (n_users * n_restaurants)
    sparsity_full = 1 - n_ratings / (3000 * n_restaurants)
    print(f"Matrix of users present: {n_users} x {n_restaurants} = "
          f"{n_users * n_restaurants} cells, {n_ratings} filled")
    print(f"Matrix sparsity (users present): {sparsity_present:.4f} "
          f"({sparsity_present * 100:.2f}% empty)")
    print(f"Sparsity over all 3,000 possible user ids: "
          f"{sparsity_full:.4f} ({sparsity_full * 100:.2f}% empty)")
    ratings_per_user = interactions.groupby("user_id").size()
    print(f"Ratings per user: mean={ratings_per_user.mean():.4f}, "
          f"median={ratings_per_user.median():.0f}, "
          f"min={ratings_per_user.min()}, max={ratings_per_user.max()}")
    print(f"Rating mean over all interactions: "
          f"{interactions['rating'].mean():.4f}")

    # Hold out 20 percent of the ratings at random, seed 42. The
    # similarities and user means are fitted on the training ratings
    # only; the held-out ratings are used solely for the two RMSEs.
    train, test = train_test_split(
        interactions, test_size=0.2, random_state=SEED
    )
    print(f"\nHold-out split (20 percent, seed {SEED}): "
          f"train={len(train)} ratings, test={len(test)} ratings")
    assert len(train) + len(test) == n_ratings

    model = fit_recommender(train)
    print(f"Training matrix: {model['matrix'].shape[0]} users x "
          f"{model['matrix'].shape[1]} restaurants")
    print(f"Global training mean: {model['global_mean']:.4f}")
    sim_values = model["similarity"].to_numpy()
    off_diagonal = sim_values[~np.eye(len(sim_values), dtype=bool)]
    print(f"Item-item cosine similarity: {sim_values.shape[0]} x "
          f"{sim_values.shape[1]}, diagonal all 1.0: "
          f"{bool(np.allclose(np.diag(sim_values), 1.0))}, "
          f"off-diagonal range [{off_diagonal.min():.4f}, "
          f"{off_diagonal.max():.4f}], "
          f"positive share {(off_diagonal > 0).mean():.4f}")

    predictions = []
    routes = []
    for user_id, restaurant_id in zip(test["user_id"],
                                      test["restaurant_id"]):
        prediction, route = predict(model, user_id, restaurant_id)
        predictions.append(prediction)
        routes.append(route)
    predictions = np.asarray(predictions)
    actual = test["rating"].to_numpy(dtype=float)
    rmse_global = float(np.sqrt(np.mean((actual - model["global_mean"]) ** 2)))
    rmse_item = float(np.sqrt(np.mean((actual - predictions) ** 2)))
    route_counts = pd.Series(routes).value_counts()
    print("\nTest prediction routes (neighbour rule / fallbacks):")
    for route in ("neighbours", "user_mean", "global_mean"):
        print(f"  {route}: {int(route_counts.get(route, 0))} "
              f"of {len(test)}")
    print(f"Test RMSE, global-mean predictor: {rmse_global:.4f}")
    print(f"Test RMSE, item-based predictor: {rmse_item:.4f}")
    print(f"Item-based RMSE is lower by {rmse_global - rmse_item:.4f} "
          f"({(rmse_global - rmse_item) / rmse_global * 100:.2f}%)")
    assert rmse_item < rmse_global, "item-based RMSE not below global-mean"
    assert 0.85 <= rmse_item <= 1.05, "item-based RMSE outside 0.85-1.05"

    # Final top-5 lists: refit on all ratings, exclude every
    # restaurant the user already rated anywhere in interactions.csv,
    # order by predicted rating rounded to 6 decimals, ties by
    # smaller restaurant_id.
    print("\nRefitting on all ratings for the final top-5 lists...")
    full_model = fit_recommender(interactions)
    expected_top5 = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14],
    }
    for user_id in (1, 2, 3):
        already_rated = sorted(
            int(r) for r in
            full_model["matrix"].loc[user_id].dropna().index
        )
        user_mean = float(full_model["user_means"][user_id])
        scored = []
        for restaurant_id in full_model["matrix"].columns:
            if int(restaurant_id) in already_rated:
                continue
            prediction, _ = predict(full_model, user_id,
                                    int(restaurant_id))
            scored.append((int(restaurant_id), prediction))
        scored.sort(key=lambda pair: (-round(pair[1], 6), pair[0]))
        top5 = scored[:5]
        rated_with_scores = {
            int(r): int(full_model["matrix"].loc[user_id, r])
            for r in already_rated
        }
        print(f"\nUser {user_id}: {len(already_rated)} ratings, "
              f"mean={user_mean:.4f}, already rated "
              f"{rated_with_scores}")
        print(f"User {user_id} top 5 recommended restaurants:")
        for rank, (restaurant_id, prediction) in enumerate(top5, start=1):
            print(f"  {rank}. restaurant {restaurant_id}: "
                  f"predicted rating {prediction:.6f}")
        top5_ids = [restaurant_id for restaurant_id, _ in top5]
        print(f"User {user_id} top-5 ids: {top5_ids}")
        tied_at_top = sum(
            1 for _, prediction in scored
            if round(prediction, 6) == round(top5[0][1], 6)
        )
        print(f"Candidates tied at the top predicted rating "
              f"({top5[0][1]:.6f}, rounded to 6 decimals): "
              f"{tied_at_top} of {len(scored)}")
        assert not set(top5_ids) & set(already_rated), (
            f"user {user_id} list includes an already-rated restaurant"
        )
        # Hard check against the brief's reference run.
        assert top5_ids == expected_top5[user_id], (
            f"user {user_id} top-5 {top5_ids} != reference "
            f"{expected_top5[user_id]}"
        )
    print("\nHard check: all three top-5 lists match the brief's "
          "reference run.")

    print("\nPART C STAGE 2 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
