"""Part B feature engineering for the Zomato Order Intelligence capstone.

``build_features`` is the single code path that turns a raw orders frame
into model features.  It is the FIRST step of every saved pipeline, wrapped
as ``FunctionTransformer(build_features, kw_args={"freq_counts": ...},
validate=False)``, so the restaurant frequency counts travel inside the
pickled pipeline and are never recomputed from new data.

Leakage decisions made here (see the leakage register in
``reports/partB_eta_model.md`` for the full table):

* ``prep_time_min`` and ``rider_load`` are NOT features.  Both are realised
  only after the order is placed (the kitchen's actual prep time; the load
  of the rider once one is assigned), so neither is known at the moment the
  ETA is shown to the customer.  The restaurant's historical
  ``avg_prep_min`` from the ``restaurants.csv`` join is the known-at-order
  -time proxy and IS used.
* ``cancelled`` and ``refund_issued`` happen after the delivery, and
  ``delivery_time_min`` is the target itself, so all three are excluded.
* ``order_id`` / ``customer_id`` are identifiers, not features.
* The raw ``restaurant_id`` is replaced by its training-set frequency
  encoding; the raw ``order_ts`` is replaced by derived time features.

The frequency counts use no target, so computing them once on the whole
training set (``train["restaurant_id"].value_counts().to_dict()``) is
acceptable; they are computed in the Stage 1 script and passed in, never
recomputed inside this module.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Peak hours, inclusive, from the brief (19 to 21).
PEAK_HOURS = (19, 20, 21)

#: Distance-band cut points (km), stated in the report: short <= 2 km,
#: medium 2-5 km, long > 5 km.
DISTANCE_BAND_EDGES = [-np.inf, 2.0, 5.0, np.inf]
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

#: Numeric features produced by :func:`build_features`.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
]

#: Categorical features produced by :func:`build_features`.
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

#: Columns of the raw orders frame that build_features drops.  Every one is
#: accounted for in the leakage register in reports/partB_eta_model.md.
DROPPED_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",  # replaced by the frequency encoding
    "order_ts",  # replaced by the derived time features
    "prep_time_min",  # not known when the ETA is shown
    "rider_load",  # not known when the ETA is shown
    "cancelled",  # happens after delivery (Stage 2 target)
    "refund_issued",  # recorded after the order outcome
    "delivery_time_min",  # the target itself
]

# ---------------------------------------------------------------------------
# Restaurant reference data
# ---------------------------------------------------------------------------


def _restaurants_path():
    """Path to ``data/restaurants.csv``.

    Scripts run from the repository root, so the root-relative path is
    tried first; the path relative to this file is the fallback (for
    example when the saved pipeline is loaded from another working
    directory in Part E).
    """
    root_relative = Path("data/restaurants.csv")
    if root_relative.exists():
        return root_relative
    return Path(__file__).resolve().parent.parent / "data" / "restaurants.csv"


def load_restaurants():
    """Load the restaurant reference table (240 rows)."""
    return pd.read_csv(_restaurants_path())


def compute_freq_counts(train):
    """Training-set order counts per restaurant.

    ``{restaurant_id: number of training orders}`` — computed once from
    the training set and passed to :func:`build_features`.  It uses no
    target, so computing it on the whole training set is acceptable.
    """
    return train["restaurant_id"].value_counts().to_dict()


# ---------------------------------------------------------------------------
# Feature builder (first step of every saved pipeline)
# ---------------------------------------------------------------------------


def build_features(df, freq_counts):
    """Turn a raw orders frame into the ETA model feature frame.

    Steps, in order:

    (a) join ``restaurants.csv`` on ``restaurant_id`` (adds ``cuisine``,
        ``rating``, ``avg_prep_min``, ``price_tier``);
    (b) extract ``hour`` and the peak-hour flag (19 to 21 inclusive) from
        ``order_ts``;
    (c) encode the cyclical hour with sine and cosine;
    (d) frequency-encode ``restaurant_id`` from ``freq_counts`` (an id
        absent from the training set gets 0);
    (e) create the interaction feature ``distance_x_rain`` (``distance_km``
        times a rain indicator, 1 when ``weather`` is ``rain`` or
        ``heavy_rain``) and the binned feature ``distance_band``
        (short / medium / long, cut at 2 and 5 km).

    Identifier, target, post-outcome and not-yet-known columns listed in
    ``DROPPED_COLUMNS`` are removed, so they can never reach a model.
    """
    df = df.copy()

    # (a) Restaurant reference join.
    restaurants = load_restaurants()
    df = df.merge(restaurants, on="restaurant_id", how="left", validate="m:1")

    # (b) Time features from order_ts.
    order_ts = pd.to_datetime(df["order_ts"])
    hour = order_ts.dt.hour
    df["hour"] = hour
    df["peak_hour"] = hour.isin(PEAK_HOURS).astype(int)

    # (c) Cyclical encoding of the hour.
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # (d) Frequency encoding of restaurant_id (absent id -> 0).
    df["restaurant_freq"] = (
        df["restaurant_id"].map(freq_counts).fillna(0).astype(int)
    )

    # (e) Interaction feature and binned feature.
    is_rain = df["weather"].isin(["rain", "heavy_rain"]).astype(float)
    df["distance_x_rain"] = df["distance_km"] * is_rain
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
    ).astype(object)

    df = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])
    df = df.drop(columns=["hour"])  # hour survives only as sin/cos + peak
    return df


# ---------------------------------------------------------------------------
# Preprocessing and pipeline assembly
# ---------------------------------------------------------------------------


def make_preprocessor(drop_first):
    """Imputation + scaling + one-hot encoding, fitted on training data only.

    Linear-family models use ``drop="first"`` so the design matrix (with
    an intercept) has full column rank; tree-based models keep the full
    one-hot encoding (``drop_first=False``).
    """
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def make_eta_pipeline(model, freq_counts, drop_first):
    """Full ETA pipeline: features -> preprocessing -> model.

    ``build_features`` is the first step, wrapped as a
    ``FunctionTransformer`` carrying the training-set frequency counts.
    """
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first)),
            ("model", model),
        ]
    )


def make_cancel_pipeline(model, freq_counts, drop_first):
    """Full cancellation-risk pipeline: features -> preprocessing -> model.

    Identical in structure to :func:`make_eta_pipeline` (same
    ``build_features`` first step, same preprocessing), only the final
    estimator is a classifier for the ``cancelled`` target instead of a
    regressor for ``delivery_time_min``.
    """
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first)),
            ("model", model),
        ]
    )


def eta_validation_split(train, random_state=42):
    """The single ETA validation split, defined once and reused everywhere.

    An 80/20 random split of the training set (seed 42).  Stratification
    is not needed for a regression target.
    """
    from sklearn.model_selection import train_test_split

    return train_test_split(train, test_size=0.2, random_state=random_state)


def feature_names_after_preprocessing(pipeline):
    """Feature names out of the fitted preprocessing step of a pipeline."""
    preprocessor = pipeline.named_steps["preprocess"]
    return list(preprocessor.get_feature_names_out())
