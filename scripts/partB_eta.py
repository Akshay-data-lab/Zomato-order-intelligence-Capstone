"""Part B Stage 1 — Delivery-time (ETA) regression model (brief tasks 1-8).

Run from the repository root as::

    PYTHONPATH=. python scripts/partB_eta.py

Protocol (brief, Part B intro): no model selection, tuning, early
stopping, feature selection or threshold choice may use the test set.
The test set is used only to report final figures after each choice has
been made: the baseline RMSE (task 1, a reporting figure), the random
forest's test R-squared (task 5, a reporting figure) and the single
FINAL row of ``experiments/experiment_log.csv`` (task 6).

The single ETA validation split (an 80/20 random split of the training
set, seed 42) is defined once by ``src.features.eta_validation_split``
and reused for every ``val_rmse``, for the random-forest comparison and
for the XGBoost early stopping.

Outputs:
    experiments/experiment_log.csv   every run; test metrics only in
                                     the single FINAL row
    models/eta_pipeline.joblib       the final pipeline (joblib,
                                     compress=3, under 25 MB)

All printed numbers are quoted in ``reports/partB_eta_model.md``.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    build_features,
    compute_freq_counts,
    eta_validation_split,
    feature_names_after_preprocessing,
    make_eta_pipeline,
    make_preprocessor,
)

SEED = 42
TARGET = "delivery_time_min"
ROOT = Path(__file__).resolve().parent.parent

# 5-fold CV splitter used everywhere: shuffled, seed 42.
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)


def sha256_file(path):
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rmse(a, b):
    return float(root_mean_squared_error(a, b))


def cv_rmse(pipe, X, y):
    """Mean / std of 5-fold cross-validated RMSE on the training set."""
    scores = cross_val_score(
        pipe, X, y, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=1
    )
    rmses = -scores
    return float(rmses.mean()), float(rmses.std())


def fit_on_part_and_validate(pipe, X_part, y_part, X_val, y_val):
    """Fit on the 80% part of the training set, RMSE on the ETA split."""
    pipe.fit(X_part, y_part)
    return rmse(y_val, pipe.predict(X_val))


def main():
    print("=" * 72)
    print("PART B STAGE 1 — DELIVERY-TIME (ETA) REGRESSION")
    print("=" * 72)

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    data_version = sha256_file(ROOT / "data" / "train.csv")
    print(f"[setup] train rows: {len(train)} | test rows: {len(test)}")
    print(f"[setup] data_version (SHA-256 of data/train.csv): {data_version}")

    freq_counts = compute_freq_counts(train)
    print(f"[setup] freq_counts: {len(freq_counts)} restaurants")

    X = train.drop(columns=[TARGET])
    y = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    # The single ETA validation split (80/20 of the training set, seed 42).
    train_part, val_part = eta_validation_split(train, random_state=SEED)
    X_part = train_part.drop(columns=[TARGET])
    y_part = train_part[TARGET]
    X_val = val_part.drop(columns=[TARGET])
    y_val = val_part[TARGET]
    print(
        f"[setup] ETA validation split: fit part {len(train_part)} rows | "
        f"validation part {len(val_part)} rows"
    )

    # ------------------------------------------------------------------
    # Task 1 — Problem framing and baseline.
    # ------------------------------------------------------------------
    print("\n--- Task 1: baseline (train-mean predictor) ---")
    train_mean = float(y.mean())
    baseline_pred_test = np.full(len(y_test), train_mean)
    baseline_rmse = rmse(y_test, baseline_pred_test)
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred_test))
    baseline_r2 = float(r2_score(y_test, baseline_pred_test))
    target_rmse = 0.70 * baseline_rmse  # at least 30% below the baseline
    print(f"[task1] train mean delivery time: {train_mean:.4f} minutes")
    print(f"[task1] baseline test RMSE: {baseline_rmse:.4f} minutes")
    print(f"[task1] baseline test MAE: {baseline_mae:.4f} minutes")
    print(f"[task1] baseline test R2: {baseline_r2:.4f}")
    print(
        f"[task1] success criterion: final test RMSE <= {target_rmse:.4f} "
        f"minutes (30% below baseline)"
    )

    # ------------------------------------------------------------------
    # Task 2 — Feature engineering and the linear-family rank check.
    # ------------------------------------------------------------------
    print("\n--- Task 2: feature engineering + rank check ---")
    sample = build_features(X.head(3), freq_counts)
    print(f"[task2] build_features columns ({len(sample.columns)}): "
          f"{sorted(sample.columns)}")
    lin_pipe = make_eta_pipeline(LinearRegression(), freq_counts, drop_first=True)
    lin_pipe.fit(X, y)
    X_dense = lin_pipe[:-1].transform(X)
    print(f"[task2] linear design matrix shape: {X_dense.shape}")
    rank = int(
        np.linalg.matrix_rank(
            np.column_stack([np.ones(len(X_dense)), X_dense])
        )
    )
    print(f"[task2] rank (with intercept column): {rank} | "
          f"columns + 1: {X_dense.shape[1] + 1}")
    assert rank == X_dense.shape[1] + 1, "linear design matrix is rank-deficient"
    print("[task2] rank check PASSED: full column rank")

    # ------------------------------------------------------------------
    # Experiment log: every run gets cv RMSE (5-fold, training set) and
    # val RMSE (fit on the 80% part, evaluated on the ETA split).
    # Test metrics stay empty except for the single FINAL row.
    # ------------------------------------------------------------------
    log_rows = []

    def log_run(run_id, model_name, params, cv_mean, cv_std, val, notes):
        row = {
            "run_id": run_id,
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": round(cv_mean, 4),
            "cv_rmse_std": round(cv_std, 4),
            "val_rmse": round(val, 4),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": notes,
        }
        log_rows.append(row)
        print(f"[log] {run_id} {model_name}: cv_rmse={cv_mean:.4f} "
              f"(std {cv_std:.4f}) val_rmse={val:.4f} :: {notes}")
        return row

    run_no = [0]

    def next_run_id():
        run_no[0] += 1
        return f"run_{run_no[0]:02d}"

    # ------------------------------------------------------------------
    # Task 3 — Linear regression and k-nearest neighbours.
    # ------------------------------------------------------------------
    print("\n--- Task 3: linear regression + KNN ---")
    # Linear model: top-3 coefficients by absolute value.
    lin_names = feature_names_after_preprocessing(lin_pipe)
    lin_coefs = lin_pipe.named_steps["model"].coef_
    scaler = lin_pipe.named_steps["preprocess"].named_transformers_[
        "num"
    ].named_steps["scaler"]
    numeric_names = lin_pipe.named_steps["preprocess"].transformers_[0][2]
    order = np.argsort(-np.abs(lin_coefs))
    print("[task3] linear model: three largest coefficients (|coef|):")
    top3 = []
    for idx in order[:3]:
        name = lin_names[idx].replace("num__", "").replace("cat__", "")
        coef = float(lin_coefs[idx])
        if lin_names[idx].startswith("num__"):
            pos = list(numeric_names).index(name)
            print(f"[task3]   {name}: {coef:+.4f} minutes per SD "
                  f"| per unit: {coef / scaler.scale_[pos]:+.4f} min")
        else:
            # A one-hot dummy is not scaled: the coefficient is the
            # difference in minutes from the baseline category.
            print(f"[task3]   {name}: {coef:+.4f} minutes vs the "
                  f"baseline category")
        top3.append((name, coef))
    lin_cv_mean, lin_cv_std = cv_rmse(lin_pipe, X, y)
    lin_val = fit_on_part_and_validate(
        make_eta_pipeline(LinearRegression(), freq_counts, drop_first=True),
        X_part, y_part, X_val, y_val,
    )
    log_run(next_run_id(), "linear_regression",
            {"model": "LinearRegression"},
            lin_cv_mean, lin_cv_std, lin_val,
            "Task 3 linear model (drop=first one-hot).")

    # KNN: odd k from 3 to 31, 5-fold CV on the training set.
    print("[task3] KNN: mean cross-validated RMSE per k (5-fold, seed 42):")
    knn_table = []
    for k in range(3, 32, 2):
        knn_pipe = make_eta_pipeline(
            KNeighborsRegressor(n_neighbors=k), freq_counts, drop_first=False
        )
        mean, std = cv_rmse(knn_pipe, X, y)
        knn_table.append((k, mean, std))
        print(f"[task3]   k={k:2d}: cv_rmse={mean:.4f} (std {std:.4f})")
    best_k, best_knn_cv, _ = min(knn_table, key=lambda t: t[1])
    print(f"[task3] best k by CV: {best_k} (cv_rmse={best_knn_cv:.4f})")
    knn_val = fit_on_part_and_validate(
        make_eta_pipeline(
            KNeighborsRegressor(n_neighbors=best_k), freq_counts, drop_first=False
        ),
        X_part, y_part, X_val, y_val,
    )
    log_run(next_run_id(), "knn",
            {"model": "KNeighborsRegressor", "n_neighbors": best_k},
            best_knn_cv,
            float([s for k, _, s in knn_table if k == best_k][0]),
            knn_val,
            f"Task 3 KNN, k={best_k} chosen by 5-fold CV on the training set.")

    # ------------------------------------------------------------------
    # Task 4 — Regularisation: Ridge, Lasso, ElasticNet.
    # ------------------------------------------------------------------
    print("\n--- Task 4: regularisation ---")
    alphas = np.logspace(-2, 3, 10)  # 10 values, logarithmic grid
    print(f"[task4] alpha grid (10 values): "
          f"{[round(float(a), 4) for a in alphas]}")

    def grid_table(search, label):
        rows = []
        for mean, params in zip(
            search.cv_results_["mean_test_score"], search.cv_results_["params"]
        ):
            rows.append((params, -float(mean)))
        for params, score in sorted(rows, key=lambda t: t[1]):
            print(f"[task4]   {label} {params}: cv_rmse={score:.4f}")
        return rows

    # Ridge: exhaustive grid search; every alpha is logged as a run.
    ridge_search = GridSearchCV(
        make_eta_pipeline(Ridge(), freq_counts, drop_first=True),
        {"model__alpha": alphas},
        cv=CV, scoring="neg_root_mean_squared_error", n_jobs=4,
    )
    ridge_search.fit(X, y)
    ridge_rows = grid_table(ridge_search, "ridge alpha=")
    ridge_best_alpha = float(ridge_search.best_params_["model__alpha"])
    print(f"[task4] Ridge best alpha: {ridge_best_alpha}")
    for params, cv_mean in ridge_rows:
        alpha = float(params["model__alpha"])
        cv_std = float(
            ridge_search.cv_results_["std_test_score"][
                list(ridge_search.cv_results_["params"]).index(params)
            ]
        )
        val = fit_on_part_and_validate(
            make_eta_pipeline(
                Ridge(alpha=alpha), freq_counts, drop_first=True
            ),
            X_part, y_part, X_val, y_val,
        )
        log_run(next_run_id(), "ridge",
                {"model": "Ridge", "alpha": alpha},
                cv_mean, cv_std, val,
                "Task 4 Ridge grid point (exhaustive grid search).")

    # Lasso: exhaustive grid search; only the best configuration is logged.
    lasso_search = GridSearchCV(
        make_eta_pipeline(Lasso(max_iter=5000), freq_counts, drop_first=True),
        {"model__alpha": alphas},
        cv=CV, scoring="neg_root_mean_squared_error", n_jobs=4,
    )
    lasso_search.fit(X, y)
    lasso_rows = grid_table(lasso_search, "lasso alpha=")
    lasso_best_alpha = float(lasso_search.best_params_["model__alpha"])
    lasso_best_cv = float(-lasso_search.best_score_)
    lasso_best_std = float(
        lasso_search.cv_results_["std_test_score"][
            list(lasso_search.cv_results_["params"]).index(
                lasso_search.best_params_
            )
        ]
    )
    print(f"[task4] Lasso best alpha: {lasso_best_alpha}")
    lasso_pipe = make_eta_pipeline(
        Lasso(alpha=lasso_best_alpha, max_iter=5000),
        freq_counts, drop_first=True,
    )
    lasso_pipe.fit(X, y)
    lasso_coefs = lasso_pipe.named_steps["model"].coef_
    lasso_names = feature_names_after_preprocessing(lasso_pipe)
    zeroed = [
        n.replace("num__", "").replace("cat__", "")
        for n, c in zip(lasso_names, lasso_coefs) if c == 0.0
    ]
    print(f"[task4] Lasso sets {len(zeroed)} coefficients exactly to zero: "
          f"{zeroed}")
    lasso_val = fit_on_part_and_validate(
        make_eta_pipeline(
            Lasso(alpha=lasso_best_alpha, max_iter=5000),
            freq_counts, drop_first=True,
        ),
        X_part, y_part, X_val, y_val,
    )
    log_run(next_run_id(), "lasso",
            {"model": "Lasso", "alpha": lasso_best_alpha, "max_iter": 5000},
            lasso_best_cv, lasso_best_std, lasso_val,
            f"Task 4 Lasso best alpha; zeroes {len(zeroed)} coefficients: "
            f"{', '.join(zeroed) if zeroed else 'none'}.")

    # ElasticNet: exhaustive grid over alpha x l1_ratio; best logged.
    en_search = GridSearchCV(
        make_eta_pipeline(ElasticNet(max_iter=5000), freq_counts, drop_first=True),
        {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]},
        cv=CV, scoring="neg_root_mean_squared_error", n_jobs=4,
    )
    en_search.fit(X, y)
    en_best = en_search.best_params_
    en_best_alpha = float(en_best["model__alpha"])
    en_best_l1 = float(en_best["model__l1_ratio"])
    en_best_cv = float(-en_search.best_score_)
    en_best_std = float(
        en_search.cv_results_["std_test_score"][en_search.best_index_]
    )
    print(f"[task4] ElasticNet best alpha: {en_best_alpha}, "
          f"l1_ratio: {en_best_l1} (cv_rmse={en_best_cv:.4f})")
    en_val = fit_on_part_and_validate(
        make_eta_pipeline(
            ElasticNet(alpha=en_best_alpha, l1_ratio=en_best_l1, max_iter=5000),
            freq_counts, drop_first=True,
        ),
        X_part, y_part, X_val, y_val,
    )
    log_run(next_run_id(), "elasticnet",
            {"model": "ElasticNet", "alpha": en_best_alpha,
             "l1_ratio": en_best_l1, "max_iter": 5000},
            en_best_cv, en_best_std, en_val,
            "Task 4 ElasticNet best (alpha x l1_ratio grid).")

    # ------------------------------------------------------------------
    # Task 5 — Tree ensembles on the ETA validation split.
    # ------------------------------------------------------------------
    print("\n--- Task 5: tree ensembles ---")
    # Random forest with out-of-bag scoring, fit on the 80% part.
    rf_default = RandomForestRegressor(
        n_estimators=200, random_state=SEED, oob_score=True, n_jobs=4
    )
    rf_pipe = make_eta_pipeline(rf_default, freq_counts, drop_first=False)
    rf_pipe.fit(X_part, y_part)
    rf_oob_r2 = float(rf_pipe.named_steps["model"].oob_score_)
    rf_val_pred = rf_pipe.predict(X_val)
    rf_val_rmse = rmse(y_val, rf_val_pred)
    rf_val_r2 = float(r2_score(y_val, rf_val_pred))
    rf_test_r2 = float(r2_score(y_test, rf_pipe.predict(X_test)))
    print(f"[task5] random forest (200 trees, fit on 80% part):")
    print(f"[task5]   OOB R2: {rf_oob_r2:.4f}")
    print(f"[task5]   ETA validation split R2: {rf_val_r2:.4f} "
          f"(RMSE {rf_val_rmse:.4f})")
    print(f"[task5]   test R2 (reporting figure only): {rf_test_r2:.4f}")
    rf_cv_mean, rf_cv_std = cv_rmse(
        make_eta_pipeline(
            RandomForestRegressor(
                n_estimators=200, random_state=SEED, n_jobs=4
            ),
            freq_counts, drop_first=False,
        ),
        X, y,
    )
    log_run(next_run_id(), "random_forest",
            {"model": "RandomForestRegressor", "n_estimators": 200,
             "oob_score": True},
            rf_cv_mean, rf_cv_std, rf_val_rmse,
            "Task 5 random forest, OOB scoring on the 80% part.")

    # XGBoost with early stopping on the ETA validation split.
    # Early stopping is used ONLY here, never inside cross-validation.
    xgb_pre = make_preprocessor(drop_first=False)
    xgb_pre.fit(build_features(X_part, freq_counts))
    X_part_t = xgb_pre.transform(build_features(X_part, freq_counts))
    X_val_t = xgb_pre.transform(build_features(X_val, freq_counts))
    xgb_es = XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.9,
        early_stopping_rounds=50, random_state=SEED, n_jobs=4,
    )
    xgb_es.fit(X_part_t, y_part, eval_set=[(X_val_t, y_val)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_val_rmse = rmse(y_val, xgb_es.predict(X_val_t))
    xgb_val_r2 = float(r2_score(y_val, xgb_es.predict(X_val_t)))
    print(f"[task5] XGBoost early stopping on the ETA validation split:")
    print(f"[task5]   best iteration: {xgb_best_iter}")
    print(f"[task5]   ETA validation split RMSE: {xgb_val_rmse:.4f} "
          f"(R2 {xgb_val_r2:.4f})")
    # CV for the log uses a FIXED tree count (no early stopping in CV).
    xgb_cv_mean, xgb_cv_std = cv_rmse(
        make_eta_pipeline(
            XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.9,
                random_state=SEED, n_jobs=4,
            ),
            freq_counts, drop_first=False,
        ),
        X, y,
    )
    log_run(next_run_id(), "xgboost",
            {"model": "XGBRegressor", "n_estimators": 300, "max_depth": 6,
             "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9},
            xgb_cv_mean, xgb_cv_std, xgb_val_rmse,
            f"Task 5 XGBoost; val_rmse from the early-stopping fit "
            f"(best_iteration={xgb_best_iter}); cv_rmse from the fixed "
            f"300-tree estimator (early stopping never used inside CV).")

    # Random forest feature importances (two methods, on the 80% fit).
    from sklearn.inspection import permutation_importance

    rf_model = rf_pipe.named_steps["model"]
    rf_names = feature_names_after_preprocessing(rf_pipe)
    imp = rf_model.feature_importances_
    top_imp = sorted(
        zip(rf_names, imp), key=lambda t: -t[1]
    )[:5]
    print("[task5] random forest top-5 by impurity-based importance:")
    for name, value in top_imp:
        print(f"[task5]   {name.replace('num__', '').replace('cat__', '')}: "
              f"{value:.4f}")
    # Permutation importance must be computed on the TRANSFORMED
    # validation data, so each importance lines up with the matching
    # preprocessed feature name (permuting the raw frame would shuffle
    # raw columns such as restaurant_id and order_ts instead).
    X_val_t = rf_pipe[:-1].transform(X_val)
    perm = permutation_importance(
        rf_model, X_val_t, y_val, n_repeats=5, random_state=SEED, n_jobs=1
    )
    top_perm = sorted(
        zip(rf_names, perm.importances_mean), key=lambda t: -t[1]
    )[:5]
    print("[task5] random forest top-5 by permutation importance "
          "(ETA validation split):")
    for name, value in top_perm:
        print(f"[task5]   {name.replace('num__', '').replace('cat__', '')}: "
              f"{value:.4f}")

    # ------------------------------------------------------------------
    # Task 6 — Randomised search for a second family (random forest).
    # ------------------------------------------------------------------
    print("\n--- Task 6: randomised search (random forest) ---")
    rf_random = RandomizedSearchCV(
        make_eta_pipeline(
            RandomForestRegressor(random_state=SEED, n_jobs=4),
            freq_counts, drop_first=False,
        ),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 12, 24],
            "model__min_samples_leaf": [1, 5, 10],
            "model__max_features": [0.7, 1.0],
        },
        n_iter=6, cv=CV, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=1,
    )
    rf_random.fit(X, y)
    for i, (params, mean, std) in enumerate(
        zip(
            rf_random.cv_results_["params"],
            rf_random.cv_results_["mean_test_score"],
            rf_random.cv_results_["std_test_score"],
        )
    ):
        cfg = {
            "model": "RandomForestRegressor",
            "n_estimators": int(params["model__n_estimators"]),
            "max_depth": params["model__max_depth"],
            "min_samples_leaf": int(params["model__min_samples_leaf"]),
            "max_features": float(params["model__max_features"]),
        }
        val = fit_on_part_and_validate(
            make_eta_pipeline(
                RandomForestRegressor(
                    n_estimators=cfg["n_estimators"],
                    max_depth=cfg["max_depth"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    max_features=cfg["max_features"],
                    random_state=SEED, n_jobs=4,
                ),
                freq_counts, drop_first=False,
            ),
            X_part, y_part, X_val, y_val,
        )
        print(f"[task6]   RF random config {i + 1}: {cfg} "
              f"cv_rmse={-float(mean):.4f} val_rmse={val:.4f}")
        log_run(next_run_id(), "random_forest_random",
                cfg, float(-mean), float(std), val,
                "Task 6 random forest randomised-search config.")
    rf_random_best = {
        "n_estimators": int(rf_random.best_params_["model__n_estimators"]),
        "max_depth": rf_random.best_params_["model__max_depth"],
        "min_samples_leaf": int(rf_random.best_params_["model__min_samples_leaf"]),
        "max_features": float(rf_random.best_params_["model__max_features"]),
    }
    print(f"[task6] random forest randomised-search best: {rf_random_best} "
          f"(cv_rmse={-float(rf_random.best_score_):.4f})")

    # ------------------------------------------------------------------
    # Choose the final model: lowest val_rmse among all logged runs.
    # ------------------------------------------------------------------
    print("\n--- Task 6: choose the final model ---")
    logged = [r for r in log_rows]
    best_row = min(logged, key=lambda r: (r["val_rmse"], r["cv_rmse_mean"]))
    print(f"[task6] chosen by lowest val_rmse: {best_row['run_id']} "
          f"{best_row['model']} val_rmse={best_row['val_rmse']:.4f}")
    print(f"[task6]   params: {best_row['params_json']}")

    def build_chosen_model(params):
        """Rebuild the chosen estimator from its logged params."""
        name = params["model"]
        if name == "XGBRegressor":
            # Refit on the whole training set with the best iteration
            # found by the early-stopping fit (task 5).
            return XGBRegressor(
                n_estimators=xgb_best_iter, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.9,
                random_state=SEED, n_jobs=4,
            ), False
        if name == "RandomForestRegressor":
            return RandomForestRegressor(
                n_estimators=int(params.get("n_estimators", 200)),
                max_depth=params.get("max_depth"),
                min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                max_features=params.get("max_features", 1.0),
                random_state=SEED, n_jobs=4,
            ), False
        if name == "Ridge":
            return Ridge(alpha=float(params["alpha"])), True
        if name == "Lasso":
            return Lasso(alpha=float(params["alpha"]), max_iter=5000), True
        if name == "ElasticNet":
            return ElasticNet(
                alpha=float(params["alpha"]),
                l1_ratio=float(params["l1_ratio"]), max_iter=5000,
            ), True
        if name == "KNeighborsRegressor":
            return KNeighborsRegressor(
                n_neighbors=int(params["n_neighbors"])
            ), False
        if name == "LinearRegression":
            return LinearRegression(), True
        raise ValueError(f"unknown model {name}")

    chosen_params = json.loads(best_row["params_json"])
    if chosen_params["model"] == "XGBRegressor":
        # The refit uses the best iteration from the early-stopping fit,
        # so the FINAL row records that tree count, not the 300 of the
        # cross-validated estimator.
        chosen_params["n_estimators"] = xgb_best_iter
    chosen_model, chosen_drop_first = build_chosen_model(chosen_params)

    # Refit the chosen configuration on the 80% part: this val_rmse is
    # what the FINAL row reports, before the refit on the whole set.
    final_val_rmse = fit_on_part_and_validate(
        make_eta_pipeline(chosen_model, freq_counts, chosen_drop_first),
        X_part, y_part, X_val, y_val,
    )
    print(f"[task6] FINAL-row val_rmse (chosen config refit on 80% part): "
          f"{final_val_rmse:.4f}")

    # Refit on the whole training set, then evaluate ONCE on the test set.
    final_pipe = make_eta_pipeline(chosen_model, freq_counts, chosen_drop_first)
    final_pipe.fit(X, y)
    test_pred = final_pipe.predict(X_test)
    final_test_rmse = rmse(y_test, test_pred)
    final_test_mae = float(mean_absolute_error(y_test, test_pred))
    final_test_r2 = float(r2_score(y_test, test_pred))
    reduction = 100.0 * (baseline_rmse - final_test_rmse) / baseline_rmse
    print(f"[task6] FINAL test RMSE: {final_test_rmse:.4f} minutes")
    print(f"[task6] FINAL test MAE: {final_test_mae:.4f} minutes")
    print(f"[task6] FINAL test R2: {final_test_r2:.4f}")
    print(f"[task6] reduction vs baseline: {reduction:.2f}% "
          f"(criterion: at least 30%)")

    log_rows.append(
        {
            "run_id": "FINAL",
            "model": best_row["model"],
            "data_version": data_version,
            "params_json": json.dumps(chosen_params, sort_keys=True),
            "cv_rmse_mean": best_row["cv_rmse_mean"],
            "cv_rmse_std": best_row["cv_rmse_std"],
            "val_rmse": round(final_val_rmse, 4),
            "test_rmse": round(final_test_rmse, 4),
            "test_mae": round(final_test_mae, 4),
            "test_r2": round(final_test_r2, 4),
            "notes": "FINAL: chosen by lowest val_rmse; refit on the "
                     "whole training set; test metrics evaluated once.",
        }
    )

    log_path = ROOT / "experiments" / "experiment_log.csv"
    log_path.parent.mkdir(exist_ok=True)
    log_df = pd.DataFrame(
        log_rows,
        columns=[
            "run_id", "model", "data_version", "params_json",
            "cv_rmse_mean", "cv_rmse_std", "val_rmse",
            "test_rmse", "test_mae", "test_r2", "notes",
        ],
    )
    log_df.to_csv(log_path, index=False)
    print(f"[task6] experiment log written: {log_path} "
          f"({len(log_df)} runs)")

    # ------------------------------------------------------------------
    # Task 7 — Residual and segment analysis on the test set.
    # ------------------------------------------------------------------
    print("\n--- Task 7: residual and segment analysis (test set) ---")
    residuals = y_test.values - test_pred
    print(f"[task7] residual (actual - predicted) mean: "
          f"{float(residuals.mean()):.4f} minutes")
    print(f"[task7] residual standard deviation: "
          f"{float(residuals.std(ddof=1)):.4f} minutes")
    test_frame = test.copy()
    test_frame["predicted"] = test_pred
    test_frame["residual"] = residuals
    print("[task7] RMSE by city:")
    city_rows = []
    for city, grp in test_frame.groupby("city"):
        r = rmse(grp[TARGET], grp["predicted"])
        city_rows.append((city, len(grp), r, float(grp["residual"].std(ddof=1))))
        print(f"[task7]   {city}: n={len(grp)} RMSE={r:.4f} "
              f"residual_std={float(grp['residual'].std(ddof=1)):.4f}")
    print("[task7] RMSE by distance band (cut points 2 km and 5 km):")
    band_rows = []
    bands = [
        ("short (<= 2 km)", test_frame["distance_km"] <= 2),
        ("medium (2-5 km)", (test_frame["distance_km"] > 2)
         & (test_frame["distance_km"] <= 5)),
        ("long (> 5 km)", test_frame["distance_km"] > 5),
    ]
    for label, mask in bands:
        grp = test_frame[mask]
        r = rmse(grp[TARGET], grp["predicted"])
        band_rows.append(
            (label, len(grp), r, float(grp["residual"].std(ddof=1)))
        )
        print(f"[task7]   {label}: n={len(grp)} RMSE={r:.4f} "
              f"residual_std={float(grp['residual'].std(ddof=1)):.4f}")
    missing = test_frame[test_frame["distance_km"].isna()]
    missing_rmse = rmse(missing[TARGET], missing["predicted"])
    missing_std = float(missing["residual"].std(ddof=1))
    print(f"[task7]   distance missing: n={len(missing)} "
          f"RMSE={missing_rmse:.4f} residual_std={missing_std:.4f}")
    band_rows.append(
        ("distance missing", len(missing), missing_rmse, missing_std)
    )

    # ------------------------------------------------------------------
    # Task 8 — Artefact.
    # ------------------------------------------------------------------
    print("\n--- Task 8: artefact ---")
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "eta_pipeline.joblib"
    joblib.dump(final_pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / 1e6
    size_kb = model_path.stat().st_size / 1e3
    model_sha = sha256_file(model_path)
    print(f"[task8] saved {model_path} ({size_mb:.2f} MB / {size_kb:.1f} KB, "
          f"SHA-256 {model_sha})")
    assert size_mb < 25, f"model file {size_mb:.2f} MB exceeds 25 MB"
    # Verify: load it back and predict five rows of data/test.csv.
    reloaded = joblib.load(model_path)
    five = reloaded.predict(X_test.head(5))
    assert np.all(np.isfinite(five)), "non-finite predictions on test rows"
    print(f"[task8] reloaded pipeline predicts 5 test rows: "
          f"{[round(float(v), 2) for v in five]}")
    print("[task8] A model file must never be loaded from an untrusted "
          "source: a pickled pipeline can run arbitrary code on load.")

    # ------------------------------------------------------------------
    # Acceptance gate.
    # ------------------------------------------------------------------
    print("\n--- Acceptance gate ---")
    assert len(log_df) >= 12, "experiment log needs at least 12 runs"
    assert (log_df["run_id"] == "FINAL").sum() == 1
    assert log_df.loc[log_df["run_id"] != "FINAL", "test_rmse"].eq("").all()
    assert log_df.loc[log_df["run_id"] != "FINAL", "test_r2"].eq("").all()
    assert (log_df["data_version"] == data_version).all()
    gate_ok = final_test_rmse <= target_rmse
    print(f"[gate] final test RMSE {final_test_rmse:.4f} vs target "
          f"{target_rmse:.4f} (30% below baseline {baseline_rmse:.4f}): "
          f"{'PASS' if gate_ok else 'FAIL'}")
    assert gate_ok, "final test RMSE did not reach 30% below baseline"
    print("PART B STAGE 1 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
