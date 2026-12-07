"""Part B Stage 2 — Cancellation-risk classification (brief tasks 9-16).

Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_cancel.py

Protocol (brief, Part B intro): no model selection, tuning, early
stopping, feature selection or threshold choice may use the test set.
The test set is used only to report final figures after each choice has
been made: the leakage demo's test ROC-AUC (task 10, a reporting
figure), the default logistic's test metrics at 0.5 (task 11), and the
final model's test metrics at the tuned threshold (task 14).

Model selection (task 12) uses stratified 5-fold cross-validation on
the training set only (shuffle, seed 42, the SAME folds for every
candidate). The decision threshold (task 14) is tuned on out-of-fold
training probabilities, never on the test set.

Costs (brief): a missed cancellation (false negative) costs INR 120, a
false alarm (false positive) costs INR 15. The threshold minimises the
expected cost, reported as INR per 1,000 orders:
``(120 * FN + 15 * FP) / n * 1000``.

Outputs:
    models/cancel_pipeline.joblib    the final pipeline (joblib,
                                     compress=3, under 25 MB)
    models/cancel_threshold.json     the tuned decision threshold and
                                     the costs it was chosen on

All printed numbers are quoted in ``reports/partB_cancel_risk.md``.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    compute_freq_counts,
    feature_names_after_preprocessing,
    make_cancel_pipeline,
    make_preprocessor,
)

SEED = 42
TARGET = "cancelled"
ROOT = Path(__file__).resolve().parent.parent

# Business costs from the brief (INR per order).
COST_FN = 120.0  # a missed cancellation
COST_FP = 15.0  # a false alarm

# Stratified 5-fold CV splitter used everywhere: shuffled, seed 42.
# The SAME folds are used for every candidate in task 12, for the
# decision-tree pruning search in task 13 and for the out-of-fold
# probabilities in task 14.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def sha256_file(path):
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cost_per_1000(tn, fp, fn, tp):
    """Expected business cost, INR per 1,000 orders, from confusion cells."""
    n = tn + fp + fn + tp
    return float((COST_FN * fn + COST_FP * fp) / n * 1000.0)


def metrics_from_cells(tn, fp, fn, tp):
    """Precision / recall / F1 computed by hand from the confusion cells."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * tp / (2.0 * tp + fp + fn)
        if (2.0 * tp + fp + fn) > 0
        else 0.0
    )
    return float(precision), float(recall), float(f1)


def check_hand_metrics(y_true, y_pred, label):
    """Assert the hand-computed metrics match scikit-learn's exactly."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    p, r, f = metrics_from_cells(int(tn), int(fp), int(fn), int(tp))
    p_sk = float(precision_score(y_true, y_pred, zero_division=0))
    r_sk = float(recall_score(y_true, y_pred, zero_division=0))
    f_sk = float(f1_score(y_true, y_pred, zero_division=0))
    assert abs(p - p_sk) < 1e-12, f"{label}: hand precision {p} != sklearn {p_sk}"
    assert abs(r - r_sk) < 1e-12, f"{label}: hand recall {r} != sklearn {r_sk}"
    assert abs(f - f_sk) < 1e-12, f"{label}: hand F1 {f} != sklearn {f_sk}"
    return int(tn), int(fp), int(fn), int(tp), p, r, f


def cv_pr_auc(pipe, X, y):
    """Mean / std / per-fold PR-AUC (average precision), 5-fold CV."""
    scores = cross_val_score(
        pipe, X, y, cv=CV, scoring="average_precision", n_jobs=1
    )
    return float(scores.mean()), float(scores.std()), [float(s) for s in scores]


def main():
    print("=" * 72)
    print("PART B STAGE 2 — CANCELLATION-RISK CLASSIFICATION")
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

    # ------------------------------------------------------------------
    # Task 9 — Problem framing: class imbalance and the right metric.
    # ------------------------------------------------------------------
    print("\n--- Task 9: class imbalance ---")
    n_train_pos = int(y.sum())
    n_train_neg = int(len(y) - n_train_pos)
    n_test_pos = int(y_test.sum())
    n_test_neg = int(len(y_test) - n_test_pos)
    train_rate = float(y.mean())
    test_rate = float(y_test.mean())
    print(f"[task9] train: cancelled={n_train_pos} not_cancelled={n_train_neg} "
          f"total={len(y)} positive_rate={train_rate:.4f}")
    print(f"[task9] test:  cancelled={n_test_pos} not_cancelled={n_test_neg} "
          f"total={len(y_test)} positive_rate={test_rate:.4f}")
    print(f"[task9] about 1 in {1.0 / train_rate:.1f} orders is cancelled "
          f"(train), 1 in {1.0 / test_rate:.1f} (test)")
    # Dummy classifier: predict "never cancelled" for every order.
    dummy_train_acc = n_train_neg / len(y)
    dummy_test_acc = n_test_neg / len(y_test)
    print(f"[task9] dummy 'never cancelled' accuracy: train "
          f"{dummy_train_acc:.4f} | test {dummy_test_acc:.4f}")
    # A no-skill ranker has PR-AUC equal to the positive rate.
    print(f"[task9] no-skill PR-AUC (= positive rate): train "
          f"{train_rate:.4f} | test {test_rate:.4f}")
    print("[task9] why accuracy is a poor metric here: the dummy that "
          "predicts 'never cancelled' already scores "
          f"{dummy_test_acc:.4f} accuracy on the test set while catching "
          "none of the cancellations, so accuracy rewards doing nothing.")
    print("[task9] why ROC-AUC is a poor metric here: it averages over "
          "all thresholds and is dominated by the 93% majority class, so "
          "it stays high even when the ranking among the rare cancelled "
          "orders is weak. PR-AUC (average precision) looks only at the "
          "precision-recall trade-off on the rare positive class, so it "
          "is the metric used for model selection in task 12.")
    assert abs(dummy_train_acc - (1.0 - train_rate)) < 1e-12
    assert abs(dummy_test_acc - (1.0 - test_rate)) < 1e-12

    # ------------------------------------------------------------------
    # Task 10 — Leakage demonstration.
    # ------------------------------------------------------------------
    print("\n--- Task 10: leakage demonstration ---")

    def build_features_with_leak(df, freq_counts):
        """build_features PLUS the two post-outcome columns.

        ``refund_issued`` is recorded only after the order outcome and
        ``delivery_time_min`` is only known once the order is delivered,
        so neither is known at order time.  This builder exists ONLY for
        the leakage demo: it shows what happens if they are (wrongly)
        used as features.
        """
        feats = build_features(df, freq_counts)
        feats["refund_issued"] = df["refund_issued"].values
        feats["delivery_time_min"] = df["delivery_time_min"].values
        return feats

    leak_numeric = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leak_preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                leak_numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    leak_pipe = Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features_with_leak,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", leak_preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    leak_pipe.fit(X, y)
    leak_test_proba = leak_pipe.predict_proba(X_test)[:, 1]
    leak_test_roc = float(roc_auc_score(y_test, leak_test_proba))
    leak_test_pr = float(average_precision_score(y_test, leak_test_proba))
    print(f"[task10] WITH leak features (refund_issued + "
          f"delivery_time_min): test ROC-AUC {leak_test_roc:.4f} | "
          f"test PR-AUC {leak_test_pr:.4f}")
    print("[task10] refund_issued is 1.0 for every cancelled train order "
          "and 0.0111 for non-cancelled ones: it is nearly the target "
          "itself, recorded after the outcome.")
    # The clean model (no leak features) for the comparison.
    clean_logreg = make_cancel_pipeline(
        LogisticRegression(max_iter=1000, random_state=SEED),
        freq_counts,
        drop_first=True,
    )
    clean_logreg.fit(X, y)
    clean_test_proba = clean_logreg.predict_proba(X_test)[:, 1]
    clean_test_roc = float(roc_auc_score(y_test, clean_test_proba))
    clean_test_pr = float(average_precision_score(y_test, clean_test_proba))
    print(f"[task10] WITHOUT leak features (clean logistic): test "
          f"ROC-AUC {clean_test_roc:.4f} | test PR-AUC {clean_test_pr:.4f}")
    print(f"[task10] the leak inflates test ROC-AUC by "
          f"{leak_test_roc - clean_test_roc:+.4f} "
          f"({clean_test_roc:.4f} -> {leak_test_roc:.4f}); the leaked "
          f"model is unusable at order time because neither feature "
          f"exists yet when the prediction must be made.")
    assert leak_test_roc > clean_test_roc, "leak did not inflate ROC-AUC"

    # ------------------------------------------------------------------
    # Task 11 — Logistic regression at the default 0.5 threshold.
    # ------------------------------------------------------------------
    print("\n--- Task 11: logistic regression at threshold 0.5 ---")
    logreg_pred = clean_logreg.predict(X_test)
    tn, fp, fn, tp, prec, rec, f1 = check_hand_metrics(
        y_test, logreg_pred, "logistic@0.5 test"
    )
    print(f"[task11] test confusion at 0.5: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"[task11] test precision={prec:.4f} recall={rec:.4f} "
          f"F1={f1:.4f} (hand-computed from the confusion cells, "
          f"verified against scikit-learn)")
    print(f"[task11] test ROC-AUC={clean_test_roc:.4f} "
          f"PR-AUC={clean_test_pr:.4f}")
    print(f"[task11] test cost at 0.5: "
          f"{cost_per_1000(tn, fp, fn, tp):.2f} INR per 1,000 orders")
    print("[task11] at 0.5 the model misses most cancellations "
          f"(recall {rec:.4f}): with only 6.5% positives the default "
          "threshold is far too high for a cost of INR 120 per miss "
          "versus INR 15 per false alarm, which is why task 14 retunes it.")

    # ------------------------------------------------------------------
    # Task 12 — Resampling comparison, same stratified 5-fold CV.
    # ------------------------------------------------------------------
    print("\n--- Task 12: resampling comparison (stratified 5-fold CV, "
          "seed 42, same folds) ---")
    neg_train, pos_train = n_train_neg, n_train_pos
    spw = neg_train / pos_train
    print(f"[task12] XGBoost scale_pos_weight = neg/pos = "
          f"{neg_train}/{pos_train} = {spw:.4f}")

    candidates = {}

    # (a) Logistic regression, default (no class weights).
    candidates["(a) logistic default"] = make_cancel_pipeline(
        LogisticRegression(max_iter=1000, random_state=SEED),
        freq_counts,
        drop_first=True,
    )
    # (b) Logistic regression, class weights inversely proportional.
    candidates["(b) logistic class_weight=balanced"] = make_cancel_pipeline(
        LogisticRegression(
            max_iter=1000, random_state=SEED, class_weight="balanced"
        ),
        freq_counts,
        drop_first=True,
    )
    # (c) Logistic + SMOTE only inside the training folds, via
    # imblearn.pipeline.Pipeline (the sampler is a pipeline step, so
    # cross_val_score resamples each training fold and never the
    # validation fold).
    candidates["(c) logistic + SMOTE (inside folds)"] = ImbPipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    # (c-alt) Logistic + ADASYN, same in-fold arrangement.
    candidates["(c-alt) logistic + ADASYN (inside folds)"] = ImbPipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("adasyn", ADASYN(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    # (d) Random forest with class weights inversely proportional.
    candidates["(d) random forest class_weight=balanced"] = (
        make_cancel_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=4,
            ),
            freq_counts,
            drop_first=False,
        )
    )
    # (e) XGBoost with scale_pos_weight = neg/pos.
    candidates["(e) xgboost scale_pos_weight=neg/pos"] = make_cancel_pipeline(
        XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=4,
        ),
        freq_counts,
        drop_first=False,
    )

    cv_results = {}
    for label, pipe in candidates.items():
        try:
            mean, std, folds = cv_pr_auc(pipe, X, y)
        except Exception as exc:  # ADASYN can fail on sparse neighbourhoods
            print(f"[task12] {label}: FAILED in CV ({exc!r}) — excluded")
            cv_results[label] = None
            continue
        cv_results[label] = (mean, std, folds)
        print(f"[task12] {label}: mean CV PR-AUC {mean:.4f} "
              f"(std {std:.4f}) folds "
              f"{[round(f, 4) for f in folds]}")

    scored = {k: v for k, v in cv_results.items() if v is not None}
    best_label = max(scored, key=lambda k: scored[k][0])
    best_mean = scored[best_label][0]
    print(f"[task12] best by mean CV PR-AUC: {best_label} "
          f"({best_mean:.4f}); no-skill PR-AUC is {train_rate:.4f}")
    assert best_mean > train_rate, "best model is no better than no-skill"

    # ------------------------------------------------------------------
    # Task 13 — Decision tree: unlimited vs pruned, Gini at the root.
    # ------------------------------------------------------------------
    print("\n--- Task 13: decision tree (unlimited vs pruned) ---")
    tree_pre = make_preprocessor(drop_first=False)
    tree_unlimited = make_cancel_pipeline(
        DecisionTreeClassifier(random_state=SEED),
        freq_counts,
        drop_first=False,
    )
    tree_unlimited.fit(X, y)
    unlimited_depth = tree_unlimited.named_steps["model"].get_depth()
    unlimited_leaves = tree_unlimited.named_steps["model"].get_n_leaves()
    print(f"[task13] unlimited tree: depth {unlimited_depth}, "
          f"{unlimited_leaves} leaves")
    # Hand-computed Gini impurity at the root from the train class counts.
    p1 = pos_train / len(y)
    p0 = 1.0 - p1
    gini_root_hand = 1.0 - p0 * p0 - p1 * p1
    gini_root_model = float(
        tree_unlimited.named_steps["model"].tree_.impurity[0]
    )
    print(f"[task13] root Gini hand-computed: {gini_root_hand:.10f} | "
          f"model tree_.impurity[0]: {gini_root_model:.10f}")
    assert abs(gini_root_hand - gini_root_model) < 1e-9, (
        "hand-computed root Gini does not match the fitted tree"
    )
    print("[task13] root Gini assertion PASSED (within 1e-9)")
    unlimited_cv_mean, unlimited_cv_std, unlimited_folds = cv_pr_auc(
        make_cancel_pipeline(
            DecisionTreeClassifier(random_state=SEED),
            freq_counts,
            drop_first=False,
        ),
        X,
        y,
    )
    print(f"[task13] unlimited tree mean CV PR-AUC {unlimited_cv_mean:.4f} "
          f"(std {unlimited_cv_std:.4f})")

    # Cost-complexity pruning: candidate alphas from the pruning path of
    # the unlimited tree.  Depth falls monotonically as alpha grows, so
    # scan every alpha, keep the ones whose refit tree has depth 1 to 4
    # (depth 0 is a single leaf with no rule to print, so it is not a
    # pruned tree worth reporting), and pick the best by mean CV PR-AUC.
    path = tree_unlimited.named_steps["model"].cost_complexity_pruning_path(
        tree_pre.fit_transform(build_features(X, freq_counts)), y
    )
    alphas = [float(a) for a in path.ccp_alphas]
    print(f"[task13] pruning path: {len(alphas)} candidate alphas "
          f"({alphas[0]:.6f} to {alphas[-1]:.6f})")
    pruned_options = []
    for alpha in alphas:
        tree_alpha = DecisionTreeClassifier(
            random_state=SEED, ccp_alpha=alpha
        )
        pipe_alpha = make_cancel_pipeline(
            tree_alpha, freq_counts, drop_first=False
        )
        pipe_alpha.fit(X, y)
        depth = pipe_alpha.named_steps["model"].get_depth()
        if depth < 1 or depth > 4:
            continue
        mean, std, _ = cv_pr_auc(
            make_cancel_pipeline(
                DecisionTreeClassifier(random_state=SEED, ccp_alpha=alpha),
                freq_counts,
                drop_first=False,
            ),
            X,
            y,
        )
        pruned_options.append((alpha, depth, mean, std))
        print(f"[task13]   ccp_alpha={alpha:.6f}: depth {depth}, "
              f"mean CV PR-AUC {mean:.4f} (std {std:.4f})")
    assert pruned_options, "no pruning alpha gives a tree of depth 1-4"
    best_alpha, pruned_depth, pruned_cv_mean, pruned_cv_std = max(
        pruned_options, key=lambda t: t[2]
    )
    pruned_tree = make_cancel_pipeline(
        DecisionTreeClassifier(random_state=SEED, ccp_alpha=best_alpha),
        freq_counts,
        drop_first=False,
    )
    pruned_tree.fit(X, y)
    pruned_model = pruned_tree.named_steps["model"]
    assert pruned_model.get_depth() <= 4, "pruned tree deeper than 4"
    pruned_test_proba = pruned_tree.predict_proba(X_test)[:, 1]
    pruned_test_pr = float(average_precision_score(y_test, pruned_test_proba))
    pruned_test_roc = float(roc_auc_score(y_test, pruned_test_proba))
    print(f"[task13] pruned tree chosen: ccp_alpha={best_alpha:.6f}, "
          f"depth {pruned_model.get_depth()}, "
          f"{pruned_model.get_n_leaves()} leaves, mean CV PR-AUC "
          f"{pruned_cv_mean:.4f} (std {pruned_cv_std:.4f}) vs unlimited "
          f"{unlimited_cv_mean:.4f}")
    print(f"[task13] pruned tree test PR-AUC {pruned_test_pr:.4f} "
          f"(reporting figure) | test ROC-AUC {pruned_test_roc:.4f}")
    pruned_names = feature_names_after_preprocessing(pruned_tree)
    rules = export_text(
        pruned_model,
        feature_names=[
            n.replace("num__", "").replace("cat__", "") for n in pruned_names
        ],
        max_depth=4,
    )
    print("[task13] pruned tree rules (depth at most 4):")
    print(rules)
    # The tree splits on STANDARDISED numerics (the pipeline scales them),
    # so the thresholds above are in standard deviations, not rupees or
    # kilometres.  Re-render the same rules with numeric thresholds
    # converted back to original units (threshold * scale + mean), so the
    # rules read as business rules.
    scaler = pruned_tree.named_steps["preprocess"].named_transformers_[
        "num"
    ].named_steps["scaler"]
    numeric_names = pruned_tree.named_steps["preprocess"].transformers_[0][2]
    plain_names = [
        n.replace("num__", "").replace("cat__", "") for n in pruned_names
    ]

    def render_rules(node, depth, lines):
        indent = "|   " * depth
        left = pruned_model.tree_.children_left[node]
        right = pruned_model.tree_.children_right[node]
        if left == -1:  # leaf
            value = pruned_model.tree_.value[node][0]
            n_leaf = int(pruned_model.tree_.n_node_samples[node])
            pred = int(np.argmax(value))
            frac = value[1] / value.sum() if value.sum() > 0 else 0.0
            lines.append(
                f"{indent}|--- class: {pred} (n={n_leaf}, "
                f"cancelled share {frac:.3f})"
            )
            return
        feat_idx = pruned_model.tree_.feature[node]
        feat_name = plain_names[feat_idx]
        thr = float(pruned_model.tree_.threshold[node])
        if feat_name in numeric_names:
            pos = list(numeric_names).index(feat_name)
            thr_orig = thr * float(scaler.scale_[pos]) + float(
                scaler.mean_[pos]
            )
            cond = f"{feat_name} <= {thr_orig:.2f}"
            cond_neg = f"{feat_name} >  {thr_orig:.2f}"
        else:  # a 0/1 one-hot dummy: <= 0.50 means "not this category"
            cond = f"{feat_name} <= 0.50  (not {feat_name})"
            cond_neg = f"{feat_name} >  0.50  ({feat_name})"
        lines.append(f"{indent}|--- {cond}")
        render_rules(left, depth + 1, lines)
        lines.append(f"{indent}|--- {cond_neg}")
        render_rules(right, depth + 1, lines)

    rule_lines = []
    render_rules(0, 0, rule_lines)
    rules_original_units = "\n".join(rule_lines)
    print("[task13] pruned tree rules in ORIGINAL units (numeric "
          "thresholds un-scaled):")
    print(rules_original_units)

    # ------------------------------------------------------------------
    # Task 14 — Threshold tuning on out-of-fold training probabilities.
    # ------------------------------------------------------------------
    print("\n--- Task 14: threshold tuning (out-of-fold training "
          "probabilities) ---")
    best_pipe = candidates[best_label]
    oof_proba = cross_val_predict(
        best_pipe, X, y, cv=CV, method="predict_proba", n_jobs=1
    )[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    oof_costs = []
    for t in thresholds:
        pred = (oof_proba >= t).astype(int)
        tn_o, fp_o, fn_o, tp_o = confusion_matrix(y, pred).ravel()
        oof_costs.append(cost_per_1000(int(tn_o), int(fp_o), int(fn_o), int(tp_o)))
    oof_costs = np.array(oof_costs)
    best_idx = int(np.argmin(oof_costs))
    best_threshold = float(thresholds[best_idx])
    best_oof_cost = float(oof_costs[best_idx])
    cost_at_05_oof = float(oof_costs[list(thresholds).index(0.5)])
    print(f"[task14] best model for thresholding: {best_label}")
    print(f"[task14] OOF cost sweep: thresholds 0.05-0.95 step 0.01; "
          f"minimum {best_oof_cost:.2f} INR per 1,000 orders at "
          f"threshold {best_threshold:.2f}")
    print(f"[task14] OOF cost at 0.5: {cost_at_05_oof:.2f} INR per "
          f"1,000 orders (saving "
          f"{cost_at_05_oof - best_oof_cost:.2f} per 1,000 orders by "
          f"retuning)")
    assert best_oof_cost <= cost_at_05_oof + 1e-9

    threshold_payload = {
        "model": best_label,
        "threshold": best_threshold,
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
        "oof_cost_per_1000_inr": round(best_oof_cost, 4),
        "oof_cost_at_0.5_per_1000_inr": round(cost_at_05_oof, 4),
        "sweep": "0.05-0.95 step 0.01 on out-of-fold training probabilities "
        "(stratified 5-fold CV, seed 42)",
        "data_version": data_version,
    }
    threshold_path = ROOT / "models" / "cancel_threshold.json"
    threshold_path.parent.mkdir(exist_ok=True)
    threshold_path.write_text(json.dumps(threshold_payload, indent=2) + "\n")
    print(f"[task14] saved {threshold_path}")

    # Refit the winning model on the whole training set and apply the
    # FIXED threshold to the test set (the threshold was chosen on
    # training OOF probabilities only).
    final_pipe = candidates[best_label]
    final_pipe.fit(X, y)
    test_proba = final_pipe.predict_proba(X_test)[:, 1]
    test_pred_tuned = (test_proba >= best_threshold).astype(int)
    tn, fp, fn, tp, prec, rec, f1 = check_hand_metrics(
        y_test, test_pred_tuned, "final@test-threshold"
    )
    test_cost = cost_per_1000(tn, fp, fn, tp)
    test_pr = float(average_precision_score(y_test, test_proba))
    test_roc = float(roc_auc_score(y_test, test_proba))
    test_pred_05 = (test_proba >= 0.5).astype(int)
    tn5, fp5, fn5, tp5, _, _, _ = check_hand_metrics(
        y_test, test_pred_05, "final@0.5 test"
    )
    test_cost_05 = cost_per_1000(tn5, fp5, fn5, tp5)
    print(f"[task14] FINAL test metrics at threshold {best_threshold:.2f}: "
          f"TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"[task14] FINAL test precision={prec:.4f} recall={rec:.4f} "
          f"F1={f1:.4f} (hand-computed from the confusion cells)")
    print(f"[task14] FINAL test PR-AUC={test_pr:.4f} "
          f"ROC-AUC={test_roc:.4f}")
    print(f"[task14] FINAL test cost: {test_cost:.2f} INR per 1,000 "
          f"orders (at 0.5 it would be {test_cost_05:.2f}; dummy "
          f"'never cancelled' would cost "
          f"{cost_per_1000(n_test_neg, 0, n_test_pos, 0):.2f})")

    # ------------------------------------------------------------------
    # Task 15 — SHAP for the tree model (XGBoost, task 12e).
    # ------------------------------------------------------------------
    print("\n--- Task 15: SHAP for the tree model (XGBoost) ---")
    import shap

    xgb_pipe = make_cancel_pipeline(
        XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=4,
        ),
        freq_counts,
        drop_first=False,
    )
    xgb_pipe.fit(X, y)
    xgb_model = xgb_pipe.named_steps["model"]
    xgb_names = [
        n.replace("num__", "").replace("cat__", "")
        for n in feature_names_after_preprocessing(xgb_pipe)
    ]
    xgb_test_t = xgb_pipe[:-1].transform(X_test)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(xgb_test_t)
    base_value = float(explainer.expected_value)
    print(f"[task15] SHAP base value (expected raw margin): "
          f"{base_value:.4f}")
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs)
    print("[task15] global top-5 features by mean |SHAP| (test set):")
    top5 = []
    for rank, idx in enumerate(order[:5], start=1):
        top5.append((xgb_names[idx], float(mean_abs[idx])))
        print(f"[task15]   {rank}. {xgb_names[idx]}: "
              f"{float(mean_abs[idx]):.4f}")
    # Three test orders: highest / median / lowest predicted risk.
    xgb_test_proba = xgb_pipe.predict_proba(X_test)[:, 1]
    ranked = np.argsort(xgb_test_proba)
    picks = {
        "highest risk": int(ranked[-1]),
        "median risk": int(ranked[len(ranked) // 2]),
        "lowest risk": int(ranked[0]),
    }
    margins = xgb_model.predict(xgb_test_t, output_margin=True)
    print("[task15] three test orders (by XGBoost predicted risk):")
    shap_rows = {}
    for label, row_idx in picks.items():
        row_sv = shap_values[row_idx]
        reconstructed = base_value + float(row_sv.sum())
        margin = float(margins[row_idx])
        assert abs(reconstructed - margin) < 1e-4, (
            f"SHAP additivity failed for {label} order: "
            f"base+sum {reconstructed} != margin {margin}"
        )
        top3_idx = np.argsort(-np.abs(row_sv))[:3]
        contribs = [
            (xgb_names[i], float(row_sv[i])) for i in top3_idx
        ]
        shap_rows[label] = {
            "test_row": row_idx,
            "order_id": str(test.iloc[row_idx]["order_id"]),
            "predicted_proba": float(xgb_test_proba[row_idx]),
            "raw_margin": margin,
            "base_value": base_value,
            "top3": contribs,
        }
        print(f"[task15]   {label}: test row {row_idx} "
              f"(order_id {test.iloc[row_idx]['order_id']}), "
              f"predicted risk {float(xgb_test_proba[row_idx]):.4f}, "
              f"raw margin {margin:.4f} = base {base_value:.4f} + "
              f"sum SHAP {float(row_sv.sum()):.4f}")
        for name, value in contribs:
            print(f"[task15]     {name}: {value:+.4f}")
    # Additivity over the whole test set (not just the three orders).
    reconstructed_all = base_value + shap_values.sum(axis=1)
    max_add_err = float(np.abs(reconstructed_all - margins).max())
    print(f"[task15] SHAP additivity over all {len(y_test)} test rows: "
          f"max |base + sum SHAP - raw margin| = {max_add_err:.2e}")
    assert max_add_err < 1e-4, "SHAP additivity failed on the test set"
    print("[task15] SHAP additivity assertion PASSED (within 1e-4)")

    # ------------------------------------------------------------------
    # Task 16 — Artefact.
    # ------------------------------------------------------------------
    print("\n--- Task 16: artefact ---")
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "cancel_pipeline.joblib"
    joblib.dump(final_pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / 1e6
    size_kb = model_path.stat().st_size / 1e3
    model_sha = sha256_file(model_path)
    print(f"[task16] saved {model_path} ({size_mb:.2f} MB / {size_kb:.1f} KB, "
          f"SHA-256 {model_sha})")
    assert size_mb < 25, f"model file {size_mb:.2f} MB exceeds 25 MB"
    # Verify: the first pipeline step is build_features, and the reloaded
    # pipeline predicts five rows of data/test.csv.
    first_step = final_pipe.steps[0]
    assert isinstance(first_step[1], FunctionTransformer), (
        "first pipeline step is not a FunctionTransformer"
    )
    assert first_step[1].func is build_features, (
        "first pipeline step is not build_features"
    )
    reloaded = joblib.load(model_path)
    five_proba = reloaded.predict_proba(X_test.head(5))[:, 1]
    assert np.all(np.isfinite(five_proba)), "non-finite probabilities"
    five_pred = (five_proba >= best_threshold).astype(int)
    print(f"[task16] first step is FunctionTransformer(build_features) — "
          f"verified")
    print(f"[task16] reloaded pipeline: 5 test rows, predicted risk "
          f"{[round(float(v), 4) for v in five_proba]}, "
          f"flagged at threshold {best_threshold:.2f}: "
          f"{[int(v) for v in five_pred]}")
    print("[task16] A model file must never be loaded from an untrusted "
          "source: a pickled pipeline can run arbitrary code on load.")

    # ------------------------------------------------------------------
    # Acceptance gate.
    # ------------------------------------------------------------------
    print("\n--- Acceptance gate ---")
    assert best_threshold >= 0.05 and best_threshold <= 0.95
    assert threshold_path.exists() and model_path.exists()
    print(f"[gate] best model: {best_label} (mean CV PR-AUC {best_mean:.4f} "
          f"vs no-skill {train_rate:.4f})")
    print(f"[gate] chosen threshold {best_threshold:.2f}, test cost "
          f"{test_cost:.2f} INR per 1,000 orders (0.5: {test_cost_05:.2f}; "
          f"dummy: {cost_per_1000(n_test_neg, 0, n_test_pos, 0):.2f})")
    print("PART B STAGE 2 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
