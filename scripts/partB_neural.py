"""Part B Stage 3 — Neural challenger (brief tasks 17-21).

Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_neural.py

Protocol (brief, Part B intro): no model selection, tuning, early
stopping or threshold choice may use the test set.  The test set is
used only to report the final comparison in task 20, after every
choice has been made on the training set (and its validation hold-out).

Setup: the SAME train/test split as Stages 1-2, and the SAME fitted
Stage 2 preprocessing (the fitted preprocessor inside the saved
``models/cancel_pipeline.joblib``, drop-first one-hot), converted to
dense NumPy arrays (the preprocessor already emits dense output).
20% of the training set is held out as validation (stratified,
seed 42) for early stopping and scheduling; the MLP trains on the
remaining 80%.

Architecture (task 17): ``CancelMLP`` — an ``nn.Module`` subclass.
Input = preprocessed feature count, hidden layers 64 then 32, each
hidden ``Linear`` followed by ``BatchNorm1d`` BEFORE ``ReLU``, output
1 unit, no BatchNorm/ReLU after the output, He/Kaiming initialisation.
The parameter count is computed two ways (closed-form formula and
``sum(p.numel())``) and asserted equal.

Training (task 18): ``BCEWithLogitsLoss`` with a positive-class weight
(neg/pos on the training subset), Adam optimiser, ``DataLoader``
batch 256 (shuffled for training).  Each batch runs the five steps in
order: zero grads, forward, loss, backward, optimiser step.
Evaluation runs with grad tracking disabled.  A reduce-on-plateau
scheduler watches validation PR-AUC; early stopping on validation
PR-AUC with patience 8; at most 60 epochs.  The epoch table prints
the learning rate read via ``optimizer.param_groups[0]["lr"]``.

Artefact (task 19): best weights saved with
``torch.save(model.state_dict(), "models/cancel_mlp.pt")``, reloaded
into a fresh model, and the validation logits asserted to match
within 1e-6.

Comparison (task 20): on the test set, the MLP is compared against
the best Stage 2 model (plain logistic regression) at Stage 2's
threshold rule (threshold 0.10): PR-AUC, recall, precision and cost
(INR per 1,000 orders) for both, plus a serving recommendation
(task 21, at most 150 words).

Costs (brief): a missed cancellation (false negative) costs INR 120,
a false alarm (false positive) costs INR 15; cost per 1,000 orders =
``(120 * FN + 15 * FP) / n * 1000``.

All printed numbers are quoted in ``reports/partB_neural_challenger.md``.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
TARGET = "cancelled"
ROOT = Path(__file__).resolve().parent.parent

# Business costs from the brief (INR per order).
COST_FN = 120.0  # a missed cancellation
COST_FP = 15.0  # a false alarm

# Stage 2 reference figures (reports/partB_cancel_risk.md, section 6):
# plain logistic regression, threshold 0.10, on the test set.
STAGE2_TEST_PR_AUC = 0.2443
STAGE2_TEST_RECALL = 0.5159
STAGE2_TEST_PRECISION = 0.1871
STAGE2_TEST_COST = 6020.07
STAGE2_THRESHOLD = 0.10

# Training hyperparameters.
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5


def sha256_file(path):
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cost_per_1000(tn, fp, fn, tp):
    """Expected business cost, INR per 1,000 orders, from confusion cells."""
    n = tn + fp + fn + tp
    return float((COST_FN * fn + COST_FP * fp) / n * 1000.0)


def metrics_at_threshold(y_true, proba, threshold):
    """Confusion cells, precision, recall and cost at a fixed threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    cost = cost_per_1000(tn, fp, fn, tp)
    return tn, fp, fn, tp, float(precision), float(recall), cost


class CancelMLP(nn.Module):
    """Cancellation-risk MLP: input -> 64 -> 32 -> 1 logit.

    Each hidden Linear is followed by BatchNorm1d BEFORE ReLU; the
    output layer has no BatchNorm and no ReLU (it emits a raw logit
    for BCEWithLogitsLoss).  All Linear weights use He/Kaiming
    initialisation; all biases start at zero.
    """

    def __init__(self, n_features):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        # He/Kaiming initialisation: gain for ReLU on the hidden
        # layers, plain (linear) gain on the output layer.
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.fc3.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x


def count_parameters_formula(n_features):
    """Closed-form parameter count for CancelMLP.

    Linear: in * out weights + out biases.  BatchNorm1d: 2 parameters
    per feature (weight and bias); the running mean/variance are
    buffers, not parameters, so they are not counted here or by
    ``sum(p.numel())``.
    """
    return (
        (n_features * 64 + 64)  # fc1
        + (2 * 64)  # bn1 weight + bias
        + (64 * 32 + 32)  # fc2
        + (2 * 32)  # bn2 weight + bias
        + (32 * 1 + 1)  # fc3
    )


@torch.no_grad()
def predict_logits(model, X_tensor, batch_size=1024):
    """Raw logits for a tensor, in evaluation mode, grads disabled."""
    model.eval()
    logits = []
    for start in range(0, len(X_tensor), batch_size):
        batch = X_tensor[start : start + batch_size]
        logits.append(model(batch).squeeze(1))
    return torch.cat(logits).numpy()


def main():
    print("=" * 72)
    print("PART B STAGE 3 — NEURAL CHALLENGER (CANCELLATION RISK)")
    print("=" * 72)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[setup] torch {torch.__version__} | seed {SEED}")

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    data_version = sha256_file(ROOT / "data" / "train.csv")
    print(f"[setup] train rows: {len(train)} | test rows: {len(test)}")
    print(f"[setup] data_version (SHA-256 of data/train.csv): {data_version}")

    # ------------------------------------------------------------------
    # Setup — same fitted Stage 2 preprocessing, converted to dense.
    # ------------------------------------------------------------------
    print("\n--- Setup: Stage 2 preprocessing, dense ---")
    stage2_pipe = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold_payload = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text()
    )
    assert threshold_payload["threshold"] == STAGE2_THRESHOLD
    # The saved pipeline is features -> preprocess -> logistic; the
    # first two steps are the fitted Stage 2 preprocessing.
    X_train = stage2_pipe[:-1].transform(train.drop(columns=[TARGET]))
    X_test = stage2_pipe[:-1].transform(test.drop(columns=[TARGET]))
    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()
    assert isinstance(X_train, np.ndarray) and X_train.dtype == np.float64
    n_features = X_train.shape[1]
    print(f"[setup] preprocessed feature count: {n_features} "
          f"(dense, {X_train.shape} train / {X_test.shape} test)")
    print(f"[setup] Stage 2 threshold reloaded: "
          f"{threshold_payload['threshold']:.2f} "
          f"(model: {threshold_payload['model']})")

    # Validation hold-out: 20% of training, stratified, seed 42.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train,
        random_state=SEED,
    )
    print(f"[setup] train subset: {len(y_tr)} rows "
          f"({int(y_tr.sum())} cancelled, rate {y_tr.mean():.4f})")
    print(f"[setup] validation:   {len(y_val)} rows "
          f"({int(y_val.sum())} cancelled, rate {y_val.mean():.4f})")
    print(f"[setup] test:         {len(y_test)} rows "
          f"({int(y_test.sum())} cancelled, rate {y_test.mean():.4f})")
    assert len(y_tr) + len(y_val) == len(y_train)

    # ------------------------------------------------------------------
    # Task 17 — Architecture and parameter count (two ways).
    # ------------------------------------------------------------------
    print("\n--- Task 17: architecture ---")
    model = CancelMLP(n_features)
    print(f"[task17] CancelMLP: Linear({n_features}, 64) -> "
          f"BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> "
          f"BatchNorm1d(32) -> ReLU -> Linear(32, 1)")
    print("[task17] no BatchNorm or ReLU after the output layer "
          "(raw logit for BCEWithLogitsLoss)")
    print("[task17] He/Kaiming initialisation on all Linear weights, "
          "biases zero")
    n_params_formula = count_parameters_formula(n_features)
    n_params_actual = sum(p.numel() for p in model.parameters())
    print(f"[task17] parameter count by formula: {n_params_formula}")
    print(f"[task17] parameter count by sum(p.numel()): {n_params_actual}")
    assert n_params_formula == n_params_actual, (
        f"parameter counts differ: formula {n_params_formula} != "
        f"sum(p.numel()) {n_params_actual}"
    )
    print("[task17] parameter-count assertion PASSED (formula == "
          "sum(p.numel()))")

    # ------------------------------------------------------------------
    # Task 18 — Training loop.
    # ------------------------------------------------------------------
    print("\n--- Task 18: training ---")
    n_neg_tr = int((y_tr == 0).sum())
    n_pos_tr = int((y_tr == 1).sum())
    pos_weight = torch.tensor(n_neg_tr / n_pos_tr, dtype=torch.float32)
    print(f"[task18] positive-class weight (neg/pos on train subset): "
          f"{n_neg_tr}/{n_pos_tr} = {float(pos_weight):.4f}")
    print(f"[task18] no-skill validation PR-AUC (= validation positive "
          f"rate): {y_val.mean():.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
    )

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True
    )
    print(f"[task18] DataLoader batch size {BATCH_SIZE}, "
          f"shuffle=True, {len(train_loader)} batches per epoch")

    best_val_pr_auc = -1.0
    best_state = None
    best_epoch = -1
    epochs_without_improvement = 0
    epoch_rows = []
    print("[task18] epoch | train loss | val loss | val PR-AUC | lr")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for X_batch, y_batch in train_loader:
            # The five steps, in order:
            optimizer.zero_grad()  # (1) zero grads
            logits = model(X_batch)  # (2) forward
            loss = criterion(logits, y_batch)  # (3) loss
            loss.backward()  # (4) backward
            optimizer.step()  # (5) optimiser step
            train_loss_sum += float(loss.item())
            train_batches += 1
        train_loss = train_loss_sum / train_batches

        # Validation, grad tracking disabled.
        with torch.no_grad():
            model.eval()
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_proba = torch.sigmoid(val_logits).squeeze(1).numpy()
        val_pr_auc = float(average_precision_score(y_val, val_proba))
        lr_now = optimizer.param_groups[0]["lr"]
        epoch_rows.append(
            (epoch, train_loss, val_loss, val_pr_auc, lr_now)
        )
        print(f"[task18] {epoch:3d} | {train_loss:.4f} | {val_loss:.4f} "
              f"| {val_pr_auc:.4f} | {lr_now:.6f}")

        scheduler.step(val_pr_auc)
        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_pr_auc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print(f"[task18] early stopping after epoch {epoch}: "
                  f"no validation PR-AUC improvement for "
                  f"{EARLY_STOP_PATIENCE} epochs")
            break

    epochs_run = len(epoch_rows)
    print(f"[task18] trained {epochs_run} epoch(s) "
          f"(cap {MAX_EPOCHS}); best epoch {best_epoch} with validation "
          f"PR-AUC {best_val_pr_auc:.4f} vs no-skill {y_val.mean():.4f}")
    assert best_state is not None
    assert best_val_pr_auc > y_val.mean(), (
        "best validation PR-AUC is no better than no-skill"
    )

    # Restore the best weights before saving / evaluating.
    model.load_state_dict(best_state)

    # ------------------------------------------------------------------
    # Task 19 — Save best weights, reload, check logits match.
    # ------------------------------------------------------------------
    print("\n--- Task 19: save and reload ---")
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    mlp_path = models_dir / "cancel_mlp.pt"
    torch.save(model.state_dict(), mlp_path)
    size_mb = mlp_path.stat().st_size / 1e6
    size_kb = mlp_path.stat().st_size / 1e3
    mlp_sha = sha256_file(mlp_path)
    print(f"[task19] saved {mlp_path} ({size_mb:.2f} MB / "
          f"{size_kb:.1f} KB, SHA-256 {mlp_sha})")
    assert size_mb < 25, f"model file {size_mb:.2f} MB exceeds 25 MB"

    val_logits_before = predict_logits(model, X_val_t)
    fresh_model = CancelMLP(n_features)
    fresh_model.load_state_dict(torch.load(mlp_path, weights_only=True))
    val_logits_after = predict_logits(fresh_model, X_val_t)
    max_logit_diff = float(
        np.abs(val_logits_before - val_logits_after).max()
    )
    print(f"[task19] reloaded into a fresh CancelMLP; max |logit "
          f"difference| on validation: {max_logit_diff:.2e}")
    assert max_logit_diff < 1e-6, (
        f"reloaded logits differ by {max_logit_diff}, over 1e-6"
    )
    print("[task19] reload assertion PASSED (within 1e-6)")

    # ------------------------------------------------------------------
    # Task 20 — Test comparison against the best Stage 2 model.
    # ------------------------------------------------------------------
    print("\n--- Task 20: test comparison (threshold 0.10) ---")
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    mlp_test_logits = predict_logits(model, X_test_t)
    mlp_test_proba = 1.0 / (1.0 + np.exp(-mlp_test_logits))
    mlp_test_pr = float(average_precision_score(y_test, mlp_test_proba))
    mlp_cells = metrics_at_threshold(y_test, mlp_test_proba, STAGE2_THRESHOLD)
    mlp_tn, mlp_fp, mlp_fn, mlp_tp, mlp_prec, mlp_rec, mlp_cost = mlp_cells
    print(f"[task20] MLP test PR-AUC {mlp_test_pr:.4f}")
    print(f"[task20] MLP test at threshold {STAGE2_THRESHOLD:.2f}: "
          f"TN={mlp_tn} FP={mlp_fp} FN={mlp_fn} TP={mlp_tp}")
    print(f"[task20] MLP test precision={mlp_prec:.4f} "
          f"recall={mlp_rec:.4f} cost={mlp_cost:.2f} INR per 1,000 orders")

    # Best Stage 2 model, recomputed from the saved pipeline.
    logreg_test_proba = stage2_pipe.predict_proba(
        test.drop(columns=[TARGET])
    )[:, 1]
    logreg_test_pr = float(average_precision_score(y_test, logreg_test_proba))
    logreg_cells = metrics_at_threshold(
        y_test, logreg_test_proba, STAGE2_THRESHOLD
    )
    lg_tn, lg_fp, lg_fn, lg_tp, lg_prec, lg_rec, lg_cost = logreg_cells
    print(f"[task20] logistic (Stage 2) test PR-AUC {logreg_test_pr:.4f}")
    print(f"[task20] logistic (Stage 2) test at threshold "
          f"{STAGE2_THRESHOLD:.2f}: TN={lg_tn} FP={lg_fp} FN={lg_fn} "
          f"TP={lg_tp}")
    print(f"[task20] logistic (Stage 2) test precision={lg_prec:.4f} "
          f"recall={lg_rec:.4f} cost={lg_cost:.2f} INR per 1,000 orders")
    # Recomputed Stage 2 figures must reproduce the report.
    assert abs(logreg_test_pr - STAGE2_TEST_PR_AUC) < 1e-3
    assert abs(lg_rec - STAGE2_TEST_RECALL) < 1e-3
    assert abs(lg_prec - STAGE2_TEST_PRECISION) < 1e-3
    assert abs(lg_cost - STAGE2_TEST_COST) < 0.01
    print("[task20] recomputed Stage 2 figures match "
          "reports/partB_cancel_risk.md")

    print(f"[task20] PR-AUC difference (MLP - logistic): "
          f"{mlp_test_pr - logreg_test_pr:+.4f}")
    print(f"[task20] cost difference (MLP - logistic): "
          f"{mlp_cost - lg_cost:+.2f} INR per 1,000 orders")
    print(f"[task20] recall difference (MLP - logistic): "
          f"{mlp_rec - lg_rec:+.4f} | precision difference: "
          f"{mlp_prec - lg_prec:+.4f}")

    # ------------------------------------------------------------------
    # Task 21 — Recommendation (at most 150 words).
    # ------------------------------------------------------------------
    print("\n--- Task 21: recommendation ---")
    if mlp_cost < lg_cost and mlp_test_pr >= logreg_test_pr:
        serve = "MLP"
    elif mlp_cost < lg_cost:
        serve = "MLP"
    else:
        serve = "logistic regression"
    if serve == "MLP":
        recommendation = (
            f"Serve the MLP. On the test set it reaches PR-AUC "
            f"{mlp_test_pr:.4f} against {logreg_test_pr:.4f} for the "
            f"logistic model, and at the shared threshold of 0.10 it "
            f"costs {mlp_cost:.2f} INR per 1,000 orders against "
            f"{lg_cost:.2f} for logistic, while catching {mlp_tp} of "
            f"{int(y_test.sum())} cancellations (recall {mlp_rec:.4f}) "
            f"against {lg_tp} (recall {lg_rec:.4f}). The extra "
            f"complexity earns its keep: it ranks risky orders better "
            f"and it is cheaper to run at the same operating point. "
            f"Keep the 0.10 threshold and the cheap-intervention rule "
            f"(a confirmation call or message, never an automatic "
            f"block), because precision is still only {mlp_prec:.4f}: "
            f"most flags are false alarms. Retrain and re-check the "
            f"threshold whenever the order mix or the INR 120 / INR 15 "
            f"costs change."
        )
    else:
        recommendation = (
            f"Serve the logistic regression model. On the test set the "
            f"MLP reaches PR-AUC {mlp_test_pr:.4f} against "
            f"{logreg_test_pr:.4f} for logistic, and at the shared "
            f"threshold of 0.10 it costs {mlp_cost:.2f} INR per 1,000 "
            f"orders against {lg_cost:.2f} for logistic, catching "
            f"{mlp_tp} of {int(y_test.sum())} cancellations (recall "
            f"{mlp_rec:.4f}) against {lg_tp} (recall {lg_rec:.4f}). "
            f"The neural challenger does not beat the simpler model on "
            f"either ranking or cost, so its extra complexity, training "
            f"time and harder-to-explain scores buy nothing here. Keep "
            f"logistic at threshold 0.10 with the cheap-intervention "
            f"rule (a confirmation call or message, never an automatic "
            f"block), because precision is still only {lg_prec:.4f}. "
            f"Revisit a neural model only if more order-time signal "
            f"becomes available."
        )
    n_words = len(recommendation.split())
    print(f"[task21] recommendation ({n_words} words):")
    print(recommendation)
    assert n_words <= 150, f"recommendation is {n_words} words, over 150"

    # ------------------------------------------------------------------
    # Acceptance gate.
    # ------------------------------------------------------------------
    print("\n--- Acceptance gate ---")
    assert epochs_run <= MAX_EPOCHS
    assert mlp_path.exists()
    print(f"[gate] best epoch {best_epoch} / {epochs_run} run, "
          f"validation PR-AUC {best_val_pr_auc:.4f}")
    print(f"[gate] test PR-AUC: MLP {mlp_test_pr:.4f} vs logistic "
          f"{logreg_test_pr:.4f}; test cost per 1,000 orders: MLP "
          f"{mlp_cost:.2f} vs logistic {lg_cost:.2f}")
    print(f"[gate] recommendation: serve {serve}")
    print("PART B STAGE 3 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
