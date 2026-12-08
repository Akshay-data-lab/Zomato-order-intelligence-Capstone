# Part B Stage 3 — Neural Challenger (Cancellation Risk)

All numbers in this report are printed by `scripts/partB_neural.py`
(run from the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_neural.py`,
seed 42 everywhere). Environment: python 3.12.3,
pandas 2.1.4, numpy 1.26.4, scipy 1.11.4,
scikit-learn 1.9.1, torch 2.15.0+cpu.
The script prints every number quoted here, and ends with
`PART B STAGE 3 COMPLETE — all assertions passed.`

## 1. Setup: same split, same fitted Stage 2 preprocessing (tasks 17–18)

The challenger reuses the **same train/test split** as Stages 1–2
(train 9,568 / test 2,392) and the **same fitted Stage 2
preprocessing** — the fitted preprocessor inside the saved
`models/cancel_pipeline.joblib` (median imputation + standard
scaling for numerics, most-frequent imputation + one-hot encoding
with `drop="first"` for categoricals), converted to dense NumPy
arrays. The preprocessor is fitted on training data only, so the
test set never influences it. The result is **28 preprocessed
features**.

**Validation hold-out.** 20% of the training set is held out as
validation (stratified, seed 42), and the MLP trains on the
remaining 80%:

| split | rows | cancelled | positive rate |
|---|---|---|---|
| train subset (MLP training) | 7,654 | 501 | 0.0655 |
| validation | 1,914 | 125 | 0.0653 |
| test (final comparison only) | 2,392 | 157 | 0.0656 |

No model selection, tuning, early stopping or threshold choice uses
the test set; the test set is used only once, in section 5, to report
the final comparison.

## 2. Architecture (task 17)

`CancelMLP`, an `nn.Module` subclass in `scripts/partB_neural.py`:

```
Linear(28, 64) -> BatchNorm1d(64) -> ReLU
               -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU
               -> Linear(32, 1)          (raw logit, no BatchNorm, no ReLU)
```

Each hidden `Linear` is followed by `BatchNorm1d` **before** `ReLU`,
exactly as the brief requires; the output layer has no BatchNorm
and no ReLU, because it emits a raw logit for `BCEWithLogitsLoss`.
All `Linear` weights use He/Kaiming initialisation (ReLU gain on the
hidden layers, linear gain on the output layer); all biases start at
zero.

**Parameter count, two ways (asserted equal in the script):**

| method | count |
|---|---|
| closed-form formula: (28×64+64) + 2×64 + (64×32+32) + 2×32 + (32×1+1) | **4,161** |
| `sum(p.numel())` over the model parameters | **4,161** |

(BatchNorm contributes 2 parameters per feature — weight and bias.
Its running mean/variance are buffers, not parameters, so they are
counted by neither method.)

## 3. Training (task 18)

- **Loss:** `BCEWithLogitsLoss` with a positive-class weight of
  **14.2774** (neg/pos on the training subset: 7,153 / 501), so a
  missed cancellation counts about fourteen times as much as a
  correctly handled non-cancellation in the loss.
- **Optimiser:** Adam, learning rate 0.001.
- **Batches:** `DataLoader`, batch size 256, shuffled for training
  (30 batches per epoch). Each batch runs the five steps in order:
  zero grads, forward, loss, backward, optimiser step. Evaluation
  runs with grad tracking disabled (`torch.no_grad()`).
- **Scheduler:** reduce-on-plateau on validation PR-AUC (factor 0.5,
  patience 3). The learning rate is read each epoch via
  `optimizer.param_groups[0]["lr"]` and printed in the table.
- **Early stopping:** on validation PR-AUC, patience 8; at most
  60 epochs.
- **No-skill baseline on validation:** PR-AUC equal to the validation
  positive rate, **0.0653**.

**Epoch table** (train/val loss are the weighted BCE loss; val
PR-AUC is average precision on the validation hold-out):

| epoch | train loss | val loss | val PR-AUC | lr |
|---|---|---|---|---|
| 1 | 1.3052 | 1.1974 | 0.1591 | 0.001000 |
| 2 | 1.1704 | 1.1463 | 0.1978 | 0.001000 |
| 3 | 1.1366 | 1.1310 | **0.2084** | 0.001000 |
| 4 | 1.1135 | 1.1187 | 0.2039 | 0.001000 |
| 5 | 1.0891 | 1.1215 | 0.2056 | 0.001000 |
| 6 | 1.0721 | 1.1233 | 0.2039 | 0.001000 |
| 7 | 1.0639 | 1.1175 | 0.2052 | 0.001000 |
| 8 | 1.0449 | 1.1188 | 0.2055 | 0.000500 |
| 9 | 1.0353 | 1.1190 | 0.2068 | 0.000500 |
| 10 | 1.0266 | 1.1246 | 0.2037 | 0.000500 |
| 11 | 1.0231 | 1.1266 | 0.2029 | 0.000500 |

Training stopped after epoch 11: no validation PR-AUC improvement
for 8 epochs (patience 8), so the 60-epoch cap was never reached.
**Best epoch 3, validation PR-AUC 0.2084** — about three times the
no-skill 0.0653, and in line with the Stage 2 logistic model's mean
CV PR-AUC of 0.2046. The learning rate halved to 0.0005 at epoch 8
after the plateau. The pattern is classic mild overfitting: the
training loss keeps falling (1.3052 → 1.0231) while the validation
PR-AUC stalls around 0.20–0.21 after epoch 3 and the validation
loss creeps up (1.1175 → 1.1266).

## 4. Artefact (task 19)

The best weights (epoch 3) are saved with
`torch.save(model.state_dict(), "models/cancel_mlp.pt")`:
**23.1 KB** (0.02 MB, far under the 25 MB limit), SHA-256
`e7b0003a29b2c19889d64987c874f74fce457595f6a2661d0bdf5c2762daf0ac`.

The file was reloaded into a **fresh** `CancelMLP` and the validation
logits compared: maximum absolute difference **0.00e+00**, within
the required 1e-6 (asserted in the script). The saved weights
reproduce the trained model exactly.

**A model file must never be loaded from an untrusted source:** a
PyTorch state dict loaded without `weights_only=True` can run
arbitrary code; this project loads it with `weights_only=True` and
only from its own builds.

## 5. Test comparison against the best Stage 2 model (task 20)

Both models are scored on the test set at **Stage 2's threshold
rule, threshold 0.10** (the threshold tuned on out-of-fold training
probabilities in Stage 2; it is not retuned here). Costs are
INR per 1,000 orders at INR 120 per missed cancellation and
INR 15 per false alarm.

| model | test PR-AUC | precision | recall | test cost (INR / 1,000 orders) |
|---|---|---|---|---|
| **MLP (challenger)** | 0.1876 | 0.0659 | 1.0000 | **13,959.03** |
| **logistic regression (Stage 2)** | **0.2443** | **0.1871** | 0.5159 | **6,020.07** |
| difference (MLP − logistic) | −0.0567 | −0.1212 | +0.4841 | +7,938.96 |

Confusion at threshold 0.10:

| model | TN | FP | FN | TP |
|---|---|---|---|---|
| MLP | 9 | 2,226 | 0 | 157 |
| logistic regression | 1,883 | 352 | 76 | 81 |

The Stage 2 figures were recomputed from the saved pipeline in the
script and match `reports/partB_cancel_risk.md` exactly (PR-AUC
0.2443, recall 0.5159, precision 0.1871, cost 6,020.07).

**The challenger loses, on both measures.** Its ranking is worse
(PR-AUC 0.1876 vs 0.2443), and at the shared 0.10 threshold it
flags almost every order (2,226 false alarms, recall 1.0000,
precision 0.0659) — so many false alarms that it costs
13,959.03 INR per 1,000 orders, more than twice the logistic
model and worse even than flagging nothing (the dummy "never
cancelled" costs 7,876.25). Two things explain it:

1. **The positive-class weight inflates the probabilities.**
   Weighting cancelled orders ~14× in the loss pushes the
   network's output probabilities upward across the board, so a
   threshold of 0.10 — tuned for the unweighted logistic model's
   probability scale — sits far too low for the MLP. Nearly every
   order crosses it. The threshold belongs to the logistic model;
   the MLP was never given a threshold of its own, because the
   brief's comparison is at Stage 2's rule.
2. **The extra capacity buys nothing on this signal.** The
   validation PR-AUC stalls at 0.2084 while training loss keeps
   falling (section 3): the network memorises training orders
   instead of finding new structure. The cancellation signal in
   these 28 order-time features is weak and mostly monotone
   (longer, more expensive, cash-on-delivery orders cancel more),
   which is exactly what a linear model captures. A neural network
   needs either more signal or more data to earn its keep, and
   neither is available here.

This is a useful negative result, not a failure of the exercise:
the challenger was built, trained honestly, and beaten by the
simpler model — which is precisely why the brief asks for a
challenger instead of assuming the neural model wins.

## 6. Recommendation (task 21, 108 words)

> Serve the logistic regression model. On the test set the MLP
> reaches PR-AUC 0.1876 against 0.2443 for logistic, and at the
> shared threshold of 0.10 it costs 13959.03 INR per 1,000 orders
> against 6020.07 for logistic, catching 157 of 157 cancellations
> (recall 1.0000) against 81 (recall 0.5159). The neural challenger
> does not beat the simpler model on either ranking or cost, so its
> extra complexity, training time and harder-to-explain scores buy
> nothing here. Keep logistic at threshold 0.10 with the
> cheap-intervention rule (a confirmation call or message, never an
> automatic block), because precision is still only 0.1871. Revisit
> a neural model only if more order-time signal becomes available.

**Limitations.** The comparison holds the threshold fixed at the
logistic model's 0.10: the MLP's probabilities are on a different
scale because of the positive-class weight, so its cost at 0.10 is
not the best the MLP could do at its own threshold — but the brief
asks for the comparison at Stage 2's rule, and the MLP also loses
on the threshold-free ranking (PR-AUC), which no threshold choice
can fix. The validation set (1,914 rows, 125 cancellations) is
small, so the best-epoch choice (epoch 3) is noisy; a different
seed or split could move the MLP's validation PR-AUC by a few
hundredths, but not by the 0.057 gap to logistic on test. The
MLP trains on 80% of the training data (7,654 rows) while the
logistic model trains on all 9,568 — a deliberate consequence of
the validation hold-out, and worth noting when reading the gap.

## 7. Files produced

- `scripts/partB_neural.py` — the Stage 3 script (tasks 17–21).
- `models/cancel_mlp.pt` — the best-epoch MLP weights (23.1 KB).
- `reports/partB_neural_challenger.md` — this report.
- `requirements.txt` — added `torch==2.15.0+cpu`.
