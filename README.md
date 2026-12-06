# Zomato Order Intelligence Platform

A Masai capstone project that builds one connected system for a food-delivery
platform: predicting how long an order will take, estimating the risk that it
gets cancelled, understanding customer segments, flagging anomalous orders,
recommending restaurants, and answering support questions from a fixed
help-centre corpus — all served behind a small API with release gates,
monitoring and drift checks.

Everything here runs offline on CPU with free, open-source tools. The data is
fully synthetic: it is produced by the generator script in this repository
(`data/generate_data.py`, seed 2026), so there is no real Zomato data, no
external dataset to download, and no API key anywhere in the project.

## What the system does

| Part | Contents | Report |
|---|---|---|
| A | Data cleaning, train/test split, statistical audit of the orders data | `reports/partA_data_audit.md` |
| B | Delivery-time (ETA) regression, cancellation-risk classification, and a PyTorch neural challenger | `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md` |
| C | Customer segmentation (K-Means + PCA), anomaly detection, item-based restaurant recommendation | `reports/partC_customer_intelligence.md` |
| D | Support assistant: ticket triage, retrieval over the help-centre corpus, guardrails, evaluation | `reports/partD_support_assistant.md` |
| E | FastAPI serving, packaging, release gates, logging/monitoring, drift, fairness and documentation | `reports/partE_serving_and_responsible_ai.md` |

Build status: Part A is complete and verified against the brief's reference
numbers, and Part B Stage 1 (the delivery-time regression model) is
complete: the final ElasticNet model reaches a test RMSE of 6.11 minutes,
58.56% below the train-mean baseline, against the required 30%.
Parts B Stages 2–3 and C–E are being added in order, one stage at a time;
this README is updated as each part lands, and the reproduction list below
always matches the code that is actually in the repository.

## Repository layout

```
data/         generate_data.py, the generated files, and the Part A splits
              (train.csv, test.csv, train_imputed.csv, test_imputed.csv)
src/          importable modules (cleaning.py, features.py, ...)
scripts/      one runnable script per part (partA_*.py, partB_*.py, ...)
reports/      one Markdown report per part, quoting numbers the scripts print
experiments/  experiment_log.csv for the Part B model runs
models/       saved pipelines and the cancellation threshold (each under 25 MB)
prompts/      prompt templates for the Part D support assistant
app/          the FastAPI service (Part E)
guardrails/   input and output guards for the support assistant
mlops/        release gates, monitoring and drift checks
tests/        plain-Python API checks using assert
docs/         verification log, model cards and decision records
```

## Reproduce everything

Run every command from the repository root. Scripts use paths relative to the
root, fix their random seed to 42 (the data generator keeps its own seed,
2026), and print the key numbers that the matching report quotes.

1. Generate the data:

   ```
   python data/generate_data.py
   ```

   Prints: `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`,
   a clean cancellation rate of `0.0653`, and `interactions: 19694`,
   `tickets 600`, `docs 18`, `golden 16`.

2. Part A — clean, split and audit the orders data:

   ```
   PYTHONPATH=. python scripts/partA_data_audit.py
   ```

   Prints the cleaning log (12,400 raw rows down to 11,960 cleaned; train
   9,568 / test 2,392) and ends with
   `PART A AUDIT COMPLETE — all assertions passed.`

3. Part B Stage 1 — fit the delivery-time (ETA) regression model:

   ```
   PYTHONPATH=. python scripts/partB_eta.py
   ```

   Prints the baseline test RMSE (14.7496 minutes) and the 30% target
   (10.3247 minutes), the linear rank check (29 = 28 columns + 1
   intercept), the KNN table (best k = 13), the Ridge/Lasso/ElasticNet
   grids, the random-forest and XGBoost validation figures, all 23 runs
   of the experiment log, the residual analysis by city and distance
   band, and ends with
   `PART B STAGE 1 COMPLETE — all assertions passed.`
   The chosen ElasticNet model reaches a final test RMSE of 6.1115
   minutes (58.56% below baseline) and is saved as
   `models/eta_pipeline.joblib`.

   Further commands are added here, in order, as Parts B–E are built.

## Free-path choices

- **Data:** synthetic and generated locally with NumPy and pandas only.
- **Modelling stack:** scikit-learn, SciPy and XGBoost; PyTorch (CPU) for the
  neural challenger. No paid service is used at any point.
- **Support assistant (Part D) and packaging (Part E):** the brief allows a
  small local open-source model or a deterministic stub, a local embedding
  model or a TF-IDF stand-in, and Docker or a documented alternative. The
  choice actually used for each will be declared in this section and in the
  Part D/E reports as those parts are built.

## Running the API

The API arrives with Part E in `app/main.py` and will be started with:

```
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

It exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`,
`POST /predict/cancel-risk` and `POST /support/ask`, loading the saved
pipelines from `models/` once at start-up.
