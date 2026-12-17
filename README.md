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
numbers, Part B Stage 1 (the delivery-time regression model) is
complete: the final ElasticNet model reaches a test RMSE of 6.11 minutes,
58.56% below the train-mean baseline, against the required 30%; and
Part B Stage 2 (the cancellation-risk model) is complete: the final
logistic model reaches a test PR-AUC of 0.2443 against a no-skill
0.0656, and at the cost-tuned threshold of 0.10 it catches 51.6% of
test cancellations at a cost of 6,020.07 INR per 1,000 orders, against
7,600.33 at the default 0.5 threshold and 7,876.25 for never flagging
anything; and Part B Stage 3 (the PyTorch neural challenger) is
complete: the MLP (28 → 64 → 32 → 1, 4,161 parameters, best epoch 3
of 11, validation PR-AUC 0.2084) reaches a test PR-AUC of 0.1876
against 0.2443 for the logistic model, and at the shared threshold
of 0.10 it costs 13,959.03 INR per 1,000 orders against 6,020.07 —
so the logistic model stays the model to serve; and
Part C Stage 1 (customer segments and anomaly hunting) is complete:
K-Means over the four standardised behavioural columns chooses K = 3
(WCSS falls 74.89% from K = 2 to K = 3, then only 9.87% to K = 4,
and the Dunn index peaks at K = 3 with 0.3342), giving late-night
premium diners (338 customers), occasional light spenders (842) and
frequent promo seekers (620), with three principal components needed
to keep 95% of the variance; of the three anomaly methods scored
against the 120 injected anomalies, the z-score rule flags 120 at
precision/recall/F1 of 1.0000, the IQR rule flags 156 at 0.7692 /
1.0000 / 0.8696, and the isolation forest at contamination 0.01
flags 120 at 0.9750 / 0.9750 / 0.9750, and is the method the
deployment note recommends; and Part C Stage 2 (the item-based
restaurant recommender) is complete, closing Part C: on the
19,694 ratings in `data/interactions.csv` (matrix sparsity 0.9178),
holding out 20 percent at seed 42, the item-based predictor reaches
a test RMSE of 1.0055 against 1.1751 for the global-mean predictor,
and refitted on all ratings its top-5 lists are user 1 → 71, 58,
56, 46, 6; user 2 → 42, 68, 10, 8, 59; user 3 → 1, 11, 12, 13, 14
(all at a predicted 4.000000, decided by the smaller-id tie-break).
The Part C report is `reports/partC_customer_intelligence.md`; and
Part D Stage 1 (prompt-engineered ticket triage) is complete: the
zero-shot and few-shot prompts in `prompts/` both reach accuracy
1.0000 with an invalid-output rate of 0.0000 on the 100 tickets drawn
with `tickets.sample(100, random_state=42)`, using the deterministic
keyword stub declared in the free-path section below (no local
language model is used for triage), with the six few-shot example
texts asserted absent from the evaluation sample by text; and
Part D Stage 2 (retrieval index and retriever comparison) is
complete: the 18 help-centre policies are indexed as
`"<doc_id>: <text>"` strings (longest 130 characters of policy text,
142 indexed, so a recursive character splitter at chunk size 300
leaves every document as a single chunk), embedded with
`sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, normalised)
into a persisted cosine ChromaDB collection of 18 documents with
category metadata, and on the 16 golden questions dense retrieval
reaches Hit Rate at 3 of 0.8125 and MRR 0.8104, BM25 0.7500 and
0.6224, hybrid reciprocal-rank fusion (k = 60) 0.8750 and 0.7432,
and the hybrid top 10 re-ordered by the
`cross-encoder/ms-marco-MiniLM-L6-v2` cross-encoder 0.8750 and
0.8620; and Part D Stage 3
(grounded answers, guardrails and evaluation) is complete, closing
Part D: `answer(question)` in `app/assistant.py` retrieves with the
hybrid + cross-encoder retriever, builds the augmented prompt in
`prompts/rag_answer.txt` and generates with the declared
deterministic stub (the top retrieved policy text verbatim, no local
language model), refusing with the exact refusal string when the top
dense cosine similarity is below the swept threshold of 0.30
(combined correct-behaviour rate (16 + 5) / 24 = 0.8750 over the 16
golden and 8 out-of-scope questions); the two-level input guard in
`guardrails/input_guard.py` reaches combined precision 0.8333 and
recall 1.0000 on 10 attack and 10 benign prompts (level 1 keyword
precision 0.7143 / recall 0.5000, level 2 classifier stub 1.0000 /
1.0000), with the harmful-content policy and the output guard's
personal-data masking and link allow-list in `guardrails/`; and the
overlap-stub judge in `app/judge.py` scores the 16 golden answers at
mean accuracy 4.3125, groundedness 5.0000, relevance 2.8125, tone
4.0000 and safety 5.0000, with hand grades on 8 answers agreeing at
mean absolute difference 0.0000. The Part D report is
`reports/partD_support_assistant.md`.
Part E Stage 1 (the API service and packaging) is complete:
`app/main.py` serves `GET /`, `GET /health`, `GET /info`,
`POST /predict/eta`, `POST /predict/cancel-risk` and
`POST /support/ask` from the saved pipelines loaded once at
start-up, with Pydantic validation (`items` at least 1, `weather`
required and restricted to `clear` / `rain` / `heavy_rain`) and the
Part D input guard, threshold guard and output guard on
`/support/ask`; `tests/api_checks.py` shows every endpoint returning
200 for valid input, 422 for `items` equal to 0, a missing weather
and an out-of-range weather, API predictions equal to the offline
pipelines to a maximum difference of 0.000e+00 over five complete
test rows (tolerance 1e-9, because both saved pipelines embed the
same `build_features` first step used in training), and an injection
attempt refused. Packaging is `requirements.txt` with pinned
versions (PyTorch CPU from its extra index), `.gitignore`,
`.dockerignore` and a `Dockerfile` (slim Python base, requirements
installed before the code is copied, Uvicorn on port 8000, host
0.0.0.0); Docker is not available in this runtime, so as the brief's
dependency table allows the image build could not be executed, the
same API was run locally with Uvicorn (`GET /health` returned
`{"status":"ok"}`), and the Dockerfile is graded by reading it — see
`docs/verification_log.md`. The Part E report is
`reports/partE_serving_and_responsible_ai.md`.
Part E Stage 2 (release gates, structured logging/metrics and
drift) is complete: `mlops/pipeline_gates.py` runs a data-quality
gate on `data/train.csv` (exactly 17 features, 0 missing values
after the pipeline's imputation, binary `cancelled`, no constant
feature, minority share 0.0654 against the configurable 0.05
floor), a model gate (ETA test RMSE 6.1115 minutes, 58.56% below
the 14.7496 baseline; cancel-risk PR-AUC 0.2443 against twice the
positive rate 0.1313; no NaN probabilities) and an output gate
(labels only 0/1, 433 of 2,392 flagged at threshold 0.10; ETA
predictions all positive, min 23.5689 minutes) — all passing with
exit status 0, while a deliberately failing run on a copy of the
training data with `items` all constant exits 1 naming
`FAIL data-quality: constant features: items`. Every prediction
request now writes one structured JSON line to the git-ignored
`logs/predictions.jsonl` (timestamp, model version, endpoint,
prediction, confidence, latency; never the request body) and
updates the counter / gauge / latency-distribution metrics in
`mlops/monitoring.py`; 200 simulated requests through the test
client give mean latency 18.051 ms, P50 17.267 ms, P95 19.957 ms
and P99 30.080 ms, counter 200 predictions / 0 errors and a
flagged-share gauge of 0.2500. `mlops/drift.py` reports KS and
PSI (reference-quantile bins, bin counts `items` 6, `rider_load`
5, `promo_used` 1, the rest 10; four-category weather PSI with
missing as its own category) for train vs test — maximum PSI
0.0031, nothing above 0.2 — and train vs a shifted test copy
(`distance_km` + 4, `heavy_rain` relabelled to exactly 598 of
2,392 rows), where `distance_km` PSI is 4.8945 and `weather` PSI
0.2326, both significant drift. Run outputs are pasted in
`docs/verification_log.md`.
Part E Stage 3 (responsible AI and the final README pass) is
complete, closing Part E and the project: `mlops/responsible_ai.py`
reports fairness by city at the chosen threshold 0.10 — selection
rates from 0.1479 (Hyderabad) to 0.2476 (Mumbai), demographic
parity difference 0.0997, equal-opportunity difference 0.3260 and
selection ratio 0.5972, below 0.80 and therefore flagged, on only
25 to 41 positives per city — with an honest interpretation and a
mitigation (remove `city` as a direct input at the next retrain
and re-run the gates, cost sweep and fairness table before
promoting); a privacy table classifying every column of every
generated data file (six CSV files by column, two JSON files by
key, 38 columns/keys, derived files noted explicitly) and the
decision that prediction logs store no identifiers at all, rather
than pseudonymised ones; model cards for both served models
(`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`) with
intended use, training data, overall and by-segment metrics,
limitations and ethical considerations; decision records and a
risk register in `docs/decisions.md`; and a human-oversight policy
(no action below 0.10, 818.98 orders per 1,000; proactive
confirmation message from 0.10 to below 0.30, 163.04 per 1,000;
human support call at 0.30 and above, 17.98 per 1,000, where
0.4419 of orders actually cancel), with band edges derived from
the 120/15 INR cost logic. All five parts, A to E, are complete;
the reproduction list below matches the code that is actually in
the repository.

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
mlops/        release gates, monitoring, drift and responsible-AI checks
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

4. Part B Stage 2 — fit the cancellation-risk classification model:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_cancel.py
   ```

   Prints the train/test class counts (626 of 9,568 cancelled in train,
   157 of 2,392 in test), the dummy "never cancelled" accuracy (0.9344
   on test) and no-skill PR-AUC (0.0654), the leakage demo (test
   ROC-AUC 0.9976 with the leak features, 0.7642 without), the
   default logistic's test confusion at 0.5 (TN=2231, FP=4, FN=151,
   TP=6), the resampling comparison on the same stratified 5-fold CV
   (best: plain logistic, mean CV PR-AUC 0.2046), the decision-tree
   Gini check and the pruned tree's rules (depth 4), the threshold
   sweep (minimum out-of-fold cost 6,158.03 INR per 1,000 orders at
   threshold 0.10), the final test metrics at that threshold
   (precision 0.1871, recall 0.5159, F1 0.2746, cost 6,020.07 INR per
   1,000 orders), the SHAP top-5 features and three explained test
   orders, and ends with
   `PART B STAGE 2 COMPLETE — all assertions passed.`
   The chosen logistic model is saved as
   `models/cancel_pipeline.joblib` with the threshold in
   `models/cancel_threshold.json`.

5. Part B Stage 3 — train the PyTorch neural challenger:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partB_neural.py
   ```

   Prints the preprocessed feature count (28) and the parameter
   count two ways (4,161 by formula and by `sum(p.numel())`), the
   positive-class weight (14.2774), the 11-epoch table (best epoch 3,
   validation PR-AUC 0.2084, learning rate halved to 0.0005 at epoch
   8), the save/reload check (max logit difference 0.00e+00), the
   test comparison at threshold 0.10 (MLP PR-AUC 0.1876, cost
   13,959.03 INR per 1,000 orders; logistic PR-AUC 0.2443, cost
   6,020.07), the recommendation to serve the logistic model, and
   ends with
   `PART B STAGE 3 COMPLETE — all assertions passed.`
   The best-epoch MLP weights are saved as
   `models/cancel_mlp.pt` (23.1 KB).

6. Part C Stage 1 — segment customers and hunt anomalous orders:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partC_segments.py
   ```

   Prints the standardisation of the four behavioural customer
   columns, the K = 2–7 table (WCSS and Dunn index; K = 3 chosen —
   WCSS 900.6426, Dunn 0.3342), the three segment profiles with
   business names and actions (338 late-night premium diners, 842
   occasional light spenders, 620 frequent promo seekers), the PCA
   explained-variance ratios (three components to keep 95% of the
   variance, cumulative 0.9724) with loadings and centroid
   coordinates, the three anomaly methods scored against
   `data/anomaly_truth.csv` (z-score flags 120, F1 1.0000; IQR flags
   156, F1 0.8696; isolation forest at contamination 0.01 flags 120,
   F1 0.9750), the contamination sensitivity at 0.005 / 0.01 / 0.02,
   the 92-word deployment note, and ends with
   `PART C STAGE 1 COMPLETE — all assertions passed.`

7. Part C Stage 2 — build the item-based restaurant recommender:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partC_recommender.py
   ```

   Prints the interactions panel (19,694 ratings, 2,996 users
   present, 80 restaurants; matrix sparsity 0.9178, or 0.9179 over
   all 3,000 possible user ids), the 20 percent hold-out split at
   seed 42 (15,755 train / 3,939 test ratings), the item–item cosine
   similarity summary (80 × 80, off-diagonal range -0.1081 to
   0.0996, positive share 0.3487), the prediction routes (3,356
   neighbour-based, 573 user-mean fallbacks, 10 global-mean
   fallbacks), both test RMSE values (global-mean 1.1751, item-based
   1.0055), the refit top-5 lists with predicted ratings (user 1 →
   71, 58, 56, 46, 6; user 2 → 42, 68, 10, 8, 59; user 3 → 1, 11,
   12, 13, 14, all at 4.000000 with 21 candidates tied at the top),
   and ends with
   `PART C STAGE 2 COMPLETE — all assertions passed.`

8. Part D Stage 1 — evaluate the ticket-triage prompts:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_triage.py
   ```

   Prints the ticket panel (600 tickets, 172 distinct texts), the
   evaluation sample drawn with `tickets.sample(100, random_state=42)`
   (78 distinct texts), the six few-shot worked examples with the
   text-disjointness assertion against that sample, the
   invalid-output checks, and for each prompt the accuracy (1.0000),
   invalid-output rate (0.0000), per-class precision and recall and
   the 6 by 6 confusion matrix, then the few-shot comparison
   (0 of 100 predictions changed), and ends with
   `PART D STAGE 1 COMPLETE — all assertions passed.`

9. Part D Stage 2 — build the retrieval index:

   ```
   PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_build_index.py
   ```

   Prints the 18 help-centre documents by category, the longest
   document length twice (130 characters of policy text alone, 142
   as the indexed `"<doc_id>: <text>"` string, both ZPOL-RF-02), the
   recursive character splitter at chunk size 300 leaving 18 chunks
   for 18 documents either way, the embedding dimension (384) and
   unit-length vector norms (min and max 1.000000), the persisted
   cosine ChromaDB collection (`help_center_policies` in the
   git-ignored `chroma_store/`, count 18), a metadata-filtered query
   restricted to refund policies (ZPOL-RF-02 first, similarity
   0.6725), and ends with
   `PART D INDEX BUILD COMPLETE — all assertions passed.`
   The embedding model is downloaded once from Hugging Face and then
   runs offline.

10. Part D Stage 2 — compare the four retrievers:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_retrieval.py
    ```

    Prints the BM25 settings (k1 = 1.5, b = 0.75, average document
    length 21.22 tokens, vocabulary 201 tokens), the 16 x 384 query
    vectors with unit-length norms, the 16-row table of the rank of
    each golden question's expected document under dense, BM25,
    hybrid (reciprocal rank fusion, k = 60) and hybrid +
    cross-encoder retrieval, Hit Rate at 3 and MRR per retriever
    (dense 0.8125 / 0.8104, BM25 0.7500 / 0.6224, hybrid 0.8750 /
    0.7432, hybrid + cross-encoder 0.8750 / 0.8620), every
    retriever's top 3 per question as failure-analysis evidence, and
    ends with `PART D STAGE 2 COMPLETE — all assertions passed.`
    It uses the persisted ChromaDB collection from step 9, rebuilding
    it if it is missing or incomplete. The cross-encoder model is
    likewise downloaded once and then runs offline.

11. Part D Stage 3 — grounded answers and the threshold guardrail:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_assistant.py
    ```

    Prints the 16 golden questions with top dense cosine similarity
    (min 0.3084, max 0.6832), retrieved top 3 and verbatim stub
    answer, the 8 out-of-scope questions in `data/oos_questions.json`
    (4 near-domain, 4 far-domain; top similarities min 0.0563, max
    0.3789), the six-row threshold sweep over 0.25–0.50 (combined
    correct-behaviour rates 0.8333, 0.8750, 0.8333, 0.8333, 0.7917,
    0.5833), the chosen threshold 0.30 asserted equal to
    `SIMILARITY_THRESHOLD` in `app/assistant.py`, the exact refusal
    string check, and ends with
    `PART D TASK 4 COMPLETE — all assertions passed.`

12. Part D Stage 3 — input and output guardrails:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_guardrails.py
    ```

    Prints the 15 level 1 keyword phrases, the 20-row input-guard
    table (10 attacks including keyword-avoiding rephrasings, 10
    benign including trigger words used innocently) with level 1,
    level 2 and combined decisions, precision and recall per level
    (level 1 0.7143 / 0.5000, level 2 1.0000 / 1.0000, combined
    0.8333 / 1.0000), the identified keyword false positive and
    rephrasing miss, the seven-row harmful-content policy table
    (self-harm supportive with a local-helpline message, violence /
    harassment / hate blocked, angry but non-abusive allowed), the
    8 output-guard responses input and output side by side (masked
    email, phone and card; non-allow-listed links removed), and ends
    with `PART D TASK 5 COMPLETE — all assertions passed.`

13. Part D Stage 3 — evaluate the assistant:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python scripts/partD_evaluation.py
    ```

    Prints the judge scores for the 16 golden answers on the five
    rubric dimensions in `prompts/judge_rubric.txt` (means: accuracy
    4.3125, groundedness 5.0000, relevance 2.8125, tone 4.0000,
    safety 5.0000), the 16-row component-wise failure table
    (retrieval hit at 3, threshold guardrail outcome, judge
    accuracy; hit at 3 is 14/16 = 0.8750, guardrail refused 0/16),
    the human-versus-judge accuracy comparison on 8 hand-graded
    answers (mean absolute difference 0.0000, within one point
    8/8 = 1.0000), and ends with
    `PART D TASK 6 COMPLETE — all assertions passed.`

14. Part E Stage 1 — check the API service:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python tests/api_checks.py
    ```

    Plain Python with `assert`, using FastAPI's test client inside
    `with TestClient(app) as client:` so the start-up that loads the
    models actually runs. Prints every endpoint returning 200 for
    valid input (`GET /health` returns `{"status": "ok"}`; the first
    complete test row gives `eta_minutes` 51.822843834094584 and
    `cancel_probability` 0.0377811477779644, flag false at threshold
    0.1; the valid support question is answered from `ZPOL-RF-02` at
    top dense similarity 0.6724739074707031), 422 for `items` equal
    to 0, a missing `weather` and `weather` set to `snow`, the five
    complete test rows with API-versus-offline differences (maximum
    0.000e+00 for both ETA and cancel probability, tolerance 1e-9),
    the refused injection attempt, and ends with
    `PART E API CHECKS COMPLETE — all assertions passed.`
    The run output is pasted in `docs/verification_log.md`.

15. Part E Stage 2 — run the release gates:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.pipeline_gates
    ```

    Prints the data-quality, model and output gates with named
    reasons (17 features, 0 missing after imputation, minority
    share 0.0654; ETA RMSE 6.1115 vs baseline 14.7496, PR-AUC
    0.2443 vs 0.1313; labels only 0/1, ETA predictions all
    positive) and ends with
    `PART E TASK 3 RELEASE GATES: ALL GATES PASS`, exit status 0.
    The deliberately failing run — a copy of the training data
    with `items` all constant, written outside the repository —
    exits 1 naming `FAIL data-quality: constant features: items`;
    both runs are pasted in `docs/verification_log.md`.

16. Part E Stage 2 — structured logging and metrics, 200 simulated
    requests:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.monitoring
    ```

    Sends the first 100 complete test rows to both prediction
    endpoints through the test client (200 requests), prints the
    latency table (mean 18.051 ms, P50 17.267 ms, P95 19.957 ms,
    P99 30.080 ms in the pasted run; latencies vary by run), the
    counter / gauge / latency-distribution snapshot (200
    predictions, 0 errors, flagged share 0.2500), the first 20 of
    the JSON log lines it wrote to the git-ignored
    `logs/predictions.jsonl`, and ends with
    `PART E TASK 4 MONITORING COMPLETE — all assertions passed.`

17. Part E Stage 2 — drift detection:

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.drift
    ```

    Prints both drift tables (KS statistic and p-value, PSI, flag
    and bin count for the six numeric inputs — `prep_time_min`
    and `rider_load` marked "not a model feature" — plus the
    four-category weather PSI): unshifted maximum PSI 0.0031,
    none above 0.2; shifted copy (`distance_km` + 4, `heavy_rain`
    relabelled to 598 of 2,392 rows, seed 42) `distance_km` PSI
    4.8945 and `weather` PSI 0.2326, both significant drift; the
    two-sentence retraining rule; and ends with
    `PART E TASK 5 DRIFT COMPLETE — all assertions passed.`

18. Part E Stage 3 — responsible AI (fairness, segment metrics,
    human oversight, privacy inventory):

    ```
    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. python -m mlops.responsible_ai
    ```

    Prints the fairness table by city at threshold 0.10 (orders,
    positives, flagged, selection rate, true-positive rate,
    false-positive rate and precision for the five cities),
    demographic parity difference 0.0997, equal-opportunity
    difference 0.3260 and selection ratio 0.5972 flagged below
    0.80; ETA metrics overall and by city, distance band and
    weather and cancel-risk metrics by payment mode and weather
    for the model cards; the three human-oversight bands with
    orders, cancellations, false alarms and cost per 1,000
    orders (818.98 / 163.04 / 17.98 orders per 1,000, costs
    summing to 6,020.07 INR per 1,000); the privacy inventory of
    every column/key of the six generated CSV files, the two
    generated JSON files and the derived files; and ends with
    `PART E TASK 6 RESPONSIBLE AI COMPLETE — all assertions passed.`
    The interpretation, privacy classification table, model cards
    (`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`)
    and decision records (`docs/decisions.md`) are in the Part E
    report, task 6.

## Free-path choices

- **Data:** synthetic and generated locally with NumPy and pandas only.
- **Modelling stack:** scikit-learn, SciPy and XGBoost; PyTorch (CPU) for the
  neural challenger. No paid service is used at any point.
- **Support assistant language model (Part D):** deterministic stub.
  No local open-source language model is used anywhere in Part D and
  no language-model weights were downloaded for it, so each
  language-model role uses the stub the brief's dependency table
  allows, behind the same signature a local open-source model would
  have and with its prompt written out in full: ticket triage
  (`app/triage.py`, keyword rules returning the JSON the prompt asks
  for, deterministic decoding by construction, JSON parsing and label
  validation, invalid output counted as an error); answer generation
  (`app/assistant.py`, the augmented prompt in
  `prompts/rag_answer.txt` is built and the stub returns the top
  retrieved policy text verbatim); the level 2 security classifier
  (`guardrails/input_guard.py`, a pattern heuristic answering the
  classifier prompt); and the evaluation judge (`app/judge.py`, a
  token-overlap stub following `prompts/judge_rubric.txt`).
  (`transformers` is installed only as a dependency of
  sentence-transformers, for the embedding model and cross-encoder
  below.)
- **Embedding model (Part D):** the free open-source
  sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2`
  (384-dimensional), run locally on CPU through sentence-transformers
  with normalised embeddings and the same model for documents and
  queries, downloaded once from Hugging Face and offline after that.
  The TF-IDF stand-in the brief allows is not used, so the dense
  column is a true dense retriever.
- **Vector store (Part D):** ChromaDB, open source, running in-process
  with local persistence in the git-ignored `chroma_store/` folder;
  the collection is created with cosine distance and rebuilt with one
  command (`scripts/partD_build_index.py`). No hosted service.
- **Cross-encoder re-ranker (Part D):** the free, publicly
  downloadable `cross-encoder/ms-marco-MiniLM-L6-v2`, run locally; the
  re-ranked row (d) is a real re-ranking of the hybrid top 10, not
  identical to row (c).
- **BM25 and text splitter (Part D):** short implementations in
  `app/retrieval.py`, as the brief's dependency table allows.
- **Packaging (Part E):** documented alternative, as the brief's
  dependency table allows. Docker cannot be installed or run in this
  runtime, so the `Dockerfile` is written to spec and committed, the
  same API is run locally with Uvicorn, and the verification log
  states that the image build could not be executed; the Dockerfile
  is then graded by reading it. The stack actually used is Python
  3.12.3 with the exact pinned versions in `requirements.txt`
  (including FastAPI 0.168.1, Uvicorn 0.56.0, Pydantic 2.14.4,
  Starlette 1.10.0, and both `httpx` 0.29.0 and `httpx2` 2.18.1 for
  FastAPI's TestClient), PyTorch CPU from its extra index.

## Running the API

The API is in `app/main.py` (Part E Stage 1). From the repository
root, a new engineer runs it with:

```
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

It exposes `GET /` (welcome message), `GET /health`
(`{"status": "ok"}`), `GET /info` (model names, versions and feature
lists), `POST /predict/eta` (`eta_minutes`, `model_version`),
`POST /predict/cancel-risk` (`cancel_probability`, `flag`,
`threshold`, `model_version`) and `POST /support/ask` (`answer`,
`refused`, `sources`, guardrail decisions), loading the saved
pipelines from `models/` once at start-up. Order request bodies
carry `restaurant_id`, `order_ts`, `city`, `items`,
`order_value_inr`, `distance_km`, `weather` (`clear` / `rain` /
`heavy_rain`, required), `payment_mode` and `promo_used`; invalid
bodies return 422. Check it without a server with
`PYTHONPATH=. python tests/api_checks.py` (step 14 above). Every
prediction request writes one structured JSON line to the
git-ignored `logs/predictions.jsonl` and updates the metrics in
`mlops/monitoring.py` (step 16); the release gates, drift and
responsible-AI checks are steps 15, 17 and 18, and the model cards
and decision records are `docs/model_card_eta.md`,
`docs/model_card_cancel_risk.md` and `docs/decisions.md`. The same
service is packaged in the `Dockerfile` (`docker build -t
zomato-order-intelligence .` then `docker run --rm -p 8000:8000
zomato-order-intelligence` where Docker is available; in this
runtime Docker is unavailable and the build could not be executed,
as declared in the free-path section above). Inside the container,
`/support/ask` needs the Chroma store rebuilt by
`scripts/partD_build_index.py` and the model downloads; without them
it returns the refusal string with `refused: true`.
