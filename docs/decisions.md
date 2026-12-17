# Decision records and risk register

Each record states the context, the decision and its consequence.
Numbers quoted are printed by code in this repository; run outputs
are pasted in `docs/verification_log.md`.

## ADR-1 — Serve the plain logistic model, not the neural challenger

- **Context.** Part B Stage 2 compared cancellation models by mean
  cross-validated PR-AUC and by the operating cost (120 INR per
  missed cancellation, 15 INR per false alarm); plain logistic
  regression won (CV PR-AUC 0.2046). Part B Stage 3 then trained a
  PyTorch MLP challenger, which reached test PR-AUC 0.1876 and cost
  13,959.03 INR per 1,000 orders at threshold 0.10, against 0.2443
  and 6,020.07 INR for the logistic model.
- **Decision.** Serve the logistic model
  (`models/cancel_pipeline.joblib`, `cancel-logistic-v1`); keep the
  MLP weights and report as a recorded negative result, not as a
  serving candidate.
- **Consequence.** The served model is the cheapest and best
  ranking model measured, is small, deterministic and easy to
  explain; the team accepts that a more complex model might win on
  larger real data, so the comparison must be re-run, through the
  release gates, before any future model swap.

## ADR-2 — Cost-chosen threshold 0.10 with human oversight, never automatic blocking

- **Context.** Cancellation is rare (test positive rate 0.0656), so
  the default 0.5 threshold catches almost nothing, while the costs
  are asymmetric: 120 INR per missed cancellation against 15 INR
  per false alarm. The out-of-fold sweep on training data chose
  threshold 0.10 (near the break-even probability
  15 / (120 + 15) = 0.1111); on the test set it catches 81 of 157
  cancellations at precision 0.1871, so about four of five flags
  are false alarms. Fairness by city is flagged (selection ratio
  0.5972, below 0.80).
- **Decision.** Flag at 0.10, and map risk to help, not punishment:
  no action below 0.10 (818.98 orders per 1,000), a proactive
  confirmation message from 0.10 to below 0.30 (163.04 per 1,000),
  and a human support call at 0.30 and above (17.98 per 1,000,
  where the expected miss cost 0.30 x 120 = 36 INR is 2.4 times
  the false-alarm cost). A flag never cancels, blocks or reprices
  an order automatically.
- **Consequence.** Human time is concentrated on the small
  highest-risk band, where 0.4419 of orders actually cancel, while
  the large middle band gets a cheap message. The team accepts
  many false alarms as the price of catching half of cancellations,
  and must re-derive both edges if the 120/15 costs, the message
  cost or the call cost and effectiveness change.

## ADR-3 — Prediction logs store no identifiers at all

- **Context.** Part E task 4 requires one structured JSON line per
  prediction for monitoring (counter, gauge, latency distribution).
  The choice was whether to include pseudonymised identifiers
  (order or customer codes that can be linked back with a separate
  key) or no identifiers.
- **Decision.** Store no identifiers and no request body: only
  timestamp, model version, endpoint, prediction, confidence and
  latency. Pseudonymised identifiers would still be linkable across
  log lines and back to orders, creating key-management and breach
  risk, while none of the monitoring metrics needs to know who the
  order belonged to.
- **Consequence.** Monitoring can measure latency, flag share and
  drift but cannot trace an individual customer's predictions from
  the log; if a complaint needs tracing, it must use a separate
  access-controlled operational system with its own retention
  policy, not the monitoring log. Log access and retention still
  need control, because timestamps plus predictions could single
  out an order at very low volume.

## ADR-4 — Declared free-path stubs and the Docker alternative, stated honestly

- **Context.** The brief allows free-path choices: a local model or
  a declared stub for language-model roles, and, where Docker is
  unavailable, a Dockerfile graded by reading it with the same API
  run locally. Docker is not available in this runtime, and no
  local language model was used for Part D.
- **Decision.** Declare every stub (ticket triage, answer
  generation, level 2 guard classifier, evaluation judge) behind
  the signature a local model would have, with prompts written out
  in full; use the real free embedding model
  `sentence-transformers/all-MiniLM-L6-v2` and cross-encoder
  `cross-encoder/ms-marco-MiniLM-L6-v2` locally; commit the
  Dockerfile to spec, run the same API locally with Uvicorn, and
  state plainly that the image build could not be executed.
- **Consequence.** Results are reproducible offline with no API key
  and no fabricated build output, at the cost that stub behaviour
  (for example verbatim policy answers) is narrower than a real
  language model's and the container path is verified by reading,
  not by running. Swapping in a local model or building the image
  where Docker exists are drop-in follow-ups that must re-run the
  Part D evaluation and `tests/api_checks.py`.

## Risk register

| risk | cause | impact if it happens | mitigation in place | trigger to act |
|---|---|---|---|---|
| City fairness disparity widens (selection ratio already 0.5972) | city is a model input; small positive counts per city (25 to 41) | some cities get far more false-alarm messages/calls, or fewer caught cancellations | fairness table recomputed by `mlops/responsible_ai.py`; help-only interventions; proposed mitigation in the Part E report | selection ratio below 0.80 on a fresh window, or equal-opportunity difference growing |
| False alarms annoy customers | precision 0.1871 at threshold 0.10; 352 false positives in test | customers ignore or resent confirmation messages; support load | cheap message first, human call only at 0.30 and above (17.98 per 1,000); never block an order | complaint or opt-out rate rising, or message-band precision falling |
| Input drift degrades both models | weather, distance or ordering patterns change | ETA and cancel-risk quality fall silently | KS/PSI drift checks in `mlops/drift.py`; retraining rule in the Part E report; release gates before promotion | any model feature PSI above 0.2, or two features in the monitor band twice running |
| Missing distance or weather at serving time | upstream feed gaps (91 test orders lack distance; ETA RMSE there 14.2528) | very poor ETAs shown with normal confidence | API requires weather (422 if missing); segment metrics published in the model card | missing-value rate rising in drift checks or logs |
| Prediction logs re-identify a customer | timestamps plus predictions at low volume; future fields added carelessly | privacy breach, loss of trust | no identifiers or request body logged (ADR-3); log file git-ignored | any proposal to add fields to the log line |
| Synthetic-data performance does not transfer | models trained on generated data with a known process | real accuracy, calibration and fairness worse than reported | model cards state the limitation; gates and fairness must be re-run on real data before deployment | any move from this capstone to real orders |
| Support assistant answers beyond its corpus | retrieval matches a wrong policy; stub returns it verbatim | customer given wrong refund or account advice | similarity threshold 0.30 with exact refusal string; input/output guards; sources returned with every answer | refusal rate or judge scores moving in re-evaluation |
| Threshold or costs become stale | business costs change from 120/15 INR | too many or too few flags for the true costs | threshold and costs stored together in `models/cancel_threshold.json` with the sweep definition | any change to cancellation or intervention costs |
