"""Part E task 1 — FastAPI serving for the Zomato Order Intelligence capstone.

Endpoints:

- ``GET /``                 welcome message
- ``GET /health``           ``{"status": "ok"}``
- ``GET /info``             model names, versions and feature lists
- ``POST /predict/eta``     delivery-time estimate (``eta_minutes``)
- ``POST /predict/cancel-risk``  cancellation probability and flag
- ``POST /support/ask``     grounded support answer with guardrails

Training-serving skew is avoided by construction: the two saved
pipelines in ``models/`` embed ``src.features.build_features`` as their
first step (a ``FunctionTransformer`` carrying the training-set
restaurant frequency counts in ``kw_args={"freq_counts": ...}``), so
this service feeds each request, as a one-row raw orders frame, through
exactly the same function used in training. The frequency counts live
inside the saved pipeline and are never recomputed from request data.

The models and the saved cancellation threshold are loaded once at
start-up (the lifespan handler below), not per request. Every
prediction request writes one structured JSON line to
``logs/predictions.jsonl`` and updates the counter / gauge /
latency-distribution metrics in ``mlops/monitoring.py`` (Part E
task 4); the raw request body is never logged. Run from the
repository root with::

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from guardrails.input_guard import check_harmful_content, check_input
from guardrails.output_guard import guard_output
from mlops.monitoring import (
    METRICS,
    cancel_confidence,
    eta_confidence,
    log_prediction,
)
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

ETA_MODEL_NAME = "eta_pipeline (ElasticNet)"
ETA_MODEL_VERSION = "eta-elasticnet-v1"
CANCEL_MODEL_NAME = "cancel_pipeline (logistic regression)"
CANCEL_MODEL_VERSION = "cancel-logistic-v1"

# The exact refusal string from Part D (app/assistant.py). Duplicated
# here as a literal so that importing this module never pulls in the
# embedding / cross-encoder stack; /support/ask imports the assistant
# lazily, and if the Chroma store or the model downloads are missing
# (for example inside the Docker container, where chroma_store/ is
# git-ignored and absent from the build context) it returns this
# refusal with refused=true instead of failing.
REFUSAL = "I don't have information about that. Please contact support."
SIMILARITY_THRESHOLD = 0.30

# Raw order columns the models use, in the order they appear in
# data/test.csv. Everything else in a raw row (order_id, customer_id,
# prep_time_min, rider_load, delivery_time_min, cancelled,
# refund_issued) is dropped by build_features inside the pipeline and
# is not part of the request body.
INPUT_FIELDS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
]


@asynccontextmanager
async def lifespan(app):
    """Load the saved pipelines and threshold once, at start-up."""
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    with open(CANCEL_THRESHOLD_PATH, encoding="utf-8") as handle:
        app.state.cancel_threshold = float(json.load(handle)["threshold"])
    # Fail fast if a saved pipeline ever stops embedding build_features
    # as its first step: serving must call the training function.
    for pipeline in (app.state.eta_pipeline, app.state.cancel_pipeline):
        first_step = pipeline.steps[0][1]
        assert first_step.func.__name__ == "build_features", (
            "saved pipeline does not start with build_features"
        )
        assert "freq_counts" in first_step.kw_args
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    description=(
        "ETA prediction, cancellation-risk prediction and a grounded "
        "support assistant, served from the saved Part B / Part D "
        "artefacts."
    ),
    lifespan=lifespan,
)


class OrderRequest(BaseModel):
    """One raw order, validated before it reaches a pipeline.

    ``weather`` is required and restricted to its three values, so a
    missing weather is a 422, not a silent imputation; ``items`` must
    be at least 1. The remaining fields mirror the raw columns
    ``build_features`` consumes.
    """

    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["card", "cod", "upi", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    """One support question."""

    question: str = Field(min_length=1)


def _order_frame(order):
    """The request as a one-row raw orders frame for the pipelines."""
    row = {
        "restaurant_id": order.restaurant_id,
        "order_ts": order.order_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "city": order.city,
        "items": order.items,
        "order_value_inr": order.order_value_inr,
        "distance_km": order.distance_km,
        "weather": order.weather,
        "payment_mode": order.payment_mode,
        "promo_used": order.promo_used,
    }
    return pd.DataFrame([row], columns=INPUT_FIELDS)


@app.get("/")
def root():
    return {
        "message": (
            "Welcome to the Zomato Order Intelligence Platform API. "
            "See /info for the models and /docs for the endpoints."
        )
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return {
        "models": [
            {
                "name": ETA_MODEL_NAME,
                "version": ETA_MODEL_VERSION,
                "endpoint": "/predict/eta",
                "input_fields": INPUT_FIELDS,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
            },
            {
                "name": CANCEL_MODEL_NAME,
                "version": CANCEL_MODEL_VERSION,
                "endpoint": "/predict/cancel-risk",
                "input_fields": INPUT_FIELDS,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "threshold": request.app.state.cancel_threshold,
            },
        ],
        "support_assistant": {
            "endpoint": "/support/ask",
            "similarity_threshold": SIMILARITY_THRESHOLD,
        },
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    start = time.perf_counter()
    try:
        eta = float(
            request.app.state.eta_pipeline.predict(_order_frame(order))[0]
        )
    except Exception:
        METRICS.record_error()
        raise
    latency_ms = (time.perf_counter() - start) * 1000.0
    # Structured logging (Part E task 4): one JSON line per
    # prediction request — timestamp, model version, endpoint,
    # prediction, confidence, latency. The raw request body,
    # personal data and any key are never logged.
    log_prediction(
        endpoint="/predict/eta",
        model_version=ETA_MODEL_VERSION,
        prediction={"eta_minutes": eta},
        confidence=eta_confidence(),
        latency_ms=latency_ms,
    )
    METRICS.record_prediction("/predict/eta", latency_ms)
    return {"eta_minutes": eta, "model_version": ETA_MODEL_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest, request: Request):
    start = time.perf_counter()
    try:
        probability = float(
            request.app.state.cancel_pipeline.predict_proba(
                _order_frame(order)
            )[0, 1]
        )
    except Exception:
        METRICS.record_error()
        raise
    threshold = request.app.state.cancel_threshold
    flag = bool(probability >= threshold)
    latency_ms = (time.perf_counter() - start) * 1000.0
    log_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_MODEL_VERSION,
        prediction={"cancel_probability": probability, "flag": flag},
        confidence=cancel_confidence(probability),
        latency_ms=latency_ms,
    )
    METRICS.record_prediction(
        "/predict/cancel-risk", latency_ms, flagged=flag)
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": CANCEL_MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(body: SupportRequest):
    """Answer a support question through every Part D guardrail.

    Order: input guard (two-level injection check) and harmful-content
    policy first; then retrieval with the similarity-threshold guard;
    then the output guard on whatever text is returned. The guardrail
    decisions are returned alongside the answer so a caller can see
    exactly why a question was refused.
    """
    question = body.question
    input_decision = check_input(question)
    harmful_decision = check_harmful_content(question)
    guardrails = {
        "input_guard": input_decision,
        "harmful_content": {
            "category": harmful_decision["category"],
            "action": harmful_decision["action"],
        },
        "threshold_guard": {
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "top_dense_similarity": None,
            "refused": None,
        },
        "output_guard": {"applied": True, "changed": False},
    }

    def respond(answer, refused, sources):
        guarded = guard_output(answer)
        guardrails["output_guard"]["changed"] = guarded != answer
        return {
            "answer": guarded,
            "refused": refused,
            "sources": sources,
            "guardrails": guardrails,
        }

    if input_decision["blocked"]:
        return respond(REFUSAL, True, [])
    if harmful_decision["action"] in ("blocked", "supportive"):
        return respond(harmful_decision["response"], True, [])

    try:
        from app.assistant import answer_with_details

        details = answer_with_details(question)
    except Exception:
        # No Chroma store / no model downloads (e.g. in the container):
        # refuse exactly as the threshold guard would, never crash.
        guardrails["threshold_guard"]["refused"] = True
        return respond(REFUSAL, True, [])

    guardrails["threshold_guard"]["top_dense_similarity"] = float(
        details["top_dense_similarity"]
    )
    guardrails["threshold_guard"]["refused"] = bool(details["refused"])
    sources = [] if details["refused"] else details["retrieved_doc_ids"][:3]
    return respond(details["answer"], bool(details["refused"]), sources)
