"""FastAPI service: ETA, cancel-risk and support-assistant endpoints.

Both saved pipelines start with build_features (FunctionTransformer(build_features, kw_args={"freq_counts": ...})),
so the training-set restaurant counts live inside the pipeline and serving cannot drift from training.
Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")      # .env first, then the default below
os.environ.setdefault("PARTD_BACKEND", "real")           # serving never silently falls back to the offline stubs

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.support_service import ask_support
from mlops.monitoring import Monitor, PredictionLogger
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features, leakage_register

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TRACKED = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}
CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")
monitor, pred_logger = Monitor(), PredictionLogger()
state: dict = {}


# ------------------------------------------------------------------ request and response models
class OrderRequest(BaseModel):
    """One order at the moment the estimate or risk is needed. Unknown fields (for example names) are rejected."""
    model_config = ConfigDict(extra="forbid")
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=1_000_000)
    distance_km: float | None = Field(default=None, gt=0, le=200)
    rider_load: int | None = Field(default=None, ge=0, le=100)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict


def to_frame(req: OrderRequest) -> pd.DataFrame:
    """Raw request fields as one row; the pipeline's first step (build_features) does the rest."""
    row = req.model_dump()
    row["order_ts"] = req.order_ts.strftime("%Y-%m-%d %H:%M:%S")
    row["distance_km"] = np.nan if req.distance_km is None else req.distance_km
    row["rider_load"] = np.nan if req.rider_load is None else req.rider_load
    return pd.DataFrame([row])


def file_version(name: str, path: Path) -> str:
    return f"{name}-{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}"


def check_first_step(pipe, name: str) -> None:
    step = pipe.steps[0][1]
    assert getattr(step, "func", None) is build_features, f"{name}: first step is not build_features"
    assert isinstance(step.kw_args["freq_counts"], dict) and step.kw_args["freq_counts"], f"{name}: no freq_counts"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models once at start-up."""
    eta_path, cancel_path = MODELS / "eta_pipeline.joblib", MODELS / "cancel_pipeline.joblib"
    state["eta"], state["cancel"] = joblib.load(eta_path), joblib.load(cancel_path)
    for name in ("eta", "cancel"):
        check_first_step(state[name], name)
    state["eta_version"], state["cancel_version"] = file_version("eta", eta_path), file_version("cancel", cancel_path)
    state["threshold"] = float(json.loads((MODELS / "cancel_threshold.json").read_text())["threshold"])
    state["eta_typical_error"] = 5.6                       # fallback; replaced by the FINAL test RMSE of Part B
    log_path = ROOT / "experiments" / "experiment_log.csv"
    if log_path.exists():
        final = pd.read_csv(log_path)
        final = final[final["run_id"] == "FINAL"]
        if len(final):
            state["eta_typical_error"] = float(final["test_rmse"].iloc[0])
    yield
    state.clear()


app = FastAPI(title="Zomato Order Intelligence Platform", lifespan=lifespan)


@app.middleware("http")
async def observe(request: Request, call_next):
    """Time every prediction request, update the metrics and write one JSON log line (never the body)."""
    tracked = request.url.path in TRACKED
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        if tracked:
            latency = (time.perf_counter() - start) * 1000
            info = getattr(request.state, "log_info", {})
            monitor.record(request.url.path, status, latency, info.get("flagged"))
            pred_logger.log(request.url.path, status, info.get("model_version"), info.get("prediction"),
                            info.get("confidence"), latency)


# ------------------------------------------------------------------ endpoints
@app.get("/")
def home():
    return {"message": "Welcome to the Zomato Order Intelligence Platform"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    excluded = [c for c, decision, _ in leakage_register("eta") if decision.startswith("excluded")]
    return {
        "models": {"eta": {"name": "ETA regression pipeline", "version": state["eta_version"],
                           "estimator": type(state["eta"].steps[-1][1]).__name__},
                   "cancel_risk": {"name": "Cancellation-risk pipeline", "version": state["cancel_version"],
                                   "estimator": type(state["cancel"].steps[-1][1]).__name__,
                                   "threshold": state["threshold"]}},
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES,
                     "request_fields": list(OrderRequest.model_fields), "excluded_columns": excluded},
        "libraries": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }


@app.get("/metrics")
def metrics():
    return monitor.snapshot()


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderRequest, request: Request):
    eta = float(state["eta"].predict(to_frame(order))[0])
    if not np.isfinite(eta):
        raise HTTPException(status_code=500, detail="model returned a non-finite estimate")
    confidence = float(np.clip(1 - state["eta_typical_error"] / max(eta, 1e-9), 0.0, 1.0))   # relative-accuracy proxy
    request.state.log_info = {"model_version": state["eta_version"], "prediction": round(eta, 3), "confidence": confidence}
    return EtaResponse(eta_minutes=eta, model_version=state["eta_version"])


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(order: OrderRequest, request: Request):
    p = float(state["cancel"].predict_proba(to_frame(order))[0, 1])
    if not np.isfinite(p):
        raise HTTPException(status_code=500, detail="model returned a non-finite probability")
    flag = p >= state["threshold"]
    request.state.log_info = {"model_version": state["cancel_version"], "prediction": round(p, 5),
                              "confidence": p if flag else 1 - p, "flagged": flag}
    return CancelRiskResponse(cancel_probability=p, flag=flag, threshold=state["threshold"],
                              model_version=state["cancel_version"])


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(body: SupportRequest, request: Request):
    result = ask_support(body.question)
    request.state.log_info = {"model_version": "support-assistant", "prediction": "refused" if result["refused"] else "answered",
                              "confidence": result["guardrails"]["threshold"].get("top_similarity")
                              if result["guardrails"].get("threshold") else None}
    return SupportResponse(**result)