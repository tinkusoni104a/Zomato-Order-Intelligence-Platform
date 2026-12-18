import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from app.llm import LLMClient, LLMError
from mlops.logger import get_logger
from mlops.metrics import LatencyTracker

system_prompt="You are an assistant for the Zomato Order Intelligence Platform. Answer only questions about food delivery orders, delivery times, and cancellations. If a question is unrelated, say you cannot help with it."
logger = get_logger(__name__)
tracker = LatencyTracker()

START_TIME = time.time()

app = FastAPI(title="Zomato Order Intelligence Platform")
llm = LLMClient.from_env()

@app.middleware("http")
async def track_requests(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        path = request.url.path
        if path != "/metrics":                        # don't count the metrics endpoint itself
            tracker.record(path, latency_ms, status)
        logger.info("request completed", extra={
            "request_id": request_id,
            "method": request.method,
            "path": path,                             # path only: no query string, no body
            "status": status,
            "latency_ms": latency_ms,
        })


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Welcome to the Zomato Order Intelligence Platform"}

@app.get("/metrics")
def metrics():
    return tracker.summary()

@app.get("/health")
def health_details():
    return {
        "status": "ok",
        "service": app.title,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "llm_mode": llm.config.mode,
        "llm_model": llm.config.model,
    }


@app.post("/ask")
def ask(req: ChatRequest):
    try:
        return {"answer": llm.ask(req.question, system_prompt)}
    except LLMError as e:
        logger.error("llm failed: status=%s", e.status_code)
        if e.status_code in (429, 503):
            raise HTTPException(
                status_code=503,
                detail="The AI service is temporarily busy. Please retry shortly.",
            )
        raise HTTPException(status_code=502, detail="LLM call failed.")