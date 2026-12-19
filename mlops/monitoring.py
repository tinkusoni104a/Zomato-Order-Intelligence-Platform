"""Monitoring for the prediction service: counter, gauge, latency distribution and the JSON prediction log.

* Counter  : total predictions and total errors (status >= 400), also per endpoint.
* Gauge    : share of the last 100 cancel-risk predictions that were flagged.
* Latency  : distribution of request latencies in milliseconds with P50, P95 and P99.
* Log      : one JSON line per prediction request in logs/predictions.jsonl. A line holds a timestamp, the model
             version, the endpoint, the prediction, a confidence value, the status and the latency, and never the request
             body, an identifier, personal data or a key (this module never sees the body).
"""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
GAUGE_WINDOW = 100


class Monitor:
    def __init__(self, window: int = GAUGE_WINDOW, max_latencies: int = 10_000):
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.by_endpoint: dict[str, int] = {}
        self._recent_flags: deque = deque(maxlen=window)
        self._latencies: deque = deque(maxlen=max_latencies)

    def record(self, endpoint: str, status: int, latency_ms: float, flagged: bool | None = None) -> None:
        with self._lock:
            if status >= 400:
                self.total_errors += 1
                return
            self.total_predictions += 1
            self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
            self._latencies.append(float(latency_ms))
            if flagged is not None:
                self._recent_flags.append(bool(flagged))

    def latency_summary(self) -> dict:
        with self._lock:
            values = list(self._latencies)
        if not values:
            return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        return {"count": len(values), "mean_ms": round(float(np.mean(values)), 3), "p50_ms": round(float(p50), 3),
                "p95_ms": round(float(p95), 3), "p99_ms": round(float(p99), 3)}

    def snapshot(self) -> dict:
        with self._lock:
            flags = list(self._recent_flags)
            counter = {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                       "by_endpoint": dict(self.by_endpoint)}
        gauge = {"share_flagged_last_100_cancel_risk": round(sum(flags) / len(flags), 4) if flags else None,
                 "window_size": len(flags)}
        return {"counter": counter, "gauge": gauge, "latency": self.latency_summary()}


class PredictionLogger:
    """Appends one JSON line per prediction request. Only whitelisted fields are ever written."""

    FIELDS = ("ts", "endpoint", "model_version", "status", "prediction", "confidence", "latency_ms")

    def __init__(self, path: Path = LOG_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, endpoint: str, status: int, model_version, prediction, confidence, latency_ms: float) -> dict:
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "endpoint": endpoint,
                "model_version": model_version, "status": int(status), "prediction": prediction,
                "confidence": None if confidence is None else round(float(confidence), 4),
                "latency_ms": round(float(latency_ms), 3)}
        assert tuple(line) == self.FIELDS
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
        return line