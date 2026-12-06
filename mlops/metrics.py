import threading
from collections import defaultdict, deque

import numpy as np


class LatencyTracker:
    """Keeps recent request latencies and reports P50, P95, P99."""

    def __init__(self, max_samples: int = 10_000):
        self._all = deque(maxlen=max_samples)
        self._by_path = defaultdict(lambda: deque(maxlen=max_samples))
        self._lock = threading.Lock()
        self.total_requests = 0
        self.error_requests = 0

    def record(self, path: str, latency_ms: float, status: int) -> None:
        with self._lock:
            self._all.append(latency_ms)
            self._by_path[path].append(latency_ms)
            self.total_requests += 1
            if status >= 500:
                self.error_requests += 1

    @staticmethod
    def _percentiles(samples) -> dict:
        if not samples:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
        p50, p95, p99 = np.percentile(list(samples), [50, 95, 99])
        return {
            "count": len(samples),
            "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2),
            "p99_ms": round(float(p99), 2),
        }

    def summary(self) -> dict:
        with self._lock:
            return {
                "total_requests": self.total_requests,
                "error_requests": self.error_requests,
                "overall": self._percentiles(self._all),
                "by_path": {p: self._percentiles(s) for p, s in self._by_path.items()},
            }