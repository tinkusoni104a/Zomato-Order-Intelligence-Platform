"""Part E verification: runs the API checks and the release gates, simulates 200 requests for the latency table,
samples the prediction log, optionally builds and runs the Docker image, and writes docs/verification_log.md.

Run from the repository root:   PYTHONPATH=. python scripts/partE_serving_checks.py [--docker]
--docker also builds the image, starts the container and calls /health (needs Docker; the build can take several minutes).
"""
import argparse
import importlib.metadata as md
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")
os.environ.setdefault("PARTD_BACKEND", "auto")

import pandas as pd

ENV = {**os.environ, "PYTHONPATH": str(ROOT)}
FENCE = "```"


def run(cmd, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=ROOT, encoding="utf-8",
    errors="replace", timeout=timeout)
    return p.returncode, (p.stdout + ("\n[stderr]\n" + p.stderr if p.returncode and p.stderr else "")).strip()


def block(text: str) -> str:
    return f"{FENCE}text\n{text}\n{FENCE}\n"


parser = argparse.ArgumentParser()
parser.add_argument("--docker", action="store_true", help="build and run the Docker image as well")
args = parser.parse_args()
parts = []
results = {}

# ------------------------------------------------------------------ environment
libs = ["numpy", "pandas", "scikit-learn", "fastapi", "pydantic", "uvicorn", "httpx", "chromadb", "transformers", "sentence-transformers"]
versions = ", ".join(f"{p} {md.version(p)}" for p in libs)
parts.append(f"# Verification log (Part E)\n\nGenerated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC on {platform.system()} "
             f"with Python {platform.python_version()}.\n\nLibraries: {versions}.\n")

# ------------------------------------------------------------------ 1. API checks
code, out = run([sys.executable, "tests/api_checks.py"])
out = "\n".join(l for l in out.splitlines() if "warn" not in l.lower())
parts.append(f"## 1. API checks\n\nCommand: `PYTHONPATH=. python tests/api_checks.py`  |  exit status: **{code}**\n\n{block(out)}")
results["api_checks_exit"] = code

# ------------------------------------------------------------------ 2. Docker
parts.append("## 2. Packaging: Docker build and run\n")
docker = shutil.which("docker")
commands = ("docker build -t zomato-api .\n"
            "docker run -d --name zomato-api-check -p 8000:8000 zomato-api\n"
            "curl http://localhost:8000/health")
if docker and args.docker:
    log = []
    code_b, out_b = run([docker, "build", "-t", "zomato-api", "."], timeout=3600)
    log.append(f"$ docker build -t zomato-api .   (exit {code_b})\n" + "\n".join(out_b.splitlines()[-6:]))
    run([docker, "rm", "-f", "zomato-api-check"])
    code_r, out_r = run([docker, "run", "-d", "--name", "zomato-api-check", "-p", "8000:8000", "zomato-api"])
    log.append(f"$ docker run -d --name zomato-api-check -p 8000:8000 zomato-api   (exit {code_r})\n{out_r}")
    health = "no response"
    for _ in range(60):
        try:
            health = urllib.request.urlopen("http://localhost:8000/health", timeout=3).read().decode()
            break
        except Exception:  # noqa: BLE001
            time.sleep(2)
    log.append(f"$ curl http://localhost:8000/health\n{health}")
    log.append("$ docker ps\n" + run([docker, "ps", "--filter", "name=zomato-api-check"])[1])
    log.append("$ docker image ls zomato-api\n" + run([docker, "image", "ls", "zomato-api"])[1])
    run([docker, "rm", "-f", "zomato-api-check"])
    parts.append(block("\n\n".join(log)) + "Note: `/support/ask` inside the container needs the gitignored Chroma store and the downloaded models, "
                 "which are not in the build context; without them the endpoint returns the refusal string with `refused: true`, "
                 "which is acceptable here.\n")
    results["docker"] = "built and run" if code_b == 0 and "ok" in health else "failed"
else:
    why = "Docker is not installed in the environment that generated this log" if not docker else "the Docker step was not requested (run with --docker)"
    parts.append(f"**Statement: the Docker image was not built or run in this log because {why}.** The `Dockerfile` has not been "
                 "executed here, so no build or `/health` evidence is claimed. Commands to produce it:\n\n" + block(commands) + 
                 "Expected: the build installs `requirements.txt` before copying the code, the container starts Uvicorn on port 8000, "
                 "and `/health` returns `{\"status\":\"ok\"}`. Inside the container `/support/ask` needs the gitignored Chroma store "
                 "and the model downloads; without them it returns the refusal string with `refused: true`, which is acceptable.\n")
    results["docker"] = "not run"

# ------------------------------------------------------------------ 3. Release gates
c1, o1 = run([sys.executable, "mlops/pipeline_gates.py"])
c2, o2 = run([sys.executable, "mlops/pipeline_gates.py", "--constant", "distance_km"])
parts.append("## 3. Release gates\n\n**Passing run** (`PYTHONPATH=. python mlops/pipeline_gates.py`), exit status "
             f"**{c1}**:\n\n{block(o1)}\n**Deliberately failing run** (`PYTHONPATH=. python mlops/pipeline_gates.py --constant distance_km`, "
             f"one feature column made constant in a copy of the training data), exit status **{c2}**:\n\n{block(o2)}\n"
             "The 5 percent minority-share threshold is configurable (`--min-minority`) and may be relaxed for a naturally rare event "
             "because a fixed share would block a legitimate model for an event whose true base rate is lower, where the right response is to set the "
             "threshold at the event's base rate rather than force artificial resampling.\n")
results["gates_pass_exit"], results["gates_fail_exit"] = c1, c2

# ------------------------------------------------------------------ 4. Latency and logs
from fastapi.testclient import TestClient

import app.main as app_main
from mlops.monitoring import LOG_PATH, Monitor

test = pd.read_csv("data/test.csv").dropna(subset=["weather"])
COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "rider_load", "weather", "payment_mode", "promo_used"]


def payload(row) -> dict:
    d = {c: row[c] for c in COLS}
    for c in ("restaurant_id", "items", "promo_used"):
        d[c] = int(d[c])
    for c in ("distance_km", "rider_load"):
        d[c] = None if pd.isna(d[c]) else (int(d[c]) if c == "rider_load" else float(d[c]))
    d["order_value_inr"], d["order_ts"] = float(d["order_value_inr"]), str(d["order_ts"])
    return d


rows = test.sample(200, random_state=42).to_dict("records")
with TestClient(app_main.app) as client:
    for r in rows[:4]:  # warm-up, not counted
        client.post("/predict/eta", json=payload(r)); client.post("/predict/cancel-risk", json=payload(r))
    LOG_PATH.write_text("")
    app_main.monitor = Monitor()
    statuses = []
    for i, r in enumerate(rows):  # 200 simulated requests, alternating endpoints
        statuses.append(client.post("/predict/eta" if i % 2 == 0 else "/predict/cancel-risk", json=payload(r)).status_code)
    snap = client.get("/metrics").json()
assert statuses.count(200) == 200, "some simulated requests failed"
lat, lines = snap["latency"], LOG_PATH.read_text().splitlines()
records = [json.loads(l) for l in lines]
allowed = {"ts", "endpoint", "model_version", "status", "prediction", "confidence", "latency_ms"}
assert len(records) == 200 and all(set(r) == allowed for r in records), "unexpected fields in the prediction log"
text = "\n".join(lines)
assert "@" not in text and not any(k in text for k in ("order_value", "city", "payment", "customer", "restaurant_id")), "log leaks request data"
sample = [lines[i * 10 + (i % 2)] for i in range(20)]  # alternates /predict/eta and /predict/cancel-risk
parts.append("## 4. Structured logging and metrics\n\n200 simulated requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`, random test orders, "
             f"seed 42) through `TestClient`. Counter: {snap['counter']['total_predictions']} predictions, {snap['counter']['total_errors']} errors. "
             f"Gauge: share of the last {snap['gauge']['window_size']} cancel-risk predictions flagged = {snap['gauge']['share_flagged_last_100_cancel_risk']}.\n\n"
             "| Statistic | Latency (ms) |\n|---|---|\n" + 
             "".join(f"| {k} | {lat[v]} |\n" for k, v in [("Mean", "mean_ms"), ("P50", "p50_ms"), ("P95", "p95_ms"), ("P99", "p99_ms")]) + 
             "\nThe P99 matters more than the average because the average hides the slow tail: one request in a hundred is at least as slow as the P99, "
             "and those are the customers who wait on the checkout screen or time out, so it is the tail that decides whether the latency promise holds.\n\n"
             f"Fields in every line: `{', '.join(sorted(allowed))}`; no request body, identifier, personal data or key is written. "
             f"20 sample lines (spread across the {len(lines)} lines, alternating endpoints):\n\n{block(chr(10).join(sample))}")
results["latency"] = lat

Path("docs").mkdir(exist_ok=True)
Path("docs/verification_log.md").write_text("\n".join(parts), encoding="utf-8")
Path("docs/verification_results.json").write_text(json.dumps({**results, "counter": snap["counter"], "gauge": snap["gauge"]}, indent=1))
print(f"API checks exit {code} | gates pass exit {c1}, fail exit {c2} | docker: {results['docker']}")
print(f"Latency over 200 requests: P50 {lat['p50_ms']} ms, P95 {lat['p95_ms']} ms, P99 {lat['p99_ms']} ms")
print("Wrote docs/verification_log.md")
