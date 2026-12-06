import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_FILE = Path("logs/app.jsonl")
OUT_JSON = Path("reports/latency_summary.json")
OUT_MD = Path("reports/latency_summary.md")

by_path = defaultdict(list)
for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        continue
    if rec.get("message") == "request completed":
        by_path[rec["path"]].append(rec["latency_ms"])

summary = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "paths": {}}
rows = ["| Path | Count | P50 (ms) | P95 (ms) | P99 (ms) |", "|---|---|---|---|---|"]

for path, vals in sorted(by_path.items()):
    p50, p95, p99 = (round(float(x), 2) for x in np.percentile(vals, [50, 95, 99]))
    summary["paths"][path] = {"count": len(vals), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}
    rows.append(f"| {path} | {len(vals)} | {p50} | {p95} | {p99} |")

OUT_JSON.parent.mkdir(exist_ok=True)
OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
OUT_MD.write_text("\n".join(rows) + "\n", encoding="utf-8")
print("\n".join(rows))
print(f"\nSaved: {OUT_JSON} and {OUT_MD}")