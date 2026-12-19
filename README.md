# Zomato Order Intelligence Platform

A food-delivery analytics capstone built on synthetic data. It audits and cleans order data (Part A), predicts delivery
time and cancellation risk (Part B), segments customers, flags abnormal baskets and recommends restaurants (Part C),
runs a retrieval-augmented support assistant with guardrails (Part D), and serves everything through a FastAPI service
with release gates, monitoring, drift detection and a responsible-AI review (Part E).

## Layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py, every generated file, train/test splits, oos_questions.json, assistant_config.json
src/          cleaning.py, features.py (build_features and pipeline assembly), report_utils.py
scripts/      partA_*.py ... partE_*.py (one runnable script per part), check_git_history.py
reports/      partA_data_audit.md, partB_*.md, partC_customer_intelligence.md, partD_support_assistant.md, partE_*.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), support_service.py, assistant.py, retrieval.py, backends.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (written when the API runs; gitignored)
chroma_store/ persisted Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Setup

The pinned requirements need **Python 3.12** (numpy 2.5, scipy 1.18, xgboost 3.4 and shap 0.54 no longer support 3.11).

```powershell
py -3.12 -m venv zoenv
zoenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."          # bash: export PYTHONPATH=.
```

The model files are pickles tied to the library versions in `requirements.txt`: train them in this environment, and never load a
model file from an untrusted source.

## Reproduction commands

Run from the repository root with `PYTHONPATH=.`, in this order. Each prints a closing line like the one shown (figures are from the
reference run; a re-run should match for Parts A to C, while Part D depends on the downloaded models).

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `python scripts/partA_data_audit.py` | `Part A complete: cleaned rows = 11,960.` |
| 3 | `python scripts/partB_eta.py` | `FINAL = R04 test RMSE 5.575 (baseline 14.750, reduction 62.2%)` |
| 4 | `python scripts/partB_cancel.py` | `models/cancel_pipeline.joblib 3.6 KB \| threshold 0.10 \| best approach: (a) Logistic regression, default` |
| 5 | `python scripts/partB_neural.py` | `Recommendation (97 words): Stage 2 model` |
| 6 | `python scripts/partC_segments.py` | `CF: sparsity 91.79% \| RMSE global 1.1751, item-based 1.0055` |
| 7 | `python scripts/partD_build_index.py` | `Collection 'help_center' rebuilt: count = 18, vector dimension = 384, ...` |
| 8 | `PARTD_BACKEND=real python scripts/partD_assistant.py` | `Threshold chosen: <t> \| collection count: 18` (plus triage accuracy and retrieval Hit@3/MRR lines) |
| 9 | `python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 10 | `python mlops/pipeline_gates.py` | `RESULT: all gates passed` (exit status 0) |
| 11 | `python mlops/pipeline_gates.py --constant distance_km` | `RESULT: RELEASE BLOCKED, failed gate(s): data` (exit status 1) |
| 12 | `python scripts/partE_serving_checks.py` | `API checks exit 0 \| gates pass exit 0, fail exit 1 \| docker: not run` (add `--docker` to build and run the image) |
| 13 | `python scripts/partE_responsible_ai.py` | `Wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, ...` |

Part D's `data/human_grades.json` needs your 8 hand grades (accuracy 1 to 5) before the human-versus-judge comparison appears in the report; fill it in
and rerun step 8.

## Free-path choices

- **No paid API and no keys.** Everything runs locally: a small instruction-tuned language model (`Qwen/Qwen2.5-0.5B-Instruct`, greedy decoding),
  the sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2`, the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, BM25 (`rank-bm25`) and a persisted
  ChromaDB collection. All three models download once from the Hugging Face hub; override them with `PARTD_LLM_MODEL`, `PARTD_EMBED_MODEL`, `PARTD_CROSS_MODEL`.
- **Stub only for offline tests.** `PARTD_BACKEND=auto` falls back to deterministic stubs when a model cannot be loaded and the report says so in a warning;
  use `PARTD_BACKEND=real` for the results you submit. The service itself always runs with `real`.
- **Docker is used** for packaging (`python:3.12-slim`, CPU-only PyTorch); the build and run evidence is in `docs/verification_log.md`.
- `app/llm.py` (an OpenRouter client from an early experiment) is not used by the service.

## Running the API

```powershell
$env:PYTHONPATH = "."
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive documentation, or:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '{"restaurant_id": 12, "order_ts": "2026-03-05 20:15:00", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/cancel-risk -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/support/ask -ContentType "application/json" -Body '{"question": "How long until my cancelled order refund arrives?"}'
```

`/support/ask` needs the Chroma store (step 7) and the downloaded models; without them it returns the refusal text with `refused: true`.
With Docker: `docker build -t zomato-api .` then `docker run --rm -p 8000:8000 zomato-api`.

## Data files

All files are produced by `data/generate_data.py` (seed 2026).

| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value, some rows stored as text such as `INR 1,240`; `distance_km`; `prep_time_min`; `rider_load`; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` target of Part B Stage 1; `cancelled` (0/1) target of Stage 2; `refund_issued` (0/1) recorded after the order outcome |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3) |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5); a separate rating panel, `user_id` is not the `customer_id` of `customers.csv` |
| `tickets.csv` | `ticket_id`, `text`, `category` (six categories) |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each |
| `anomaly_truth.csv` | `order_id` of the 120 orders with an injected abnormal basket; used only to score anomaly detectors |

## Version control

Work on a branch for each experiment and merge it into `main` only when it is finished. Check the history rule with
`python scripts/check_git_history.py` (at least 12 commits, on at least 8 different days between 1 and 20 December 2026, messages of at least five words).