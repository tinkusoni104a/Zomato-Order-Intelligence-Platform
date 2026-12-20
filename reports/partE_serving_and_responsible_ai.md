# Part E: serving, MLOps and responsible AI

## 1. API

| Endpoint | Purpose | Returns |
|---|---|---|
| GET / | welcome message | message |
| GET /health | liveness | {"status": "ok"} |
| GET /info | model names, versions, feature lists | models, features, libraries |
| POST /predict/eta | delivery-time estimate | eta_minutes, model_version |
| POST /predict/cancel-risk | cancellation risk | cancel_probability, flag, threshold, model_version |
| POST /support/ask | grounded support answer | answer, refused, sources, guardrails (input guard, harmful-content policy, threshold guard, output guard) |
| GET /metrics | counter, gauge, latency distribution | total_predictions, total_errors, share flagged, P50/P95/P99 |

Request bodies are validated with Pydantic (`items` at least 1, `weather` one of clear, rain, heavy_rain, `city` one of the five cities, unknown fields rejected, a missing weather rejected). Both pipelines are loaded once at start-up from `models/`, and **both start with `build_features`** (`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`), which this script asserts: the training-set restaurant counts live inside that step, so serving never recomputes them and training-serving skew cannot arise from feature code. `tests/api_checks.py` shows the API and the offline pipelines agree to within 1e-9, that `items = 0` returns 422, and that an injection attempt is refused; the run output is in `docs/verification_log.md`.

## 2. Packaging

`requirements.txt` is pinned and needs **Python 3.12** (numpy 2.5, scipy 1.18, xgboost 3.4 and shap 0.54 no longer support 3.11); it points pip at the CPU PyTorch index so the image does not pull the CUDA libraries. The `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs the requirements before the code (cached dependency layer), runs as a non-root user and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`. `.dockerignore` keeps only the three data files the service reads. The Chroma store is gitignored and not in the image, so `/support/ask` inside a container returns the refusal string with `refused: true` until the store is rebuilt or mounted. Build and run evidence, or the statement that Docker was unavailable, is in `docs/verification_log.md`.

## 3. Release gates

`mlops/pipeline_gates.py` implements a data gate, a model gate and an output gate, prints named reasons and exits with status 1 on any failure. In the verification log the passing run exits 0 and the deliberately failing run (a constant `distance_km` column) exits 1. The 5 percent minority-share threshold is configurable because a naturally rare event can legitimately sit below a fixed share, and the gate should then be set at the event's base rate rather than force artificial resampling.

## 4. Structured logging and metrics

Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction, confidence, status and latency, and never the request body, an identifier, personal data or a key. `mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

| 200 simulated requests | Latency (ms) |
|---|---|
| Mean | 64.139 |
| P50 | 59.521 |
| P95 | 90.734 |
| P99 | 119.345 |

## 5. Drift detection

Reference: `data/train.csv`. Two-sample Kolmogorov-Smirnov test and PSI per input (10 bins on the reference quantiles, duplicate edges dropped, 1e-4 added to empty bins; weather over clear, rain, heavy_rain and missing). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. Missing weather: 193 of 9,568 reference rows and 46 of 2,392 test rows. The shifted copy adds 4 km to `distance_km` and relabels random non-heavy-rain rows (missing included, seed 42) as heavy_rain: 184 to 598 rows (25 percent of 2,392), so 414 were relabelled. `prep_time_min` is monitored although it is not a model feature.

**(a) reference vs test set**

| feature | model feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.847 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.0007 | no drift |

**(b) reference vs shifted test set**

| feature | model feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 3.41e-321 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather | yes | 4 | n/a | n/a | 0.2326 | significant drift |

**Retraining rule.** Retrain the ETA and cancel-risk models when any model feature reaches significant drift (PSI above 0.2) on two consecutive weekly checks, or when ETA RMSE on newly delivered orders exceeds the 5.6-minute test RMSE by more than 20 percent, or the cancel-risk PR-AUC falls below twice the positive rate (the release-gate floor); a monitor flag (PSI 0.1 to 0.2) triggers an investigation but not retraining. A retrained candidate must pass the three release gates before it replaces the live models, and the previous version stays available for rollback.

## 6. Responsible AI

### (i) Fairness by city (cancel-risk model, test set, chosen threshold 0.10)

| City | Orders | Cancelled (positives) | Selection rate | True-positive rate (95% CI) | False-positive rate | Precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.187 | 0.576 (0.41 to 0.73) | 0.161 | 0.196 |
| Delhi | 450 | 25 | 0.149 | 0.520 (0.33 to 0.70) | 0.127 | 0.194 |
| Hyderabad | 426 | 29 | 0.181 | 0.690 (0.51 to 0.83) | 0.144 | 0.260 |
| Mumbai | 525 | 29 | 0.221 | 0.655 (0.47 to 0.80) | 0.196 | 0.164 |
| Pune | 473 | 41 | 0.159 | 0.537 (0.39 to 0.68) | 0.123 | 0.293 |

| Fairness measure | Value | Reading |
|---|---|---|
| Demographic parity difference (max - min selection rate) | 0.072 | Mumbai highest, Delhi lowest |
| Equal-opportunity difference (max - min TPR) | 0.170 | Delhi lowest, Hyderabad highest |
| Selection ratio (min / max selection rate) | 0.674 | FLAGGED (below 0.80) |

**Interpretation.** The selection ratio is 0.67, below the 0.80 rule of thumb, and the selection rate differs from Delhi (14.9%) to Mumbai (22.1%); a chi-square test of the selection rates gives p = 0.0322, so that difference is unlikely to be chance (one test, not corrected for the other measures examined). The per-city true-positive rates rest on only 25 to 41 cancelled orders each, so each carries a 95% interval roughly 16 points either side, and the equal-opportunity difference of 0.17 is not distinguishable from chance (chi-square p = 0.606). The selection gap has no clear link to the cities' cancellation rates (correlation -0.40 across five cities); the city with the lowest selection rate also has the lowest true-positive rate. With so few positives per city these findings are a reason to keep monitoring, not proof of bias.

**Mitigation and trade-off.** Use a per-city decision threshold chosen to equalise the true-positive rate (an equal-opportunity constraint). The trade-off is that cities with a lower TPR get a lower threshold, so they receive more false positives (extra confirmation messages at INR 15 each), the policy becomes harder to explain and audit, and with about 30 positives per city the thresholds would themselves be noisy, so they should be re-estimated on more data before use.

### (ii) Privacy

| File | Column or key | Classification | Decision and reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | Never log; excluded from features. Needed only as a join key offline. |
| orders.csv | customer_id | direct identifier | Never log; excluded from features; Part C works on customers.csv separately. |
| orders.csv | restaurant_id | non-identifying | Business entity, not a person; kept (frequency-encoded). |
| orders.csv | order_ts | quasi-identifier | Time can single out an order with other columns; only the hour is used as a feature; not logged. |
| orders.csv | city | quasi-identifier | Coarse (5 values); kept as a feature; not logged per request. |
| orders.csv | items | quasi-identifier | Unusual baskets can single out an order; kept as a feature; not logged. |
| orders.csv | order_value_inr | quasi-identifier | As above; kept as a feature; not logged. |
| orders.csv | distance_km | quasi-identifier | Proxy for the customer's location; kept as a feature; not logged. |
| orders.csv | prep_time_min | non-identifying | Kitchen operations; excluded from the model for availability reasons. |
| orders.csv | rider_load | non-identifying | Operational; kept as a feature. |
| orders.csv | weather | non-identifying | Environmental; kept. |
| orders.csv | payment_mode | non-identifying | Category only, no account details; kept. |
| orders.csv | promo_used | non-identifying | Binary flag; kept. |
| orders.csv | delivery_time_min | non-identifying | Outcome/target; not logged with identifiers. |
| orders.csv | cancelled | non-identifying | Outcome/target; not logged with identifiers. |
| orders.csv | refund_issued | non-identifying | Outcome; excluded from models (leakage). |
| restaurants.csv | restaurant_id | non-identifying | Business identifier. |
| restaurants.csv | cuisine | non-identifying | Business attribute. |
| restaurants.csv | rating | non-identifying | Aggregate rating. |
| restaurants.csv | avg_prep_min | non-identifying | Business attribute. |
| restaurants.csv | price_tier | non-identifying | Business attribute. |
| customers.csv | customer_id | direct identifier | Pseudonymous person key; used only offline for segmentation; never logged or served. |
| customers.csv | city | quasi-identifier | Coarse location; kept offline. |
| customers.csv | monthly_orders | quasi-identifier | Behavioural profile; aggregated into segments (Part C). |
| customers.csv | avg_order_value_inr | quasi-identifier | Behavioural profile; aggregated into segments. |
| customers.csv | promo_share | quasi-identifier | Behavioural profile; aggregated into segments. |
| customers.csv | late_night_share | quasi-identifier | Behavioural profile; aggregated into segments. |
| interactions.csv | user_id | direct identifier | Person key in the rating panel; offline only; never logged. |
| interactions.csv | restaurant_id | non-identifying | Business identifier. |
| interactions.csv | rating | quasi-identifier | Taste profile; with user_id it describes a person; offline only. |
| tickets.csv | ticket_id | direct identifier | Case key linking to a customer; never logged. |
| tickets.csv | text | quasi-identifier | Free text; real tickets can contain names, phones or addresses, so mask personal data before storing or sending to a model. |
| tickets.csv | category | non-identifying | Label. |
| anomaly_truth.csv | order_id | direct identifier | Order key used only to score detectors offline. |
| help_center.json | doc_id (key) | non-identifying | Public policy identifier. |
| help_center.json | text (key) | non-identifying | Public policy text. |
| golden_set.json | question (key) | non-identifying | Synthetic evaluation question; real customer questions would be quasi-identifiers. |
| golden_set.json | expected_doc_id (key) | non-identifying | Public policy identifier. |

**Pseudonymisation** replaces identifiers with artificial tokens while a separate mapping can still re-identify the person, so the data remain personal data; **anonymisation** irreversibly removes identifiability so that no individual can be re-identified by any reasonably likely means.

**Decision for prediction logs: store no identifiers at all.** Pseudonymised identifiers would still allow re-identification by anyone holding the mapping, and the logs only need the model version, endpoint, prediction, confidence, status and latency to monitor the service, so data minimisation wins; the logger writes a fixed list of fields and never sees the request body. If outcomes must later be joined to predictions for monitoring, use a random per-request token with no link to the customer and delete it after the join.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and risk register) are generated by this script from the saved models and the test set.

### (iv) Human oversight bands

Thresholds come from the Part B Stage 2 cost sweep on out-of-fold training predictions: the lower threshold (0.10) is the cost-minimising threshold when a false alarm costs a confirmation message (INR 15, missed cancellation INR 120); the upper threshold (0.32) is the cost-minimising threshold when a false alarm costs a human call, **assumed to be INR 60** (an assumption, not a given). Volumes are measured on the test set per 1,000 orders.

| Band | Predicted probability | Action | Orders per 1,000 | Share cancelled in band | Action cost (INR per 1,000) | Cancellation loss at risk (INR per 1,000) |
|---|---|---|---|---|---|---|
| Low | below 0.10 | No action | 819 | 3.3% | 0 | 3,211 |
| Medium | 0.10 to below 0.32 | Proactive confirmation message | 155 | 15.6% | 2,327 | 2,910 |
| High | 0.32 and above | Human support call | 26 | 57.4% | 1,530 | 1,756 |

**Cost implication:** the two action bands touch 18.1% of orders and hold 59.2% of all cancellations, and the policy spends INR 3,857 per 1,000 orders on actions. The total cancellation loss at risk is INR 7,876 per 1,000 orders. Individual band values in the table are rounded independently, so their displayed sum may differ slightly from this total. The low band still carries 64 cancellations (40.8% of all cancellations), equivalent to approximately 27 per 1,000 orders; these receive no action and must be monitored.

