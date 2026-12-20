"""Part E report: drift, fairness, privacy, human-oversight bands, model cards and decision records.

Run from the repository root (after Parts A to D and scripts/partE_serving_checks.py):
    PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes: reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops.drift import drift_table, make_shifted
from src.features import build_features, distance_band
from src.report_utils import Report, md_table

COST_FN, COST_FP, COST_CALL = 120.0, 15.0, 60.0          # INR; the human-call cost is an ASSUMPTION (4 x a message)
SEED = 42
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta_pipe, cancel_pipe = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
threshold = float(json.load(open("models/cancel_threshold.json"))["threshold"])
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log["run_id"] == "FINAL"].iloc[0]
results_path = Path("docs/verification_results.json")
verification = json.loads(results_path.read_text()) if results_path.exists() else {}

X_test, y_eta, y_can = test.drop(columns=["delivery_time_min"]), test["delivery_time_min"].to_numpy(), test["cancelled"].to_numpy()
eta_pred = eta_pipe.predict(X_test)
proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
flag = proba >= threshold
rmse = lambda r: float(np.sqrt(np.mean(np.square(r))))

rep = Report("reports/partE_serving_and_responsible_ai.md", "Part E: serving, MLOps and responsible AI")

# =========================================================================================
# 1 to 4. Serving, packaging, gates, logging (evidence lives in docs/verification_log.md)
# =========================================================================================
for name, pipe in (("eta", eta_pipe), ("cancel", cancel_pipe)):
    assert pipe.steps[0][1].func is build_features and pipe.steps[0][1].kw_args["freq_counts"] == train["restaurant_id"].value_counts().to_dict()
rep.add("## 1. API\n")
rep.table(["Endpoint", "Purpose", "Returns"], [
    ("GET /", "welcome message", "message"), ("GET /health", "liveness", '{"status": "ok"}'),
    ("GET /info", "model names, versions, feature lists", "models, features, libraries"),
    ("POST /predict/eta", "delivery-time estimate", "eta_minutes, model_version"),
    ("POST /predict/cancel-risk", "cancellation risk", "cancel_probability, flag, threshold, model_version"),
    ("POST /support/ask", "grounded support answer", "answer, refused, sources, guardrails (input guard, harmful-content policy, threshold guard, output guard)"),
    ("GET /metrics", "counter, gauge, latency distribution", "total_predictions, total_errors, share flagged, P50/P95/P99")])
rep.add("Request bodies are validated with Pydantic (`items` at least 1, `weather` one of clear, rain, heavy_rain, `city` one of the five cities, unknown "
        "fields rejected, a missing weather rejected). Both pipelines are loaded once at start-up from `models/`, and **both start with "
        "`build_features`** (`FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`), which this script asserts: the training-set "
        "restaurant counts live inside that step, so serving never recomputes them and training-serving skew cannot arise from feature code. "
        "`tests/api_checks.py` shows the API and the offline pipelines agree to within 1e-9, that `items = 0` returns 422, and that an injection "
        "attempt is refused; the run output is in `docs/verification_log.md`.\n")
rep.add("## 2. Packaging\n")
rep.add("`requirements.txt` is pinned and needs **Python 3.12** (numpy 2.5, scipy 1.18, xgboost 3.4 and shap 0.54 no longer support 3.11); it "
        "points pip at the CPU PyTorch index so the image does not pull the CUDA libraries. The `Dockerfile` starts from `python:3.12-slim`, sets "
        "`WORKDIR /app`, copies and installs the requirements before the code (cached dependency layer), runs as a non-root user and starts "
        "`uvicorn app.main:app --host 0.0.0.0 --port 8000`. `.dockerignore` keeps only the three data files the service reads. The Chroma store is "
        "gitignored and not in the image, so `/support/ask` inside a container returns the refusal string with `refused: true` until the store is "
        "rebuilt or mounted. Build and run evidence, or the statement that Docker was unavailable, is in `docs/verification_log.md`.\n")
rep.add("## 3. Release gates\n")
rep.add("`mlops/pipeline_gates.py` implements a data gate, a model gate and an output gate, prints named reasons and exits with status 1 on "
        f"any failure. In the verification log the passing run exits {verification.get('gates_pass_exit', 'n/a')} and the deliberately failing run "
        f"(a constant `distance_km` column) exits {verification.get('gates_fail_exit', 'n/a')}. The 5 percent minority-share threshold is configurable "
        "because a naturally rare event can legitimately sit below a fixed share, and the gate should then be set at the event's base rate rather than force "
        "artificial resampling.\n")
rep.add("## 4. Structured logging and metrics\n")
lat = verification.get("latency")
rep.add("Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored) with timestamp, model version, endpoint, prediction, "
        "confidence, status and latency, and never the request body, an identifier, personal data or a key. `mlops/monitoring.py` keeps a counter "
        "(total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.\n")
if lat:
    rep.table(["200 simulated requests", "Latency (ms)"], [(k, lat[v]) for k, v in [("Mean", "mean_ms"), ("P50", "p50_ms"), ("P95", "p95_ms"), ("P99", "p99_ms")]])
else:
    rep.add("(Latency table not available: run `scripts/partE_serving_checks.py` first.)\n")

# =========================================================================================
# 5. Drift
# =========================================================================================
shifted = make_shifted(test)
n_heavy_before, n_heavy_after = int((test["weather"] == "heavy_rain").sum()), int((shifted["weather"] == "heavy_rain").sum())
rep.add("## 5. Drift detection\n")
rep.add("Reference: `data/train.csv`. Two-sample Kolmogorov-Smirnov test and PSI per input (10 bins on the reference quantiles, duplicate edges dropped, 1e-4 added to "
        "empty bins; weather over clear, rain, heavy_rain and missing). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. "
        f"Missing weather: {int(train['weather'].isna().sum())} of {len(train):,} reference rows and {int(test['weather'].isna().sum())} of {len(test):,} test rows. "
        f"The shifted copy adds 4 km to `distance_km` and relabels random non-heavy-rain rows (missing included, seed 42) as heavy_rain: {n_heavy_before} to "
        f"{n_heavy_after} rows (25 percent of {len(test):,}), so {n_heavy_after - n_heavy_before} were relabelled. `prep_time_min` is monitored although it is not a model feature.\n")
tables = {}
for title, data in (("(a) reference vs test set", test), ("(b) reference vs shifted test set", shifted)):
    t = drift_table(train, data)
    tables[title] = t
    rep.add(f"**{title}**\n")
    rep.table(["feature", "model feature", "bins used", "KS statistic", "KS p-value", "PSI", "flag"],
              [(r.feature, r.model_feature, r.bins, "n/a" if np.isnan(r.ks_statistic) else f"{r.ks_statistic:.4f}",
                "n/a" if np.isnan(r.ks_p_value) else f"{r.ks_p_value:.3g}", f"{r.psi:.4f}", r.flag) for r in t.itertuples()])
ta, tb = tables["(a) reference vs test set"], tables["(b) reference vs shifted test set"]
assert (ta["psi"] <= 0.2).all(), "unshifted comparison shows PSI above 0.2"
assert float(tb.loc[tb["feature"] == "distance_km", "psi"].iloc[0]) > 0.2, "shifted distance_km shows no significant drift"
rep.add("**Retraining rule.** Retrain the ETA and cancel-risk models when any model feature reaches significant drift (PSI above 0.2) on two consecutive weekly checks, or when "
        f"ETA RMSE on newly delivered orders exceeds the {float(final['test_rmse']):.1f}-minute test RMSE by more than 20 percent, or the cancel-risk PR-AUC falls below "
        "twice the positive rate (the release-gate floor); a monitor flag (PSI 0.1 to 0.2) triggers an investigation but not retraining. A retrained candidate must pass the three "
        "release gates before it replaces the live models, and the previous version stays available for rollback.\n")

# =========================================================================================
# 6. Responsible AI
# =========================================================================================
rep.add("## 6. Responsible AI\n")
rep.add("### (i) Fairness by city (cancel-risk model, test set, chosen threshold " f"{threshold:.2f})\n")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


rows, stats = [], {}
for city, d in test.assign(flag=flag, proba=proba).groupby("city"):
    n, pos, neg = len(d), int(d["cancelled"].sum()), int((d["cancelled"] == 0).sum())
    tp, fp, flagged = int(((d["flag"]) & (d["cancelled"] == 1)).sum()), int(((d["flag"]) & (d["cancelled"] == 0)).sum()), int(d["flag"].sum())
    stats[city] = dict(n=n, pos=pos, flagged=flagged, tp=tp, fp=fp, neg=neg, sel=flagged / n, tpr=tp / pos, fpr=fp / neg, prec=tp / flagged if flagged else float("nan"))
    lo, hi = wilson(tp, pos)
    rows.append((city, n, pos, f"{stats[city]['sel']:.3f}", f"{stats[city]['tpr']:.3f} ({lo:.2f} to {hi:.2f})", f"{stats[city]['fpr']:.3f}", f"{stats[city]['prec']:.3f}"))
rep.table(["City", "Orders", "Cancelled (positives)", "Selection rate", "True-positive rate (95% CI)", "False-positive rate", "Precision"], rows)
sel = np.array([s["sel"] for s in stats.values()]); tpr = np.array([s["tpr"] for s in stats.values()])
dpd, eod, ratio = float(sel.max() - sel.min()), float(tpr.max() - tpr.min()), float(sel.min() / sel.max())
p_sel = chi2_contingency(np.array([[s["flagged"], s["n"] - s["flagged"]] for s in stats.values()]))[1]
p_tpr = chi2_contingency(np.array([[s["tp"], s["pos"] - s["tp"]] for s in stats.values()]))[1]
lo_city, hi_city = min(stats, key=lambda c: stats[c]["sel"]), max(stats, key=lambda c: stats[c]["sel"])
rep.table(["Fairness measure", "Value", "Reading"], [
    ("Demographic parity difference (max - min selection rate)", f"{dpd:.3f}", f"{hi_city} highest, {lo_city} lowest"),
    ("Equal-opportunity difference (max - min TPR)", f"{eod:.3f}", f"{min(stats, key=lambda c: stats[c]['tpr'])} lowest, {max(stats, key=lambda c: stats[c]['tpr'])} highest"),
    ("Selection ratio (min / max selection rate)", f"{ratio:.3f}", "FLAGGED (below 0.80)" if ratio < 0.8 else "not flagged (0.80 or above)")])
pos_min, pos_max = min(s["pos"] for s in stats.values()), max(s["pos"] for s in stats.values())
base = {c: s["pos"] / s["n"] for c, s in stats.items()}
base_arr = np.array([base[c] for c in stats])
corr_sel_base = float(np.corrcoef(sel, base_arr)[0, 1])
hi_base_city = max(base, key=base.get)
if corr_sel_base > 0.5:
    why = "Part of the selection gap follows the cities' genuinely different cancellation rates"
elif corr_sel_base < -0.5:
    why = (f"The selection gap does not follow the cities' cancellation rates (correlation {corr_sel_base:+.2f} across the five cities): {hi_base_city} has the highest "
           f"cancellation rate ({base[hi_base_city]:.1%}) but {hi_city} is flagged most, so the gap comes from the other features, not from the base rate")
else:
    why = f"The selection gap has no clear link to the cities' cancellation rates (correlation {corr_sel_base:+.2f} across five cities)"
tpr_order = ("the city with the lowest selection rate also has the lowest true-positive rate" if min(stats, key=lambda c: stats[c]["sel"]) == min(stats, key=lambda c: stats[c]["tpr"])
             else "the ordering of cities by selection rate differs from their ordering by true-positive rate")
rep.add(f"**Interpretation.** The selection ratio is {ratio:.2f}, {'below' if ratio < 0.8 else 'not below'} the 0.80 rule of thumb, and the selection rate differs from {lo_city} "
        f"({sel.min():.1%}) to {hi_city} ({sel.max():.1%}); a chi-square test of the selection rates gives p = {p_sel:.3g}, "
        f"so that difference is {'unlikely to be chance' if p_sel < 0.05 else 'not distinguishable from chance'} (one test, not corrected for the other measures examined). "
        f"The per-city true-positive rates rest on only {pos_min} to {pos_max} cancelled orders each, "
        f"so each carries a 95% interval roughly {np.mean([wilson(s['tp'], s['pos'])[1] - wilson(s['tp'], s['pos'])[0] for s in stats.values()]) * 100 / 2:.0f} points either side, and the "
        f"equal-opportunity difference of {eod:.2f} is {'unlikely to be chance' if p_tpr < 0.05 else 'not distinguishable from chance'} (chi-square p = {p_tpr:.3g}). "
        f"{why}; {tpr_order}. With so few positives per city these findings are a reason to keep monitoring, not proof of bias.\n")
rep.add("**Mitigation and trade-off.** Use a per-city decision threshold chosen to equalise the true-positive rate (an equal-opportunity constraint). The trade-off is that cities with a "
        "lower TPR get a lower threshold, so they receive more false positives (extra confirmation messages at INR 15 each), the policy becomes harder to explain and audit, and with about "
        "30 positives per city the thresholds would themselves be noisy, so they should be re-estimated on more data before use.\n")

rep.add("### (ii) Privacy\n")
RULES = {   # (file, column) -> (class, decision)
    ("orders.csv", "order_id"): ("direct identifier", "Never log; excluded from features. Needed only as a join key offline."),
    ("orders.csv", "customer_id"): ("direct identifier", "Never log; excluded from features; Part C works on customers.csv separately."),
    ("orders.csv", "restaurant_id"): ("non-identifying", "Business entity, not a person; kept (frequency-encoded)."),
    ("orders.csv", "order_ts"): ("quasi-identifier", "Time can single out an order with other columns; only the hour is used as a feature; not logged."),
    ("orders.csv", "city"): ("quasi-identifier", "Coarse (5 values); kept as a feature; not logged per request."),
    ("orders.csv", "items"): ("quasi-identifier", "Unusual baskets can single out an order; kept as a feature; not logged."),
    ("orders.csv", "order_value_inr"): ("quasi-identifier", "As above; kept as a feature; not logged."),
    ("orders.csv", "distance_km"): ("quasi-identifier", "Proxy for the customer's location; kept as a feature; not logged."),
    ("orders.csv", "prep_time_min"): ("non-identifying", "Kitchen operations; excluded from the model for availability reasons."),
    ("orders.csv", "rider_load"): ("non-identifying", "Operational; kept as a feature."),
    ("orders.csv", "weather"): ("non-identifying", "Environmental; kept."),
    ("orders.csv", "payment_mode"): ("non-identifying", "Category only, no account details; kept."),
    ("orders.csv", "promo_used"): ("non-identifying", "Binary flag; kept."),
    ("orders.csv", "delivery_time_min"): ("non-identifying", "Outcome/target; not logged with identifiers."),
    ("orders.csv", "cancelled"): ("non-identifying", "Outcome/target; not logged with identifiers."),
    ("orders.csv", "refund_issued"): ("non-identifying", "Outcome; excluded from models (leakage)."),
    ("restaurants.csv", "restaurant_id"): ("non-identifying", "Business identifier."), ("restaurants.csv", "cuisine"): ("non-identifying", "Business attribute."),
    ("restaurants.csv", "rating"): ("non-identifying", "Aggregate rating."), ("restaurants.csv", "avg_prep_min"): ("non-identifying", "Business attribute."),
    ("restaurants.csv", "price_tier"): ("non-identifying", "Business attribute."),
    ("customers.csv", "customer_id"): ("direct identifier", "Pseudonymous person key; used only offline for segmentation; never logged or served."),
    ("customers.csv", "city"): ("quasi-identifier", "Coarse location; kept offline."),
    ("customers.csv", "monthly_orders"): ("quasi-identifier", "Behavioural profile; aggregated into segments (Part C)."),
    ("customers.csv", "avg_order_value_inr"): ("quasi-identifier", "Behavioural profile; aggregated into segments."),
    ("customers.csv", "promo_share"): ("quasi-identifier", "Behavioural profile; aggregated into segments."),
    ("customers.csv", "late_night_share"): ("quasi-identifier", "Behavioural profile; aggregated into segments."),
    ("interactions.csv", "user_id"): ("direct identifier", "Person key in the rating panel; offline only; never logged."),
    ("interactions.csv", "restaurant_id"): ("non-identifying", "Business identifier."),
    ("interactions.csv", "rating"): ("quasi-identifier", "Taste profile; with user_id it describes a person; offline only."),
    ("tickets.csv", "ticket_id"): ("direct identifier", "Case key linking to a customer; never logged."),
    ("tickets.csv", "text"): ("quasi-identifier", "Free text; real tickets can contain names, phones or addresses, so mask personal data before storing or sending to a model."),
    ("tickets.csv", "category"): ("non-identifying", "Label."),
    ("anomaly_truth.csv", "order_id"): ("direct identifier", "Order key used only to score detectors offline."),
    ("help_center.json", "doc_id"): ("non-identifying", "Public policy identifier."), ("help_center.json", "text"): ("non-identifying", "Public policy text."),
    ("golden_set.json", "question"): ("non-identifying", "Synthetic evaluation question; real customer questions would be quasi-identifiers."),
    ("golden_set.json", "expected_doc_id"): ("non-identifying", "Public policy identifier."),
}
priv_rows = []
for fname in ["orders.csv", "restaurants.csv", "customers.csv", "interactions.csv", "tickets.csv", "anomaly_truth.csv"]:
    for col in pd.read_csv(f"data/{fname}", nrows=1).columns:
        priv_rows.append((fname, col, *RULES[(fname, col)]))
for fname in ["help_center.json", "golden_set.json"]:
    data = json.load(open(f"data/{fname}"))
    for key in data[0]:
        priv_rows.append((fname, key + " (key)", *RULES[(fname, key)]))
rep.table(["File", "Column or key", "Classification", "Decision and reason"], priv_rows)
rep.add("**Pseudonymisation** replaces identifiers with artificial tokens while a separate mapping can still re-identify the person, so the data remain personal data; "
        "**anonymisation** irreversibly removes identifiability so that no individual can be re-identified by any reasonably likely means.\n")
rep.add("**Decision for prediction logs: store no identifiers at all.** Pseudonymised identifiers would still allow re-identification by anyone holding the mapping, and the "
        "logs only need the model version, endpoint, prediction, confidence, status and latency to monitor the service, so data minimisation wins; the logger writes a fixed list of fields and never sees the "
        "request body. If outcomes must later be joined to predictions for monitoring, use a random per-request token with no link to the customer and delete it after the join.\n")

rep.add("### (iii) Documentation\n")
rep.add("`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` (decision records and risk register) are generated by this script from the "
        "saved models and the test set.\n")

# ---- human-oversight bands from the Part B cost sweep (out-of-fold predictions on the training set)
X_tr, y_tr = train.drop(columns=["cancelled"]), train["cancelled"].to_numpy()
oof = cross_val_predict(clone(cancel_pipe), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)


def best_threshold(fp_cost: float) -> float:
    costs = [(COST_FN * ((oof < t) & (y_tr == 1)).sum() + fp_cost * ((oof >= t) & (y_tr == 0)).sum()) / len(y_tr) * 1000 for t in grid]
    return float(grid[int(np.argmin(costs))])


t_low, t_high = best_threshold(COST_FP), best_threshold(COST_CALL)
assert abs(t_low - threshold) < 1e-9, f"cost sweep gives {t_low}, saved threshold is {threshold}"
bands = [("Low", f"below {t_low:.2f}", "No action", proba < t_low, 0.0),
         ("Medium", f"{t_low:.2f} to below {t_high:.2f}", "Proactive confirmation message", (proba >= t_low) & (proba < t_high), COST_FP),
         ("High", f"{t_high:.2f} and above", "Human support call", proba >= t_high, COST_CALL)]
band_rows, band_n, band_c, tot_action, tot_loss = [], [], [], 0.0, 0.0
for name, rng_text, action, mask, unit in bands:
    n_band, canc = int(mask.sum()), int(y_can[mask].sum())
    per_1000, action_cost, loss = n_band / len(y_can) * 1000, n_band * unit / len(y_can) * 1000, canc * COST_FN / len(y_can) * 1000
    band_n.append(n_band); band_c.append(canc)
    tot_action, tot_loss = tot_action + action_cost, tot_loss + loss
    band_rows.append((name, rng_text, action, f"{per_1000:.0f}", f"{canc / n_band:.1%}" if n_band else "n/a", f"{action_cost:,.0f}", f"{loss:,.0f}"))
share_orders, share_canc = sum(band_n[1:]) / len(y_can), sum(band_c[1:]) / max(sum(band_c), 1)
rep.add("### (iv) Human oversight bands\n")
rep.add(f"Thresholds come from the Part B Stage 2 cost sweep on out-of-fold training predictions: the lower threshold ({t_low:.2f}) is the cost-minimising threshold when a false alarm "
        f"costs a confirmation message (INR {COST_FP:.0f}, missed cancellation INR {COST_FN:.0f}); the upper threshold ({t_high:.2f}) is the cost-minimising threshold when a false alarm "
        f"costs a human call, **assumed to be INR {COST_CALL:.0f}** (an assumption, not a given). Volumes are measured on the test set per 1,000 orders.\n")
rep.table(["Band", "Predicted probability", "Action", "Orders per 1,000", "Share cancelled in band", "Action cost (INR per 1,000)", "Cancellation loss at risk (INR per 1,000)"], band_rows)
# rep.add(f"**Cost implication:** the two action bands touch {share_orders:.1%} of orders and hold {share_canc:.1%} of all cancellations, and the policy spends INR {tot_action:,.0f} per 1,000 orders on actions. "
#         f"The INR {tot_loss:,.0f} per 1,000 of cancellation loss in the table is an upper bound on what the actions can avoid; the low band still carries "
#         f"{band_c[0]} cancellations ({band_c[0] / max(sum(band_c), 1):.1%}) that no action reaches, so it must be monitored.\n")
rep.add(f"**Cost implication:** the two action bands touch {share_orders:.1%} of orders and hold {share_canc:.1%} of all cancellations, and the policy spends INR {tot_action:,.0f} per 1,000 orders on actions. "
        f"The total cancellation loss at risk is INR {tot_loss:,.0f} per 1,000 orders. Individual band values in the table are rounded independently, so their displayed sum may differ slightly from this total. "
        f"The low band still carries {band_c[0]} cancellations ({band_c[0] / max(sum(band_c), 1):.1%} of all cancellations), equivalent to approximately {band_c[0] / len(y_can) * 1000:.0f} per 1,000 orders; these receive no action and must be monitored.\n")
# =========================================================================================
# Model cards
# =========================================================================================
Path("docs").mkdir(exist_ok=True)
band = distance_band(X_test["distance_km"])
eta_res = y_eta - eta_pred
eta_overall = (rmse(eta_res), float(mean_absolute_error(y_eta, eta_pred)), float(r2_score(y_eta, eta_pred)))
seg_rows = [(f"city {c}", int((test['city'] == c).sum()), f"{rmse(eta_res[(test['city'] == c).to_numpy()]):.2f}") for c in sorted(test["city"].unique())]
seg_rows += [(f"distance {b}", int((band == b).sum()), f"{rmse(eta_res[(band == b).to_numpy()]):.2f}") for b in ["short", "medium", "long", "missing"]]
baseline_rmse = rmse(y_eta - train["delivery_time_min"].mean())
eta_card = f"""# Model card: ETA regression

## Intended use
Estimate the delivery time (minutes) shown to a customer when an order is placed. Intended for display as an estimate (ideally a range), not for rider
pay, penalties or performance management.

## Model
`{type(eta_pipe.steps[-1][1]).__name__}` in a scikit-learn pipeline whose first step is `build_features` (restaurant join, hour and peak flag, cyclical hour,
restaurant frequency encoding, interactions, distance band), then imputation, scaling and one-hot encoding. Chosen by cross-validated RMSE
(run {final['run_id']} in `experiments/experiment_log.csv`, FINAL row). Model file about {Path('models/eta_pipeline.joblib').stat().st_size / 1e3:.1f} KB.

## Training data
`data/train.csv`: {len(train):,} synthetic orders (January to April 2026, five cities, 240 restaurants); the test set has {len(test):,} orders.
`prep_time_min` is excluded (not known when the estimate is shown); `rider_load` is kept on the assumption that dispatch can supply it.

## Metrics (test set)
{md_table(['Metric', 'Value'], [('RMSE', f'{eta_overall[0]:.3f} min'), ('MAE', f'{eta_overall[1]:.3f} min'), ('R-squared', f'{eta_overall[2]:.4f}'),
                                ('Baseline RMSE (training mean)', f'{baseline_rmse:.3f} min'), ('Reduction vs baseline', f'{1 - eta_overall[0] / baseline_rmse:.1%}')])}
By segment:

{md_table(['Segment', 'Orders', 'RMSE (min)'], seg_rows)}
## Limitations
- Least reliable when `distance_km` is unknown: RMSE {rmse(eta_res[(band == 'missing').to_numpy()]):.1f} min on {int((band == 'missing').sum())} test orders, because the pipeline can only fill in a typical distance.
- Error spread grows with distance (see the table); show a range for long trips.
- Trained on four months of synthetic data from five cities; it cannot anticipate holidays, new cities or road closures, and it needs monitoring for drift (`mlops/drift.py`).

## Ethical considerations
The model uses no personal identifiers. Errors are not evenly spread across cities and distances (table above); a systematically optimistic estimate in one area would
disappoint those customers more often. Do not use the output to evaluate riders. A model file must never be loaded from an untrusted source (pickle).
"""
Path("docs/model_card_eta.md").write_text(eta_card, encoding="utf-8")

cm = lambda mask: (int((mask & (y_can == 1)).sum()), int((mask & (y_can == 0)).sum()), int((~mask & (y_can == 1)).sum()))
tp, fp_, fn = cm(flag)
cost_flag = (COST_FN * fn + COST_FP * fp_) / len(y_can) * 1000
cost_none = COST_FN * int(y_can.sum()) / len(y_can) * 1000
pay_rows = [(f"payment {p}", int((test['payment_mode'] == p).sum()), f"{average_precision_score(y_can[(test['payment_mode'] == p).to_numpy()], proba[(test['payment_mode'] == p).to_numpy()]):.3f}") for p in sorted(test["payment_mode"].unique())]
city_rows = [(c, s["n"], s["pos"], f"{s['tpr']:.3f}", f"{s['prec']:.3f}") for c, s in stats.items()]
cancel_card = f"""# Model card: cancellation risk

## Intended use
Rank orders by the probability of cancellation at order time so that operations can send a proactive confirmation message (and, for the highest-risk orders,
make a human call). It must not be used to refuse service, require prepayment or penalise a customer.

## Model
`{type(cancel_pipe.steps[-1][1]).__name__}` in a pipeline that starts with `build_features` (drop-first one-hot encoding). It was chosen among five approaches by
cross-validated precision-recall AUC (Part B Stage 2); the decision threshold {threshold:.2f} was chosen on out-of-fold training predictions from the cost sweep
(false negative INR {COST_FN:.0f}, false positive INR {COST_FP:.0f}).

## Training data
`data/train.csv`: {len(train):,} synthetic orders, cancellation rate {train['cancelled'].mean():.2%} (test {y_can.mean():.2%}). `refund_issued` and `delivery_time_min`
are excluded as leakage (a model that used them reaches ROC-AUC 0.998 on the test set); `prep_time_min` is excluded for availability.

## Metrics (test set)
{md_table(['Metric', 'Value'], [('Precision-recall AUC', f'{average_precision_score(y_can, proba):.4f}'), ('No-skill PR-AUC (positive rate)', f'{y_can.mean():.4f}'),
                                ('ROC-AUC', f'{roc_auc_score(y_can, proba):.4f}'), (f'Recall at threshold {threshold:.2f}', f'{tp / y_can.sum():.3f}'),
                                (f'Precision at threshold {threshold:.2f}', f'{tp / flag.sum():.3f}'), ('Orders flagged', f'{int(flag.sum()):,} of {len(y_can):,}'),
                                ('Cost, INR per 1,000 orders (at threshold)', f'{cost_flag:,.0f}'), ('Cost if nobody is flagged', f'{cost_none:,.0f}')])}
By city (recall and precision at the threshold):

{md_table(['City', 'Orders', 'Cancelled', 'Recall', 'Precision'], city_rows)}
By payment mode (PR-AUC within the segment):

{md_table(['Segment', 'Orders', 'PR-AUC'], pay_rows)}
## Limitations
- Only {int(y_can.sum())} cancelled orders in the test set ({pos_min} to {pos_max} per city), so segment figures are noisy.
- The probabilities of the saved logistic regression are used as scores; the threshold depends on the assumed costs (INR {COST_FN:.0f} and INR {COST_FP:.0f}) and must be recomputed if they change.
- Trained on synthetic data; real cancellation behaviour will differ.

## Ethical considerations
The flag triggers a message, not a penalty. Selection rates differ by city (selection ratio {ratio:.2f}, see `reports/partE_serving_and_responsible_ai.md`), which should be
reviewed before any city-specific policy. No identifiers are used or logged. A model file must never be loaded from an untrusted source.
"""
Path("docs/model_card_cancel_risk.md").write_text(cancel_card, encoding="utf-8")

decisions = f"""# Decision records and risk register

## DR-1: exclude `prep_time_min`, keep `rider_load`
**Context.** The ETA model is queried when the order is placed. The realised kitchen preparation time is known only after the food is cooked; the rider load is known to dispatch at that moment.
**Decision.** `prep_time_min` is excluded (the restaurant's typical `avg_prep_min` is used instead); `rider_load` is a model input and the API accepts it.
**Consequence.** No leakage from the future, at the cost of some accuracy. If dispatch cannot provide `rider_load` at serving time, drop it from `NUMERIC_FEATURES` and retrain.

## DR-2: serve the simple regularised linear ETA model
**Context.** Four linear models and several tree models were within 0.004 minutes of each other in cross-validation (fold standard deviation about 0.17).
**Decision.** Serve the model with the lowest cross-validated RMSE ({final['run_id']}, {type(eta_pipe.steps[-1][1]).__name__}); test RMSE {eta_overall[0]:.2f} min against a baseline of {baseline_rmse:.2f}.
**Consequence.** A model of a few kilobytes that is easy to explain and fast; if the data become non-linear, revisit the tree models.

## DR-3: cost-based threshold and the logistic regression for cancel risk
**Context.** About 1 order in 15 is cancelled; a missed cancellation costs INR {COST_FN:.0f} and a false alarm INR {COST_FP:.0f}.
**Decision.** Flag at probability {threshold:.2f}, chosen on out-of-fold training predictions, and serve the logistic regression rather than the neural network (higher PR-AUC and lower cost on the test set).
**Consequence.** Cost of INR {cost_flag:,.0f} per 1,000 orders against INR {cost_none:,.0f} with no flagging; the threshold must be recomputed if the cost assumptions change.

## DR-4: no identifiers in prediction logs
**Context.** Logs are the easiest place for personal data to accumulate.
**Decision.** The logger writes only timestamp, endpoint, model version, status, prediction, confidence and latency; request bodies are never read by the logging code.
**Consequence.** Safe to retain and share for monitoring; individual predictions cannot be traced to a customer, which also limits debugging.

## DR-5: serving never falls back to stubs
**Context.** The offline stubs exist for tests only.
**Decision.** The service sets `PARTD_BACKEND=real`; if the Chroma store or the models are unavailable, `/support/ask` returns the refusal string with `refused: true`.
**Consequence.** A degraded service is visible rather than silently answering from a stub.

## DR-6: pin the environment to Python 3.12
**Context.** The models are pickles, which are tied to library versions; several pinned packages no longer support Python 3.11.
**Decision.** `requirements.txt` is pinned and the Docker image uses `python:3.12-slim`; the models are trained in an environment built from the same file.
**Consequence.** Reproducible loading; upgrades require retraining and re-running the gates.

## Risk register
{md_table(['ID', 'Risk', 'Likelihood', 'Impact', 'Mitigation or monitor'], [
    ('R1', 'Input drift (for example longer distances, more rain)', 'Medium', 'High', 'PSI and KS monitoring, retraining rule, release gates'),
    ('R2', '`rider_load` not available at serving time', 'Medium', 'Medium', 'Optional field (imputed); drop the feature and retrain if unavailable'),
    ('R3', 'ETA unreliable when distance is missing', 'Medium', 'Medium', 'Show a wider range or obtain the distance first'),
    ('R4', 'Cancel-risk threshold stale after a cost or base-rate change', 'Medium', 'Medium', 'Recompute the cost sweep; model gate'),
    ('R5', 'Support assistant invents a policy', 'Medium', 'High', 'Threshold guard, grounded prompt, refusal text, output guard, judge evaluation'),
    ('R6', 'Prompt injection or abusive messages', 'High', 'Medium', 'Two-level input guard, harmful-content policy, refusal'),
    ('R7', 'Personal data leaks through logs or answers', 'Low', 'High', 'Fixed log fields, output guard masking, no identifiers stored'),
    ('R8', 'Uneven errors across cities', 'Medium', 'Medium', 'Per-city fairness report; review before city-specific policy'),
    ('R9', 'Malicious pickle file', 'Low', 'High', 'Load model files only from the trusted `models/` folder in the image'),
    ('R10', 'Chroma store or models missing in the container', 'Medium', 'Low', '`/support/ask` refuses; rebuild with `scripts/partD_build_index.py`')])}"""
Path("docs/decisions.md").write_text(decisions, encoding="utf-8")

print(f"Drift: unshifted max PSI {ta['psi'].max():.4f}; shifted distance_km PSI {float(tb.loc[tb['feature'] == 'distance_km', 'psi'].iloc[0]):.3f}, weather PSI {float(tb.loc[tb['feature'] == 'weather', 'psi'].iloc[0]):.3f}")
print(f"Fairness: demographic parity difference {dpd:.3f}, equal-opportunity difference {eod:.3f}, selection ratio {ratio:.3f}")
print(f"Oversight bands: thresholds {t_low:.2f} / {t_high:.2f}; orders per 1,000: " + ", ".join(f"{r[0]} {r[3]}" for r in band_rows))
print("Wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md")