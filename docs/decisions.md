# Decision records and risk register

## DR-1: exclude `prep_time_min`, keep `rider_load`
**Context.** The ETA model is queried when the order is placed. The realised kitchen preparation time is known only after the food is cooked; the rider load is known to dispatch at that moment.
**Decision.** `prep_time_min` is excluded (the restaurant's typical `avg_prep_min` is used instead); `rider_load` is a model input and the API accepts it.
**Consequence.** No leakage from the future, at the cost of some accuracy. If dispatch cannot provide `rider_load` at serving time, drop it from `NUMERIC_FEATURES` and retrain.

## DR-2: serve the simple regularised linear ETA model
**Context.** Four linear models and several tree models were within 0.004 minutes of each other in cross-validation (fold standard deviation about 0.17).
**Decision.** Serve the model with the lowest cross-validated RMSE (FINAL, Lasso); test RMSE 5.58 min against a baseline of 14.75.
**Consequence.** A model of a few kilobytes that is easy to explain and fast; if the data become non-linear, revisit the tree models.

## DR-3: cost-based threshold and the logistic regression for cancel risk
**Context.** About 1 order in 15 is cancelled; a missed cancellation costs INR 120 and a false alarm INR 15.
**Decision.** Flag at probability 0.10, chosen on out-of-fold training predictions, and serve the logistic regression rather than the neural network (higher PR-AUC and lower cost on the test set).
**Consequence.** Cost of INR 5,337 per 1,000 orders against INR 7,876 with no flagging; the threshold must be recomputed if the cost assumptions change.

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
| ID | Risk | Likelihood | Impact | Mitigation or monitor |
|---|---|---|---|---|
| R1 | Input drift (for example longer distances, more rain) | Medium | High | PSI and KS monitoring, retraining rule, release gates |
| R2 | `rider_load` not available at serving time | Medium | Medium | Optional field (imputed); drop the feature and retrain if unavailable |
| R3 | ETA unreliable when distance is missing | Medium | Medium | Show a wider range or obtain the distance first |
| R4 | Cancel-risk threshold stale after a cost or base-rate change | Medium | Medium | Recompute the cost sweep; model gate |
| R5 | Support assistant invents a policy | Medium | High | Threshold guard, grounded prompt, refusal text, output guard, judge evaluation |
| R6 | Prompt injection or abusive messages | High | Medium | Two-level input guard, harmful-content policy, refusal |
| R7 | Personal data leaks through logs or answers | Low | High | Fixed log fields, output guard masking, no identifiers stored |
| R8 | Uneven errors across cities | Medium | Medium | Per-city fairness report; review before city-specific policy |
| R9 | Malicious pickle file | Low | High | Load model files only from the trusted `models/` folder in the image |
| R10 | Chroma store or models missing in the container | Medium | Low | `/support/ask` refuses; rebuild with `scripts/partD_build_index.py` |
