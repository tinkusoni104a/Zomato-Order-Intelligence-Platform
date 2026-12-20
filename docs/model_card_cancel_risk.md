# Model card: cancellation risk

## Intended use
Rank orders by the probability of cancellation at order time so that operations can send a proactive confirmation message (and, for the highest-risk orders,
make a human call). It must not be used to refuse service, require prepayment or penalise a customer.

## Model
`LogisticRegression` in a pipeline that starts with `build_features` (drop-first one-hot encoding). It was chosen among five approaches by
cross-validated precision-recall AUC (Part B Stage 2); the decision threshold 0.10 was chosen on out-of-fold training predictions from the cost sweep
(false negative INR 120, false positive INR 15).

## Training data
`data/train.csv`: 9,568 synthetic orders, cancellation rate 6.54% (test 6.56%). `refund_issued` and `delivery_time_min`
are excluded as leakage (a model that used them reaches ROC-AUC 0.998 on the test set); `prep_time_min` is excluded for availability.

## Metrics (test set)
| Metric | Value |
|---|---|
| Precision-recall AUC | 0.3327 |
| No-skill PR-AUC (positive rate) | 0.0656 |
| ROC-AUC | 0.8023 |
| Recall at threshold 0.10 | 0.592 |
| Precision at threshold 0.10 | 0.215 |
| Orders flagged | 432 of 2,392 |
| Cost, INR per 1,000 orders (at threshold) | 5,337 |
| Cost if nobody is flagged | 7,876 |

By city (recall and precision at the threshold):

| City | Orders | Cancelled | Recall | Precision |
|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.576 | 0.196 |
| Delhi | 450 | 25 | 0.520 | 0.194 |
| Hyderabad | 426 | 29 | 0.690 | 0.260 |
| Mumbai | 525 | 29 | 0.655 | 0.164 |
| Pune | 473 | 41 | 0.537 | 0.293 |

By payment mode (PR-AUC within the segment):

| Segment | Orders | PR-AUC |
|---|---|---|
| payment card | 466 | 0.190 |
| payment cod | 482 | 0.489 |
| payment upi | 1227 | 0.261 |
| payment wallet | 217 | 0.153 |

## Limitations
- Only 157 cancelled orders in the test set (25 to 41 per city), so segment figures are noisy.
- The probabilities of the saved logistic regression are used as scores; the threshold depends on the assumed costs (INR 120 and INR 15) and must be recomputed if they change.
- Trained on synthetic data; real cancellation behaviour will differ.

## Ethical considerations
The flag triggers a message, not a penalty. Selection rates differ by city (selection ratio 0.67, see `reports/partE_serving_and_responsible_ai.md`), which should be
reviewed before any city-specific policy. No identifiers are used or logged. A model file must never be loaded from an untrusted source.
