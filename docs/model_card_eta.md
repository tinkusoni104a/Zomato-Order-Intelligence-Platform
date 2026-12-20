# Model card: ETA regression

## Intended use
Estimate the delivery time (minutes) shown to a customer when an order is placed. Intended for display as an estimate (ideally a range), not for rider
pay, penalties or performance management.

## Model
`Lasso` in a scikit-learn pipeline whose first step is `build_features` (restaurant join, hour and peak flag, cyclical hour,
restaurant frequency encoding, interactions, distance band), then imputation, scaling and one-hot encoding. Chosen by cross-validated RMSE
(run FINAL in `experiments/experiment_log.csv`, FINAL row). Model file about 3.8 KB.

## Training data
`data/train.csv`: 9,568 synthetic orders (January to April 2026, five cities, 240 restaurants); the test set has 2,392 orders.
`prep_time_min` is excluded (not known when the estimate is shown); `rider_load` is kept on the assumption that dispatch can supply it.

## Metrics (test set)
| Metric | Value |
|---|---|
| RMSE | 5.575 min |
| MAE | 4.156 min |
| R-squared | 0.8571 |
| Baseline RMSE (training mean) | 14.750 min |
| Reduction vs baseline | 62.2% |

By segment:

| Segment | Orders | RMSE (min) |
|---|---|---|
| city Bengaluru | 518 | 5.32 |
| city Delhi | 450 | 5.43 |
| city Hyderabad | 426 | 5.43 |
| city Mumbai | 525 | 5.42 |
| city Pune | 473 | 6.24 |
| distance short | 943 | 4.35 |
| distance medium | 869 | 4.94 |
| distance long | 489 | 5.94 |
| distance missing | 91 | 14.08 |

## Limitations
- Least reliable when `distance_km` is unknown: RMSE 14.1 min on 91 test orders, because the pipeline can only fill in a typical distance.
- Error spread grows with distance (see the table); show a range for long trips.
- Trained on four months of synthetic data from five cities; it cannot anticipate holidays, new cities or road closures, and it needs monitoring for drift (`mlops/drift.py`).

## Ethical considerations
The model uses no personal identifiers. Errors are not evenly spread across cities and distances (table above); a systematically optimistic estimate in one area would
disappoint those customers more often. Do not use the output to evaluate riders. A model file must never be loaded from an untrusted source (pickle).
