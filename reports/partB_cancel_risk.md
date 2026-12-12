# Part B, Stage 2: cancellation-risk classifier

Environment: scikit-learn 1.5.1, XGBoost 2.1.1, SHAP 0.46.0. Costs: false negative INR 120, false positive INR 15.

## 9. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled).

| Set | Orders | Cancelled (1) | Completed (0) | Positive rate |
|---|---|---|---|---|
| train | 9,568 | 626 | 8,942 | 6.54% |
| test | 2,392 | 157 | 2,235 | 6.56% |

| Reference point | Value |
|---|---|
| Accuracy of a 'never cancelled' dummy classifier (test) | 0.9344 |
| Precision-recall AUC of a no-skill classifier (equals the positive rate, test) | 0.0656 |

Accuracy is a poor headline metric because a model that never flags anything already scores 93.4% while catching no cancellations, and ROC-AUC is flattered by the huge number of easy negatives. Precision-recall AUC ignores true negatives and measures how well the rare positives are ranked and how pure the flagged list is, which is what the operations team cares about.


## 10. Leakage audit with evidence

| Plain logistic regression (test set, reporting figure) | ROC-AUC |
|---|---|
| With `refund_issued` and `delivery_time_min` as features | 0.9981 |
| Without them (order-time features only) | 0.8066 |

`refund_issued` is recorded after the order outcome (it is 1 for every cancelled order), and `delivery_time_min` only exists once the order has been delivered, so neither is known when a cancellation must be predicted. The near-perfect AUC is the symptom of leakage, not of skill. Both are removed and the leak-free feature set from Stage 1 is used from here on.

### Leakage register (Stage 2)

| Column | Decision | Reason |
|---|---|---|
| order_id | excluded | Identifier with no predictive meaning; a model could memorise it. |
| customer_id | excluded | Identifier; Part C builds customer-level features separately. |
| restaurant_id | replaced | Not used raw; its training-set order count (rest_freq) and the joined restaurant attributes are used instead. |
| order_ts | replaced | Replaced by hour, peak flag and sine/cosine of the hour. |
| city | kept | Known when the order is placed. |
| items | kept | Known when the order is placed. |
| order_value_inr | kept | Known at checkout. |
| distance_km | kept | Restaurant-to-customer distance is known from the two addresses. |
| prep_time_min | excluded | The realised kitchen preparation time is only known after the food has been cooked, which is after the estimate is shown (and for cancelled orders may never exist). The restaurant's typical prep time (avg_prep_min) is known in advance and is used instead. |
| rider_load | kept | Assumption: the dispatch system knows how many orders the rider pool already carries at the moment it computes the estimate, so it can be supplied at serving time. If dispatch cannot provide it then, drop it from NUMERIC_FEATURES. |
| weather | kept | Observed or forecast at order time. |
| payment_mode | kept | Chosen at checkout. |
| promo_used | kept | Applied at checkout. |
| delivery_time_min | excluded | Only exists after delivery, so it is unavailable at order time; it also differs for cancelled orders (Stage 1 target). |
| cancelled | excluded (target) | This is the target of Stage 2. |
| refund_issued | excluded | Recorded after the order outcome and equal to 1 for every cancelled order, so it leaks the target. |
| is_value_outlier | excluded | Part A diagnostic flag derived from order_value_inr; adds nothing the value itself does not already carry. |

**Availability decision (same as Stage 1):** `prep_time_min` is excluded and `rider_load` is kept; the order-time reasoning is unchanged.


## 11. Logistic regression

**Default** at the default 0.5 threshold:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2,228 | 7 |
| actual 1 | 144 | 13 |

| Metric | Confusion-matrix cells (by hand) | Library |
|---|---|---|
| Precision | 0.6500 | 0.6500 |
| Recall | 0.0828 | 0.0828 |
| F1 | 0.1469 | 0.1469 |

**Class weights (balanced)** at the default 0.5 threshold:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1,641 | 594 |
| actual 1 | 43 | 114 |

| Metric | Confusion-matrix cells (by hand) | Library |
|---|---|---|
| Precision | 0.1610 | 0.1610 |
| Recall | 0.7261 | 0.7261 |
| F1 | 0.2636 | 0.2636 |

The hand-computed precision, recall and F1 equal the library values to 1e-12 (asserted).

Class predictions versus predicted probabilities for the five test orders with the highest default-model risk. A class prediction is just the probability compared with a threshold:

| order_id | actual | P(cancel), default | class at 0.5 | P(cancel), balanced | class at 0.5 |
|---|---|---|---|---|---|
| 108498 | 1 | 0.831 | 1 | 0.986 | 1 |
| 108013 | 1 | 0.757 | 1 | 0.975 | 1 |
| 106784 | 1 | 0.740 | 1 | 0.976 | 1 |
| 107570 | 1 | 0.735 | 1 | 0.979 | 1 |
| 105510 | 1 | 0.688 | 1 | 0.972 | 1 |


## 12. Resampling inside the validation loop

Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`), the same folds for every approach. Approach (c) is an `imblearn.pipeline.Pipeline([features, prep, SMOTE, LogisticRegression])`: the sampler is applied only when the pipeline is fitted, that is to the training part of each fold; the validation fold and the test set are never oversampled. SMOTE here runs on the encoded feature matrix, so synthetic rows can carry fractional dummy values. Approach (e) uses `scale_pos_weight = 14.28` (negatives divided by positives in the training labels).

| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold std |
|---|---|---|---|---|---|---|
| (a) Logistic regression, default | 0.5067 | 0.0543 | 0.0976 | 0.2632 | 0.7789 | 0.0332 |
| (b) Logistic regression, class weights | 0.1531 | 0.6902 | 0.2505 | 0.2513 | 0.7759 | 0.0280 |
| (c) Logistic regression + SMOTE (inside folds) | 0.1558 | 0.6950 | 0.2545 | 0.2513 | 0.7737 | 0.0273 |
| (d) Random forest, class weights | 0.3834 | 0.1774 | 0.2421 | 0.2531 | 0.7731 | 0.0374 |
| (e) XGBoost, scale_pos_weight | 0.1865 | 0.5112 | 0.2731 | 0.2445 | 0.7619 | 0.0273 |

Best by mean cross-validated PR-AUC: **(a) Logistic regression, default** (0.2632).

**Near-tie, reported honestly:** the runner-up ((d) Random forest, class weights, 0.2531) is only 0.0100 behind, less than one fold standard deviation (0.0332); the pick still follows the stated criterion (highest mean PR-AUC).


## 13. Interpretable tree and pruning

| Decision tree (Gini) | Train PR-AUC | Test PR-AUC | Train-test gap |
|---|---|---|---|
| No depth limit | 1.0000 | 0.0877 | 0.9123 |
| Pruned (max_depth = 4, min_samples_leaf = 50) | 0.2033 | 0.2041 | -0.0008 |

Pruning (chosen by 5-fold CV PR-AUC) shrinks the train-test gap from 0.9123 to -0.0008: the unlimited tree memorises the training set, the pruned tree generalises.

Root-node Gini impurity by hand, 1 - sum(p_k^2) = **0.1222916096**; library root impurity = **0.1222916096**; equal to within 1e-9 (asserted).

Rules of the pruned tree (depth at most 4; features are in original units, `weights` are [completed, cancelled] training orders in each leaf):

```text
|--- num__distance_km <= 8.27
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 1073.50
|   |   |   |--- num__rider_load <= 2.50
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- num__rider_load >  2.50
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- num__order_value_inr >  1073.50
|   |   |   |--- num__rider_load <= 3.50
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- num__rider_load >  3.50
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 4.50
|   |   |   |--- num__order_value_inr <= 1150.00
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- num__order_value_inr >  1150.00
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- num__rider_load >  4.50
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- num__distance_km >  8.27
|   |--- num__rider_load <= 2.50
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= 1013.50
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- num__order_value_inr >  1013.50
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- num__rider_load >  2.50
|   |   |--- num__order_value_inr <= 580.50
|   |   |   |--- num__avg_prep_min <= 18.45
|   |   |   |   |--- weights: [39.00, 11.00] class: 0
|   |   |   |--- num__avg_prep_min >  18.45
|   |   |   |   |--- weights: [44.00, 6.00] class: 0
|   |   |--- num__order_value_inr >  580.50
|   |   |   |--- num__hour <= 14.50
|   |   |   |   |--- weights: [40.00, 13.00] class: 0
|   |   |   |--- num__hour >  14.50
|   |   |   |   |--- weights: [63.00, 45.00] class: 0
```


## 14. Threshold tuning by business cost

Model: **(a) Logistic regression, default**. Out-of-fold predicted probabilities on the training set (the same 5 stratified folds) were swept from 0.05 to 0.95 in steps of 0.01; cost = (120 x FN + 15 x FP) / orders x 1000, in INR per 1,000 orders. The threshold is chosen on training out-of-fold predictions only.

| Threshold | Out-of-fold cost (INR per 1,000 orders) |
|---|---|
| 0.05 | 6,951.3 |
| 0.10 | 5,684.6 |
| 0.15 | 5,882.1 |
| 0.20 | 6,222.3 |
| 0.25 | 6,444.9 |
| 0.30 | 6,711.4 |
| 0.35 | 6,965.4 |
| 0.40 | 7,175.5 |
| 0.45 | 7,289.9 |
| 0.50 | 7,482.8 |
| 0.55 | 7,628.6 |
| 0.60 | 7,685.0 |
| 0.65 | 7,763.4 |
| 0.70 | 7,794.7 |
| 0.75 | 7,807.3 |
| 0.80 | 7,815.1 |
| 0.85 | 7,813.5 |
| 0.90 | 7,826.1 |
| 0.95 | 7,851.2 |

Lowest cost at **threshold 0.10** (5,684.6 INR per 1,000 orders out-of-fold).

| Test set | At chosen threshold 0.10 | At 0.5 |
|---|---|---|
| Cost (INR per 1,000 orders) | 5,336.5 | 7,268.0 |
| Recall | 0.5924 | 0.0828 |
| Precision | 0.2153 | 0.6500 |
| F1 | 0.3158 | 0.1469 |
| Orders flagged | 432 | 20 |

Confusion matrix on the test set at threshold 0.10:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1,896 | 339 |
| actual 1 | 64 | 93 |

Confusion matrix on the test set at 0.5:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2,228 | 7 |
| actual 1 | 144 | 13 |

For context on the test set: flagging nobody costs 7,876.3 and flagging everybody costs 14,015.5 INR per 1,000 orders.


## 15. Explanation with SHAP

TreeExplainer on the XGBoost model (fitted here because it is not the best approach). SHAP values are in log-odds (raw margin) units.

Global importance, five features with the highest mean absolute SHAP value:

| Rank | Feature | Mean |SHAP| |
|---|---|---|
| 1 | num__rider_load | 0.5301 |
| 2 | num__order_value_inr | 0.4933 |
| 3 | num__distance_km | 0.4714 |
| 4 | cat__payment_mode_cod | 0.4336 |
| 5 | num__promo_used | 0.2570 |

The class-weighted XGBoost inflates probabilities (median score 21.3% against a true cancellation rate of 6.6%), so read its percentages as risk scores for ranking, not as calibrated probabilities.

Base value (average raw margin): 0.2015. Local explanations for three test orders:

**highest predicted risk** (order_id 106784, P(cancel) = 97.0%, actual = 1):

| Item | Value |
|---|---|
| Base value | +0.2015 |
| Top feature 1: distance_km = 10.8 | +1.1089 |
| Top feature 2: payment_mode_cod = 1 | +0.6833 |
| Top feature 3: rider_load = 4 | +0.5005 |
| Sum of all SHAP values | +3.2795 |
| Base + sum | +3.4810 |
| Model raw output (margin) | +3.4810 |

In plain words: the model gives this order a cancellation-risk score of 97.0% (the typical order scores 21.3%); the main drivers are distance_km = 10.8 (raises the risk), payment_mode_cod = 1 (raises the risk), rider_load = 4 (raises the risk).

**near the median risk** (order_id 106321, P(cancel) = 21.3%, actual = 0):

| Item | Value |
|---|---|
| Base value | +0.2015 |
| Top feature 1: avg_prep_min = 27.6 | -0.8780 |
| Top feature 2: payment_mode_cod = 1 | +0.7595 |
| Top feature 3: distance_km = 1.9 | -0.7331 |
| Sum of all SHAP values | -1.5101 |
| Base + sum | -1.3086 |
| Model raw output (margin) | -1.3087 |

In plain words: the model gives this order a cancellation-risk score of 21.3% (the typical order scores 21.3%); the main drivers are avg_prep_min = 27.6 (lowers the risk), payment_mode_cod = 1 (raises the risk), distance_km = 1.9 (lowers the risk).

**lowest predicted risk** (order_id 100533, P(cancel) = 0.5%, actual = 0):

| Item | Value |
|---|---|
| Base value | +0.2015 |
| Top feature 1: order_value_inr = 124 | -1.7473 |
| Top feature 2: distance_km = 1.93 | -0.9814 |
| Top feature 3: rider_load = 0 | -0.9400 |
| Sum of all SHAP values | -5.5834 |
| Base + sum | -5.3820 |
| Model raw output (margin) | -5.3820 |

In plain words: the model gives this order a cancellation-risk score of 0.5% (the typical order scores 21.3%); the main drivers are order_value_inr = 124 (lowers the risk), distance_km = 1.93 (lowers the risk), rider_load = 0 (lowers the risk).

Additivity (base value + sum of SHAP values = raw model margin) was asserted to within 1e-4 for all three orders.


## 16. Artefacts

| File | Detail |
|---|---|
| `models/cancel_pipeline.joblib` | 3.9 KB (0.004 MB; limit 25 MB), SHA-256 `64d54a383c22d989405522418b15ac071707e390f1373cf7c7b65f0bed0e9b72`; (a) Logistic regression, default, `build_features` is the first step |
| `models/cancel_threshold.json` | threshold 0.10 |

A model file can run arbitrary code when loaded: never load one from an untrusted source.

