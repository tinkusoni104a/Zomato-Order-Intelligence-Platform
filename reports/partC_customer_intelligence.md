# Part C: customer segmentation, anomaly detection and recommendation

## 1. Segmentation: K-Means with K from 2 to 7

The four behavioural columns are standardised (mean 0, standard deviation 1); K-Means uses 10 initialisations and seed 42. Dunn index = minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster, computed from the definition on all 1,800 customers.

| K | Within-cluster sum of squares | WSS drop from K-1 | Dunn index |
|---|---|---|---|
| 2 | 3,587.04 | - | 0.1740 |
| 3 | 900.64 | 2,686.40 (74.9%) | 0.3342 |
| 4 | 811.79 | 88.85 (9.9%) | 0.0108 |
| 5 | 741.75 | 70.04 (8.6%) | 0.0138 |
| 6 | 702.15 | 39.60 (5.3%) | 0.0282 |
| 7 | 667.21 | 34.94 (5.0%) | 0.0282 |

**Reading the elbow:** the WSS falls by 2,686.4 when going to K = 3 but only by 88.9 when adding a further cluster, so the improvement per extra cluster flattens by a factor of 30.2 right after K = 3 (the largest such change in the table).

**Choice: K = 3.** The elbow in WSS points to K = 3. The Dunn index agrees: it is highest at K = 3 (0.3342), against at most 0.1740 for the other values of K, so the clusters at the elbow are also the best separated. The Dunn index depends on just two extreme point pairs (the closest pair across clusters and the widest pair inside a cluster), so it is a noisy separation check; it is used here to confirm that the elbow solution does not separate clusters worse than its neighbours, not to override the elbow.


## 2. Segment profiles (K = 3) and PCA

Means of the original (unscaled) features:

| Segment | Business name | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 (18.8%) | 5.08 | 647.27 | 0.15 | 0.40 | Offer a late-night premium bundle and add rider capacity after 10 pm, with free delivery above INR 600 on late orders. |
| 1 | Occasional light users | 842 (46.8%) | 3.06 | 280.62 | 0.10 | 0.05 | Send a reorder nudge (INR 50 off the next order within 7 days) to lift order frequency. |
| 2 | Promo-driven regulars | 620 (34.4%) | 9.01 | 421.31 | 0.45 | 0.10 | Replace per-order promo codes with a monthly loyalty tier (for example free delivery after the 8th order) to protect margin. |

PCA fitted on the four standardised features:

| Component | Explained variance ratio | Cumulative |
|---|---|---|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The ratios sum to 1.000000 (checked to 1e-6). **3 components** are needed to keep at least 95% of the variance.

Two-dimensional PCA coordinates of each cluster centroid:

| Segment | Business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night big spenders | +1.434 | +2.230 |
| 1 | Occasional light users | -1.511 | +0.040 |
| 2 | Promo-driven regulars | +1.270 | -1.270 |

**Limitation of PCA for these data:** PCA is linear and keeps only directions of large variance, and the first two components retain 93.9% of it, so a 2-D plot hides the other 6.1%. Each component also mixes all four business features, which makes it hard to explain to a marketing team and gives no guarantee that the segments differ along the high-variance directions.


## 3. Anomaly detection, three methods

Cleaned orders, training and test together (11,960 rows); missing numeric values are filled with the median for the isolation forest. Ground truth: `anomaly_truth.csv` (120 injected abnormal baskets present). z-score cut-off: mean + 3 x SD = 9,183 INR (mean 1,019, SD 2,721). IQR fences: -584 to 2,052 INR. Isolation forest on items, order_value_inr, distance_km, prep_time_min, rider_load.

| Method | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| (a) z-score, abs(z) > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment (96 words):** I would deploy the (a) z-score, abs(z) > 3: it has the best F1 in the table (1.000; precision 1.000, recall 1.000). A z-score rule fails when strong skew pushes legitimate large values past the cut-off, and when many extreme values inflate the mean and standard deviation so the cut-off rises above real anomalies (masking). Skewness of order_value_inr is 10.6 (Part A), so strong skew is present; masking is not present: the 120 extremes lift the SD to 2,721, but the cut-off (9,183) stays below the smallest injected basket (14,264), and no ordinary basket crosses it.


## 5. Item-based collaborative filtering

| Matrix | Value |
|---|---|
| Users x restaurants | 3,000 x 80 |
| Observed ratings | 19,694 |
| Sparsity (share of empty cells) | 91.79% |
| Average ratings per user / per restaurant | 6.6 / 246 |

Hold-out: 20% of the ratings at random (seed 42): 15,755 training and 3,939 test ratings. The user means and the item-item cosine similarities (between mean-centred restaurant columns, an unrated entry counting as 0) are fitted on the training ratings only.

**Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the training data that have positive similarity to i, keep the (at most) 10 with the highest similarity (ties by smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). With no positive-similarity neighbour, predict u's mean; with no training rating at all, predict the global training mean.

| Predictor | Test RMSE |
|---|---|
| (i) Global training mean | 1.1751 |
| (ii) Item-based, 10 neighbours | 1.0055 |

The item-based predictor is lower by 0.1697. Reason from the sparsity: with 91.8% of the matrix empty, a user has only 6.6 ratings on average, so the global mean ignores individual taste, but each restaurant has about 246 ratings, so item-item similarities are well estimated and let those few ratings carry over to similar restaurants. 85.2% of the test predictions used neighbours; the rest fell back to the user's mean (573) or the global mean (10).

### Top-5 recommendations (refit on all ratings; restaurants the user already rated are excluded)

**User 1** (7 ratings, values [2, 2, 2, 2, 2, 2, 3], mean 2.143):

| Rank | restaurant_id | Predicted rating |
|---|---|---|
| 1 | 71 | 2.4691 |
| 2 | 58 | 2.3439 |
| 3 | 56 | 2.2886 |
| 4 | 46 | 2.2824 |
| 5 | 6 | 2.2787 |

**User 2** (6 ratings, values [2, 2, 2, 3, 4, 5], mean 3.000):

| Rank | restaurant_id | Predicted rating |
|---|---|---|
| 1 | 42 | 4.7815 |
| 2 | 68 | 4.7236 |
| 3 | 10 | 4.6988 |
| 4 | 8 | 4.6801 |
| 5 | 59 | 4.6446 |

**User 3** (3 ratings, values [2, 2, 4], mean 2.667):

| Rank | restaurant_id | Predicted rating |
|---|---|---|
| 1 | 1 | 4.0000 |
| 2 | 11 | 4.0000 |
| 3 | 12 | 4.0000 |
| 4 | 13 | 4.0000 |
| 5 | 14 | 4.0000 |

All five predictions are tied at 4.0000, so the smaller-restaurant_id rule decides the list. This value is not the user's mean (2.667). It equals the mean plus the largest centred rating (+1.333): the neighbours with positive similarity to these candidates are all restaurants the user rated highest, so the prediction is that rating itself.

