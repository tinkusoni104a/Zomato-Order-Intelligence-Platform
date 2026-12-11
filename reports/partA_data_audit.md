# Part A: data audit

## Cleaning log

| Step | Rows | Missing cells | Note |
|---|---:|---:|---|
| 0. Raw file as loaded | 12,400 | 1,245 |  |
| 1. Remove exact duplicates | 12,000 | 1,200 | -400 rows, -45 missing |
| 2. Standardise strings | 12,000 | 1,440 | +240 missing |
| 3. Correct types | 12,000 | 1,440 | no change |
| 4. Remove impossible values | 11,960 | 1,437 | -40 rows, -3 missing |
| Split: train (80%, seed 42, stratified on cancelled) | 9,568 | 1,148 | cancel rate 6.54% |
| Split: test (20%) | 2,392 | 289 | cancel rate 6.56% |
| Outlier flag: train | 9,568 | 1,148 | 124 flagged (1.30%), kept; IQR fences -589.0 to 2,059.0 |
| Outlier flag: test | 2,392 | 289 | 30 flagged (1.25%), kept; train fences |
| Imputation: train | 9,568 | 0 | medians (numeric) and mode (weather) from train |
| Imputation: test | 2,392 | 0 | train medians and mode applied |

## Training-only statistics

The split (seed 42, stratified on `cancelled`) happens before any statistic. The IQR fences, imputation values, skewness, correlations and hypothesis tests below come from the training set only; `data/test.csv` and `data/test_imputed.csv` were never used to learn anything.

| Item | Value (learned on train) |
|---|---|
| order_value_inr IQR fences | -589.00 to 2,059.00 |
| Imputation value: distance_km | 3.56 |
| Imputation value: prep_time_min | 18.2 |
| Imputation value: rider_load | 2.0 |
| Imputation value: weather | clear |

| Set | Rows | Flagged is_value_outlier | Share |
|---|---|---|---|
| train | 9,568 | 124 | 1.30% |
| test | 2,392 | 30 | 1.25% |


## Merged training table (imputed train + restaurants + customers)

Left joins with `indicator`: no row is `left_only` in `_merge_restaurant` or `_merge_customer` (9,568 rows).

### Delivery time, orders and cancellation rate by city and weather

| city | weather | mean delivery (min) | orders | cancel rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.1643 |
| Bengaluru | rain | 57.988 | 420 | 0.0524 |
| Delhi | clear | 51.388 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.714 | 149 | 0.1342 |
| Delhi | rain | 57.213 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.1176 |
| Hyderabad | rain | 56.650 | 365 | 0.0630 |
| Mumbai | clear | 51.495 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.1344 |
| Mumbai | rain | 58.150 | 431 | 0.0742 |
| Pune | clear | 51.621 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.694 | 162 | 0.1605 |
| Pune | rain | 57.215 | 428 | 0.0561 |

### Share of orders with delivery_time_min above 60, by city

| city | % above 60 min |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |


## NumPy check

Boolean masks and axis operations (no row loops) recompute both pandas tables.

| Quantity | Max absolute difference vs pandas | Tolerance |
|---|---|---|
| % above 60 min per city (5 values) | 0.000e+00 | 1e-6 |
| Mean delivery time, city x weather (5 x 3) | 1.066e-13 | 1e-6 |

5 x 3 matrix of mean delivery time (rows = city, columns = weather):

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.683 | 65.616 | 57.988 |
| Delhi | 51.388 | 64.714 | 57.213 |
| Hyderabad | 51.418 | 65.839 | 56.650 |
| Mumbai | 51.495 | 64.611 | 58.150 |
| Pune | 51.621 | 67.694 | 57.215 |


## Exploratory analysis (training set)

### Skewness before and after log1p transform

| Column | Skewness (raw) | Skewness (log1p) |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.578 | 0.674 |

### Three features most correlated with delivery_time_min (Pearson)

IDs and the outcome columns `cancelled` and `refund_issued` are excluded.

| Feature | Correlation |
|---|---|
| distance_km | +0.7820 |
| prep_time_min | +0.3703 |
| avg_prep_min | +0.3310 |

### Data-quality table

Counts are on the raw file after exact-duplicate removal (12,000 unique orders), so they tie to the cleaning log (timeliness is checked on the cleaned data).

| Dimension | Defect found | Rows affected | Fixed by |
|---|---|---|---|
| Accuracy | impossible item counts (25) and negative distances (15) | 40 | Cleaning step 4 |
| Completeness | 1,200 empty cells plus 240 cells with the text NA (distance_km, prep_time_min, rider_load, weather) | 1,382 rows (1,440 cells) | Cleaning step 2 turns NA into a true missing value; imputation (task 4) fills the gaps |
| Consistency | two date formats (2,400 day-first), city spelling/case/spaces (1,438), order values stored as text (1,200) | 4,408 | Cleaning steps 2 (city) and 3 (dates, values) |
| Timeliness | timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59 (this also covers any later or future date) | 0 | None needed (task 3 assertion confirms 0 rows) |


## Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: clear vs rain weather (Mann-Whitney U test)

| Field | Value |
|---|---|
| H0 | Delivery times in clear and rain weather come from the same distribution |
| H1 | Delivery times in clear and rain weather come from different distributions |
| U statistic | 5216525.0000 |
| p-value | 3.270e-65 |
| Significance level | 0.05 |
| Shapiro-Wilk, clear (n = 500) | W = 0.9658, p = 2.175e-09 |
| Shapiro-Wilk, rain (n = 500) | W = 0.9823, p = 9.232e-06 |
| Mean delivery, all clear orders | 51.52 min (n = 6,759) |
| Mean delivery, all rain orders | 57.47 min (n = 2,053) |
| Test choice | normality is rejected (Shapiro-Wilk p <= 0.05 in at least one group), so the rank-based Mann-Whitney U test is used |
| Decision | Reject H0 (p = 3.270e-65 < 0.05): rain weather changes delivery times, so ETAs should account for weather |

- **Type I error (test 1):** concluding that rain changes delivery time when it does not, so ETAs get a needless weather buffer.
- **Type II error (test 1):** failing to detect a real rain effect, so ETAs stay too optimistic on rainy days.

### Test 2: delivery time across five cities (Kruskal-Wallis test)

| Field | Value |
|---|---|
| H0 | Delivery times in all five cities come from the same distribution |
| H1 | At least one city's delivery times differ |
| H statistic | 2.9936 |
| p-value | 0.5589 |
| Significance level | 0.05 |
| Test choice | the step 1 normality check argues against ANOVA |
| Decision | Fail to reject H0 (p = 0.5589 >= 0.05): no evidence that delivery time differs by city, so one shared ETA model is reasonable |

### Test 3: payment_mode and cancelled (chi-square test of independence)

| Field | Value |
|---|---|
| H0 | payment_mode and cancelled are independent |
| H1 | payment_mode and cancelled are associated |
| chi-square statistic | 182.2249 |
| p-value | 2.917e-39 |
| Significance level | 0.05 |
| Degrees of freedom | 3 |
| Smallest expected count | 59.67 |
| Decision | Reject H0 (p = 2.917e-39 < 0.05): cancellation rates differ by payment mode |

Observed frequencies:

| payment_mode | not cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | not cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

A significant association does not prove causation: payment mode is correlated with other order features (for example basket value and who chooses cash on delivery), and any of them could be what drives cancellation.

### Test 4: 95% confidence interval for mean delivery_time_min

| Quantity | Value |
|---|---|
| n | 9,568 |
| x-bar | 53.917 min |
| s | 14.557 min |
| Formula | x-bar +/- 1.96 * s / sqrt(n) |
| 95% CI | [53.625, 54.208] min |

Interpretation: if we repeated the sampling many times and built the interval each time, about 95% of those intervals would contain the true mean delivery time; it does not mean there is a 95% probability that the true mean lies inside this one interval.

