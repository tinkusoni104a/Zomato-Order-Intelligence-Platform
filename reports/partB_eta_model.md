# Part B, Stage 1: delivery-time (ETA) model

Environment: scikit-learn 1.5.1, XGBoost 2.1.1, pandas 2.2.2. Training rows 9,568, test rows 2,392. data/train.csv SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.

## 1. Problem framing

**Business brief:** show customers a delivery time they can trust.

| Item | Definition |
|---|---|
| Target | `delivery_time_min` (minutes from order to delivery) |
| Problem type | Supervised regression |
| Success metric | RMSE in minutes (penalises large misses, which hurt trust most) |
| Baseline | Predict the training-set mean delivery time for every order |
| Baseline test RMSE (reporting figure only) | 14.750 min |
| Success criterion | Final test RMSE at most 70% of baseline, that is <= 10.325 min (a reduction of at least 30%) |


## 2. Features, rank check and leakage register

`build_features(df, freq_counts)` (in `src/features.py`) joins `restaurants.csv`, extracts the hour and a peak flag (19 to 21 inclusive), encodes the hour with sine and cosine, frequency-encodes `restaurant_id` from the training-set counts (unseen id gives 0), and creates the interactions `distance_x_rain` and `rider_load_x_peak` and the binned `distance_band` (short < 3 km, medium 3 to < 6 km, long >= 6 km). It is the first step of every pipeline, as `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, followed by median imputation, scaling and one-hot encoding fitted on training data only. The restaurant counts use no target, so computing them once on the whole training set is acceptable and they travel inside the pickled pipeline. Linear-family models use `OneHotEncoder(drop="first", handle_unknown="ignore")`; tree models keep the full one-hot encoding.

**Rank check (linear-family design matrix with an intercept column):** rank = 33, columns = 33. Equal, so the matrix has full column rank and the coefficients are identifiable.

### Leakage register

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
| delivery_time_min | excluded (target) | This is the target of Stage 1. |
| cancelled | excluded | Outcome recorded after the order; also the Stage 2 target. |
| refund_issued | excluded | Recorded after the order outcome and equal to 1 for every cancelled order, so it would leak the outcome. |
| is_value_outlier | excluded | Part A diagnostic flag derived from order_value_inr; adds nothing the value itself does not already carry. |

**Availability decision:** `prep_time_min` is excluded (realised kitchen time is unknown when the estimate is shown) and `rider_load` is kept (the dispatch system knows the rider pool's load when it computes the estimate). The serving feature list in Part E follows this.


## 3. Linear and distance-based models

k-nearest-neighbours regressor on scaled features; k from the odd values 3 to 31 by 5-fold cross-validation (shuffle, seed 42) on the training set:

| k | mean CV RMSE (min) | std |
|---|---|---|
| 3 | 7.9719 | 0.2265 |
| 5 | 7.5680 | 0.2226 |
| 7 | 7.3807 | 0.2642 |
| 9 | 7.3019 | 0.2499 |
| 11 | 7.2505 | 0.2587 |
| 13 | 7.2316 | 0.2603 |
| 15 | 7.2366 | 0.2647 |
| 17 | 7.2494 | 0.2680 |
| 19 | 7.2727 | 0.2518 |
| 21 | 7.2760 | 0.2560 |
| 23 | 7.2958 | 0.2534 |
| 25 | 7.3112 | 0.2463 |
| 27 | 7.3338 | 0.2497 |
| 29 | 7.3538 | 0.2458 |
| 31 | 7.3731 | 0.2448 |

Chosen k = **13** (CV RMSE 7.2316).

Three largest linear-regression coefficients (by absolute value):

| Feature | Coefficient | Meaning in minutes |
|---|---|---|
| cat__weather_heavy_rain | +13.877 | `weather` = heavy_rain versus the baseline category `clear` changes the ETA by +13.88 min |
| num__distance_km | +11.011 | a one-standard-deviation increase in `distance_km` (2.71 units) changes the ETA by +11.01 min (+4.061 min per unit) |
| cat__weather_rain | +5.899 | `weather` = rain versus the baseline category `clear` changes the ETA by +5.90 min |


## 4. Regularisation

Penalty strength chosen by 5-fold cross-validation over logarithmic grids (11, 9 and 9 x 3 values):

**Ridge** (alpha grid 0.01 to 1000):

| alpha | mean CV RMSE |
|---|---|
| 0.01 | 5.4077 |
| 0.03162 | 5.4077 |
| 0.1 | 5.4077 |
| 0.3162 | 5.4077 |
| 1 | 5.4077 |
| 3.162 | 5.4077 |
| 10 | 5.4087 |
| 31.62 | 5.4185 |
| 100 | 5.4744 |
| 316.2 | 5.6352 |
| 1000 | 5.9289 |

**Lasso** (alpha grid 0.001 to 10):

| alpha | mean CV RMSE |
|---|---|
| 0.001 | 5.4069 |
| 0.003162 | 5.4059 |
| 0.01 | 5.4047 |
| 0.03162 | 5.4111 |
| 0.1 | 5.4662 |
| 0.3162 | 5.8918 |
| 1 | 6.3107 |
| 3.162 | 8.5509 |
| 10 | 13.5031 |

**ElasticNet** (alpha grid 0.001 to 10 x l1_ratio 0.2, 0.5, 0.8):

| alpha | l1_ratio | mean CV RMSE |
|---|---|---|
| 0.001 | 0.2 | 5.4079 |
| 0.001 | 0.5 | 5.4074 |
| 0.001 | 0.8 | 5.4071 |
| 0.003162 | 0.2 | 5.4117 |
| 0.003162 | 0.5 | 5.4086 |
| 0.003162 | 0.8 | 5.4065 |
| 0.01 | 0.2 | 5.4408 |
| 0.01 | 0.5 | 5.4231 |
| 0.01 | 0.8 | 5.4094 |
| 0.03162 | 0.2 | 5.5561 |
| 0.03162 | 0.5 | 5.5021 |
| 0.03162 | 0.8 | 5.4424 |
| 0.1 | 0.2 | 5.7929 |
| 0.1 | 0.5 | 5.7147 |
| 0.1 | 0.8 | 5.6020 |
| 0.3162 | 0.2 | 6.3264 |
| 0.3162 | 0.5 | 6.1376 |
| 0.3162 | 0.8 | 5.9799 |
| 1 | 0.2 | 7.9846 |
| 1 | 0.5 | 7.4329 |
| 1 | 0.8 | 6.7564 |
| 3.162 | 0.2 | 10.9208 |
| 3.162 | 0.5 | 10.5190 |
| 3.162 | 0.8 | 9.7170 |
| 10 | 0.2 | 13.3481 |
| 10 | 0.5 | 13.6343 |
| 10 | 0.8 | 13.6920 |

| Model | Chosen strength | CV RMSE |
|---|---|---|
| Ridge | alpha = 1 | 5.4077 |
| Lasso | alpha = 0.01 | 5.4047 |
| ElasticNet | alpha = 0.003162, l1_ratio = 0.8 | 5.4065 |

At the chosen alpha, Lasso sets **10** of 32 coefficients exactly to zero: `num__items`, `num__rating`, `num__hour_sin`, `num__rest_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed dummy means that category is no different from its baseline category.

Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the optimum of the penalised loss often lands exactly on zero for weak features, whereas the L2 penalty (sum of squares) is smooth there and only shrinks coefficients toward zero without reaching it.


## 5. Tree ensembles

The ETA validation split is defined once (`eta_validation_split`: 80/20 random split of the training set, seed 42) and reused for every `val_rmse`, the random-forest comparison and XGBoost early stopping.

| Random forest (150 trees, min_samples_leaf 10, max_features 0.5) | R-squared |
|---|---|
| Out-of-bag, on the 80% fit part | 0.8380 |
| ETA validation split (other 20%) | 0.8368 |
| Test set (reporting figure only) | 0.8335 |

The out-of-bag and validation R-squared are close (0.0011 apart), so the out-of-bag estimate is a trustworthy stand-in for held-out performance.

**XGBoost** with early stopping (patience 50) on the same validation split: best iteration = **139** (zero-based; 140 trees), validation RMSE 5.4947 min. Early stopping is used only for this fit, never inside a cross-validated estimator.

Five most important random-forest features:

| Rank | Impurity importance | value | Permutation importance (RMSE increase, min) | value |
|---|---|---|---|---|
| 1 | num__distance_km | 0.4286 | num__distance_km | 5.5648 |
| 2 | cat__distance_band_long | 0.1527 | num__avg_prep_min | 2.7665 |
| 3 | num__avg_prep_min | 0.1226 | num__distance_x_rain | 1.5170 |
| 4 | num__distance_x_rain | 0.0916 | cat__distance_band_long | 0.7787 |
| 5 | cat__distance_band_short | 0.0692 | cat__distance_band_short | 0.4210 |

The two rankings can disagree because impurity importance is computed from the training splits and favours features with many split points, while permutation importance measures how much held-out error grows when a feature is shuffled and so shares credit differently between correlated features.


## 6. Validation protocol, tuning and experiment tracking

Protocol: 5-fold cross-validation (shuffle, seed 42) on the training set picks hyper-parameters and the model; the ETA validation split gives `val_rmse` (fit on the other 80%); the test set is used once, for the single chosen model. An exhaustive grid search tuned Ridge, Lasso and ElasticNet, and a randomised search (20 sampled configurations, 5-fold CV) tuned XGBoost. Every run is in `experiments/experiment_log.csv` (27 runs plus one FINAL row; `data_version` is the SHA-256 of `data/train.csv`).

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| R04 | Lasso | 5.4047 | 0.1678 | 5.4107 |
| R05 | ElasticNet | 5.4065 | 0.1681 | 5.4145 |
| R01 | LinearRegression | 5.4077 | 0.167 | 5.4197 |
| R03 | Ridge | 5.4077 | 0.1673 | 5.4191 |
| R13 | XGBRegressor | 5.5374 | 0.1951 | 5.4919 |
| R09 | XGBRegressor | 5.5441 | 0.2034 | 5.4773 |
| R07 | XGBRegressor | 5.5454 | 0.1873 | 5.4947 |
| R12 | XGBRegressor | 5.5474 | 0.1882 | 5.5035 |

Chosen: **R04** (Lasso), lowest cross-validated RMSE (5.4047). Parameters: `{"alpha": 0.01}`.

**Near-tie:** the runner-up (R05, ElasticNet) is only 0.0018 min behind, far inside one fold standard deviation (0.168 min), so these models are statistically indistinguishable here; the choice follows the stated criterion (lowest cross-validated RMSE). That tree ensembles do not beat the regularised linear models is consistent with a target that is close to linear in distance, weather and rider load.

| Final model on the test set (FINAL row) | Value |
|---|---|
| Test RMSE | 5.575 min |
| Test MAE | 4.156 min |
| Test R-squared | 0.8571 |
| Baseline test RMSE | 14.750 min |
| Reduction versus baseline | 62.2% |
| Success criterion (>= 30% reduction) | **MET** |


## 7. Residual and segment analysis (test set, final model)

Residual = actual minus predicted: mean +0.012 min, standard deviation 5.576 min.

RMSE by city:

| City | Orders | RMSE (min) | Residual SD | Residual mean |
|---|---|---|---|---|
| Bengaluru | 518 | 5.322 | 5.327 | +0.003 |
| Delhi | 450 | 5.427 | 5.430 | +0.195 |
| Hyderabad | 426 | 5.425 | 5.431 | -0.059 |
| Mumbai | 525 | 5.424 | 5.425 | +0.203 |
| Pune | 473 | 6.243 | 6.243 | -0.301 |

RMSE by distance band (cut points 3 km and 6 km; short < 3, medium 3 to < 6, long >= 6). Orders with a missing `distance_km` fall in no band and form a separate row:

| Segment | Orders | RMSE (min) | Residual SD | Residual mean |
|---|---|---|---|---|
| short (< 3 km) | 943 | 4.350 | 4.351 | +0.116 |
| medium (3 to < 6 km) | 869 | 4.942 | 4.944 | -0.082 |
| long (>= 6 km) | 489 | 5.937 | 5.943 | -0.054 |
| distance missing | 91 | 14.079 | 14.156 | +0.183 |

Residual standard deviation by band: short 4.35, medium 4.94, long 5.94 min. The spread of errors **widens with distance**, so the estimate should be shown as a range that gets wider for long trips rather than as one exact number.

**In business terms:** a typical estimate is off by about 4.2 minutes (mean absolute error), and the RMSE of 5.6 minutes means that occasional misses are larger.

Orders with no known distance are the weak spot (RMSE 14.1 min, about 2.5 times the overall error) because the pipeline can only fill in a typical distance; such orders should show a wider range, or the distance should be obtained before the estimate is displayed.

**Limitations:** the model is least reliable for the *missing distance* segment (RMSE 14.1 min versus 5.6 overall), and it is trained on four months of synthetic data from five cities, so it cannot anticipate events outside that range. It also assumes `rider_load` is available when the estimate is produced.


## 8. Artefact

| Item | Value |
|---|---|
| File | `models/eta_pipeline.joblib` |
| Size | 3.8 KB (0.004 MB; limit 25 MB) |
| SHA-256 | `1550866c7fd21d33a85cdb223ac93a6e261844561c8e3385707ad5aa8f8f6b51` |
| Check | reloaded and used to predict five rows of `data/test.csv` |

**Security:** a joblib/pickle model file can run arbitrary code when loaded, so never load a model file from an untrusted source.

