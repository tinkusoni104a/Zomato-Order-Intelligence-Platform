"""Feature engineering and pipeline assembly shared by training (Part B) and serving (Part E).

build_features(df, freq_counts) is ALWAYS the first step of a saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}), so the training
restaurant counts travel inside the pickled pipeline and are never recomputed from new data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = ROOT / "data" / "restaurants.csv"
SEED = 42
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"

NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
    "rating", "avg_prep_min", "price_tier",                      # from restaurants.csv
    "hour", "hour_sin", "hour_cos", "is_peak",                   # from order_ts
    "rest_freq",                                                 # frequency-encoded restaurant_id
    "distance_x_rain", "rider_load_x_peak",                      # interaction features
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
RAIN_INTENSITY = {"clear": 0.0, "rain": 1.0, "heavy_rain": 2.0}
BAND_LABELS = ("short", "medium", "long")   # distance_band cut points: < 3 km, 3 to < 6 km, >= 6 km
BAND_EDGES = (3.0, 6.0)

_restaurants_cache = {}


def load_restaurants() -> pd.DataFrame:
    if "df" not in _restaurants_cache:
        _restaurants_cache["df"] = pd.read_csv(RESTAURANTS_PATH)
    return _restaurants_cache["df"]


def distance_band(distance: pd.Series) -> pd.Series:
    """short (< 3 km), medium (3 to < 6 km), long (>= 6 km); 'missing' when distance is unknown."""
    d = distance.astype(float)
    band = pd.Series(np.where(d < BAND_EDGES[0], BAND_LABELS[0],
                     np.where(d < BAND_EDGES[1], BAND_LABELS[1], BAND_LABELS[2])), index=d.index, dtype=object)
    band[d.isna()] = "missing"
    return band


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Raw order rows -> model features. Uses no target and learns nothing from `df`:
    the only learned quantity, freq_counts, is passed in (computed once on the training set)."""
    rest = load_restaurants()
    out = df.reset_index(drop=True).merge(rest, on="restaurant_id", how="left")   # (a) join restaurants
    out.index = df.index

    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour.astype(float)                                              # (b) hour and peak flag
    is_peak = hour.between(19, 21).astype(float)

    feat = pd.DataFrame(index=out.index)
    for col in ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
                "rating", "avg_prep_min", "price_tier"]:
        feat[col] = out[col].astype(float)
    feat["hour"] = hour
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24)                             # (c) cyclical hour
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    feat["is_peak"] = is_peak
    feat["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)   # (d) 0 if unseen
    rain = out["weather"].astype(object).map(RAIN_INTENSITY).astype(float)
    feat["distance_x_rain"] = feat["distance_km"] * rain                         # (e) interactions
    feat["rider_load_x_peak"] = feat["rider_load"] * is_peak
    for col in ["city", "weather", "payment_mode", "cuisine"]:
        feat[col] = out[col].astype(object)
    feat["distance_band"] = distance_band(out["distance_km"])                    # (e) binned feature
    return feat[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(linear: bool, scale: bool = True) -> ColumnTransformer:
    """Impute, scale numerics, one-hot categoricals; fitted on training data only.
    linear=True uses drop='first' (full column rank next to an intercept)."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), NUMERIC_FEATURES),
                              ("cat", cat, CATEGORICAL_FEATURES)], sparse_threshold=0)


def feature_steps(freq_counts: dict, linear: bool, scale: bool = True) -> list:
    """The first two steps of every pipeline: build_features, then preprocessing."""
    return [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(linear, scale))]


def make_pipeline(model, freq_counts: dict, linear: bool = False, scale: bool = True) -> Pipeline:
    return Pipeline(feature_steps(freq_counts, linear, scale) + [("model", model)])


def eta_validation_split(train: pd.DataFrame):
    """The single ETA validation split: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


# ---------------------------------------------------------------------------------------
# Leakage register (every column of orders.csv, plus the Part A flag)
# ---------------------------------------------------------------------------------------
def leakage_register(stage: str = "eta") -> list[tuple[str, str, str]]:
    """Rows of (column, decision, reason). stage is 'eta' or 'cancel'."""
    eta = stage == "eta"
    rows = [
        ("order_id", "excluded", "Identifier with no predictive meaning; a model could memorise it."),
        ("customer_id", "excluded", "Identifier; Part C builds customer-level features separately."),
        ("restaurant_id", "replaced", "Not used raw; its training-set order count (rest_freq) and the joined "
                                      "restaurant attributes are used instead."),
        ("order_ts", "replaced", "Replaced by hour, peak flag and sine/cosine of the hour."),
        ("city", "kept", "Known when the order is placed."),
        ("items", "kept", "Known when the order is placed."),
        ("order_value_inr", "kept", "Known at checkout."),
        ("distance_km", "kept", "Restaurant-to-customer distance is known from the two addresses."),
        ("prep_time_min", "excluded", "The realised kitchen preparation time is only known after the food has "
                                      "been cooked, which is after the estimate is shown (and for cancelled orders "
                                      "may never exist). The restaurant's typical prep time (avg_prep_min) is "
                                      "known in advance and is used instead."),
        ("rider_load", "kept", "Assumption: the dispatch system knows how many orders the rider pool already "
                               "carries at the moment it computes the estimate, so it can be supplied at serving "
                               "time. If dispatch cannot provide it then, drop it from NUMERIC_FEATURES."),
        ("weather", "kept", "Observed or forecast at order time."),
        ("payment_mode", "kept", "Chosen at checkout."),
        ("promo_used", "kept", "Applied at checkout."),
    ]
    if eta:
        rows += [("delivery_time_min", "excluded (target)", "This is the target of Stage 1."),
                 ("cancelled", "excluded", "Outcome recorded after the order; also the Stage 2 target."),
                 ("refund_issued", "excluded", "Recorded after the order outcome and equal to 1 for every "
                                               "cancelled order, so it would leak the outcome.")]
    else:
        rows += [("delivery_time_min", "excluded", "Only exists after delivery, so it is unavailable at order "
                                                   "time; it also differs for cancelled orders (Stage 1 target)."),
                 ("cancelled", "excluded (target)", "This is the target of Stage 2."),
                 ("refund_issued", "excluded", "Recorded after the order outcome and equal to 1 for every "
                                               "cancelled order, so it leaks the target.")]
    rows.append(("is_value_outlier", "excluded", "Part A diagnostic flag derived from order_value_inr; adds nothing "
                                                 "the value itself does not already carry."))
    return rows