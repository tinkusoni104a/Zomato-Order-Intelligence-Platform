"""Data drift: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share). Numeric features use up to
10 bins whose edges are the reference quantiles (duplicate edges are dropped, so features with few distinct values use
fewer bins; the outer bins are open-ended so shifted data still falls in a bin); empty bins get 1e-4 added.
Weather uses its categories clear, rain, heavy_rain and missing. Flags: PSI < 0.1 no drift, 0.1 to 0.2 monitor, above 0.2
significant drift.

    PYTHONPATH=. python mlops/drift.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import NUMERIC_FEATURES

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPSILON = 1e-4
SEED = 42


def flag(psi: float) -> str:
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def psi_from_counts(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = expected / expected.sum(), actual / actual.sum()
    e, a = np.where(e == 0, EPSILON, e), np.where(a == 0, EPSILON, a)          # 1e-4 added to empty bins
    return float(np.sum((a - e) * np.log(a / e)))


def inner_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))     # duplicate quantile edges dropped
    return edges[1:-1]


def bin_counts(values: np.ndarray, inner: np.ndarray) -> np.ndarray:
    index = np.searchsorted(inner, values, side="right")                       # open-ended outer bins
    return np.bincount(index, minlength=len(inner) + 1)


def psi_numeric(reference: pd.Series, actual: pd.Series) -> tuple[float, int]:
    ref, act = reference.dropna().to_numpy(float), actual.dropna().to_numpy(float)
    inner = inner_edges(ref)
    return psi_from_counts(bin_counts(ref, inner).astype(float), bin_counts(act, inner).astype(float)), len(inner) + 1


def psi_weather(reference: pd.Series, actual: pd.Series) -> float:
    count = lambda s: np.array([(s.fillna("missing") == c).sum() for c in WEATHER_CATEGORIES], dtype=float)
    return psi_from_counts(count(reference), count(actual))


def drift_table(reference: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        psi, n_bins = psi_numeric(reference[col], actual[col])
        ks = ks_2samp(reference[col].dropna(), actual[col].dropna())
        rows.append({"feature": col, "model_feature": "yes" if col in NUMERIC_FEATURES else "not a model feature",
                     "bins": n_bins, "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue), "psi": psi, "flag": flag(psi)})
    psi_w = psi_weather(reference["weather"], actual["weather"])
    rows.append({"feature": "weather", "model_feature": "yes", "bins": len(WEATHER_CATEGORIES), "ks_statistic": np.nan,
                 "ks_p_value": np.nan, "psi": psi_w, "flag": flag(psi_w)})
    return pd.DataFrame(rows)


def make_shifted(test: pd.DataFrame, seed: int = SEED, heavy_share: float = 0.25) -> pd.DataFrame:
    """distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain, chosen at
    random, until heavy_rain is exactly 25 percent of the rows (rounded to the nearest whole row)."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(heavy_share * len(shifted)))
    current = int((shifted["weather"] == "heavy_rain").sum())
    others = np.where(shifted["weather"].ne("heavy_rain").to_numpy())[0]
    chosen = np.random.default_rng(seed).choice(others, size=target - current, replace=False)
    shifted.iloc[chosen, shifted.columns.get_loc("weather")] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target
    return shifted


def main() -> None:
    from src.report_utils import md_table
    train, test = pd.read_csv(ROOT / "data/train.csv"), pd.read_csv(ROOT / "data/test.csv")
    for name, actual in (("(a) test set", test), ("(b) shifted test set", make_shifted(test))):
        t = drift_table(train, actual)
        print(f"\nReference data/train.csv versus {name}\n")
        print(md_table(["feature", "model feature", "bins", "KS statistic", "KS p-value", "PSI", "flag"],
                       [(r.feature, r.model_feature, r.bins, "n/a" if np.isnan(r.ks_statistic) else f"{r.ks_statistic:.4f}",
                         "n/a" if np.isnan(r.ks_p_value) else f"{r.ks_p_value:.3g}", f"{r.psi:.4f}", r.flag) for r in t.itertuples()]))


if __name__ == "__main__":
    main()