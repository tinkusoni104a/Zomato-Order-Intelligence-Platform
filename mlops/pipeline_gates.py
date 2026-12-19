"""Release gates. Three gates, each returning (passed, reasons); the script exits with status 1 if any fails.

    PYTHONPATH=. python mlops/pipeline_gates.py                      # passing run on data/train.csv
    PYTHONPATH=. python mlops/pipeline_gates.py --constant distance_km   # deliberately failing run

Data gate   : no missing values after the pipeline's imputation, the exact expected feature count, a binary cancelled
              target, no constant feature, minority-class share at least MIN_MINORITY_SHARE.
Model gate  : ETA test RMSE at least 30% below the baseline; cancel-risk precision-recall AUC at least twice the positive
              rate; predicted probabilities contain no NaN.
Output gate : cancel-risk labels are only 0 or 1; ETA predictions are all positive.

The minority-share threshold is a parameter (--min-minority) because a naturally rare event can legitimately sit below a
fixed 5 percent, and the gate should then be relaxed to the true base rate instead of forcing artificial resampling.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_CANCEL, TARGET_ETA

EXPECTED_RAW_FEATURES = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)     # columns produced by build_features
MIN_MINORITY_SHARE = 0.05
MIN_ETA_IMPROVEMENT = 0.30
MIN_PR_AUC_MULTIPLE = 2.0


def _line(ok: bool, text: str) -> str:
    return f"{'PASS' if ok else 'FAIL'}: {text}"


def data_gate(train: pd.DataFrame, cancel_pipe, min_minority: float = MIN_MINORITY_SHARE) -> tuple[bool, list[str]]:
    X = train.drop(columns=[TARGET_CANCEL])
    feats = cancel_pipe[0].transform(X)                       # build_features
    encoded = np.asarray(cancel_pipe[:-1].transform(X), dtype=float)   # features + imputation + scaling + encoding
    expected_width = int(cancel_pipe.steps[-1][1].n_features_in_)
    checks = []
    n_missing = int(np.isnan(encoded).sum())
    checks.append((n_missing == 0, f"missing values after the pipeline's imputation: {n_missing}"))
    checks.append((feats.shape[1] == EXPECTED_RAW_FEATURES and encoded.shape[1] == expected_width,
                   f"feature count: {feats.shape[1]} engineered columns (expected {EXPECTED_RAW_FEATURES}), "
                   f"{encoded.shape[1]} after encoding (the model expects {expected_width})"))
    values = {int(v) for v in pd.unique(train[TARGET_CANCEL].dropna())}
    checks.append((values <= {0, 1} and len(values) == 2, f"cancelled target values: {sorted(values)} (must be exactly 0 and 1)"))
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    checks.append((not constant, "constant features: " + (", ".join(constant) if constant else "none")))
    minority = float(min(train[TARGET_CANCEL].mean(), 1 - train[TARGET_CANCEL].mean()))
    checks.append((minority >= min_minority, f"minority-class share {minority:.2%} (minimum {min_minority:.0%})"))
    return all(ok for ok, _ in checks), [_line(ok, t) for ok, t in checks]


def model_gate(train: pd.DataFrame, test: pd.DataFrame, eta_pipe, cancel_pipe) -> tuple[bool, list[str]]:
    eta = eta_pipe.predict(test.drop(columns=[TARGET_ETA]))
    proba = cancel_pipe.predict_proba(test.drop(columns=[TARGET_CANCEL]))[:, 1]
    rmse = float(np.sqrt(np.mean((test[TARGET_ETA].to_numpy() - eta) ** 2)))
    base = float(np.sqrt(np.mean((test[TARGET_ETA].to_numpy() - train[TARGET_ETA].mean()) ** 2)))
    improvement = 1 - rmse / base
    rate = float(test[TARGET_CANCEL].mean())
    pr_auc = float(average_precision_score(test[TARGET_CANCEL], proba))
    checks = [
        (improvement >= MIN_ETA_IMPROVEMENT, f"ETA test RMSE {rmse:.3f} is {improvement:.1%} below the baseline {base:.3f} (required {MIN_ETA_IMPROVEMENT:.0%})"),
        (pr_auc >= MIN_PR_AUC_MULTIPLE * rate, f"cancel-risk PR-AUC {pr_auc:.4f} versus {MIN_PR_AUC_MULTIPLE:g} x positive rate {rate:.4f} = {MIN_PR_AUC_MULTIPLE * rate:.4f}"),
        (not np.isnan(proba).any() and not np.isnan(eta).any(), f"NaN in predictions: probabilities {int(np.isnan(proba).sum())}, ETA {int(np.isnan(eta).sum())}"),
    ]
    return all(ok for ok, _ in checks), [_line(ok, t) for ok, t in checks]


def output_gate(test: pd.DataFrame, eta_pipe, cancel_pipe, threshold: float) -> tuple[bool, list[str]]:
    eta = eta_pipe.predict(test.drop(columns=[TARGET_ETA]))
    labels = (cancel_pipe.predict_proba(test.drop(columns=[TARGET_CANCEL]))[:, 1] >= threshold).astype(int)
    checks = [(set(np.unique(labels)) <= {0, 1}, f"cancel-risk labels take the values {sorted(set(np.unique(labels).tolist()))} (only 0 and 1 allowed)"),
              (bool((eta > 0).all()), f"ETA predictions: minimum {eta.min():.2f} min, all positive: {bool((eta > 0).all())}")]
    return all(ok for ok, _ in checks), [_line(ok, t) for ok, t in checks]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--constant", metavar="COLUMN", help="make this column constant in an in-memory copy of the training data")
    parser.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    args = parser.parse_args(argv)

    train, test = pd.read_csv(ROOT / args.train), pd.read_csv(ROOT / args.test)
    if args.constant:
        train[args.constant] = train[args.constant].dropna().iloc[0]
        print(f"[deliberate failure test] column '{args.constant}' set to a single constant value in the training copy")
    eta_pipe, cancel_pipe = joblib.load(ROOT / "models/eta_pipeline.joblib"), joblib.load(ROOT / "models/cancel_pipeline.joblib")
    threshold = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])

    results = {"data": data_gate(train, cancel_pipe, args.min_minority), "model": model_gate(train, test, eta_pipe, cancel_pipe),
               "output": output_gate(test, eta_pipe, cancel_pipe, threshold)}
    for name, (ok, reasons) in results.items():
        print(f"GATE {name}: {'PASS' if ok else 'FAIL'}")
        for reason in reasons:
            print(f"  {reason}")
    failed = [n for n, (ok, _) in results.items() if not ok]
    print("RESULT: all gates passed" if not failed else f"RESULT: RELEASE BLOCKED, failed gate(s): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())