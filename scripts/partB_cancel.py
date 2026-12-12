"""Part B, Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:   python scripts/partB_cancel.py
Writes: reports/partB_cancel_risk.md, models/cancel_pipeline.joblib, models/cancel_threshold.json

Costs: a missed cancellation (false negative) costs INR 120, an unnecessary confirmation call
(false positive) costs INR 15. Nothing is selected on the test set: the five approaches are compared
by cross-validation, and the threshold is chosen on training out-of-fold predictions.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (SEED, TARGET_CANCEL, feature_steps, leakage_register, make_pipeline)
from src.report_utils import Report, sha256_file

warnings.filterwarnings("ignore")
T0 = time.time()
COST_FN, COST_FP = 120.0, 15.0
N_JOBS = -1


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def cost_per_1000(fn: int, fp: int, n: int) -> float:
    return (COST_FN * fn + COST_FP * fp) / n * 1000


def prf_by_hand(cm: np.ndarray):
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    p, r, f = prf_by_hand(cm)
    return dict(cm=cm, precision=p, recall=r, f1=f, cost=cost_per_1000(fn, fp, len(y)), flagged=int(pred.sum()))


def cm_table(rep, cm):
    rep.table(["", "predicted 0", "predicted 1"], [("actual 0", f"{cm[0, 0]:,}", f"{cm[0, 1]:,}"),
                                                    ("actual 1", f"{cm[1, 0]:,}", f"{cm[1, 1]:,}")])


# ------------------------------------------------------------------ data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train, y_train = train.drop(columns=[TARGET_CANCEL]), train[TARGET_CANCEL].to_numpy()
X_test, y_test = test.drop(columns=[TARGET_CANCEL]), test[TARGET_CANCEL].to_numpy()
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)      # same folds for everything
spw = float((y_train == 0).sum() / (y_train == 1).sum())

rep = Report("reports/partB_cancel_risk.md", "Part B, Stage 2: cancellation-risk classifier")
rep.add(f"Environment: scikit-learn {sklearn.__version__}, XGBoost {xgboost.__version__}, SHAP {shap.__version__}. "
        f"Costs: false negative INR {COST_FN:.0f}, false positive INR {COST_FP:.0f}.\n")

# ------------------------------------------------------------------ task 9: framing and imbalance
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_acc = float((dummy.predict(X_test) == y_test).mean())
rep.add("## 9. Framing and imbalance diagnostics\n")
rep.add("Positive class: `cancelled = 1` (the order is cancelled).\n")
rep.table(["Set", "Orders", "Cancelled (1)", "Completed (0)", "Positive rate"], [
    ("train", f"{len(y_train):,}", f"{int(y_train.sum()):,}", f"{int((y_train == 0).sum()):,}", f"{y_train.mean():.2%}"),
    ("test", f"{len(y_test):,}", f"{int(y_test.sum()):,}", f"{int((y_test == 0).sum()):,}", f"{y_test.mean():.2%}")])
rep.table(["Reference point", "Value"], [
    ("Accuracy of a 'never cancelled' dummy classifier (test)", f"{dummy_acc:.4f}"),
    ("Precision-recall AUC of a no-skill classifier (equals the positive rate, test)", f"{y_test.mean():.4f}")])
rep.add("Accuracy is a poor headline metric because a model that never flags anything already scores "
        f"{dummy_acc:.1%} while catching no cancellations, and ROC-AUC is flattered by the huge number of easy "
        "negatives. Precision-recall AUC ignores true negatives and measures how well the rare positives are ranked "
        "and how pure the flagged list is, which is what the operations team cares about.\n")
log("task 9 done")

# ------------------------------------------------------------------ task 10: leakage demonstration
LEAK_NUM = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used"]
LEAK_CAT = ["city", "weather", "payment_mode"]


def plain_lr(extra_num):
    prep = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), LEAK_NUM + extra_num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), LEAK_CAT)])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])


leaky = plain_lr(["refund_issued", "delivery_time_min"]).fit(X_train, y_train)
clean_lr = plain_lr([]).fit(X_train, y_train)
auc_leaky = float(roc_auc_score(y_test, leaky.predict_proba(X_test)[:, 1]))
auc_clean = float(roc_auc_score(y_test, clean_lr.predict_proba(X_test)[:, 1]))
rep.add("\n## 10. Leakage audit with evidence\n")
rep.table(["Plain logistic regression (test set, reporting figure)", "ROC-AUC"], [
    ("With `refund_issued` and `delivery_time_min` as features", f"{auc_leaky:.4f}"),
    ("Without them (order-time features only)", f"{auc_clean:.4f}")])
rep.add("`refund_issued` is recorded after the order outcome (it is 1 for every cancelled order), and "
        "`delivery_time_min` only exists once the order has been delivered, so neither is known when a cancellation "
        "must be predicted. The near-perfect AUC is the symptom of leakage, not of skill. Both are removed and the "
        "leak-free feature set from Stage 1 is used from here on.\n")
rep.add("### Leakage register (Stage 2)\n")
rep.table(["Column", "Decision", "Reason"], leakage_register("cancel"))
rep.add("**Availability decision (same as Stage 1):** `prep_time_min` is excluded and `rider_load` is kept; the order-time "
        "reasoning is unchanged.\n")
log(f"task 10 done: leaky AUC {auc_leaky:.4f}, clean AUC {auc_clean:.4f}")

# ------------------------------------------------------------------ task 11: logistic regression
lr_default = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True).fit(X_train, y_train)
lr_bal = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True).fit(X_train, y_train)
rep.add("\n## 11. Logistic regression\n")
proba_default = lr_default.predict_proba(X_test)[:, 1]
proba_bal = lr_bal.predict_proba(X_test)[:, 1]
hand_rows = []
for name, proba in [("Default", proba_default), ("Class weights (balanced)", proba_bal)]:
    pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    p, r, f = prf_by_hand(cm)
    lp, lr_, lf = (precision_score(y_test, pred, zero_division=0), recall_score(y_test, pred, zero_division=0),
                   f1_score(y_test, pred, zero_division=0))
    assert abs(p - lp) < 1e-12 and abs(r - lr_) < 1e-12 and abs(f - lf) < 1e-12, "hand metrics differ from library"
    print(f"{name}: by-hand precision {p:.4f} recall {r:.4f} F1 {f:.4f} == library {lp:.4f} {lr_:.4f} {lf:.4f}")
    rep.add(f"**{name}** at the default 0.5 threshold:\n")
    cm_table(rep, cm)
    rep.table(["Metric", "Confusion-matrix cells (by hand)", "Library"], [
        ("Precision", f"{p:.4f}", f"{lp:.4f}"), ("Recall", f"{r:.4f}", f"{lr_:.4f}"), ("F1", f"{f:.4f}", f"{lf:.4f}")])
    hand_rows.append(name)
rep.add("The hand-computed precision, recall and F1 equal the library values to 1e-12 (asserted).\n")
top5 = np.argsort(-proba_default)[:5]
rep.add("Class predictions versus predicted probabilities for the five test orders with the highest default-model "
        "risk. A class prediction is just the probability compared with a threshold:\n")
rep.table(["order_id", "actual", "P(cancel), default", "class at 0.5", "P(cancel), balanced", "class at 0.5"],
          [(int(X_test.iloc[i]["order_id"]), int(y_test[i]), f"{proba_default[i]:.3f}", int(proba_default[i] >= 0.5),
            f"{proba_bal[i]:.3f}", int(proba_bal[i] >= 0.5)) for i in top5])
log("task 11 done")

# ------------------------------------------------------------------ task 12: five approaches in CV
approaches = {
    "(a) Logistic regression, default":
        make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True),
    "(b) Logistic regression, class weights":
        make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True),
    "(c) Logistic regression + SMOTE (inside folds)":
        ImbPipeline(feature_steps(freq_counts, linear=True) + [("smote", SMOTE(random_state=SEED)),
                                                               ("model", LogisticRegression(max_iter=2000))]),
    "(d) Random forest, class weights":
        make_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                             random_state=SEED, n_jobs=N_JOBS), freq_counts),
    "(e) XGBoost, scale_pos_weight":
        make_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                    colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                    tree_method="hist", random_state=SEED, n_jobs=N_JOBS), freq_counts),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": "recall",
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows, cv_res = [], {}
for name, pipe in approaches.items():
    res = cross_validate(pipe, X_train, y_train, cv=SKF, scoring=scoring, error_score="raise")
    cv_res[name] = res
    cv_rows.append((name, *(float(res[f"test_{m}"].mean()) for m in ["precision", "recall", "f1", "pr_auc", "roc_auc"]),
                    float(res["test_pr_auc"].std())))
    log(f"task 12: {name} PR-AUC {cv_rows[-1][4]:.4f}")
ordered = sorted(cv_rows, key=lambda r: -r[4])
best_name = ordered[0][0]
gap, top_std = ordered[0][4] - ordered[1][4], ordered[0][6]
rep.add("\n## 12. Resampling inside the validation loop\n")
rep.add("Stratified 5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`), the same folds for "
        "every approach. Approach (c) is an `imblearn.pipeline.Pipeline([features, prep, SMOTE, LogisticRegression])`: "
        "the sampler is applied only when the pipeline is fitted, that is to the training part of each fold; the "
        "validation fold and the test set are never oversampled. SMOTE here runs on the encoded feature matrix, so "
        "synthetic rows can carry fractional dummy values. Approach (e) uses "
        f"`scale_pos_weight = {spw:.2f}` (negatives divided by positives in the training labels).\n")
rep.table(["Approach", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC fold std"],
          [(r[0], *(f"{v:.4f}" for v in r[1:])) for r in cv_rows])
rep.add(f"Best by mean cross-validated PR-AUC: **{best_name}** ({ordered[0][4]:.4f}).\n")
if gap < top_std:
    rep.add(f"**Near-tie, reported honestly:** the runner-up ({ordered[1][0]}, {ordered[1][4]:.4f}) is only {gap:.4f} "
            f"behind, less than one fold standard deviation ({top_std:.4f}); the pick still follows the stated "
            "criterion (highest mean PR-AUC).\n")
best_pipe = approaches[best_name]
log(f"task 12 done, best = {best_name}")

# ------------------------------------------------------------------ task 13: decision tree and pruning
tree_pipe = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts,
                          scale=False).fit(X_train, y_train)   # no scaling: rule thresholds stay in real units
grid = GridSearchCV(make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq_counts, scale=False),
                    {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100, 200]},
                    cv=SKF, scoring="average_precision", n_jobs=N_JOBS).fit(X_train, y_train)
pruned_pipe = grid.best_estimator_


def pr_auc(pipe, X, y):
    return float(average_precision_score(y, pipe.predict_proba(X)[:, 1]))


tr_full, te_full = pr_auc(tree_pipe, X_train, y_train), pr_auc(tree_pipe, X_test, y_test)
tr_pr, te_pr = pr_auc(pruned_pipe, X_train, y_train), pr_auc(pruned_pipe, X_test, y_test)
props = np.bincount(y_train) / len(y_train)
gini_hand = float(1 - np.sum(props ** 2))
gini_lib = float(tree_pipe.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9, "root Gini differs"
print(f"Root Gini by hand {gini_hand:.12f} == library {gini_lib:.12f}")
tree_names = list(pruned_pipe.named_steps["prep"].get_feature_names_out())
rules = export_text(pruned_pipe.named_steps["model"], feature_names=tree_names, max_depth=4, show_weights=True)
pruned_label = ", ".join(f"{k.replace('model__', '')} = {v}" for k, v in grid.best_params_.items())
rep.add("\n## 13. Interpretable tree and pruning\n")
rep.table(["Decision tree (Gini)", "Train PR-AUC", "Test PR-AUC", "Train-test gap"], [
    ("No depth limit", f"{tr_full:.4f}", f"{te_full:.4f}", f"{tr_full - te_full:.4f}"),
    (f"Pruned ({pruned_label})",
     f"{tr_pr:.4f}", f"{te_pr:.4f}", f"{tr_pr - te_pr:.4f}")])
rep.add(f"Pruning (chosen by 5-fold CV PR-AUC) shrinks the train-test gap from {tr_full - te_full:.4f} to "
        f"{tr_pr - te_pr:.4f}: the unlimited tree memorises the training set, the pruned tree generalises.\n")
rep.add(f"Root-node Gini impurity by hand, 1 - sum(p_k^2) = **{gini_hand:.10f}**; library root impurity = "
        f"**{gini_lib:.10f}**; equal to within 1e-9 (asserted).\n")
rep.add("Rules of the pruned tree (depth at most 4; features are in original units, `weights` are [completed, cancelled] training orders in each leaf):\n")
rep.add("```text\n" + rules + "```\n")
log("task 13 done")

# ------------------------------------------------------------------ task 14: threshold by business cost
oof = cross_val_predict(clone(best_pipe), X_train, y_train, cv=SKF, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = [(t, cost_per_1000(int(((oof < t) & (y_train == 1)).sum()), int(((oof >= t) & (y_train == 0)).sum()), len(y_train)))
         for t in thresholds]
best_t, best_oof_cost = min(sweep, key=lambda r: r[1])
final_pipe = clone(best_pipe).fit(X_train, y_train)
proba_test = final_pipe.predict_proba(X_test)[:, 1]
at_best, at_half = evaluate(y_test, proba_test, best_t), evaluate(y_test, proba_test, 0.5)
n_test = len(y_test)
cost_none = cost_per_1000(int(y_test.sum()), 0, n_test)
cost_all = cost_per_1000(0, int((y_test == 0).sum()), n_test)
rep.add("\n## 14. Threshold tuning by business cost\n")
rep.add(f"Model: **{best_name}**. Out-of-fold predicted probabilities on the training set (the same 5 stratified folds) "
        f"were swept from 0.05 to 0.95 in steps of 0.01; cost = ({COST_FN:.0f} x FN + {COST_FP:.0f} x FP) / orders x 1000, "
        "in INR per 1,000 orders. The threshold is chosen on training out-of-fold predictions only.\n")
rep.table(["Threshold", "Out-of-fold cost (INR per 1,000 orders)"],
          [(f"{t:.2f}", f"{c:,.1f}") for t, c in sweep if abs(t * 20 - round(t * 20)) < 1e-9 or t == best_t])
rep.add(f"Lowest cost at **threshold {best_t:.2f}** ({best_oof_cost:,.1f} INR per 1,000 orders out-of-fold).\n")
rep.table(["Test set", f"At chosen threshold {best_t:.2f}", "At 0.5"], [
    ("Cost (INR per 1,000 orders)", f"{at_best['cost']:,.1f}", f"{at_half['cost']:,.1f}"),
    ("Recall", f"{at_best['recall']:.4f}", f"{at_half['recall']:.4f}"),
    ("Precision", f"{at_best['precision']:.4f}", f"{at_half['precision']:.4f}"),
    ("F1", f"{at_best['f1']:.4f}", f"{at_half['f1']:.4f}"),
    ("Orders flagged", f"{at_best['flagged']:,}", f"{at_half['flagged']:,}")])
rep.add(f"Confusion matrix on the test set at threshold {best_t:.2f}:\n")
cm_table(rep, at_best["cm"])
rep.add("Confusion matrix on the test set at 0.5:\n")
cm_table(rep, at_half["cm"])
rep.add(f"For context on the test set: flagging nobody costs {cost_none:,.1f} and flagging everybody costs {cost_all:,.1f} "
        "INR per 1,000 orders.\n")
Path("models").mkdir(exist_ok=True)
json.dump({"threshold": best_t, "model": best_name, "cost_false_negative_inr": COST_FN, "cost_false_positive_inr": COST_FP,
           "selected_on": "training out-of-fold predictions", "oof_cost_per_1000_orders": round(best_oof_cost, 2)},
          open("models/cancel_threshold.json", "w"), indent=2)
log(f"task 14 done, threshold {best_t:.2f}")

# ------------------------------------------------------------------ task 15: SHAP
xgb_name = "(e) XGBoost, scale_pos_weight"
shap_pipe = final_pipe if best_name == xgb_name else clone(approaches[xgb_name]).fit(X_train, y_train)
xgb_model = shap_pipe.named_steps["model"]
feat_names = list(shap_pipe.named_steps["prep"].get_feature_names_out())
Xt = shap_pipe[:-1].transform(X_test)
built = shap_pipe.named_steps["features"].transform(X_test)
explainer = shap.TreeExplainer(xgb_model)
sv = np.asarray(explainer.shap_values(Xt))
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xt, output_margin=True)
p_xgb = xgb_model.predict_proba(Xt)[:, 1]
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feat_names).sort_values(ascending=False)


def nice(i_feat: int, row: int) -> str:
    """Feature label with this order's value (original units for numerics, 0/1 for dummies)."""
    kind, rest = feat_names[i_feat].split("__", 1)
    value = built.iloc[row][rest] if kind == "num" else Xt[row, i_feat]
    return f"{rest} = {value:.3g}"


rep.add("\n## 15. Explanation with SHAP\n")
rep.add(f"TreeExplainer on the XGBoost model" + ("" if best_name == xgb_name else " (fitted here because it is not the best approach)")
        + ". SHAP values are in log-odds (raw margin) units.\n")
rep.add("Global importance, five features with the highest mean absolute SHAP value:\n")
rep.table(["Rank", "Feature", "Mean absolute SHAP"], [(i + 1, mean_abs.index[i], f"{mean_abs.iloc[i]:.4f}") for i in range(5)])
order_idx = {"highest predicted risk": int(np.argmax(p_xgb)),
             "near the median risk": int(np.argsort(np.abs(p_xgb - np.median(p_xgb)))[0]),
             "lowest predicted risk": int(np.argmin(p_xgb))}
rep.add(f"The class-weighted XGBoost inflates probabilities (median score {np.median(p_xgb):.1%} against a true "
        f"cancellation rate of {y_test.mean():.1%}), so read its percentages as risk scores for ranking, not as "
        "calibrated probabilities.\n")
rep.add(f"Base value (average raw margin): {base_value:.4f}. Local explanations for three test orders:\n")
for label, row in order_idx.items():
    recon = base_value + float(sv[row].sum())
    assert abs(recon - float(margin[row])) < 1e-4, f"SHAP additivity fails for row {row}: {recon} vs {margin[row]}"
    top3 = np.argsort(-np.abs(sv[row]))[:3]
    contrib = [(nice(i, row), float(sv[row, i])) for i in top3]
    rep.add(f"**{label}** (order_id {int(X_test.iloc[row]['order_id'])}, P(cancel) = {p_xgb[row]:.1%}, actual = {int(y_test[row])}):\n")
    rep.table(["Item", "Value"], [("Base value", f"{base_value:+.4f}")]
              + [(f"Top feature {k + 1}: {n}", f"{v:+.4f}") for k, (n, v) in enumerate(contrib)]
              + [("Sum of all SHAP values", f"{sv[row].sum():+.4f}"), ("Base + sum", f"{recon:+.4f}"),
                 ("Model raw output (margin)", f"{float(margin[row]):+.4f}")])
    drivers = ", ".join(f"{n} ({'raises' if v > 0 else 'lowers'} the risk)" for n, v in contrib)
    rep.add(f"In plain words: the model gives this order a cancellation-risk score of {p_xgb[row]:.1%} "
            f"(the typical order scores {np.median(p_xgb):.1%}); the main drivers are {drivers}.\n")
    print(f"SHAP additivity OK for {label}: |base+sum-margin| = {abs(recon - float(margin[row])):.2e}")
rep.add("Additivity (base value + sum of SHAP values = raw model margin) was asserted to within 1e-4 for all three orders.\n")
log("task 15 done")

# ------------------------------------------------------------------ task 16: artefacts
path = Path("models/cancel_pipeline.joblib")
joblib.dump(final_pipe, path, compress=3)
size_mb = path.stat().st_size / 1e6
size_kb = path.stat().st_size / 1e3
assert size_mb < 25, f"model file is {size_mb:.1f} MB"
reloaded = joblib.load(path)
assert np.allclose(reloaded.predict_proba(X_test.head(5)), final_pipe.predict_proba(X_test.head(5)))
rep.add("\n## 16. Artefacts\n")
rep.table(["File", "Detail"], [("`models/cancel_pipeline.joblib`", f"{size_kb:,.1f} KB ({size_mb:.3f} MB; limit 25 MB), SHA-256 `{sha256_file(path)}`; "
                                                                   f"{best_name}, `build_features` is the first step"),
                               ("`models/cancel_threshold.json`", f"threshold {best_t:.2f}")])
rep.add("A model file can run arbitrary code when loaded: never load one from an untrusted source.\n")
print(f"models/cancel_pipeline.joblib {size_kb:,.1f} KB | threshold {best_t:.2f} | best approach: {best_name}")
log("Stage 2 complete")