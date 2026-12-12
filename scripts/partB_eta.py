"""Part B, Stage 1: delivery-time (ETA) regression.

Run from the repository root:   python scripts/partB_eta.py
Writes: reports/partB_eta_model.md, experiments/experiment_log.csv, models/eta_pipeline.joblib

Protocol: nothing is chosen on the test set. The test set is used only for (a) the baseline and
random-forest reporting figures, (b) the single FINAL row of the experiment log, and (c) the
residual analysis of that chosen model.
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
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (BAND_EDGES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED, TARGET_ETA,
                          build_features, distance_band, eta_validation_split, feature_steps,
                          leakage_register, make_pipeline)
from src.report_utils import Report, sha256_file

warnings.filterwarnings("ignore", category=ConvergenceWarning)
T0 = time.time()
NEG_RMSE = "neg_root_mean_squared_error"
N_JOBS = -1


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def clean_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        k = k.replace("model__", "")
        out[k] = int(v) if isinstance(v, (int, np.integer)) else float(v) if isinstance(v, (float, np.floating)) else v
    return out


# ------------------------------------------------------------------ data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = train["restaurant_id"].value_counts().to_dict()   # no target used; computed once on all of train
X_train, y_train = train.drop(columns=[TARGET_ETA]), train[TARGET_ETA]
X_test, y_test = test.drop(columns=[TARGET_ETA]), test[TARGET_ETA]
fit_part, val_part = eta_validation_split(train)                 # the ONE ETA validation split (80/20, seed 42)
X_fit, y_fit = fit_part.drop(columns=[TARGET_ETA]), fit_part[TARGET_ETA]
X_val, y_val = val_part.drop(columns=[TARGET_ETA]), val_part[TARGET_ETA]
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)
data_version = sha256_file("data/train.csv")

rep = Report("reports/partB_eta_model.md", "Part B, Stage 1: delivery-time (ETA) model")
rep.add(f"Environment: scikit-learn {sklearn.__version__}, XGBoost {xgboost.__version__}, pandas {pd.__version__}. "
        f"Training rows {len(train):,}, test rows {len(test):,}. data/train.csv SHA-256: `{data_version}`.\n")

# ------------------------------------------------------------------ task 1: framing
base = DummyRegressor(strategy="mean").fit(X_train, y_train)
base_rmse = rmse(y_test, base.predict(X_test))
target_rmse = 0.70 * base_rmse
rep.add("## 1. Problem framing\n")
rep.add("**Business brief:** show customers a delivery time they can trust.\n")
rep.table(["Item", "Definition"], [
    ("Target", "`delivery_time_min` (minutes from order to delivery)"),
    ("Problem type", "Supervised regression"),
    ("Success metric", "RMSE in minutes (penalises large misses, which hurt trust most)"),
    ("Baseline", "Predict the training-set mean delivery time for every order"),
    ("Baseline test RMSE (reporting figure only)", f"{base_rmse:.3f} min"),
    ("Success criterion", f"Final test RMSE at most 70% of baseline, that is <= {target_rmse:.3f} min (a reduction of at least 30%)"),
])
log("task 1 done")

# ------------------------------------------------------------------ task 2: features, rank, leakage
lin_pre = Pipeline(feature_steps(freq_counts, linear=True))
Xd = lin_pre.fit_transform(X_train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
print(f"Design matrix with intercept: rank = {rank}, columns = {Xd.shape[1] + 1}")
assert rank == Xd.shape[1] + 1, "linear-family design matrix is rank deficient"

rep.add("\n## 2. Features, rank check and leakage register\n")
rep.add("`build_features(df, freq_counts)` (in `src/features.py`) joins `restaurants.csv`, extracts the hour and a "
        "peak flag (19 to 21 inclusive), encodes the hour with sine and cosine, frequency-encodes `restaurant_id` "
        "from the training-set counts (unseen id gives 0), and creates the interactions `distance_x_rain` and "
        "`rider_load_x_peak` and the binned `distance_band` (short < 3 km, medium 3 to < 6 km, long >= 6 km). It is "
        "the first step of every pipeline, as `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, "
        "followed by median imputation, scaling and one-hot encoding fitted on training data only. The restaurant "
        "counts use no target, so computing them once on the whole training set is acceptable and they travel inside "
        "the pickled pipeline. Linear-family models use `OneHotEncoder(drop=\"first\", handle_unknown=\"ignore\")`; "
        "tree models keep the full one-hot encoding.\n")
rep.add(f"**Rank check (linear-family design matrix with an intercept column):** rank = {rank}, columns = "
        f"{Xd.shape[1] + 1}. Equal, so the matrix has full column rank and the coefficients are identifiable.\n")
rep.add("### Leakage register\n")
rep.table(["Column", "Decision", "Reason"], leakage_register("eta"))
rep.add("**Availability decision:** `prep_time_min` is excluded (realised kitchen time is unknown when the estimate "
        "is shown) and `rider_load` is kept (the dispatch system knows the rider pool's load when it computes the "
        "estimate). The serving feature list in Part E follows this.\n")
log("task 2 done")

# ------------------------------------------------------------------ task 3: linear and kNN
knn_rows = []
for k in range(3, 32, 2):
    s = -cross_val_score(make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts), X_train, y_train,
                         cv=KF, scoring=NEG_RMSE)
    knn_rows.append((k, float(s.mean()), float(s.std())))
best_k, knn_cv, knn_cv_std = min(knn_rows, key=lambda r: r[1])
log(f"task 3 kNN done, best k = {best_k}")

lin_full = make_pipeline(LinearRegression(), freq_counts, linear=True).fit(X_train, y_train)
prep_lin = lin_full.named_steps["prep"]
names = prep_lin.get_feature_names_out()
scales = prep_lin.named_transformers_["num"].named_steps["scale"].scale_
ohe_lin = prep_lin.named_transformers_["cat"].named_steps["onehot"]


def describe(name: str, coef: float) -> str:
    kind, rest = name.split("__", 1)
    if kind == "num":
        s = scales[NUMERIC_FEATURES.index(rest)]
        return (f"a one-standard-deviation increase in `{rest}` ({s:.3g} units) changes the ETA by {coef:+.2f} min "
                f"({coef / s:+.3f} min per unit)")
    for i, col in enumerate(CATEGORICAL_FEATURES):
        if rest.startswith(col + "_"):
            return (f"`{col}` = {rest[len(col) + 1:]} versus the baseline category `{ohe_lin.categories_[i][0]}` "
                    f"changes the ETA by {coef:+.2f} min")
    return rest


coefs = lin_full.named_steps["model"].coef_
top3 = np.argsort(-np.abs(coefs))[:3]
rep.add("\n## 3. Linear and distance-based models\n")
rep.add("k-nearest-neighbours regressor on scaled features; k from the odd values 3 to 31 by 5-fold cross-validation "
        "(shuffle, seed 42) on the training set:\n")
rep.table(["k", "mean CV RMSE (min)", "std"], [(k, f"{m:.4f}", f"{s:.4f}") for k, m, s in knn_rows])
rep.add(f"Chosen k = **{best_k}** (CV RMSE {knn_cv:.4f}).\n")
rep.add("Three largest linear-regression coefficients (by absolute value):\n")
rep.table(["Feature", "Coefficient", "Meaning in minutes"], [(names[i], f"{coefs[i]:+.3f}", describe(names[i], coefs[i])) for i in top3])

# ------------------------------------------------------------------ task 4: regularisation
ridge_gs = GridSearchCV(make_pipeline(Ridge(), freq_counts, linear=True), {"model__alpha": np.logspace(-2, 3, 11)},
                        cv=KF, scoring=NEG_RMSE, n_jobs=N_JOBS).fit(X_train, y_train)
lasso_gs = GridSearchCV(make_pipeline(Lasso(max_iter=20000), freq_counts, linear=True),
                        {"model__alpha": np.logspace(-3, 1, 9)}, cv=KF, scoring=NEG_RMSE, n_jobs=N_JOBS).fit(X_train, y_train)
enet_gs = GridSearchCV(make_pipeline(ElasticNet(max_iter=20000), freq_counts, linear=True),
                       {"model__alpha": np.logspace(-3, 1, 9), "model__l1_ratio": [0.2, 0.5, 0.8]},
                       cv=KF, scoring=NEG_RMSE, n_jobs=N_JOBS).fit(X_train, y_train)
log("task 4 grids done")


def gs_row(gs):
    i = gs.best_index_
    return -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]


lasso_coef = lasso_gs.best_estimator_.named_steps["model"].coef_
zeroed = [names[i] for i in np.where(lasso_coef == 0)[0]]
rep.add("\n## 4. Regularisation\n")
rep.add("Penalty strength chosen by 5-fold cross-validation over logarithmic grids (11, 9 and 9 x 3 values):\n")
rep.add("**Ridge** (alpha grid 0.01 to 1000):\n")
rep.table(["alpha", "mean CV RMSE"], [(f"{p['model__alpha']:.4g}", f"{-m:.4f}") for p, m in
                                      zip(ridge_gs.cv_results_["params"], ridge_gs.cv_results_["mean_test_score"])])
rep.add("**Lasso** (alpha grid 0.001 to 10):\n")
rep.table(["alpha", "mean CV RMSE"], [(f"{p['model__alpha']:.4g}", f"{-m:.4f}") for p, m in
                                      zip(lasso_gs.cv_results_["params"], lasso_gs.cv_results_["mean_test_score"])])
rep.add("**ElasticNet** (alpha grid 0.001 to 10 x l1_ratio 0.2, 0.5, 0.8):\n")
rep.table(["alpha", "l1_ratio", "mean CV RMSE"], [(f"{p['model__alpha']:.4g}", p["model__l1_ratio"], f"{-m:.4f}") for p, m in
                                                  zip(enet_gs.cv_results_["params"], enet_gs.cv_results_["mean_test_score"])])
rep.table(["Model", "Chosen strength", "CV RMSE"], [
    ("Ridge", f"alpha = {ridge_gs.best_params_['model__alpha']:.4g}", f"{gs_row(ridge_gs)[0]:.4f}"),
    ("Lasso", f"alpha = {lasso_gs.best_params_['model__alpha']:.4g}", f"{gs_row(lasso_gs)[0]:.4f}"),
    ("ElasticNet", f"alpha = {enet_gs.best_params_['model__alpha']:.4g}, l1_ratio = {enet_gs.best_params_['model__l1_ratio']}",
     f"{gs_row(enet_gs)[0]:.4f}")])
rep.add(f"At the chosen alpha, Lasso sets **{len(zeroed)}** of {len(lasso_coef)} coefficients exactly to zero: "
        f"{', '.join('`' + z + '`' for z in zeroed) if zeroed else 'none'}. A zeroed dummy means that category is "
        "no different from its baseline category.\n")
rep.add("Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the "
        "optimum of the penalised loss often lands exactly on zero for weak features, whereas the L2 penalty "
        "(sum of squares) is smooth there and only shrinks coefficients toward zero without reaching it.\n")

# ------------------------------------------------------------------ task 5: tree ensembles
pre_fit = Pipeline(feature_steps(freq_counts, linear=False)).fit(X_fit)
Xf, Xv, Xte_t = pre_fit.transform(X_fit), pre_fit.transform(X_val), pre_fit.transform(X_test)
tree_names = pre_fit.named_steps["prep"].get_feature_names_out()

RF_PARAMS = dict(n_estimators=150, min_samples_leaf=10, max_features=0.5, random_state=SEED, n_jobs=N_JOBS)
rf = RandomForestRegressor(oob_score=True, **RF_PARAMS).fit(Xf, y_fit)
rf_oob_r2, rf_val_r2 = float(rf.oob_score_), float(r2_score(y_val, rf.predict(Xv)))
rf_test_r2 = float(r2_score(y_test, rf.predict(Xte_t)))        # reporting figure only
log("task 5 random forest done")

xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, eval_metric="rmse", tree_method="hist", random_state=SEED, n_jobs=N_JOBS)
xgb_es.fit(Xf, y_fit, eval_set=[(Xv, y_val)], verbose=False)    # early stopping ONLY here, on the ETA validation split
best_iter = int(xgb_es.best_iteration)
xgb_val_rmse = float(xgb_es.best_score)

imp_impurity = pd.Series(rf.feature_importances_, index=tree_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf, Xv, y_val, n_repeats=5, random_state=SEED, scoring=NEG_RMSE)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False).head(5)
log("task 5 importances done")

rep.add("\n## 5. Tree ensembles\n")
rep.add("The ETA validation split is defined once (`eta_validation_split`: 80/20 random split of the training set, "
        "seed 42) and reused for every `val_rmse`, the random-forest comparison and XGBoost early stopping.\n")
rep.table(["Random forest (150 trees, min_samples_leaf 10, max_features 0.5)", "R-squared"], [
    ("Out-of-bag, on the 80% fit part", f"{rf_oob_r2:.4f}"),
    ("ETA validation split (other 20%)", f"{rf_val_r2:.4f}"),
    ("Test set (reporting figure only)", f"{rf_test_r2:.4f}")])
rep.add(f"The out-of-bag and validation R-squared are close ({abs(rf_oob_r2 - rf_val_r2):.4f} apart), so the "
        "out-of-bag estimate is a trustworthy stand-in for held-out performance.\n")
rep.add(f"**XGBoost** with early stopping (patience 50) on the same validation split: best iteration = **{best_iter}** "
        f"(zero-based; {best_iter + 1} trees), validation RMSE {xgb_val_rmse:.4f} min. Early stopping is used only for this "
        "fit, never inside a cross-validated estimator.\n")
rep.add("Five most important random-forest features:\n")
rep.table(["Rank", "Impurity importance", "value", "Permutation importance (RMSE increase, min)", "value"],
          [(i + 1, imp_impurity.index[i], f"{imp_impurity.iloc[i]:.4f}", imp_perm.index[i], f"{imp_perm.iloc[i]:.4f}")
           for i in range(5)])
rep.add("The two rankings can disagree because impurity importance is computed from the training splits and favours "
        "features with many split points, while permutation importance measures how much held-out error grows when a "
        "feature is shuffled and so shares credit differently between correlated features.\n")

# ------------------------------------------------------------------ task 6: experiment log
runs, pipes = [], {}


def val_rmse_of(pipe) -> float:
    return rmse(y_val, clone(pipe).fit(X_fit, y_fit).predict(X_val))


def add_run(run_id, model, params, pipe, cv_mean, cv_std, notes):
    runs.append(dict(run_id=run_id, model=model, data_version=data_version,
                     params_json=json.dumps(clean_params(params), sort_keys=True),
                     cv_rmse_mean=round(cv_mean, 4), cv_rmse_std=round(cv_std, 4),
                     val_rmse=round(val_rmse_of(pipe), 4), test_rmse="", test_mae="", test_r2="", notes=notes))
    pipes[run_id] = pipe


def cv_of(pipe):
    s = -cross_val_score(pipe, X_train, y_train, cv=KF, scoring=NEG_RMSE)
    return float(s.mean()), float(s.std())


lin_pipe = make_pipeline(LinearRegression(), freq_counts, linear=True)
add_run("R01", "LinearRegression", {}, lin_pipe, *cv_of(lin_pipe), "drop-first one-hot")
add_run("R02", "KNeighborsRegressor", {"n_neighbors": best_k}, make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq_counts),
        knn_cv, knn_cv_std, "k chosen by 5-fold CV (task 3)")
for rid, nm, gs in [("R03", "Ridge", ridge_gs), ("R04", "Lasso", lasso_gs), ("R05", "ElasticNet", enet_gs)]:
    add_run(rid, nm, gs.best_params_, clone(gs.best_estimator_), *gs_row(gs),
            "exhaustive grid search" + (" (family tuned by grid)" if nm == "ElasticNet" else ""))
rf_pipe = make_pipeline(RandomForestRegressor(**RF_PARAMS), freq_counts)
add_run("R06", "RandomForestRegressor", {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"}, rf_pipe,
        *cv_of(rf_pipe), "constrained so the pickle stays small")
xgb_fixed = make_pipeline(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8,
                                       colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=N_JOBS), freq_counts)
add_run("R07", "XGBRegressor", {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
                                "colsample_bytree": 0.8}, xgb_fixed, *cv_of(xgb_fixed),
        "tree count from early stopping on the validation split; no early stopping inside CV")
log("task 6 base runs done")

space = {"model__n_estimators": randint(100, 350), "model__learning_rate": loguniform(0.02, 0.2),
         "model__max_depth": randint(3, 7), "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 11),
         "model__reg_lambda": loguniform(0.5, 20)}
xgb_base = make_pipeline(XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=N_JOBS), freq_counts)
rs = RandomizedSearchCV(xgb_base, space, n_iter=20, cv=KF, scoring=NEG_RMSE, random_state=SEED, refit=False,
                        n_jobs=1).fit(X_train, y_train)
for i, params in enumerate(rs.cv_results_["params"]):
    add_run(f"R{8 + i:02d}", "XGBRegressor", params, clone(xgb_base).set_params(**params),
            -rs.cv_results_["mean_test_score"][i], rs.cv_results_["std_test_score"][i], "randomised search config")
log("task 6 randomised search done")

best = min(runs, key=lambda r: r["cv_rmse_mean"])       # chosen on cross-validation only
final_pipe = clone(pipes[best["run_id"]]).fit(X_train, y_train)
pred_test = final_pipe.predict(X_test)
t_rmse, t_mae, t_r2 = rmse(y_test, pred_test), float(mean_absolute_error(y_test, pred_test)), float(r2_score(y_test, pred_test))
final_row = dict(best, run_id="FINAL", test_rmse=round(t_rmse, 4), test_mae=round(t_mae, 4), test_r2=round(t_r2, 4),
                 notes=f"chosen from {best['run_id']} by lowest cv_rmse_mean; val_rmse from the fit on the 80% part; refit on all of train")
columns = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
           "test_rmse", "test_mae", "test_r2", "notes"]
log_df = pd.DataFrame(runs + [final_row])[columns]
log_df.to_csv("experiments/experiment_log.csv", index=False)

check = pd.read_csv("experiments/experiment_log.csv", dtype=str, keep_default_na=False)
assert len(check) - 1 >= 12 and list(check.columns) == columns
assert check["data_version"].nunique() == 1 and len(check["data_version"].iloc[0]) == 64
assert (check["run_id"] == "FINAL").sum() == 1
assert (check.loc[check.run_id != "FINAL", ["test_rmse", "test_mae", "test_r2"]] == "").all().all()
assert not check["params_json"].str.contains("early_stopping_rounds").any()
reduction = 1 - t_rmse / base_rmse

rep.add("\n## 6. Validation protocol, tuning and experiment tracking\n")
rep.add("Protocol: 5-fold cross-validation (shuffle, seed 42) on the training set picks hyper-parameters and the "
        "model; the ETA validation split gives `val_rmse` (fit on the other 80%); the test set is used once, for the "
        "single chosen model. An exhaustive grid search tuned Ridge, Lasso and ElasticNet, and a randomised search "
        "(20 sampled configurations, 5-fold CV) tuned XGBoost. Every run is in `experiments/experiment_log.csv` "
        f"({len(runs)} runs plus one FINAL row; `data_version` is the SHA-256 of `data/train.csv`).\n")
top_runs = sorted(runs, key=lambda r: r["cv_rmse_mean"])[:8]
rep.table(["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"],
          [(r["run_id"], r["model"], r["cv_rmse_mean"], r["cv_rmse_std"], r["val_rmse"]) for r in top_runs])
rep.add(f"Chosen: **{best['run_id']}** ({best['model']}), lowest cross-validated RMSE ({best['cv_rmse_mean']:.4f}). "
        f"Parameters: `{best['params_json']}`.\n")
ranked = sorted(runs, key=lambda r: r["cv_rmse_mean"])
gap = ranked[1]["cv_rmse_mean"] - ranked[0]["cv_rmse_mean"]
if gap < ranked[0]["cv_rmse_std"]:
    rep.add(f"**Near-tie:** the runner-up ({ranked[1]['run_id']}, {ranked[1]['model']}) is only {gap:.4f} min behind, far "
            f"inside one fold standard deviation ({ranked[0]['cv_rmse_std']:.3f} min), so these models are statistically "
            "indistinguishable here; the choice follows the stated criterion (lowest cross-validated RMSE). That tree "
            "ensembles do not beat the regularised linear models is consistent with a target that is close to linear in "
            "distance, weather and rider load.\n")
rep.table(["Final model on the test set (FINAL row)", "Value"], [
    ("Test RMSE", f"{t_rmse:.3f} min"), ("Test MAE", f"{t_mae:.3f} min"), ("Test R-squared", f"{t_r2:.4f}"),
    ("Baseline test RMSE", f"{base_rmse:.3f} min"), ("Reduction versus baseline", f"{reduction:.1%}"),
    ("Success criterion (>= 30% reduction)", "**MET**" if reduction >= 0.30 else "**NOT MET**")])
log(f"FINAL = {best['run_id']} test RMSE {t_rmse:.3f} (baseline {base_rmse:.3f}, reduction {reduction:.1%})")

# ------------------------------------------------------------------ task 7: residual and segment analysis
resid = y_test.to_numpy() - pred_test
band = distance_band(X_test["distance_km"])
rep.add("\n## 7. Residual and segment analysis (test set, final model)\n")
rep.add(f"Residual = actual minus predicted: mean {resid.mean():+.3f} min, standard deviation {resid.std(ddof=1):.3f} min.\n")


def seg_row(label, mask):
    r = resid[np.asarray(mask)]
    return (label, len(r), f"{rmse(r, 0):.3f}", f"{r.std(ddof=1):.3f}", f"{r.mean():+.3f}")


rep.add("RMSE by city:\n")
rep.table(["City", "Orders", "RMSE (min)", "Residual SD", "Residual mean"],
          [seg_row(c, (X_test["city"] == c).to_numpy()) for c in sorted(X_test["city"].unique())])
lo, hi = BAND_EDGES
rep.add(f"RMSE by distance band (cut points {lo:g} km and {hi:g} km; short < {lo:g}, medium {lo:g} to < {hi:g}, long >= {hi:g}). "
        "Orders with a missing `distance_km` fall in no band and form a separate row:\n")
band_rows = [seg_row(f"{b} ({d})", (band == b).to_numpy()) for b, d in
             [("short", f"< {lo:g} km"), ("medium", f"{lo:g} to < {hi:g} km"), ("long", f">= {hi:g} km")]]
band_rows.append(seg_row("distance missing", (band == "missing").to_numpy()))
rep.table(["Segment", "Orders", "RMSE (min)", "Residual SD", "Residual mean"], band_rows)
sd = {b: float(resid[(band == b).to_numpy()].std(ddof=1)) for b in ["short", "medium", "long"]}
grows = sd["short"] < sd["medium"] < sd["long"]
rep.add(f"Residual standard deviation by band: short {sd['short']:.2f}, medium {sd['medium']:.2f}, long {sd['long']:.2f} min. "
        + ("The spread of errors **widens with distance**, so the estimate should be shown as a range that gets wider "
           "for long trips rather than as one exact number." if grows else
           "The spread of errors does **not** widen steadily with distance in these bands, so a single estimate with one "
           "common margin is defensible; check the segment table for where it is least reliable.") + "\n")
segments = {f"city {c}": rmse(resid[(X_test['city'] == c).to_numpy()], 0) for c in X_test["city"].unique()}
segments.update({f"{b} distance": rmse(resid[(band == b).to_numpy()], 0) for b in ["short", "medium", "long", "missing"]})
worst = max(segments, key=segments.get)
rep.add(f"**In business terms:** a typical estimate is off by about {t_mae:.1f} minutes (mean absolute error), and the "
        f"RMSE of {t_rmse:.1f} minutes means that occasional misses are larger.\n")
if segments["missing distance"] > 2 * t_rmse:
    rep.add(f"Orders with no known distance are the weak spot (RMSE {segments['missing distance']:.1f} min, about "
            f"{segments['missing distance'] / t_rmse:.1f} times the overall error) because the pipeline can only fill in a "
            "typical distance; such orders should show a wider range, or the distance should be obtained before the "
            "estimate is displayed.\n")
rep.add(f"**Limitations:** the model is least reliable for the *{worst}* segment (RMSE {segments[worst]:.1f} min versus "
        f"{t_rmse:.1f} overall), and it is trained on four months of synthetic data from five cities, so it cannot "
        "anticipate events outside that range. It also assumes `rider_load` is available when the estimate is produced.\n")

# ------------------------------------------------------------------ task 8: artefact
path = Path("models/eta_pipeline.joblib")
joblib.dump(final_pipe, path, compress=3)
size_mb = path.stat().st_size / 1e6
size_kb = path.stat().st_size / 1e3
assert size_mb < 25, f"model file is {size_mb:.1f} MB (limit 25 MB)"
reloaded = joblib.load(path)
sample = X_test.head(5)
assert np.allclose(reloaded.predict(sample), final_pipe.predict(sample)) and np.isfinite(reloaded.predict(sample)).all()
sha = sha256_file(path)
print(f"models/eta_pipeline.joblib: {size_kb:,.1f} KB ({size_mb:.3f} MB), SHA-256 {sha}")
rep.add("\n## 8. Artefact\n")
rep.table(["Item", "Value"], [("File", "`models/eta_pipeline.joblib`"), ("Size", f"{size_kb:,.1f} KB ({size_mb:.3f} MB; limit 25 MB)"),
                              ("SHA-256", f"`{sha}`"),
                              ("Check", "reloaded and used to predict five rows of `data/test.csv`")])
rep.add("**Security:** a joblib/pickle model file can run arbitrary code when loaded, so never load a model file "
        "from an untrusted source.\n")
log("Stage 1 complete")