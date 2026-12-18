"""Part C: customer segmentation, anomaly detection and item-based collaborative filtering.

Run from the repository root (after Part A has created data/train.csv and data/test.csv):
    python scripts/partC_segments.py
Writes: reports/partC_customer_intelligence.md
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.report_utils import Report

SEED = 42
FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
rep = Report("reports/partC_customer_intelligence.md", "Part C: customer segmentation, anomaly detection and recommendation")

# =========================================================================================
# Task 1: K-Means segmentation, K = 2..7
# =========================================================================================
cust = pd.read_csv("data/customers.csv")
Z = StandardScaler().fit_transform(cust[FEATURES])
D = squareform(pdist(Z))                                     # all pairwise distances (1,800 x 1,800)


def dunn_index(dist: np.ndarray, labels: np.ndarray) -> float:
    """Minimum distance between points of different clusters divided by the maximum distance
    between two points of the same cluster (from the definition)."""
    same = labels[:, None] == labels[None, :]
    return float(dist[~same].min() / dist[same].max())


models, rows = {}, []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    models[k] = km
    rows.append((k, float(km.inertia_), dunn_index(D, km.labels_)))
wss = {k: w for k, w, _ in rows}
dunn = {k: d for k, _, d in rows}
drop = {k: wss[k - 1] - wss[k] for k in range(3, 8)}
ratio = {k: drop[k] / drop[k + 1] for k in range(3, 7)}       # how sharply the improvement flattens after k
K = max(ratio, key=ratio.get)                                 # elbow: the last big drop before the curve flattens
best_dunn_k = max(dunn, key=dunn.get)

rep.add("## 1. Segmentation: K-Means with K from 2 to 7\n")
rep.add("The four behavioural columns are standardised (mean 0, standard deviation 1); K-Means uses 10 initialisations "
        "and seed 42. Dunn index = minimum distance between points of different clusters divided by the maximum "
        "distance between two points of the same cluster, computed from the definition on all 1,800 customers.\n")
rep.table(["K", "Within-cluster sum of squares", "WSS drop from K-1", "Dunn index"],
          [(k, f"{w:,.2f}", "-" if k == 2 else f"{drop[k]:,.2f} ({drop[k] / wss[k - 1]:.1%})", f"{d:.4f}") for k, w, d in rows])
rep.add(f"**Reading the elbow:** the WSS falls by {drop[K]:,.1f} when going to K = {K} but only by {drop[K + 1]:,.1f} when "
        f"adding a further cluster, so the improvement per extra cluster flattens by a factor of {ratio[K]:.1f} right after "
        f"K = {K} (the largest such change in the table).\n")
if K == best_dunn_k:
    others = [d for k_, d in dunn.items() if k_ != K]
    dunn_note = (f"The Dunn index agrees: it is highest at K = {K} ({dunn[K]:.4f}), against at most {max(others):.4f} for the "
                 "other values of K, so the clusters at the elbow are also the best separated")
else:
    dunn_note = (f"The Dunn index is highest at K = {best_dunn_k} ({dunn[best_dunn_k]:.4f}) while it is {dunn[K]:.4f} at K = {K}")
rep.add(f"**Choice: K = {K}.** The elbow in WSS points to K = {K}. {dunn_note}. The Dunn index depends on just two extreme "
        "point pairs (the closest pair across clusters and the widest pair inside a cluster), so it is a noisy separation "
        "check; it is used here to confirm that the elbow solution does not separate clusters worse than its neighbours, not "
        "to override the elbow.\n")

# =========================================================================================
# Task 2: profiles and PCA
# =========================================================================================
km = models[K]
cust["segment"] = km.labels_
profile = cust.groupby("segment")[FEATURES].mean()
sizes = cust["segment"].value_counts().sort_index()

NAMES_ACTIONS = {
    "late": ("Late-night big spenders", "Offer a late-night premium bundle and add rider capacity after 10 pm, with free delivery above INR 600 on late orders."),
    "promo": ("Promo-driven regulars", "Replace per-order promo codes with a monthly loyalty tier (for example free delivery after the 8th order) to protect margin."),
    "light": ("Occasional light users", "Send a reorder nudge (INR 50 off the next order within 7 days) to lift order frequency."),
}
names = {}
if K == 3:
    late_seg = int(profile["late_night_share"].idxmax())
    promo_seg = int(profile.drop(index=late_seg)["promo_share"].idxmax())
    light_seg = [s for s in profile.index if s not in (late_seg, promo_seg)][0]
    for seg, key in [(late_seg, "late"), (promo_seg, "promo"), (light_seg, "light")]:
        names[seg] = NAMES_ACTIONS[key]
else:                                                         # generic fallback for any other K
    z_means = (profile - profile.mean()) / profile.std(ddof=0)
    for seg in profile.index:
        top = z_means.loc[seg].abs().idxmax()
        names[seg] = (f"Segment {seg} ({'high' if z_means.loc[seg, top] > 0 else 'low'} {top})",
                      f"Design an offer around the segment's most distinctive trait ({top}).")

rep.add(f"\n## 2. Segment profiles (K = {K}) and PCA\n")
rep.add("Means of the original (unscaled) features:\n")
rep.table(["Segment", "Business name", "Customers", "monthly_orders", "avg_order_value_inr", "promo_share",
           "late_night_share", "Recommended action"],
          [(s, names[s][0], f"{sizes[s]:,} ({sizes[s] / len(cust):.1%})", *(f"{profile.loc[s, f]:.2f}" for f in FEATURES), names[s][1])
           for s in profile.index])

pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6, "explained-variance ratios do not sum to 1"
cum = np.cumsum(evr)
n95 = int(np.searchsorted(cum, 0.95) + 1)
centroids_2d = pca.transform(km.cluster_centers_)[:, :2]
rep.add("PCA fitted on the four standardised features:\n")
rep.table(["Component", "Explained variance ratio", "Cumulative"], [(f"PC{i + 1}", f"{r:.6f}", f"{c:.6f}") for i, (r, c) in enumerate(zip(evr, cum))])
rep.add(f"The ratios sum to {evr.sum():.6f} (checked to 1e-6). **{n95} components** are needed to keep at least 95% of the variance.\n")
rep.add("Two-dimensional PCA coordinates of each cluster centroid:\n")
rep.table(["Segment", "Business name", "PC1", "PC2"], [(s, names[s][0], f"{centroids_2d[i, 0]:+.3f}", f"{centroids_2d[i, 1]:+.3f}") for i, s in enumerate(profile.index)])
rep.add(f"**Limitation of PCA for these data:** PCA is linear and keeps only directions of large variance, and the first two "
        f"components retain {cum[1]:.1%} of it, so a 2-D plot hides the other {1 - cum[1]:.1%}. Each component also mixes all four "
        "business features, which makes it hard to explain to a marketing team and gives no guarantee that the segments differ "
        "along the high-variance directions.\n")

# =========================================================================================
# Task 3 and 4: anomaly detection
# =========================================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth_present = int(orders["order_id"].isin(truth).sum())
IF_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X_if = orders[IF_FEATURES].fillna(orders[IF_FEATURES].median())     # median imputation


def score(name: str, flagged: np.ndarray) -> dict:
    ids = set(orders.loc[flagged, "order_id"])
    tp = len(ids & truth)
    p = tp / len(ids) if ids else 0.0
    r = tp / truth_present
    return dict(method=name, flagged=int(flagged.sum()), tp=tp, precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)


value = orders["order_value_inr"]
mean_v, sd_v = float(value.mean()), float(value.std(ddof=0))
z_cut = mean_v + 3 * sd_v
q1, q3 = value.quantile([0.25, 0.75])
iqr_hi, iqr_lo = float(q3 + 1.5 * (q3 - q1)), float(q1 - 1.5 * (q3 - q1))
res = [score("(a) z-score, abs(z) > 3", ((value - mean_v) / sd_v).abs().to_numpy() > 3),
       score("(b) IQR rule (1.5 x IQR)", ((value < iqr_lo) | (value > iqr_hi)).to_numpy())]
if_flags = {}
for c in (0.005, 0.01, 0.02):
    if_flags[c] = IsolationForest(contamination=c, random_state=SEED).fit_predict(X_if) == -1
res.append(score("(c) Isolation forest, contamination 0.01", if_flags[0.01]))
fmt = lambda r: (r["method"], f"{r['flagged']:,}", r["tp"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}")
H = ["Method", "Flagged", "True positives", "Precision", "Recall", "F1"]

rep.add("\n## 3. Anomaly detection, three methods\n")
rep.add(f"Cleaned orders, training and test together ({len(orders):,} rows); missing numeric values are filled with the median "
        f"for the isolation forest. Ground truth: `anomaly_truth.csv` ({truth_present} injected abnormal baskets present). "
        f"z-score cut-off: mean + 3 x SD = {z_cut:,.0f} INR (mean {mean_v:,.0f}, SD {sd_v:,.0f}). IQR fences: {iqr_lo:,.0f} to {iqr_hi:,.0f} INR. "
        "Isolation forest on items, order_value_inr, distance_km, prep_time_min, rider_load.\n")
rep.table(H, [fmt(r) for r in res])

rep.add("## 4. Sensitivity and limits\n")
sens = [score(f"Isolation forest, contamination {c}", if_flags[c]) for c in (0.005, 0.01, 0.02)]
rep.table(["Contamination", "Flagged", "True positives", "Precision", "Recall", "F1"],
          [(r["method"].split()[-1], f"{r['flagged']:,}", r["tp"], f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}") for r in sens])

train_skew = float(pd.read_csv("data/train.csv")["order_value_inr"].skew())     # the Part A figure (training set)
min_anomaly = float(orders.loc[orders["order_id"].isin(truth), "order_value_inr"].min())
all_rows = res + sens
best = max(res, key=lambda r: r["f1"])
z_row = res[0]
masked = z_row["tp"] < truth_present
fp_z = z_row["flagged"] - z_row["tp"]
deploy = (f"I would deploy the {best['method']}: it has the best F1 in the table ({best['f1']:.3f}; precision "
          f"{best['precision']:.3f}, recall {best['recall']:.3f}). A z-score rule fails when strong skew pushes legitimate large "
          "values past the cut-off, and when many extreme values inflate the mean and standard deviation so the cut-off rises "
          f"above real anomalies (masking). Skewness of order_value_inr is {train_skew:.1f} (Part A), so strong skew is present; "
          f"masking is {'present' if masked else 'not present'}: the {truth_present} extremes lift the SD to {sd_v:,.0f}, but the "
          f"cut-off ({z_cut:,.0f}) stays {'above' if masked else 'below'} the smallest injected basket ({min_anomaly:,.0f}), and "
          + ("no ordinary basket crosses it." if fp_z == 0 else f"{fp_z} ordinary basket(s) cross it."))
assert len(deploy.split()) <= 120, f"deployment paragraph has {len(deploy.split())} words"
rep.add(f"**Deployment ({len(deploy.split())} words):** {deploy}\n")

# =========================================================================================
# Task 5: item-based collaborative filtering
# =========================================================================================
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = int(ratings["user_id"].max()), int(ratings["restaurant_id"].max())
sparsity = 1 - len(ratings) / (n_users * n_items)


def fit_item_cf(df: pd.DataFrame) -> dict:
    """User means, mean-centred ratings and item-item cosine similarity (unrated counts as 0)."""
    R = np.zeros((n_users + 1, n_items + 1))
    known = np.zeros_like(R, dtype=bool)
    R[df["user_id"], df["restaurant_id"]] = df["rating"]
    known[df["user_id"], df["restaurant_id"]] = True
    counts = known.sum(axis=1)
    global_mean = float(df["rating"].mean())
    user_mean = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), global_mean)
    C = np.where(known, R - user_mean[:, None], 0.0)
    norms = np.sqrt((C ** 2).sum(axis=0))
    denom = np.outer(norms, norms)
    S = np.divide(C.T @ C, denom, out=np.zeros_like(denom), where=denom > 0)
    return dict(global_mean=global_mean, user_mean=user_mean, counts=counts, known=known, C=C, S=S)


def predict(model: dict, u: int, i: int) -> tuple[float, str]:
    """Mean of u plus similarity-weighted centred ratings of the (at most) 10 most similar rated restaurants."""
    if model["counts"][u] == 0:
        return model["global_mean"], "no training rating"
    rated = np.where(model["known"][u])[0]
    rated = rated[rated != i]
    sims = model["S"][i, rated]
    keep = sims > 0
    rated, sims = rated[keep], sims[keep]
    if len(rated) == 0:
        return float(model["user_mean"][u]), "no neighbour"
    order = np.lexsort((rated, -sims))[:10]                   # highest similarity first, ties by smaller restaurant_id
    rated, sims = rated[order], sims[order]
    return float(model["user_mean"][u] + (sims * model["C"][u, rated]).sum() / np.abs(sims).sum()), "neighbours"


train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = fit_item_cf(train_r)                                     # fitted on the 80% training ratings only
out = [predict(cf, int(u), int(i)) for u, i in zip(test_r["user_id"], test_r["restaurant_id"])]
pred_item = np.array([p for p, _ in out])
kinds = pd.Series([k for _, k in out]).value_counts()
rmse_global = float(np.sqrt(((test_r["rating"] - train_r["rating"].mean()) ** 2).mean()))
rmse_item = float(np.sqrt(((test_r["rating"].to_numpy() - pred_item) ** 2).mean()))
assert rmse_item < rmse_global, "item-based predictor is not better than the global mean"
per_user = ratings.groupby("user_id").size()
per_item = ratings.groupby("restaurant_id").size()
share_nb = kinds.get("neighbours", 0) / len(out)

rep.add("\n## 5. Item-based collaborative filtering\n")
rep.table(["Matrix", "Value"], [("Users x restaurants", f"{n_users:,} x {n_items}"), ("Observed ratings", f"{len(ratings):,}"),
                                ("Sparsity (share of empty cells)", f"{sparsity:.2%}"),
                                ("Average ratings per user / per restaurant", f"{per_user.mean():.1f} / {per_item.mean():.0f}")])
rep.add(f"Hold-out: 20% of the ratings at random (seed 42): {len(train_r):,} training and {len(test_r):,} test ratings. The "
        "user means and the item-item cosine similarities (between mean-centred restaurant columns, an unrated entry counting as 0) "
        "are fitted on the training ratings only.\n")
rep.add("**Neighbour rule:** for user u and restaurant i, take the restaurants u rated in the training data that have positive "
        "similarity to i, keep the (at most) 10 with the highest similarity (ties by smaller restaurant_id), and predict "
        "u's mean + sum(similarity x u's centred rating) / sum(|similarity|). With no positive-similarity neighbour, predict u's "
        "mean; with no training rating at all, predict the global training mean.\n")
rep.table(["Predictor", "Test RMSE"], [("(i) Global training mean", f"{rmse_global:.4f}"), ("(ii) Item-based, 10 neighbours", f"{rmse_item:.4f}")])
rep.add(f"The item-based predictor is lower by {rmse_global - rmse_item:.4f}. Reason from the sparsity: with {sparsity:.1%} of the "
        f"matrix empty, a user has only {per_user.mean():.1f} ratings on average, so the global mean ignores individual taste, "
        f"but each restaurant has about {per_item.mean():.0f} ratings, so item-item similarities are well estimated and let those few "
        f"ratings carry over to similar restaurants. {share_nb:.1%} of the test predictions used neighbours; the rest fell back "
        f"to the user's mean ({kinds.get('no neighbour', 0)}) or the global mean ({kinds.get('no training rating', 0)}).\n")

full = fit_item_cf(ratings)                                   # refit on ALL ratings for the final lists
rep.add("### Top-5 recommendations (refit on all ratings; restaurants the user already rated are excluded)\n")
for u in (1, 2, 3):
    rated = set(ratings.loc[ratings["user_id"] == u, "restaurant_id"])
    cands = sorted(((round(predict(full, u, i)[0], 6), i) for i in range(1, n_items + 1) if i not in rated),
                   key=lambda t: (-t[0], t[1]))[:5]
    assert not rated & {i for _, i in cands}, "a recommended restaurant was already rated"
    u_ratings = sorted(ratings.loc[ratings["user_id"] == u, "rating"])
    rep.add(f"**User {u}** ({len(u_ratings)} ratings, values {u_ratings}, mean {np.mean(u_ratings):.3f}):\n")
    rep.table(["Rank", "restaurant_id", "Predicted rating"], [(r + 1, i, f"{p:.4f}") for r, (p, i) in enumerate(cands)])
    if len({p for p, _ in cands}) == 1:
        rated_items = np.array(sorted(rated))
        best_centred = float(full["C"][u, rated_items].max())
        explained = abs(cands[0][0] - full["user_mean"][u] - best_centred) < 1e-6
        rep.add(f"All five predictions are tied at {cands[0][0]:.4f}, so the smaller-restaurant_id rule decides the list. This "
                f"value is not the user's mean ({np.mean(u_ratings):.3f}). "
                + (f"It equals the mean plus the largest centred rating ({best_centred:+.3f}): the neighbours with positive "
                   "similarity to these candidates are all restaurants the user rated highest, so the prediction is that rating itself.\n"
                   if explained else "\n"))

print(f"Segments: K = {K} | Anomaly F1: " + ", ".join(f"{r['method'][:3]} {r['f1']:.3f}" for r in res))
print(f"CF: sparsity {sparsity:.2%} | RMSE global {rmse_global:.4f}, item-based {rmse_item:.4f}")
print("Report written to reports/partC_customer_intelligence.md")