"""Part A: clean, audit, split, impute, merge, NumPy check, EDA and hypothesis tests.

Run from the repository root:   python scripts/partA_data_audit.py
Writes: data/train.csv, test.csv, train_imputed.csv, test_imputed.csv and reports/partA_data_audit.md

Training-only rule: after the split, every fence, median, mode, skewness, correlation and
test statistic below is computed from the training data. The test files are only
transformed with training values and saved; they are never used to learn anything.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # make `src` importable
os.chdir(ROOT)                  # all paths below are relative to the repository root

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (AUDIT_PATH, EXPECTED_CITIES, MISSING_COLS, TS_END, TS_START,
                          check_cleaned_orders, clean_orders, flag_outliers,
                          impute_train_test, iqr_fences, learn_fill_values,
                          load_raw_orders, log_step, split_orders)

ALPHA = 0.05
SEED = 42


# ---------------------------------------------------------------- report helpers
def add(text: str = "") -> None:
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def fp(p: float) -> str:
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.3e}"


def verdict(p: float, if_reject: str, if_keep: str) -> str:
    if p < ALPHA:
        return f"Reject H0 (p = {fp(p)} < {ALPHA}): {if_reject}"
    return f"Fail to reject H0 (p = {fp(p)} >= {ALPHA}): {if_keep}"


def test_table(title, h0, h1, stat_name, stat, p, decision, extra=()) -> None:
    rows = [("H0", h0), ("H1", h1), (stat_name, f"{stat:.4f}"), ("p-value", fp(p)),
            ("Significance level", ALPHA)] + list(extra) + [("Decision", decision)]
    add(f"### {title}\n")
    add(md_table(["Field", "Value"], rows))


# ---------------------------------------------------------------- tasks 2 and 3: clean + assert
raw = load_raw_orders()
clean = clean_orders(raw)            # writes the cleaning-step table
check_cleaned_orders(clean)          # task 3 assertions
print(f"Cleaned rows: {len(clean):,} (raw rows: {len(raw):,})")

# Data-quality defect counts (raw file after exact-duplicate removal; used in task 7)
rd = raw.drop_duplicates()
n_items0 = int((rd["items"] == 0).sum())
n_dist_neg = int((rd["distance_km"] < 0).sum())
n_accuracy = int(((rd["items"] == 0) | (rd["distance_km"] < 0)).sum())
na_text = rd["weather"].str.strip() == "NA"
n_missing_blank = int(rd[MISSING_COLS].isna().sum().sum())
n_complete_cells = n_missing_blank + int(na_text.sum())
n_complete_rows = int((rd[MISSING_COLS].isna().any(axis=1) | na_text).sum())
day_first = rd["order_ts"].str.match(r"^\d{2}/\d{2}/\d{4}")
city_bad = ~rd["city"].isin(EXPECTED_CITIES)
value_text = rd["order_value_inr"].astype(str).str.contains("INR")
n_consistency = int((day_first | city_bad | value_text).sum())
n_outside = int(((clean["order_ts"] < TS_START) | (clean["order_ts"] > TS_END)).sum())

# ---------------------------------------------------------------- task 4: split, flag, impute
train, test = split_orders(clean)                    # seed 42, stratified on cancelled
train, test = flag_outliers(train, test)             # fences from train only
low, high = iqr_fences(train["order_value_inr"])
flag_tr, flag_te = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
train.to_csv("data/train.csv", index=False)          # keep missing values
test.to_csv("data/test.csv", index=False)

fills = {c: v for c, v in learn_fill_values(train).items() if train[c].isna().any()}
train_imp, test_imp = impute_train_test(train, test)  # asserts zero missing
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)

log_step("Split: train (80%, seed 42, stratified on cancelled)", train,
         note=f"cancel rate {train['cancelled'].mean():.2%}")
log_step("Split: test (20%)", test, note=f"cancel rate {test['cancelled'].mean():.2%}")
log_step("Outlier flag: train", train,
         note=f"{flag_tr:,} flagged ({flag_tr / len(train):.2%}), kept; IQR fences {low:,.1f} to {high:,.1f}")
log_step("Outlier flag: test", test,
         note=f"{flag_te:,} flagged ({flag_te / len(test):.2%}), kept; train fences")
log_step("Imputation: train", train_imp, note="medians (numeric) and mode (weather) from train")
log_step("Imputation: test", test_imp, note="train medians and mode applied")

add("\n## Training-only statistics\n")
add("The split (seed 42, stratified on `cancelled`) happens before any statistic. The IQR fences, "
    "imputation values, skewness, correlations and hypothesis tests below come from the training "
    "set only; `data/test.csv` and `data/test_imputed.csv` were never used to learn anything.\n")
add(md_table(["Item", "Value (learned on train)"],
             [("order_value_inr IQR fences", f"{low:,.2f} to {high:,.2f}")]
             + [(f"Imputation value: {c}", v) for c, v in fills.items()]))
add(md_table(["Set", "Rows", "Flagged is_value_outlier", "Share"],
             [("train", f"{len(train):,}", f"{flag_tr:,}", f"{flag_tr / len(train):.2%}"),
              ("test", f"{len(test):,}", f"{flag_te:,}", f"{flag_te / len(test):.2%}")]))
print(f"Train rows: {len(train):,} | test rows: {len(test):,} | outliers flagged: train {flag_tr}, test {flag_te}")

# ---------------------------------------------------------------- task 5: merge + pandas tables
tr = pd.read_csv("data/train_imputed.csv", parse_dates=["order_ts"])
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns="city")   # avoid a duplicate city column
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all(), "orders without a matching restaurant"
assert (m["_merge_customer"] != "left_only").all(), "orders without a matching customer"

by_city_weather = (m.groupby(["city", "weather"])
                   .agg(mean_delivery_min=("delivery_time_min", "mean"),
                        orders=("order_id", "count"),
                        cancel_rate=("cancelled", "mean"))
                   .reset_index())
late_pct = (m["delivery_time_min"] > 60).groupby(m["city"]).mean().mul(100)

add("\n## Merged training table (imputed train + restaurants + customers)\n")
add(f"Left joins with `indicator`: no row is `left_only` in `_merge_restaurant` or `_merge_customer` "
    f"({len(m):,} rows).\n")
add("### Delivery time, orders and cancellation rate by city and weather\n")
add(md_table(["city", "weather", "mean delivery (min)", "orders", "cancel rate"],
             [(r.city, r.weather, f"{r.mean_delivery_min:.3f}", f"{r.orders:,}", f"{r.cancel_rate:.4f}")
              for r in by_city_weather.itertuples()]))
add("### Share of orders with delivery_time_min above 60, by city\n")
add(md_table(["city", "% above 60 min"], [(c, f"{v:.3f}") for c, v in late_pct.items()]))

# ---------------------------------------------------------------- task 6: NumPy recomputation
d = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].to_numpy(dtype=str)
weather_arr = m["weather"].to_numpy(dtype=str)
cities, weathers = np.unique(city_arr), np.unique(weather_arr)

city_mask = city_arr[:, None] == cities[None, :]          # (n, 5) boolean
weather_mask = weather_arr[:, None] == weathers[None, :]  # (n, 3) boolean
np_late_pct = (city_mask & (d > 60)[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100
cell_mask = city_mask[:, :, None] & weather_mask[:, None, :]       # (n, 5, 3)
np_mean = np.where(cell_mask, d[:, None, None], 0.0).sum(axis=0) / cell_mask.sum(axis=0)

pd_matrix = by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_min")
assert list(pd_matrix.index) == list(cities) and list(pd_matrix.columns) == list(weathers)
assert list(late_pct.index) == list(cities)
diff_pct = float(np.abs(np_late_pct - late_pct.to_numpy()).max())
diff_mat = float(np.abs(np_mean - pd_matrix.to_numpy()).max())
assert diff_pct < 1e-6, f"per-city percentage differs by {diff_pct}"
assert diff_mat < 1e-6, f"city x weather matrix differs by {diff_mat}"
print(f"NumPy vs pandas: max abs diff % above 60 = {diff_pct:.3e}, 5x3 matrix = {diff_mat:.3e}")

add("\n## NumPy check\n")
add("Boolean masks and axis operations (no row loops) recompute both pandas tables.\n")
add(md_table(["Quantity", "Max absolute difference vs pandas", "Tolerance"],
             [("% above 60 min per city (5 values)", f"{diff_pct:.3e}", "1e-6"),
              ("Mean delivery time, city x weather (5 x 3)", f"{diff_mat:.3e}", "1e-6")]))
add("5 x 3 matrix of mean delivery time (rows = city, columns = weather):\n")
add(md_table(["city"] + list(weathers),
             [[c] + [f"{v:.3f}" for v in row] for c, row in zip(cities, np_mean)]))

# ---------------------------------------------------------------- task 7: EDA (training set)
add("\n## Exploratory analysis (training set)\n")
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append((col, f"{m[col].skew():.3f}", f"{np.log1p(m[col]).skew():.3f}"))
add("### Skewness before and after log1p transform\n")
add(md_table(["Column", "Skewness (raw)", "Skewness (log1p)"], skew_rows))

id_and_outcome = {"order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued"}
cands = [c for c in m.select_dtypes("number").columns if c not in id_and_outcome]
corr = m[cands].corrwith(m["delivery_time_min"])
top3 = corr.abs().sort_values(ascending=False).head(3).index
add("### Three features most correlated with delivery_time_min (Pearson)\n")
add("IDs and the outcome columns `cancelled` and `refund_issued` are excluded.\n")
add(md_table(["Feature", "Correlation"], [(c, f"{corr[c]:+.4f}") for c in top3]))

add("### Data-quality table\n")
add("Counts are on the raw file after exact-duplicate removal (12,000 unique orders), so they "
    "tie to the cleaning log (timeliness is checked on the cleaned data).\n")
add(md_table(["Dimension", "Defect found", "Rows affected", "Fixed by"], [
    ("Accuracy", f"impossible item counts ({n_items0}) and negative distances ({n_dist_neg})",
     f"{n_accuracy:,}", "Cleaning step 4"),
    ("Completeness", f"{n_missing_blank:,} empty cells plus {int(na_text.sum()):,} cells with the text NA "
     "(distance_km, prep_time_min, rider_load, weather)",
     f"{n_complete_rows:,} rows ({n_complete_cells:,} cells)",
     "Cleaning step 2 turns NA into a true missing value; imputation (task 4) fills the gaps"),
    ("Consistency", f"two date formats ({int(day_first.sum()):,} day-first), city spelling/case/spaces "
     f"({int(city_bad.sum()):,}), order values stored as text ({int(value_text.sum()):,})",
     f"{n_consistency:,}", "Cleaning steps 2 (city) and 3 (dates, values)"),
    ("Timeliness", f"timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59 (this also covers "
     "any later or future date)", f"{n_outside}", "None needed (task 3 assertion confirms 0 rows)"),
]))

# ---------------------------------------------------------------- task 8: hypothesis tests
add("\n## Hypothesis tests (imputed training set, alpha = 0.05)\n")

# Test 1: clear vs rain
clear = m.loc[m["weather"] == "clear", "delivery_time_min"]
rain = m.loc[m["weather"] == "rain", "delivery_time_min"]
w_clear, p_clear = stats.shapiro(clear.sample(500, random_state=SEED))
w_rain, p_rain = stats.shapiro(rain.sample(500, random_state=SEED))
normal = (p_clear > ALPHA) and (p_rain > ALPHA)
normality_rows = [("Shapiro-Wilk, clear (n = 500)", f"W = {w_clear:.4f}, p = {fp(p_clear)}"),
                  ("Shapiro-Wilk, rain (n = 500)", f"W = {w_rain:.4f}, p = {fp(p_rain)}"),
                  ("Mean delivery, all clear orders", f"{clear.mean():.2f} min (n = {len(clear):,})"),
                  ("Mean delivery, all rain orders", f"{rain.mean():.2f} min (n = {len(rain):,})")]
if normal:
    stat1, p1 = stats.ttest_ind(clear, rain, equal_var=False)
    name1, stat_label = "Welch two-sample t-test", "t statistic"
    h0, h1 = "Mean delivery time is the same in clear and rain weather", \
             "Mean delivery time differs between clear and rain weather"
    why = "both samples look normal (Shapiro-Wilk p > 0.05), so the t-test is appropriate"
else:
    stat1, p1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    name1, stat_label = "Mann-Whitney U test", "U statistic"
    h0, h1 = "Delivery times in clear and rain weather come from the same distribution", \
             "Delivery times in clear and rain weather come from different distributions"
    why = "normality is rejected (Shapiro-Wilk p <= 0.05 in at least one group), so the rank-based Mann-Whitney U test is used"
test_table(f"Test 1: clear vs rain weather ({name1})", h0, h1, stat_label, stat1, p1,
           verdict(p1, "rain weather changes delivery times, so ETAs should account for weather",
                   "no evidence that rain changes delivery times"),
           extra=normality_rows + [("Test choice", why)])
add("- **Type I error (test 1):** concluding that rain changes delivery time when it does not, "
    "so ETAs get a needless weather buffer.")
add("- **Type II error (test 1):** failing to detect a real rain effect, so ETAs stay too optimistic "
    "on rainy days.\n")

# Test 2: five cities
groups = [g["delivery_time_min"].to_numpy() for _, g in m.groupby("city")]
if normal:
    stat2, p2 = stats.f_oneway(*groups)
    name2, label2 = "one-way ANOVA", "F statistic"
    h0_2, h1_2 = "Mean delivery time is equal in all five cities", \
                 "At least one city has a different mean delivery time"
else:
    stat2, p2 = stats.kruskal(*groups)
    name2, label2 = "Kruskal-Wallis test", "H statistic"
    h0_2, h1_2 = "Delivery times in all five cities come from the same distribution", \
                 "At least one city's delivery times differ"
test_table(f"Test 2: delivery time across five cities ({name2})", h0_2, h1_2, label2, stat2, p2,
           verdict(p2, "cities differ, so city-specific ETA handling is worth considering",
                   "no evidence that delivery time differs by city, so one shared ETA model is reasonable"),
           extra=[("Test choice", "the step 1 normality check " + ("supports ANOVA" if normal else "argues against ANOVA"))])

# Test 3: payment_mode and cancelled
observed = pd.crosstab(m["payment_mode"], m["cancelled"])
chi2, p3, dof, expected = stats.chi2_contingency(observed)
test_table("Test 3: payment_mode and cancelled (chi-square test of independence)", "payment_mode and cancelled are independent",
           "payment_mode and cancelled are associated", "chi-square statistic", chi2, p3,
           verdict(p3, "cancellation rates differ by payment mode",
                   "no evidence that cancellation depends on payment mode"),
           extra=[("Degrees of freedom", dof), ("Smallest expected count", f"{expected.min():.2f}")])
add("Observed frequencies:\n")
add(md_table(["payment_mode", "not cancelled (0)", "cancelled (1)"],
             [(i, f"{r[0]:,}", f"{r[1]:,}") for i, r in observed.iterrows()]))
add("Expected frequencies under independence:\n")
add(md_table(["payment_mode", "not cancelled (0)", "cancelled (1)"],
             [(i, f"{e[0]:.2f}", f"{e[1]:.2f}") for i, e in zip(observed.index, expected)]))
add("A significant association does not prove causation: payment mode is correlated with other "
    "order features (for example basket value and who chooses cash on delivery), and any of them "
    "could be what drives cancellation.\n")

# Test 4: confidence interval
n = len(m)
xbar, s = float(m["delivery_time_min"].mean()), float(m["delivery_time_min"].std(ddof=1))
half = 1.96 * s / np.sqrt(n)
add("### Test 4: 95% confidence interval for mean delivery_time_min\n")
add(md_table(["Quantity", "Value"],
             [("n", f"{n:,}"), ("x-bar", f"{xbar:.3f} min"), ("s", f"{s:.3f} min"),
              ("Formula", "x-bar +/- 1.96 * s / sqrt(n)"),
              ("95% CI", f"[{xbar - half:.3f}, {xbar + half:.3f}] min")]))
add("Interpretation: if we repeated the sampling many times and built the interval each time, about "
    "95% of those intervals would contain the true mean delivery time; it does not mean there is a "
    "95% probability that the true mean lies inside this one interval.\n")

print(f"Test 1 ({name1}): p = {fp(p1)} | Test 2 ({name2}): p = {fp(p2)} | "
      f"Test 3 (chi-square): p = {fp(p3)} | 95% CI: [{xbar - half:.3f}, {xbar + half:.3f}]")
print(f"Report written to {AUDIT_PATH}. Part A complete: cleaned rows = {len(clean):,}.")