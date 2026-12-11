"""Cleaning for data/orders.csv (Part A, cleaning steps 1 to 4).

Usage from the repository root:
    from src.cleaning import load_raw_orders, clean_orders
    df = clean_orders(load_raw_orders())

Every cleaning step appends one row (row count, missing cells) to the Markdown
table in reports/partA_data_audit.md. The outlier and imputation steps of task 4
append to the same table with log_step().
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/orders.csv")
AUDIT_PATH = Path("reports/partA_data_audit.md")

# Missing values are counted across exactly these four columns.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# Text columns that get whitespace stripped.
TEXT_COLS = ["order_ts", "city", "order_value_inr", "weather", "payment_mode"]

ISO_FORMAT = "%Y-%m-%d %H:%M"      # year-first strings
DAY_FIRST_FORMAT = "%d/%m/%Y %H:%M"  # day-first strings


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw_orders(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw file. keep_default_na=False keeps the text 'NA' as text, so
    cleaning step 2 can convert it; truly empty cells are still read as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


# ---------------------------------------------------------------------------
# Audit table (reports/partA_data_audit.md)
# ---------------------------------------------------------------------------
def missing_count(df: pd.DataFrame) -> int:
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[MISSING_COLS].isna().sum().sum())


def start_audit(path: str | Path = AUDIT_PATH) -> None:
    """Create (or overwrite) the audit file with the table header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Part A: data audit\n\n"
        "## Cleaning log\n\n"
        "| Step | Rows | Missing cells | Note |\n"
        "|---|---:|---:|---|\n",
        encoding="utf-8",
    )


def log_step(step: str, df: pd.DataFrame, path: str | Path = AUDIT_PATH, note: str = "") -> None:
    """Append one row to the audit table. Also used by the outlier and
    imputation steps of task 4, so the table stays in one place."""
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(f"| {step} | {len(df):,} | {missing_count(df):,} | {note} |\n")


# ---------------------------------------------------------------------------
# The four cleaning steps
# ---------------------------------------------------------------------------
def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(keep="first")


def _standardise_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in TEXT_COLS:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    # The text "NA" becomes a true missing value (the missing count rises here).
    df["weather"] = df["weather"].where(df["weather"] != "NA")
    return df


def _correct_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # order_value_inr: "INR 1,240" -> 1240.0 (keep only digits, dot and minus).
    text = df["order_value_inr"].astype("string")
    digits = text.str.replace(r"[^0-9.\-]", "", regex=True)
    df["order_value_inr"] = pd.to_numeric(digits, errors="raise").astype("float64")

    # order_ts: parse each of the two formats with its own explicit format string.
    ts = df["order_ts"]
    year_first = ts.str.match(r"^\d{4}-\d{2}-\d{2} ", na=False)
    day_first = ts.str.match(r"^\d{2}/\d{2}/\d{4} ", na=False)
    unknown = ts.notna() & ~year_first & ~day_first
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} order_ts values match neither format, "
                         f"for example {ts[unknown].iloc[0]!r}")
    parsed = pd.concat([
        pd.to_datetime(ts[year_first], format=ISO_FORMAT),
        pd.to_datetime(ts[day_first], format=DAY_FIRST_FORMAT),
    ])
    df["order_ts"] = parsed.reindex(df.index)
    return df


def _remove_impossible(df: pd.DataFrame) -> pd.DataFrame:
    # Missing distances are kept: NaN < 0 is False. Baskets are not touched.
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    return df[~impossible]


def _delta_note(prev_rows: int, prev_missing: int, df: pd.DataFrame) -> str:
    parts = []
    if len(df) != prev_rows:
        parts.append(f"{len(df) - prev_rows:+,} rows")
    if missing_count(df) != prev_missing:
        parts.append(f"{missing_count(df) - prev_missing:+,} missing")
    return ", ".join(parts) or "no change"


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------
def clean_orders(df: pd.DataFrame, audit_path: str | Path | None = AUDIT_PATH) -> pd.DataFrame:
    """Apply cleaning steps 1 to 4 in order and log each one to the audit table.

    Remaining missing values are left in place, and order_value_inr / items are
    not altered beyond type conversion, so extreme baskets stay for Part C.
    Pass audit_path=None to skip writing the report (for example in unit tests).
    """
    steps = [
        ("1. Remove exact duplicates", _remove_duplicates),
        ("2. Standardise strings", _standardise_strings),
        ("3. Correct types", _correct_types),
        ("4. Remove impossible values", _remove_impossible),
    ]

    if audit_path is not None:
        start_audit(audit_path)
        log_step("0. Raw file as loaded", df, audit_path)

    prev_rows, prev_missing = len(df), missing_count(df)
    for name, step in steps:
        df = step(df)
        if audit_path is not None:
            log_step(name, df, audit_path, note=_delta_note(prev_rows, prev_missing, df))
        prev_rows, prev_missing = len(df), missing_count(df)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Task 4: split, outlier flag, imputation (everything is learned on train only)
# ---------------------------------------------------------------------------
SEED = 42


def split_orders(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """80/20 split stratified on cancelled. Call this BEFORE any statistic is computed."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed,
                                   stratify=df["cancelled"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def iqr_fences(values: pd.Series) -> tuple[float, float]:
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier (1 outside the IQR fences of order_value_inr).
    Fences come from the training set and are applied to both. Rows are kept."""
    low, high = iqr_fences(train["order_value_inr"])
    train, test = train.copy(), test.copy()
    for part in (train, test):
        part["is_value_outlier"] = ((part["order_value_inr"] < low)
                                    | (part["order_value_inr"] > high)).astype(int)
    return train, test


def learn_fill_values(train: pd.DataFrame) -> dict:
    """Median for numeric columns, mode for text columns, computed on train only."""
    fills = {}
    for col in train.columns:
        if pd.api.types.is_numeric_dtype(train[col]):
            fills[col] = train[col].median()
        elif pd.api.types.is_datetime64_any_dtype(train[col]):
            continue
        else:
            fills[col] = train[col].mode(dropna=True).iloc[0]
    return fills


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Fill missing values in both sets with values learned on the training set."""
    fills = learn_fill_values(train)
    train_imp, test_imp = train.fillna(fills), test.fillna(fills)
    assert int(train_imp.isna().sum().sum()) == 0, "train still has missing values"
    assert int(test_imp.isna().sum().sum()) == 0, "test still has missing values"
    return train_imp, test_imp


# ---------------------------------------------------------------------------
# Assertion checks (run after cleaning; they fail loudly)
# ---------------------------------------------------------------------------
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
EXPECTED_ROWS = 11_960  # reference run
TS_START = pd.Timestamp("2026-01-01 00:00")
TS_END = pd.Timestamp("2026-04-30 23:59")


def check_cleaned_orders(df: pd.DataFrame) -> None:
    """Plain asserts on the output of clean_orders. Note: python -O removes
    assert statements, so do not run this script with -O."""
    # No duplicate rows.
    n_dup = int(df.duplicated().sum())
    assert n_dup == 0, f"{n_dup} duplicate rows remain"

    # city: exactly the five expected values (none missing, none extra, none absent).
    assert df["city"].notna().all(), "city has missing values"
    cities = set(df["city"].unique())
    assert cities == EXPECTED_CITIES, (
        f"city values differ: unexpected={sorted(cities - EXPECTED_CITIES)}, "
        f"absent={sorted(EXPECTED_CITIES - cities)}")

    # items at least 1; distance_km positive wherever present.
    assert (df["items"] >= 1).all(), f"{int((df['items'] < 1).sum())} rows have items < 1"
    dist = df["distance_km"].dropna()
    assert (dist > 0).all(), f"{int((dist <= 0).sum())} rows have distance_km <= 0"

    # order_ts: parsed (datetime, no NaT) and inside the data window, inclusive.
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), \
        f"order_ts is {df['order_ts'].dtype}, not datetime"
    assert df["order_ts"].notna().all(), f"{int(df['order_ts'].isna().sum())} order_ts values not parsed"
    assert df["order_ts"].min() >= TS_START, f"order_ts earlier than {TS_START}: {df['order_ts'].min()}"
    assert df["order_ts"].max() <= TS_END, f"order_ts later than {TS_END}: {df['order_ts'].max()}"

    # order_value_inr numeric (a failed conversion would show up as missing).
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), \
        f"order_value_inr is {df['order_value_inr'].dtype}, not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"

    # Cleaned row count matches the reference run.
    assert len(df) == EXPECTED_ROWS, f"cleaned rows = {len(df):,}, expected {EXPECTED_ROWS:,}"


if __name__ == "__main__":
    cleaned = clean_orders(load_raw_orders())
    check_cleaned_orders(cleaned)
    print(AUDIT_PATH.read_text(encoding="utf-8"))
    print(f"All checks passed. Cleaned rows: {len(cleaned):,}")