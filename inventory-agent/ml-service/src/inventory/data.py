"""Real sales data: load, extract a series, time-based split, day-of-week analysis.

Expected file: ml-service/data/raw/train.csv
Columns: date, store, item, sales
"""
from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "train.csv"
REQUIRED_COLUMNS = {"date", "store", "item", "sales"}


def load_train(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the CSV and check that the required columns exist."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return df


def get_series(df: pd.DataFrame, store: int, item: int) -> pd.Series:
    """Daily sales for one store-item, sorted by date, with a date index."""
    s = df[(df["store"] == store) & (df["item"] == item)].sort_values("date")
    if s.empty:
        raise ValueError(f"no rows for store={store}, item={item}")
    return s.set_index("date")["sales"].astype(float)


def time_split(series: pd.Series, test_days: int = 365):
    """The last `test_days` form the test set. No random split, so no future leakage."""
    if len(series) <= test_days:
        raise ValueError("series too short for the requested test window")
    return series.iloc[:-test_days], series.iloc[-test_days:]


def day_of_week_table(series: pd.Series) -> pd.DataFrame:
    """Mean, variance and count for each day of the week."""
    return series.groupby(series.index.day_name()).agg(["mean", "var", "count"])


if __name__ == "__main__":
    df = load_train()
    s = get_series(df, store=1, item=1)
    print(f"Rows: {len(s)}  Dates: {s.index.min().date()} to {s.index.max().date()}")
    print(f"Mean: {s.mean():.2f}")
    print(f"Variance: {s.var():.2f}")
    print(f"Dispersion (var/mean): {s.var() / s.mean():.2f}")
    print()
    print(day_of_week_table(s).round(2))