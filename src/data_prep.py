"""
data_prep.py

Loads and prepares a time-series dataset for demand/volume forecasting.

By default this generates a realistic synthetic dataset (daily counts with
trend, weekly seasonality and noise) so the pipeline runs end-to-end with
zero setup. Swap `load_synthetic_data()` for a real loader — e.g. reading
a CSV from NZTA/LINZ open data, or any public daily-count dataset — and
the rest of the pipeline (features, training, MLflow tracking) needs no
changes as long as you return a DataFrame with `date` and `count` columns.
"""

import numpy as np
import pandas as pd


def load_synthetic_data(n_days: int = 730, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic daily-count series with trend + weekly seasonality."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    trend = np.linspace(50, 120, n_days)
    weekly_seasonality = 15 * np.sin(2 * np.pi * dates.dayofweek / 7)
    noise = rng.normal(0, 6, n_days)

    counts = np.clip(trend + weekly_seasonality + noise, a_min=0, a_max=None)

    return pd.DataFrame({"date": dates, "count": counts.round().astype(int)})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple calendar features used by the model."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["days_since_start"] = (df["date"] - df["date"].min()).dt.days
    return df


def train_test_split_by_date(df: pd.DataFrame, test_size_days: int = 60):
    """Chronological split — never shuffle time-series data."""
    cutoff = df["date"].max() - pd.Timedelta(days=test_size_days)
    train = df[df["date"] <= cutoff].reset_index(drop=True)
    test = df[df["date"] > cutoff].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    data = add_features(load_synthetic_data())
    train, test = train_test_split_by_date(data)
    print(f"Train rows: {len(train)}, Test rows: {len(test)}")
    print(data.head())
