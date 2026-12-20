import numpy as np
import pandas as pd

DATE_FORMAT = "%B %d, %Y %I:%M:%S %p"


def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["Datetime"] = pd.to_datetime(df["Date_Time"], format=DATE_FORMAT)
    return df.sort_values("Datetime").reset_index(drop=True)


def add_features(df):
    df = df.copy()
    dt = df["Datetime"]
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    for col, period in [("hour", 24), ("dayofweek", 7), ("month", 12)]:
        df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
    return df


def time_split(df, test_size=0.2):
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()