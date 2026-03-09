"""
utils.py
Shared helper functions for feature engineering and evaluation.
"""

import pandas as pd
import numpy as np


# ─────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time, lag, and rolling features to the dataframe."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # ── Date features ──
    df["Year"]        = df["Date"].dt.year
    df["Month"]       = df["Date"].dt.month
    df["Day"]         = df["Date"].dt.day
    df["WeekOfYear"]  = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"]     = df["Date"].dt.quarter
    df["IsWeekend"]   = (df["Date"].dt.dayofweek >= 5).astype(int)
    df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"]   = df["Date"].dt.is_month_end.astype(int)

    # ── Lag features (per store) ──
    for lag in [7, 14, 21, 30]:
        df[f"Sales_Lag_{lag}"] = df.groupby("Store")["Sales"].shift(lag)

    # ── Rolling averages ──
    for window in [7, 14, 30]:
        df[f"Sales_Roll_Mean_{window}"] = (
            df.groupby("Store")["Sales"]
            .shift(1)
            .rolling(window)
            .mean()
            .reset_index(level=0, drop=True)
        )
        df[f"Sales_Roll_Std_{window}"] = (
            df.groupby("Store")["Sales"]
            .shift(1)
            .rolling(window)
            .std()
            .reset_index(level=0, drop=True)
        )

    # ── Encode categoricals ──
    df["StoreType"]    = df["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3})
    df["Assortment"]   = df["Assortment"].map({"basic": 0, "extra": 1, "extended": 2})
    df["StateHoliday"] = df["StateHoliday"].map({"0": 0, "a": 1, "b": 2, "c": 3})

    return df


def get_feature_columns():
    """Return the list of feature columns used for training."""
    base = [
        "Store", "DayOfWeek", "Open", "Promo",
        "StateHoliday", "SchoolHoliday",
        "StoreType", "Assortment", "CompetitionDistance",
        "Year", "Month", "Day", "WeekOfYear", "Quarter",
        "IsWeekend", "IsMonthStart", "IsMonthEnd",
    ]
    lag_cols  = [f"Sales_Lag_{l}"          for l in [7, 14, 21, 30]]
    roll_mean = [f"Sales_Roll_Mean_{w}"    for w in [7, 14, 30]]
    roll_std  = [f"Sales_Roll_Std_{w}"     for w in [7, 14, 30]]
    return base + lag_cols + roll_mean + roll_std


# ─────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(y_true, y_pred):
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    mae   = mean_absolute_error(y_true, y_pred)
    mape  = mean_absolute_percentage_error(y_true, y_pred)
    r2    = r2_score(y_true, y_pred)
    return {"RMSE": round(rmse, 2), "MAE": round(mae, 2), "MAPE": round(mape, 2), "R2": round(r2, 4)}
