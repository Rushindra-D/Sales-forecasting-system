"""
generate_data.py
Generates synthetic Rossmann-style sales data for training.
Run this once before training: python generate_data.py
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_sales_data(n_stores=10, start_date="2020-01-01", end_date="2023-12-31"):
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    store_ids = list(range(1, n_stores + 1))

    store_meta = pd.DataFrame({
        "Store": store_ids,
        "StoreType": np.random.choice(["a", "b", "c", "d"], size=n_stores),
        "Assortment": np.random.choice(["basic", "extra", "extended"], size=n_stores),
        "CompetitionDistance": np.random.randint(100, 10000, size=n_stores),
    })

    records = []
    for store in store_ids:
        base_sales = np.random.randint(3000, 10000)
        store_type = store_meta.loc[store_meta["Store"] == store, "StoreType"].values[0]
        type_multiplier = {"a": 1.0, "b": 1.3, "c": 0.85, "d": 1.1}[store_type]

        for date in dates:
            day_of_week = date.dayofweek
            month = date.month

            # Seasonality
            seasonality = 1 + 0.2 * np.sin(2 * np.pi * month / 12)

            # Weekend boost
            weekend_boost = 1.25 if day_of_week in [4, 5] else 1.0

            # Sunday closed
            if day_of_week == 6:
                sales = 0
                open_flag = 0
            else:
                open_flag = 1
                promo = np.random.choice([0, 1], p=[0.6, 0.4])
                promo_boost = 1.35 if promo else 1.0

                # Holiday effect
                state_holiday = "0"
                school_holiday = 0
                if month == 12 and date.day in range(20, 32):
                    state_holiday = "a"
                    promo_boost *= 1.5
                elif month in [3, 4] and date.day in range(1, 10):
                    state_holiday = "b"

                noise = np.random.normal(1, 0.05)
                sales = int(base_sales * type_multiplier * seasonality * weekend_boost * promo_boost * noise)
                sales = max(0, sales)

                records.append({
                    "Date": date,
                    "Store": store,
                    "Sales": sales,
                    "Open": open_flag,
                    "Promo": promo if open_flag else 0,
                    "StateHoliday": state_holiday,
                    "SchoolHoliday": school_holiday,
                    "DayOfWeek": day_of_week + 1,
                })
                continue

            records.append({
                "Date": date,
                "Store": store,
                "Sales": sales,
                "Open": open_flag,
                "Promo": 0,
                "StateHoliday": "0",
                "SchoolHoliday": 0,
                "DayOfWeek": day_of_week + 1,
            })

    df = pd.DataFrame(records)
    df = df.merge(store_meta, on="Store", how="left")
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/sales_data.csv", index=False)
    print(f"✅ Generated {len(df)} records for {n_stores} stores.")
    print(f"   Saved to data/sales_data.csv")
    return df


if __name__ == "__main__":
    generate_sales_data()
