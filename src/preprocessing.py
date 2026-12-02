"""Cleaning + feature engineering. Mirrors the notebook (parts 2 and 3)."""
import numpy as np
import pandas as pd

LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]
CATEGORICAL_FEATURES = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type",
]
MONTH_MAP = {m: i + 1 for i, m in enumerate([
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December"])}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().drop(columns=["company", "agent"])
    df["country"] = df["country"].fillna(df["country"].mode()[0])
    df["meal"] = df["meal"].replace("Undefined", "Self Catering")

    guests = df["adults"] + df["children"] + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    invalid = (guests == 0) | (nights == 0) | (df["adults"] >= 10)
    return df[~invalid]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=LEAKAGE_COLS).copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["stay_cost"] = df["average_daily_rate"] * df["total_nights"]
    df["adr_per_person"] = df["average_daily_rate"] / df["total_guests"].replace(0, np.nan)

    arrival = pd.to_datetime(dict(
        year=df["arrival_date_year"],
        month=df["arrival_date_month"].map(MONTH_MAP),
        day=df["arrival_date_day_of_month"],
    ))
    df["arrival_weekday"] = arrival.dt.dayofweek

    return df.drop(columns=[
        "stays_in_weekend_nights", "stays_in_week_nights", "arrival_date_year",
        "arrival_date_month", "arrival_date_week_number", "arrival_date_day_of_month",
    ])


def load_and_prepare(path: str) -> pd.DataFrame:
    return engineer(clean(pd.read_csv(path)))
