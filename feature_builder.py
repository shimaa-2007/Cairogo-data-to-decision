"""feature_builder.py - ONE preparation used by training AND predict.py (no drift).

build_model_table(raw, fixes, tables) takes a raw request table (the columns of
holdout_inputs.csv) and returns the model-ready table `MODEL_INPUTS`.

Rules:
  * only the 13 request-time columns are read (a whitelist), so a column that is
    recorded after the request - even if it is present in the file - can never leak;
  * every step is a small pure function, easy to test;
  * nothing here crashes on new zones/drivers/customers, bad numbers or missing values:
    they become NaN and the model handles NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from reference_tables import ReferenceTables
from data_fixes import DataFixes, undo_unit_change, fix_zone_names

# Columns known when the request is made (data_dictionary.md: recorded_at = at_request).
KNOWN_AT_REQUEST = [
    "trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone",
    "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min",
    "weather", "payment_method", "service_level",
]
NUMERIC_INPUTS = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]
TEXT_INPUTS = ["pickup_zone", "dropoff_zone", "weather", "payment_method", "service_level"]

CATEGORY_INPUTS = [
    "pickup_zone", "dropoff_zone", "weather", "payment_method", "service_level",
    "pickup_zone_type", "dropoff_zone_type", "vehicle_type", "channel", "loyalty_tier",
]
NUMBER_INPUTS = [
    "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "fare_per_km",
    "hour", "day_of_week", "same_zone", "weather_missing", "pickup_has_metro",
    "experience_months", "rating_avg", "rating_missing", "customer_tenure_days",
]
MODEL_INPUTS = CATEGORY_INPUTS + NUMBER_INPUTS


def select_request_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only request-time columns; a missing column becomes NaN (trip_id is mandatory)."""
    if "trip_id" not in raw.columns:
        raise ValueError("input must contain a trip_id column")
    df = raw.reindex(columns=KNOWN_AT_REQUEST).copy()
    df.index = raw.index
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers that cannot be parsed become NaN; text is trimmed; timestamps parsed."""
    out = df.copy()
    for col in NUMERIC_INPUTS + ["customer_id", "driver_id"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ("distance_km", "est_fare"):  # a size or price cannot be zero or negative
        out.loc[out[col] <= 0, col] = np.nan
    for col in TEXT_INPUTS:
        out[col] = out[col].astype("object").where(out[col].isna(), out[col].astype(str).str.strip())
        out.loc[out[col] == "", col] = np.nan
    out["request_ts"] = pd.to_datetime(out["request_ts"], errors="coerce")
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["request_ts"].dt.hour
    df["day_of_week"] = df["request_ts"].dt.dayofweek
    return df


def add_request_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features from the request alone. fare_per_km needs the repaired fare and distance."""
    df["fare_per_km"] = (df["est_fare"] / df["distance_km"]).replace([np.inf, -np.inf], np.nan)
    df["same_zone"] = (df["pickup_zone"] == df["dropoff_zone"]).astype(float)
    df["weather_missing"] = df["weather"].isna().astype(float)
    return df


def add_zone_features(df: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    by_name = zones.drop_duplicates("zone_name").set_index("zone_name")
    df["pickup_zone_type"] = df["pickup_zone"].map(by_name["zone_type"])
    df["dropoff_zone_type"] = df["dropoff_zone"].map(by_name["zone_type"])
    df["pickup_has_metro"] = df["pickup_zone"].map(by_name["has_metro"]).astype(float)
    return df


def add_driver_features(df: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    by_id = drivers.drop_duplicates("driver_id").set_index("driver_id")
    df["vehicle_type"] = df["driver_id"].map(by_id["vehicle_type"])
    df["experience_months"] = df["driver_id"].map(by_id["experience_months"]).astype(float)
    df["rating_avg"] = df["driver_id"].map(by_id["rating_avg"]).astype(float)
    df["rating_missing"] = df["rating_avg"].isna().astype(float)  # unknown driver counts as missing
    return df


def add_customer_features(df: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    by_id = customers.drop_duplicates("customer_id").set_index("customer_id")
    df["channel"] = df["customer_id"].map(by_id["channel"])
    df["loyalty_tier"] = df["customer_id"].map(by_id["loyalty_tier"])
    signup = pd.to_datetime(df["customer_id"].map(by_id["signup_date"]), errors="coerce")
    df["customer_tenure_days"] = (df["request_ts"] - signup).dt.days.astype(float)
    return df


def build_model_table(raw: pd.DataFrame, fixes: DataFixes, tables: ReferenceTables) -> pd.DataFrame:
    """Raw request rows -> the table the model is trained and scored on."""
    df = coerce_types(select_request_columns(raw))
    df = fix_zone_names(df, fixes.zone_lookup)
    df = undo_unit_change(df, fixes.unit_change)
    df = add_time_features(df)
    df = add_request_features(df)
    df = add_zone_features(df, tables.zones)
    df = add_driver_features(df, tables.drivers)
    df = add_customer_features(df, tables.customers)
    return df[MODEL_INPUTS].reset_index(drop=True)
