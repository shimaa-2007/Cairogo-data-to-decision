import numpy as np
import pandas as pd
import pytest

import feature_builder as features
from conftest import ZONES, make_requests
from reference_tables import ReferenceTables
from data_fixes import DataFixes, UnitChange, make_zone_lookup


@pytest.fixture()
def tables():
    drivers = pd.DataFrame({"driver_id": [5000, 5001], "vehicle_type": ["sedan", "van"],
                            "experience_months": [10, 20], "rating_avg": [4.5, np.nan]})
    customers = pd.DataFrame({"customer_id": [20000], "channel": ["organic"], "loyalty_tier": ["gold"],
                              "signup_date": ["2026-01-01"]})
    return ReferenceTables(ZONES[["zone_name", "zone_type", "has_metro"]], drivers, customers)


@pytest.fixture()
def fixes():
    return DataFixes(make_zone_lookup(ZONES), UnitChange("distance_km", "2026-03-20", 0.5))


def test_prep_returns_exactly_the_model_columns_one_row_per_input(tables, fixes):
    raw = make_requests(50, "2026-03-01", 7, None, False)
    out = features.build_model_table(raw, fixes, tables)
    assert list(out.columns) == features.MODEL_INPUTS and len(out) == 50


def test_columns_recorded_after_the_request_never_reach_the_model(tables, fixes):
    raw = make_requests(60, "2026-03-01", 7, None, True)  # has request_failed and fare_final
    clean = raw.drop(columns=["request_failed", "fare_final"])
    pd.testing.assert_frame_equal(features.build_model_table(raw, fixes, tables), features.build_model_table(clean, fixes, tables))
    assert "fare_final" not in features.MODEL_INPUTS and "request_failed" not in features.MODEL_INPUTS


def test_fare_per_km_uses_the_repaired_distance(tables, fixes):
    raw = pd.DataFrame({"trip_id": [1, 2], "request_ts": ["2026-03-10 10:00:00", "2026-03-25 10:00:00"],
                        "distance_km": [10.0, 5.0], "est_fare": [100.0, 100.0]})
    out = features.build_model_table(raw, fixes, tables)
    assert out["distance_km"].tolist() == [10.0, 10.0]  # second row repaired 5 / 0.5
    assert out["fare_per_km"].tolist() == [10.0, 10.0]


def test_unknown_driver_customer_and_zone_give_nan_not_errors(tables, fixes):
    raw = pd.DataFrame({"trip_id": [1], "customer_id": [99999999], "driver_id": [123456],
                        "request_ts": ["2026-03-10 10:00:00"], "pickup_zone": ["Atlantis"],
                        "dropoff_zone": ["Atlantis"], "distance_km": [5.0], "est_fare": [50.0]})
    out = features.build_model_table(raw, fixes, tables).iloc[0]
    assert pd.isna(out["vehicle_type"]) and pd.isna(out["channel"]) and pd.isna(out["pickup_zone_type"])
    assert out["rating_missing"] == 1.0 and out["same_zone"] == 1.0


def test_bad_numbers_and_timestamps_become_nan(tables, fixes):
    raw = pd.DataFrame({"trip_id": [1, 2], "request_ts": ["not a date", None],
                        "distance_km": ["abc", 0], "est_fare": [-5, "12.5"], "eta_estimate_min": [None, 3]})
    out = features.build_model_table(raw, fixes, tables)
    assert out["distance_km"].isna().all() and out["fare_per_km"].isna().all()
    assert out["hour"].isna().all()
    assert np.isnan(out["est_fare"].iloc[0]) and out["est_fare"].iloc[1] == 12.5  # est_fare has no change here


def test_missing_trip_id_is_the_only_hard_error(tables, fixes):
    with pytest.raises(ValueError):
        features.build_model_table(pd.DataFrame({"distance_km": [1.0]}), fixes, tables)
    assert len(features.build_model_table(pd.DataFrame({"trip_id": [1]}), fixes, tables)) == 1


def test_input_frame_is_not_modified(tables, fixes):
    raw = make_requests(30, "2026-03-25", 7, None, False)
    before = raw.copy()
    features.build_model_table(raw, fixes, tables)
    pd.testing.assert_frame_equal(raw, before)
