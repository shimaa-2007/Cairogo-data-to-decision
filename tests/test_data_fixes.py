import numpy as np
import pandas as pd

from conftest import ZONES
from data_fixes import DataFixes, UnitChange, make_zone_lookup, undo_unit_change, fix_zone_names


def frame(**cols):
    return pd.DataFrame(cols)


def test_zone_map_fixes_legacy_and_keeps_current_names():
    zmap = make_zone_lookup(ZONES)
    df = frame(pickup_zone=["Madinaty", "Maadi"], dropoff_zone=["Madinaty District", "Cairo Airport"])
    out = fix_zone_names(df, zmap)
    assert out["pickup_zone"].tolist() == ["Madinaty District", "Maadi"]
    assert out["dropoff_zone"].tolist() == ["Madinaty District", "Cairo Airport"]


def test_zone_names_tolerate_case_and_spaces_and_keep_unknown_names():
    zmap = make_zone_lookup(ZONES)
    df = frame(pickup_zone=["  MAADI ", "Atlantis", None], dropoff_zone=["downtown", "Nowhere", np.nan])
    out = fix_zone_names(df, zmap)
    assert out["pickup_zone"].tolist()[:2] == ["Maadi", "Atlantis"]
    assert pd.isna(out["pickup_zone"].iloc[2])
    assert out["dropoff_zone"].tolist()[:2] == ["Downtown", "Nowhere"]


def test_zone_repair_does_not_modify_the_input():
    df = frame(pickup_zone=["Madinaty"], dropoff_zone=["Madinaty"])
    fix_zone_names(df, make_zone_lookup(ZONES))
    assert df["pickup_zone"].iloc[0] == "Madinaty"


def test_unit_shift_changes_only_rows_from_the_day_on():
    change = UnitChange("distance_km", "2026-03-20", 0.5)
    df = frame(request_ts=["2026-03-19 23:59:59", "2026-03-20 00:00:00", "2026-04-01 10:00:00"],
               distance_km=[10.0, 5.0, 4.0])
    out = undo_unit_change(df, change)
    assert out["distance_km"].tolist() == [10.0, 10.0, 8.0]
    assert df["distance_km"].tolist() == [10.0, 5.0, 4.0]  # input untouched


def test_unit_shift_treats_unknown_timestamp_as_recent_and_keeps_nan():
    change = UnitChange("est_fare", "2026-03-20", 100.0)
    df = frame(request_ts=[None, "garbage"], est_fare=[5000.0, np.nan])
    out = undo_unit_change(df, change)
    assert out["est_fare"].iloc[0] == 50.0 and np.isnan(out["est_fare"].iloc[1])


def test_no_shift_is_identity():
    df = frame(request_ts=["2026-03-25"], est_fare=[123.0])
    assert undo_unit_change(df, None).equals(df)


def test_fixes_json_round_trip(tmp_path):
    fixes = DataFixes(make_zone_lookup(ZONES), UnitChange("distance_km", "2026-03-20", 0.621371))
    fixes.save(tmp_path / "r.json")
    assert DataFixes.load(tmp_path / "r.json") == fixes
    assert DataFixes.from_json(fixes.without_unit_change().to_json()).unit_change is None


def test_unit_shift_rejects_bad_field():
    import pytest

    with pytest.raises(ValueError):
        UnitChange("surge_multiplier", "2026-01-01", 2.0)
