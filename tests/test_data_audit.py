import numpy as np
import pandas as pd

import data_audit as audit
from conftest import SHIFT_DAY, ZONES, make_requests


def test_detects_planted_distance_shift_day_and_factor():
    frames = [make_requests(2400, "2026-02-01", 1, None, False),
              make_requests(500, "2026-03-03", 2, SHIFT_DAY, False),
              make_requests(400, "2026-03-17", 3, SHIFT_DAY, False)]
    change, detail = audit.find_unit_change(frames)
    assert change.field == "distance_km"
    assert change.day == SHIFT_DAY
    assert abs(change.factor - 0.621371) < 1e-9
    assert detail["distance_km"]["variance_explained"] > detail["est_fare"]["variance_explained"]


def test_detects_planted_fare_shift_x100():
    df = make_requests(3000, "2026-02-01", 5, None, False)
    after = pd.to_datetime(df["request_ts"]) >= "2026-02-20"
    df.loc[after, "est_fare"] = df.loc[after, "est_fare"] * 100
    change, _ = audit.find_unit_change([df])
    assert (change.field, change.day, change.factor) == ("est_fare", "2026-02-20", 100.0)


def test_snap_factor_snaps_close_ratios_and_keeps_far_ones():
    assert audit.snap_factor(0.615) == 0.621371
    assert audit.snap_factor(101.5) == 100.0
    assert audit.snap_factor(3.0) == 3.0


def test_unmatched_share_is_a_fraction_between_0_and_1():
    trips = pd.DataFrame({"pickup_zone": ["Madinaty", "Maadi", "Maadi", "Madinaty"]})
    share, names = audit.unmatched_zone_share(trips, ZONES)
    assert share == 0.5 and names == ["Madinaty"]
