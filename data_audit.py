"""data_audit.py - find the fixes from the data (Task 1a/1b helpers; training time only).

predict.py never imports this module: it only reads the saved DataFixes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_fixes import UNIT_COLUMNS, UnitChange, make_zone_lookup

# Conversions that really occur in the packs; a measured ratio snaps to the nearest one.
KNOWN_FACTORS = {
    "km_to_miles": 0.621371,
    "miles_to_km": 1.609344,
    "x100": 100.0,
    "x0.01": 0.01,
}
SNAP_TOLERANCE = 0.10  # relative distance in log space to accept a snap


def unmatched_zone_share(trips: pd.DataFrame, zones: pd.DataFrame) -> tuple[float, list[str]]:
    """Share of trip rows whose pickup_zone matches no zone_name, and the unmatched names."""
    known = set(zones["zone_name"])
    bad = ~trips["pickup_zone"].isin(known)
    return float(bad.mean()), sorted(trips.loc[bad, "pickup_zone"].unique())


def zone_map_from(zones: pd.DataFrame) -> dict[str, str]:
    return make_zone_lookup(zones)


def _best_mean_shift(x: np.ndarray, allowed_cuts: np.ndarray) -> tuple[int, float, float]:
    """Single change-point in the mean of x, restricted to `allowed_cuts` (indices).

    Returns (cut index, share of variance explained, mean_after - mean_before).
    """
    n = len(x)
    csum = np.cumsum(x)
    total = csum[-1]
    left_n = allowed_cuts.astype(float)
    mean_left = csum[allowed_cuts - 1] / left_n
    mean_right = (total - csum[allowed_cuts - 1]) / (n - left_n)
    score = left_n * (n - left_n) / n * (mean_left - mean_right) ** 2
    best = int(np.argmax(score))
    return int(allowed_cuts[best]), float(score[best] / (np.var(x) * n)), float(mean_right[best] - mean_left[best])


def snap_factor(ratio: float) -> float:
    """Snap a measured ratio to a known unit conversion when it is close enough."""
    name, value = min(KNOWN_FACTORS.items(), key=lambda kv: abs(np.log(ratio / kv[1])))
    return value if abs(np.log(ratio / value)) < SNAP_TOLERANCE else float(ratio)


def find_unit_change(request_frames: list[pd.DataFrame]) -> tuple[UnitChange, dict]:
    """Find which field changed unit, on which day, and by which factor.

    Uses only request-time columns of all request files (labels are not needed), sorted
    in time. The cut is searched at day boundaries because the release happened on a day.
    """
    cols = ["request_ts", "trip_id", *UNIT_COLUMNS]
    data = pd.concat([f[cols] for f in request_frames], ignore_index=True)
    data["request_ts"] = pd.to_datetime(data["request_ts"], errors="coerce")
    data = data.dropna(subset=["request_ts"]).sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    days = data["request_ts"].dt.normalize().to_numpy()
    cuts = np.flatnonzero(days[1:] != days[:-1]) + 1  # first row of every new day
    cuts = cuts[(cuts > 50) & (cuts < len(data) - 50)]  # need data on both sides

    best = None
    detail: dict[str, dict] = {}
    for column in UNIT_COLUMNS:
        x = np.log(data[column].clip(lower=1e-6).to_numpy())
        cut, explained, delta = _best_mean_shift(x, cuts)
        detail[column] = {"variance_explained": round(explained, 4), "day": str(days[cut])[:10]}
        if best is None or explained > best[1]:
            best = (column, explained, cut, delta)
    column, explained, cut, delta = best
    ratio = float(np.exp(delta))
    change = UnitChange(field=column, day=str(days[cut])[:10], factor=snap_factor(ratio))
    detail["measured_ratio"] = round(ratio, 4)
    detail["chosen"] = column
    return change, detail
