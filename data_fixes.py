"""fixes.py - the data fixes found in the audit (Task 1) and how to apply them.

Two fixes exist in every CairoGo pack:
  * zone names: some names in the request files are legacy names (zones.csv has both);
  * unit change: from one day on, one field (est_fare or distance_km) changes unit.

A `DataFixes` object is plain data: it is saved as JSON next to predict.py, so the
exact same repair runs in training and in inference (no drift).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

UNIT_COLUMNS = ("est_fare", "distance_km")


@dataclass(frozen=True)
class UnitChange:
    """From `day` (inclusive) the column `field` is `factor` times its old unit."""

    field: str
    day: str  # YYYY-MM-DD
    factor: float  # new_value = old_value * factor

    def __post_init__(self) -> None:
        if self.field not in UNIT_COLUMNS:
            raise ValueError(f"unit change field must be one of {UNIT_COLUMNS}")
        if self.factor <= 0:
            raise ValueError("unit change factor must be positive")


@dataclass(frozen=True)
class DataFixes:
    zone_lookup: dict[str, str] = field(default_factory=dict)  # normalised legacy -> zone_name
    unit_change: UnitChange | None = None

    def to_json(self) -> dict:
        change = None if self.unit_change is None else vars(self.unit_change)
        return {"zone_lookup": self.zone_lookup, "unit_change": change}

    @classmethod
    def from_json(cls, data: dict) -> "DataFixes":
        change = data.get("unit_change")
        return cls(dict(data.get("zone_lookup", {})), UnitChange(**change) if change else None)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "DataFixes":
        return cls.from_json(json.loads(Path(path).read_text()))

    def without_unit_change(self) -> "DataFixes":
        return DataFixes(self.zone_lookup, None)


def normalise_name(series: pd.Series) -> pd.Series:
    """Trim and lower-case zone names so ' maadi' still finds 'Maadi'."""
    return series.astype("object").where(series.isna(), series.astype(str).str.strip().str.casefold())


def make_zone_lookup(zones: pd.DataFrame) -> dict[str, str]:
    """Map every known name (current or legacy, normalised) to the current zone_name."""
    mapping: dict[str, str] = {}
    for current, legacy in zip(zones["zone_name"], zones["legacy_name"]):
        mapping[str(current).strip().casefold()] = current
        mapping[str(legacy).strip().casefold()] = current
    return mapping


def fix_zone_names(df: pd.DataFrame, zone_lookup: dict[str, str]) -> pd.DataFrame:
    """Return df with pickup/dropoff names replaced by the current names.

    Names that match nothing (a zone never seen) are kept as they are, so the
    model treats them as an unknown category instead of crashing.
    """
    out = df.copy()
    for col in ("pickup_zone", "dropoff_zone"):
        key = normalise_name(out[col])
        out[col] = key.map(zone_lookup).where(key.isin(zone_lookup), out[col])
    return out


def undo_unit_change(df: pd.DataFrame, change: UnitChange | None) -> pd.DataFrame:
    """Convert the shifted field back to its old unit for every row on/after the change day.

    A row without a valid timestamp is treated as recent (after the change): new
    requests arrive after the app release.
    """
    if change is None:
        return df
    out = df.copy()
    ts = pd.to_datetime(out["request_ts"], errors="coerce")
    after = (ts >= pd.Timestamp(change.day)) | ts.isna()
    out.loc[after, change.field] = out.loc[after, change.field] / change.factor
    return out
