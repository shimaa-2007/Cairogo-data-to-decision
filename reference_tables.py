"""reference_tables.py - the small reference tables the features need (zones, drivers, customers).

They are saved next to predict.py (folder `tables/`), so predict.py never reads the pack.
Only the columns used by the features are kept.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ZONE_COLS = ["zone_name", "zone_type", "has_metro"]
DRIVER_COLS = ["driver_id", "vehicle_type", "experience_months", "rating_avg"]
CUSTOMER_COLS = ["customer_id", "channel", "loyalty_tier", "signup_date"]


@dataclass(frozen=True)
class ReferenceTables:
    zones: pd.DataFrame
    drivers: pd.DataFrame
    customers: pd.DataFrame

    @classmethod
    def from_pack(cls, pack_dir: Path) -> "ReferenceTables":
        pack = Path(pack_dir)
        return cls(
            zones=pd.read_csv(pack / "zones.csv")[ZONE_COLS],
            drivers=pd.read_csv(pack / "drivers.csv")[DRIVER_COLS],
            customers=pd.read_csv(pack / "customers.csv")[CUSTOMER_COLS],
        )

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.zones.to_csv(folder / "zones.csv", index=False)
        self.drivers.to_csv(folder / "drivers.csv", index=False)
        self.customers.to_csv(folder / "customers.csv", index=False)

    @classmethod
    def load(cls, folder: Path) -> "ReferenceTables":
        folder = Path(folder)
        return cls(
            zones=pd.read_csv(folder / "zones.csv"),
            drivers=pd.read_csv(folder / "drivers.csv"),
            customers=pd.read_csv(folder / "customers.csv"),
        )
