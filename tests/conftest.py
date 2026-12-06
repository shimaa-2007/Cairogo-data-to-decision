"""Shared fixtures: a tiny synthetic CairoGo pack (fast, deterministic, no real data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ZONES = pd.DataFrame({
    "zone_id": ["Z1", "Z2", "Z3", "Z4"],
    "zone_name": ["Downtown", "Maadi", "Madinaty District", "Cairo Airport"],
    "legacy_name": ["Downtown", "Maadi", "Madinaty", "Cairo Airport"],
    "zone_type": ["downtown", "midtown", "new_city", "airport"],
    "has_metro": [1, 1, 0, 0],
})
SHIFT_DAY = "2026-03-20"


def make_requests(n: int, start: str, seed: int, shifted_after: str | None, labelled: bool) -> pd.DataFrame:
    """Requests whose failure depends on ETA and fare-per-km; one field changes unit after a day."""
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.uniform(0, 30 * 86400, n)), unit="s")
    distance = rng.gamma(3.0, 3.5, n).round(2) + 1
    eta = rng.gamma(4.0, 2.2, n).round(1) + 2
    surge = rng.choice([1.0, 1.1, 1.5], n)
    fare = (distance * rng.uniform(5, 15, n) * surge).round(1)
    logit = 1.2 - 0.35 * eta + 0.05 * fare / distance
    failed = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "trip_id": np.arange(n) + int(seed) * 100000,
        "customer_id": rng.integers(20000, 20300, n), "driver_id": rng.integers(5000, 5100, n),
        "request_ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "pickup_zone": rng.choice(["Downtown", "Maadi", "Madinaty", "Cairo Airport"], n),
        "dropoff_zone": rng.choice(["Downtown", "Maadi", "Madinaty", "Cairo Airport"], n),
        "distance_km": distance, "surge_multiplier": surge, "est_fare": fare, "eta_estimate_min": eta,
        "weather": rng.choice(["clear", "rain", None], n, p=[0.8, 0.12, 0.08]),
        "payment_method": rng.choice(["cash", "card"], n), "service_level": rng.choice(["economy", "premium"], n),
    })
    if shifted_after:
        after = ts >= pd.Timestamp(shifted_after)
        df.loc[after, "distance_km"] = (df.loc[after, "distance_km"] * 0.621371).round(2)
    if labelled:
        df["request_failed"] = failed
        df["fare_final"] = np.where(failed == 1, 0.0, fare)  # a LEAKING column on purpose
    return df


@pytest.fixture(scope="session")
def pack_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("pack")
    make_requests(2400, "2026-02-01", 1, None, True).to_csv(root / "trips.csv", index=False)
    make_requests(500, "2026-03-03", 2, SHIFT_DAY, True).to_csv(root / "recent_labelled.csv", index=False)
    make_requests(400, "2026-03-17", 3, SHIFT_DAY, False).to_csv(root / "holdout_inputs.csv", index=False)
    ZONES.to_csv(root / "zones.csv", index=False)
    pd.DataFrame({"driver_id": np.arange(5000, 5100), "join_date": "2026-01-01",
                  "vehicle_type": np.random.default_rng(0).choice(["sedan", "van"], 100),
                  "experience_months": np.arange(100) % 60, "home_zone": "Maadi",
                  "rating_avg": np.where(np.arange(100) % 7 == 0, np.nan, 4.5)}).to_csv(root / "drivers.csv", index=False)
    pd.DataFrame({"customer_id": np.arange(20000, 20300), "signup_date": "2025-12-01",
                  "channel": np.random.default_rng(1).choice(["organic", "referral"], 300),
                  "home_zone": "Maadi", "loyalty_tier": "bronze"}).to_csv(root / "customers.csv", index=False)
    (root / "PACK_VERSION.json").write_text(json.dumps({"version": 99}))
    return root


@pytest.fixture(scope="session")
def repo_dir(pack_dir, tmp_path_factory) -> Path:
    """A folder laid out like the submission: code + artifacts trained on the synthetic pack."""
    import shutil

    import train

    code = Path(__file__).resolve().parents[1]
    out = tmp_path_factory.mktemp("repo")
    for name in ["predict.py", "feature_builder.py", "data_fixes.py", "reference_tables.py", "failure_model.py"]:
        shutil.copy(code / name, out / name)
    train.train(pack_dir, out)
    return out
