"""train.py - build everything predict.py needs from one data pack.

    python train.py --pack ../CairoGo_pack_v09 --out .

Steps (each is a small function):
  1. load the pack            4. validate (time order, before/after repair)
  2. audit -> DataFixes         5. fit the final model on trips + recent (repaired)
  3. tables from the pack    6. save model.joblib, fixes.json, tables/, report
The holdout is only read to locate the unit-change day (request-time columns, no labels).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import data_audit as audit
import failure_model as modeling
import validation
from feature_builder import build_model_table
from reference_tables import ReferenceTables
from data_fixes import DataFixes


@dataclass(frozen=True)
class Pack:
    trips: pd.DataFrame
    recent: pd.DataFrame
    holdout: pd.DataFrame
    zones: pd.DataFrame
    version: int


def load_pack(pack_dir: Path) -> Pack:
    pack_dir = Path(pack_dir)
    read = lambda name: pd.read_csv(pack_dir / name)  # noqa: E731
    version = json.loads((pack_dir / "PACK_VERSION.json").read_text())["version"]
    return Pack(read("trips.csv"), read("recent_labelled.csv"), read("holdout_inputs.csv"),
                read("zones.csv"), int(version))


def run_audit(pack: Pack) -> tuple[DataFixes, dict]:
    unmatched_share, unmatched = audit.unmatched_zone_share(pack.trips, pack.zones)
    change, shift_detail = audit.find_unit_change([pack.trips, pack.recent, pack.holdout])
    fixes = DataFixes(zone_lookup=audit.zone_map_from(pack.zones), unit_change=change)
    info = {"unmatched_before": unmatched_share, "unmatched_zones": unmatched,
            "unit_change": vars(change), "unit_shift_detail": shift_detail}
    return fixes, info


def fit_final_model(pack: Pack, fixes: DataFixes, tables: ReferenceTables):
    """Final model: all labelled rows (trips + recent) with the validated fixes."""
    labelled = pd.concat([pack.trips, pack.recent], ignore_index=True)
    return modeling.fit(build_model_table(labelled, fixes, tables), labelled["request_failed"])


def train(pack_dir: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    pack = load_pack(pack_dir)
    tables = ReferenceTables.from_pack(pack_dir)
    fixes, audit_info = run_audit(pack)

    on_trips = validation.validate_on_trips(pack.trips, fixes, tables)
    on_recent = validation.recent_before_after(pack.trips, pack.recent, fixes, tables)

    model = fit_final_model(pack, fixes, tables)
    joblib.dump(model, out_dir / "model.joblib", compress=3)
    fixes.save(out_dir / "fixes.json")
    tables.save(out_dir / "tables")

    report = {
        "pack_version": pack.version,
        "audit": audit_info,
        "validation_on_trips": on_trips,
        "investigation": on_recent,
        # honest estimate for the holdout: the period right before it, after the repair
        "self_reported_holdout_recall": on_recent["recall_after_fix"],
        "final_model_trained_on": ["trips.csv", "recent_labelled.csv"],
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the CairoGo failure model from one pack.")
    parser.add_argument("--pack", required=True, type=Path, help="unzipped CairoGo_pack_vXX folder")
    parser.add_argument("--out", required=True, type=Path, help="folder to write the artifacts to")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = train(args.pack, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
