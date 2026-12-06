"""predict.py - score new requests.

    python predict.py --input in.csv --output out.csv

Reads only files next to this script (model.joblib, fixes.json, tables/).
Writes only the columns trip_id,p_fail. Needs no internet and no pack data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # find feature_builder.py etc. next to this file

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from feature_builder import build_model_table  # noqa: E402  (the SAME preparation as in training)
from reference_tables import ReferenceTables  # noqa: E402
from failure_model import predict_proba  # noqa: E402
from data_fixes import DataFixes  # noqa: E402


def load_bundle(root: Path = ROOT):
    """model, fixes and tables, exactly as saved by train.py."""
    model = joblib.load(root / "model.joblib")
    fixes = DataFixes.load(root / "fixes.json")
    tables = ReferenceTables.load(root / "tables")
    return model, fixes, tables


def score_requests(raw: pd.DataFrame, artifacts=None) -> pd.DataFrame:
    """Score a raw request table; returns trip_id,p_fail with one row per input row."""
    model, fixes, tables = artifacts or load_bundle()
    if raw.empty:
        return pd.DataFrame({"trip_id": raw.get("trip_id", pd.Series(dtype="int64")), "p_fail": []})
    features = build_model_table(raw, fixes, tables)
    return pd.DataFrame({"trip_id": raw["trip_id"].to_numpy(), "p_fail": predict_proba(model, features)})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score CairoGo requests (p_fail).")
    parser.add_argument("--input", required=True, help="CSV with the columns of holdout_inputs.csv")
    parser.add_argument("--output", required=True, help="CSV to write: trip_id,p_fail")
    args = parser.parse_args(argv)
    raw = pd.read_csv(args.input)
    score_requests(raw).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
