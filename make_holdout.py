"""make_holdout.py - Task 3b end to end for one pack.

    python make_holdout.py --pack ../CairoGo_pack_v09 --out .

1. train.py builds the artifacts;  2. predict.py (a separate process, exactly as the
staff run it) scores holdout_inputs.csv;  3. the result is checked against the contract.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import train


def check_predictions(predictions: pd.DataFrame, holdout: pd.DataFrame) -> None:
    """Contract of holdout_predictions.csv: every trip_id once, p_fail finite in [0, 1]."""
    assert list(predictions.columns) == ["trip_id", "p_fail"], "columns must be trip_id,p_fail"
    assert len(predictions) == len(holdout), "one row per holdout request"
    assert predictions["trip_id"].is_unique, "duplicate trip_id"
    assert set(predictions["trip_id"]) == set(holdout["trip_id"]), "trip_id set differs from holdout"
    assert predictions["p_fail"].between(0, 1).all(), "p_fail outside [0, 1] or NaN"


def run_predict_script(script: Path, input_csv: Path, output_csv: Path) -> None:
    subprocess.run([sys.executable, str(script), "--input", str(input_csv),
                    "--output", str(output_csv)], check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path,
                        help="repo folder: holds predict.py and receives model.joblib, fixes.json, tables/")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    report = train.train(args.pack, args.out)
    out_csv = args.out / "holdout_predictions.csv"
    run_predict_script(args.out / "predict.py", args.pack / "holdout_inputs.csv", out_csv)
    predictions = pd.read_csv(out_csv)
    check_predictions(predictions, pd.read_csv(args.pack / "holdout_inputs.csv"))
    report["holdout_predictions"] = {
        "n_rows": len(predictions), "mean_p_fail": float(predictions["p_fail"].mean()),
        "min": float(predictions["p_fail"].min()), "max": float(predictions["p_fail"].max()),
    }
    (args.out / "train_report.json").write_text(json.dumps(report, indent=2))
    print(f"pack v{report['pack_version']:02d} OK  recall(before→after)="
          f"{report['investigation']['recall_before_fix']:.3f}→{report['investigation']['recall_after_fix']:.3f}  "
          f"valid recall={report['validation_on_trips']['recall_at_15']:.3f}  "
          f"mean p_fail={report['holdout_predictions']['mean_p_fail']:.3f}")


if __name__ == "__main__":
    main()
