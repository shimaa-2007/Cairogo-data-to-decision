"""CairoGo service (Part 3).

    GET  /health   -> {"status": "ok"}
    POST /predict  {"records": [...]} -> {"predictions": [{"trip_id", "p_fail"}]}
    POST /decide   {"records": [...]} -> {"decisions": [{"trip_id", "action", "p_fail", "est_loss", "est_benefit"}],
                                          "summary": {...}}

The service does not contain any model logic. It writes the records to a CSV file, runs the team's
own predict.py (and policy.py for /decide) on it, and sends the result back as JSON. This way the API
answers are the same as the command-line answers by construction.

Capacity (15% of the records) and budget (3 EGP per record) are computed for the batch that is sent.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PREDICT_SCRIPT = ROOT / "predict.py"
POLICY_SCRIPT = ROOT / "policy.py"
SCRIPT_TIMEOUT_SECONDS = 300
DECISION_FIELDS = ["trip_id", "action", "p_fail", "est_loss", "est_benefit"]


class Batch(BaseModel):
    records: list[dict[str, Any]]


app = FastAPI(title="CairoGo Risk & Decision API", version="4.0")


def reject(status_code: int, detail: str):
    raise HTTPException(status_code=status_code, detail=detail)


def check_records(records: list[dict[str, Any]], unique_ids: bool = False) -> None:
    """Fail early, with a clear message, on requests the scripts cannot handle."""
    if not records:
        reject(400, "records must not be empty")
    ids = [r.get("trip_id") for r in records]
    if any(i is None or i == "" for i in ids):
        reject(422, "every record needs a trip_id")
    if unique_ids and len(set(ids)) != len(ids):
        reject(422, "trip_id values must be unique inside one /decide batch")


def run_script(command: list[str], name: str) -> None:
    """Run one of the team scripts from the submission root; report its error text if it fails."""
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        reject(500, f"{name} timed out")
    if done.returncode != 0:
        reject(500, (done.stderr or done.stdout or f"{name} failed")[-1000:])


def score_records(records: list[dict[str, Any]], workdir: str):
    """Write the records to CSV, run predict.py, return (requests csv, predictions csv, predictions table)."""
    if not PREDICT_SCRIPT.exists():
        reject(500, "predict.py not found at the team submission root")
    requests_csv = Path(workdir) / "requests.csv"
    predictions_csv = Path(workdir) / "predictions.csv"
    pd.DataFrame(records).to_csv(requests_csv, index=False)
    run_script([sys.executable, str(PREDICT_SCRIPT), "--input", str(requests_csv), "--output", str(predictions_csv)], "predict.py")
    predictions = pd.read_csv(predictions_csv)
    if list(predictions.columns) != ["trip_id", "p_fail"]:
        reject(500, "predict.py output must have exactly the columns trip_id,p_fail")
    return requests_csv, predictions_csv, predictions


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch):
    check_records(batch.records)
    with tempfile.TemporaryDirectory() as workdir:
        _, _, predictions = score_records(batch.records, workdir)
        return {"predictions": predictions.to_dict(orient="records")}


@app.post("/decide")
def decide(batch: Batch):
    check_records(batch.records, unique_ids=True)
    if not POLICY_SCRIPT.exists():
        reject(500, "policy.py not found at the team submission root")
    with tempfile.TemporaryDirectory() as workdir:
        requests_csv, predictions_csv, _ = score_records(batch.records, workdir)
        decisions_csv = Path(workdir) / "decisions.csv"
        summary_json = Path(workdir) / "summary.json"
        run_script(
            [sys.executable, str(POLICY_SCRIPT), "--input", str(requests_csv), "--predictions", str(predictions_csv),
             "--output", str(decisions_csv), "--summary", str(summary_json)],
            "policy.py",
        )
        decisions = pd.read_csv(decisions_csv)[DECISION_FIELDS]
        with open(summary_json, encoding="utf-8") as f:
            summary = json.load(f)
        return {"decisions": decisions.to_dict(orient="records"), "summary": summary}
