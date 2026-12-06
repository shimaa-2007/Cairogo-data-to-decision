"""Checks on a REAL pack. Skipped unless CAIROGO_PACK points to an unzipped CairoGo_pack_vXX
and CAIROGO_REPO to the folder that holds predict.py, its artifacts and holdout_predictions.csv.

    CAIROGO_PACK=../CairoGo_pack_v09 CAIROGO_REPO=. pytest tests/test_real_pack.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PACK = os.environ.get("CAIROGO_PACK")
_REPO = os.environ.get("CAIROGO_REPO")
REPO = str(Path(_REPO).resolve()) if _REPO else None
pytestmark = pytest.mark.skipif(not (PACK and REPO), reason="set CAIROGO_PACK and CAIROGO_REPO")

FORBIDDEN_IN_REPO = ["trips.csv", "recent_labelled.csv", "holdout_inputs.csv", "reviews_labelled.csv"]


def run(frame_path: Path, out_path: Path) -> float:
    start = time.time()
    subprocess.run([sys.executable, "-I", str(Path(REPO) / "predict.py"), "--input", str(frame_path),
                    "--output", str(out_path)], check=True, cwd=out_path.parent, capture_output=True)
    return time.time() - start


@pytest.fixture(scope="module")
def holdout():
    return pd.read_csv(Path(PACK) / "holdout_inputs.csv")


def test_submitted_file_follows_the_contract(holdout):
    sub = pd.read_csv(Path(REPO) / "holdout_predictions.csv")
    assert list(sub.columns) == ["trip_id", "p_fail"] and len(sub) == len(holdout)
    assert sub["trip_id"].is_unique and set(sub["trip_id"]) == set(holdout["trip_id"])
    assert sub["p_fail"].between(0, 1).all() and sub["p_fail"].nunique() > 100


def test_predict_reproduces_the_submitted_file(holdout, tmp_path):
    out = tmp_path / "out.csv"
    seconds = run(Path(PACK) / "holdout_inputs.csv", out)
    mine = pd.read_csv(out).set_index("trip_id")["p_fail"]
    sub = pd.read_csv(Path(REPO) / "holdout_predictions.csv").set_index("trip_id")["p_fail"]
    assert (mine - sub.loc[mine.index]).abs().mean() <= 1e-9   # contract allows 0.02
    assert seconds < 300


def test_batch_composition_does_not_change_scores(holdout, tmp_path):
    full, part_in = tmp_path / "f.csv", tmp_path / "p_in.csv"
    run(Path(PACK) / "holdout_inputs.csv", full)
    holdout.sample(200, random_state=0).to_csv(part_in, index=False)
    part = tmp_path / "p.csv"
    run(part_in, part)
    f, p = pd.read_csv(full).set_index("trip_id")["p_fail"], pd.read_csv(part).set_index("trip_id")["p_fail"]
    np.testing.assert_allclose(p.to_numpy(), f.loc[p.index].to_numpy(), atol=1e-12)


def test_unusual_requests_still_get_probabilities(holdout, tmp_path):
    odd = holdout.sample(300, random_state=1).reset_index(drop=True)
    odd.loc[0:19, ["pickup_zone", "dropoff_zone"]] = "Atlantis"
    odd.loc[20:39, "driver_id"] = 9_999_999
    odd.loc[40:59, "customer_id"] = 88_888_888
    odd.loc[60:79, "weather"] = np.nan
    odd.loc[80:99, ["distance_km", "est_fare"]] = np.nan
    odd.loc[100:119, "payment_method"] = "crypto"
    odd.loc[120:139, "request_ts"] = "garbage"
    odd.loc[140:159, "distance_km"] = 0
    odd.loc[160:179, "est_fare"] = -1
    src, dst = tmp_path / "odd.csv", tmp_path / "odd_out.csv"
    odd.to_csv(src, index=False)
    run(src, dst)
    out = pd.read_csv(dst)
    assert len(out) == 300 and out["p_fail"].between(0, 1).all() and out["p_fail"].notna().all()


def test_no_raw_pack_data_inside_the_repo():
    names = {p.name for p in Path(REPO).rglob("*") if p.is_file()}
    assert not names & set(FORBIDDEN_IN_REPO), names & set(FORBIDDEN_IN_REPO)
