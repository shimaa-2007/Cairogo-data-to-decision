"""Integration tests: predict.py exactly as the staff run it (separate process, files only)."""
from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from conftest import make_requests


def run_predict(repo, frame: pd.DataFrame, tmp_path, name="in") -> pd.DataFrame:
    src, dst = tmp_path / f"{name}.csv", tmp_path / f"{name}_out.csv"
    frame.to_csv(src, index=False)
    subprocess.run([sys.executable, "-I", str(repo / "predict.py"), "--input", str(src), "--output", str(dst)],
                   check=True, cwd=tmp_path, capture_output=True)
    return pd.read_csv(dst)


@pytest.fixture(scope="module")
def requests_frame():
    return make_requests(300, "2026-03-17", 11, "2026-03-20", False)


def test_contract_columns_rows_and_probability_range(repo_dir, requests_frame, tmp_path):
    out = run_predict(repo_dir, requests_frame, tmp_path)
    assert list(out.columns) == ["trip_id", "p_fail"]
    assert out["trip_id"].tolist() == requests_frame["trip_id"].tolist()
    assert out["p_fail"].between(0, 1).all() and out["p_fail"].notna().all()
    assert out["p_fail"].nunique() > 50  # a real model, not a constant


def test_two_runs_give_identical_output(repo_dir, requests_frame, tmp_path):
    a = run_predict(repo_dir, requests_frame, tmp_path, "a")
    b = run_predict(repo_dir, requests_frame, tmp_path, "b")
    pd.testing.assert_frame_equal(a, b)


def test_a_row_score_does_not_depend_on_the_other_rows(repo_dir, requests_frame, tmp_path):
    full = run_predict(repo_dir, requests_frame, tmp_path, "full").set_index("trip_id")["p_fail"]
    shuffled = requests_frame.sample(frac=1.0, random_state=3).head(40)
    part = run_predict(repo_dir, shuffled, tmp_path, "part").set_index("trip_id")["p_fail"]
    np.testing.assert_allclose(part.to_numpy(), full.loc[part.index].to_numpy(), atol=1e-12)


def test_unseen_values_and_missing_values_still_give_probabilities(repo_dir, requests_frame, tmp_path):
    odd = requests_frame.head(12).copy()
    odd.loc[odd.index[0], ["pickup_zone", "dropoff_zone"]] = "Atlantis"          # new zone
    odd.loc[odd.index[1], "driver_id"] = 9_999_999                                 # new driver
    odd.loc[odd.index[2], "customer_id"] = 88_888_888                              # new customer
    odd.loc[odd.index[3], ["weather", "payment_method", "service_level"]] = np.nan # missing categories
    odd.loc[odd.index[4], ["distance_km", "est_fare", "eta_estimate_min", "surge_multiplier"]] = np.nan
    odd.loc[odd.index[5], "payment_method"] = "crypto"                             # new category
    odd.loc[odd.index[6], "request_ts"] = "not a timestamp"
    odd.loc[odd.index[7], "distance_km"] = 0                                       # impossible value
    odd.loc[odd.index[8], "est_fare"] = -10
    odd.loc[odd.index[9], "pickup_zone"] = "  maadi "                              # messy name
    odd.loc[odd.index[10], "request_ts"] = "2031-01-01 00:00:00"                   # far future
    out = run_predict(repo_dir, odd, tmp_path)
    assert len(out) == 12 and out["p_fail"].between(0, 1).all() and out["p_fail"].notna().all()


def test_empty_and_single_row_inputs(repo_dir, requests_frame, tmp_path):
    empty = run_predict(repo_dir, requests_frame.head(0), tmp_path, "empty")
    assert list(empty.columns) == ["trip_id", "p_fail"] and len(empty) == 0
    one = run_predict(repo_dir, requests_frame.head(1), tmp_path, "one")
    assert len(one) == 1 and 0 <= one["p_fail"].iloc[0] <= 1


def test_duplicate_trip_ids_keep_one_output_row_per_input_row(repo_dir, requests_frame, tmp_path):
    dup = pd.concat([requests_frame.head(5), requests_frame.head(5)], ignore_index=True)
    assert len(run_predict(repo_dir, dup, tmp_path)) == 10


def test_extra_label_columns_in_the_input_are_ignored(repo_dir, requests_frame, tmp_path):
    plain = run_predict(repo_dir, requests_frame, tmp_path, "plain")
    leaky = requests_frame.assign(request_failed=1, fare_final=0.0, support_ticket_flag=1)
    pd.testing.assert_frame_equal(plain, run_predict(repo_dir, leaky, tmp_path, "leaky"))


def test_unit_repair_undoes_the_unit_change_inside_predict(repo_dir, tmp_path):
    """After the release the app sends miles. predict.py must score them like the old km values.

    a = old data (km, before the release)       b = same trips after the release (miles, repaired)
    c = same miles sent with a pre-release date (no repair applied): the damage the repair prevents
    """
    old = make_requests(400, "2026-03-01", 21, None, False).assign(request_ts="2026-03-10 12:00:00")
    miles = (old["distance_km"] * 0.621371).round(4)
    released = old.assign(request_ts="2026-03-24 12:00:00", distance_km=miles)   # same weekday as 03-10
    unrepaired = old.assign(distance_km=miles)
    a = run_predict(repo_dir, old, tmp_path, "old")["p_fail"]
    b = run_predict(repo_dir, released, tmp_path, "released")["p_fail"]
    c = run_predict(repo_dir, unrepaired, tmp_path, "unrepaired")["p_fail"]
    assert np.abs(a - b).mean() < 0.5 * np.abs(a - c).mean()


def test_runtime_is_far_below_five_minutes(repo_dir, tmp_path):
    big = pd.concat([make_requests(3000, "2026-03-17", s, "2026-03-20", False) for s in range(5)], ignore_index=True)
    start = time.time()
    out = run_predict(repo_dir, big, tmp_path)
    assert len(out) == 15000 and time.time() - start < 60


def test_predict_only_imports_what_the_grader_has(repo_dir):
    """predict.py (and the modules it imports) may use only the pinned grader libraries."""
    import ast

    allowed = {"argparse", "sys", "pathlib", "__future__", "joblib", "pandas", "numpy", "sklearn",
               "dataclasses", "feature_builder", "reference_tables", "failure_model", "data_fixes", "json", "typing"}
    for name in ["predict.py", "feature_builder.py", "reference_tables.py", "failure_model.py", "data_fixes.py"]:
        tree = ast.parse((repo_dir / name).read_text())
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert imported <= allowed, (name, imported - allowed)
    assert "audit" not in (repo_dir / "predict.py").read_text()  # training-only module
