"""validation.py - honest, time-ordered evaluation (never uses holdout labels).

Two experiments, both measured on labelled rows only:
  * validate_on_trips : train on the earliest 80% of trips.csv, score the latest 20%;
  * recent_before_after (Task 6): train on trips only, score recent_labelled.csv
    without and with the unit repair (same rows, same model procedure).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import failure_model as modeling
from feature_builder import build_model_table
from reference_tables import ReferenceTables
from metrics import score_all
from data_fixes import DataFixes

TRAIN_SHARE = 0.80


def time_split(trips: pd.DataFrame, share: float = TRAIN_SHARE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: everything up to the cut-off trains, the rest validates."""
    trips = trips.assign(request_ts=pd.to_datetime(trips["request_ts"]))
    trips = trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    cut = trips["request_ts"].quantile(share)
    return trips[trips["request_ts"] <= cut], trips[trips["request_ts"] > cut]


def fit_and_score(train: pd.DataFrame, test: pd.DataFrame, train_fixes: DataFixes,
                  test_fixes: DataFixes, tables: ReferenceTables) -> dict[str, float]:
    model = modeling.fit(build_model_table(train, train_fixes, tables), train["request_failed"])
    p = modeling.predict_proba(model, build_model_table(test, test_fixes, tables))
    return score_all(test["request_failed"].to_numpy(), p, test["trip_id"].to_numpy())


def validate_on_trips(trips: pd.DataFrame, fixes: DataFixes, tables: ReferenceTables) -> dict:
    train, valid = time_split(trips)
    scores = fit_and_score(train, valid, fixes, fixes, tables)
    return {**scores, "n_train": len(train), "n_valid": len(valid),
            "train_end": str(train["request_ts"].max()), "valid_start": str(valid["request_ts"].min())}


def recent_before_after(trips: pd.DataFrame, recent: pd.DataFrame, fixes: DataFixes,
                        tables: ReferenceTables) -> dict:
    """Task 6 numbers. 'before' = no unit repair anywhere; 'after' = unit repair in build_model_table()."""
    before = fit_and_score(trips, recent, fixes.without_unit_change(), fixes.without_unit_change(), tables)
    after = fit_and_score(trips, recent, fixes, fixes, tables)
    return {
        "recall_before_fix": before["recall_at_15"], "recall_after_fix": after["recall_at_15"],
        "auc_before_fix": before["auc"], "auc_after_fix": after["auc"],
        "n_recent": len(recent),
    }
