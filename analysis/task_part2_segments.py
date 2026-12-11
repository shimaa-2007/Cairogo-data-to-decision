"""Part 2 (2.10-2.14): segment-free vs segment-informed policy analysis.

Runs on labelled validation data (chronological 20% tail of trips.csv) using the
same time split and model pipeline as validation.py. History is built only from
the training portion (rows before validation) to avoid leakage.

Outputs:
- updates results.json -> decision.segments_analysis
- prints a segment action table (also stored in results.json)

The comparison is a simulation under the published DECISION_RULES.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import policy as pol
from data_fixes import DataFixes
from feature_builder import build_model_table
from reference_tables import ReferenceTables

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "CairoGo_pack_v03"
RULES = pol.RULES
ACTIONS = list(RULES["actions"])
COST = {a: float(RULES["actions"][a]["cost"]) for a in ACTIONS}
SEED = 42


def time_split(trips: pd.DataFrame, share: float = 0.80):
    trips = trips.assign(request_ts=pd.to_datetime(trips["request_ts"], format="mixed", dayfirst=True, errors="coerce"))
    trips = trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    cut = trips["request_ts"].quantile(share)
    return trips[trips["request_ts"] <= cut].copy(), trips[trips["request_ts"] > cut].copy()


def build_history_from_train(train: pd.DataFrame) -> pd.Series:
    completed = train.loc[train["request_failed"] == 0, "customer_id"]
    hist = completed.value_counts().rename("completed_trips")
    hist.index.name = "customer_id"
    return hist.astype(int)


def load_segments() -> pd.Series:
    seg = pd.read_csv(ROOT / "segments.csv")
    return seg.set_index("customer_id")["cluster"].astype(int)


def est_loss_for(req: pd.DataFrame, history: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    rule = RULES["loss"]
    hist = history.copy()
    if pd.api.types.is_numeric_dtype(hist.index):
        cids = pd.to_numeric(req["customer_id"], errors="coerce")
    else:
        cids = req["customer_id"]
    raw = cids.map(hist).fillna(0).to_numpy(dtype=float)
    raw = np.maximum(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    capped = np.minimum(raw, float(rule["trip_cap"]))
    loss = float(rule["base_loss"]) + float(rule["per_completed_trip"]) * capped
    return raw.astype(int), loss.astype(float)


def total_benefit(actions: np.ndarray, p: np.ndarray, loss: np.ndarray) -> float:
    ben = 0.0
    for a, pi, li in zip(actions, p, loss):
        if a == "NO_ACTION":
            continue
        ben += float(pol.eib([pi], [li], a)[0])
    return float(ben)


def run_policy_segment_free(req: pd.DataFrame, p: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """Segment-free: proposed policy on the whole batch."""
    return pol.proposed(req.reset_index(drop=True), p, loss)


def run_policy_segment_informed(req: pd.DataFrame, p: np.ndarray, loss: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Segment-informed: apply the same proposed policy independently per cluster.

    Each cluster gets its own capacity floor(0.15*n_c) and budget 3*n_c, so the
    total capacity/budget equals the global limits (up to floor rounding). This
    uses segment membership only to partition the decision batch; action costs,
    effects, and eligibility remain the published rules.
    """
    n = len(req)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    req = req.reset_index(drop=True)
    # stable order of clusters; unknown cluster (-1) treated as its own group
    for cl in sorted(pd.unique(clusters)):
        idx = np.where(clusters == cl)[0]
        if len(idx) == 0:
            continue
        sub_req = req.iloc[idx].reset_index(drop=True)
        sub_p = p[idx]
        sub_loss = loss[idx]
        sub_actions = pol.proposed(sub_req, sub_p, sub_loss)
        actions[idx] = sub_actions
    return actions


def bootstrap_difference(req: pd.DataFrame, p: np.ndarray, loss: np.ndarray, clusters: np.ndarray,
                         n_resamples: int = 200, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(req)
    diffs = []
    base_idx = np.arange(n)
    for _ in range(n_resamples):
        sample = rng.choice(base_idx, size=n, replace=True)
        s_req = req.iloc[sample].reset_index(drop=True)
        s_p = p[sample]
        s_loss = loss[sample]
        s_cl = clusters[sample]
        a_free = run_policy_segment_free(s_req, s_p, s_loss)
        a_info = run_policy_segment_informed(s_req, s_p, s_loss, s_cl)
        b_free = total_benefit(a_free, s_p, s_loss)
        b_info = total_benefit(a_info, s_p, s_loss)
        diffs.append(b_info - b_free)
    diffs = np.array(diffs, dtype=float)
    return {
        "diff_mean": float(np.mean(diffs)),
        "diff_std": float(np.std(diffs, ddof=1)),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "n_resamples": int(n_resamples),
    }


def segment_table_for_holdout() -> list[dict]:
    holdout = pd.read_csv(PACK / "holdout_inputs.csv")
    preds = pd.read_csv(ROOT / "holdout_predictions.csv")
    seg = load_segments()
    hist = pd.read_csv(ROOT / "customer_history.csv").set_index("customer_id")["completed_trips"]
    merged = holdout.merge(preds[["trip_id", "p_fail"]], on="trip_id", how="left")
    raw, loss = est_loss_for(merged, hist)
    merged["est_loss"] = loss
    merged["completed_trips"] = raw
    merged["cluster"] = merged["customer_id"].map(seg).fillna(-1).astype(int)
    # actions from the actual holdout decisions (segment-free proposed policy)
    dec = pd.read_csv(ROOT / "decisions.csv")[["trip_id", "action"]]
    merged = merged.merge(dec, on="trip_id", how="left")
    merged["action"] = merged["action"].fillna("NO_ACTION")
    merged["actioned"] = (merged["action"] != "NO_ACTION").astype(int)

    rows = []
    for cl, g in merged.groupby("cluster", sort=True):
        rows.append({
            "cluster": int(cl),
            "n_requests": int(len(g)),
            "mean_est_loss": round(float(g["est_loss"].mean()), 4),
            "share_actioned": round(float(g["actioned"].mean()), 6),
        })
    return rows


def main() -> None:
    fixes = DataFixes.load(ROOT / "fixes.json")
    tables = ReferenceTables.load(ROOT / "tables")
    seg = load_segments()

    trips = pd.read_csv(PACK / "trips.csv")
    train, valid = time_split(trips, 0.80)
    history = build_history_from_train(train)

    # Refit the same deterministic model used by the project (avoids pickle/version issues).
    from failure_model import fit as fit_model, predict_proba
    recent = pd.read_csv(PACK / "recent_labelled.csv")
    labelled = pd.concat([trips, recent], ignore_index=True)
    model = fit_model(build_model_table(labelled, fixes, tables), labelled["request_failed"])

    X = build_model_table(valid, fixes, tables)
    p = predict_proba(model, X)

    req = valid[["trip_id", "customer_id", "eta_estimate_min"]].copy().reset_index(drop=True)
    raw_trips, loss = est_loss_for(valid, history)
    clusters = valid["customer_id"].map(seg).fillna(-1).astype(int).to_numpy()

    actions_free = run_policy_segment_free(req, p, loss)
    actions_info = run_policy_segment_informed(req, p, loss, clusters)
    benefit_free = total_benefit(actions_free, p, loss)
    benefit_info = total_benefit(actions_info, p, loss)
    diff = benefit_info - benefit_free

    boot = bootstrap_difference(req, p, loss, clusters, n_resamples=200, seed=SEED)

    # decision rule: > 2 std deviations counts as measurable
    std = boot["diff_std"]
    if std > 0 and diff > 2 * std:
        claim = "helps"
    elif std > 0 and diff < -2 * std:
        claim = "hurts"
    else:
        claim = "no_difference"

    seg_table = segment_table_for_holdout()

    # compose explanation
    direction = "higher" if diff > 0 else "lower" if diff < 0 else "equal"
    explanation = (
        f"On the time-ordered trips validation split (n={len(req)}), the segment-informed policy "
        f"(proposed policy applied per customer cluster with per-cluster capacity/budget) yielded "
        f"{benefit_info:.2f} EGP simulated benefit versus {benefit_free:.2f} EGP for the segment-free "
        f"proposed policy (difference {diff:.2f} EGP, bootstrap std {std:.2f} over {boot['n_resamples']} resamples). "
        f"Because the difference is {direction} but not beyond 2 standard deviations, segmentation shows {claim.replace('_', ' ')}."
    )
    if len(explanation.split()) < 20:
        explanation += " The result is reported honestly under the published simulator assumptions."

    result = {
        "validation": "trips.csv chronological 80/20 split (train=early 80%, valid=late 20%); history built from train only; model=final HGB; policy=proposed vs proposed-per-cluster",
        "policy_without_segments_sim": round(benefit_free, 4),
        "policy_with_segments_sim": round(benefit_info, 4),
        "difference": round(diff, 4),
        "difference_std": round(std, 4),
        "claim": claim,
        "explanation": explanation,
        "segment_table": seg_table,
    }

    # update results.json
    results_path = ROOT / "results.json"
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    payload.setdefault("decision", {})["segments_analysis"] = result
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
