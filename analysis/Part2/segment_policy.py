"""Part 2 - tasks 2.10-2.14: does using customer clusters improve the decision policy?

Everything here is computed on LABELLED validation data. The holdout labels are never used.
Money values are estimated benefits under the published assumptions (simulated, not profit).

Time layout (chronological, same boundaries as the Member 2 calibration split):
    model rows   first 60 %   fit the HGB model, count completed trips, build the customer profile
    segment rows next 20 %    fit the segment rule (never used to score a policy)
    validation   last 20 %    both policies are scored here with the TRUE labels

Segment-informed rule (fixed before looking at validation outcomes):
    p_seg = clip(p_fail * ratio_c, 0, 1),  ratio_c = sum(y) / sum(p_fail) over the segment rows of cluster c.
    Clusters with fewer than MIN_SEGMENT_ROWS segment rows, and customers without a cluster (-1), keep ratio 1.
    Cluster ids are only group keys; they never enter a formula.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import failure_model
import policy as pol
from analysis.task4_customer_segments import FEATURES, choose_k, customer_profile
from data_fixes import DataFixes
from feature_builder import build_model_table
from reference_tables import ReferenceTables

MODEL_SHARE = 0.60
SEGMENT_SHARE = 0.80
MIN_SEGMENT_ROWS = 100
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
UNKNOWN_CLUSTER = -1


# --------------------------------------------------------------------------- data
def parse_request_ts(values: pd.Series) -> pd.Series:
    """ISO strings parse as they are; 'dd/mm/yyyy HH:MM' (spreadsheet re-saves) is read day first."""
    text = values.astype(str)
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    if text.str.contains("/", regex=False).any():
        return pd.to_datetime(text, format="mixed", dayfirst=True)
    return pd.to_datetime(text)


def load_trips(pack_dir: Path) -> pd.DataFrame:
    trips = pd.read_csv(Path(pack_dir) / "trips.csv")
    trips["request_ts"] = parse_request_ts(trips["request_ts"])
    return trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)


def split_time(trips: pd.DataFrame):
    """model rows (<= 60 % quantile), segment rows (60-80 %), validation rows (> 80 %)."""
    cut_model = trips["request_ts"].quantile(MODEL_SHARE)
    cut_segment = trips["request_ts"].quantile(SEGMENT_SHARE)
    model = trips[trips["request_ts"] <= cut_model].reset_index(drop=True)
    segment = trips[(trips["request_ts"] > cut_model) & (trips["request_ts"] <= cut_segment)].reset_index(drop=True)
    valid = trips[trips["request_ts"] > cut_segment].reset_index(drop=True)
    return model, segment, valid


def completed_history(rows: pd.DataFrame) -> pd.Series:
    """customer_id -> completed trips (request_failed == 0) among the given (earlier) rows."""
    done = rows[rows["request_failed"] == 0]
    return done.groupby("customer_id").size().rename("completed_trips")


def model_probabilities(model_rows, other_rows: dict, repo_root: Path) -> dict:
    """Fit the final HGB architecture on the model rows only; return p_fail for every other row set."""
    fixes = DataFixes.load(Path(repo_root) / "fixes.json")
    tables = ReferenceTables.load(Path(repo_root) / "tables")
    fitted = failure_model.fit(build_model_table(model_rows, fixes, tables), model_rows["request_failed"].to_numpy())
    return {
        name: failure_model.predict_proba(fitted, build_model_table(rows, fixes, tables))
        for name, rows in other_rows.items()
    }


# --------------------------------------------------------------------------- segments
def time_safe_segments(rows_before_validation: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Task 4 recipe (profile, scaling, silhouette choice of k in 2..10, seed 0) on pre-validation rows only.

    The submitted segments.csv uses fail_rate over ALL trips, so it already contains validation outcomes.
    """
    profile = customer_profile(rows_before_validation)
    matrix = StandardScaler().fit_transform(profile[FEATURES].to_numpy(dtype=float))
    selection = choose_k(matrix)
    k = int(selection["chosen"]["k"])
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(matrix)
    clusters = pd.Series(labels.astype(int), index=profile["customer_id"].to_numpy(), name="cluster")
    return clusters, {"k": k, "silhouette": float(selection["chosen"]["silhouette"]), "n_customers": int(len(profile))}


def cluster_of(requests: pd.DataFrame, clusters: pd.Series) -> np.ndarray:
    """Cluster id per request; customers missing from the mapping get UNKNOWN_CLUSTER (-1)."""
    return requests["customer_id"].map(clusters).fillna(UNKNOWN_CLUSTER).astype(int).to_numpy()


# --------------------------------------------------------------------------- the two decision inputs
def fit_cluster_ratios(p_segment_rows, y_segment_rows, cluster_segment_rows, min_rows: int = MIN_SEGMENT_ROWS) -> dict:
    """ratio_c = observed failures / predicted failures per cluster on the segment rows (1.0 if too small)."""
    frame = pd.DataFrame({"p": p_segment_rows, "y": y_segment_rows, "c": cluster_segment_rows})
    ratios = {}
    for cluster, group in frame.groupby("c"):
        usable = cluster != UNKNOWN_CLUSTER and len(group) >= min_rows and group["p"].sum() > 0.0
        ratios[int(cluster)] = float(group["y"].sum() / group["p"].sum()) if usable else 1.0
    return ratios


def apply_cluster_ratios(p, cluster_ids, ratios: dict) -> np.ndarray:
    """p_seg = clip(p * ratio_of_cluster, 0, 1); an unseen cluster id keeps ratio 1."""
    factor = np.array([ratios.get(int(c), 1.0) for c in cluster_ids], dtype=float)
    return np.clip(np.asarray(p, dtype=float) * factor, 0.0, 1.0)


# --------------------------------------------------------------------------- policy and simulator
def run_policy(requests: pd.DataFrame, p, loss, policy_name: str = "proposed") -> np.ndarray:
    """One call to the published policy on one batch, with the published constraint check."""
    actions = pol.POLICIES[policy_name](requests, np.asarray(p, dtype=float), np.asarray(loss, dtype=float))
    pol.check(requests, actions)
    return actions


def simulated_benefit(actions, y, loss) -> float:
    """Sum over actioned requests of  y * effectiveness(a) * est_loss - cost(a)  (true label y, not p_fail)."""
    total = 0.0
    for a, yi, li in zip(actions, np.asarray(y, dtype=float), np.asarray(loss, dtype=float)):
        if a != "NO_ACTION":
            total += yi * pol.EFF[a] * li - pol.COST[a]
    return float(total)


def claim_from_difference(difference: float, difference_std: float) -> str:
    if difference > 2.0 * difference_std:
        return "helps"
    if difference < -2.0 * difference_std:
        return "hurts"
    return "no_difference"


def bootstrap_difference(requests, y, loss, p_by_policy: dict, baseline: str, n_boot: int = N_BOOTSTRAP,
                         seed: int = BOOTSTRAP_SEED) -> dict:
    """Resample validation REQUESTS with replacement; re-run every policy on each resample (capacity and
    budget follow the resampled batch) and record benefit(policy) - benefit(baseline). Same resamples for all."""
    y = np.asarray(y, dtype=float)
    loss = np.asarray(loss, dtype=float)
    p_by_policy = {k: np.asarray(v, dtype=float) for k, v in p_by_policy.items()}
    rng = np.random.default_rng(seed)
    n = len(requests)
    diffs = {k: np.empty(n_boot) for k in p_by_policy if k != baseline}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        batch = requests.iloc[idx].reset_index(drop=True)
        base = simulated_benefit(run_policy(batch, p_by_policy[baseline][idx], loss[idx]), y[idx], loss[idx])
        for name in diffs:
            alt = simulated_benefit(run_policy(batch, p_by_policy[name][idx], loss[idx]), y[idx], loss[idx])
            diffs[name][b] = alt - base
    return diffs


# --------------------------------------------------------------------------- 2.13 holdout table
def segment_action_table(holdout_inputs: pd.DataFrame, decisions: pd.DataFrame, segments: pd.DataFrame,
                         history: pd.Series) -> pd.DataFrame:
    """Per cluster of the submitted segments.csv: requests, mean est_loss, share of requests with a paid action."""
    frame = holdout_inputs[["trip_id", "customer_id"]].merge(decisions, on="trip_id", how="left", validate="one_to_one")
    assert frame["action"].notna().all(), "every holdout request needs a decision"
    _, loss_check = pol.est_loss(holdout_inputs.reset_index(drop=True), history)
    assert np.array_equal(frame["est_loss"].to_numpy(dtype=float), np.asarray(loss_check, dtype=float)), \
        "decisions.csv est_loss differs from customer_history.csv + the published loss rule"
    mapping = segments.drop_duplicates("customer_id").set_index("customer_id")["cluster"]
    frame["cluster"] = cluster_of(frame, mapping)
    frame["actioned"] = (frame["action"] != "NO_ACTION").astype(float)
    table = (frame.groupby("cluster")
             .agg(n_requests=("trip_id", "size"), mean_est_loss=("est_loss", "mean"), share_actioned=("actioned", "mean"))
             .reset_index().sort_values("cluster").reset_index(drop=True))
    table["n_requests"] = table["n_requests"].astype(int)
    assert int(table["n_requests"].sum()) == len(holdout_inputs)
    return table


def action_counts_by_cluster(holdout_inputs, decisions, segments) -> pd.DataFrame:
    frame = holdout_inputs[["trip_id", "customer_id"]].merge(decisions[["trip_id", "action", "p_fail"]], on="trip_id")
    mapping = segments.drop_duplicates("customer_id").set_index("customer_id")["cluster"]
    frame["cluster"] = cluster_of(frame, mapping)
    counts = frame.pivot_table(index="cluster", columns="action", values="trip_id", aggfunc="size", fill_value=0)
    counts["mean_p_fail"] = frame.groupby("cluster")["p_fail"].mean()
    return counts.reset_index()


def to_records(table: pd.DataFrame) -> list[dict]:
    return [{"cluster": int(r.cluster), "n_requests": int(r.n_requests),
             "mean_est_loss": float(r.mean_est_loss), "share_actioned": float(r.share_actioned)}
            for r in table.itertuples(index=False)]


def save_decision_keys(results_path: Path, key: str, block: dict) -> None:
    """Write only decision[key] into results.json; every other key stays as it is on disk."""
    path = Path(results_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.setdefault("decision", {})[key] = block
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")