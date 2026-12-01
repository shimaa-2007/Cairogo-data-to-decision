"""Part 1 Task 4: one K-means segment per customer in trips.csv.

The method follows the student guide and Lab 8 / Lab 9: build a numeric
profile, scale it, try k from 2 to 10, and keep diagnostics (silhouette,
seed-to-seed adjusted Rand index, and cluster sizes).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRIPS_CANDIDATES = [
    ROOT / "CairoGo_pack_v03" / "trips.csv",
    Path(r"B:\Projects\ML\Team\CairoGo_pack_v03\trips.csv"),
]
FEATURES = [
    "log_n_requests",
    "fail_rate",
    "mean_fare",
    "mean_distance",
    "night_share",
    "cash_share",
]
SEEDS = (0, 1, 2, 3, 4)
MIN_SHARE = 0.02
MAX_SHARE = 0.80


def find_trips() -> Path:
    for path in TRIPS_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "trips.csv was not found. Place the pack file at CairoGo_pack_v03/trips.csv."
    )


def customer_profile(trips: pd.DataFrame) -> pd.DataFrame:
    """One row per customer. Features are known from the customer's own trips."""
    frame = trips.copy()
    hour = pd.to_datetime(frame["request_ts"]).dt.hour
    frame["is_night"] = ((hour < 6) | (hour >= 22)).astype(float)
    frame["is_cash"] = (frame["payment_method"].astype(str).str.lower() == "cash").astype(float)
    profile = (
        frame.groupby("customer_id", as_index=False)
        .agg(
            n_requests=("trip_id", "size"),
            fail_rate=("request_failed", "mean"),
            mean_fare=("est_fare", "mean"),
            mean_distance=("distance_km", "mean"),
            night_share=("is_night", "mean"),
            cash_share=("is_cash", "mean"),
        )
    )
    profile["log_n_requests"] = np.log1p(profile["n_requests"].astype(float))
    return profile


def _fit(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return model.fit_predict(matrix)


def _size_ok(labels: np.ndarray) -> bool:
    shares = np.bincount(labels) / len(labels)
    return bool(np.all((shares >= MIN_SHARE) & (shares <= MAX_SHARE)))


def choose_k(matrix: np.ndarray) -> dict:
    """Highest silhouette among k = 2..10 whose clusters all sit in 2%–80%."""
    rows = []
    for k in range(2, 11):
        labels = _fit(matrix, k, seed=0)
        shares = np.bincount(labels) / len(labels)
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(matrix, labels)),
                "size_ok": _size_ok(labels),
                "min_share": float(shares.min()),
                "max_share": float(shares.max()),
            }
        )
    eligible = [row for row in rows if row["size_ok"]]
    if not eligible:
        raise RuntimeError(
            "No k in 2..10 puts every cluster between 2% and 80% of customers."
        )
    best = max(eligible, key=lambda row: row["silhouette"])
    return {"chosen": best, "grid": rows}


def stability_ari(matrix: np.ndarray, k: int) -> float:
    """Mean adjusted Rand index between the five seed labelings."""
    labelings = [_fit(matrix, k, seed) for seed in SEEDS]
    scores = [
        adjusted_rand_score(labelings[i], labelings[j])
        for i in range(len(labelings))
        for j in range(i + 1, len(labelings))
    ]
    return float(np.mean(scores))


def _segment_name(row: pd.Series, overall: pd.Series) -> str:
    """Name the cluster by the feature that stands furthest from the customer average."""
    gaps = {
        "night riders": row["night_share"] - overall["night_share"],
        "long high-fare riders": (row["mean_fare"] - overall["mean_fare"]) / overall["mean_fare"],
        "short-trip regulars": (row["n_requests"] - overall["n_requests"]) / overall["n_requests"],
    }
    # A high night share is the clearest split in this pack, so it wins when it is large.
    if row["night_share"] >= 0.5:
        return "night riders"
    return max(gaps, key=gaps.get)


def _sentence(cluster_id: int, row: pd.Series, n_customers: int, name: str) -> str:
    share = 100.0 * row["n_customers"] / n_customers
    text = (
        f"Cluster {cluster_id} is {name}: {int(row['n_customers'])} customers ({share:.1f}%), "
        f"about {row['n_requests']:.1f} requests each, a {row['fail_rate']:.1%} failure rate, "
        f"{row['mean_fare']:.0f} EGP average fare, {row['mean_distance']:.1f} km average distance, "
        f"{row['night_share']:.1%} night requests and {row['cash_share']:.1%} cash payments."
    )
    if len(text.split()) < 8:
        raise RuntimeError(f"Interpretation for cluster {cluster_id} is shorter than 8 words.")
    return text


def interpretations(profile: pd.DataFrame) -> dict[str, str]:
    grouped = (
        profile.groupby("cluster")
        .agg(
            n_customers=("customer_id", "size"),
            n_requests=("n_requests", "mean"),
            fail_rate=("fail_rate", "mean"),
            mean_fare=("mean_fare", "mean"),
            mean_distance=("mean_distance", "mean"),
            night_share=("night_share", "mean"),
            cash_share=("cash_share", "mean"),
        )
        .sort_index()
    )
    total = int(len(profile))
    overall = profile[["n_requests", "fail_rate", "mean_fare", "mean_distance", "night_share", "cash_share"]].mean()
    return {
        str(int(idx)): _sentence(int(idx), row, total, _segment_name(row, overall))
        for idx, row in grouped.iterrows()
    }


def load_results() -> dict:
    path = ROOT / "results.json"
    source = path if path.is_file() else ROOT / "results_template.json"
    with source.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_results(payload: dict) -> None:
    with (ROOT / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")


def run(write: bool = True) -> dict:
    trips = pd.read_csv(find_trips())
    profile = customer_profile(trips)
    matrix = StandardScaler().fit_transform(profile[FEATURES].to_numpy(dtype=float))
    selection = choose_k(matrix)
    k = int(selection["chosen"]["k"])
    labels = _fit(matrix, k, seed=0)
    if not _size_ok(labels):
        raise RuntimeError("Chosen clustering violates the 2%–80% size rule.")
    profile = profile.copy()
    profile["cluster"] = labels.astype(int)
    ari = stability_ari(matrix, k)
    sentences = interpretations(profile)
    summary = {
        "n_customers": int(profile["customer_id"].nunique()),
        "segmentation": {
            "method": "kmeans",
            "k": k,
            "features": list(FEATURES),
            "scaled": True,
            "silhouette": float(selection["chosen"]["silhouette"]),
            "stability_ari": ari,
            "stability_method": "mean ARI between 5 random seeds",
        },
        "segment_interpretations": sentences,
        "k_grid": selection["grid"],
        "cluster_sizes": {
            str(int(cid)): int(n)
            for cid, n in profile["cluster"].value_counts().sort_index().items()
        },
    }
    if write:
        out = profile[["customer_id", "cluster"]].sort_values("customer_id")
        out.to_csv(ROOT / "segments.csv", index=False)
        results = load_results()
        results["segmentation"] = summary["segmentation"]
        results["segment_interpretations"] = sentences
        save_results(results)
    return summary


def main() -> None:
    summary = run(write=True)
    print(json.dumps({k: summary[k] for k in ("n_customers", "segmentation", "cluster_sizes", "k_grid", "segment_interpretations")}, indent=2))


if __name__ == "__main__":
    main()
