"""metrics.py - the published Recall@15 rule and the other validation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

CAPACITY = 0.15


def recall_at_15(y, p, trip_id) -> float:
    """Failures inside the top floor(15% N) by p (ties: trip_id ascending) / all failures.

    Returns nan when there is no failure (recall is undefined).
    """
    y, p, trip_id = np.asarray(y), np.asarray(p), np.asarray(trip_id)
    if y.sum() == 0:
        return float("nan")
    top = np.lexsort((trip_id, -p))[: int(np.floor(CAPACITY * len(y)))]
    return float(y[top].sum() / y.sum())


def score_all(y, p, trip_id) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "recall_at_15": recall_at_15(y, p, trip_id),
        "brier": float(brier_score_loss(y, p)),
    }
