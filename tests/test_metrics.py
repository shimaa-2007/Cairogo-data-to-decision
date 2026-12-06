import numpy as np

from metrics import recall_at_15


def test_recall_counts_failures_in_the_top_floor_15_percent():
    y = np.zeros(20, dtype=int)
    y[[0, 1, 2, 3]] = 1  # 4 failures, top 15% of 20 = 3 requests
    p = np.linspace(1, 0, 20)  # request 0 has the highest p
    assert recall_at_15(y, p, np.arange(20)) == 3 / 4


def test_ties_are_broken_by_trip_id_ascending():
    y = np.array([0, 1, 0, 0, 0, 0, 1])
    p = np.full(7, 0.5)
    ids = np.array([7, 1, 6, 5, 4, 3, 2])  # top floor(.15*7)=1 -> smallest trip_id = 1 (a failure)
    assert recall_at_15(y, p, ids) == 0.5


def test_no_failures_is_nan():
    assert np.isnan(recall_at_15([0, 0, 0], [0.1, 0.2, 0.3], [1, 2, 3]))
