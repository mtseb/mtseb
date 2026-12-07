"""Range-based VUS-PR (Paparrizos et al., 2022), computed as aeon's ``range_pr_vus_score``.

aeon loops over 250 thresholds for each of the ``max_buffer_size + 1`` buffer sizes and
scans the whole series every time, which takes minutes for long series. This module
computes the same quantities from one sort of the scores: each point (and each anomaly
range) gets the index of the first threshold that marks it, so the true-positive sums,
predicted counts and existence rewards for all thresholds are cumulative sums. Label
extension, threshold sampling and the area formula are aeon's own functions and
formulas (the three helpers below are copied from aeon 1.6, BSD-3-Clause, because they are
private there). Results agree with aeon up to floating-point summation order (a test checks it).
"""

import warnings

import numpy as np

THRESHOLD_SAMPLES = 250  # aeon's (and the original implementation's) number of thresholds


def _anomaly_bounds(y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) of each run of positive labels (aeon)."""
    labels = np.diff(np.r_[0, y_true > 0, 0])
    index = np.arange(0, labels.shape[0])
    return index[labels == 1], index[labels == -1]


def _extend_anomaly_labels(y_true: np.ndarray, buffer_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Add slopes of ``buffer_size // 2`` points on both sides of each anomaly (aeon)."""
    starts, ends = _anomaly_bounds(y_true)
    if buffer_size <= 1:
        return y_true.astype(np.float64), np.array(list(zip(starts, ends - 1, strict=True)))
    y_true_cont = y_true.astype(np.float64)
    slope_length = buffer_size // 2
    length = y_true_cont.shape[0]
    for s, end in zip(starts, ends, strict=True):
        e = end - 1
        x1 = np.arange(e, min(e + slope_length, length))
        y_true_cont[x1] += np.sqrt(1 - (x1 - e) / buffer_size)
        x2 = np.arange(max(s - slope_length, 0), s)
        y_true_cont[x2] += np.sqrt(1 - (s - x2) / buffer_size)
    y_true_cont = np.clip(y_true_cont, 0, 1)
    starts, ends = _anomaly_bounds(y_true_cont)
    return y_true_cont, np.array(list(zip(starts, ends - 1, strict=True)))


def _uniform_threshold_sampling(y_score: np.ndarray) -> np.ndarray:
    """250 thresholds picked uniformly from the sorted scores, highest first (aeon)."""
    thresholds = np.sort(y_score)[::-1]
    return thresholds[np.linspace(0, thresholds.shape[0] - 1, THRESHOLD_SAMPLES, dtype=np.int_)]


def _first_marking_threshold(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Index of the first (descending) threshold ``t`` with ``value >= t``; ``len`` if none."""
    ascending = thresholds[::-1]
    return len(thresholds) - np.searchsorted(ascending, values, side="right")


def _range_pr_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    buffer_size: int,
    thresholds: np.ndarray,
    point_level: np.ndarray,
) -> float:
    """Compute the PR part of aeon's ``range_pr_roc_auc_support`` for all thresholds at once."""
    n_thresholds = len(thresholds)
    y_true_cont, anomalies = _extend_anomaly_labels(y_true, buffer_size)
    p = np.average([np.sum(y_true), np.sum(y_true_cont)])

    tp = np.cumsum(np.bincount(point_level, weights=y_true_cont, minlength=n_thresholds + 1))
    predicted = np.cumsum(np.bincount(point_level, minlength=n_thresholds + 1))
    tp, predicted = tp[:n_thresholds], predicted[:n_thresholds]

    if anomalies.shape[0]:
        # Ranges are sorted and separated by at least one point, so the bounds
        # s0, e0 + 1, s1, e1 + 1, ... increase strictly; even slots are the range maxima.
        bounds = np.column_stack([anomalies[:, 0], anomalies[:, 1] + 1]).ravel()
        bounds = bounds[bounds < len(y_score)]
        range_max = np.maximum.reduceat(y_score, bounds)[::2]
        anomaly_level = _first_marking_threshold(range_max, thresholds)
        found = np.cumsum(np.bincount(anomaly_level, minlength=n_thresholds + 1))
        existence_reward = found[:n_thresholds] / anomalies.shape[0]
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            existence_reward = np.zeros(n_thresholds) / 0

    recalls = np.zeros(n_thresholds + 2)
    precisions = np.ones(n_thresholds + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recalls[1:-1] = np.minimum(tp / p, 1) * existence_reward
        precisions[1:] = tp / predicted
    recalls[-1] = 1
    return float(np.sum((recalls[1:-1] - recalls[:-2]) * (precisions[1:] + precisions[:-1]) / 2))


def range_pr_vus_score(
    y_true: np.ndarray, y_score: np.ndarray, max_buffer_size: int = 500
) -> float:
    """Return the range-based PR VUS, as ``aeon.benchmarking.metrics.anomaly_detection``."""
    from aeon.benchmarking.metrics.anomaly_detection._util import check_y

    y_true, _ = check_y(y_true, y_score, force_y_pred_continuous=True)
    if np.unique(y_score).shape[0] == 1:
        warnings.warn(
            "Cannot compute metric for a constant value in y_score, returning 0.0!",
            stacklevel=2,
        )
        return 0.0
    thresholds = _uniform_threshold_sampling(y_score)
    point_level = _first_marking_threshold(y_score, thresholds)
    prs = np.zeros(max_buffer_size + 1)
    for buffer_size in range(max_buffer_size + 1):
        prs[buffer_size] = _range_pr_auc(y_true, y_score, buffer_size, thresholds, point_level)
    return float(np.sum(prs) / (max_buffer_size + 1))
