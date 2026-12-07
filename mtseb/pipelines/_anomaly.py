"""Anomaly: score windows by their distance to the anomaly-free train part (docs/tasks/anomaly.md).

For each series: window = 2 x the period of the train part, clipped to 32-512 points;
stride = window / 4. A window's score is the mean cosine distance to its 5 nearest windows
that lie fully in the train part. A point's score is the highest score of the windows that
cover it. No labels are used and nothing is trained.

A series whose train part holds 5 or fewer full windows cannot be scored and is skipped
(owner decision 2026-12-07); the dataset score is the mean over the scored series.
"""

import logging

import numpy as np

from mtseb.datasets import AnomalySeries
from mtseb.errors import MetadataError
from mtseb.pipelines._embed import Embed
from mtseb.pipelines._windows import (
    cut_windows,
    estimate_period,
    unit_rows,
    window_length,
    window_starts,
)

MIN_WINDOW = 32
MAX_WINDOW = 512
STRIDE_DIVISOR = 4
NEIGHBOURS = 5
ROW_BLOCK = 4096

logger = logging.getLogger(__name__)


def window_scores(vectors: np.ndarray, is_reference: np.ndarray) -> np.ndarray:
    """Return each window's mean cosine distance to its 5 nearest reference windows.

    A reference window is never its own neighbour.

    Parameters
    ----------
    vectors : np.ndarray
        One vector per window, shape ``(n, dim)``.
    is_reference : np.ndarray
        Boolean mask of the windows that lie fully in the train part.
    """
    unit = unit_rows(vectors)
    reference_index = np.flatnonzero(is_reference)
    if len(reference_index) <= NEIGHBOURS:
        raise MetadataError(
            f"the train part holds {len(reference_index)} windows; anomaly scoring needs more than "
            f"{NEIGHBOURS}"
        )
    reference = unit[reference_index]
    position_in_reference = np.full(len(unit), -1)
    position_in_reference[reference_index] = np.arange(len(reference_index))
    scores = np.empty(len(unit))
    # Rows are scored in blocks so that the distance matrix stays small for long series.
    for start in range(0, len(unit), ROW_BLOCK):
        rows = np.arange(start, min(start + ROW_BLOCK, len(unit)))
        distances = 1.0 - unit[rows] @ reference.T
        own = position_in_reference[rows]
        has_own = own >= 0
        distances[np.flatnonzero(has_own), own[has_own]] = np.inf
        nearest = np.partition(distances, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]
        scores[rows] = nearest.mean(axis=1)
    return scores


def point_scores(scores: np.ndarray, starts: np.ndarray, window: int, length: int) -> np.ndarray:
    """Give each point the highest score of the windows that cover it."""
    points = np.full(length, -np.inf)
    index = starts[:, np.newaxis] + np.arange(window)
    np.maximum.at(points, index.ravel(), np.repeat(scores, window))
    return points


def score_anomaly(labels: np.ndarray, scores: np.ndarray, period: int) -> dict[str, float]:
    """Return VUS-PR (main score, buffer up to one period, as TSB-AD) and AUC-PR.

    VUS-PR is aeon's ``range_pr_vus_score`` computed faster in ``_vus`` (same values).
    """
    from aeon.benchmarking.metrics.anomaly_detection import pr_auc_score

    from mtseb.pipelines._vus import range_pr_vus_score

    return {
        "vus_pr": float(range_pr_vus_score(labels, scores, max_buffer_size=period)),
        "auc_pr": float(pr_auc_score(labels, scores)),
    }


def run_anomaly_series(series: AnomalySeries, embed: Embed) -> dict[str, float] | None:
    """Score one series and return its VUS-PR and AUC-PR with the window settings used.

    Returns ``None`` (the series is skipped, nothing is encoded) when its train part holds
    too few full windows for the nearest-neighbour score.
    """
    period = estimate_period(series.values[0, : series.train_end])
    window = window_length(period, minimum=MIN_WINDOW, maximum=MAX_WINDOW)
    length = series.values.shape[1]
    starts = window_starts(length, window, max(1, window // STRIDE_DIVISOR))
    train_windows = int(np.count_nonzero(starts + window <= series.train_end))
    if train_windows <= NEIGHBOURS:
        logger.warning(
            "%s: skipped, the train part holds %d windows of %d points (more than %d needed)",
            series.name,
            train_windows,
            window,
            NEIGHBOURS,
        )
        return None
    vectors = embed(f"{series.name}-w{window}", cut_windows(series.values, starts, window))
    scores = window_scores(vectors, starts + window <= series.train_end)
    result = score_anomaly(series.labels, point_scores(scores, starts, window, length), period)
    return {**result, "period": float(period), "window": float(window)}


def run_anomaly(data: list[AnomalySeries], embed: Embed) -> dict[str, object]:
    """Score every series of a dataset; the dataset score is the mean over the scored series.

    Raises
    ------
    MetadataError
        If every series is skipped for having too few train windows.
    """
    per_series: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for series in data:
        result = run_anomaly_series(series, embed)
        if result is None:
            skipped.append(series.name)
        else:
            per_series[series.name] = result
    if not per_series:
        raise MetadataError(
            f"every series ({len(data)}) has a train part with too few windows; anomaly scoring "
            f"needs more than {NEIGHBOURS}"
        )
    return {
        "vus_pr": float(np.mean([result["vus_pr"] for result in per_series.values()])),
        "auc_pr": float(np.mean([result["auc_pr"] for result in per_series.values()])),
        "n_series": len(data),
        "n_series_skipped": len(skipped),
        "skipped_series": skipped,
        "per_series": per_series,
    }
