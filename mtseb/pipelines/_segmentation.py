"""Segmentation: find change points where the embedding changes (docs/tasks/segmentation.md).

Window = the length the dataset gives (TSSB), otherwise 2 x the period, clipped to 16-512;
stride = window / 8. At each window start t the change score is the cosine distance between
the mean vector of the 5 windows that end before t and the mean vector of the 5 windows that
start at t. The k highest peaks, at least one window apart, are the predicted change points;
k is the number of annotated change points (the median over annotators).

The metrics are ported from TCPDBench (van den Burg and Williams, 2020, MIT licence):
``f_measure`` exactly, ``covering`` with intervals instead of Python sets (same values).
"""

import itertools

import numpy as np

from mtseb.datasets import SegmentationSeries
from mtseb.pipelines._embed import Embed
from mtseb.pipelines._windows import (
    cut_windows,
    estimate_period,
    unit_rows,
    window_length,
    window_starts,
)

MIN_WINDOW = 16
MAX_WINDOW = 512
STRIDE_DIVISOR = 8
SIDE_WINDOWS = 5


def true_positives(truth: set[int], predicted: set[int], margin: int) -> set[int]:
    """Return the true change points matched by a prediction within ``margin``, no double counting.

    Examples
    --------
    >>> sorted(true_positives({1, 10, 20, 23}, {3, 8, 20}, 5))
    [1, 10, 20]
    """
    remaining = set(list(predicted))
    matched = set()
    for point in truth:
        close = sorted(
            (abs(point - guess), guess) for guess in remaining if abs(point - guess) <= margin
        )
        if not close:
            continue
        matched.add(point)
        remaining.remove(close[0][1])
    return matched


def f_measure(annotations: tuple[tuple[int, ...], ...], predicted: list[int], margin: int) -> float:
    """Return TCPD's F1: precision against all annotators together, recall averaged per annotator.

    Examples
    --------
    >>> f_measure(((10, 20), (11, 20), (10,), (0, 5)), [10, 20], 5)
    1.0
    >>> round(f_measure(((), (10,), (50,)), [10], 5), 10)
    0.9090909091
    """
    # The sets are built exactly as in TCPDBench: the greedy matching follows the iteration
    # order of Python sets, and that order depends on how the sets were filled.
    per_annotator = []
    for points in annotations:
        truth = set(points)
        truth.add(0)
        per_annotator.append(truth)
    guesses = set(predicted)
    guesses.add(0)
    all_truth: set[int] = set()
    for truth in per_annotator:
        for point in truth:
            all_truth.add(point)
    precision = len(true_positives(all_truth, guesses, margin)) / len(guesses)
    recall = float(
        np.mean(
            [len(true_positives(truth, guesses, margin)) / len(truth) for truth in per_annotator]
        )
    )
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _segments(points: tuple[int, ...] | list[int], length: int) -> np.ndarray:
    borders = sorted({0, length} | {point for point in points if 0 < point < length})
    return np.array(list(itertools.pairwise(borders)))


def cover_single(truth: np.ndarray, predicted: np.ndarray, length: int) -> float:
    """Return how well ``predicted`` segments cover ``truth`` segments (Arbelaez 2010, eq. 8)."""
    starts = np.maximum(truth[:, 0, np.newaxis], predicted[np.newaxis, :, 0])
    ends = np.minimum(truth[:, 1, np.newaxis], predicted[np.newaxis, :, 1])
    intersection = np.clip(ends - starts, 0, None)
    sizes_truth = (truth[:, 1] - truth[:, 0])[:, np.newaxis]
    sizes_predicted = (predicted[:, 1] - predicted[:, 0])[np.newaxis, :]
    jaccard = intersection / (sizes_truth + sizes_predicted - intersection)
    return float((sizes_truth[:, 0] * jaccard.max(axis=1)).sum() / length)


def covering(annotations: tuple[tuple[int, ...], ...], predicted: list[int], length: int) -> float:
    """Return the segment covering averaged over annotators (TCPD's ``covering``).

    Examples
    --------
    >>> round(covering(((10, 20), (10,), (0, 5)), [10, 20], 45), 10)
    0.7962962963
    """
    segments = _segments(predicted, length)
    return float(
        np.mean(
            [cover_single(_segments(points, length), segments, length) for points in annotations]
        )
    )


def change_curve(
    vectors: np.ndarray, starts: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate positions and their change scores.

    At a window start t, compare the mean of the 5 windows that end at or before t with the
    mean of the 5 windows that start at t; only positions with 5 windows on each side count.
    """
    unit = unit_rows(vectors)
    prefix = np.vstack([np.zeros((1, unit.shape[1])), np.cumsum(unit, axis=0)])
    after_first = np.arange(len(starts))
    before_end = np.searchsorted(starts + window, starts, side="right")
    valid = (before_end >= SIDE_WINDOWS) & (after_first + SIDE_WINDOWS <= len(starts))
    after_first, before_end = after_first[valid], before_end[valid]
    before = prefix[before_end] - prefix[before_end - SIDE_WINDOWS]
    after = prefix[after_first + SIDE_WINDOWS] - prefix[after_first]
    cosine = (before * after).sum(axis=1) / (
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-12
    )
    return starts[valid], 1.0 - cosine


def top_peaks(positions: np.ndarray, scores: np.ndarray, k: int, min_distance: int) -> list[int]:
    """Pick the k highest scores, each at least ``min_distance`` from the ones picked before."""
    picked: list[int] = []
    available = np.ones(len(positions), dtype=bool)
    while len(picked) < k and available.any():
        best = int(np.flatnonzero(available)[np.argmax(scores[available])])
        picked.append(int(positions[best]))
        available &= np.abs(positions - positions[best]) >= min_distance
    return sorted(picked)


def _margin(parameters: dict[str, int | float | str], length: int) -> int:
    if "margin_points" in parameters:
        return int(parameters["margin_points"])
    return max(1, round(float(parameters["margin_fraction"]) * length))


def run_segmentation_series(
    series: SegmentationSeries, embed: Embed, parameters: dict[str, int | float | str]
) -> dict[str, float | list[int]]:
    """Segment one series; return Covering, F1 and the predicted change points."""
    length = series.values.shape[1]
    window = series.window or window_length(
        estimate_period(series.values[0]), minimum=MIN_WINDOW, maximum=MAX_WINDOW
    )
    starts = window_starts(length, window, max(1, window // STRIDE_DIVISOR))
    vectors = embed(f"{series.name}-w{window}", cut_windows(series.values, starts, window))
    positions, scores = change_curve(vectors, starts, window)
    k = int(np.median([len(points) for points in series.annotations]))
    predicted = top_peaks(positions, scores, k, window)
    return {
        "covering": covering(series.annotations, predicted, length),
        "f1": f_measure(series.annotations, predicted, _margin(parameters, length)),
        "window": float(window),
        "predicted": predicted,
    }


def run_segmentation(
    data: list[SegmentationSeries], embed: Embed, parameters: dict[str, int | float | str]
) -> dict[str, object]:
    """Segment every series of a dataset; the dataset score is the mean over its series."""
    per_series = {
        series.name: run_segmentation_series(series, embed, parameters) for series in data
    }
    return {
        "covering": float(np.mean([result["covering"] for result in per_series.values()])),
        "f1": float(np.mean([result["f1"] for result in per_series.values()])),
        "per_series": per_series,
    }
