"""The fast VUS-PR gives aeon's ``range_pr_vus_score`` (kept here as the reference)."""

import numpy as np
import pytest
from aeon.benchmarking.metrics.anomaly_detection import range_pr_vus_score as aeon_vus

from mtseb.pipelines._vus import range_pr_vus_score


def random_case(seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    generator = np.random.default_rng(seed)
    n = int(generator.integers(50, 2000))
    labels = np.zeros(n, dtype=np.int8)
    for _ in range(int(generator.integers(1, 6))):
        start = int(generator.integers(0, n - 5))
        labels[start : start + int(generator.integers(1, 60))] = 1
    if seed % 4 == 0:
        labels[-3:] = 1  # an anomaly that runs to the end of the series
    if seed % 5 == 0:
        labels[:2] = 1  # and one at its start
    scores = generator.random(n)
    if seed % 3 == 0:
        scores = np.round(scores, 1)  # many tied scores
    scores[labels == 1] += generator.random() * 0.5
    return labels, scores, int(generator.integers(0, 80))


@pytest.mark.parametrize("seed", range(30))
def test_same_as_aeon(seed: int) -> None:
    labels, scores, buffer = random_case(seed)
    expected = aeon_vus(labels, scores, max_buffer_size=buffer)
    assert range_pr_vus_score(labels, scores, max_buffer_size=buffer) == pytest.approx(
        expected, abs=1e-12
    )


def test_constant_scores_give_zero_as_aeon() -> None:
    labels = np.array([0, 1, 1, 0, 0], dtype=np.int8)
    with pytest.warns(UserWarning, match="constant"):
        assert range_pr_vus_score(labels, np.ones(5), max_buffer_size=2) == 0.0
