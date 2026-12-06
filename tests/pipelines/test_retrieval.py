import numpy as np
import pytest

from mtseb.datasets import RetrievalSeries
from mtseb.pipelines._retrieval import (
    WINDOW,
    draw_windows,
    ranks_of_targets,
    run_retrieval,
    score_ranks,
)


def sine_collection(n: int) -> RetrievalSeries:
    t = np.arange(4 * WINDOW)
    values = tuple(np.sin(2 * np.pi * t * (5 + i) / WINDOW)[np.newaxis, :] for i in range(n))
    return RetrievalSeries(names=tuple(str(i) for i in range(n)), values=values)


def spectrum(key: str, x: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.rfft(x[:, 0, :], axis=1))


def test_score_ranks() -> None:
    scores = score_ranks(np.array([1, 2, 11]))
    assert scores["recall_at_1"] == pytest.approx(1 / 3)
    assert scores["recall_at_10"] == pytest.approx(2 / 3)
    assert scores["ndcg_at_10"] == pytest.approx((1 + 1 / np.log2(3)) / 3)
    assert scores["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 11) / 3)


def test_a_model_that_sees_the_series_is_perfect() -> None:
    result = run_retrieval(sine_collection(20), spectrum)
    assert result["ndcg_at_10"] == pytest.approx(1.0)
    assert result["continuation"]["recall_at_1"] == pytest.approx(1.0)  # pyright: ignore[reportIndexIssue]


def test_a_constant_model_scores_worst_not_best() -> None:
    result = run_retrieval(sine_collection(20), lambda key, x: np.ones((len(x), 4)))
    assert result["identity"]["recall_at_1"] == 0.0  # pyright: ignore[reportIndexIssue]
    assert result["identity"]["mrr"] == pytest.approx(1 / 20)  # pyright: ignore[reportIndexIssue]


def test_short_series_are_left_out() -> None:
    data = sine_collection(12)
    short = RetrievalSeries(
        names=(*data.names, "short"), values=(*data.values, np.zeros((1, 1000)))
    )
    result = run_retrieval(short, spectrum)
    assert result["n_eligible"] == 12


def test_identity_target_overlaps_neither_query_nor_continuation() -> None:
    generator = np.random.default_rng(0)
    for (query, other), length in zip(
        draw_windows([1536, 2000, 5000] * 50, generator), [1536, 2000, 5000] * 50, strict=True
    ):
        assert other + WINDOW <= query or other >= query + 2 * WINDOW
        assert 0 <= other <= length - WINDOW
        assert query + 2 * WINDOW <= length


def test_ranks_count_ties_against_the_model() -> None:
    assert list(ranks_of_targets(np.eye(2), np.eye(2))) == [1, 1]
    assert list(ranks_of_targets(np.ones((3, 2)), np.ones((3, 2)))) == [3, 3, 3]
