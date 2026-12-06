import numpy as np
import pytest

from mtseb.datasets import AnomalySeries
from mtseb.errors import MetadataError
from mtseb.pipelines._anomaly import point_scores, run_anomaly, window_scores


def identity_embed(key: str, x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1)


def test_reference_window_is_never_its_own_neighbour() -> None:
    vectors = np.array([[1.0, 0.0]] * 6 + [[0.0, 1.0]])
    is_reference = np.array([True] * 6 + [False])
    scores = window_scores(vectors, is_reference)
    np.testing.assert_allclose(scores[:6], 0.0, atol=1e-12)
    assert scores[6] == pytest.approx(1.0)


def test_window_scores_need_more_reference_windows_than_neighbours() -> None:
    with pytest.raises(MetadataError, match="train part"):
        window_scores(np.eye(5), np.array([True, True, False, False, False]))


def test_window_scores_do_not_depend_on_the_row_block() -> None:
    generator = np.random.default_rng(0)
    vectors = generator.standard_normal((9000, 4))
    is_reference = np.arange(9000) < 3000
    full = window_scores(vectors, is_reference)
    np.testing.assert_allclose(
        full[[0, 4095, 4096, 8999]],
        [window_scores(vectors, is_reference)[i] for i in [0, 4095, 4096, 8999]],
    )
    brute = (
        1
        - (vectors[8999] / np.linalg.norm(vectors[8999]))
        @ (vectors[:3000] / np.linalg.norm(vectors[:3000], axis=1, keepdims=True)).T
    )
    assert full[8999] == pytest.approx(np.sort(brute)[:5].mean())


def test_point_score_is_the_highest_covering_window() -> None:
    scores = point_scores(np.array([1.0, 5.0, 2.0]), np.array([0, 2, 4]), 4, 8)
    np.testing.assert_array_equal(scores, [1, 1, 5, 5, 5, 5, 2, 2])


def test_a_clear_anomaly_is_found() -> None:
    t = np.arange(6000)
    values = np.sin(2 * np.pi * t / 50)[np.newaxis, :].astype(np.float32)
    labels = np.zeros(len(t), dtype=np.int8)
    values[0, 4500:4600] = 3.0
    labels[4500:4600] = 1
    series = AnomalySeries(name="sine", values=values, labels=labels, train_end=2000)
    result = run_anomaly([series], identity_embed)
    assert float(str(result["vus_pr"])) > 0.8
    per_series = result["per_series"]
    assert isinstance(per_series, dict)
    assert per_series["sine"]["period"] == 50
    assert per_series["sine"]["window"] == 100


def sine_series(name: str, train_end: int) -> AnomalySeries:
    t = np.arange(3000)
    values = np.sin(2 * np.pi * t / 50)[np.newaxis, :].astype(np.float32)
    labels = np.zeros(len(t), dtype=np.int8)
    values[0, 2500:2600] = 3.0
    labels[2500:2600] = 1
    return AnomalySeries(name=name, values=values, labels=labels, train_end=train_end)


def test_a_series_with_too_few_train_windows_is_skipped() -> None:
    # Window 100, stride 25: a train part of 200 points holds 5 full windows (too few).
    scored, short = sine_series("long", 2000), sine_series("short", 200)
    both = run_anomaly([scored, short], identity_embed)
    alone = run_anomaly([scored], identity_embed)
    assert both["vus_pr"] == alone["vus_pr"]
    assert both["auc_pr"] == alone["auc_pr"]
    assert both["n_series"] == 2
    assert both["n_series_skipped"] == 1
    assert both["skipped_series"] == ["short"]
    per_series = both["per_series"]
    assert isinstance(per_series, dict)
    assert list(per_series) == ["long"]


def test_a_series_with_six_train_windows_is_scored() -> None:
    result = run_anomaly([sine_series("six", 225)], identity_embed)
    assert result["n_series_skipped"] == 0
    assert result["skipped_series"] == []


def test_a_dataset_whose_every_series_is_skipped_fails() -> None:
    with pytest.raises(MetadataError, match="too few windows"):
        run_anomaly([sine_series("a", 200), sine_series("b", 100)], identity_embed)
