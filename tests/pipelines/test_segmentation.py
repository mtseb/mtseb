import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from mtseb.datasets import SegmentationSeries
from mtseb.pipelines._segmentation import (
    change_curve,
    covering,
    f_measure,
    run_segmentation,
    top_peaks,
)
from tests.reference import tcpd_metrics

points = st.lists(st.integers(1, 299), max_size=6, unique=True)


@settings(max_examples=300, deadline=None)
@given(
    annotations=st.lists(points, min_size=1, max_size=5),
    predicted=points,
    margin=st.integers(1, 20),
)
def test_f_measure_matches_tcpdbench(
    annotations: list[list[int]], predicted: list[int], margin: int
) -> None:
    reference = tcpd_metrics.f_measure(dict(enumerate(annotations)), predicted, margin=margin)
    assert isinstance(reference, float)
    ours = f_measure(tuple(tuple(points) for points in annotations), predicted, margin)
    assert abs(ours - reference) < 1e-12


@settings(max_examples=300, deadline=None)
@given(annotations=st.lists(points, min_size=1, max_size=5), predicted=points)
def test_covering_matches_tcpdbench(annotations: list[list[int]], predicted: list[int]) -> None:
    reference = tcpd_metrics.covering(dict(enumerate(annotations)), predicted, 300)
    ours = covering(tuple(tuple(points) for points in annotations), predicted, 300)
    assert abs(ours - reference) < 1e-12


def test_change_curve_peaks_at_a_step() -> None:
    starts = np.arange(0, 1000 - 16 + 1, 2)
    vectors = np.where((starts < 500)[:, None], [[1.0, 0.0]], [[0.0, 1.0]])
    positions, scores = change_curve(vectors, starts, 16)
    assert positions[np.argmax(scores)] == 500
    assert scores.max() > 0.9


def test_change_curve_only_uses_positions_with_five_windows_each_side() -> None:
    starts = np.arange(0, 100, 4)
    positions, _ = change_curve(
        np.random.default_rng(0).standard_normal((len(starts), 3)), starts, 8
    )
    assert positions.min() >= 8 + 4 * 4
    assert positions.max() <= starts[-5]


def test_top_peaks_keep_their_distance() -> None:
    positions = np.arange(10) * 10
    scores = np.array([0, 9, 8, 0, 0, 0, 7, 0, 0, 0], dtype=float)
    assert top_peaks(positions, scores, 2, 15) == [10, 60]


def test_two_regimes_are_split_at_the_true_change_point() -> None:
    generator = np.random.default_rng(0)
    t = np.arange(4000)
    values = np.where(t < 2000, np.sin(2 * np.pi * t / 20), np.sin(2 * np.pi * t / 60))
    values = (values + 0.05 * generator.standard_normal(len(t)))[np.newaxis, :]

    def spectrum(key: str, x: np.ndarray) -> np.ndarray:
        return np.abs(np.fft.rfft(x[:, 0, :], axis=1))

    series = SegmentationSeries(name="two", values=values, annotations=((2000,),), window=120)
    result = run_segmentation([series], spectrum, {"margin_fraction": 0.01})
    assert result["f1"] == 1.0
    assert float(str(result["covering"])) > 0.97
