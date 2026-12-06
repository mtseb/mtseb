import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from statsmodels.tsa.stattools import acf

from mtseb.pipelines._windows import (
    autocorrelation,
    cut_windows,
    estimate_period,
    window_length,
    window_starts,
)
from tests.reference.tsbad_period import find_length_rank


@pytest.mark.parametrize("length", [50, 401, 5000])
def test_autocorrelation_matches_statsmodels(length: int) -> None:
    x = np.random.default_rng(0).standard_normal(length).cumsum()
    lags = min(400, length - 1)
    expected = np.asarray(acf(x, nlags=lags, fft=True))
    np.testing.assert_allclose(autocorrelation(x, lags), expected, atol=1e-10)


@settings(max_examples=60, deadline=None)
@given(
    period=st.integers(4, 290),
    noise=st.floats(0.0, 2.0),
    seed=st.integers(0, 10_000),
)
def test_estimate_period_matches_tsbad(period: int, noise: float, seed: int) -> None:
    generator = np.random.default_rng(seed)
    t = np.arange(3000)
    x = np.sin(2 * np.pi * t / period) + noise * generator.standard_normal(len(t))
    assert estimate_period(x) == find_length_rank(x, rank=1)


def test_estimate_period_of_white_noise_matches_tsbad() -> None:
    x = np.random.default_rng(1).standard_normal(25_000)
    assert estimate_period(x) == find_length_rank(x, rank=1)


def test_estimate_period_of_constant_series_is_default() -> None:
    assert estimate_period(np.ones(1000)) == 125


def test_estimate_period_finds_a_clear_period() -> None:
    t = np.arange(2000)
    assert estimate_period(np.sin(2 * np.pi * t / 50)) == 50


@pytest.mark.parametrize(("period", "expected"), [(5, 32), (100, 200), (400, 512)])
def test_window_length_is_two_periods_clipped(period: int, expected: int) -> None:
    assert window_length(period, minimum=32, maximum=512) == expected


@settings(max_examples=200, deadline=None)
@given(length=st.integers(16, 3000), window=st.integers(1, 16), stride=st.integers(1, 16))
def test_window_starts_cover_every_point_once_or_more(
    length: int, window: int, stride: int
) -> None:
    stride = min(stride, window)
    starts = window_starts(length, window, stride)
    covered = np.zeros(length, dtype=bool)
    for start in starts:
        covered[start : start + window] = True
    assert covered.all()
    assert starts[0] == 0
    assert starts[-1] + window == length or starts[-1] + window + stride > length
    assert (starts + window <= length).all()
    assert (np.diff(starts) > 0).all()


def test_cut_windows_takes_the_right_points() -> None:
    values = np.arange(20, dtype=float).reshape(2, 10)
    windows = cut_windows(values, np.array([0, 6]), 4)
    assert windows.shape == (2, 2, 4)
    np.testing.assert_array_equal(windows[1, 0], [6, 7, 8, 9])
    np.testing.assert_array_equal(windows[1, 1], [16, 17, 18, 19])


def test_window_starts_reject_a_stride_longer_than_the_window() -> None:
    with pytest.raises(ValueError, match="stride <= window"):
        window_starts(100, 4, 5)
