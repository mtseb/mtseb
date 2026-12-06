"""Windows over one long series, shared by Anomaly and Segmentation.

The window length follows TSB-AD: the dominant period of the series, found from its
autocorrelation (``find_length_rank`` in TSB-AD, ported here without statsmodels).
"""

import numpy as np

DEFAULT_PERIOD = 125
MAX_PERIOD = 300
MAX_LAG = 400
FIRST_LAG = 3
PERIOD_POINTS = 20_000


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Return the autocorrelation of a 1-D series at lags 0 to ``max_lag`` (statsmodels ``acf``).

    Examples
    --------
    >>> autocorrelation(np.array([1.0, -1.0, 1.0, -1.0]), 2).round(2)
    array([ 1.  , -0.75,  0.5 ])
    """
    centered = x - x.mean()
    size = 1 << int(np.ceil(np.log2(2 * len(x) - 1)))
    spectrum = np.fft.rfft(centered, size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum), size)[: max_lag + 1]
    return correlation / correlation[0]


def estimate_period(x: np.ndarray) -> int:
    """Estimate the dominant period of a 1-D series, as TSB-AD's ``find_length_rank(rank=1)``.

    The period is the lag of the highest local maximum of the autocorrelation after lag 3,
    among the first 20,000 points. Without a local maximum, or above 300, it is 125.
    """
    from scipy.signal import argrelextrema

    head = x[:PERIOD_POINTS]
    if len(head) <= FIRST_LAG + 2 or np.std(head) == 0:
        return DEFAULT_PERIOD
    correlation = autocorrelation(head, min(MAX_LAG, len(head) - 1))[FIRST_LAG:]
    local_maxima = argrelextrema(correlation, np.greater)[0]
    if len(local_maxima) == 0:
        return DEFAULT_PERIOD
    period = int(local_maxima[np.argmax(correlation[local_maxima])]) + FIRST_LAG
    if period > MAX_PERIOD:
        return DEFAULT_PERIOD
    return period


def window_length(period: int, *, minimum: int, maximum: int) -> int:
    """Return two periods, clipped to ``[minimum, maximum]``."""
    return int(np.clip(2 * period, minimum, maximum))


def window_starts(length: int, window: int, stride: int) -> np.ndarray:
    """Return window start positions that cover a series of ``length`` points.

    Windows start every ``stride`` points; one last window is aligned to the end of the
    series when the stride does not reach it, so every point is covered.

    Examples
    --------
    >>> window_starts(10, 4, 3)
    array([0, 3, 6])
    >>> window_starts(11, 4, 3)
    array([0, 3, 6, 7])
    """
    if not 1 <= stride <= window <= length:
        raise ValueError(f"need 1 <= stride <= window <= length, got {stride}, {window}, {length}")
    starts = np.arange(0, length - window + 1, stride)
    if starts[-1] + window < length:
        starts = np.append(starts, length - window)
    return starts


def cut_windows(values: np.ndarray, starts: np.ndarray, window: int) -> np.ndarray:
    """Cut windows from a ``(channels, length)`` series: result ``(n, channels, window)``."""
    index = starts[:, np.newaxis] + np.arange(window)
    return np.ascontiguousarray(values[:, index].transpose(1, 0, 2))


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Return the rows scaled to length 1 (a zero row stays zero)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0, norms, 1.0)
