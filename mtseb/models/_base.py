"""The encoder interface and the steps every encoder shares.

An encoder turns series of shape ``(n, channels, length)`` into one vector per series,
shape ``(n, dim)``. A univariate model encodes each channel on its own and the channel
vectors are joined in channel order (``docs/tasks``, shared step).
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np

from mtseb._meta import ModelMeta
from mtseb.errors import EmbeddingError


class Encoder(Protocol):
    """What MTSEB needs from a model: its metadata, its device and ``encode``."""

    meta: ModelMeta
    device: str

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return one vector per series: ``(n, channels, length)`` to ``(n, dim)``."""
        ...


def check_embeddings(embeddings: np.ndarray, n_series: int, name: str) -> np.ndarray:
    """Check that a model returned one finite 2-D vector per series.

    Raises
    ------
    EmbeddingError
        If the shape is wrong or a value is NaN or infinite.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] != n_series:
        raise EmbeddingError(
            f"{name}: expected embeddings of shape ({n_series}, dim), got {embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise EmbeddingError(f"{name}: embeddings contain NaN or infinite values")
    return embeddings


def encode_in_batches(
    embed_batch: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    *,
    is_univariate: bool,
    batch_size: int,
    name: str,
) -> np.ndarray:
    """Encode series in batches, channel by channel for a univariate model.

    Parameters
    ----------
    embed_batch : Callable
        Encodes one batch: ``(b, length)`` for a univariate model, ``(b, channels, length)``
        otherwise, to ``(b, dim)``.
    x : np.ndarray
        Series of shape ``(n, channels, length)``.
    is_univariate : bool
        Whether the model takes one channel at a time.
    batch_size : int
        Number of rows given to ``embed_batch`` at once.
    name : str
        The model name, used in error messages.

    Returns
    -------
    np.ndarray
        Shape ``(n, dim)`` for a multivariate model, ``(n, channels * dim)`` for a
        univariate one, with the vector of channel 0 first.
    """
    if x.ndim != 3:
        raise EmbeddingError(f"{name}: input must have shape (n, channels, length), got {x.shape}")
    n_series, n_channels, length = x.shape
    rows = x.reshape(n_series * n_channels, length) if is_univariate else x
    parts = [
        embed_batch(rows[start : start + batch_size]) for start in range(0, len(rows), batch_size)
    ]
    embeddings = check_embeddings(np.concatenate(parts).astype(np.float32), len(rows), name)
    if is_univariate:
        embeddings = embeddings.reshape(n_series, n_channels * embeddings.shape[1])
    return embeddings


def z_normalize(x: np.ndarray) -> np.ndarray:
    """Z-normalize each channel of each series along time; a constant channel becomes zeros."""
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.where(std > 0, std, 1.0)


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Resample series to a fixed length by linear interpolation along the last axis.

    Examples
    --------
    >>> resample(np.array([[0.0, 2.0]]), 3)
    array([[0., 1., 2.]])
    """
    old_length = x.shape[-1]
    if old_length == length:
        return x
    positions = np.linspace(0, old_length - 1, length)
    left = np.floor(positions).astype(int)
    right = np.minimum(left + 1, old_length - 1)
    weight = positions - left
    return x[..., left] * (1 - weight) + x[..., right] * weight
