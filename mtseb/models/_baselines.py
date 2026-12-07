"""The baselines that every model is compared with: Raw, catch22 and MiniRocket.

None of them uses labels or learns from the benchmark data. Each one first resamples every
series to ``RESAMPLED_LENGTH`` points, so features have the same meaning for every dataset.
"""

import numpy as np

from mtseb._meta import ModelMeta
from mtseb.models._base import encode_in_batches, resample, z_normalize

RESAMPLED_LENGTH = 512


class Raw:
    """The z-normalized series values themselves, resampled to 512 points per channel."""

    def __init__(self, meta: ModelMeta) -> None:
        self.meta = meta
        self.device = "cpu"

    def __repr__(self) -> str:
        return "Raw()"

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return the z-normalized, resampled values, shape ``(n, channels * 512)``."""
        return encode_in_batches(
            lambda rows: resample(z_normalize(rows), RESAMPLED_LENGTH),
            x,
            is_univariate=True,
            batch_size=4096,
            name=self.meta.name,
        )


class Catch22:
    """The 22 catch22 features (Lubba et al., 2019) of each channel, from aeon."""

    def __init__(self, meta: ModelMeta) -> None:
        self.meta = meta
        self.device = "cpu"

    def __repr__(self) -> str:
        return "Catch22()"

    def _embed(self, rows: np.ndarray) -> np.ndarray:
        from aeon.transformations.collection.feature_based import Catch22 as AeonCatch22

        # float64 always: resampling gives float64, but a float32 series that already has
        # 512 points is passed through, and aeon's numba code needs one dtype.
        series = resample(z_normalize(rows.astype(np.float64)), RESAMPLED_LENGTH)[:, np.newaxis, :]
        features = AeonCatch22(replace_nans=True).fit_transform(series)
        return np.asarray(features, dtype=np.float32)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return 22 features per channel, shape ``(n, channels * 22)``."""
        return encode_in_batches(
            self._embed, x, is_univariate=True, batch_size=4096, name=self.meta.name
        )


class MiniRocket:
    """MiniRocket features (Dempster et al., 2021) of each channel, without labels.

    MiniRocket's bias values are fitted once, in the constructor, on seeded random walks of
    512 points, and never on benchmark data. So the same series always gets the same
    features, whichever split or dataset it comes from.
    """

    def __init__(self, meta: ModelMeta, *, seed: int = 0) -> None:
        from aeon.transformations.collection.convolution_based import MiniRocket as AeonMiniRocket

        self.meta = meta
        self.device = "cpu"
        self.seed = seed
        generator = np.random.default_rng(seed)
        walks = np.cumsum(generator.standard_normal((256, 1, RESAMPLED_LENGTH)), axis=-1)
        self._transform = AeonMiniRocket(random_state=seed).fit(z_normalize(walks))

    def __repr__(self) -> str:
        return f"MiniRocket(seed={self.seed})"

    def _embed(self, rows: np.ndarray) -> np.ndarray:
        # float64 always: resampling gives float64, but a float32 series that already has
        # 512 points is passed through, and aeon's numba code needs one dtype.
        series = resample(z_normalize(rows.astype(np.float64)), RESAMPLED_LENGTH)[:, np.newaxis, :]
        return np.asarray(self._transform.transform(series), dtype=np.float32)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return MiniRocket features per channel, shape ``(n, channels * 9996)``."""
        return encode_in_batches(
            self._embed, x, is_univariate=True, batch_size=1024, name=self.meta.name
        )
