"""The type of the ``embed`` function that every pipeline receives.

``embed(key, x)`` returns the vectors of the series ``x`` (shape ``(n, channels, length)``).
``key`` names the input inside the dataset (``"train"``, ``"test"``, a window set) and is
used for the embedding cache.
"""

from collections.abc import Callable

import numpy as np

type Embed = Callable[[str, np.ndarray], np.ndarray]
