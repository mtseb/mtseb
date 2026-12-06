"""Loader for GIFT-Eval (Aksu et al., 2024), used for Retrieval.

Only the test part of each series is used: the last ``test_fraction`` of its points (the
GIFT-Eval test split), so that data seen by models trained on the GIFT-Eval train part is
not reused.
"""

import math
from pathlib import Path

import numpy as np
import pyarrow as pa

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import RetrievalSeries, check_files


def _read_arrow(path: Path) -> pa.Table:  # pyright: ignore[reportUnknownParameterType]
    with pa.memory_map(str(path)) as source:
        return pa.ipc.open_stream(source).read_all()


def load_gifteval(meta: DatasetMeta, data_folder: Path) -> RetrievalSeries:
    """Load the test part of every series of one GIFT-Eval configuration.

    The metadata ``parameters`` must hold ``test_fraction`` (0.1 in GIFT-Eval). Series with
    missing values in the test part are left out.

    Returns
    -------
    RetrievalSeries
        Series of shape ``(channels, length)``.
    """
    test_fraction = float(meta.parameters["test_fraction"])
    folder = check_files(meta, data_folder)
    table = _read_arrow(folder / meta.files[0].name)
    names, values = [], []
    for item_id, target in zip(
        table.column("item_id").to_pylist(), table.column("target").to_pylist(), strict=True
    ):
        array = np.asarray(target, dtype=np.float32)
        if array.ndim == 1:
            array = array[np.newaxis, :]
        start = array.shape[1] - math.ceil(array.shape[1] * test_fraction)
        test_part = array[:, start:]
        if np.isnan(test_part).any():
            continue
        names.append(str(item_id))
        values.append(test_part)
    return RetrievalSeries(names=tuple(names), values=tuple(values))
