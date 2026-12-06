"""Loader for the tsml archives on Zenodo: UCR, UEA and TSER (``.ts`` files)."""

from pathlib import Path

import numpy as np

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import LabelledData, check_files
from mtseb.errors import MetadataError


def _read_split(folder: Path, name: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    from aeon.datasets import load_from_ts_file

    path = folder / f"{name}_{split}.ts"
    loaded = load_from_ts_file(str(path))
    x, y = loaded[0], loaded[1]
    if not isinstance(x, np.ndarray):
        raise MetadataError(f"{name}: series have different lengths; MTSEB v1 needs equal length")
    if np.isnan(x).any():
        raise MetadataError(f"{name}: series have missing values; MTSEB v1 needs complete series")
    return x.astype(np.float32), np.asarray(y)


def load_tsml(meta: DatasetMeta, data_folder: Path) -> LabelledData:
    """Load one UCR, UEA or TSER dataset in its official train/test split.

    Parameters
    ----------
    meta : DatasetMeta
        The dataset metadata; ``files`` holds ``<name>_TRAIN.ts`` and ``<name>_TEST.ts``,
        as the Zenodo record of the dataset publishes them.
    data_folder : Path
        The root data folder.

    Returns
    -------
    LabelledData
        Series of shape ``(n, channels, length)`` and their labels or targets.
    """
    folder = check_files(meta, data_folder)
    expected = {f"{meta.name}_{split}.ts" for split in ("TRAIN", "TEST")}
    if {entry.name for entry in meta.files} != expected:
        raise MetadataError(f"{meta.name}: files must be exactly {sorted(expected)}")
    x_train, y_train = _read_split(folder, meta.name, "TRAIN")
    x_test, y_test = _read_split(folder, meta.name, "TEST")
    if x_train.shape[2] != meta.length or x_test.shape[2] != meta.length:
        raise MetadataError(
            f"{meta.name}: series length is {x_train.shape[2]}, metadata says {meta.length}"
        )
    return LabelledData(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
