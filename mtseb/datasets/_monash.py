"""Loader for the Monash forecasting archive (``.tsf`` files on Zenodo), used for Retrieval."""

from pathlib import Path

import numpy as np

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import RetrievalSeries, check_files, extract_zip, find_one


def load_monash(meta: DatasetMeta, data_folder: Path) -> RetrievalSeries:
    """Load every series of one Monash dataset.

    Series with missing values are left out, because MTSEB v1 uses complete series only.

    Returns
    -------
    RetrievalSeries
        Univariate series of shape ``(1, length)``.
    """
    from aeon.datasets import load_from_tsf_file

    folder = check_files(meta, data_folder)
    extracted = extract_zip(folder / meta.files[0].name)
    frame, _ = load_from_tsf_file(str(find_one(extracted, "*.tsf")))
    names, values = [], []
    for name, series in zip(frame["series_name"], frame["series_value"], strict=True):
        array = np.asarray(series, dtype=np.float32)
        if np.isnan(array).any():
            continue
        names.append(str(name))
        values.append(array[np.newaxis, :])
    return RetrievalSeries(names=tuple(names), values=tuple(values))
