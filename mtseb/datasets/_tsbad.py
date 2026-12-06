"""Loader for TSB-AD (anomaly detection): one dataset = the series of one source.

Only the series in TSB-AD's official evaluation list are used (``TSB-AD-U-Eva.csv`` or
``TSB-AD-M-Eva.csv``); the tuning series are left out, as in the TSB-AD protocol.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import AnomalySeries, check_files, extract_zip, find_one
from mtseb.errors import MetadataError


def _train_end(file_name: str) -> int:
    # TSB-AD file names hold the end of the anomaly-free prefix: ..._tr_<end>_1st_<first>.csv
    parts = file_name.removesuffix(".csv").split("_")
    if "tr" not in parts:
        raise MetadataError(f"TSB-AD file name {file_name!r} has no '_tr_<end>' part")
    return int(parts[parts.index("tr") + 1])


def _source_of(file_name: str) -> str:
    return file_name.split("_")[1]


def load_tsbad(meta: DatasetMeta, data_folder: Path) -> list[AnomalySeries]:
    """Load the evaluation series of one TSB-AD source.

    The metadata ``parameters`` must hold ``tsbad_source`` (for example ``"SMD"``) and
    ``variant`` (``"U"`` or ``"M"``). ``files`` holds the archive and the evaluation list.

    Returns
    -------
    list[AnomalySeries]
        One record per series, values of shape ``(channels, length)``.
    """
    source = str(meta.parameters["tsbad_source"])
    variant = str(meta.parameters["variant"])
    folder = check_files(meta, data_folder)
    extracted = extract_zip(folder / f"TSB-AD-{variant}.zip")
    with (folder / f"TSB-AD-{variant}-Eva.csv").open() as file:
        names = [row["file_name"] for row in csv.DictReader(file)]
    selected = [name for name in names if _source_of(name) == source]
    if not selected:
        raise MetadataError(
            f"{meta.name}: no TSB-AD-{variant} evaluation series of source {source}"
        )
    series = []
    for name in selected:
        frame = pd.read_csv(find_one(extracted, name)).dropna()
        labels = frame.pop("Label").to_numpy(dtype=np.int8)
        values = frame.to_numpy(dtype=np.float32).T
        series.append(
            AnomalySeries(name=name, values=values, labels=labels, train_end=_train_end(name))
        )
    return series
