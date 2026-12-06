"""Loader for TCPD, the Turing Change Point Dataset (van den Burg and Williams, 2020).

TCPD is not downloaded directly: some of its series come from sources that do not allow
redistribution, so the dataset is built locally with TCPD's own ``make export`` at the pinned
commit (see ``docs/data/sources.md``). MTSEB then checks every built JSON file against
TCPD's MD5 list, which is copied into the dataset metadata. The annotations
(five annotators per series) come from TCPDBench's ``annotations.json``.
"""

import json
from pathlib import Path

import numpy as np

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import SegmentationSeries, check_files
from mtseb.errors import MetadataError


def _read_series(path: Path, annotations: dict[str, list[int]]) -> SegmentationSeries:
    with path.open() as file:
        table = json.load(file)
    channels = [entry["raw"] for entry in table["series"]]
    if any(value is None for channel in channels for value in channel):
        raise MetadataError(
            f"TCPD {table['name']}: has missing values; MTSEB v1 needs complete series"
        )
    return SegmentationSeries(
        name=str(table["name"]),
        values=np.asarray(channels, dtype=np.float32),
        annotations=tuple(tuple(points) for points in annotations.values()),
        window=None,
    )


def load_tcpd(meta: DatasetMeta, data_folder: Path) -> list[SegmentationSeries]:
    """Load the TCPD series listed in the metadata ``files`` (one JSON file per series).

    Returns
    -------
    list[SegmentationSeries]
        Series of shape ``(channels, length)`` with the change points of every annotator.
    """
    folder = check_files(meta, data_folder)
    with (folder / "annotations.json").open() as file:
        all_annotations = json.load(file)
    series = []
    for entry in meta.files:
        if entry.name == "annotations.json":
            continue
        name = entry.name.removesuffix(".json")
        series.append(_read_series(folder / entry.name, all_annotations[name]))
    return series
