"""Loader for HAS, the Human Activity Segmentation challenge (ECML/PKDD 2023).

The labelled master file holds 250 smartphone recordings with their activity change points.
MTSEB uses the six motion channels that every recording has (accelerometer and magnetometer).
The gyroscope channels are empty in 144 of the 250 recordings and the GPS channels in 106, so
both are left out.
"""

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import SegmentationSeries, check_files
from mtseb.errors import MetadataError

CHANNELS = ("x-acc", "y-acc", "z-acc", "x-mag", "y-mag", "z-mag")


def _read_row(row: dict[str, str]) -> SegmentationSeries:
    channels = [json.loads(row[channel]) for channel in CHANNELS]
    lengths = {len(channel) for channel in channels}
    if len(lengths) != 1:
        raise MetadataError(f"HAS series {row['ts_id']}: channels have lengths {sorted(lengths)}")
    return SegmentationSeries(
        name=f"has-{row['ts_id']}",
        values=np.asarray(channels, dtype=np.float32),
        annotations=(tuple(int(point) for point in json.loads(row["change_points"])),),
        window=None,
    )


def load_has(meta: DatasetMeta, data_folder: Path) -> list[SegmentationSeries]:
    """Load all 250 labelled HAS recordings.

    The original loader uses ``eval``; MTSEB parses the list columns as JSON instead.

    Returns
    -------
    list[SegmentationSeries]
        Series of shape ``(6, length)``, one annotator each.
    """
    folder = check_files(meta, data_folder)
    csv.field_size_limit(1 << 30)
    with (
        zipfile.ZipFile(folder / meta.files[0].name) as archive,
        archive.open("has2023_master.csv") as raw,
    ):
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
        return [_read_row(row) for row in reader]
