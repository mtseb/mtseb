"""Loader for TSSB, the Time Series Segmentation Benchmark (Ermshaus et al., 2023).

All 75 series form one dataset. Each series has one annotation (its true change points) and
the window length the TSSB authors give for it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import SegmentationSeries, check_files


def load_tssb(meta: DatasetMeta, data_folder: Path) -> list[SegmentationSeries]:
    """Load every TSSB series from ``tssb.csv.zip``.

    Returns
    -------
    list[SegmentationSeries]
        Univariate series of shape ``(1, length)``, one annotator each.
    """
    folder = check_files(meta, data_folder)
    frame = pd.read_csv(folder / meta.files[0].name, compression="zip")
    series = []
    for name, window, change_points, values in zip(
        frame["dataset"],
        frame["window_size"],
        frame["change_points"],
        frame["time_series"],
        strict=True,
    ):
        series.append(
            SegmentationSeries(
                name=str(name),
                values=np.asarray(json.loads(values), dtype=np.float32)[np.newaxis, :],
                annotations=(tuple(int(point) for point in json.loads(change_points)),),
                window=int(window),
            )
        )
    return series
