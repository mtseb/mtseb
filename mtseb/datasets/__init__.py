"""Dataset loaders: one per source, each turning downloaded files into MTSEB data records."""

from collections.abc import Callable
from pathlib import Path

from mtseb._meta import DatasetMeta
from mtseb.datasets._base import (
    AnomalySeries,
    DatasetData,
    LabelledData,
    RetrievalSeries,
    SegmentationSeries,
    check_files,
    download,
)
from mtseb.datasets._gifteval import load_gifteval
from mtseb.datasets._has import load_has
from mtseb.datasets._monash import load_monash
from mtseb.datasets._tcpd import load_tcpd
from mtseb.datasets._tsbad import load_tsbad
from mtseb.datasets._tsml import load_tsml
from mtseb.datasets._tssb import load_tssb
from mtseb.errors import MetadataError

LOADERS: dict[str, Callable[[DatasetMeta, Path], DatasetData]] = {
    "tsml": load_tsml,
    "tsbad": load_tsbad,
    "tssb": load_tssb,
    "tcpd": load_tcpd,
    "has": load_has,
    "monash": load_monash,
    "gifteval": load_gifteval,
}


def load(meta: DatasetMeta, data_folder: Path) -> DatasetData:
    """Load a downloaded dataset with the loader of its source.

    Raises
    ------
    MetadataError
        If the metadata names a source that has no loader.
    """
    if meta.source not in LOADERS:
        raise MetadataError(
            f"{meta.name}: unknown source {meta.source!r}; use one of {sorted(LOADERS)}"
        )
    return LOADERS[meta.source](meta, data_folder)


__all__ = [
    "LOADERS",
    "AnomalySeries",
    "DatasetData",
    "LabelledData",
    "RetrievalSeries",
    "SegmentationSeries",
    "check_files",
    "download",
    "load",
]
