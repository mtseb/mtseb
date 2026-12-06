"""The data records that loaders return, and the shared download step.

Series are numpy arrays of shape ``(channels, length)``; a set of equal-length series is one
array of shape ``(n, channels, length)``, as in aeon.
"""

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mtseb._meta import DatasetFile, DatasetMeta
from mtseb.errors import ChecksumError, DataNotFoundError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LabelledData:
    """Equal-length series with one label each, in the official train/test split.

    Used by Classification, Clustering and Regression. ``x_*`` has shape
    ``(n, channels, length)``; ``y_*`` holds class labels or regression targets.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


@dataclass(frozen=True, slots=True)
class AnomalySeries:
    """One long series with point labels (1 = anomaly) and an anomaly-free train prefix."""

    name: str
    values: np.ndarray
    labels: np.ndarray
    train_end: int


@dataclass(frozen=True, slots=True)
class SegmentationSeries:
    """One long series with the change points of one or more annotators.

    ``window`` is the window length the dataset gives (TSSB), or ``None`` when the pipeline
    estimates it from the series.
    """

    name: str
    values: np.ndarray
    annotations: tuple[tuple[int, ...], ...]
    window: int | None


@dataclass(frozen=True, slots=True)
class RetrievalSeries:
    """A collection of long unlabelled series, possibly of different lengths."""

    names: tuple[str, ...]
    values: tuple[np.ndarray, ...]


type DatasetData = LabelledData | list[AnomalySeries] | list[SegmentationSeries] | RetrievalSeries


def dataset_folder(meta: DatasetMeta, data_folder: Path) -> Path:
    """Return the folder that holds the downloaded files of a dataset.

    The folder is shared by all datasets of one source, so a file that several datasets use
    (for example the TSB-AD archive) is downloaded once.
    """
    return data_folder / meta.source


def file_checksum(path: Path, algorithm: str = "md5") -> str:
    """Return the checksum of a file as ``"<algorithm>:<hex>"``, reading it in blocks."""
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return f"{algorithm}:{digest.hexdigest()}"


def matches(path: Path, entry: DatasetFile) -> bool:
    """Whether a file has the checksum its metadata gives."""
    return file_checksum(path, entry.checksum.partition(":")[0]) == entry.checksum


def download(meta: DatasetMeta, data_folder: Path) -> Path:
    """Download the files of a dataset and check each one against its checksum.

    A file that is already present with the right checksum is not downloaded again.

    Parameters
    ----------
    meta : DatasetMeta
        The dataset metadata; its ``files`` list says what to fetch.
    data_folder : Path
        The root data folder (``MTSEB_DATA``).

    Returns
    -------
    Path
        The folder that holds the files.

    Raises
    ------
    ChecksumError
        If a downloaded file does not match its checksum. The bad file is deleted.
    """
    folder = dataset_folder(meta, data_folder)
    folder.mkdir(parents=True, exist_ok=True)
    for entry in meta.files:
        path = folder / entry.name
        if path.exists() and matches(path, entry):
            continue
        if not entry.url.startswith("https://"):
            raise DataNotFoundError(
                f"{meta.name}: {entry.name} cannot be downloaded; build it as {entry.url!r} says"
            )
        logger.info("downloading %s", entry.url)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(entry.url, timeout=60) as response, part.open("wb") as file:
            shutil.copyfileobj(response, file)
        if not matches(part, entry):
            part.unlink()
            raise ChecksumError(
                f"{meta.name}: {entry.name} does not have the checksum {entry.checksum} "
                "from the metadata"
            )
        part.replace(path)
    return folder


def check_files(meta: DatasetMeta, data_folder: Path) -> Path:
    """Check that every file of a dataset is present with the right checksum.

    Raises
    ------
    DataNotFoundError
        If a file is missing.
    ChecksumError
        If a file has a different checksum than its metadata.
    """
    folder = dataset_folder(meta, data_folder)
    for entry in meta.files:
        path = folder / entry.name
        if not path.exists():
            raise DataNotFoundError(
                f"{meta.name}: {path} is missing; run scripts/download.py {meta.name} first"
            )
        if not matches(path, entry):
            raise ChecksumError(f"{meta.name}: {path} does not have the checksum {entry.checksum}")
    return folder


def extract_zip(path: Path) -> Path:
    """Extract a zip archive next to itself, once, and return the extracted folder.

    ``zipfile`` drops absolute paths and ``..`` parts, so an archive cannot write outside
    the folder.
    """
    target = path.with_suffix("")
    done = target / ".extracted"
    if done.exists():
        return target
    with zipfile.ZipFile(path) as archive:
        archive.extractall(target)
    done.touch()
    return target


def find_one(folder: Path, pattern: str) -> Path:
    """Return the single file under ``folder`` that matches ``pattern``.

    Raises
    ------
    DataNotFoundError
        If no file or more than one file matches.
    """
    matches = sorted(folder.rglob(pattern))
    if len(matches) != 1:
        raise DataNotFoundError(
            f"expected one file {pattern!r} under {folder}, found {len(matches)}"
        )
    return matches[0]
