"""Metadata of datasets, models and tasks.

Each dataset and each model is described by one TOML file in the ``meta/`` folder at the
repository root. This module defines the closed value sets (the four axes in
``docs/axes.md``), the records that hold one file, and the functions that read them.
"""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from mtseb.errors import MetadataError

META_FOLDER = Path(__file__).resolve().parent.parent / "meta"
CHECKSUM_LENGTHS = {"md5": 32, "sha256": 64}


class TaskType(StrEnum):
    """Axis 1, Type: what the embeddings are used for (mteb's ``type``)."""

    CLASSIFICATION = "Classification"
    CLUSTERING = "Clustering"
    REGRESSION = "Regression"
    ANOMALY = "Anomaly"
    SEGMENTATION = "Segmentation"
    RETRIEVAL = "Retrieval"


class Domain(StrEnum):
    """Axis 2, Domain: where the data comes from."""

    HEALTH = "Health"
    HUMAN_ACTIVITY = "Human activity"
    ENERGY = "Energy"
    INDUSTRY = "Industry"
    ENVIRONMENT = "Environment"
    TRANSPORT = "Transport"
    WEB_IT = "Web/IT"
    FINANCE = "Finance"
    ASTRONOMY = "Astronomy"
    FOOD_CHEMISTRY = "Food/Chemistry"
    IMAGE_DERIVED = "Image-derived"
    SYNTHETIC = "Synthetic"


class Signal(StrEnum):
    """Axis 3, Signal: what is measured (replaces mteb's language)."""

    ECG = "ECG"
    EEG = "EEG"
    MOTION = "Motion/IMU"
    AUDIO = "Audio"
    ELECTRICAL_POWER = "Electrical power"
    SPECTRUM = "Spectrum"
    SHAPE_OUTLINE = "Shape outline"
    PRICE_VOLUME = "Price/Volume"
    COUNT_TRAFFIC = "Count/Traffic"
    PHYSICAL_SENSOR = "Physical sensor"
    SIMULATED = "Simulated"


class Channels(StrEnum):
    """Axis 4, Shape: the number of channels."""

    UNIVARIATE = "univariate"
    MULTIVARIATE = "multivariate"


class LengthBin(StrEnum):
    """Axis 4, Shape: the length of a series (short < 128 <= medium <= 1024 < long)."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class LicenseUse(StrEnum):
    """What a dataset licence allows: any use, or research only (non-commercial)."""

    OPEN = "open"
    RESEARCH_ONLY = "research-only"


class Pooling(StrEnum):
    """How a model's token outputs become one vector."""

    MEAN = "mean"
    NONE = "none"


class LongInput(StrEnum):
    """What a model does with a series longer than its context."""

    KEEP_LAST = "keep-last"
    RESAMPLE = "resample"


class Leakage(StrEnum):
    """Whether a model saw the dataset of an evaluation in pretraining."""

    SEEN = "seen"
    UNSEEN = "unseen"
    UNKNOWN = "unknown"


class Decision(StrEnum):
    """Whether a dataset is in the benchmark."""

    IN = "in"
    OUT = "out"


def to_length_bin(length: int) -> LengthBin:
    """Return the length bin of a series length.

    Examples
    --------
    >>> to_length_bin(96)
    <LengthBin.SHORT: 'short'>
    >>> to_length_bin(1024)
    <LengthBin.MEDIUM: 'medium'>
    """
    if length < 128:
        return LengthBin.SHORT
    if length <= 1024:
        return LengthBin.MEDIUM
    return LengthBin.LONG


@dataclass(frozen=True, slots=True)
class DatasetFile:
    """One file to download: its URL, the name it is saved under, and its checksum.

    ``checksum`` is ``"md5:<hex>"`` (as Zenodo gives it) or ``"sha256:<hex>"`` (as Hugging Face
    gives it).
    """

    url: str
    name: str
    checksum: str


@dataclass(frozen=True, slots=True)
class DatasetMeta:
    """The content of one ``meta/datasets/<name>.toml`` file.

    ``source`` names the loader; ``archive`` names the collection the dataset belongs to
    (for example ``"UCR"``), which model metadata can list as pretraining data.

    ``parameters`` holds the dataset values that change a score (for example the
    segmentation margin); a pipeline reads only the keys it documents.
    """

    name: str
    description: str
    source: str
    archive: str
    types: tuple[TaskType, ...]
    domain: Domain
    signal: Signal
    channels: Channels
    length: int
    revision: str
    files: tuple[DatasetFile, ...]
    license: str
    license_use: LicenseUse
    license_source: str
    reference: str
    mentions: int
    downloads: int | None
    decision: Decision
    reason: str
    parameters: Mapping[str, int | float | str]

    @property
    def length_bin(self) -> LengthBin:
        """The length bin of the dataset's series."""
        return to_length_bin(self.length)


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """The content of one ``meta/models/<name>.toml`` file (like mteb's ``ModelMeta``).

    ``training_datasets`` lists the datasets the model saw in pretraining, by MTSEB dataset
    name or by collection name (for example ``"UCR"``); it decides which evaluations count
    as zero-shot. ``is_training_disclosed`` is false when the model's authors do not say what
    it was trained on; its evaluations are then ``unknown`` unless a listed dataset matches.
    """

    name: str
    family: str
    wrapper: str
    hf_id: str
    revision: str
    release_date: str
    n_parameters: int | None
    embed_dim: int
    context_length: int
    is_univariate: bool
    layer: str
    pooling: Pooling
    long_input: LongInput
    venv: str
    license: str
    open_weights: bool
    reference: str
    training_datasets: tuple[str, ...]
    is_training_disclosed: bool
    training_note: str


@dataclass(frozen=True, slots=True)
class Task:
    """One task: a dataset evaluated with the pipeline of one type."""

    dataset: DatasetMeta
    type: TaskType

    @property
    def name(self) -> str:
        """The task name, as in mteb: dataset name, then type (``ECG200Classification``)."""
        return f"{self.dataset.name}{self.type.value}"

    def leakage(self, model: ModelMeta) -> Leakage:
        """Whether the model saw this dataset, or its whole archive, in pretraining.

        A listed dataset or archive makes it ``seen``. Otherwise it is ``unseen`` when the
        model's training data is disclosed, and ``unknown`` when it is not.
        """
        seen = set(model.training_datasets)
        if self.dataset.name in seen or self.dataset.archive in seen:
            return Leakage.SEEN
        return Leakage.UNSEEN if model.is_training_disclosed else Leakage.UNKNOWN


def _field(table: Mapping[str, object], key: str, path: Path) -> object:
    if key not in table:
        raise MetadataError(f"{path.name}: missing field {key!r}")
    return table[key]


def _wrong_type(path: Path, key: str, expected: str, value: object) -> MetadataError:
    return MetadataError(
        f"{path.name}: field {key!r} must be {expected}, got {type(value).__name__}"
    )


def _text(table: Mapping[str, object], key: str, path: Path) -> str:
    value = _field(table, key, path)
    if not isinstance(value, str):
        raise _wrong_type(path, key, "a string", value)
    return value


def _whole(table: Mapping[str, object], key: str, path: Path) -> int:
    value = _field(table, key, path)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _wrong_type(path, key, "an integer", value)
    return value


def _flag(table: Mapping[str, object], key: str, path: Path) -> bool:
    value = _field(table, key, path)
    if not isinstance(value, bool):
        raise _wrong_type(path, key, "true or false", value)
    return value


def _items(table: Mapping[str, object], key: str, path: Path) -> list[object]:
    value = _field(table, key, path)
    if not isinstance(value, list):
        raise _wrong_type(path, key, "a list", value)
    return list(value)


def _optional_whole(table: Mapping[str, object], key: str, path: Path) -> int | None:
    if key not in table:
        return None
    return _whole(table, key, path)


def _file_entry(entry: object, path: Path) -> DatasetFile:
    if not isinstance(entry, dict):
        raise _wrong_type(path, "files", "a list of tables", entry)
    checksum = _text(entry, "checksum", path)
    algorithm, _, digest = checksum.partition(":")
    if CHECKSUM_LENGTHS.get(algorithm) != len(digest):
        raise MetadataError(
            f"{path.name}: checksum {checksum!r} must be 'md5:<32 hex>' or 'sha256:<64 hex>'"
        )
    return DatasetFile(
        url=_text(entry, "url", path), name=_text(entry, "name", path), checksum=checksum
    )


def _parameters(table: Mapping[str, object], path: Path) -> dict[str, int | float | str]:
    raw = table.get("parameters", {})
    if not isinstance(raw, dict):
        raise _wrong_type(path, "parameters", "a table", raw)
    parameters: dict[str, int | float | str] = {}
    for key, value in raw.items():
        if not isinstance(value, int | float | str) or isinstance(value, bool):
            raise _wrong_type(path, f"parameters.{key}", "a number or string", value)
        parameters[str(key)] = value
    return parameters


def _to_enum[E: StrEnum](enum: type[E], value: object, path: Path) -> E:
    allowed = [member.value for member in enum]
    if value not in allowed:
        raise MetadataError(
            f"{path.name}: {value!r} is not a valid {enum.__name__}; use one of {allowed}"
        )
    return enum(value)


def read_dataset_meta(path: Path) -> DatasetMeta:
    """Read one dataset metadata file.

    Parameters
    ----------
    path : Path
        A ``meta/datasets/<name>.toml`` file.

    Returns
    -------
    DatasetMeta
        The parsed metadata.

    Raises
    ------
    MetadataError
        If a field is missing, has the wrong type, or has a value outside its closed set.
    """
    with path.open("rb") as file:
        table = tomllib.load(file)
    meta = DatasetMeta(
        name=_text(table, "name", path),
        description=_text(table, "description", path),
        source=_text(table, "source", path),
        archive=_text(table, "archive", path),
        types=tuple(_to_enum(TaskType, value, path) for value in _items(table, "types", path)),
        domain=_to_enum(Domain, _text(table, "domain", path), path),
        signal=_to_enum(Signal, _text(table, "signal", path), path),
        channels=_to_enum(Channels, _text(table, "channels", path), path),
        length=_whole(table, "length", path),
        revision=_text(table, "revision", path),
        files=tuple(_file_entry(entry, path) for entry in _items(table, "files", path)),
        license=_text(table, "license", path),
        license_use=_to_enum(LicenseUse, _text(table, "license_use", path), path),
        license_source=_text(table, "license_source", path),
        reference=_text(table, "reference", path),
        mentions=_whole(table, "mentions", path),
        downloads=_optional_whole(table, "downloads", path),
        decision=_to_enum(Decision, _text(table, "decision", path), path),
        reason=_text(table, "reason", path),
        parameters=_parameters(table, path),
    )
    if meta.name != path.stem:
        raise MetadataError(f"{path.name}: name {meta.name!r} must equal the file name")
    return meta


def read_model_meta(path: Path) -> ModelMeta:
    """Read one model metadata file.

    Parameters
    ----------
    path : Path
        A ``meta/models/<name>.toml`` file.

    Returns
    -------
    ModelMeta
        The parsed metadata.

    Raises
    ------
    MetadataError
        If a field is missing or has the wrong type.
    """
    with path.open("rb") as file:
        table = tomllib.load(file)
    meta = ModelMeta(
        name=_text(table, "name", path),
        family=_text(table, "family", path),
        wrapper=_text(table, "wrapper", path),
        hf_id=_text(table, "hf_id", path),
        revision=_text(table, "revision", path),
        release_date=_text(table, "release_date", path),
        n_parameters=_optional_whole(table, "n_parameters", path),
        embed_dim=_whole(table, "embed_dim", path),
        context_length=_whole(table, "context_length", path),
        is_univariate=_flag(table, "is_univariate", path),
        layer=_text(table, "layer", path),
        pooling=_to_enum(Pooling, _text(table, "pooling", path), path),
        long_input=_to_enum(LongInput, _text(table, "long_input", path), path),
        venv=_text(table, "venv", path),
        license=_text(table, "license", path),
        open_weights=_flag(table, "open_weights", path),
        reference=_text(table, "reference", path),
        training_datasets=tuple(str(name) for name in _items(table, "training_datasets", path)),
        is_training_disclosed=_flag(table, "is_training_disclosed", path),
        training_note=_text(table, "training_note", path),
    )
    if meta.name != path.stem:
        raise MetadataError(f"{path.name}: name {meta.name!r} must equal the file name")
    return meta


def read_all_datasets(folder: Path = META_FOLDER / "datasets") -> list[DatasetMeta]:
    """Read every dataset metadata file in a folder, sorted by name."""
    return [read_dataset_meta(path) for path in sorted(folder.glob("*.toml"))]


def read_all_models(folder: Path = META_FOLDER / "models") -> list[ModelMeta]:
    """Read every model metadata file in a folder, sorted by name."""
    return [read_model_meta(path) for path in sorted(folder.glob("*.toml"))]
