from pathlib import Path

import pytest

from mtseb._meta import (
    META_FOLDER,
    Decision,
    Leakage,
    Task,
    TaskType,
    read_all_datasets,
    read_all_models,
    read_dataset_meta,
    read_model_meta,
    to_length_bin,
)
from mtseb.errors import MetadataError
from tests.conftest import make_dataset_meta, make_model_meta

DATASET_TOML = """
name = "Toy"
description = "A toy dataset."
source = "tsml"
archive = "UCR"
types = ["Classification", "Clustering"]
domain = "Health"
signal = "ECG"
channels = "univariate"
length = 96
revision = "1"
license = "CC-BY-4.0"
license_use = "open"
license_source = "https://zenodo.org/records/1"
reference = "doi:10/x"
mentions = 5
downloads = 10
decision = "in"
reason = "passes all checks"

[[files]]
url = "https://zenodo.org/records/1/files/Toy.zip"
name = "Toy.zip"
checksum = "md5:0123456789abcdef0123456789abcdef"

[parameters]
margin_fraction = 0.01
"""


def write(folder: Path, name: str, text: str) -> Path:
    path = folder / f"{name}.toml"
    path.write_text(text)
    return path


def test_read_dataset_meta_reads_every_field(tmp_path: Path) -> None:
    meta = read_dataset_meta(write(tmp_path, "Toy", DATASET_TOML))
    assert meta.types == (TaskType.CLASSIFICATION, TaskType.CLUSTERING)
    assert meta.files[0].checksum == "md5:0123456789abcdef0123456789abcdef"
    assert meta.parameters == {"margin_fraction": 0.01}
    assert meta.downloads == 10
    assert meta.length_bin.value == "short"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('domain = "Health"', 'domain = "Medicine"', "not a valid Domain"),
        ("length = 96", 'length = "96"', "must be an integer"),
        ('reason = "passes all checks"\n', "", "missing field 'reason'"),
        ('types = ["Classification", "Clustering"]', 'types = ["Forecasting"]', "TaskType"),
        ("margin_fraction = 0.01", "margin_fraction = true", "a number or string"),
        ('checksum = "md5:0123', 'checksum = "sha1:0123', "checksum"),
        ("0123456789abcdef0123456789abcdef", "0123", "checksum"),
    ],
)
def test_read_dataset_meta_rejects_bad_fields(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(MetadataError, match=message):
        read_dataset_meta(write(tmp_path, "Toy", DATASET_TOML.replace(old, new)))


def test_read_dataset_meta_name_must_match_file(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="must equal the file name"):
        read_dataset_meta(write(tmp_path, "Other", DATASET_TOML))


@pytest.mark.parametrize(
    ("length", "expected"),
    [(1, "short"), (127, "short"), (128, "medium"), (1024, "medium"), (1025, "long")],
)
def test_length_bins_have_fixed_borders(length: int, expected: str) -> None:
    assert to_length_bin(length).value == expected


def test_task_name_and_leakage() -> None:
    task = Task(
        dataset=make_dataset_meta(name="ECG200", archive="UCR"), type=TaskType.CLASSIFICATION
    )
    assert task.name == "ECG200Classification"
    assert task.leakage(make_model_meta(training_datasets=("UCR",))) is Leakage.SEEN
    assert task.leakage(make_model_meta(training_datasets=("ECG200",))) is Leakage.SEEN
    other = ("UEA", "ECG5000")
    assert task.leakage(make_model_meta(training_datasets=other)) is Leakage.UNSEEN
    hidden = make_model_meta(training_datasets=other, is_training_disclosed=False)
    assert task.leakage(hidden) is Leakage.UNKNOWN
    partly = make_model_meta(training_datasets=("UCR",), is_training_disclosed=False)
    assert task.leakage(partly) is Leakage.SEEN


def test_every_dataset_file_in_meta_is_valid() -> None:
    datasets = read_all_datasets()
    names = [meta.name for meta in datasets]
    assert len(names) == len(set(names))
    for meta in datasets:
        assert meta.reason.strip(), f"{meta.name}: every in/out decision needs a reason"
        if meta.decision is Decision.IN:
            assert meta.files, f"{meta.name}: a dataset that is in needs its files"


def test_every_model_file_in_meta_is_valid() -> None:
    models = read_all_models()
    assert len({meta.name for meta in models}) == len(models)
    for meta in models:
        assert meta.embed_dim > 0, meta.name
        assert meta.training_note.strip(), f"{meta.name}: training data must be described"


def test_meta_folder_is_at_repository_root(repository: Path) -> None:
    assert repository / "meta" == META_FOLDER


def test_read_model_meta_rejects_bool_as_integer(tmp_path: Path) -> None:
    text = "\n".join(
        [
            'name = "m"',
            'family = "f"',
            'wrapper = "raw"',
            'hf_id = ""',
            'revision = "r"',
            'release_date = "2026"',
            "embed_dim = true",
            "context_length = 512",
            "is_univariate = true",
            'layer = "x"',
            'pooling = "mean"',
            'long_input = "keep-last"',
            'venv = "v"',
            'license = "MIT"',
            "open_weights = true",
            'reference = "x"',
            "training_datasets = []",
            "is_training_disclosed = true",
            'training_note = "x"',
        ]
    )
    with pytest.raises(MetadataError, match="embed_dim"):
        read_model_meta(write(tmp_path, "m", text))


def test_every_model_file_names_a_known_wrapper_and_full_revision() -> None:
    from mtseb.models import WRAPPERS

    for meta in read_all_models():
        assert meta.wrapper in WRAPPERS, meta.name
        if meta.hf_id:
            assert len(meta.revision) == 40, f"{meta.name}: pin the full commit hash"
            assert meta.venv.startswith("tsfm-embed"), meta.name


# Collections a model can have seen that are not MTSEB datasets or archives yet.
OUTSIDE_COLLECTIONS = {"Monash", "GIFT-Eval"}


def test_every_listed_training_dataset_exists() -> None:
    datasets = read_all_datasets()
    known = {meta.name for meta in datasets} | {meta.archive for meta in datasets}
    for meta in read_all_models():
        unknown = set(meta.training_datasets) - known - OUTSIDE_COLLECTIONS
        assert not unknown, f"{meta.name}: unknown training datasets {sorted(unknown)}"
