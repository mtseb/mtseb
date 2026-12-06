"""Shared builders for metadata records used across the tests."""

from pathlib import Path

import pytest

from mtseb._meta import (
    Channels,
    DatasetFile,
    DatasetMeta,
    Decision,
    Domain,
    LicenseUse,
    LongInput,
    ModelMeta,
    Pooling,
    Signal,
    TaskType,
)


def make_dataset_meta(**changes: object) -> DatasetMeta:
    values: dict[str, object] = {
        "name": "Toy",
        "description": "A synthetic test dataset.",
        "source": "tsml",
        "archive": "UCR",
        "types": (TaskType.CLASSIFICATION,),
        "domain": Domain.SYNTHETIC,
        "signal": Signal.SIMULATED,
        "channels": Channels.UNIVARIATE,
        "length": 64,
        "revision": "1",
        "files": (
            DatasetFile(
                url="https://example.org/Toy.zip", name="Toy.zip", checksum="md5:" + "0" * 32
            ),
        ),
        "license": "CC-BY-4.0",
        "license_use": LicenseUse.OPEN,
        "license_source": "test",
        "reference": "test",
        "mentions": 1,
        "downloads": None,
        "decision": Decision.IN,
        "reason": "test",
        "parameters": {},
    }
    values.update(changes)
    return DatasetMeta(**values)  # pyright: ignore[reportArgumentType]


def make_model_meta(**changes: object) -> ModelMeta:
    values: dict[str, object] = {
        "name": "raw",
        "family": "baseline",
        "wrapper": "raw",
        "hf_id": "",
        "revision": "v1",
        "release_date": "2026-12-06",
        "n_parameters": None,
        "embed_dim": 512,
        "context_length": 512,
        "is_univariate": True,
        "layer": "input",
        "pooling": Pooling.NONE,
        "long_input": LongInput.RESAMPLE,
        "venv": "mtseb",
        "license": "MIT",
        "open_weights": True,
        "reference": "test",
        "training_datasets": (),
        "is_training_disclosed": True,
        "training_note": "no training",
    }
    values.update(changes)
    return ModelMeta(**values)  # pyright: ignore[reportArgumentType]


@pytest.fixture
def repository() -> Path:
    return Path(__file__).resolve().parent.parent
