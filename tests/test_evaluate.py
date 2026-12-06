"""End to end: a tsml-format dataset on disk, the Raw baseline, one result file."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from mtseb import Task, TaskType, evaluate
from mtseb.models import Raw
from tests.conftest import make_dataset_meta, make_model_meta
from tests.datasets.test_loaders import write_tsml


@pytest.fixture
def task(tmp_path: Path) -> Task:
    generator = np.random.default_rng(0)
    t = np.arange(64)
    x = np.stack(
        [
            np.sin(2 * np.pi * t / (8 if i % 2 else 32))[np.newaxis, :]
            + 0.05 * generator.standard_normal((1, 64))
            for i in range(6)
        ]
    ).round(4)
    labels = ["slow", "fast"] * 3
    files = write_tsml(tmp_path / "data" / "tsml", "Toy", x, labels)
    meta = make_dataset_meta(files=files, archive="UCR")
    return Task(dataset=meta, type=TaskType.CLASSIFICATION)


def test_evaluate_writes_one_complete_result(tmp_path: Path, task: Task) -> None:
    model = Raw(make_model_meta(training_datasets=("UCR",)))
    (result,) = evaluate(
        model, [task], data_folder=tmp_path / "data", results_folder=tmp_path / "results"
    )
    path = tmp_path / "results" / "raw" / "v1" / "ToyClassification.json"
    stored = json.loads(path.read_text())
    assert stored["main_score"] == result.main_score == pytest.approx(1.0)
    assert stored["scores"]["f1_macro"] == pytest.approx(1.0)
    assert stored["leakage"] == "seen"
    assert len(stored["code_commit"]) == 40
    assert stored["mtseb_version"] == "0.1.0"
    assert stored["dataset_revision"] == "1"
    assert (tmp_path / "results" / "raw" / "v1" / "model_meta.json").exists()


def test_existing_results_are_read_back_not_run_again(tmp_path: Path, task: Task) -> None:
    model = Raw(make_model_meta())
    data, results = tmp_path / "data", tmp_path / "results"
    (first,) = evaluate(model, [task], data_folder=data, results_folder=results)
    (second,) = evaluate(model, [task], data_folder=data, results_folder=results)
    assert second == first
    (third,) = evaluate(model, [task], data_folder=data, results_folder=results, overwrite=True)
    assert third.date >= first.date
    assert third.main_score == first.main_score


def test_cached_and_uncached_runs_give_the_same_scores(tmp_path: Path, task: Task) -> None:
    model = Raw(make_model_meta())
    (plain,) = evaluate(model, [task], data_folder=tmp_path / "data", results_folder=tmp_path / "a")
    (cached,) = evaluate(
        model,
        [task],
        data_folder=tmp_path / "data",
        results_folder=tmp_path / "b",
        cache_folder=tmp_path / "cache",
    )
    assert plain.scores == cached.scores


def test_a_failing_task_is_logged_and_the_others_still_run(
    tmp_path: Path, task: Task, caplog: pytest.LogCaptureFixture
) -> None:
    broken = Task(dataset=make_dataset_meta(name="Broken"), type=TaskType.CLASSIFICATION)
    model = Raw(make_model_meta())
    with caplog.at_level(logging.INFO, logger="mtseb._evaluate"):
        results = evaluate(
            model,
            [broken, task],
            data_folder=tmp_path / "data",
            results_folder=tmp_path / "results",
        )
    assert [result.task_name for result in results] == [task.name]
    folder = tmp_path / "results" / "raw" / "v1"
    assert (folder / f"{task.name}.json").exists()
    assert not (folder / f"{broken.name}.json").exists()
    failure = next(r for r in caplog.records if r.getMessage() == f"{broken.name}: failed")
    assert failure.exc_info is not None
    assert caplog.records[-1].getMessage() == f"1 tasks failed: {broken.name}"
