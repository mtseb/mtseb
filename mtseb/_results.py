"""The result of one evaluation (model x task) and where it is stored.

Like mteb, results live in a separate repository, one JSON file per task:
``<results>/<model>/<revision>/<task>.json``, with ``model_meta.json`` beside them.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from mtseb._files import write_durably
from mtseb._meta import ModelMeta, Task


@dataclass(frozen=True, slots=True)
class TaskResult:
    """All scores of one model on one task, with everything needed to reproduce them.

    ``scores`` holds every score the pipeline computes (``docs/tasks/``); ``main_score`` is
    the default one. ``leakage`` is ``seen`` when the model saw the dataset or its
    archive in pretraining (not zero-shot), ``unseen``, or ``unknown`` when the model's
    training data is not disclosed.
    """

    task_name: str
    task_type: str
    dataset_name: str
    dataset_revision: str
    model_name: str
    model_revision: str
    mtseb_version: str
    code_commit: str
    is_code_modified: bool
    main_score: float
    scores: dict[str, object]
    leakage: str
    evaluation_time: float
    hardware: dict[str, str]
    date: str


def result_path(folder: Path, model: ModelMeta, task: Task) -> Path:
    """Return the JSON path of one evaluation."""
    return folder / model.name / model.revision / f"{task.name}.json"


def write_result(result: TaskResult, path: Path) -> None:
    """Write a result as indented JSON, replacing the file in one durable step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(result), indent=2) + "\n"
    write_durably(path, lambda file: file.write(text.encode()))


def read_result(path: Path) -> TaskResult:
    """Read a result JSON file."""
    return TaskResult(**json.loads(path.read_text()))


def write_model_meta(model: ModelMeta, folder: Path) -> None:
    """Write ``model_meta.json`` next to the results of a model revision."""
    path = folder / model.name / model.revision / "model_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(model), indent=2) + "\n")
