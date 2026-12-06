"""MTSEB: the Massive Time Series Embedding Benchmark.

Examples
--------
>>> import mtseb
>>> tasks = mtseb.get_tasks(types=[mtseb.TaskType.CLASSIFICATION])  # doctest: +SKIP
>>> model = mtseb.get_model("raw")  # doctest: +SKIP
>>> results = mtseb.evaluate(model, tasks, data_folder=..., results_folder=...)  # doctest: +SKIP
"""

from mtseb._benchmarks import Benchmark, get_benchmark, get_tasks
from mtseb._evaluate import evaluate, evaluate_task
from mtseb._meta import (
    Channels,
    DatasetMeta,
    Decision,
    Domain,
    Leakage,
    LengthBin,
    LicenseUse,
    ModelMeta,
    Signal,
    Task,
    TaskType,
    read_all_datasets,
    read_all_models,
    read_dataset_meta,
    read_model_meta,
)
from mtseb._results import TaskResult, read_result
from mtseb.models import Encoder, get_model

__all__ = [
    "Benchmark",
    "Channels",
    "DatasetMeta",
    "Decision",
    "Domain",
    "Encoder",
    "Leakage",
    "LengthBin",
    "LicenseUse",
    "ModelMeta",
    "Signal",
    "Task",
    "TaskResult",
    "TaskType",
    "evaluate",
    "evaluate_task",
    "get_benchmark",
    "get_model",
    "get_tasks",
    "read_all_datasets",
    "read_all_models",
    "read_dataset_meta",
    "read_model_meta",
    "read_result",
]
