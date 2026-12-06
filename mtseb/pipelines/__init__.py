"""One pipeline per task type: from a model's vectors to the scores of one task."""

from typing import TypeGuard

from mtseb._meta import Task, TaskType
from mtseb.datasets import (
    AnomalySeries,
    DatasetData,
    LabelledData,
    RetrievalSeries,
    SegmentationSeries,
)
from mtseb.errors import MetadataError
from mtseb.pipelines._anomaly import run_anomaly
from mtseb.pipelines._classification import run_classification
from mtseb.pipelines._clustering import run_clustering
from mtseb.pipelines._embed import Embed
from mtseb.pipelines._regression import run_regression
from mtseb.pipelines._retrieval import run_retrieval
from mtseb.pipelines._segmentation import run_segmentation

MAIN_SCORES: dict[TaskType, str] = {
    TaskType.CLASSIFICATION: "accuracy",
    TaskType.CLUSTERING: "v_measure",
    TaskType.REGRESSION: "r2",
    TaskType.ANOMALY: "vus_pr",
    TaskType.SEGMENTATION: "covering",
    TaskType.RETRIEVAL: "ndcg_at_10",
}


LABELLED_PIPELINES = {
    TaskType.CLASSIFICATION: run_classification,
    TaskType.CLUSTERING: run_clustering,
    TaskType.REGRESSION: run_regression,
}


def _is_anomaly_data(data: DatasetData) -> TypeGuard[list[AnomalySeries]]:
    return isinstance(data, list) and all(isinstance(item, AnomalySeries) for item in data)


def _is_segmentation_data(data: DatasetData) -> TypeGuard[list[SegmentationSeries]]:
    return isinstance(data, list) and all(isinstance(item, SegmentationSeries) for item in data)


def run_pipeline(task: Task, data: DatasetData, embed: Embed) -> dict[str, object]:
    """Run the pipeline of the task's type and return all its scores.

    Raises
    ------
    MetadataError
        If the loaded data does not fit the task type (a wrong ``types`` entry in the
        dataset metadata).
    """
    if task.type in LABELLED_PIPELINES and isinstance(data, LabelledData):
        return LABELLED_PIPELINES[task.type](data, embed)
    if task.type is TaskType.ANOMALY and _is_anomaly_data(data):
        return run_anomaly(data, embed)
    if task.type is TaskType.SEGMENTATION and _is_segmentation_data(data):
        return run_segmentation(data, embed, dict(task.dataset.parameters))
    if task.type is TaskType.RETRIEVAL and isinstance(data, RetrievalSeries):
        return run_retrieval(data, embed)
    raise MetadataError(
        f"{task.name}: the {task.dataset.source} loader returned {type(data).__name__}, "
        f"which the {task.type} pipeline cannot use"
    )


__all__ = ["MAIN_SCORES", "Embed", "run_pipeline"]
