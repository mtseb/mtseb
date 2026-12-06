"""``evaluate``: run a model on tasks and store one result file per task."""

import importlib.metadata
import logging
import platform
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from mtseb._cache import EmbeddingCache
from mtseb._meta import Task
from mtseb._results import TaskResult, read_result, result_path, write_model_meta, write_result
from mtseb.datasets import load
from mtseb.errors import EnvironmentMismatchError
from mtseb.models import Encoder
from mtseb.pipelines import MAIN_SCORES, run_pipeline

logger = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parent.parent


def code_version() -> tuple[str, bool]:
    """Return the git commit of the MTSEB code and whether the working tree has changes.

    Raises
    ------
    EnvironmentMismatchError
        If MTSEB does not run from a git checkout, so the code version cannot be recorded.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        raise EnvironmentMismatchError(
            f"MTSEB must run from a git checkout so each result records its code version: {error}"
        ) from error
    return commit, bool(status.strip())


def evaluate_task(
    model: Encoder, task: Task, *, data_folder: Path, cache_folder: Path | None
) -> TaskResult:
    """Evaluate one model on one task and return the result (nothing is written)."""
    commit, is_modified = code_version()
    started = time.perf_counter()
    data = load(task.dataset, data_folder)
    cache = EmbeddingCache(model, cache_folder, task.dataset.name)
    scores = run_pipeline(task, data, cache.embed)
    main_score = scores[MAIN_SCORES[task.type]]
    if not isinstance(main_score, float):
        raise TypeError(f"{task.name}: main score must be a float, got {type(main_score).__name__}")
    return TaskResult(
        task_name=task.name,
        task_type=task.type.value,
        dataset_name=task.dataset.name,
        dataset_revision=task.dataset.revision,
        model_name=model.meta.name,
        model_revision=model.meta.revision,
        mtseb_version=importlib.metadata.version("mtseb"),
        code_commit=commit,
        is_code_modified=is_modified,
        main_score=main_score,
        scores=scores,
        leakage=task.leakage(model.meta).value,
        evaluation_time=time.perf_counter() - started,
        hardware={
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": model.device,
        },
        date=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def evaluate(
    model: Encoder,
    tasks: Sequence[Task],
    *,
    data_folder: Path,
    results_folder: Path,
    cache_folder: Path | None = None,
    overwrite: bool = False,
) -> list[TaskResult]:
    """Evaluate a model on tasks; write one JSON file per task, as mteb does.

    A task whose result file already exists is read back and not run again, unless
    ``overwrite`` is set. A task that raises is logged with its traceback and skipped
    (no result file is written); the other tasks still run.

    Parameters
    ----------
    model : Encoder
        The model to evaluate (``mtseb.get_model``).
    tasks : Sequence[Task]
        The tasks (``mtseb.get_tasks`` or ``mtseb.get_benchmark(...).tasks``).
    data_folder : Path
        Where the datasets were downloaded (``MTSEB_DATA``).
    results_folder : Path
        The results repository (``MTSEB_RESULTS``).
    cache_folder : Path, optional
        Where embeddings are cached (``MTSEB_CACHE``); ``None`` turns caching off.
    overwrite : bool
        Run tasks again even if their result exists.

    Returns
    -------
    list[TaskResult]
        One result per task that did not fail, in the order of ``tasks``.
    """
    write_model_meta(model.meta, results_folder)
    results = []
    failed: list[str] = []
    for task in tasks:
        path = result_path(results_folder, model.meta, task)
        if path.exists() and not overwrite:
            logger.info("%s: result exists, skipped", task.name)
            results.append(read_result(path))
            continue
        logger.info("%s: running", task.name)
        try:
            result = evaluate_task(model, task, data_folder=data_folder, cache_folder=cache_folder)
        except Exception:
            logger.exception("%s: failed", task.name)
            failed.append(task.name)
            continue
        write_result(result, path)
        results.append(result)
    if failed:
        logger.error("%d tasks failed: %s", len(failed), ", ".join(failed))
    return results
