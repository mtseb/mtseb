"""Tasks and named benchmarks (lists of tasks), as mteb's ``get_tasks`` and ``get_benchmark``."""

from collections.abc import Iterable
from dataclasses import dataclass

from mtseb._meta import Decision, Domain, Task, TaskType, read_all_datasets
from mtseb.errors import MetadataError


@dataclass(frozen=True, slots=True)
class Benchmark:
    """A named, versioned list of tasks."""

    name: str
    description: str
    tasks: tuple[Task, ...]


def get_tasks(
    *,
    types: Iterable[TaskType] | None = None,
    domains: Iterable[Domain] | None = None,
    names: Iterable[str] | None = None,
) -> list[Task]:
    """Return the tasks of every dataset that is in the benchmark, optionally filtered.

    Parameters
    ----------
    types, domains : Iterable, optional
        Keep only tasks of these types or domains.
    names : Iterable[str], optional
        Keep only these task names (``ECG200Classification``).

    Raises
    ------
    MetadataError
        If a requested task name does not exist.
    """
    tasks = [
        Task(dataset=dataset, type=task_type)
        for dataset in read_all_datasets()
        if dataset.decision is Decision.IN
        for task_type in dataset.types
    ]
    if types is not None:
        wanted_types = set(types)
        tasks = [task for task in tasks if task.type in wanted_types]
    if domains is not None:
        wanted_domains = set(domains)
        tasks = [task for task in tasks if task.dataset.domain in wanted_domains]
    if names is not None:
        wanted_names = set(names)
        missing = wanted_names - {task.name for task in tasks}
        if missing:
            raise MetadataError(f"unknown task names: {sorted(missing)}")
        tasks = [task for task in tasks if task.name in wanted_names]
    return tasks


def get_benchmark(name: str) -> Benchmark:
    """Return a named benchmark. ``"MTSEB(v1)"`` is every task that is in.

    Raises
    ------
    MetadataError
        If the name is unknown.
    """
    if name != "MTSEB(v1)":
        raise MetadataError(f"unknown benchmark {name!r}; use 'MTSEB(v1)'")
    return Benchmark(
        name=name,
        description="All v1 tasks: Classification, Clustering, Regression, Anomaly, "
        "Segmentation and Retrieval on the datasets marked 'in' in meta/datasets.",
        tasks=tuple(get_tasks()),
    )
