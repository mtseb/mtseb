"""Evaluate one model on MTSEB, inside the model's own virtual environment.

Usage:
    python scripts/run.py --model raw                       # all MTSEB(v1) tasks
    python scripts/run.py --model raw --tasks ECG200Classification
    python scripts/run.py --model chronos-bolt-small --test  # the model's contract tests

Each model names its venv in meta/models/<name>.toml. If this script runs in another
interpreter, it starts itself again with ``$MTSEB_VENVS/<venv>/bin/python``. Data, results
and cache live in data/, results/ and cache/ inside the repository; the environment variables
MTSEB_DATA, MTSEB_RESULTS and MTSEB_CACHE override them (see README).
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import mtseb
from mtseb._meta import META_FOLDER, read_model_meta
from mtseb.errors import EnvironmentMismatchError

REPOSITORY = Path(__file__).resolve().parent.parent


def folder_from_environment(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise EnvironmentMismatchError(f"set {name} to an absolute folder (see README)")
    return Path(value)


def folder_or_default(name: str, default: str) -> Path:
    """The folder named by environment variable ``name``, else ``<repository>/<default>``."""
    value = os.environ.get(name)
    return Path(value) if value else REPOSITORY / default


def model_python(venv: str) -> Path:
    return folder_from_environment("MTSEB_VENVS") / venv / "bin" / "python"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="a name from meta/models")
    parser.add_argument("--tasks", nargs="*", help="task names; default: every MTSEB(v1) task")
    parser.add_argument(
        "--overwrite", action="store_true", help="run tasks again even if results exist"
    )
    parser.add_argument(
        "--test", action="store_true", help="run the model's contract tests instead"
    )
    arguments = parser.parse_args()

    meta = read_model_meta(META_FOLDER / "models" / f"{arguments.model}.toml")
    python = model_python(meta.venv)
    if Path(sys.prefix).resolve() != python.parent.parent.resolve():
        return subprocess.run([str(python), __file__, *sys.argv[1:]], check=False).returncode

    if arguments.test:
        test_file = REPOSITORY / "tests" / "models" / "test_wrappers.py"
        command = [sys.executable, "-m", "pytest", str(test_file), "-m", "model", "-k", meta.name]
        return subprocess.run(command, cwd=REPOSITORY, check=False).returncode

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    tasks = (
        mtseb.get_tasks(names=arguments.tasks)
        if arguments.tasks
        else list(mtseb.get_benchmark("MTSEB(v1)").tasks)
    )
    mtseb.evaluate(
        mtseb.get_model(meta.name),
        tasks,
        data_folder=folder_or_default("MTSEB_DATA", "data"),
        results_folder=folder_or_default("MTSEB_RESULTS", "results"),
        cache_folder=folder_or_default("MTSEB_CACHE", "cache"),
        overwrite=arguments.overwrite,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
