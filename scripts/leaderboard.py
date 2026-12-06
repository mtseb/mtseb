"""Build the leaderboard table from a results folder.

Usage:
    python scripts/leaderboard.py RESULTS_FOLDER OUTPUT.csv

One row per (model, revision): the mean main score per task type over the tasks it ran, and
the number of tasks by leakage. Evaluations on data the model saw in pretraining are counted
(``seen_tasks``) and left out of the means. Evaluations of models whose training data is not
disclosed are in the means and counted as ``unknown_tasks``, so a reader can see them.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from mtseb import read_result


def collect(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*/*/*.json")):
        if path.name == "model_meta.json":
            continue
        result = read_result(path)
        rows.append(
            {
                "model": result.model_name,
                "revision": result.model_revision,
                "task": result.task_name,
                "type": result.task_type,
                "main_score": result.main_score,
                "leakage": result.leakage,
            }
        )
    return pd.DataFrame(rows)


def leaderboard(results: pd.DataFrame) -> pd.DataFrame:
    kept = results[results["leakage"] != "seen"]
    means = kept.pivot_table(
        index=["model", "revision"], columns="type", values="main_score", aggfunc="mean"
    )
    counts = pd.crosstab([results["model"], results["revision"]], results["leakage"])
    counts = counts.reindex(columns=["unseen", "unknown", "seen"], fill_value=0)
    counts = counts.add_suffix("_tasks")
    return means.join(counts).sort_index()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    leaderboard(collect(arguments.results)).to_csv(arguments.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
