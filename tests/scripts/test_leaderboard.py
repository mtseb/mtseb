import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "leaderboard.py"
spec = importlib.util.spec_from_file_location("leaderboard", SCRIPT)
assert spec is not None
assert spec.loader is not None
leaderboard_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaderboard_script)


def test_seen_tasks_are_counted_but_left_out_of_the_means() -> None:
    results = pd.DataFrame(
        [
            {
                "model": "m",
                "revision": "r",
                "task": "AClassification",
                "type": "Classification",
                "main_score": 0.8,
                "leakage": "unseen",
            },
            {
                "model": "m",
                "revision": "r",
                "task": "BClassification",
                "type": "Classification",
                "main_score": 0.6,
                "leakage": "unseen",
            },
            {
                "model": "m",
                "revision": "r",
                "task": "CClassification",
                "type": "Classification",
                "main_score": 1.0,
                "leakage": "seen",
            },
        ]
    )
    table = leaderboard_script.leaderboard(results)
    row = table.loc[("m", "r")]
    assert row["Classification"] == pytest.approx(0.7)
    assert row["unseen_tasks"] == 2
    assert row["unknown_tasks"] == 0
    assert row["seen_tasks"] == 1


def test_unknown_tasks_count_in_the_means_and_are_shown() -> None:
    results = pd.DataFrame(
        [
            {
                "model": "m",
                "revision": "r",
                "task": f"{name}Classification",
                "type": "Classification",
                "main_score": score,
                "leakage": "unknown",
            }
            for name, score in (("A", 0.5), ("B", 0.7))
        ]
    )
    row = leaderboard_script.leaderboard(results).loc[("m", "r")]
    assert row["Classification"] == pytest.approx(0.6)
    assert row["unknown_tasks"] == 2
    assert row["seen_tasks"] == 0
