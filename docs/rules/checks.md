# Checks

Run these from the repository root before you report a task as done. Run every command through
uv, for example `uv run pytest`.

| When | Commands |
|---|---|
| every change | `ruff format`, `ruff check`, `pyright`, `pytest` (skips the `model` tests) |
| a change to a task type, a metric or the scoring | the parity tests against TCPDBench and TSB-AD in `tests/pipelines` pass unchanged |
| a model wrapper | also `python scripts/run.py --model <name> --test`, on the GPU machine, with the owner's OK |

Rules:

1. Never pipe `pytest` without `set -o pipefail`, so a failure is not hidden.
2. Never change or skip a failing test to make the checks pass.
3. End each task with a table: command | exit code | passed | failed.
