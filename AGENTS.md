# Agents: start here

This repository is MTSEB, a benchmark for time series embeddings. Read
[.agents/README.md](.agents/README.md) first: it holds the rules, the owner's decisions, the
run procedure, the latest handoff and the run scripts. The product docs are in
[docs/](docs/README.md).

## Hard rules

- Dataset selection, axes and pipelines are decided by the owner. Never add, drop or change a
  dataset, a pipeline step or a score without the owner's approval; every in/out decision needs a written reason in its
  `meta/datasets/<name>.toml`.
- Never run models on real data, GPU jobs or long runs without the owner's OK.
- Never load a model with `trust_remote_code`, or install code cloned from GitHub, without the
  owner's approval.
- Never put data, embeddings, results or secrets into git.
- All repository files are in English.
- Before a task is done: `uv run ruff format`, `uv run ruff check`, `uv run pyright`,
  `uv run pytest` (see [.agents/rules/checks.md](.agents/rules/checks.md)).
