# Agents: start here

This repository is MTSEB, a benchmark for time series embeddings. Read these before you change
anything:

1. [docs/rules/](docs/rules/README.md): principles, coding, Python, checks, security.
2. [docs/axes.md](docs/axes.md), [docs/datasets.md](docs/datasets.md),
   [docs/models.md](docs/models.md) and [docs/tasks/](docs/tasks/README.md): what is decided.

## Hard rules

- Dataset selection, axes and pipelines are decided by the owner. Never add, drop or change a
  dataset, a pipeline step or a score without the owner's approval; every in/out decision needs
  a written reason in its `meta/datasets/<name>.toml`.
- Never run models on real data, GPU jobs or long runs without the owner's OK.
- Never load a model with `trust_remote_code`, or install code cloned from GitHub, without the
  owner's approval.
- Never put data, embeddings, results or secrets into git.
- All repository files are in English.
