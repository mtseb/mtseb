# .agents: for coding agents

Everything an agent needs to work in this repository, and nothing that users of the package
need. Read in this order:

1. [rules/](rules/README.md): principles, coding, Python, checks, security. They decide how work
   is done here and rank above everything else.
2. [memory/](memory/): decisions the owner has made and how benchmark runs are done. One file
   per subject; each starts with front matter (`name`, `description`).
3. `notes/`: working notes and handoffs, newest first by file name
   (`YYYY-MM-DD-<subject>.md`). Read the latest handoff before you continue a run. This folder
   is not in git; it lives only on the machine that does the work.
4. [scripts/](scripts/): the benchmark queue and its helpers. Run them from anywhere; each one
   changes to the repository root. Logs and state go to `.tmp/runs/` (not in git).

| Path | In git | Holds |
|---|---|---|
| `rules/` | yes | how code is written and checked |
| `memory/` | yes | lasting decisions and run procedure |
| `notes/` | no | handoffs and session notes |
| `scripts/` | yes | `overnight.sh` (queue), `finish_model.sh`, `verify_results.py`, `check.sh`, `cpu_baselines.sh`, `short_series.py` |

The product documentation (axes, datasets, models, tasks) stays in [docs/](../docs/README.md).
A lasting decision goes into `memory/`; a note about one session goes into `notes/`.
