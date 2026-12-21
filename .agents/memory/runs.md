---
name: runs
description: How benchmark runs are done on the GPU machine - queue order, verification, cache deletion, disk guard, venvs and process handling.
---

# Benchmark runs

## Order and resuming

- One GPU model at a time. The CPU baselines (catch22, MiniRocket) may run in parallel with
  `CUDA_VISIBLE_DEVICES=""`.
- For each model, run the contract tests first (`scripts/run.py --model <m> --test`); if they
  fail, skip the model and report it.
- Run without `--overwrite`, so a stopped run resumes from the tasks already done.
- The queue is `.agents/scripts/overnight.sh`; its order is `.tmp/runs/order.txt` (smallest
  checkpoints first). Models listed as `verified` in `.tmp/runs/verified.tsv` are skipped.
- The latest handoff in `.agents/notes/` says where the queue stopped and how to resume.

## After each model

1. Verify (`.agents/scripts/verify_results.py <m>`): 159 valid result JSONs, the right model
   and task names, finite main scores, one revision folder, and no failed tasks in the last run.
2. Only if it passes, delete `cache/embeddings/<m>`; disk space is short.
   `.agents/scripts/finish_model.sh` does both and logs to `.tmp/runs/verified.tsv`.
3. If it fails, keep the cache and find the cause before the next run of that model.

## Disk

- Windows drive C: holds the WSL disk image. Pause when C: has less than 60 GB free: let the
  current task finish, then stop (`overnight.sh` writes the reason to `.tmp/runs/PAUSED`).
- Deleting files inside WSL does not shrink the disk image; the owner compacts it on Windows.

## Environments

- `MTSEB_VENVS` must point to the folder of model venvs.
- Model venvs are copies named after the model family (granite, moirai, timesfm1, toto, fincast), with `numpy<2.5`; the original `tsfm-embed*` venvs are left
  unchanged. Each `meta/models/<name>.toml` names its venv.

## Safety

- Kill processes by PID. Do not use `pkill -f <pattern>` from a shell whose own command line
  contains the pattern; it kills the shell itself.
- Never load a model with `trust_remote_code`.
- Method changes (scores, pipelines, datasets, model input) go to the owner first.
