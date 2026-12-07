---
name: decisions
description: Method and policy decisions the owner has approved for MTSEB v1 (licences, leakage, task scope, anomaly scoring, model input, publishing results).
---

# Decisions

These are approved by the owner. Do not change any of them without the owner's approval; a
proposal goes to the owner first.

## Dataset licences

- MTSEB never redistributes data. Every loader downloads from the original source.
- An explicit open licence (CC BY, CC0, MIT, Apache, BSD, ODC-By, ...): in.
- A non-commercial licence (CC BY-NC, CC BY-NC-SA): in, marked `research-only`.
- No stated licence, or access behind a form or agreement: out.
- Details: [docs/datasets.md](../../docs/datasets.md).

## Pretraining data and leakage

- A model whose training data is not disclosed gets leakage `unknown` for every dataset.
- Leaderboard means exclude only tasks marked `seen` for that model; `unknown` stays in.
- Retrieval stays on GIFT-Eval and Monash, with a `seen` flag per model, even though many
  models were trained on them.

## Task scope for v1

- TCPD is dropped from v1 (segmentation uses the other sources).
- Kronos (mini, small, base) is not in the general v1 run.

## Anomaly scoring

- A series whose train part holds 5 or fewer full windows is skipped (too few neighbours).
- The task score is the mean over the scored series.
- Each result stores `n_series`, `n_series_skipped` and `skipped_series`.
- `.agents/scripts/short_series.py` lists the skipped series.

## Model input

- A model gets the raw series plus the model's own scaling (no extra normalisation by MTSEB).
- A series longer than the model's context is linearly resampled to the context length.

## Results

- Results stay local until the owner has reviewed them. Nothing is pushed to the results
  repository (github.com/mtseb/results) before that.
