# Models

Start point: the 53 models already wrapped and verified for the XAUUSD triplet embeddings
(labs/alpha `093-tsfm-embeddings`, 2026-12-05). Each one reads the hidden layer before the
forecasting head. Each model has a metadata file in `meta/models/` (like mteb's `ModelMeta`).

## Families (53)

| Family | Models |
|---|---|
| Chronos (Amazon) | Chronos-T5 tiny, mini, small, base, large; Chronos-Bolt tiny, mini, small, base; Chronos-2, Chronos-2 small, Chronos-2 synth; Chronos-3 |
| TimesFM (Google) | 1.0-200m, 2.0-500m, 2.5-200m, 3.0 |
| TiRex (NX-AI) | TiRex, TiRex-2 |
| Toto (Datadog) | Toto-Open-Base-1.0; Toto-2.0 22m, 313m, 1B |
| t0 (The Forecasting Company) | alpha, beta, gamma |
| Timestral (Mistral) | 5M, 28M, 123M, 209M |
| Moirai (Salesforce) | 1.1 small, base, large; Moirai-MoE 1.0 small, base; 2.0 small |
| MOMENT (AutonLab) | small, base, large |
| Mantis | Mantis-8M, MantisV2 |
| IBM granite | TTM-r2, TSPulse-r1, FlowState-r1, PatchTST-FM r1, r2 |
| Finance-specific | Kronos mini, small, base; FinCast; EXAONE Forecast for Finance 1.0 |
| Other | TimeH2O v1, v1-tiny |

## Baselines (always run)

Raw (z-normalized, resampled), catch22, MiniRocket (no labels), and random-init versions of the foundation models.

## Not run, with the reason

- Need `trust_remote_code` (not allowed without approval): Sundial, Timer, Time-MoE, YingLong.
- Install problem: Lag-Llama, TTM-r3.
- Too big for the 12 GB GPU: Toto-2.0-2.5B.
- Not open weights or not released: TimeGPT, KiT, ci-proto, Aurora, Tabby, CITRAS-FM, TabPFN-TS.

## Model metadata

Each `meta/models/<name>.toml` records: the Hugging Face id and pinned revision, the release
date, the number of parameters, the vector size, the context length, whether the model is
univariate, the layer read and the pooling, what happens to input longer than the context, the
virtual environment it runs in, its licence, its paper, and its pretraining data.

## Pretraining data and zero-shot

`training_datasets` lists every MTSEB dataset or whole archive (for example `UCR`, `Monash`,
`GIFT-Eval`) that the model's paper says it was trained on. An evaluation of the model on such
a dataset is marked `leakage = "seen"` in its result file; the leaderboard counts these
evaluations separately and leaves them out of the zero-shot means. `training_note` quotes the
paper's description of the training data, with the section, so the list can be checked.

When the authors do not say what the model was trained on, `is_training_disclosed = false`
and every evaluation that no listed dataset matches is marked `leakage = "unknown"` (approved
by the owner, 2026-12-06). The leaderboard shows how many tasks of each model are unknown.
Retrieval uses GIFT-Eval and Monash although many models saw them: those evaluations are
simply marked seen; no new retrieval data is added (owner, 2026-12-06).

## Contract tests

Before a model's results count, `python scripts/run.py --model <name> --test` must pass on the
GPU machine: one finite vector of the declared size per series, the same vectors for the same
input, no batch effects, no collapsed vectors, channels joined in order, short and long input
handled as declared.

## Input rules (owner, 2026-12-06)

- Each model gets the raw series and applies its own scaling.
- Univariate models encode each channel alone; the channel vectors are joined in order.
- A series longer than the model's context is linearly resampled to the context length.
- Kronos is out of v1: it needs OHLCV input, which the general datasets do not have. v1 has
  50 foundation models and 3 baselines.

## Open points for MTSEB

- Licence, release date and parameter count are "unknown" in `meta/models/` until they are
  read from the Hugging Face cards on the GPU machine.
- Context length is not in the config of Moirai, t0, Toto and TimesFM 3.0: set to 2048 for
  now (longer input is resampled), to be checked against each paper.
- Pretraining data of TimesFM 2.5, TimesFM 3.0 and FlowState is not audited yet: their
  evaluations show as unknown.
- Random-init versions of the foundation models are not implemented yet.
- The baselines run in the project venv, named `mtseb` under `$MTSEB_VENVS`.
