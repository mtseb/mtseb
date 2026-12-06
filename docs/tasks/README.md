# Task types

One file per type: the fixed pipeline and the scores it stores. All six were approved by the
owner on 2026-12-06 (18:03-18:13 Oslo time).

Rules for every type:

- Every score listed is computed and stored in the result file, plus per-series details where
  a dataset has several series. Which scores the paper and leaderboard report is decided later.
- The model is frozen. It returns one vector per series or window; token outputs are
  mean-pooled. A univariate model encodes each channel and the vectors are joined in channel
  order. How a model handles input longer than its context is declared in its metadata.
- Every random step has a fixed seed.

| Type | File | Code |
|---|---|---|
| Classification | [classification.md](classification.md) | `mtseb/pipelines/_classification.py` |
| Clustering | [clustering.md](clustering.md) | `mtseb/pipelines/_clustering.py` |
| Regression | [regression.md](regression.md) | `mtseb/pipelines/_regression.py` |
| Anomaly | [anomaly.md](anomaly.md) | `mtseb/pipelines/_anomaly.py` |
| Segmentation | [segmentation.md](segmentation.md) | `mtseb/pipelines/_segmentation.py` |
| Retrieval | [retrieval.md](retrieval.md) | `mtseb/pipelines/_retrieval.py` |
