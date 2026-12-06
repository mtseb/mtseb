# MTSEB axes (approved by Sahand, 2026-12-06 17:43 Oslo)

Every task has one value on each axis. Leakage is NOT an axis: it is a property of an
evaluation (model x task), like mteb's training_datasets / zero-shot.

Terms: task = dataset + protocol; evaluation = model x task; result = the output JSON.

## 1. Type (like mteb's task type)
v1: Classification, Clustering, Regression, Anomaly, Segmentation, Retrieval.
Later (phase 2, with our own data): Similarity, Probe.

## 2. Domain (where the data comes from)
Health, Human activity, Energy, Industry, Environment, Transport, Web/IT, Finance,
Astronomy, Food/Chemistry, Image-derived, Synthetic.

## 3. Signal (replaces mteb's language: what is measured)
ECG, EEG, Motion/IMU, Audio, Electrical power, Spectrum, Shape outline, Price/Volume,
Count/Traffic, Physical sensor, Simulated.

## 4. Shape (replaces mteb's modality: the form of the series)
- Channels: univariate, multivariate.
- Length: short (< 128), medium (128-1024), long (> 1024).
- Regularity: equal-length, no missing values (the only value in v1).
- No frequency axis: unknown for most UCR datasets.

In code, the values are the enums `TaskType`, `Domain`, `Signal`, `Channels` and `LengthBin`
in `mtseb/_meta.py`; a metadata file with any other value fails to load.
