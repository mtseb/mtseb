# Anomaly

Data: TSB-AD series from the official evaluation lists (`TSB-AD-U-Eva.csv`, `TSB-AD-M-Eva.csv`).
Each series has an anomaly-free start (the train part, given in its file name) and point labels.

For each series:

1. Estimate the period on the train part, channel 0, as TSB-AD does (`find_length_rank`, rank 1:
   the highest autocorrelation peak after lag 3 within 400 lags; 125 when there is none or it is
   above 300). A test checks that MTSEB's port gives the same period as TSB-AD's code.
2. Window = 2 x period, clipped to 32-512 points; stride = window / 4. A last window is aligned
   to the end of the series, so every point is covered.
3. Encode all windows.
4. Window score = the mean cosine distance to its 5 nearest windows among those that lie fully
   in the train part (a window is never its own neighbour). No labels, no training.
5. Point score = the highest score of the windows that cover the point.

Scores per series: **VUS-PR** (main; aeon's `range_pr_vus_score` with buffers up to one period)
and AUC-PR. The dataset score is the mean over its series; per-series scores, periods and
windows are stored.

A series whose train part holds 5 or fewer full windows cannot have 5 neighbours and is skipped
(owner decision 2026-12-07); the dataset score is then the mean over the scored series, the
result stores `n_series`, `n_series_skipped` and `skipped_series`, and a dataset whose every
series is skipped fails.

Open point: TSB-AD computes VUS-PR with its own code; MTSEB uses aeon's implementation of the
same measure (Paparrizos et al., 2022). A parity check against TSB-AD's code is still to do.
