"""Read-only: list anomaly series whose train part holds <= 5 full windows.

Run from the repository root: .venv/bin/python .agents/scripts/short_series.py
"""

from pathlib import Path

import mtseb
from mtseb import TaskType
from mtseb.datasets import load
from mtseb.pipelines._anomaly import MAX_WINDOW, MIN_WINDOW, NEIGHBOURS, STRIDE_DIVISOR
from mtseb.pipelines._windows import estimate_period, window_length, window_starts

total = 0
for task in mtseb.get_benchmark("MTSEB(v1)").tasks:
    if task.type != TaskType.ANOMALY:
        continue
    data = load(task.dataset, Path("data"))
    short = []
    for s in data:
        period = estimate_period(s.values[0, : s.train_end])
        window = window_length(period, minimum=MIN_WINDOW, maximum=MAX_WINDOW)
        length = s.values.shape[1]
        starts = window_starts(length, window, max(1, window // STRIDE_DIVISOR))
        n_ref = int((starts + window <= s.train_end).sum())
        if n_ref <= NEIGHBOURS:
            short.append(
                f"name={s.name} length={length} train_end={s.train_end} "
                f"window={window} train_windows={n_ref}"
            )
    total += len(short)
    print(f"{task.name}: {len(short)}/{len(data)} series short")
    for line in short:
        print("  " + line)
print("total short series:", total)
