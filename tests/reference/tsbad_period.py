"""Reference copy of TSB-AD's ``find_length_rank`` (TheDatumOrg/TSB-AD, commit 303dffb).

Copied verbatim (commented-out lines removed) for the parity test of
``mtseb.pipelines._windows.estimate_period``. TSB-AD is released under the Apache 2.0 licence.
"""
# ruff: noqa

import numpy as np
from scipy.signal import argrelextrema
from statsmodels.tsa.stattools import acf


def find_length_rank(data, rank=1):
    data = data.squeeze()
    if len(data.shape) > 1:
        return 0
    if rank == 0:
        return 1
    data = data[: min(20000, len(data))]

    base = 3
    auto_corr = acf(data, nlags=400, fft=True)[base:]

    local_max = argrelextrema(auto_corr, np.greater)[0]

    try:
        sorted_local_max = np.argsort([auto_corr[lcm] for lcm in local_max])[
            ::-1
        ]  # Ascending order
        max_local_max = sorted_local_max[0]  # Default
        if rank == 1:
            max_local_max = sorted_local_max[0]
        if rank == 2:
            for i in sorted_local_max[1:]:
                if i > sorted_local_max[0]:
                    max_local_max = i
                    break
        if rank == 3:
            for i in sorted_local_max[1:]:
                if i > sorted_local_max[0]:
                    id_tmp = i
                    break
            for i in sorted_local_max[id_tmp:]:
                if i > sorted_local_max[id_tmp]:
                    max_local_max = i
                    break

        final_period = local_max[max_local_max] + base
        if final_period > 300:
            return 125
        return final_period
    except:
        return 125
