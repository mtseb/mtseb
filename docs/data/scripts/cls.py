"""Collect tsml classification stats and published accuracies (review step, 2026-12-06)."""

import glob
import json
import os
import statistics as st
from pathlib import Path

R = "/tmp/ext/tsml-repo"
E = "/tmp/ext/tsml-eval/results/classification"


def listed(f):
    """Return the dataset names listed in one tsml archive list."""
    return [x.strip() for x in Path(f"{R}/archive_lists/{f}").read_text().splitlines() if x.strip()]


meta = {}
for entry in Path(f"{R}/manifest/datasets.jsonl").read_text().splitlines():
    d = json.loads(entry)
    meta[d["dataset_name"]] = d


def res(path):
    """Read one tsml-eval results file: dataset -> scores over resamples."""
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.strip().split(",")
        if p[0].startswith("Resamples") or p[0].startswith("folds"):
            continue
        try:
            v = [float(x) for x in p[1:] if x != ""]
        except ValueError:
            continue
        if v:
            out[p[0]] = v
    return out


def allres(d):
    """Read every estimator's accuracy file in one results folder."""
    return {
        os.path.basename(f).replace("_accuracy.csv", ""): res(f)
        for f in glob.glob(f"{E}/{d}/*_accuracy.csv")
    }


U = allres("Univariate")
M = allres("Multivariate")

lists = {
    "UCR128": listed("UnivariateClassification128-UCR2018.txt"),
    "UCR112": listed("UnivariateClassification112-UCR2018Clean.txt"),
    "Redux30": listed("UnivariateClassification30-Bakeoff2024.txt"),
    "UEA30": listed("MultivariateClassification30-UEA2018.txt"),
    "UEA26": listed("MultivariateClassification26-UEA2018Clean.txt"),
    "MVcore": listed("MultivariateClassification65-MultiverseCore.txt"),
    "MV133": listed("MultivariateClassification133-MultiverseClean.txt"),
}
for k, v in lists.items():
    print(k, len(v))
rows = []
for src, names, R_ in [
    ("UCR", lists["UCR112"], U),
    ("Redux", lists["Redux30"], U),
    ("UEA", lists["UEA26"], M),
]:
    for n in names:
        m = meta.get(n) or meta.get(n.replace("_eq", ""))
        s = m["statistics"] if m else {}
        hc = R_.get("HC2", {}).get(n)
        dtw = (R_.get("1NN-DTW") or R_.get("1NN-DTW-D") or {}).get(n)
        best = max((st.mean(r[n]) for r in R_.values() if n in r), default=None)
        rows.append(
            dict(
                src=src,
                name=n,
                test=s.get("case_counts", {}).get("test"),
                train=s.get("case_counts", {}).get("train"),
                cls=s.get("n_classes"),
                ch=s.get("n_channels"),
                len=s.get("series_length", {}).get("max"),
                hc2=round(st.mean(hc), 3) if hc else None,
                hc2sd=round(st.pstdev(hc), 3) if hc else None,
                dtw=round(st.mean(dtw), 3) if dtw else None,
                best=round(best, 3) if best else None,
                nmodels=sum(n in r for r in R_.values()),
            )
        )
Path("/tmp/mtseb/cls.json").write_text(json.dumps(rows, indent=0))
miss = [r["name"] for r in rows if r["test"] is None or r["hc2"] is None]
print("rows", len(rows), "missing", miss)
