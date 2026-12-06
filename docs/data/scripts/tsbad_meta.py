"""Write meta/datasets/<source>-<variant>.toml for every TSB-AD source (anomaly detection).

Inputs:
- docs/data/tsbad-stats.tsv: one row per TSB-AD file (variant, file_name, source, length,
  channels, n_anomaly_points), read from the two TSB-AD zips on 2026-12-06.
- The evaluation lists TSB-AD-U-Eva.csv and TSB-AD-M-Eva.csv at TSB-AD commit 303dffb, given
  as arguments (only their series are used, as in the TSB-AD protocol).

Licences come from the TSB-AD licence table (thedatumorg.github.io/TSB-AD, read 2026-12-06),
checked against the source repositories where the table was unclear (SMAP, MSL, PSM, NAB, TODS).
Run from the repository root:
python docs/data/scripts/tsbad_meta.py <TSB-AD-U-Eva.csv> <TSB-AD-M-Eva.csv>
"""

import csv
import json
import statistics
import sys
from pathlib import Path

OUT = Path("meta/datasets")
COMMIT = "303dffbfc11612995b17b06633f8c9d0ea0e38e5"
ZIPS = {
    "U": ("https://www.thedatum.org/datasets/TSB-AD-U.zip", "md5:df863947c975567ad2b96f0603adb0ad"),
    "M": ("https://www.thedatum.org/datasets/TSB-AD-M.zip", "md5:bbcecf9c561669eefc84888789776f58"),
}
EVA_MD5 = {"U": "md5:af4cdb76ed8006e4cf689d892d9c1f1e", "M": "md5:89c38b0042635ef85f3c849085e70481"}
REFERENCE = (
    "Liu and Paparrizos 2024, The elephant in the room: towards a reliable time-series anomaly "
    "detection benchmark (TSB-AD), NeurIPS Datasets and Benchmarks"
)
# source: (licence, use, licence source, domain, signal, mentions)
# use: open, research-only, or out:<reason>. Mentions from docs/data/datasets-v1 (anomaly query);
# 0 = name is a common word, count not usable.
SOURCES: dict[str, tuple[str, str, str, str, str, int]] = {
    "NAB": ("MIT", "open", "https://github.com/numenta/NAB", "Web/IT", "Count/Traffic", 799),
    "SMD": (
        "MIT",
        "open",
        "https://github.com/NetManAIOps/OmniAnomaly",
        "Web/IT",
        "Count/Traffic",
        1070,
    ),
    "SMAP": (
        "BSD-3-Clause (Caltech/JPL)",
        "open",
        "https://github.com/khundman/telemanom",
        "Industry",
        "Physical sensor",
        1024,
    ),
    "MSL": (
        "BSD-3-Clause (Caltech/JPL)",
        "open",
        "https://github.com/khundman/telemanom",
        "Industry",
        "Physical sensor",
        971,
    ),
    "PSM": (
        "BSD-3-Clause",
        "open",
        "https://github.com/eBay/RANSynCoders",
        "Web/IT",
        "Count/Traffic",
        645,
    ),
    "TODS": (
        "Apache-2.0",
        "open",
        "https://github.com/datamllab/tods/tree/benchmark",
        "Synthetic",
        "Simulated",
        606,
    ),
    "Genesis": (
        "CC BY-NC-SA 4.0",
        "research-only",
        "https://www.kaggle.com/inIT-OWL/genesis-demonstrator-data-for-machine-learning",
        "Industry",
        "Physical sensor",
        695,
    ),
    "GECCO": (
        "CC BY 4.0",
        "open",
        "https://zenodo.org/records/3884398",
        "Environment",
        "Physical sensor",
        381,
    ),
    "MITDB": (
        "ODC-By 1.0",
        "open",
        "https://physionet.org/content/mitdb/1.0.0/",
        "Health",
        "ECG",
        312,
    ),
    "SVDB": (
        "ODC-By 1.0",
        "open",
        "https://physionet.org/content/svdb/1.0.0/",
        "Health",
        "ECG",
        82,
    ),
    "LTDB": (
        "ODC-By 1.0",
        "open",
        "https://physionet.org/content/ltdb/1.0.0/",
        "Health",
        "ECG",
        50,
    ),
    "Exathlon": (
        "Apache-2.0",
        "open",
        "https://github.com/exathlonbenchmark/exathlon",
        "Web/IT",
        "Count/Traffic",
        142,
    ),
    "Daphnet": (
        "CC BY 4.0",
        "open",
        "https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
        "Health",
        "Motion/IMU",
        91,
    ),
    "MGAB": (
        "CC0-1.0",
        "open",
        "https://github.com/MarkusThill/MGAB",
        "Synthetic",
        "Simulated",
        51,
    ),
    "CATSv2": (
        "CC BY 4.0",
        "open",
        "https://zenodo.org/records/8338435",
        "Synthetic",
        "Simulated",
        28,
    ),
    "OPPORTUNITY": (
        "CC BY 4.0",
        "open",
        "https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
        "Human activity",
        "Motion/IMU",
        0,
    ),
    "UCR": (
        "none stated",
        "out:no licence stated by the source",
        "https://wu.renjie.im/research/anomaly-benchmarks-are-flawed/",
        "Industry",
        "Physical sensor",
        1314,
    ),
    "YAHOO": (
        "Yahoo Webscope agreement",
        "out:access needs an agreement",
        "https://webscope.sandbox.yahoo.com/catalog.php?datatype=s&did=70",
        "Web/IT",
        "Count/Traffic",
        1613,
    ),
    "SWaT": (
        "request form",
        "out:access needs a request form",
        "https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/",
        "Industry",
        "Physical sensor",
        1806,
    ),
    "IOPS": (
        "none stated",
        "out:no licence stated by the source",
        "https://github.com/iopsai/iops",
        "Web/IT",
        "Count/Traffic",
        0,
    ),
    "WSD": (
        "none stated",
        "out:no licence stated by the source",
        "https://github.com/alumik/AnoTransfer-data",
        "Web/IT",
        "Count/Traffic",
        107,
    ),
    "SED": (
        "none stated",
        "out:no licence stated by the source",
        "https://helios2.mi.parisdescartes.fr/~themisp/SAND/",
        "Industry",
        "Physical sensor",
        576,
    ),
    "NEK": (
        "none stated",
        "out:no licence stated by the source",
        "https://github.com/CSTCloudOps/datasets",
        "Web/IT",
        "Count/Traffic",
        46,
    ),
    "Stock": (
        "WRDS subscription",
        "out:access needs a WRDS subscription",
        "https://wrds-www.wharton.upenn.edu/",
        "Finance",
        "Price/Volume",
        0,
    ),
    "Power": (
        "none stated",
        "out:no licence stated by the source",
        "https://link.springer.com/article/10.1007/s10115-006-0034-6",
        "Energy",
        "Electrical power",
        0,
    ),
    "GHL": (
        "none stated",
        "out:no licence stated by the source",
        "https://kas.pr/ics-research/dataset_ghl_1",
        "Industry",
        "Physical sensor",
        55,
    ),
    "CreditCard": (
        "none stated",
        "out:no licence stated by the source",
        "https://www.unb.ca/cic/datasets/ids-2017.html",
        "Web/IT",
        "Count/Traffic",
        90,
    ),
    "TAO": (
        "not in the TSB-AD licence table",
        "out:licence not checked yet",
        "https://www.pmel.noaa.gov/tao/",
        "Environment",
        "Physical sensor",
        0,
    ),
}


def quote(text: str) -> str:
    """Return a TOML basic string."""
    return json.dumps(text, ensure_ascii=False)


def main(eva_u: Path, eva_m: Path) -> None:
    """Write one TOML per (source, variant) that has evaluation series."""
    evaluation = {
        variant: {row["file_name"] for row in csv.DictReader(path.read_text().splitlines())}
        for variant, path in (("U", eva_u), ("M", eva_m))
    }
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    with Path("docs/data/tsbad-stats.tsv").open(newline="") as handle:
        stats = list(csv.DictReader(handle, delimiter="\t"))
    for row in stats:
        if row["file_name"] in evaluation[row["variant"]]:
            groups.setdefault((row["source"], row["variant"]), []).append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    for (source, variant), rows in sorted(groups.items()):
        licence, use, licence_source, domain, signal, mentions = SOURCES[source]
        name = f"{source}-{variant}"
        lengths = [int(r["length"]) for r in rows]
        if use.startswith("out:"):
            decision, reason, use = "out", use.removeprefix("out:"), "open"
        else:
            decision = "in"
            reason = f"licence {licence}; {len(rows)} evaluation series in TSB-AD-{variant}"
        url, checksum = ZIPS[variant]
        eva = f"TSB-AD-{variant}-Eva.csv"
        lines = [
            f"name = {quote(name)}",
            "description = "
            + quote(
                f"{source} series of TSB-AD-{variant}: {len(rows)} evaluation series, "
                f"length {min(lengths)} to {max(lengths)}."
            ),
            'source = "tsbad"',
            'archive = "TSB-AD"',
            'types = ["Anomaly"]',
            f"domain = {quote(domain)}",
            f"signal = {quote(signal)}",
            f"channels = {quote('univariate' if variant == 'U' else 'multivariate')}",
            f"length = {int(statistics.median(lengths))}",
            f"revision = {quote(f'tsb-ad:{COMMIT[:7]}')}",
            f"license = {quote(licence)}",
            f"license_use = {quote(use)}",
            f"license_source = {quote(licence_source)}",
            f"reference = {quote(REFERENCE)}",
            f"mentions = {mentions}",
            f"decision = {quote(decision)}",
            f"reason = {quote(reason)}",
            "",
            "[parameters]",
            f"tsbad_source = {quote(source)}",
            f"variant = {quote(variant)}",
            "",
            "[[files]]",
            f"name = {quote(f'TSB-AD-{variant}.zip')}",
            f"url = {quote(url)}",
            f"checksum = {quote(checksum)}",
            "",
            "[[files]]",
            f"name = {quote(eva)}",
            f"url = {quote(f'https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/{COMMIT}/Datasets/File_List/{eva}')}",
            f"checksum = {quote(EVA_MD5[variant])}",
        ]
        (OUT / f"{name}.toml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
