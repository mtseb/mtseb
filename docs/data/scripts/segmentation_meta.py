"""Write meta/datasets/{TCPD,TSSB,HAS}.toml (segmentation).

Licences, read 2026-12-06 from the pinned commits:
- TSSB: repository BSD-3-Clause (series derived from the UCR archive).
- HAS: CC BY-NC-SA 4.0 (README of the challenge repository) -> research-only.
- TCPD: licence per series, from datasets/<name>/README.md and LICENSE. Only series whose terms
  allow use and redistribution are in (INCLUDED); the others are out (EXCLUDED, with reason).
  Every included series is in the TCPD repository itself, so it is downloaded from there.
  uk_coal_employ has an open licence but missing values, so it is out too.

Run from the repository root with the TCPD clone at commit e8f19a3:
python docs/data/scripts/segmentation_meta.py <path to TCPD clone>
"""

import hashlib
import json
import statistics
import sys
from pathlib import Path

OUT = Path("meta/datasets")
TCPD_COMMIT = "e8f19a3635e3b7f1a8aff59ce7f4d9bea17525c0"
TSSB_COMMIT = "e0c7a1f6cee6874e60cbacd3b8601f2de259606e"
HAS_COMMIT = "a77bf78d1ff7e7115e64b2214da809660f99d943"
MIN_LENGTH = 48  # the segmentation pipeline needs 3 windows of at least 16 points

INCLUDED = {
    "bank": "MIT",
    "brent_spot": "public domain (U.S. EIA)",
    "businv": "U.S. Census, redistribution allowed",
    "centralia": "Wikipedia, CC BY-SA",
    "children_per_woman": "CC BY 4.0 (Gapminder)",
    "co2_canada": "CC BY 4.0 (Gapminder)",
    "construction": "U.S. Census, redistribution allowed",
    "debt_ireland": "euro area statistics, redistribution with source quoted",
    "gdp_argentina": "CC BY 4.0 (World Bank)",
    "gdp_croatia": "CC BY 4.0 (World Bank)",
    "gdp_iran": "CC BY 4.0 (World Bank)",
    "gdp_japan": "CC BY 4.0 (World Bank)",
    "global_co2": "CC BY 3.0",
    "homeruns": "CC BY-SA 3.0",
    "jfk_passengers": "CC0",
    "lga_passengers": "CC0",
    "nile": "GPL-2.0 (R datasets)",
    "ozone": "CC BY 4.0 (Our World in Data)",
    "quality_control_1": "MIT (synthetic, TCPD authors)",
    "quality_control_2": "MIT (synthetic, TCPD authors)",
    "quality_control_3": "MIT (synthetic, TCPD authors)",
    "quality_control_4": "MIT (synthetic, TCPD authors)",
    "quality_control_5": "MIT (synthetic, TCPD authors)",
    "rail_lines": "CC BY 4.0 (World Bank)",
    "run_log": "MIT (TCPD authors)",
    "seatbelts": "GPL-2.0 (R datasets)",
    "shanghai_license": "CC0",
    "unemployment_nl": "Statistics Netherlands, redistribution allowed",
    "us_population": "U.S. Census, redistribution allowed",
    "usd_isk": "Eurostat, redistribution allowed",
    "well_log": "MIT",
}
EXCLUDED = {
    "apple": "Yahoo Finance, not redistributable",
    "ratner_stock": "Yahoo Finance, not redistributable",
    "bitcoin": "blockchain.com, not redistributable",
    "iceland_tourism": "unclear licence",
    "measles": "not clearly licensed",
    "occupancy": "unclear licence according to TCPD",
    "robocalls": "unclear licence",
    "scanline_42049": "BSD300 images, unclear licence",
    "scanline_126007": "BSD300 images, unclear licence",
    "bee_waggle_6": "no licence stated",
    "uk_coal_employ": "Open Government Licence v3, but 2 missing values (v1 needs complete series)",
}


def quote(text: str) -> str:
    """Return a TOML basic string."""
    return json.dumps(text, ensure_ascii=False)


def md5(path: Path) -> str:
    """Return the MD5 checksum of a file in MTSEB's format."""
    return "md5:" + hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def write(name: str, fields: list[str], files: list[tuple[str, str, str]], params: str) -> None:
    """Write one TOML file."""
    lines = [*fields, "", "[parameters]", params]
    for file_name, url, checksum in files:
        lines += ["", "[[files]]", f"name = {quote(file_name)}", f"url = {quote(url)}"]
        lines.append(f"checksum = {quote(checksum)}")
    (OUT / f"{name}.toml").write_text("\n".join(lines) + "\n")


def main(tcpd: Path) -> None:
    """Write the three segmentation datasets."""
    raw = f"https://raw.githubusercontent.com/alan-turing-institute/TCPD/{TCPD_COMMIT}"
    names = sorted(path.name for path in (tcpd / "datasets").iterdir() if path.is_dir())
    unknown = set(names) - INCLUDED.keys() - EXCLUDED.keys()
    if unknown:
        raise SystemExit(f"no licence decision for {sorted(unknown)}")
    n_obs = {
        n: json.loads((tcpd / "datasets" / n / f"{n}.json").read_text())["n_obs"] for n in INCLUDED
    }
    for n, length in n_obs.items():
        if length < MIN_LENGTH:
            EXCLUDED[n] = f"{length} points, shorter than {MIN_LENGTH} (3 windows of 16)"
    kept = sorted(n for n in INCLUDED if n not in EXCLUDED)
    lengths = [n_obs[n] for n in kept]
    files = [("annotations.json", f"{raw}/annotations.json", md5(tcpd / "annotations.json"))]
    files += [
        (f"{n}.json", f"{raw}/datasets/{n}/{n}.json", md5(tcpd / "datasets" / n / f"{n}.json"))
        for n in kept
    ]
    excluded = "; ".join(f"{n} ({why})" for n, why in sorted(EXCLUDED.items()))
    write(
        "TCPD",
        [
            'name = "TCPD"',
            "description = "
            + quote(
                f"Turing Change Point Dataset: {len(kept)} of 42 real-world series "
                f"(lengths {min(lengths)} to {max(lengths)}; run_log has 2 channels, "
                f"the rest 1), each annotated by up to 5 people. Left out: {excluded}."
            ),
            'source = "tcpd"',
            'archive = "TCPD"',
            'types = ["Segmentation"]',
            'domain = "Finance"',
            'signal = "Price/Volume"',
            'channels = "univariate"',
            f"length = {int(statistics.median(lengths))}",
            f'revision = "tcpd:{TCPD_COMMIT[:7]}"',
            'license = "per series, see description and docs/data/scripts/segmentation_meta.py"',
            'license_use = "open"',
            'license_source = "https://github.com/alan-turing-institute/TCPD/tree/e8f19a3/'
            'datasets"',
            'reference = "van den Burg and Williams 2020, An evaluation of change point '
            'detection algorithms, arXiv:2003.06222"',
            "mentions = 342",
            'decision = "out"',
            'reason = "dropped from v1 by the owner (2026-12-06): series too short for '
            "window embeddings (median about 300 points, 4 shorter than 48); kept here "
            'for a later version"',
        ],
        files,
        "margin_points = 5",
    )
    write(
        "TSSB",
        [
            'name = "TSSB"',
            'description = "Time Series Segmentation Benchmark: 75 univariate series made '
            'by joining UCR classes, length 240 to 20700, one annotation each."',
            'source = "tssb"',
            'archive = "UCR"',
            'types = ["Segmentation"]',
            'domain = "Image-derived"',
            'signal = "Shape outline"',
            'channels = "univariate"',
            "length = 3456",
            f'revision = "tssb:{TSSB_COMMIT[:7]}"',
            'license = "BSD-3-Clause"',
            'license_use = "open"',
            'license_source = "https://github.com/ermshaua/'
            'time-series-segmentation-benchmark/blob/e0c7a1f/LICENSE"',
            'reference = "Schäfer, Ermshaus and Leser 2021, ClaSP: time series '
            'segmentation, CIKM (TSSB introduced there)"',
            "mentions = 78",
            'decision = "in"',
            'reason = "v1 segmentation; built from UCR, so a model that saw UCR has seen it"',
        ],
        [
            (
                "tssb.csv.zip",
                "https://raw.githubusercontent.com/ermshaua/time-series-segmentation-benchmark/"
                f"{TSSB_COMMIT}/tssb/datasets/tssb.csv.zip",
                "md5:a83d6533e46cb2c3b72be93bf1dab100",
            )
        ],
        "margin_fraction = 0.01",
    )
    write(
        "HAS",
        [
            'name = "HAS"',
            'description = "Human Activity Segmentation challenge (ECML/PKDD 2023): 250 '
            "smartphone recordings, accelerometer and magnetometer (6 channels), length 340 "
            'to 41465, one annotation each."',
            'source = "has"',
            'archive = "HAS"',
            'types = ["Segmentation"]',
            'domain = "Human activity"',
            'signal = "Motion/IMU"',
            'channels = "multivariate"',
            "length = 4985",
            f'revision = "has:{HAS_COMMIT[:7]}"',
            'license = "CC BY-NC-SA 4.0"',
            'license_use = "research-only"',
            'license_source = "https://github.com/patrickzib/'
            'human_activity_segmentation_challenge/blob/a77bf78/README.md"',
            'reference = "Ermshaus et al. 2023, Human Activity Segmentation Challenge, '
            'ECML/PKDD 2023 discovery challenge"',
            "mentions = 7",
            'decision = "in"',
            'reason = "v1 segmentation; only multivariate segmentation set with real annotations"',
        ],
        [
            (
                "has2023_master.csv.zip",
                f"https://raw.githubusercontent.com/patrickzib/human_activity_segmentation_challenge/{HAS_COMMIT}/datasets/has2023_master.csv.zip",
                "md5:9f5e7e0ce72469431d5a1c62a2fba304",
            )
        ],
        "margin_fraction = 0.01",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
