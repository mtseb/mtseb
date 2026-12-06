"""Download the files of datasets and check their checksums.

Usage:
    python scripts/download.py                 # every dataset that is in
    python scripts/download.py ECG200 FordA    # only these datasets

Files go to data/<source>/ inside the repository, or to $MTSEB_DATA/<source>/ if that
variable is set. TCPD cannot be downloaded: build it with TCPD's own
``make export`` and copy the JSON files there (docs/data/sources.md).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from mtseb._meta import Decision, read_all_datasets
from mtseb.datasets import download

REPOSITORY = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="dataset names; default: every dataset that is in")
    arguments = parser.parse_args()
    data_folder = Path(os.environ.get("MTSEB_DATA") or REPOSITORY / "data")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    datasets = [meta for meta in read_all_datasets() if meta.decision is Decision.IN]
    if arguments.names:
        wanted = set(arguments.names)
        datasets = [meta for meta in datasets if meta.name in wanted]
        missing = wanted - {meta.name for meta in datasets}
        if missing:
            parser.error(f"unknown or excluded datasets: {sorted(missing)}")
    for meta in datasets:
        download(meta, data_folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
