#!/usr/bin/env python3
"""Download CATH S40 domains (~818 MB compressed) and safely extract them."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path
import requests
from tqdm import tqdm

URL = ("https://download.cathdb.info/cath/releases/latest-release/"
       "non-redundant-data-sets/cath-dataset-nonredundant-S40.pdb.tgz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw/cath_s40"))
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output.parent / "cath-s40.pdb.tgz"
    if not archive.exists():
        with requests.get(args.url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(archive, "wb") as handle, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
                    bar.update(len(chunk))
    with tarfile.open(archive, "r:gz") as tar:
        # Python 3.12's data filter blocks path traversal; older versions get an explicit check.
        root = args.output.resolve()
        members = [m for m in tar.getmembers()
                   if (root / m.name).resolve().is_relative_to(root)]
        tar.extractall(args.output, members=members)
    print(f"Extracted {len(members)} files to {args.output}")


if __name__ == "__main__":
    main()

