#!/usr/bin/env python3
"""Convert a directory of PDB/mmCIF structures into MiniAF3 NPZ examples."""

import argparse
from pathlib import Path
from miniaf3.prepare import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--min-length", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    #paths = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in {".pdb", ".ent", ".cif", ".mmcif"})
    supported_extensions = {".pdb", ".ent", ".cif", ".mmcif"}
    files = sorted(path for path in args.input.rglob("*") if path.is_file() and
                   (path.suffix.lower() in supported_extensions or path.suffix == ""))
    counts = build_dataset(files, args.output, args.limit, args.min_length, args.max_length)
    print(counts)


if __name__ == "__main__":
    main()

