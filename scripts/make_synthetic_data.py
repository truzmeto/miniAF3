#!/usr/bin/env python3
"""Make a tiny helix-like dataset for CI/smoke tests only (not scientific training)."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--length", type=int, default=28)
    args = parser.parse_args()
    structures = args.output / "structures"; structures.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7); records = []
    # Force all splits to exist; remaining examples are train.
    split_cycle = ["val", "test"] + ["train"] * max(1, args.count - 2)
    for i in range(args.count):
        length = args.length + i % 5
        t = np.arange(length, dtype=np.float32)
        ca = np.stack((2.3 * np.cos(t * 1.75), 2.3 * np.sin(t * 1.75), 1.5 * t), -1)
        tangent = np.gradient(ca, axis=0); tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        coords = np.stack((ca - 1.45*tangent, ca, ca + 1.52*tangent,
                           ca + 2.2*tangent), axis=1).astype(np.float32)
        coords += rng.normal(0, 0.05, coords.shape).astype(np.float32)
        aatype = rng.integers(0, 20, length, dtype=np.int16)
        atom_mask = np.ones((length, 4), dtype=np.bool_)
        name = f"synthetic_{i:04d}"; relative = Path("structures") / f"{name}.npz"
        np.savez_compressed(args.output / relative, aatype=aatype, coords=coords, atom_mask=atom_mask)
        records.append({"name": name, "path": str(relative), "length": length,
                        "split": split_cycle[i]})
    with open(args.output / "manifest.jsonl", "w") as handle:
        for record in records: handle.write(json.dumps(record) + "\n")
    print(f"wrote {len(records)} synthetic examples to {args.output}")


if __name__ == "__main__":
    main()

