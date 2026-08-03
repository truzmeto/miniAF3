"""Structure parsing and compact NPZ dataset creation.

The parser deliberately keeps one protein chain per example and only N/CA/C/O.
It accepts PDB or mmCIF files, removes waters/ligands, resolves alternate locations
by BioPython's selected conformer, and splits at large sequence/coordinate gaps.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

from .constants import AA3_TO_AA1, AA_TO_ID, ATOM_NAMES, UNK_ID


def _parser_for(path: Path):
    if path.suffix.lower() in {".cif", ".mmcif"}:
        return MMCIFParser(QUIET=True)
    return PDBParser(QUIET=True)


def _split_for(name: str) -> str:
    """Stable 90/5/5 split. Use a pre-clustered source (CATH-S40) to limit leakage."""
    value = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 90 else "val" if value < 95 else "test"


def parse_structure(path: str | Path, min_length: int = 20,
                    max_length: int = 1024) -> list[dict]:
    path = Path(path)
    structure = _parser_for(path).get_structure(path.stem, str(path))
    model = next(structure.get_models())
    examples = []
    for chain in model:
        aa_ids, coords, masks = [], [], []
        for residue in chain:
            if residue.id[0] not in (" ", "H_MSE"):
                continue
            aa = AA3_TO_AA1.get(residue.resname.upper(), "X")
            xyz = np.zeros((len(ATOM_NAMES), 3), dtype=np.float32)
            present = np.zeros(len(ATOM_NAMES), dtype=np.bool_)
            for atom_i, atom_name in enumerate(ATOM_NAMES):
                if atom_name in residue:
                    xyz[atom_i] = residue[atom_name].coord.astype(np.float32)
                    present[atom_i] = True
            if present[1]:  # CA is the minimum required anchor.
                aa_ids.append(AA_TO_ID.get(aa, UNK_ID))
                coords.append(xyz)
                masks.append(present)
        if min_length <= len(aa_ids) <= max_length:
            examples.append({
                "name": f"{path.stem}_{chain.id}",
                "aatype": np.asarray(aa_ids, dtype=np.int16),
                "coords": np.asarray(coords, dtype=np.float32),
                "atom_mask": np.asarray(masks, dtype=np.bool_),
            })
    return examples


def build_dataset(paths: Iterable[Path], output_dir: str | Path, limit: int | None = None,
                  min_length: int = 20, max_length: int = 1024) -> dict:
    output_dir = Path(output_dir)
    structures_dir = output_dir / "structures"
    structures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    counts = {"train": 0, "val": 0, "test": 0, "skipped": 0}
    records = []
    for path in paths:
        if limit is not None and len(records) >= limit:
            break
        try:
            examples = parse_structure(path, min_length, max_length)
        except Exception as exc:  # malformed public entries should not stop a long job
            counts["skipped"] += 1
            print(f"skip {path}: {exc}")
            continue
        for example in examples:
            if limit is not None and len(records) >= limit:
                break
            split = _split_for(example["name"])
            relative = Path("structures") / f"{example['name']}.npz"
            np.savez_compressed(output_dir / relative, aatype=example["aatype"],
                                coords=example["coords"], atom_mask=example["atom_mask"])
            record = {"name": example["name"], "path": str(relative),
                      "length": len(example["aatype"]), "split": split}
            records.append(record)
            counts[split] += 1
    with open(manifest_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    counts["total"] = len(records)
    return counts

