"""Minimal FASTA reader and backbone PDB writer for model samples."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from .constants import AA_ORDER, AA_TO_ID, ATOM_NAMES, UNK_ID

AA1_TO_AA3 = {
    "A":"ALA", "R":"ARG", "N":"ASN", "D":"ASP", "C":"CYS",
    "Q":"GLN", "E":"GLU", "G":"GLY", "H":"HIS", "I":"ILE",
    "L":"LEU", "K":"LYS", "M":"MET", "F":"PHE", "P":"PRO",
    "S":"SER", "T":"THR", "W":"TRP", "Y":"TYR", "V":"VAL", "X":"UNK",
}


def read_fasta(path: str | Path):
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    name = lines[0][1:].split()[0] if lines and lines[0].startswith(">") else Path(path).stem
    sequence = "".join(line for line in lines if not line.startswith(">" )).upper()
    invalid = sorted(set(sequence) - set(AA_ORDER))
    if invalid:
        raise ValueError(f"Unsupported residue letters: {invalid}")
    if not sequence:
        raise ValueError("FASTA sequence is empty")
    return name, sequence, np.asarray([AA_TO_ID.get(aa, UNK_ID) for aa in sequence])


def write_backbone_pdb(path: str | Path, name: str, sequence: str,
                       coords: np.ndarray, plddt: np.ndarray):
    lines = [f"HEADER    MINIAF3 PREDICTION {name[:40]}"]
    serial = 1
    for residue_i, aa in enumerate(sequence, start=1):
        resname = AA1_TO_AA3.get(aa, "UNK")
        for atom_i, atom_name in enumerate(ATOM_NAMES):
            x, y, z = coords[residue_i - 1, atom_i]
            element = atom_name[0]
            lines.append(
                f"ATOM  {serial:5d} {atom_name:^4s} {resname:>3s} A{residue_i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{plddt[residue_i-1]:6.2f}          {element:>2s}"
            )
            serial += 1
    lines.extend(["TER", "END"])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

