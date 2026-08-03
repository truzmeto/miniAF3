#!/usr/bin/env python3
"""Fold a single FASTA sequence with EMA weights and write backbone PDB samples."""

import argparse
from pathlib import Path
import torch

from miniaf3.config import load_config
from miniaf3.constants import ATOM_NAMES
from miniaf3.diffusion import sample_structure
from miniaf3.model import MiniAF3
from miniaf3.pdbio import read_fasta, write_backbone_pdb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("prediction.pdb"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg, _ = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name, sequence, aa_ids = read_fasta(args.fasta)
    if len(sequence) > cfg.data.crop_size:
        raise ValueError(f"sequence length {len(sequence)} exceeds configured crop_size {cfg.data.crop_size}")
    model = MiniAF3(cfg.model).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["ema"]["shadow"] if "ema" in state else state["model"])
    model.eval(); torch.manual_seed(args.seed)
    aatype = torch.as_tensor(aa_ids, device=device)[None]
    residue_mask = torch.ones_like(aatype, dtype=torch.bool)
    atom_mask = torch.ones(1, len(sequence), len(ATOM_NAMES), dtype=torch.bool, device=device)
    coords, plddt = sample_structure(model, aatype, residue_mask, atom_mask,
                                      args.steps, cfg.loss.sigma_min, cfg.loss.sigma_max)
    write_backbone_pdb(args.output, name, sequence, coords[0].cpu().numpy(),
                       plddt[0].cpu().numpy())
    print(f"wrote {args.output}; mean predicted lDDT={plddt.mean().item():.1f}")


if __name__ == "__main__":
    main()

