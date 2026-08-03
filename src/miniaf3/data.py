"""PyTorch dataset with random contiguous crops and fixed-size padding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import PAD_ID


class ProteinDataset(Dataset):
    def __init__(self, manifest: str | Path, split: str, crop_size: int,
                 random_crop: bool = True):
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        self.crop_size = crop_size
        self.random_crop = random_crop
        with open(self.manifest, "r", encoding="utf-8") as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]
        self.records = [r for r in self.records if r["split"] == split]
        if not self.records:
            raise ValueError(f"No {split!r} examples in {self.manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root / record["path"]) as item:
            aatype = item["aatype"].astype(np.int64)
            coords = item["coords"].astype(np.float32)
            atom_mask = item["atom_mask"].astype(np.bool_)
        length = len(aatype)
        if length > self.crop_size:
            start = np.random.randint(0, length - self.crop_size + 1) if self.random_crop else 0
            stop = start + self.crop_size
            aatype, coords, atom_mask = aatype[start:stop], coords[start:stop], atom_mask[start:stop]
            length = self.crop_size
        pad = self.crop_size - length
        aatype = np.pad(aatype, (0, pad), constant_values=PAD_ID)
        coords = np.pad(coords, ((0, pad), (0, 0), (0, 0)))
        atom_mask = np.pad(atom_mask, ((0, pad), (0, 0)))
        residue_mask = np.arange(self.crop_size) < length
        return {
            "name": record["name"],
            "aatype": torch.from_numpy(aatype),
            "coords": torch.from_numpy(coords),
            "atom_mask": torch.from_numpy(atom_mask),
            "residue_mask": torch.from_numpy(residue_mask),
        }

