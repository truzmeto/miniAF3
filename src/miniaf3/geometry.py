"""Differentiable geometry utilities for augmentation, targets, and metrics."""

from __future__ import annotations

import torch


def random_rotation(batch: int, device: torch.device) -> torch.Tensor:
    """Sample proper 3D rotations from normalized random quaternions."""
    q = torch.randn(batch, 4, device=device)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ], dim=-1).reshape(batch, 3, 3)


def center_coordinates(x: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    weights = atom_mask[..., None].to(x.dtype)
    center = (x * weights).sum(dim=(1, 2), keepdim=True) / weights.sum(
        dim=(1, 2), keepdim=True
    ).clamp_min(1.0)
    return (x - center) * weights


def augment_coordinates(x: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Center then randomly rotate structures; translation is intentionally removed."""
    x = center_coordinates(x, atom_mask)
    rotation = random_rotation(x.shape[0], x.device)
    return torch.einsum("blij,bjk->blik", x, rotation) * atom_mask[..., None]


def pair_distances(x: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x, x)


def distogram_targets(ca: torch.Tensor, residue_mask: torch.Tensor, bins: int,
                       max_distance: float = 32.0):
    distances = pair_distances(ca)
    boundaries = torch.linspace(2.0, max_distance, bins - 1, device=ca.device)
    labels = torch.bucketize(distances, boundaries)
    mask = residue_mask[:, :, None] & residue_mask[:, None, :]
    return labels, mask


@torch.no_grad()
def per_residue_lddt(pred_ca: torch.Tensor, true_ca: torch.Tensor,
                     residue_mask: torch.Tensor, cutoff: float = 15.0) -> torch.Tensor:
    """Approximate lDDT-Ca in [0,1], used only as a confidence-head target."""
    pred_d = pair_distances(pred_ca)
    true_d = pair_distances(true_ca)
    valid = residue_mask[:, :, None] & residue_mask[:, None, :]
    eye = torch.eye(true_d.shape[-1], dtype=torch.bool, device=true_d.device)[None]
    neighbors = valid & (~eye) & (true_d < cutoff)
    error = (pred_d - true_d).abs()
    score = sum((error < threshold).float() for threshold in (0.5, 1.0, 2.0, 4.0)) / 4.0
    return (score * neighbors).sum(-1) / neighbors.sum(-1).clamp_min(1)

