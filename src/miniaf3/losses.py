"""Training objectives for denoising, pair geometry, and confidence calibration."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .constants import CA_INDEX
from .geometry import distogram_targets, per_residue_lddt


def sample_sigma(batch: int, sigma_min: float, sigma_max: float, device):
    """Log-uniform noise covers both local refinement and global folding scales."""
    u = torch.rand(batch, device=device)
    return sigma_min * (sigma_max / sigma_min) ** u


def backbone_bond_loss(coords, atom_mask):
    """Soft bond-length restraints; targets are standard backbone lengths in Angstrom."""
    losses = []
    for left, right, target in ((0, 1, 1.46), (1, 2, 1.53), (2, 3, 1.24)):
        valid = atom_mask[:, :, left] & atom_mask[:, :, right]
        distance = (coords[:, :, left] - coords[:, :, right]).norm(dim=-1)
        error = F.smooth_l1_loss(distance, torch.full_like(distance, target), reduction="none")
        losses.append((error * valid).sum() / valid.sum().clamp_min(1))
    peptide_valid = atom_mask[:, :-1, 2] & atom_mask[:, 1:, 0]
    peptide = (coords[:, :-1, 2] - coords[:, 1:, 0]).norm(dim=-1)
    peptide_error = F.smooth_l1_loss(peptide, torch.full_like(peptide, 1.33), reduction="none")
    losses.append((peptide_error * peptide_valid).sum() / peptide_valid.sum().clamp_min(1))
    return torch.stack(losses).mean()


def compute_losses(outputs, true_coords, noisy_coords, sigma, atom_mask,
                   residue_mask, cfg, dist_bins):
    denoised = outputs["denoised"]
    weights = atom_mask[..., None].to(denoised.dtype)
    per_example = ((denoised - true_coords) ** 2 * weights).sum(dim=(1, 2, 3))
    per_example = per_example / weights.sum(dim=(1, 2, 3)).clamp_min(1)
    # EDM-like reweighting, bounded to avoid rare tiny-sigma batches dominating.
    edm_weight = ((sigma.square() + cfg.sigma_data ** 2) /
                  (sigma * cfg.sigma_data).square()).clamp(max=10.0)
    diffusion_loss = (per_example * edm_weight).mean()

    labels, pair_mask = distogram_targets(true_coords[:, :, CA_INDEX], residue_mask,
                                            dist_bins)
    dist_loss = F.cross_entropy(outputs["distogram"][pair_mask], labels[pair_mask])

    target_lddt = per_residue_lddt(denoised[:, :, CA_INDEX].detach(),
                                   true_coords[:, :, CA_INDEX], residue_mask)
    confidence_labels = (target_lddt * 49).long().clamp(0, 49)
    confidence_loss = F.cross_entropy(outputs["confidence"][residue_mask],
                                      confidence_labels[residue_mask])
    bond_loss = backbone_bond_loss(denoised, atom_mask)
    total = (cfg.diffusion_weight * diffusion_loss +
             cfg.distogram_weight * dist_loss +
             cfg.confidence_weight * confidence_loss +
             cfg.bond_weight * bond_loss)
    return total, {"loss": total.detach(), "diffusion": diffusion_loss.detach(),
                   "distogram": dist_loss.detach(), "confidence": confidence_loss.detach(),
                   "bond": bond_loss.detach()}
