"""EDM-style deterministic sampling from Gaussian coordinates."""

from __future__ import annotations

import torch

from .geometry import center_coordinates


@torch.no_grad()
def sample_structure(model, aatype, residue_mask, atom_mask, steps: int = 40,
                     sigma_min: float = 0.05, sigma_max: float = 80.0,
                     rho: float = 7.0):
    device = aatype.device
    b, l = aatype.shape
    encoded_s, encoded_z, _ = model.encode(aatype, residue_mask)
    encoded = (encoded_s, encoded_z)
    ramp = torch.linspace(0, 1, steps, device=device)
    sigmas = (sigma_max ** (1 / rho) + ramp *
              (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    sigmas = torch.cat((sigmas, torch.zeros(1, device=device)))
    x = torch.randn(b, l, atom_mask.shape[-1], 3, device=device) * sigmas[0]
    x = center_coordinates(x, atom_mask)
    confidence = None
    for i in range(steps):
        sigma = sigmas[i].expand(b)
        denoised, confidence = model.denoise(x, sigma, encoded, atom_mask)
        derivative = (x - denoised) / sigmas[i].clamp_min(1e-8)
        candidate = x + (sigmas[i + 1] - sigmas[i]) * derivative
        if i < steps - 1:  # Heun correction uses a second denoiser evaluation.
            next_sigma = sigmas[i + 1].expand(b)
            next_denoised, _ = model.denoise(candidate, next_sigma, encoded, atom_mask)
            next_derivative = (candidate - next_denoised) / sigmas[i + 1]
            x = x + (sigmas[i + 1] - sigmas[i]) * (derivative + next_derivative) / 2
        else:
            x = candidate
        x = center_coordinates(x, atom_mask)
    probabilities = confidence.softmax(-1)
    centers = torch.linspace(0.01, 0.99, 50, device=device)
    plddt = (probabilities * centers).sum(-1) * 100
    return x, plddt
