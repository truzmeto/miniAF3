"""A deliberately small AF3-inspired trunk and equivariant diffusion denoiser.

This is not DeepMind's AlphaFold 3 implementation. It borrows three high-level
ideas: single/pair token representations, triangular pair communication, and a
coordinate diffusion decoder. Shapes in comments use B=batch, L=residues,
A=backbone atoms (4), M=L*A, C=channels.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .constants import ATOM_NAMES, VOCAB_SIZE


class Transition(nn.Module):
    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim, dim * expansion), nn.SiLU(),
                                 nn.Linear(dim * expansion, dim))

    def forward(self, x):
        return x + self.net(self.norm(x))


class PairBiasedAttention(nn.Module):
    def __init__(self, single_dim: int, pair_dim: int, heads: int):
        super().__init__()
        assert single_dim % heads == 0
        self.heads, self.head_dim = heads, single_dim // heads
        self.norm = nn.LayerNorm(single_dim)
        self.qkv = nn.Linear(single_dim, 3 * single_dim, bias=False)
        self.pair_bias = nn.Linear(pair_dim, heads, bias=False)
        self.output = nn.Linear(single_dim, single_dim)

    def forward(self, s, z, mask):
        b, l, _ = s.shape
        q, k, v = self.qkv(self.norm(s)).chunk(3, -1)
        reshape = lambda t: t.view(b, l, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = map(reshape, (q, k, v))
        logits = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.pair_bias(z).permute(0, 3, 1, 2)
        pair_mask = mask[:, None, :, None] & mask[:, None, None, :]
        attn = torch.softmax(logits.masked_fill(~pair_mask, -1e4), dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v).transpose(1, 2).reshape(b, l, -1)
        return s + self.output(out) * mask[..., None]


class TriangleMultiplication(nn.Module):
    """Outgoing and incoming O(L^3) pair updates, heavily width-reduced."""
    def __init__(self, pair_dim: int):
        super().__init__()
        hidden = max(16, pair_dim // 2)
        self.norm = nn.LayerNorm(pair_dim)
        self.a_out = nn.Linear(pair_dim, hidden)
        self.b_out = nn.Linear(pair_dim, hidden)
        self.a_in = nn.Linear(pair_dim, hidden)
        self.b_in = nn.Linear(pair_dim, hidden)
        self.output = nn.Linear(2 * hidden, pair_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, z, pair_mask):
        n = self.norm(z)
        # ij receives paths i->k->j in two orientations.
        outgoing = torch.einsum("bikd,bjkd->bijd", self.a_out(n), self.b_out(n))
        incoming = torch.einsum("bkid,bkjd->bijd", self.a_in(n), self.b_in(n))
        scale = math.sqrt(z.shape[1])
        update = self.output(torch.cat((outgoing, incoming), -1) / scale)
        return z + update * pair_mask[..., None]


class PairformerBlock(nn.Module):
    def __init__(self, single_dim: int, pair_dim: int, heads: int):
        super().__init__()
        self.single_attention = PairBiasedAttention(single_dim, pair_dim, heads)
        self.single_transition = Transition(single_dim)
        self.outer_a = nn.Linear(single_dim, pair_dim)
        self.outer_b = nn.Linear(single_dim, pair_dim)
        self.outer_out = nn.Linear(pair_dim, pair_dim)
        self.triangle = TriangleMultiplication(pair_dim)
        self.pair_transition = Transition(pair_dim)

    def forward(self, s, z, mask):
        pair_mask = mask[:, :, None] & mask[:, None, :]
        s = self.single_attention(s, z, mask)
        s = self.single_transition(s) * mask[..., None]
        outer = self.outer_a(s)[:, :, None] * self.outer_b(s)[:, None, :]
        z = z + self.outer_out(outer) * pair_mask[..., None]
        z = self.triangle(z, pair_mask)
        z = self.pair_transition(z) * pair_mask[..., None]
        return s, z


class PairformerTrunk(nn.Module):
    def __init__(self, single_dim: int, pair_dim: int, blocks: int, heads: int):
        super().__init__()
        self.aa_embedding = nn.Embedding(VOCAB_SIZE, single_dim)
        self.position_embedding = nn.Embedding(2048, single_dim)
        self.relpos_embedding = nn.Embedding(65, pair_dim)
        self.pair_from_single = nn.Linear(2 * single_dim, pair_dim)
        self.blocks = nn.ModuleList(
            PairformerBlock(single_dim, pair_dim, heads) for _ in range(blocks)
        )

    def forward(self, aatype, mask):
        b, l = aatype.shape
        pos = torch.arange(l, device=aatype.device)
        s = self.aa_embedding(aatype) + self.position_embedding(pos)[None]
        si = s[:, :, None, :].expand(-1, -1, l, -1)
        sj = s[:, None, :, :].expand(-1, l, -1, -1)
        rel = (pos[:, None] - pos[None, :]).clamp(-32, 32) + 32
        z = self.pair_from_single(torch.cat((si, sj), -1)) + self.relpos_embedding(rel)[None]
        for block in self.blocks:
            s, z = block(s, z, mask)
        return s, z


class FourierTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        half = dim // 2
        frequencies = torch.exp(torch.linspace(math.log(0.1), math.log(100.0), half))
        self.register_buffer("frequencies", frequencies)
        self.projection = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, sigma):
        phase = sigma.log().clamp(-10, 10)[:, None] * self.frequencies[None]
        return self.projection(torch.cat((phase.sin(), phase.cos()), -1))


class AtomDiffusionBlock(nn.Module):
    """Atom attention plus scalar-weighted relative vectors (E(3)-equivariant)."""
    def __init__(self, atom_dim: int, pair_dim: int, heads: int):
        super().__init__()
        assert atom_dim % heads == 0
        self.heads, self.head_dim = heads, atom_dim // heads
        self.norm = nn.LayerNorm(atom_dim)
        self.qkv = nn.Linear(atom_dim, 3 * atom_dim, bias=False)
        self.pair_bias = nn.Linear(pair_dim, heads, bias=False)
        self.distance_bias = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, heads))
        self.output = nn.Linear(atom_dim, atom_dim)
        self.transition = Transition(atom_dim)
        self.coord_scale = nn.Parameter(torch.full((heads,), 0.01))

    def forward(self, h, x, pair, atom_mask):
        b, m, _ = h.shape
        q, k, v = self.qkv(self.norm(h)).chunk(3, -1)
        reshape = lambda t: t.view(b, m, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = map(reshape, (q, k, v))
        delta = x[:, :, None] - x[:, None, :]
        distance = delta.square().sum(-1).add(1e-8).sqrt()
        centers = torch.linspace(0, 20, 16, device=x.device, dtype=x.dtype)
        rbf = torch.exp(-0.5 * ((distance[..., None] - centers) / 1.5).square())
        logits = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.head_dim)
        logits = logits + self.pair_bias(pair).permute(0, 3, 1, 2)
        logits = logits + self.distance_bias(rbf).permute(0, 3, 1, 2)
        valid = atom_mask[:, None, :, None] & atom_mask[:, None, None, :]
        attn = torch.softmax(logits.masked_fill(~valid, -1e4), -1)
        feature_update = torch.einsum("bhij,bhjd->bhid", attn, v)
        feature_update = feature_update.transpose(1, 2).reshape(b, m, -1)
        h = self.transition(h + self.output(feature_update) * atom_mask[..., None])
        # Unit vectors prevent coordinate magnitude from exploding at high noise.
        unit = -delta / distance[..., None].clamp_min(0.1)
        coord_update = torch.einsum("bhij,bijc,h->bic", attn, unit, self.coord_scale)
        x = (x + coord_update) * atom_mask[..., None]
        return h, x


class DiffusionModule(nn.Module):
    def __init__(self, single_dim: int, pair_dim: int, atom_dim: int,
                 blocks: int, heads: int):
        super().__init__()
        self.atom_embedding = nn.Embedding(len(ATOM_NAMES), atom_dim)
        self.single_projection = nn.Linear(single_dim, atom_dim)
        self.coord_projection = nn.Linear(3, atom_dim)
        self.time_embedding = FourierTimeEmbedding(atom_dim)
        self.blocks = nn.ModuleList(
            AtomDiffusionBlock(atom_dim, pair_dim, heads) for _ in range(blocks)
        )
        self.confidence = nn.Sequential(nn.LayerNorm(atom_dim), nn.Linear(atom_dim, 50))

    def forward(self, noisy_coords, sigma, s, z, atom_mask):
        b, l, a, _ = noisy_coords.shape
        m = l * a
        x = noisy_coords.reshape(b, m, 3)
        flat_mask = atom_mask.reshape(b, m)
        atom_ids = torch.arange(a, device=x.device).repeat(l)
        h = self.single_projection(s).repeat_interleave(a, 1)
        h = h + self.atom_embedding(atom_ids)[None] + self.coord_projection(x)
        h = h + self.time_embedding(sigma)[:, None]
        pair = z.repeat_interleave(a, 1).repeat_interleave(a, 2)
        for block in self.blocks:
            h, x = block(h, x, pair, flat_mask)
        x = x.reshape(b, l, a, 3)
        ca_h = h.reshape(b, l, a, -1)[:, :, 1]
        return x, self.confidence(ca_h)


class MiniAF3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.trunk = PairformerTrunk(cfg.single_dim, cfg.pair_dim,
                                    cfg.trunk_blocks, cfg.trunk_heads)
        self.diffusion = DiffusionModule(cfg.single_dim, cfg.pair_dim, cfg.atom_dim,
                                         cfg.diffusion_blocks, cfg.diffusion_heads)
        self.distogram = nn.Sequential(nn.LayerNorm(cfg.pair_dim),
                                      nn.Linear(cfg.pair_dim, cfg.dist_bins))
        self.dist_bins = cfg.dist_bins

    def encode(self, aatype, residue_mask):
        s, z = self.trunk(aatype, residue_mask)
        return s, z, self.distogram(z)

    def denoise(self, noisy_coords, sigma, encoded, atom_mask):
        s, z = encoded
        # EDM preconditioning keeps network inputs/outputs near unit scale across
        # noise levels. sigma_data is fixed to a protein-sized 10 Angstrom scale.
        sigma_data = 10.0
        c_in = 1.0 / torch.sqrt(sigma.square() + sigma_data ** 2)
        c_skip = sigma_data ** 2 / (sigma.square() + sigma_data ** 2)
        c_out = sigma * sigma_data / torch.sqrt(sigma.square() + sigma_data ** 2)
        raw, confidence = self.diffusion(
            noisy_coords * c_in[:, None, None, None], sigma, s, z, atom_mask
        )
        denoised = (c_skip[:, None, None, None] * noisy_coords +
                    c_out[:, None, None, None] * raw)
        return denoised * atom_mask[..., None], confidence

    def forward(self, aatype, residue_mask, noisy_coords, sigma, atom_mask):
        s, z, distogram = self.encode(aatype, residue_mask)
        denoised, confidence = self.denoise(noisy_coords, sigma, (s, z), atom_mask)
        return {"denoised": denoised, "distogram": distogram, "confidence": confidence}
