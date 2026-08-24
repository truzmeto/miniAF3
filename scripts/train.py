#!/usr/bin/env python3
"""Single-GPU mixed-precision training with accumulation, EMA, and resume."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from miniaf3.config import load_config
from miniaf3.data import ProteinDataset
from miniaf3.ema import EMA
from miniaf3.geometry import augment_coordinates, center_coordinates
from miniaf3.losses import compute_losses, sample_sigma
from miniaf3.model import MiniAF3


def infinite(loader):
    while True:
        yield from loader


def lr_scale(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a100.yaml")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg, raw_cfg = load_config(args.config)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if not torch.cuda.is_available():
        print("warning: CUDA unavailable; this is practical only for smoke configurations")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = ProteinDataset(cfg.data.manifest, "train", cfg.data.crop_size, True)
    val_data = ProteinDataset(cfg.data.manifest, "val", cfg.data.crop_size, False)
    loader_args = dict(batch_size=cfg.training.batch_size,
                       num_workers=cfg.training.num_workers,
                       pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_data, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)

    model = MiniAF3(cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate,
                                  weight_decay=cfg.training.weight_decay, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_scale(step, cfg.training.warmup_steps, cfg.training.max_steps)
    )
    ema = EMA(model, cfg.training.ema_decay)
    dist_bins = cfg.model.dist_bins
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        ema.load_state_dict(checkpoint["ema"])
        start_step = checkpoint["step"] + 1
    if cfg.training.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    precision = cfg.training.precision
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    amp = (torch.autocast(device_type="cuda", dtype=amp_dtype)
           if device.type == "cuda" and precision in ("bf16", "fp16")
           else contextlib.nullcontext())
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    output_dir = Path(cfg.training.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2))
    iterator = infinite(train_loader)

    def batch_loss(batch):
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        true = augment_coordinates(batch["coords"], batch["atom_mask"])
        sigma = sample_sigma(true.shape[0], cfg.loss.sigma_min, cfg.loss.sigma_max, device)
        noise = center_coordinates(torch.randn_like(true), batch["atom_mask"])
        noisy = true + sigma[:, None, None, None] * noise
        outputs = model(batch["aatype"], batch["residue_mask"], noisy, sigma,
                        batch["atom_mask"])
        return compute_losses(outputs, true, noisy, sigma, batch["atom_mask"],
                              batch["residue_mask"], cfg.loss, dist_bins)

    def save_checkpoint(step):
        base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        state = {"step": step, "model": base_model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "ema": ema.state_dict(), "config": raw_cfg}
        torch.save(state, output_dir / f"step_{step:07d}.pt")
        torch.save(state, output_dir / "latest.pt")

    for step in range(start_step, cfg.training.max_steps):
        model.train(); optimizer.zero_grad(set_to_none=True)
        totals = {}
        for _ in range(cfg.training.grad_accum):
            with amp:
                loss, metrics = batch_loss(next(iterator))
                loss = loss / cfg.training.grad_accum
            scaler.scale(loss).backward()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value.item() / cfg.training.grad_accum
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        ema.update(model._orig_mod if hasattr(model, "_orig_mod") else model)
        if step % cfg.training.log_every == 0:
            print(json.dumps({"step": step, "lr": scheduler.get_last_lr()[0], **totals}), flush=True)
        if step > 0 and step % cfg.training.val_every == 0:
            model.eval()
            val_totals = {}
            val_examples = 0
            with torch.no_grad(), amp:
                for batch in val_loader:
                    _, metrics = batch_loss(batch)
                    batch_size = batch["aatype"].shape[0]
                    val_examples += batch_size
                    for key, value in metrics.items():
                        val_totals[key] = val_totals.get(key, 0.0) + value.item() * batch_size
            print(json.dumps({"step": step, **{
                f"val_{key}": value / val_examples for key, value in val_totals.items()
            }}))
        if step > 0 and step % cfg.training.save_every == 0:
            save_checkpoint(step)
    if cfg.training.max_steps > start_step:
        save_checkpoint(cfg.training.max_steps - 1)


if __name__ == "__main__":
    main()
