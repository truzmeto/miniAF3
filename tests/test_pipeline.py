import json
from types import SimpleNamespace
import numpy as np
import torch

from miniaf3.data import ProteinDataset
from miniaf3.geometry import random_rotation
from miniaf3.losses import backbone_bond_loss
from miniaf3.model import MiniAF3
from miniaf3.pdbio import write_backbone_pdb


def model_config():
    return SimpleNamespace(single_dim=32, pair_dim=16, trunk_blocks=1,
                           trunk_heads=4, atom_dim=32, diffusion_blocks=1,
                           diffusion_heads=4, dist_bins=16)


def test_rotation_is_proper():
    rotation = random_rotation(16, torch.device("cpu"))
    identity = torch.einsum("bij,bkj->bik", rotation, rotation)
    torch.testing.assert_close(identity, torch.eye(3).expand_as(identity), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.det(rotation), torch.ones(16), atol=1e-5, rtol=1e-5)


def test_model_shapes_and_backward():
    model = MiniAF3(model_config())
    b, l, a = 2, 8, 4
    aa = torch.randint(0, 20, (b, l))
    residue_mask = torch.ones(b, l, dtype=torch.bool)
    atom_mask = torch.ones(b, l, a, dtype=torch.bool)
    coords = torch.randn(b, l, a, 3)
    sigma = torch.tensor([1.0, 10.0])
    out = model(aa, residue_mask, coords, sigma, atom_mask)
    assert out["denoised"].shape == (b, l, a, 3)
    assert out["distogram"].shape == (b, l, l, 16)
    assert out["confidence"].shape == (b, l, 50)
    sum(value.float().mean() for value in out.values()).backward()
    assert any(p.grad is not None for p in model.parameters())


def test_pdb_writer(tmp_path):
    output = tmp_path / "x.pdb"
    write_backbone_pdb(output, "x", "AC", np.zeros((2, 4, 3)), np.array([10., 20.]))
    text = output.read_text()
    assert text.count("ATOM") == 8
    assert text.endswith("END\n")


def test_bond_loss_handles_missing_atoms():
    coords = torch.zeros(1, 3, 4, 3)
    mask = torch.zeros(1, 3, 4, dtype=torch.bool)
    mask[:, :, 1] = True  # CA-only fragments occur in imperfect public structures.
    assert torch.isfinite(backbone_bond_loss(coords, mask))


def test_validation_uses_deterministic_windows_covering_full_chain(tmp_path):
    structures = tmp_path / "structures"
    structures.mkdir()
    np.savez(
        structures / "chain.npz",
        aatype=np.arange(10, dtype=np.int16),
        coords=np.zeros((10, 4, 3), dtype=np.float32),
        atom_mask=np.ones((10, 4), dtype=np.bool_),
    )
    record = {"name": "chain", "path": "structures/chain.npz",
              "length": 10, "split": "val"}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(record) + "\n")

    dataset = ProteinDataset(manifest, "val", crop_size=4, random_crop=False)

    assert len(dataset) == 3
    assert [item["aatype"].tolist() for item in dataset] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [6, 7, 8, 9],
    ]
