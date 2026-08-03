# MiniAF3: a small MSA-free folding research pipeline

MiniAF3 is an educational PyTorch implementation of a **protein-only,
backbone-only, AlphaFold-3-inspired** model. It contains a complete path from
public structures to a trained checkpoint and FASTA-to-PDB sampling. It is
designed to fit one A100, not to reproduce AlphaFold 3 accuracy.

The important distinction is “inspired by.” Real AlphaFold 3 handles proteins,
nucleic acids, ligands, ions, modified residues, templates, MSAs, stereochemistry,
recycling, and many carefully tuned losses and data filters. This repository uses
one residue token and four atoms (`N`, `CA`, `C`, `O`) for monomer chains.

## Is folding possible without an MSA?

Yes. A model can map one sequence to structure without constructing an MSA;
[ESMFold](https://pubmed.ncbi.nlm.nih.gov/36927031/) and
[OmegaFold](https://www.biorxiv.org/content/10.1101/2022.07.21.500999v1) are
published examples. But they compensate with representations learned from very
large sequence corpora. This mini model has neither an MSA nor a pretrained
protein language model, so 10K structures are enough to learn geometry and common
fold motifs, **not** enough for robust blind folding. Expect memorized/local
structure and poor performance on novel folds. A strong next experiment is to
replace `aa_embedding` with frozen ESM-2 embeddings.

AlphaFold 3 itself still accepts MSA/template features. The architectural ideas
used here come from the [AlphaFold 3 paper](https://www.nature.com/articles/s41586-024-07487-w)
and the [official inference code](https://github.com/google-deepmind/alphafold3),
but this code was written independently and is much smaller.

## Pipeline

```text
CATH-S40 PDB files -> parse/filter chains -> compressed NPZ + JSONL manifest
       -> random fixed-size crops -> sequence/pair Pairformer trunk
       -> add coordinate noise -> equivariant atom denoiser
       -> coordinate + distogram + confidence losses -> EMA checkpoint
       -> FASTA + Gaussian coordinates -> 40 Heun steps -> backbone PDB
```

### 1. Environment

Use Python 3.10+ and a recent CUDA build of PyTorch:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[dev]'
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

PyTorch wheels are platform-specific. If the generic command does not select a
CUDA wheel, install the wheel recommended by the
[official PyTorch selector](https://pytorch.org/get-started/locally/) first, then
run `pip install -e '.[dev]'`.

### 2. Build a ~10K real-structure dataset

[CATH S40](https://download.cathdb.info/cath/releases/latest-release/non-redundant-data-sets/)
clusters domains at no more than 40% sequence identity, making it much safer than
a random PDB-entry split. The archive is about 818 MB compressed.

```bash
python scripts/download_cath.py --output data/raw/cath_s40
python scripts/prepare_data.py \
  --input data/raw/cath_s40 \
  --output data/processed \
  --limit 10000 \
  --min-length 20 \
  --max-length 1024
```

`prepare_data.py` reads the first model and emits each valid protein chain/domain
as one example. It removes hetero residues, maps selenomethionine to methionine,
requires CA, keeps masks for missing backbone atoms, and creates a deterministic
90/5/5 train/validation/test split. CATH S40 reduces but does not prove absence of
train/test structural similarity. For publishable evaluation, split by CATH
topology or by release date and audit homologs.

To test code without the download (never use these helices for real results):

```bash
python scripts/make_synthetic_data.py --output data/processed --count 30
```

### 3. Train

First verify the entire loop:

```bash
python scripts/train.py --config configs/smoke.yaml
```

Then launch the A100 configuration:

```bash
python scripts/train.py --config configs/a100.yaml
# Resume after interruption:
python scripts/train.py --config configs/a100.yaml --resume runs/a100/latest.pt
```

`configs/a100.yaml` starts with crop 192, batch 2, eight-step gradient
accumulation, BF16, gradient clipping, cosine decay, and EMA weights. This is a
starting configuration—not a memory guarantee for every PyTorch/CUDA version.
Reduce `crop_size` first on OOM; pair triangle work scales cubically. On an 80 GB
A100, try crop 256 or batch 4 after measuring. The effective batch in the supplied
config is 16 crops. A serious run should sample length buckets rather than padding
all chains to one crop size.

### 4. What one training step does

1. `ProteinDataset` loads a chain, takes a random contiguous crop, and pads masks.
2. `augment_coordinates` centers and randomly rotates the target. This prevents
   the model from learning a preferred laboratory frame.
3. A log-uniform `sigma` is sampled and Gaussian noise is added to coordinates.
4. `PairformerTrunk` embeds amino acids and relative sequence positions into:
   a single tensor `[B,L,Cs]` and pair tensor `[B,L,L,Cz]`.
5. Each trunk block performs pair-biased sequence attention, an outer-product pair
   update, outgoing/incoming triangular multiplication, and MLP transitions.
6. `DiffusionModule` expands residues to four atom nodes. Attention uses learned
   residue-pair bias plus an RBF encoding of noisy distances. Coordinate updates
   are scalar-weighted relative unit vectors. Coordinates are explicitly centered
   to remove translation, and rotations of the input rotate the prediction.
7. EDM-style input/output preconditioning stabilizes the large range of noise.
8. The main loss regresses clean coordinates. Auxiliary pair-distance bins teach
   global geometry, standard backbone-bond restraints discourage broken chains,
   and 50 confidence bins learn an approximate per-residue lDDT target. AdamW
   updates the live weights; EMA weights are saved for sampling.

### 5. Predict from one sequence—no MSA search

```bash
cat > example.fasta <<'EOF'
>toy
MKTAYIAKQRQISFVKSHFSRQDILDLWQ
EOF
python scripts/predict.py \
  --config configs/a100.yaml \
  --checkpoint runs/a100/latest.pt \
  --fasta example.fasta \
  --output prediction.pdb \
  --steps 40
```

Sampling begins from Gaussian atom coordinates and follows a decreasing Karras
noise schedule with second-order Heun correction. B-factors in the PDB contain
predicted lDDT (0–100). They are learned calibration outputs, not experimental
uncertainty, and will be unreliable until the model itself is useful.

## Code map

- `src/miniaf3/prepare.py` — PDB/mmCIF parsing and dataset manifests.
- `src/miniaf3/data.py` — cropping, padding, and masks.
- `src/miniaf3/model.py` — Pairformer-like trunk and equivariant atom denoiser.
- `src/miniaf3/losses.py` — diffusion, distogram, and confidence objectives.
- `src/miniaf3/diffusion.py` — iterative coordinate sampler.
- `scripts/train.py` — single-GPU optimizer, BF16, accumulation, EMA, checkpointing.
- `scripts/predict.py` — MSA-free FASTA inference and PDB output.

## Important limitations and useful upgrades

- **Backbone only:** add side-chain atom masks, residue-specific atom layouts,
  bond/chirality violation losses, and symmetry-aware naming.
- **No recycling/templates/MSA:** add recycling for iterative refinement; add an
  optional pretrained protein language model before considering raw MSAs.
- **Tiny data:** use all of PDB with strict release-date and sequence-cluster splits.
- **No physical relaxation:** generated bonds can be invalid. Add bond/angle losses
  and OpenMM relaxation before visualization, never before reporting raw metrics.
- **Confidence is approximate:** evaluate TM-score, aligned RMSD, lDDT, clash rate,
  bond violations, and calibration on a held-out structural split.
- **Not experimentally validated:** do not use predictions as evidence for medical,
  safety-critical, or wet-lab decisions without independent validation.

Run the tests with `pytest -q`. They check rotations, model shapes/backpropagation,
and PDB serialization; the smoke config checks the integrated optimizer pipeline.
