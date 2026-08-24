# mini_AF3 Pipeline: Complete Technical Explanation

## What mini_AF3 actually is

mini_AF3 is a compact, educational, protein-folding system inspired by AlphaFold 3. Given a single protein sequence, it generates one possible 3D backbone structure using coordinate diffusion.

The primary supervised label is the experimentally observed Cartesian coordinate tensor:

$$
x_0 \in \mathbb{R}^{L \times 4 \times 3}.
$$

For every residue, the four predicted atoms are:

$$
(N,\ C_\alpha,\ C,\ O).
$$

Therefore, describing the label as a 3D XYZ structure is correct. However, the complete supervision also includes atom-validity masks and automatically derived distance, confidence, and bond-length targets.

This is not a small reproduction of the complete AlphaFold 3 model. It retains three main ideas:

- single and pair representations;
- triangular processing of pair information;
- direct coordinate generation through diffusion.

Real AlphaFold 3 predicts general biomolecular complexes, uses richer chemical inputs, MSA and template processing, recycling, 48 Pairformer blocks, all-atom diffusion, and substantially more elaborate training. The AF3 paper describes its pair representation as having 128 channels and its single representation as having 384 channels, processed by 48 Pairformer blocks. It directly predicts raw all-atom coordinates with diffusion.

Primary references:

- [AlphaFold 3 paper](https://www.nature.com/articles/s41586-024-07487-w)
- [Official AlphaFold 3 inference repository](https://github.com/google-deepmind/alphafold3)

## End-to-end pipeline

```text
CATH-S40 PDB/mmCIF structures
        |
        v
Extract monomer chains and N/CA/C/O coordinates
        |
        v
NPZ examples:
    sequence [L]
    coordinates [L,4,3]
    atom mask [L,4]
        |
        v
Random crop + padding
        |
        v
Center and randomly rotate coordinates
        |
        v
Sample noise scale sigma and create x_sigma = x_0 + sigma * epsilon
        |
        |-- Sequence -> Pairformer trunk -> single/pair representations
        |
        `-- Noisy XYZ + trunk representations -> diffusion denoiser
                                       |
                                       v
                         Predicted clean XYZ coordinates
                         distogram logits
                         confidence logits
                                       |
                                       v
                     Weighted losses -> AdamW -> EMA checkpoint
                                       |
                                       v
Inference:
Gaussian XYZ -> repeated Heun denoising -> backbone PDB
```

The central implementation is in [`src/miniaf3/model.py`](src/miniaf3/model.py), training is in [`scripts/train.py`](scripts/train.py), and sampling is in [`src/miniaf3/diffusion.py`](src/miniaf3/diffusion.py).

---

## 1. Input information and representations

### Structural training data

The intended real dataset is CATH-S40: protein domains clustered at no more than approximately 40% sequence identity. This reduces trivial sequence redundancy, although it does not guarantee structurally independent train and test sets.

For each PDB or mmCIF file, [`src/miniaf3/prepare.py`](src/miniaf3/prepare.py) does the following:

- reads only the first structural model;
- processes each chain independently;
- removes water, ligands, ions, and most hetero-residues;
- converts selenomethionine, `MSE`, to methionine;
- maps unknown amino acids to `X`;
- keeps only residues containing a `CA` atom;
- extracts `N`, `CA`, `C`, and `O` coordinates;
- records missing atoms in a mask;
- accepts chain lengths between 20 and 1,024 by default;
- assigns examples to deterministic 90/5/5 train, validation, and test splits.

Each processed example contains:

| Tensor | Shape | Meaning |
|---|---:|---|
| `aatype` | `[L]` | Integer amino-acid identities |
| `coords` | `[L,4,3]` | Backbone XYZ coordinates in angstroms |
| `atom_mask` | `[L,4]` | Which backbone atoms exist |
| `residue_mask` | `[L]` | Real residue versus padding |

The vocabulary is the 20 standard amino acids, `X`, and a padding token: 22 indices in total. See [`src/miniaf3/constants.py`](src/miniaf3/constants.py).

One implementation caveat is that the parser's module documentation says chains are split at sequence or coordinate gaps, but the current code does not perform that splitting. A residue without `CA` is simply omitted. Consequently, residues on opposite sides of a gap can become adjacent in the stored array and receive an inappropriate peptide-bond restraint.

### Cropping and padding

The configured A100 crop length is 192 residues.

- A longer training chain receives a random contiguous crop.
- A shorter chain is zero-padded.
- Longer validation chains are expanded into deterministic crops that cover the full chain.
- Padding amino acids use the dedicated padding token.
- Masks prevent most padded coordinates and features from entering losses.

Cropping is needed because pair representations consume $O(L^2)$ memory and triangular pair operations consume approximately $O(L^3)$ compute.

The dataset implementation is in [`src/miniaf3/data.py`](src/miniaf3/data.py).

### Coordinate augmentation

Before adding diffusion noise, the true coordinates are:

1. centered at their masked atomic centroid;
2. multiplied by a random proper 3D rotation.

This removes the arbitrary experimental coordinate frame. A protein rotated in the laboratory is still the same protein.

The code does not randomly translate coordinates: it explicitly removes translation by centering them. See [`src/miniaf3/geometry.py`](src/miniaf3/geometry.py).

### What is deliberately absent

mini_AF3 has no:

- MSA or coevolution features;
- templates;
- pretrained protein-language-model embeddings;
- ligand or nucleic-acid inputs;
- multiple chains or chain identifiers;
- side-chain atoms;
- bond graph or chemical-element features;
- recycling;
- experimental metadata.

Real AF3 can build paired and unpaired MSAs and use templates, and it supports proteins, DNA, RNA, ligands, ions, and modified residues. See the [official AF3 input documentation](https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md).

This absence matters scientifically. Sequence-to-structure prediction is underdetermined, and MSAs provide powerful evolutionary evidence about contacting residues. mini_AF3 must learn everything from approximately 10,000 structures and raw amino-acid identities, so it should not be expected to generalize like AF3.

---

## 2. Architecture

The A100 configuration has approximately 10.0 million parameters:

- Pairformer trunk: 6.29 million;
- diffusion module: 3.70 million;
- distogram head: 0.006 million.

The configuration is in [`configs/a100.yaml`](configs/a100.yaml).

### Single representation

The single representation is:

$$
s \in \mathbb{R}^{B \times L \times 256}.
$$

It is initialized as:

$$
s_i = E_{\mathrm{AA}}(a_i) + E_{\mathrm{position}}(i).
$$

Every residue therefore receives:

- a learned amino-acid embedding;
- a learned absolute-position embedding.

The position table contains 2,048 entries.

The single representation stores residue-local context: identity, position, and information accumulated from attention over the rest of the sequence.

### Pair representation

The pair representation is:

$$
z \in \mathbb{R}^{B \times L \times L \times 96}.
$$

For residues $i,j$, initialization is:

$$
z_{ij} = W[s_i \Vert s_j] + E_{\mathrm{relpos}} \left(clip(i-j,-32,32 ) \right).
$$

It represents a learned relationship for every ordered residue pair. Initially that relationship is based on residue identities and sequence separation; later it develops structural information such as likely contacts and relative geometry.

### Six Pairformer-like blocks

Each block performs the following operations.

#### 1. Pair-biased sequence attention

Standard multi-head attention is applied to $s$, but every attention logit receives a bias derived from $z_{ij}$. The pair representation therefore tells residue $i$ how strongly it should attend to residue $j$.

#### 2. Single transition

A LayerNorm-MLP-residual block updates each residue independently.

#### 3. Outer-product-like pair update

Projected versions of $s_i$ and $s_j$ are multiplied elementwise and projected into the pair representation. This allows updated sequence information to create new pair features.

#### 4. Outgoing and incoming triangle multiplication

Pair $ij$ is updated through intermediate residues $k$. Conceptually, if the network understands the relationships between $i$ and $k$, and between $k$ and $j$, it can infer something about $i$ and $j$.

Triangle communication is useful because molecular geometry is intrinsically relational. Contacts cannot be inferred consistently by reasoning about every pair in isolation.

The triangle output projection is initialized to zero, making every block initially close to an identity mapping. This stabilizes training because deep residual branches do not inject large random triangle updates at initialization.

#### 5. Pair transition

Another LayerNorm-MLP-residual update processes each pair independently.

This architecture is substantially smaller than AF3's Pairformer and is only Pairformer-like. It omits triangle attention and several gating and conditioning mechanisms found in larger AlphaFold architectures.

### Distogram head

After the trunk:

$$
\mathrm{distogram\ logits}_{ij} = W LayerNorm(z_{ij})
$$

produces 64 logits for every residue pair.

The bins encode true `CA-CA` distances using boundaries from 2 to 32 angstroms. The distogram is an auxiliary structural prediction: it forces the trunk to learn global geometry before the coordinate decoder.

---

## 3. Diffusion

### What diffusion is solving

Instead of predicting a structure in one deterministic pass, the model learns to reverse coordinate corruption.

Training constructs:

$$
x_\sigma = x_0 + \sigma\epsilon,
\qquad
\epsilon \sim \mathcal{N}(0,I).
$$

Here:

- $x_0$ is the true centered and rotated backbone;
- $\sigma$ is the noise magnitude;
- $x_\sigma$ is a noisy version of the structure.

The network receives $x_\sigma$, $\sigma$, and the sequence-derived trunk representations, and learns:

$$
D_\theta(x_\sigma,\sigma,s,z) \approx x_0.
$$

At small $\sigma$, it learns local refinement: bond geometry and small coordinate corrections. At large $\sigma$, most geometry has disappeared, so it must reconstruct overall fold-scale organization from sequence conditioning.

This multiscale behavior is a central AF3 idea. Real AF3 also trains on noised atomic coordinates and iteratively denoises random coordinates at inference.

### Where diffusion operates

Diffusion operates after the Pairformer trunk.

The trunk is run once to calculate the sequence-conditioned $s$ and $z$ representations. During inference, these representations are cached and reused at every denoising step.

The diffusion module expands every residue into four atom nodes:

$$
M = 4L.
$$

Each atom receives:

- its residue's projected single representation;
- an atom-type embedding: N, CA, C, or O;
- a linear projection of its current noisy XYZ coordinate;
- a Fourier embedding of $\log\sigma$.

The residue pair representation is expanded from `[L,L]` to `[4L,4L]`, so every atom pair associated with residues $i,j$ receives the corresponding $z_{ij}$.

### Atom diffusion blocks

The A100 model uses eight atom blocks.

Each block computes atom attention using three contributions:

$$
\ell_{ij}^{(h)} = \frac{q_i^{(h)} \cdot k_j^{(h)}}{\sqrt d}
+ b_h(z_{r(i),r(j)}) + b_h^{\mathrm{distance}}\left(RBF(\lVert x_i-x_j\rVert)\right).
$$


Atom $i$ therefore attends to atom $j$ according to:

- learned atom features;
- the trunk's residue-pair belief;
- the current noisy spatial distance.

Distances are encoded with 16 radial-basis functions centered between 0 and 20 angstroms.

Attention updates atom features, while coordinates are updated using relative unit vectors:

$$
x_i' = x_i + \sum_{h,j} a_{ij}^{(h)} \alpha_h \frac{x_j - x_i}{ \lVert x_j - x_i \rVert}.
$$

The learned $\alpha_h$ values start at 0.01, keeping initial coordinate changes small. Unit vectors prevent large noisy separations from creating proportionally enormous updates.

### EDM preconditioning

The model uses Elucidated Diffusion Model-style preconditioning with $\sigma_{\mathrm{data}}=10$ angstroms:

$$
c_{\mathrm{in}}
=
\frac{1}{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}},
$$

$$
c_{\mathrm{skip}}
=
\frac{\sigma_{\mathrm{data}}^2}
{\sigma^2+\sigma_{\mathrm{data}}^2},
$$

$$
c_{\mathrm{out}}
=
\frac{\sigma\sigma_{\mathrm{data}}}
{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}}.
$$

The final prediction is:

$$
D_\theta(x,\sigma)
=
c_{\mathrm{skip}}x
+ c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x,\sigma,s,z).
$$

At low noise, the skip path preserves most of the input coordinates. At high noise, the learned network contributes more heavily. Preconditioning also keeps network input and output magnitudes better behaved across $\sigma=0.05$ to $80$.

One maintenance issue is that `sigma_data=10.0` is hardcoded in the model while also appearing in the loss configuration. Those values must remain synchronized manually.

### Is it exactly rotation-equivariant?

Not quite.

The relative-vector coordinate update itself is rotation-equivariant. However, atom features include a generic learned linear projection of absolute XYZ coordinates. Those coordinate-dependent features alter attention weights under rotation, so the complete network is not mathematically E(3)-equivariant.

The model instead learns approximate rotational behavior through random-rotation augmentation. This is closer in spirit to AF3 than the `E(3)-equivariant` class comment suggests: the AF3 authors explicitly report omitting architectural rotation and translation equivariance and relying on augmentation. The mini model removes translation through centering.

### Inference sampler

Inference begins from:

$$
x_{\sigma_{\max}}
\sim
\mathcal{N}(0,\sigma_{\max}^2I),
\qquad \sigma_{\max}=80.
$$

It follows a 40-step Karras schedule with $\rho=7$, ending at $\sigma=0$.

At every step:

$$
d_i = \frac{x_i-D_\theta(x_i,\sigma_i)}{\sigma_i}.
$$

An Euler proposal is made, followed, except at the final step, by a second denoiser evaluation and Heun correction:

$$
x_{i+1}
=
x_i
+ (\sigma_{i+1}-\sigma_i)
\frac{d_i+d_{i+1}}{2}.
$$

Heun's method is second-order and normally produces better trajectories than a single Euler evaluation. Coordinates are recentered after every step to prevent global translation drift.

---

## 4. Optimization, training tricks, and losses

### Noise sampling

Training samples $\sigma$ log-uniformly:

$$
\sigma
=
\sigma_{\min}
\left(\frac{\sigma_{\max}}{\sigma_{\min}}\right)^u,
\qquad u \sim U(0,1).
$$

Log-uniform sampling gives similar exposure to each order of magnitude instead of overrepresenting the numerically large high-noise interval.

Each optimizer microbatch sees a newly rotated structure, new Gaussian noise, and a new noise scale.

### Total loss

The configured total objective is:

$$
\mathcal{L}
=
1.0\mathcal{L}_{\mathrm{diff}}
+0.1\mathcal{L}_{\mathrm{dist}}
+0.01\mathcal{L}_{\mathrm{conf}}
+0.1\mathcal{L}_{\mathrm{bond}}.
$$

The loss implementation is in [`src/miniaf3/losses.py`](src/miniaf3/losses.py).

### Coordinate diffusion loss

The basic error is masked squared Cartesian error:

$$
e_b
=
\frac{
\sum_{i,a}m_{ia}\lVert\hat{x}_{ia}-x_{ia}\rVert_2^2
}{
\sum_{i,a}m_{ia}
}.
$$

It is then noise-weighted:

$$
w(\sigma)
=
\min\left(
\frac{\sigma^2+\sigma_{\mathrm{data}}^2}
{(\sigma\sigma_{\mathrm{data}})^2},
10
\right).
$$

$$
\mathcal{L}_{\mathrm{diff}}
=
\mathbb{E}_b[w(\sigma_b)e_b].
$$

Without reweighting, high-noise cases can dominate because their raw errors are much larger. The upper bound of 10 prevents rare, extremely small-noise samples from generating excessive gradients.

There is no RMSD alignment in this loss. That is appropriate because the noisy coordinates and target are expressed in the same randomly selected frame.

### Distogram loss

True `CA-CA` distances are discretized into 64 bins, followed by cross-entropy over every valid residue pair.

This provides a direct learning signal to the pair trunk and is independent of sampled diffusion noise.

The current implementation includes diagonal pairs and both $ij$ and $ji$, so some redundant or easy examples contribute to this objective.

### Confidence loss

The code calculates an approximate per-residue lDDT-CA score by comparing predicted and true pair distances.

For true neighbors within 15 angstroms, it evaluates whether errors are below:

$$
0.5,\ 1,\ 2,\ 4\ \text{angstroms}.
$$

The resulting value in $[0,1]$ is quantized into 50 classes. The diffusion module predicts 50 confidence logits for each residue's `CA` atom.

The target is detached, preventing confidence supervision from directly optimizing coordinates. Confidence-loss gradients can nevertheless update shared diffusion features.

This is much simpler than original AF3 confidence training. Real AF3 produces richer atom-level and pairwise confidence outputs, while mini_AF3 only estimates approximate per-residue lDDT.

### Backbone bond loss

Smooth-L1 penalties enforce approximate bond lengths:

- `N-CA`: 1.46 angstroms;
- `CA-C`: 1.53 angstroms;
- `C-O`: 1.24 angstroms;
- peptide `C(i)-N(i+1)`: 1.33 angstroms.

Masks make the loss safe when atoms are missing.

There are no explicit penalties for:

- bond angles;
- dihedral angles;
- chirality;
- steric clashes;
- Ramachandran validity;
- chain breaks;
- side-chain chemistry.

Unlike mini_AF3, real AF3 largely avoids explicit stereochemical violation losses because its all-atom multiscale diffusion model learns local chemistry from vastly richer data.

### Optimizer and stability tricks

The A100 configuration uses:

- AdamW;
- learning rate $2\times10^{-4}$;
- betas `(0.9, 0.95)`;
- weight decay `0.01`;
- 2,000-step linear warmup;
- cosine decay to 10% of the starting learning rate;
- BF16 automatic mixed precision;
- gradient-norm clipping at 1.0;
- batch size 2;
- eight gradient-accumulation microbatches;
- effective batch size 16 crops;
- `torch.compile`;
- EMA decay `0.999`;
- 200,000 optimizer steps.

EMA maintains:

$$
\theta_{\mathrm{EMA}}
\leftarrow
0.999\theta_{\mathrm{EMA}}
+0.001\theta.
$$

Inference loads EMA parameters, which generally generate more stable samples than rapidly fluctuating live training weights. The EMA implementation is in [`src/miniaf3/ema.py`](src/miniaf3/ema.py).

Checkpoints contain the model, optimizer, scheduler, EMA, configuration, and step. They do not save random-number-generator or dataloader state, so resumed training is not bit-for-bit reproducible.

Validation currently evaluates only one validation batch, with fresh coordinate augmentation and diffusion noise. It is therefore a noisy monitoring estimate, not a rigorous validation score.

---

## 5. Labels and outputs

### Is the label an XYZ structure?

Yes. The main label is the clean backbone XYZ structure:

$$
x_0[L,4,3].
$$

A more complete description of the training labels is:

- `coords`: clean N/CA/C/O Cartesian coordinates;
- `atom_mask`: which coordinate labels are valid;
- sequence-derived `CA-CA` distance-bin labels;
- prediction-derived approximate lDDT confidence labels;
- fixed chemical bond-length targets.

The absolute XYZ frame carries no biological meaning. The physically meaningful target is the structure modulo global rotation and translation. Augmentation exposes the model to many coordinate frames while preserving internal geometry.

### Raw neural-network outputs

One training forward pass returns:

- `denoised`: `[B,L,4,3]` clean-coordinate prediction;
- `distogram`: `[B,L,L,64]` distance-bin logits;
- `confidence`: `[B,L,50]` confidence-bin logits.

### User-facing prediction output

[`scripts/predict.py`](scripts/predict.py) accepts a single FASTA sequence, samples a backbone, and writes a PDB file containing:

- chain `A`;
- one residue per sequence position;
- `N`, `CA`, `C`, and `O` coordinates;
- predicted lDDT in the PDB B-factor column.

The 50 confidence probabilities are converted to an expected value using bin centers from 0.01 to 0.99 and multiplied by 100.

Unlike real AF3, mini_AF3 does not output:

- side chains;
- ligands or other chains;
- mmCIF;
- predicted aligned error or predicted distance error;
- ranking scores;
- several stochastic samples automatically;
- saved pair and single embeddings;
- physical relaxation.

The official AF3 inference package outputs all-atom mmCIF structures, multiple samples and seeds, ranking information, and detailed confidence files. See the [official AF3 output documentation](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md).

---

## Important practical limitations

### Generalization

The model has neither evolutionary MSA information nor a pretrained protein language model. Approximately 10,000 structures may be enough to learn local geometry and common structural motifs, but they are not enough to support reliable blind folding on arbitrary novel proteins.

### Backbone-only prediction

Only four atoms per residue are represented. The model cannot describe side-chain packing, disulfide geometry, catalytic residue orientation, ligand binding, or atom-level interfaces.

### Simplified chemistry

The bond loss only controls four distances. A structure can obtain a small bond loss while still having invalid bond angles, torsions, chirality, or steric clashes.

### Dataset split

CATH-S40 reduces close sequence redundancy but does not prove that test structures are topologically unrelated to training structures. Serious evaluation should use topology-level or release-date splits and audit homologs.

### Confidence calibration

The PDB B-factors contain learned approximate pLDDT values, not experimental uncertainty. Until the structural model is accurate and the confidence head is calibrated on a held-out set, these values should not be treated as reliable probabilities.

### Computational scaling

The main scaling bottlenecks are:

- pair tensor memory: $O(L^2C_z)$;
- triangle multiplication: approximately $O(L^3)$;
- atom attention: $O((4L)^2)$;
- expansion of residue-pair features to all atom pairs.

This is why the primary configuration uses crops of 192 residues even on an A100.

---

## Bottom line

mini_AF3 learns the conditional denoising problem:

$$
(\text{sequence},\ x_0+\sigma\epsilon,\ \sigma)
\longrightarrow x_0.
$$

The Pairformer-like trunk reasons about which residues should relate to one another. The diffusion module converts that abstract relational knowledge into explicit backbone coordinates. The coordinate loss supplies the main structural supervision; the distogram teaches global residue geometry, the bond loss adds basic chemical regularity, and the confidence head learns to estimate the model's own local accuracy.

It is a complete research pipeline, but it is not an accuracy-equivalent AF3 implementation. Its strongest value is that every major step—from structures, to noisy coordinates, to conditional denoising, to iterative sampling—is small enough to understand and modify.

## Code map

- [`src/miniaf3/prepare.py`](src/miniaf3/prepare.py): structure parsing and dataset creation.
- [`src/miniaf3/data.py`](src/miniaf3/data.py): cropping, padding, and masks.
- [`src/miniaf3/constants.py`](src/miniaf3/constants.py): amino-acid vocabulary and backbone atoms.
- [`src/miniaf3/geometry.py`](src/miniaf3/geometry.py): centering, rotation, distances, and lDDT targets.
- [`src/miniaf3/model.py`](src/miniaf3/model.py): Pairformer-like trunk, diffusion denoiser, and prediction heads.
- [`src/miniaf3/losses.py`](src/miniaf3/losses.py): coordinate, distogram, confidence, and bond losses.
- [`src/miniaf3/diffusion.py`](src/miniaf3/diffusion.py): Karras schedule and Heun sampling.
- [`src/miniaf3/ema.py`](src/miniaf3/ema.py): exponential moving average.
- [`src/miniaf3/pdbio.py`](src/miniaf3/pdbio.py): FASTA input and backbone PDB output.
- [`scripts/train.py`](scripts/train.py): optimizer, mixed precision, accumulation, validation, and checkpoints.
- [`scripts/predict.py`](scripts/predict.py): FASTA-to-PDB inference.
- [`configs/a100.yaml`](configs/a100.yaml): primary training configuration.
