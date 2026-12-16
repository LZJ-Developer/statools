# stadiffuser

## Use when
- The user asks to simulate another slice of the same tissue at the
  same coordinates: the denoiser samples a latent per spot and the
  autoencoder decodes it into expression.
- The user wants the autoencoder's latent and reconstruction alongside
  the generated slice, and the denoiser's noise-prediction loss, to
  judge whether either half trained.
- The user asks whether a generator is merely a coordinate lookup: the
  real latent is returned next to the sampled one for that comparison.
- The user wants a draw at coordinates the models did not see -- a new
  slice, a denser grid, an oblique section through a stack: pass
  `sample_coords`. Training and query share one origin and axis
  scales. Use commensurate XYZ units for the radius graph. The default
  uses sinusoidal codes. Experimental mlp256 supports continuous
  coordinates and either sampler. Both models use direct SpaAE latents.
- To fit a reusable model choose method="e5" for points or "e0" for
  dense sections. Set save_bundle, denoiser="mlp256" and conditioning=
  "continuous". Supply raw counts in panel order and an XY radius.
  Use n_epochs for pretraining, alignment_epochs for adjacent Z planes,
  and diffusion_epochs for the MLP. Fit returns latent, reconstruction,
  summary and record. Query separately using summary["source_sha256"].
- For a trusted frozen bundle, pass frozen_bundle, source_sha256,
  query_ids and sample_coords in the training XY or XYZ frame. Use denoiser="mlp256",
  conditioning="continuous", sampler="ddim", n_sampling_steps=100.
  E0 requires one dense section. E5 supports individual points or paths.
  Pass {} as the result container or an AnnData object. Only the query,
  summary and record are produced. Previous training slots are removed.
  Keep ordered IDs, source panel order and model-inferred evidence.

## Not for
- Applying a frozen model to another dataset or coordinate system.
- Denoising the measured spots: the sample is a fresh draw at the input
  coordinates, not a cleaned copy of the input; use stage's recovery
  mode for denoised expression at the measured spots.
- Domain detection or cell typing: no clustering runs here, so there is
  no `n_domains` and no ARI; use stagate or stamarker for domains.
- Spatially variable genes: use stavag, which tests genes against
  coordinates and reports a p-value.
- For graph decoders, a section far larger than 3,431 spots: the autoencoder's attention
  is still dense over spots (n x n buffers), so memory grows
  quadratically even with neighbor batches during training.
- Isolated query points with graph decoders. E5 accepts an isolated point.
  For graph decoders provide a graph with median degree 2 to 30
  and no isolated points. Predictions depend on the query neighborhood.

## Writes
  Frozen queries write only the three uns entries below. Section fitting
  writes only STADIFFUSER_latent, STADIFFUSER_recon, summary and provenance.
  Switching modes clears stale STADiffuser outputs on the same object.
- `data.obsm['STADIFFUSER']`: the `(n_spots, 32)` sampled latent.
- `data.obsm['STADIFFUSER_latent']`: the `(n_spots, 32)`
  autoencoder latent the denoiser trained on.
- `data.layers['STADIFFUSER_sampled']`: the sampled expression at the
  input's width; columns outside the selected HVG set are NaN, because
  the models cover only that set. This is a fresh draw, not a denoised
  copy of `data.X`.
- `data.layers['STADIFFUSER_recon']`: the autoencoder's
  reconstruction, at the input's width with the same NaN rule.
- `data.uns['STADIFFUSER_summary']`: the same summary the array form
  returns -- both loss traces, the in-sample recon Pearson, the graph
  statistics and what is model-inferred.
- `data.uns['STADIFFUSER_query']` (only when `sample_coords` is
  given): the coordinates, the fresh latent draw and the decoded
  expression at those points, with the query graph's statistics. It
  is a draw, not measured expression at those points.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same arrays in a `StadiffuserResult`.

Measured facts, and what is not claimed
  On DLPFC 151676 (3,431 spots x 3,000 genes) at radius 150 the port's
  graph is edge-for-edge identical to the tutorial's
  `uns['spatial_net']`: 23,397 directed edges including self-loops. At
  2,000 autoencoder epochs the median per-gene reconstruction Pearson is
  0.111 against the authors' own model at 0.100 and a PCA(32) ceiling of
  0.132 (the best linear decoder of the authors' latent is 0.123); at the
  default 30 epochs it is 0.005 against the authors' 0.003. The denoiser's
  loss falls 1.3336 -> 0.2793 in 100 steps against a predict-zero score of
  ~1.003. The tutorial prints no reconstruction or sample-quality number
  -- it shows a denoised map and a Pearson violin -- so this entry reports
  an in-sample reconstruction readout and the training losses. It does not claim
  a held-out, denoising, ARI or tissue-comparison score for the sample.

The measured matrix is log-normalised and cut to 3,000 HVGs, while the
authors' `cli.py` feeds the h5ad's raw counts to the autoencoder (0.057
against 0.111 at 2,000 epochs). The autoencoder is trained without dropout,
where upstream draws a mask per batch; the denoiser sees the autoencoder's
latent directly, where upstream min-max normalises it to [-1, 1] and
denormalises after sampling; and every step sees all spots through one
fixed graph, where upstream uses `NeighborLoader` mini-batches.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
>>> rng = np.random.RandomState(0)
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :30] += 3.0
>>> res = stadiffuser({"x": x, "coords": coords}, n_epochs=10,
...                   n_hvg=500, n_denoise_steps=2, n_sampling_steps=10)
>>> res.latent.shape, res.sampled.shape, res.gene_index.size
((120, 32), (120, 300), 300)
>>> res.provenance["tool"], res.provenance["seed"]
('stadiffuser', 1234)
```

## Before you run this

**The input must carry**

- raw counts for fitting or sealed weights for a query (refused as `invalid_data_type`)
- coordinates in a shared frame (refused as `missing_spatial`)
- compatible sampler and conditioning (refused as `invalid_experiment`)
- valid scales and positional codes (refused as `coordinate_frame_mismatch`)
- supported radius graph except for frozen E5 (refused as `empty_graph`)

**A wrong answer looks like**

- a
- n
-  
- a
- u
- t
- o
- e
- n
- c
- o
- d
- e
- r
-  
- r
- e
- a
- d
-  
- o
- u
- t
-  
- a
- t
-  
- 3
- 0
-  
- e
- p
- o
- c
- h
- s
-  
- (
- p
- e
- r
- -
- g
- e
- n
- e
-  
- P
- e
- a
- r
- s
- o
- n
-  
- 0
- .
- 0
- 0
- 5
- )
-  
- i
- s
-  
- s
- t
- i
- l
- l
-  
- f
- a
- l
- l
- i
- n
- g
- ;
-  
- t
- h
- e
-  
- l
- o
- s
- s
-  
- a
- t
-  
- t
- h
- e
-  
- r
- e
- a
- d
- o
- u
- t
-  
- e
- p
- o
- c
- h
-  
- s
- a
- y
- s
-  
- s
- o

**Cost.** GPU. Historical U-Net tutorial run took 218.7 s at 3,431 spots (RTX 5090). E0/E5 train each section and a shared MLP. Frozen queries skip training. See docs/stadiffuser-e5.md for validation.

**Parity with upstream.** `close` -- reconstruction 0.111 vs the authors' rerun 0.100; the radius graph is edge-identical (docs/acceptance.md, STADiffuser row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts), 'coords' (n x 2, or n x 3 for a stack), and optionally 'genes'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. Two columns (x/y) or three (x/y/z, the third being the section's z) are read; more are refused. |
| `radius` | float | `150` | 1 .. 1000 | Radius-graph cutoff in coordinate units. The default is the tutorial's rad_cutoff=150 on Visium pixels, where the L2 run's graph is edge-for-edge identical to the tutorial's uns['spatial_net']; on another platform 150 may be the wrong unit and the graph is refused with a radius measured on this slice instead. |
| `n_epochs` | int | `30` | 10 .. 5000 | Autoencoder epochs. The default is the L2 driver's tracer (30), whose measured reconstruction is 0.005; the row's 0.111 is at 2,000 epochs, so raise this for a usable latent rather than reading the default as a quality number. |
| `batch_size` | int | None | None | 1 .. 100000 | Seed spots per training batch. None runs one step over the whole slice per epoch, the L2 driver's protocol and the setting the 0.111 reconstruction row was measured with. An int follows the authors' NeighborLoader: each epoch walks the slice once in batches of this many seed spots, each seed followed by up to 5 then 3 incoming neighbours, one step per sampled subgraph and a cosine learning-rate schedule over the epochs. The authors' cli default is 64. |
| `n_denoise_steps` | int | `100` | 1 .. 5000 | Training batches for the denoiser, one batch per step (full or neighbor batch). 100 is the L2 driver's measured budget; the authors' cli runs 1,000 epochs of NeighborLoader batches. |
| `denoiser` | str | `unet` | unet, mlp256 | Original U-Net or experimental four-block conditional MLP. |
| `conditioning` | str | `quantized` | quantized, continuous | Quantized training frame or MLP-only continuous XY(Z) scaled by training ranges. Continuous ignores divisors. |
| `sampler` | str | `ddpm` | ddpm, ddim | DDPM uses leading steps. Experimental DDIM uses a trailing grid, eta=1 and epsilon recomputed after clipping. |
| `n_sampling_steps` | int | `1000` | 10 .. 1000 | Reverse steps used to sample the latent. 1000 is the tutorial's DDPM default. Short DDPM calls set_timesteps, which applies the denoiser at larger jumps than it was trained for, so it is a different trajectory rather than a prefix of the 1000-step one. |
| `n_hvg` | int | `3000` | 500 .. 10000 | Genes the autoencoder, the denoiser and the sampled matrix cover; clamped to the input's gene count. Columns outside this set are not modelled. |
| `hvg_flavor` | str | `seurat` | seurat, seurat_v3 | 'seurat' ranks normalised variance and needs only numpy; 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep]. The L2 row was measured with 'seurat'. |
| `division` | float | `125.0` | 1.0 .. 10000.0 | Divisor that turns coordinates into the denoiser's positional codes: q = round((coord - per-axis min) / division), which must stay inside the 1000-row table. The default is the tutorial's value on Visium pixels; another unit is refused with a division measured on this slice. |
| `z_division` | float | None | None | 1.0 .. 10000.0 | Divisor for the third coordinate of a 3-D stack; None uses `division` for every axis. Upstream's 3-D card takes a separate --new-spatial-z-division because the section spacing is not the pixel spacing. |
| `sample_coords` | typing.Any | None | None |  | Coordinates to draw at with the trained models -- an (m x 2) or (m x 3) array in the same frame as the input, e.g. a new slice, a grid, or an oblique section's points. None samples at the input's own spots. Upstream's pipeline.simulate takes spatial_coord the same way. |
| `method` | str | `legacy` | legacy, e0, e5 | legacy fits and samples. e0 fits SpaAE, e5 fits a count VAE. Both section methods require save_bundle, mlp256 and continuous. |
| `save_bundle` | str | None | None |  | New directory for a reusable full-panel E0/E5 model. Never overwritten. |
| `alignment_epochs` | int | `0` | 0 .. 5000 | Additional adjacent-plane MNN alignment epochs after section pretraining. Zero disables alignment. Requires multiple discrete Z planes when positive. |
| `diffusion_epochs` | int | `500` | 1 .. 5000 | E0/E5 denoiser epochs using batches up to 256, dropping partial tails. |
| `diffusion_seed` | int | None | None |  | E0/E5 denoiser initialization and training streams. Defaults to seed. |
| `frozen_bundle` | str | None | None |  | Trusted E0/E5 save_bundle or sealed T4 run directory. Query only. Specify mlp256 and continuous. |
| `source_sha256` | str | None | None |  | Source file SHA-256 or the fitted summary source_sha256 for an array bundle. |
| `query_ids` | typing.Any | None | None |  | Unique integer or string identifiers in frozen sample_coords row order. |
| `seed` | int | `1234` |  | Seed for the autoencoder weights, the denoiser weights, the training noise draws and the sampling noise; same-seed runs repeat on this device path. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stadiffuser.py: 30 epochs is its default; at 2,000 the port's median per-gene recon Pearson is 0.111 against the authors' 0.100 and a PCA(32) ceiling of 0.132; stadiffuser/cli.py --autoencoder-max-epochs defaults to 500.
- `n_denoise_steps` -- no computable basis; name the evidence: tools/run_l2_stadiffuser.py measured loss 1.3336 -> 0.2793 in 100 steps, against a predict-zero score of ~1.003; stadiffuser/cli.py --denoiser-max-epochs defaults to 1000.
- `n_sampling_steps` -- no computable basis; name the evidence: DDPMScheduler(num_train_timesteps=1000) is the tutorial's scheduler, and pipeline.simulate iterates its timesteps; kernels/stadiffuser/ set_timesteps: 1000 // n, descending.
- `n_hvg` -- no computable basis; name the evidence: the tutorial h5ad already carries 3,000 HVGs; tools/run_l2_stadiffuser.py prepares 3,000 with stagate._prepare(..., 'seurat'); the L2 row's 0.111 is a 3,000-gene number.
- `hvg_flavor` -- no computable basis; name the evidence: tools/run_l2_stadiffuser.py calls _prepare(..., 'seurat'); the tutorial's h5ad arrives already subset to 3,000 HVGs.
- `division` -- no computable basis; name the evidence: stadiffuser/cli.py --new-spatial-division defaults to 125; tools/run_l2_stadiffuser.py quantizes with division 125 and prints the largest code against pos_enc's 1000 rows.
- `z_division` -- no computable basis; name the evidence: stadiffuser/cli.py --new-spatial-z-division is read only when --denoiser-3d is on, and quantize_coordination applies it to the third axis alone.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stadiffuser.py constructs RandomState(1234) and uses it for both halves.

## What you get
**Array/dict form** returns `StadiffuserResult`: `latent` (ndarray | NoneType), `sampled_latent` (ndarray | NoneType), `recon` (ndarray | NoneType), `sampled` (ndarray | NoneType), `gene_index` (ndarray), `summary` (dict), `provenance` (dict), `query` (dict | NoneType).
**AnnData form** writes:

- `obsm['STADIFFUSER']` -- the (n_spots, 32) sampled latent.
- `obsm['STADIFFUSER_latent']` -- the (n_spots, 32) autoencoder latent the denoiser trained on.
- `layers['STADIFFUSER_sampled']` -- the sampled expression at the input's width; columns outside the HVG set are NaN.
- `layers['STADIFFUSER_recon']` -- the autoencoder's reconstruction, at the input's width with the same NaN rule.
- `uns['STADIFFUSER_summary']` -- both loss traces, the in-sample recon Pearson, the graph statistics and the evidence labels.
- `uns['STADIFFUSER_query']` -- the fresh latent draw and the decoded expression at the query coordinates.
- `uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' single-slice tutorial (`cli.py` on DLPFC 151676), in the order it runs it. `tools/run_l2_stadiffuser.py` reproduces it on the tutorial's section; its numbers, against the authors' own `SpaAE` on one shared input file, are in `docs/acceptance.md`.

1. `pipeline.prepare_dataset(adata, use_rep=None, use_net='spatial_net')` -- *Preparation*
   turn the h5ad's radius-150 `spatial_net` into the PyG dataset the autoencoder trains on.
2. `build_autoencoder(input_dim=3000, gat_dim=[512, 32], block_out_dims=[32, 32])` -- *The autoencoder*
   build `SpaAE`, whose latent is 32 wide.
3. `pipeline.train_autoencoder(train_loader, autoencoder, n_epochs=500, lr=1e-4, weight_decay=1e-6, gradient_clip=5)` -- *The autoencoder*
   one step per `NeighborLoader` mini-batch.
4. `pipeline.get_recon(adata, autoencoder, apply_normalize=False)` -- *The autoencoder*
   write the latent and the reconstruction; `MinMaxNormalize` then scales the latent to [-1, 1].
5. `pipeline.train_denoiser(train_loader, denoiser, DDPMScheduler(num_train_timesteps=1000), lr=1e-4, weight_decay=1e-6, gradient_clip=5, n_epochs=1000)` -- *The denoiser*
   `SpaUNet1DModel` learns the noise on the latent the second `prepare_dataset(use_rep='normalized_latent')` wraps around `division=125` codes.
6. `pipeline.simulate(denoiser, autoencoder, spatial_coord=..., noise_scheduler=...)` -- *Sampling*
   start from N(0, 1) at every spot, run the schedule, decode a fresh slice.

The port trains on a normalised, 3,000-HVG matrix where the authors' `cli.py` feeds raw counts, for tens of epochs rather than 500, hands the denoiser the unnormalised latent in one whole-slice batch instead of min-max-scaled `NeighborLoader` mini-batches, and the L2 driver stops after the denoiser, so no sampled slice is drawn or scored.

## Where it lives

`statools.stadiffuser` -- the schema above is emitted from this signature, so
`python -m statools schema stadiffuser` is the authoritative copy at call time.
