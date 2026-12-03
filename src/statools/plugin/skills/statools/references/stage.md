# stage

## Use when
- The user asks to recover an expression profile from spot
  coordinates, or to decode expression at coordinates that were not
  observed: the decoder alone maps a coordinate to a gene profile.
- The user asks whether a model learned the section's geometry: the
  summary reports the latent's distance to its coordinate next to the
  loss trace.
- The user wants a recovery readout that can be scored against the
  input, with the held-out half reported separately.

## Not for
- Spatial domains or cell types: no clustering runs here, so there is
  no `n_domains` and no ARI; use stagate or stamarker.
- The tutorial's default generation mode (a denser grid),
  `higher_res`, or a 3-D/Slide-seq stack: only the 10x recovery path
  is ported, and a 3-D coordinate frame is refused.
- Denoising the measured spots from their own expression: the decoder
  readout at a trained spot is a coordinate-conditioned fit, not a
  cleaned copy; use stagate's decoder layer for that.
- A section with fewer than 100 spots, a collapsed coordinate frame,
  or a non-positive `coord_sf`: each is refused with the code and
  the repair that names it.

## Writes
- `data.obsm['STAGE_latent']`: the `(n_spots, 2)` encoder latent.
- `data.layers['STAGE_recovered']`: `decoder(coords)` at every
  spot, at the input's width; columns outside the selected HVG set are
  NaN, because the decoder covers only that set.
- `data.layers['STAGE_roundtrip']`: `decoder(encoder(X))` at the
  same width and with the same NaN rule.
- `data.obs['STAGE_trained']`: True for the spots the model trained
  on and False for the held-out half.
- `data.uns['STAGE_summary']`: the same summary the array form
  returns -- the split, the loss endpoints, both Pearson readouts, the
  held-out half and the latent error.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same arrays in a `StageResult`.

Measured facts, and what is not claimed
  On the L2 row's 600-step protocol (`tools/run_l2_stage.py 200 512`;
  200 epochs x 3 batches of 512 at 3,000 `seurat` HVGs, coordinates
  `array_col, array_row / 77`), the tutorial's readout
  `decoder(coords)` -- eval mode upstream, batch statistics here -- is
  median per-gene Pearson 0.168 upstream and 0.133 here, the encoder
  round trip is 0.159 / 0.158, and per-gene agreement between the two
  recoveries is median 0.729. A 1-hop spatial-mean control scores 0.061.
  The 0.035 gap is the training trajectory, not the decode path: on the
  same weights and latent both decoders agree at per-gene Pearson 1.0
  (max |output difference| 1.6e-5), and batch statistics cost 0.0125
  against eval-mode running estimates. Ten seeds span 0.0415-0.1638
  (port, median 0.1323) and 0.1108-0.1740 (upstream, median 0.1550);
  at 1,000 epochs upstream reaches 0.255-0.269, the port 0.170-0.192.

  The tutorial prints no value -- it shows a Pearson boxplot -- so this
  entry does not claim a published score. It reports this run's median,
  p10 and p90 per-gene Pearson, the latent error and the losses. The
  all-spot decoder readout is in-sample on the trained half and held out
  on the other half; the summary reports the held-out half separately.
  The encoder round trip is in-sample by construction. The two sides of
  the L2 comparison do not share initial weights (torch's init upstream,
  numpy's from `seed` here), so the row is a protocol match, not a
  weight match. Only the 10x recovery path is ported; no generation
  grid, no 3-D stack, no file output.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(12), np.arange(10))
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(float)
>>> rng = np.random.RandomState(0)
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :30] += 3.0
>>> res = stage({"x": x, "coords": coords}, n_epochs=10, n_hvg=500,
...             batch_size=60, coord_sf=11.0)
>>> res.recovered.shape, res.roundtrip.shape, res.latent.shape
((120, 300), (120, 300), (120, 2))
>>> res.train_index.size, res.provenance["tool"], res.provenance["seed"]
(60, 'stage', 1234)
```

## Before you run this

**The input must carry**

- counts at the coordinates it trains on (refused as `invalid_data_type`)
- coordinates under obsm, or a dict with 'coords' (refused as `missing_spatial`)

**A wrong answer looks like**

- a
-  
- p
- e
- r
- -
- g
- e
- n
- e
-  
- c
- o
- r
- r
- e
- l
- a
- t
- i
- o
- n
-  
- w
- i
- t
- h
-  
- n
- o
-  
- c
- e
- i
- l
- i
- n
- g
- :
-  
- P
- C
- A
- (
- 3
- 2
- )
-  
- o
- n
-  
- t
- h
- e
-  
- s
- a
- m
- e
-  
- m
- a
- t
- r
- i
- x
-  
- g
- i
- v
- e
- s
-  
- 0
- .
- 1
- 3
- 2

**Cost.** GPU; 6.05 ms/step at 512 spots x 3,000 genes (RTX 5090); the tutorial's 40,000 steps are about 242 s

**Parity with upstream.** `within_spread` -- 0.042-0.164 over ten seeds against upstream's 0.111-0.174 at the same 200-epoch budget; same weights agree at 1.0 (docs/acceptance.md, STAGE row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts), 'coords' (n x 2) in array-grid units, and optionally 'genes'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates. The tutorial's coordinates are the 10x array grid (array_col, array_row), not the pixel 'spatial' embedding; the two are different frames. |
| `coord_sf` | float | `77.0` | 0.001 .. 1000000.0 | Divisor that scales coordinates into the latent's range: z = coords / coord_sf. The tutorial's 77 puts the 10x array grid at about 0..1 and recommends scaling the maximum coordinate to around 1. A non-positive or non-finite value is refused with coordinate_frame_mismatch; the range below is a sanity guard on the divisor, not a measured window. |
| `down_ratio` | float | `0.5` | 0.1 .. 1.0 | Share of spots drawn at random to train on; the rest are held out and only seen at readout through their coordinates. 0.5 is the tutorial's value. Below 10% of a 100-spot pilot the split is too small to be a training set. |
| `n_epochs` | int | `200` | 10 .. 5000 | Training epochs; the tool's whole budget. The default is the L2 row's protocol -- 200 epochs, three batches of 512 at 1,715 training spots, 600 steps -- whose decoder readout is 0.133. The driver's argv fallback is 30 (a tracer) and the tutorial's train_epoch is 2000; neither is a measured number for this port. |
| `batch_size` | int | `512` | 16 .. 1024 | Spots per training step. The kernel's sliced-Wasserstein sort carries at most 1024 slots per projection row and batch norm needs more than one row, so the window is 16..1024; 512 is the tutorial's value. When a slice has fewer training spots than this, the batch is clamped to the training count. |
| `n_hvg` | int | `3000` | 500 .. 10000 | Genes the encoder, the decoder and both recovered matrices cover; clamped to the input's gene count. Columns outside this set are not modelled. |
| `hvg_flavor` | str | `seurat` | seurat, seurat_v3 | 'seurat' ranks normalised variance and needs only numpy; 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep]. The two select different gene sets, so they are not spellings of one choice. |
| `seed` | int | `1234` |  | Seed for the split, the epoch permutations, the weights and the sliced-Wasserstein projections; same-seed runs repeat on this device path. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `coord_sf` -- no computable basis; name the evidence: STAGE(coord_sf=77) is the tutorial's 10x Visium value; tools/run_l2_stage.py divides array_col/array_row by COORD_SF=77.0.
- `down_ratio` -- no computable basis; name the evidence: STAGE(down_ratio=0.5) is the tutorial's default; tools/run_l2_stage.py draws round(0.5 * n) spots from RandomState(1234).choice(replace=False).
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stage.py's measured protocol: 200 epochs x 3 batches = 600 steps, decoder 0.133 / roundtrip 0.158; STAGE(train_epoch=2000) is the tutorial's full budget; the driver's argv fallback is 30.
- `batch_size` -- no computable basis; name the evidence: STAGE(batch_size=512) is the tutorial's default; kernels/stage.py:47 raises above a 1024-slot sort width.
- `n_hvg` -- no computable basis; name the evidence: tools/run_l2_stage.py prepares 3,000 genes with stagate._prepare(..., 'seurat'); upstream get_data takes the h5ad's precomputed var['highly_variable'], so the tutorial's own count is whatever its preprocessing wrote.
- `hvg_flavor` -- no computable basis; name the evidence: tools/run_l2_stage.py measured with stagate._prepare(..., 'seurat'); upstream reads a precomputed highly_variable column and does not select HVGs itself.
- `seed` -- no computable basis; name the evidence: STAGE(seed=1234) is the tutorial's default; tools/run_l2_stage.py draws the split and the permutations from RandomState(1234) and seeds the SWD projections with np.random.seed(1234).

## What you get
**Array/dict form** returns `StageResult`: `recovered` (ndarray), `roundtrip` (ndarray), `latent` (ndarray), `train_index` (ndarray), `gene_index` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obsm['STAGE_latent']` -- the `(n_spots, 2)` encoder latent
- `data.layers['STAGE_recovered']` -- `decoder(coords)` at every spot, at the input's width; columns outside the selected HVG set are NaN, because the decoder covers only that set
- `data.layers['STAGE_roundtrip']` -- `decoder(encoder(X))` at the same width and with the same NaN rule
- `data.obs['STAGE_trained']` -- True for the spots the model trained on and False for the held-out half
- `data.uns['STAGE_summary']` -- the same summary the array form returns -- the split, the loss endpoints, both Pearson readouts, the held-out half and the latent error
- `data.uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stage/Tutorials/T1_DLPFC_recovery.ipynb`), in the order it runs it. `tools/run_l2_stage.py` reproduces it on the tutorial's 151676 section; the paired numbers, 0.133 for the port's `decoder(coords)` against upstream's 0.168, are in `docs/acceptance.md`.

1. `recovery_coord(adata, down_ratio=0.5)` -- *Preparing the run*
   draw the half of the spots the tutorial trains on (`utils.py:136`).
2. `get_data(adata, experiment='recovery', sample_index=..., path1=...)` -- *Preparing the run*
   take the highly variable column and the normalised matrix; the driver selects 3,000 genes with `_prepare(..., 'seurat')`.
3. `normed_coor_df = coor_df / coord_sf` -- *Preparing the run*
   scale the 10x array grid (`array_col, array_row`) by 77 into the latent's range (`model.py:189-194`).
4. `latent = encoder(xdata, relu); xrecon = decoder(latent, relu)` -- *Training*
   one Adam step on `0.1 * latent_loss + 0.1 * w_recon * recon_loss`, with `w_recon=w_w=w_l1=0.1` and `batch_size=512`.
5. `generate_profile = decoder(normed_fill_coor_df, relu)` -- *Recovery*
   decode every spot from its coordinate alone, no encoder (`model.py:270`).
6. `pearsonr(adata_stage[:, gene], adata[:, gene])` -- *Score*
   the per-gene Pearson across spots that the tutorial's boxplot is drawn from.

The port's kernel keeps no running batch-norm estimates, so its `decoder(coords)` readout decodes with the batch's statistics where upstream decodes in eval mode, and it prints the encoder round trip beside it, which is not the tutorial's path.

## Where it lives

`statools.stage` -- the schema above is emitted from this signature, so
`python -m statools schema stage` is the authoritative copy at call time.
