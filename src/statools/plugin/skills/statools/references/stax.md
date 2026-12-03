# stax

## Use when
- The user asks to split one section into spatial domains with a
  variational model that keeps a posterior over the latent, and wants
  the 16-d latent mean it clustered.
- The user asks for the imputed expression the same decoder produces,
  alongside the domains.
- The user wants the readout the STAX tutorial prints: mclust EEE over
  the latent plus the radius-50 majority smoothing, with both the raw
  and the smoothed partition kept.
- The input is counts plus x/y coordinates with no other annotation.

## Not for
- Marker genes per domain: use stamarker.
- A spot x peak (spatial-ATAC) section: use seareg. LSI features are
  upstream's epigenomics input and are not part of this entry; no
  STAX-on-LSI run has been measured for this port.
- A 3-D stack or several sections concatenated: this entry is one 2-D
  section with real coordinates, and the tutorial's multi-section
  concatenation and pseudo-coordinates are not used.
- A section with fewer than 100 spots, or coordinates that collapse
  onto one point: the refusals say which.
- A single model's partition without a posterior or an imputation:
  stagate is cheaper and reports one model.

## Writes
- `data.obs['STAX_domain']`: the raw mclust partition, 0-based.
- `data.obs['STAX_domain_smoothed']`: the radius-50 majority vote
  over it -- the tutorial's readout, kept next to the raw partition.
- `data.obsm['STAX']`: the `(n_spots, 16)` posterior mean (`mu`).
- `data.layers['STAX_impute']`: the decoder output clipped at 0, on
  the log-normalised scale, at the input's width; columns outside the
  selected HVG set are NaN, because the model covers only that set.
- `data.uns['STAX_summary']`: the summary the array form returns --
  the domain sizes, both ARIs when truth is supplied, the loss trace,
  the graph statistics and what is model-inferred.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same arrays in a `StaxResult`.

Measured facts, and what is not claimed
  On the twelve DLPFC sections of tutorial 1 at the driver's protocol
  (5,000 `seurat_v3` genes on counts, the whole matrix normalised then
  subset, a Radius-150 graph, 300 epochs at seed 0, seven domains except
  five for 151669-151672, mclust EEE on the 16-d latent mean, radius-50
  smoothing) the port's mean ARI is 0.5143 raw / 0.5407 smoothed against
  the same twelve slices through upstream's `Model.fit` at 0.5305 /
  0.5579. The paired mean delta is -0.016 raw and -0.017 smoothed over a
  `|delta|` median of 0.054, and the sides cross per slice (151509:
  0.462 vs 0.697; 151670: 0.353 vs 0.255); the tutorial's printed 0.5763
  sits 0.018 above the rerun. The partitions agree at ARI 0.654 raw /
  0.705 smoothed (spread 0.506-0.893), so the 0.8 agreement bar holds on
  two slices, not in general. The honest claim is the same envelope as
  the rerun, not a match to the paper. This entry does not claim a
  held-out correlation for the imputed matrix, a run-to-run envelope
  beyond seeds 0/1/2 on 151507 (the port moved 0.055 there; upstream
  moved 0.02 at one seed), or that the latent beats a PCA.

The default `n_domains=7` is the tutorial's count for eight of the twelve
sections; 151669-151672 use 5. Radius is the tutorial's Visium-pixel 150
rather than a derived value, so another platform is refused with a radius
measured on that slice. Clustering is `mclust_eee` through
`mclust_py` (both sides of the L2 row used it), not R's `mclust_R`.
The smoothing is the same majority rule reimplemented on the shared chunked
distance pass where upstream calls sklearn's k-NN; on exact distance ties
the neighbour order, and so a spot's label, can differ. LSI features are
not in this entry.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
>>> rng = np.random.RandomState(0)
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> blob = np.repeat(np.arange(3), 40)
>>> x[:, :60] += blob[:, None] * 3.0
>>> res = stax({"x": x, "coords": coords}, n_domains=3, n_epochs=10,
...            n_hvg=500, hvg_flavor="seurat",
...            cluster=lambda z, k: blob, cluster_name="test_blob")
>>> res.latent.shape, res.domain.shape, res.impute.shape
((120, 16), (120,), (120, 300))
>>> res.provenance["tool"], res.provenance["seed"]
('stax', 0)
```

## Before you run this

**The input must carry**

- raw counts and coordinates for every section in the series (refused as `missing_spatial`)
- sections that share a gene vocabulary (refused as `invalid_experiment`)

**A wrong answer looks like**

- r
- a
- w
-  
- A
- R
- I
-  
- q
- u
- o
- t
- e
- d
-  
- a
- s
-  
- t
- h
- e
-  
- t
- u
- t
- o
- r
- i
- a
- l
- '
- s
- :
-  
- s
- m
- o
- o
- t
- h
- i
- n
- g
-  
- a
- d
- d
- s
-  
- a
- b
- o
- u
- t
-  
- 0
- .
- 0
- 2
- 7
-  
- (
- 0
- .
- 5
- 1
- 4
- 3
-  
- -
- >
-  
- 0
- .
- 5
- 4
- 0
- 7
- )

**Cost.** GPU; 18.9 ms/epoch at 3,639 spots x 5,000 genes (RTX 5090); the tutorial runs 300 epochs per slice

**Parity with upstream.** `within_spread` -- 0.5143 raw / 0.5407 smoothed vs upstream 0.5305 / 0.5579 over twelve slices; per-slice deltas cross in both directions (docs/acceptance.md, STAX row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts), 'coords' (n x 2), and optionally 'genes' and 'truth'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. Exactly two columns are used. |
| `n_domains` | int | `7` | 2 .. 20 | Number of domains the mclust EEE fit is asked for. The default is the tutorial's count for eight of its twelve DLPFC sections; 151669-151672 use 5, so pass 5 for those to reproduce the published per-slice number. |
| `radius` | int | `150` | 1 .. 1000 | Radius-graph cutoff in coordinate units. The default is the tutorial's rad_cutoff=150 on Visium pixels; a slice in another unit whose graph's median degree leaves [2, 30] is refused with a radius measured on this slice. |
| `n_epochs` | int | `300` | 10 .. 5000 | Training epochs, the tool's whole budget. The model's learning-rate schedule is driven by this value (a linear warm-up over the first 10% then a linear decay), so a pilot cuts it and the schedule shortens with it. |
| `n_hvg` | int | `5000` | 500 .. 10000 | Genes kept before any model work; the latent and the imputed matrix cover only these. Clamped to the gene count. |
| `hvg_flavor` | str | `seurat_v3` | seurat, seurat_v3 | 'seurat_v3' ranks raw counts with scanpy's LOESS and is the tutorial's selection; 'seurat' ranks normalised variance and needs only numpy. The two select different gene sets, so they are not spellings of one choice. |
| `seed` | int | `0` |  | Seed for the initial weights and the per-step sampling noise; same-seed runs repeat on this device path. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns the latent into domains. 'mclust_eee' is the engine the tutorials use and the L2 driver measured. A callable is a test hook only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine. |
| `smooth_radius` | int | `50` | 1 .. 500 | Neighbours in the majority vote over the partition: each spot takes the most common label among this many nearest spots, ties to the nearer neighbour. The default is mclust_R's radius=50, the readout the tutorial prints; the raw partition is returned alongside it, never replacing it. |
| `truth_key` | str | None | None |  | obs column (or dict key) with one label per spot. When present, the summary reports the raw and smoothed ARI against it; it is never shown to the model. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.
- `radius` -- no computable basis; name the evidence: tools/run_l2_stax.py builds the twelve DLPFC slices at cutoff_list=[150], the tutorial's value; on DLPFC 151507 the port's graph at 150 is the tutorial's spatial_net plus one self-loop per spot.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stax.py's measured protocol: 300 epochs at seed 0 for the twelve-slice 0.5143 raw / 0.5407 smoothed row; the tutorial's STA.model.STAX(n_epoch=300).
- `n_hvg` -- no computable basis; name the evidence: the tutorial's process_adata(n_top_features=5000) with seurat_v3 on the raw counts; tools/run_l2_stax.py prepares 5,000 genes.
- `hvg_flavor` -- no computable basis; name the evidence: upstream STA/preprocess/data.py:97 calls highly_variable_genes(..., flavor='seurat_v3') on the raw counts; tools/run_l2_stax.py measured with 'seurat_v3'; the 0.5143 is not a 'seurat' number.
- `seed` -- no computable basis; name the evidence: the tutorial's STA.model.STAX(random_seed=0); tools/run_l2_stax.py's default is seed 0.
- `smooth_radius` -- no computable basis; name the evidence: upstream STA/tools/clustering.py:48 mclust_R(..., radius=50, smooth=True); tools/run_l2_stax.py smooths with radius 50 and reports both the raw and the smoothed ARI.

## What you get
**Array/dict form** returns `StaxResult`: `latent` (ndarray), `impute` (ndarray), `domain` (ndarray), `domain_smoothed` (ndarray), `gene_index` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obs['STAX_domain']` -- the raw mclust partition, 0-based
- `data.obs['STAX_domain_smoothed']` -- the radius-50 majority vote over it -- the tutorial's readout, kept next to the raw partition
- `data.obsm['STAX']` -- the `(n_spots, 16)` posterior mean (`mu`)
- `data.layers['STAX_impute']` -- the decoder output clipped at 0, on the log-normalised scale, at the input's width; columns outside the selected HVG set are NaN, because the model covers only that set
- `data.uns['STAX_summary']` -- the summary the array form returns -- the domain sizes, both ARIs when truth is supplied, the loss trace, the graph statistics and what is model-inferred
- `data.uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`Github_Tutorials/1_STAX_single_slice.ipynb` at
zhanglabtools/STAX, cells 38-39), in the order it runs it. This repository's
`tools/run_l2_stax.py` reproduces it on the twelve DLPFC sections; numbers are in `docs/acceptance.md`.

1. `sta.pp.process_adata(data_list, n_top_features=5000, norm=True, scale='log', target_sum=1e4)` -- *Preparation*
   seurat_v3 HVG on the raw counts, then normalise the whole matrix and subset it.
2. `sta.pp.process_graph(adata, data_list, cutoff_list=[150])` -- *Preparation*
   radius-150 graph on the coordinates, stored with its self-loops.
3. `sta.model.STAX(adata, n_epoch=300, batch_size=len(adata), random_seed=0)` -- *Training*
   train the dual-head variational graph autoencoder and read the 16-d latent mean.
4. `sta.tl.mclust_R(adata_STAX, used_embedding='X_STAX', n_clusters=7)` -- *Clustering*
   mclust domains (5 for 151669-151672, 7 elsewhere), then radius-50 majority smoothing.
5. `ari_score(Region, mclust)` -- *Evaluation*
   score the partition against the layer annotation; the tutorial reports the smoothed one.

The driver clusters the latent mean with the port's mclust EEE engine rather than R's `mclust_R`, reimplements the radius-50 smoothing, and prints the raw ARI beside the smoothed one.

## Where it lives

`statools.stax` -- the schema above is emitted from this signature, so
`python -m statools schema stax` is the authoritative copy at call time.
