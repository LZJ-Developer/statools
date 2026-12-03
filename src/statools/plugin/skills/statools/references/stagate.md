# stagate

## Use when
- The user asks to split one tissue section into spatial domains and
  wants a hard partition of every spot at a domain count they choose.
- The user asks for a denoised expression matrix alongside the
  domains: the decoder output is written for the same trained model.
- The user wants an embedding that combines expression with the
  physical neighbourhood, not a PCA of expression alone.
- The input is counts plus x/y coordinates with no other annotation.

## Not for
- Marker genes per domain: use stamarker.
- Genes that vary spatially without forming domains: use stavag.
- Values at coordinates that were not observed: use stage.
- A multi-section or stacked 3-D input: use stacame (2-D Radius graph
  only here).

## Writes
- `data.obs['domain']`: 0-based domain id per spot, as clustered, no
  spatial smoothing.
- `data.obsm['STAGATE']`: the (n, 30) embedding.
- `data.layers['STAGATE_ReX']`: the decoder output, clipped at 0, on
  the log-normalised scale. The input's width is kept; columns outside
  the selected HVG set are NaN, because the model only covers that set.
- `data.uns['statools']`: provenance.
  The array form returns the same three arrays in a `Result`.

The clustering engine is part of the result. `cluster` names it
(`"mclust_eee"`, the tutorials' engine, is the default) and
`provenance['params']['cluster']` carries the resolved name; quote that
name whenever you quote a domain count or an ARI, because another engine
partitions the same embedding differently. A callable is a test hook and
must be named with `cluster_name`.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> centres = np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 170.0]])
>>> blob = np.repeat(np.arange(3), 40)
>>> coords = centres[blob] + rng.normal(scale=12.0, size=(120, 2))
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :60] += blob[:, None] * 3.0
>>> res = stagate({"x": x, "coords": coords}, n_domains=3, n_epochs=20,
...               n_hvg=500, cluster=lambda z, k: blob,
...               cluster_name="test_blob")
>>> res.embedding.shape, res.denoised.shape, res.labels.shape
((120, 30), (120, 300), (120,))
>>> sorted(set(res.labels.tolist()))
[0, 1, 2]
>>> res.provenance["tool"], res.provenance["seed"]
('stagate', 42)
```

## Before you run this

**The input must carry**

- raw counts in X, with no negative or missing values (refused as `invalid_data_type`)
- spot coordinates in obsm['spatial'], or a dict with 'coords' (refused as `missing_spatial`)

**A wrong answer looks like**

- a domain count inherited from another slice; slices differ (stax uses 5 for 151669-151672 and 7 elsewhere)
- a partition that looks plausible under any graph -- a wrong radius changes the domains while every geometry test passes

**Cost.** GPU; 4.7 ms/epoch at 3,639 spots x 3,000 genes (RTX 5090, 2026-12-03); one section per call

**Parity with upstream.** `close` -- ARI 0.5814 vs upstream 0.5147 on DLPFC 151507; that row measures no seed spread (docs/acceptance.md, STAGATE row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts) and 'coords' (n x 2). |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. |
| `n_domains` | int | None | `7` | 2 .. 20 | Number of domains to partition the section into. The default is the count the authors' tutorial uses, which is the convention every ARI benchmark in this field fixes. None asks the engine's BIC sweep over G in 4..12 to choose instead -- measured on DLPFC 151676, BIC picks 11 where the annotation has 7, so treat that path as a reading, not a recovery of the tissue's own count. |
| `radius` | int | None | None | 1 .. 1000 | Radius-graph cutoff in coordinate units. None derives it from the measured nearest-neighbour spacing (~2x nn_p50); a radius leaving the graph's median degree outside [2, 30] is refused with the radius to retry. |
| `n_epochs` | int | `1000` | 10 .. 5000 | Training epochs; the tool's whole budget. A pilot run cuts it to the floor to check the slice gets through. |
| `n_hvg` | int | `3000` | 500 .. 10000 | Genes kept before any model work; the output covers only these. Clamped to the gene count. |
| `hvg_flavor` | str | `seurat` | seurat, seurat_v3 | 'seurat' normalises then ranks genes by variance; 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep]. |
| `seed` | int | `42` |  | Seed for the autoencoder's initial weights; same-seed runs are repeatable. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns the embedding into domains. 'mclust_eee' is the engine the tutorials use; it is the default. The engine is part of the result: quote it with every domain number, because another engine partitions the same embedding differently. A callable is accepted for tests and doctests only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine; the name travels in the run record next to the domains it produced. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `hvg_flavor` -- no computable basis; name the evidence: T1_DLPFC ranks raw counts with highly_variable_genes(flavor='seurat_v3', n_top_genes=3000) before normalising; measured on a 1,000-gene Stereo-seq frame (X max 37): seurat_v3 raised inside scanpy's LOESS with near singularities and left no result, while seurat ran to completion.

## What you get
**Array/dict form** returns `Result`: `embedding` (ndarray), `denoised` (ndarray), `labels` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obs['domain']` -- 0-based domain id per spot, as clustered, no spatial smoothing
- `data.obsm['STAGATE']` -- the (n, 30) embedding
- `data.layers['STAGATE_ReX']` -- the decoder output, clipped at 0, on the log-normalised scale. The input's width is kept; columns outside the selected HVG set are NaN, because the model only covers that set
- `data.uns['statools']` -- provenance

## The tutorial's path

The call sequence of the authors' tutorial (`stagate/T1_DLPFC.md`), in the order it
runs it. the source repository's `tools/run_l2_stagate.py` reproduces this path on a tutorial
section; the numbers it produces are in that repository's `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=3000)` -- *Preparation*
   rank genes on raw counts.
2. `sc.pp.normalize_total(adata, target_sum=1e4)` -- *Preparation*
   library-size normalise the selected genes.
3. `sc.pp.log1p(adata)` -- *Preparation*
   log transform.
4. `STAGATE.Cal_Spatial_Net(adata, rad_cutoff=150)` -- *Constructing the spatial network*
   build the spatial graph.
5. `STAGATE.train_STAGATE(adata, alpha=0)` -- *Running STAGATE*
   train the graph autoencoder (alpha=0: no reconstruction term).
6. `STAGATE.mclust_R(adata, used_obsm='STAGATE', num_cluster=7)` -- *Running STAGATE*
   cluster the embedding into domains.

## Where it lives

`statools.stagate` -- the schema above is emitted from this signature, so
`python -m statools schema stagate` is the authoritative copy at call time.
