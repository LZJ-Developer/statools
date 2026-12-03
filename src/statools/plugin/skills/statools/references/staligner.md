# staligner

## Use when
- Two or more sections of the same tissue should share one domain
  labelling, so "domain 3" means the same region in every section
  rather than two independent partitions.
- The sections are the same species and modality (counts plus x/y);
  no homolog table is needed.
- The user wants a joint embedding (`obsm['STAligner']`) as well as
  the domains, to inspect where the sections were pulled together.

## Not for
- One section: use stagate; a single section has no cross-section
  term and this tool refuses it.
- Sections of different species, where genes do not share names: use
  stacame, which carries a homolog map.
- A spatial-ATAC section: use seareg.
- Marker genes per domain: use stamarker.
- Two sections on different coordinate scales: one radius is applied
  to every section; the density refusal names the section that does
  not fit, and stacame has a per-section cutoff instead.

## Writes
- `data.obs['domain']`: the joint 0-based domain id per spot, in the
  input's row order. One label covers every section.
- `data.obsm['STAligner']`: the (n, 30) joint latent, the embedding
  the domains were cut from.
- `data.uns['STAligner_summary']`: the summary the array form
  returns, including `slices_by_domain` -- how many spots of each
  section land in each domain, which is the per-section check the
  product card names.
- `data.uns['statools']`: provenance and the run record.
  The section column named by `slice_key` is read and left as it is;
  the array form returns the same arrays in a `StalignerResult`.

The clustering engine is part of the result. `cluster` names it
(`"mclust_eee"`, the tutorials' engine, is the default) and
`provenance['params']['cluster']` carries the resolved name; quote that
name whenever you quote a domain number, because the same STAligner latent
scores 0.3241 under k-means and 0.6080 under mclust EEE. The 0.6080 is the
L2 driver's ARI on the four DLPFC sections against published layer labels;
this entry does not compute an ARI because it never sees the labels.

The defaults are the tutorial's and the L2 driver's protocol: per-section
`seurat_v3` top-5000, radius 150, 1,000 epochs = 500 plain + 500 triplet,
`knn_neigh` 50, rebuilt every 100 epochs. The measured facts and every
deviation -- including the shared float32 normalisation, the self-loops the
driver adds and upstream's `Cal_Spatial_Net` does not, and the PCA warm
start used only when `pretrain_epochs=0` -- are in the module docstring.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> base = np.array([[10.0 * (i % 12), 10.0 * (i // 12)] for i in range(120)])
>>> coords = np.vstack([base, base + np.array([0.0, 300.0])])
>>> slices = np.array(["A"] * 120 + ["B"] * 120)
>>> x = rng.poisson(2.0, size=(240, 300)).astype(np.float32)
>>> x[:, :30] += np.repeat([0.0, 1.0], 120)[:, None] * 3.0
>>> res = staligner({"x": x, "coords": coords, "slices": slices},
...                 n_domains=3, n_epochs=10, pretrain_epochs=0, n_hvg=500,
...                 hvg_flavor="seurat", radius=20, k_mnn=5, rebuild_every=5,
...                 cluster=lambda z, k: np.arange(len(z)) % int(k),
...                 cluster_name="test_mod")
>>> res.embedding.shape, res.labels.shape, res.slices.shape
((240, 30), (240,), (240,))
>>> res.provenance["tool"], res.provenance["seed"]
('staligner', 42)
```

## Before you run this

**The input must carry**

- two or more sections of the same tissue (refused as `invalid_experiment`)
- a gene vocabulary the sections share (refused as `too_few_shared_genes`)

**A wrong answer looks like**

- o
- n
- e
-  
- l
- a
- t
- e
- n
- t
-  
- q
- u
- o
- t
- e
- d
-  
- w
- i
- t
- h
-  
- t
- w
- o
-  
- c
- l
- u
- s
- t
- e
- r
- e
- r
- s
- :
-  
- 0
- .
- 3
- 2
- 4
- 1
-  
- u
- n
- d
- e
- r
-  
- k
- -
- m
- e
- a
- n
- s
- ,
-  
- 0
- .
- 6
- 0
- 8
- 0
-  
- u
- n
- d
- e
- r
-  
- m
- c
- l
- u
- s
- t
-  
- E
- E
- E

**Cost.** GPU; 14,364 spots x 1,000 epochs take 90.0 s (RTX 5090)

**Parity with upstream.** `close` -- ARI 0.6080 vs the tutorial's 0.6260 under the same mclust EEE (docs/acceptance.md, STAligner row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts), 'coords' (n x 2), and a section label per spot under 'slices' (or the key named by slice_key). |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. |
| `slice_key` | str | `slice` |  | obs column (or dict key) naming the section each spot came from. At least two sections are required; the same label means 'same section', and a section's spots must be contiguous only in the sense that their rows share it. |
| `n_domains` | int | `7` | 2 .. 20 | Number of domains the joint embedding is cut into. The default is the count the authors' tutorial uses. One partition covers every section, so every section reads the same label for the same region -- that is the claim the per-section counts in the summary can check. |
| `radius` | int | None | `150` | 1 .. 1000 | Radius-graph cutoff in coordinate units, applied to every section. The default is the tutorial's 150 on Visium pixels. None derives one per section from its measured nearest-neighbour spacing (~2x nn_p50). A radius leaving any section's median degree outside [2, 30] is refused with the radius measured on the section that failed. |
| `n_epochs` | int | `1000` | 10 .. 5000 | Total training epochs: pretrain_epochs of reconstruction plus the rest with the triplet term. The L2 driver and the tutorial both use 1000. A pilot run cuts it near the floor but must stay above pretrain_epochs. |
| `pretrain_epochs` | int | `500` | 0 .. 5000 | Reconstruction-only epochs before the triplet term joins. Must be below n_epochs, or the alignment phase never runs and the result is stagate wearing an aligner's name; that is refused rather than silently reported as aligned. |
| `n_hvg` | int | `5000` | 500 .. 20000 | Genes ranked per section, on that section's raw counts; the model sees only the intersection of the sections' lists, which can be far smaller. Clamped to the gene count. The tutorial's and the measured row's value is 5000; the product card's own default is 3000. |
| `hvg_flavor` | str | `seurat_v3` | seurat, seurat_v3 | 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep], which is the tutorial's selection; 'seurat' ranks normalised variance and needs only numpy. The two select different gene sets; the intersection is what the model trains on. |
| `k_mnn` | int | `50` | 1 .. 200 | Neighbours per direction in the cross-section MNN search. A section pair's anchors are the mutual pairs among its two kNN sets; every anchor contributes one triplet per pair. Must not exceed the smallest section's spot count -- that is refused with the count to retry. |
| `rebuild_every` | int | `100` | 1 .. 1000 | Epochs between MNN rebuilds. The triplets are rebuilt from the model's own current latent, not from a fixed projection; a stale set pulls the encoder back toward structure it has already left. |
| `margin` | float | `1.0` | 0.0 .. 10.0 | TripletMarginLoss margin. Larger values demand a wider anchor-positive/negative gap and are more aggressive; a triplet already beyond it sends no gradient. |
| `seed` | int | `42` |  | Seed for the initial weights and the MNN negative draws. The MNN anchor order is read from a Python set, so a same-seed run in another process can differ unless PYTHONHASHSEED is pinned. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns the joint latent into domains. 'mclust_eee' is the engine the tutorials use and the L2 row measured. The engine is part of the result: the same latent scores 0.3241 under k-means against 0.6080 under mclust EEE, so quote the engine with any domain number. A callable is a test hook only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_staligner.py's measured protocol: 1000 epochs = 500 plain + 500 triplet, 90.0 s on four DLPFC sections; train_STAligner.py's default n_epochs=1000 with a hard-coded range(0, 500) pretrain.
- `pretrain_epochs` -- no computable basis; name the evidence: train_STAligner.py:170 hard-codes 500 pretrain epochs; tools/run_l2_staligner.py's third argv default is 500.
- `n_hvg` -- no computable basis; name the evidence: Tutorial_DLPFC.md:70: highly_variable_genes(flavor='seurat_v3', n_top_genes=5000) per section before ad.concat; tools/run_l2_staligner.py: 5000 per section on four DLPFC sections leaves 1,125 shared genes.
- `hvg_flavor` -- no computable basis; name the evidence: Tutorial_DLPFC.md:70 uses flavor='seurat_v3' on raw counts before normalising; tools/run_l2_staligner.py's --prep switch shows the two sets share only 277 of 1,125 genes on the L2 data.
- `k_mnn` -- no computable basis; name the evidence: Tutorial_DLPFC.md:117 passes knn_neigh=50; tools/run_l2_staligner.py's second argv default is 50.
- `rebuild_every` -- no computable basis; name the evidence: train_STAligner.py:186 rebuilds when epoch % 100 == 0 after the pretrain; tools/run_l2_staligner.py measured that building the triplets once from a fixed PCA made ARI fall with more training.
- `margin` -- no computable basis; name the evidence: upstream's TripletMarginLoss(margin=margin) is called with the function's default margin=1.0.
- `seed` -- no computable basis; name the evidence: tools/run_l2_staligner.py uses seed 42; the product card records two same-seed runs differing until PYTHONHASHSEED was pinned.

## What you get
**Array/dict form** returns `StalignerResult`: `embedding` (ndarray), `labels` (ndarray), `slices` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obs['domain']` -- the joint 0-based domain id per spot, in the input's row order. One label covers every section
- `data.obsm['STAligner']` -- the (n, 30) joint latent, the embedding the domains were cut from
- `data.uns['STAligner_summary']` -- the summary the array form returns, including `slices_by_domain` -- how many spots of each section land in each domain, which is the per-section check the product card names
- `data.uns['statools']` -- provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial on four adjacent DLPFC sections (`train_STAligner.py:170-232`,
features at `Tutorial_DLPFC.md:70`), in the order it runs it. This repository's `tools/run_l2_staligner.py`
reproduces it on 151673-151676 (`--data=t2` runs the twelve); numbers are in `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=5000)` per section, before `ad.concat` -- *Features*
   rank raw counts per section and keep the columns every section selected (1,125 here).
2. `sc.pp.normalize_total(adata, target_sum=1e4)` then `sc.pp.log1p(adata)` -- *Features*
   normalise and log the shared block after subsetting, so its size factor is that block's total.
3. `ST_utils.Cal_Spatial_Net(adata, rad_cutoff=150)` per section, joined block-diagonally -- *Spatial network*
   one radius-150 graph per section, edge indices offset so no edge crosses sections.
4. `loss = mse(rec, x)` for `pretrain_epochs=500`, then `loss + TripletMarginLoss(margin=1.0, p=2)` -- *Training*
   reconstruction only first, then the triplet term, its set rebuilt every 100 epochs from the model's own latent (`mnn_utils.create_dictionary_mnn`).
5. `ST_utils.mclust_R(adata, num_cluster=7)` -- *Clustering*
   the tutorials' engine, so one label means the same region in every section.

The driver appends self-loops that upstream's `Cal_Spatial_Net` leaves commented out, and takes the tutorial's per-section `seurat_v3` feature block by default (`--prep=port` swaps in the tool's own normalised-variance ranking).

## Where it lives

`statools.staligner` -- the schema above is emitted from this signature, so
`python -m statools schema staligner` is the authoritative copy at call time.
