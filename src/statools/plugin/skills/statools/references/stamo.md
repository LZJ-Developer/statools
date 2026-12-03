# stamo

## Use when
- The user has two modalities measured on the same spots -- the
  validated case is RNA plus CUT&Tag chromatin accessibility -- and
  wants one joint latent and one domain partition across both.
- The user asks whether the two modalities put the same spots in the
  same domains: the independent per-modality partitions and their ARI
  are reported next to the joint one.
- The user has a guidance graph over the features (or accepts the
  rank-paired fallback) and wants the port's graph encoder, collate and
  epoch loop to fit it torch-free.

## Not for
- One modality: use stagate (domains) or seareg (a spot x peak matrix).
- Two sections of the same tissue, or two species: use staligner or
  stacame; this entry pairs rows, not tissue regions.
- A tutorial-level STAMO reproduction: upstream's pretrain -> FGW
  anchor pairing -> fine-tune-with-adopted-weights run needs torch and
  lives in the workbench runner. This entry is one fit stage from a
  fresh initialisation.
- Genomic guidance from a GTF, or the peak LSI representation: the
  caller supplies the edges and the representation. Nothing here reads
  a GTF or runs bedtools.
- A section whose dense n x n spatial adjacency (4 n^2 bytes per
  modality, held twice: once per dataset and once in the inference
  step) does not fit. The workbench's batched encoder is the path for
  that scale; this entry's inference pass is full-batch.

## Writes
- `data[m].obsm['STAMO']`: that modality's `(n_spots, latent_dim)`
  posterior mean.
- `data[m].obs['STAMO_domain']`: that modality's slice of the joint
  partition, 0-based.
- `data[m].obs['STAMO_domain_own']`: the independent partition of
  that modality's own latent, absent when
  `skip_unimodal_clustering` is set.
- `data[m].uns['STAMO_summary']`: the domain sizes, the
  between-modality ARI and `summary['evidence']`, which labels every
  model output as model-inferred.
- `data[m].uns['statools']`: the provenance and the run record.
  No expression matrix or reconstruction layer is written, and `.X` is
  never modified. The array form (a mapping of plain dicts) returns a
  `StamoResult` with the same arrays instead.

The tutorial prints no accuracy -- it plots a joint UMAP, the domains on
both sections and one cross-predicted marker -- so this entry has no L2
number to reproduce and does not claim one. What is measured is the port:
one step against a float64 transcription (`check_stamo`) and the host
side against upstream's own classes (`check_stamo_loop`, 256 quantities,
worst 0.07x its bar). The defaults are the L2 driver's protocol, with the
deviations and their consequences in the module docstring; the one
default that is only the product card's choice is `n_domains=7`, because
the tutorial's leiden@1.3 names no count. The spatial graph is the shared
symmetric radius graph, and the modalities are paired by row order, not by
the FGW anchor mapping.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> coords = np.array([[i, j] for i in range(12) for j in range(10)],
...                   np.float64)
>>> data = {}
>>> for name, shift in (("RNA", 0.0), ("CT", 0.3)):
...     x = rng.poisson(1.0 + shift, size=(120, 60)).astype(np.float32)
...     x[:, 0] += (coords[:, 0] > 5).astype(np.float32) * 3.0
...     data[name] = {"x": x, "coords": coords}
>>> thirds = lambda z, k: (np.arange(z.shape[0]) * k) // z.shape[0]
>>> res = stamo(data, n_domains=3, n_epochs=2, batch_size=60,
...             latent_dim=8, cluster=thirds, cluster_name="test_thirds",
...             skip_unimodal_clustering=True)
>>> res.latent["RNA"].shape, res.joint_latent.shape
((120, 8), (240, 8))
>>> res.labels["RNA"].shape, res.provenance["tool"], res.provenance["seed"]
((120,), 'stamo', 666)
```

## Before you run this

**The input must carry**

- two modalities measured on the same spots (refused as `invalid_data_type`)
- a guidance graph, or coordinates to build one (refused as `missing_spatial`)

**A wrong answer looks like**

- a lambda weight borrowed from another phase reads as a collapsed discriminator
- a joint latent quoted without each modality's own partition

**Cost.** GPU; 206 ms/step, 15.1 s/epoch at 9,370 spots; the 225-epoch run took 3,871.9 s including the clustering tail

**Parity with upstream.** `partial` -- one fit stage vs upstream's pretrain -> FGW -> fine-tune; the 0.7057 vs 0.5029 ARI gap is not like-for-like (docs/acceptance.md, STAMO row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | dict | required |  | Modalities on the same spots, keyed by modality name: two or more values, each an AnnData-like object (obs/obsm/layers, counts in layers['counts'] or .X, coordinates in obsm[spatial_key]) or a dict with 'x' (spots x features counts), 'coords', and optionally 'rep'/'genes'. Row i is the same spot in every modality. |
| `guidance` | Any | None |  | The guidance graph over feature labels: a sequence of edges (u, v[, weight[, sign]]), or {'edges': ...}. u/v are feature names, or integer positions in the concatenated feature order; weight defaults to 1.0 and sign to +1. Every feature without a self-loop gets one. None builds the rank-paired cross-modality graph -- feature rank i in one modality linked to rank i in the others -- which encodes rank adjacency, not genomics. |
| `spatial_key` | str | `spatial` |  | obsm key holding a modality's coordinates, in that section's own coordinate units. |
| `rep_key` | str | None | `X_feat` |  | obsm key holding a modality's encoder representation (the workbench's X_feat). None disables the lookup. A dict modality uses 'rep' or 'representation' regardless. When neither is present the representation is derived from the counts by library-size normalisation + log1p -- for peaks that is not the tutorial's LSI. |
| `coords` | Any | None |  | Shared (n_spots, 2) coordinates for modalities that carry none; a modality's own coordinates win. Use this when the two modalities are measured on one section. |
| `n_domains` | int | `7` | 2 .. 20 | Domains the joint latent is cut into, and the same count for each modality's own partition. The default is the L2 driver's 7; the tutorial clusters with leiden at resolution 1.3 and names no count, so 7 is a choice, not a measured count. |
| `n_features` | Any | None |  | Features kept per modality before the model: None keeps every feature, an int applies to every modality, a dict keyed by modality name overrides per modality. Only used when no representation is supplied; a supplied representation and a differing selection together are refused. The tutorial's 5,000 genes and 100,000 peaks are the workbench adapter's prep, not this entry's default. |
| `hvg_flavor` | str | `seurat_v3` | seurat, seurat_v3 | Ranking used when n_features selects features: 'seurat_v3' ranks raw counts with scanpy's LOESS (needs statools[prep]); 'seurat' ranks normalised variance and needs only numpy. Unused when a representation is supplied or n_features is None. |
| `radius` | Any | None |  | Radius-graph cutoff in coordinate units: a number for every modality, or a dict keyed by modality name. None derives it per modality from the measured nearest-neighbour spacing (~2x nn_p50); a radius whose measured median degree leaves [2, 30] is refused with a retry. The tutorial's rad_cutoff=1.3 is P22's array unit, not a universal default. |
| `n_epochs` | int | `300` | 1 .. 5000 | Epochs of this entry's one fit stage. The driver asks upstream's two-stage train for 300 epochs per stage; this entry runs one stage, so 300 here is not the tutorial's total budget. A pilot cuts it to 10. |
| `align_burnin` | int | `50` | 0 .. 5000 | Epochs before the learning-rate reductions and early stopping start (the adversarial noise anneals over the same window). 0 disables the burn-in. |
| `latent_dim` | int | `50` | 2 .. 512 | Width of each modality's latent and of the joint latent. |
| `batch_size` | int | `128` | 2 .. 8192 | Spots per minibatch (upstream: `data_batch_size`); the one-fetch cost is this many spots plus each anchor's one-hop neighbours. The graph minibatch is AUTO (ceil(graph.size / 32)). |
| `skip_unimodal_clustering` | bool | `False` |  | Skip the independent per-modality partitions. They are what the between-modality ARI is computed from, so skipping them leaves that reading absent rather than zero. |
| `seed` | int | `666` |  | Base seed: weights, dropout, the reparameterisation noise, the spatial negatives and both dataset shuffles are keyed by it. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns a latent into domains. 'mclust_eee' is the model the product's 'mclust' names (one shared EEE covariance) and the engine the L2 driver ran. A callable is a test hook only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `spatial_key` -- by `the input's obsm keys`: spatial -> the workbench adapter's coordinates.
- `rep_key` -- by `the workbench adapter's obsm keys`: X_feat -> configure_dataset(use_rep='X_feat'), None -> derive the representation from the counts.
- `n_domains` -- no computable basis; name the evidence: tools/run_l2_stamo.py: n_domains=7, the product card's default; the tutorial's Tutorial1_RNA_H3K27ac.ipynb clusters the joint latent with leiden at 1.3 and fixes no G, so no published ARI count exists to default to.
- `n_features` -- no computable basis; name the evidence: tools/run_l2_stamo.py: TUTORIAL n_hvg=5000, n_peak=100000, both selected by the workbench adapter; kernels/stamo.py's module docstring: HVG selection, LSI/PCA and the spatial graph stay the caller's.
- `hvg_flavor` -- no computable basis; name the evidence: the workbench's _hvg_order ranks raw counts with highly_variable_genes(flavor='seurat_v3').
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stamo.py: max_epochs=300, align_burnin=50, batch_size=128; upstream models/__init__.py:190-250 runs the same fit_kws twice (pretrain with align_burnin=inf, then fine-tune).
- `align_burnin` -- no computable basis; name the evidence: tools/run_l2_stamo.py: align_burnin=50.
- `latent_dim` -- no computable basis; name the evidence: tools/run_l2_stamo.py: latent_dim=50; STAMO's configure_dataset/train default is latent_dim=50.
- `batch_size` -- no computable basis; name the evidence: tools/run_l2_stamo.py: data_batch_size=128; upstream STAMOModel.fit's default is 128.
- `skip_unimodal_clustering` -- no computable basis; name the evidence: tools/run_l2_stamo.py: skip_unimodal_clustering=False.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stamo.py: seed=666.
- `cluster` -- no computable basis; name the evidence: tools/run_l2_stamo.py: clustering='mclust'; the adapter maps it to mclust EEE; the engine is part of the result: the same latent under another engine is a different partition.

## What you get
**Array/dict form** returns `StamoResult`: `latent` (dict), `joint_latent` (ndarray), `labels` (dict), `own_labels` (dict | NoneType), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data[m].obsm['STAMO']` -- that modality's `(n_spots, latent_dim)` posterior mean
- `data[m].obs['STAMO_domain']` -- that modality's slice of the joint partition, 0-based
- `data[m].obs['STAMO_domain_own']` -- the independent partition of that modality's own latent, absent when `skip_unimodal_clustering` is set
- `data[m].uns['STAMO_summary']` -- the domain sizes, the between-modality ARI and `summary['evidence']`, which labels every model output as model-inferred
- `data[m].uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stamo/Tutorials/Tutorial1_RNA_H3K27ac.ipynb`), in the order it runs it. `tools/run_l2_stamo.py` reproduces it on the tutorial's P22 pair; what that run produced, and what it is not, are in `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(strna, n_top_genes=5000)` -- *RNA modality*
   keep 5,000 RNA genes as the anchor modality.
2. `Epigenome_preprocess([strcut], n_peak=100000)` -- *CUT&Tag modality*
   100,000 peaks through the LSI block (`utils.py:1165`).
3. `Cal_Spatial_Net(adata, rad_cutoff=1.3)` -- *Spatial graph*
   one radius graph per modality, in P22 array units.
4. `genomics.rna_anchored_guidance_graph(rna, cuttag)` -- *Genomic guidance*
   gene-to-feature edges from the GTF via bedtools (`genomics.py:473`).
5. `models.train(adatas, graph, init_kws={'latent_dim': 50}, fit_kws={'max_epochs': 300, 'align_burnin': 50, 'data_batch_size': 128})` -- *Training*
   pretrain, pair the anchors with FGW, then fine-tune.
6. `sc.tl.leiden(joint_latent, resolution=1.3)` -- *Domains*
   partition the joint latent the notebook's way.

Two runs sit behind those numbers. `tools/run_l2_stamo.py` executes the upstream package through the workbench runner and scores domains with the workbench's tied-GMM engine at 7 instead of the notebook's leiden. `tools/run_l2_stamo_port.py` is this port on the same two files, with three deviations of its own: one fit stage instead of pretrain -> FGW -> fine-tune, log1p counts instead of the LSI block at step 2, and mclust EEE at 7 instead of leiden. Both runs and both ARIs are in `docs/acceptance.md`; because of the deviations the ARI pair is a size, not a ranking.

## Where it lives

`statools.stamo` -- the schema above is emitted from this signature, so
`python -m statools schema stamo` is the authoritative copy at call time.
