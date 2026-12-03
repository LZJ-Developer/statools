# stacame

## Use when
- Two or more sections come from the same tissue in different species
  and the user wants domains comparable *across* species.
- The user asks to transfer annotations from one species' section to
  another's by matching tissue architecture.

## Not for
- A single section: use stagate.
- Sections of the same species: use staligner (it has no species term).
- Marker genes: use stamarker.

## Writes
- `obsm['X_stacame']`: the joint latent, one row per spot of that
  section.
- `obs['stacame_domain']`: domain label per spot, comparable across
  sections rather than numbered within one.
  The AnnData form returns the same objects; the array form returns a
  `StacameResult` with those arrays keyed by section. The run's
  provenance and record are published in `uns['statools']`.

The clustering engine is part of the result. `cluster` names it
(`"mclust_eee"`, the tutorials' engine, is the default) and
`provenance['params']['cluster']` carries the resolved name; quote that
name whenever you quote a domain count or an ARI, because another engine
partitions the same latent differently. A callable is a test hook and must
be named with `cluster_name`.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> genes = [f"g{i}" for i in range(60)]
>>> secs = {name: {"x": rng.poisson(2.0, size=(n, 60)).astype("float32"),
...                "coords": rng.uniform(0, 400, size=(n, 2)),
...                "genes": genes}
...         for name, n in (("mouse", 70), ("human", 60))}
>>> res = stacame(secs, homolog_map={"mouse": genes, "human": genes},
...               n_domains=2, n_epochs=5, pretrain_epochs=0, n_hvg=50,
...               n_homo=20, hvg_flavor="seurat",
...               cluster=lambda z, k: np.zeros(len(z), int),
...               cluster_name="test_zeros")
>>> sorted(res.labels), res.embedding["human"].shape
(['human', 'mouse'], (60, 30))
```

## Before you run this

**The input must carry**

- two sections plus a homolog map (refused as `incompatible_experiment`)
- enough homologs to build the joint block (refused as `too_few_shared_genes`)

**A wrong answer looks like**

- a
- n
-  
- A
- R
- I
-  
- t
- h
- a
- t
-  
- r
- e
- f
- l
- e
- c
- t
- s
-  
- t
- h
- e
-  
- h
- o
- m
- o
- l
- o
- g
-  
- m
- a
- p
-  
- r
- a
- t
- h
- e
- r
-  
- t
- h
- a
- n
-  
- t
- h
- e
-  
- a
- l
- i
- g
- n
- m
- e
- n
- t
- ;
-  
- t
- h
- e
-  
- r
- e
- c
- o
- r
- d
-  
- s
- e
- p
- a
- r
- a
- t
- e
- s
-  
- r
- e
- q
- u
- e
- s
- t
- e
- d
-  
- f
- r
- o
- m
-  
- u
- s
- e
- d
-  
- p
- a
- i
- r
- s

**Cost.** GPU; 108 ms/epoch at 21,986 spots x 200/500 PCA; the MERFISH tutorial (1,500 epochs) about 60 s per seed (RTX 5090)

**Parity with upstream.** `within_spread` -- mouse 0.697-0.810 / human 0.446-0.546 over seeds 666/0/1 against the tutorial's 0.644 / 0.423; graph structure exact (docs/acceptance.md, STACAME row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | dict | required |  | Two or more sections, keyed by species or section name. Each value is an AnnData-like object (counts in .X or .layers['counts'], coordinates in .obsm['spatial']) or a dict with 'x' (spots x genes counts) and 'coords'. |
| `homolog_map` | Any | required |  | Homolog table: one column per key of `data`, one row per homolog group, giving that species' gene name in that column. Rows whose genes are missing from a section are dropped. A list of tuples, a dict of columns, or a pandas DataFrame; at most `n_homo` rows are used. |
| `n_domains` | int | None | `9` | 2 .. 20 | Domains per section. The default is the count the authors' tutorial uses. None asks the engine's BIC sweep over G in 4..12 to choose per section; that sweep does not recover an annotation's own count, so treat it as a reading. |
| `n_epochs` | int | `1500` | 10 .. 5000 | Joint-phase epochs; the tool's whole joint budget. |
| `pretrain_epochs` | int | `500` | 0 .. 2000 | Per-species STAGATE pretraining epochs. The network is built for the first species and continued on the next, as upstream does. |
| `n_hvg` | int | `150` | 50 .. 5000 | Genes per species ranked by variance; the homolog genes are subtracted from that ranking to form the species-specific block. |
| `n_homo` | int | `200` | 20 .. 2000 | Homolog groups kept for the shared block, in table order. |
| `target_sum` | Any | `10000.0` |  | Library-size target for normalize_total. A number, or a dict keyed by species when the sections were sequenced to different depths (the MERFISH tutorial uses 1e3 for mouse and 1e4 for human). |
| `radius` | Any | None |  | Radius-graph cutoff in the input's coordinate units: a number or a dict keyed by species. None derives one per section from its measured spacing. |
| `spatial_key` | str | `spatial` |  | obsm key holding coordinates, when the section is an AnnData-like object. |
| `hvg_flavor` | str | `seurat_v3` | seurat, seurat_v3 | 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep]; 'seurat' ranks normalised variance. |
| `concate_pca_dim` | int | `200` | 8 .. 500 | Width of the PCA the decoder reconstructs (merge_X is scaled, then reduced to this rank). |
| `aux_pca_dim` | int | `32` | 8 .. 200 | Width of the joint homolog PCA the second encoder reads. |
| `mnn_k` | int | `1` | 1 .. 50 | Neighbours per direction in the mutual cross-species pairing; 1 is the MERFISH tutorial's value. |
| `mnn_pca_dim` | int | `50` | 0 .. 200 | Components of the homolog PCA the mutual pairing runs in. Upstream's `pca_dim_before_mnn` with `if_pca_before_mnn=True` is 50, and the tutorials set it; 0 pairs on the raw homolog block, which is what this tool did before 2026-12-03 and why 61,605 spots yielded only eight mutual pairs. |
| `tri_beta` | float | `1.0` | 0.0 .. 100.0 | Weight of the triplet terms. |
| `mmd_beta` | float | `5.0` | 0.0 .. 100.0 | Weight of the MMD term. |
| `gan_beta` | float | `10.0` | 0.0 .. 100.0 | Weight of the adversarial term. |
| `gan_epoch` | int | `5` | 1 .. 20 | Discriminator steps per joint epoch. |
| `seed` | int | `666` |  | Seed for weights, the MNN negatives and the joint shuffle. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns each section's latent into domains. 'mclust_eee' is the engine the tutorials use; it is the default. The engine is part of the result: quote it with every domain number, because another engine partitions the same latent differently. A callable is accepted for tests and doctests only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine; the name travels in the provenance next to the domains it produced. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.

## What you get
**Array/dict form** returns `StacameResult`: `embedding` (dict), `labels` (dict), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `obsm['X_stacame']` -- the joint latent, one row per spot of that section
- `obs['stacame_domain']` -- domain label per spot, comparable across sections rather than numbered within one
- `uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stacame/Tutorial1_DLPFC.md`), in the order it
runs it. the source repository's `tools/run_l2_stacame.py` reproduces this path on a tutorial
section; the numbers it produces are in that repository's `docs/acceptance.md`.

1. `STACAME_processer = STACAME.STACAME_processer(root_data_path=root_data_path,` -- *Process of datasets*
   Configures the processer: per-section radius spatial graph, ortholog column, normalisation and HVG counts..
2. `adata_dict, triplet_ind_species_dict, edge_ndarray_species, adata_whole = STACAME_processer.load_process_adata()` -- *Process of datasets*
   Builds each section's neighbour graph and returns the per-section data, cross-species triplets and concatenated matrix..
3. `sc.pp.highly_variable_genes(adata_whole, flavor='seurat_v3', n_top_genes=3000)` -- *Process of datasets*
   Selects 3000 seurat_v3 HVGs on the concatenated matrix for the auxiliary branch..
4. `sc.tl.pca(adata_whole, svd_solver='arpack', n_comps=50)` -- *Process of datasets*
   Computes the 50-component PCA the trainer uses as its auxiliary reference..
5. `adata_whole = adata_whole[:, adata_whole.var.highly_variable].copy()` -- *Process of datasets*
   Restricts the auxiliary matrix to those HVGs so it matches the PCA..
6. `adata_whole.X = scipy.sparse.csr_matrix(adata_whole.X)` -- *Process of datasets*
   Stores the HVG matrix as CSR for batched indexing during training..
7. `trainer = STACAME_trainer(adata_dict, ` -- *Running STACAME*
   Configures STAGATE pretraining plus joint training with the triplet, MMD, GAN and structure terms..
8. `adata_species_dict = trainer.run()` -- *Running STACAME*
   Runs the pretrain and joint epochs and returns each section carrying obsm['STACAME']..
9. `adata_embedding = merge_embedding(adata_dict, key_umap = 'STACAME')` -- *Save embeddings*
   Merges the sections into one AnnData whose obsm['STACAME'] is the joint embedding..
10. `STACAME.mclust_R(adata_embedding, num_cluster=num_clusters, used_obsm='STACAME')` -- *Visualization of shared mclust clusters and ARI*
   Clusters the joint embedding with mclust at a fixed cluster count to give the domains..

## Where it lives

`statools.stacame` -- the schema above is emitted from this signature, so
`python -m statools schema stacame` is the authoritative copy at call time.
