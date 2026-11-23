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
- `uns['statools']`: provenance.
  The AnnData form returns the same objects; the array form returns a
  `StacameResult` with those arrays keyed by section.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> genes = [f"g{i}" for i in range(60)]
>>> secs = {name: {"x": rng.poisson(2.0, size=(n, 60)).astype("float32"),
...                "coords": rng.uniform(0, 400, size=(n, 2))}
...         for name, n in (("mouse", 70), ("human", 60))}
>>> res = stacame(secs, homolog_map={"mouse": genes, "human": genes},
...               n_domains=2, n_epochs=5, pretrain_epochs=0, n_hvg=50,
...               n_homo=20, hvg_flavor="seurat",
...               cluster=lambda z, k: np.zeros(len(z), int))
>>> sorted(res.labels), res.embedding["human"].shape
(['human', 'mouse'], (60, 30))
```

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | dict | required |  | Two or more sections, keyed by species or section name. Each value is an AnnData-like object (counts in .X or .layers['counts'], coordinates in .obsm['spatial']) or a dict with 'x' (spots x genes counts) and 'coords'. |
| `homolog_map` | Any | required |  | Homolog table: one column per key of `data`, one row per homolog group, giving that species' gene name in that column. Rows whose genes are missing from a section are dropped. A list of tuples, a dict of columns, or a pandas DataFrame; at most `n_homo` rows are used. |
| `n_domains` | int | `9` | 2 .. 20 | Domains per section. Clustering is fitted once at exactly this count. |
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
| `tri_beta` | float | `1.0` | 0.0 .. 100.0 | Weight of the triplet terms. |
| `mmd_beta` | float | `5.0` | 0.0 .. 100.0 | Weight of the MMD term. |
| `gan_beta` | float | `10.0` | 0.0 .. 100.0 | Weight of the adversarial term. |
| `gan_epoch` | int | `5` | 1 .. 20 | Discriminator steps per joint epoch. |
| `seed` | int | `666` |  | Seed for weights, the MNN negatives and the joint shuffle. |
| `cluster` | collections.abc.Callable[[numpy.ndarray, int], numpy.ndarray] | None | None |  | Optional (embedding, n_domains) -> labels callable. When None the mclust_py engine (EEE) is used. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; a sweep that records the value chosen and why it stopped; a stated biological prior.

The tutorial's path -- the call sequence `tools/run_l2_stacame.py` reproduces --
is [docs/recipes/stacame.md](../../../docs/recipes/stacame.md).

## Returns

`Any`

## Where it lives

`statools.stacame` -- the schema above is emitted from this signature, so
`python -m statools schema stacame` is the authoritative copy at call time.
