# stavag

## Use when
- The user asks which genes vary along a spatial axis, and wants the
  ranking the lab's STAVAG produces rather than a scanpy default.
- The user wants a second axis as a control: one table per coordinate,
  so a gene that ranks on x and not on y is visible.
- The user asks for the reported genes grouped into co-expressed
  modules, with the linkage left visible rather than only the cut.
- The user wants a shuffled-baseline check (`num_perm=1`) or a
  per-gene p-value (`num_perm>=100`) on the same statistic.

## Not for
- Spatial domains of spots, or per-domain markers: use stagate or
  stamarker; this tool ranks genes and does not partition spots.
- A p-value from the default `num_perm=1`: one shuffled refit and a
  percentile cut is a baseline, not a test. Use `num_perm>=100`.
- More than four coordinate columns: upstream's `generate_coord_dict`
  refuses `n_dim > 4`.
- A section with fewer than 100 spots, a sparse/raw matrix with NaN or
  negative counts, or a gene outside the `n_hvg` cap: those are
  refused with the reason rather than silently dropped.

## Writes
- `data.uns['STAVAG_dvgs']`: `{axis: {'Feature', 'Importance', ...}}`
  -- the card's export columns, plus `sps` on the single-baseline
  branch or `null_mean`/`pval` on the empirical branch. `Feature`
  holds gene labels from `var_names` when present, original column
  indices otherwise.
- `data.uns['STAVAG_tvgs']`: the same table for the temporal axis,
  when `temporal_key` is set.
- `data.uns['STAVAG_modules']`: `{'gene', 'linkage', 'corr',
  'labels', 'sizes'}` -- the genes that entered, the complete-linkage
  matrix, the gene-by-gene correlation, the `n_modules` labels and
  the sorted cluster sizes.
- `data.uns['STAVAG_summary']`: the same summary the array form
  returns -- the per-axis DVG counts, the module cut and sizes, and
  which quantities are model-inferred.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same tables in a `StavagResult`.
  `data.X` is never written.

Measured facts, and what is not claimed
  On tutorial Case I (cSCC, 666 spots x 17,138 genes; the driver takes
  17.6 s) the pipeline reports 78 DVGs on x and 67 on y from a 2,000-gene
  variance cap, and a complete-linkage cut at 6 gives module sizes
  [5, 11, 17, 23, 32, 46]; the export columns are `Feature,
  Importance`. The tutorial prints no number -- a dendrogram and six
  modules -- so there is no published value to compare, and this entry
  does not claim an ARI, a recovery of those module sizes, or a
  biological interpretation of any gene. The statistic is held against
  upstream's own `DVG_detection` / `TVG_detection` / `gene_modules`
  in-process at a pinned seed by `tests/check_stavag.py` (measured
  difference 0.0 against a 1e-12 bar).

The defaults are `tools/run_l2_stavag.py`'s protocol. The measured
matrix is library-size normalised to 1e4 and `log1p`'d on the host; the
authors' notebook does the same with scanpy. `n_hvg` is a variance cap
standing in for scanpy's HVG subsetting, and upstream pins no booster
seed, while every fit here carries `random_state=seed`.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
>>> rng = np.random.RandomState(0)
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :10] += (coords[:, 0] / 100.0)[:, None] * 2.0
>>> x[:, 10:20] += (coords[:, 1] / 100.0)[:, None] * 2.0
>>> names = [f"g{i}" for i in range(300)]
>>> res = stavag({"x": x, "coords": coords, "genes": names})
>>> sorted(res.dvgs)
['x', 'y']
>>> res.summary["n_hvg_used"]
300
>>> res.modules is not None and res.module_labels is not None
True
>>> res.provenance["tool"], res.provenance["seed"]
('stavag', 0)
```

## Before you run this

**The input must carry**

- raw counts (refused as `invalid_data_type`)
- coordinates for a spatial axis (refused as `missing_spatial`)

**A wrong answer looks like**

- m
- o
- d
- u
- l
- e
- s
-  
- t
- h
- a
- t
-  
- s
- h
- i
- f
- t
-  
- w
- h
- e
- n
-  
- t
- h
- e
-  
- D
- V
- G
-  
- u
- n
- i
- o
- n
-  
- s
- h
- i
- f
- t
- s
- ;
-  
- q
- u
- o
- t
- e
-  
- t
- h
- e
-  
- r
- u
- l
- e
-  
- t
- h
- a
- t
-  
- s
- e
- l
- e
- c
- t
- e
- d
-  
- t
- h
- e
-  
- g
- e
- n
- e
- s

**Cost.** CPU (LightGBM); tutorial Case I, 666 spots x 17,138 genes, 17.6 s

**Parity with upstream.** `structural` -- the tutorial prints a dendrogram and a module count, not a number; the statistic is compared in-process at a pinned seed (docs/acceptance.md, STAVAG row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G counts), 'coords' (n x 2), and optionally 'genes' and 'obs'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. Two to four columns; each is one fitted spatial axis (x, y, z, a). |
| `n_hvg` | int | `2000` | 500 .. 10000 | Gene universe, capped by variance on the normalised matrix before any fit; clamped to the input's gene count. A gene outside this set can never appear in any table, so it also bounds the module pass. |
| `threshold` | float | `0.05` | 0.001 .. 0.5 | The cut. With num_perm=1 it is the quantile of one shuffled baseline's importance vector that a gene must exceed; with num_perm>=100 it is the per-gene p-value ceiling. The card's window is [0.001, 0.5]; upstream's default is 0.05. |
| `num_perm` | int | `1` | 1 .. 1000 | 1 is upstream's single row-shuffled baseline and a percentile cut, not a p-value; 100..1000 refits an empirical null and reports a per-gene p-value. Values 2..99 have no upstream path and are refused. |
| `sps` | bool | `False` |  | Only on the num_perm=1 branch: keep every gene, sorted by gain, and add STAVAG's right-tail proportion against the one shuffled baseline (the tutorial's 'sps'). Ignored when num_perm>=100, as upstream ignores it. |
| `temporal_key` | str | None | None |  | obs column (or dict key) with one numeric value per spot, for the temporal axis TVG_detection fits. None keeps the tool spatial-only, as the tutorial's Case I is. |
| `modules` | bool | `True` |  | Cluster the reported genes by expression correlation with complete linkage. False skips the pass and returns no modules, rather than returning an empty one. |
| `n_module_genes` | int | `1000` | 2 .. 2000 | Cap on how many reported genes enter the module pass, in x-then-y-then-T report order, deduplicated. Upstream has no cap; the driver's 1000 does not bind on the tutorial's reported list. |
| `n_modules` | int | `6` | 2 .. 100 | Where the returned complete linkage is cut, as scipy's fcluster(maxclust). 6 is the tutorial's cut; it is a choice about this dendrogram, not a discovered count. Ignored when modules=False; a cut larger than the gene count gives one singleton module per gene. |
| `seed` | int | `0` |  | Seed for the booster's random_state on every fit and for the row shuffles. Upstream pins neither, so a pinned run differs from its unpinned one; at seed 0 the shuffles are upstream's exactly. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_hvg` -- no computable basis; name the evidence: tools/run_l2_stavag.py caps the 17,138-gene Case I matrix at 2,000 genes by variance; its 78/67 DVG counts are 2,000-gene numbers; the card's note: a gene outside the HVG set can never appear in any table.
- `threshold` -- no computable basis; name the evidence: upstream DVG_detection/TVG_detection default threshold=0.05 (STAVAG.py:76, 109, 281); the card's accepted window is [0.001, 0.5].
- `num_perm` -- no computable basis; name the evidence: STAVAG.py:211 raises for num_perm < 100 on the empirical branch; the card accepts 1 or 100..1000; tools/run_l2_stavag.py runs the single-baseline branch.
- `n_module_genes` -- no computable basis; name the evidence: tools/run_l2_stavag.py calls stavag(..., modules=True, n_module_genes=1000); the tutorial reports 134 distinct genes across both axes, so the cap does not bind; upstream gene_modules clusters every gene it is handed (STAVAG.py:437).
- `n_modules` -- no computable basis; name the evidence: tools/run_l2_stavag.py: fcluster(modules.linkage, 6, criterion='maxclust') gives sizes [5, 11, 17, 23, 32, 46]; upstream's gene_modules returns the linkage only; the cut is the caller's.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stavag.py passes seed=0; upstream sets np.random.seed(0) for the shuffles and passes no random_state to the booster (kernels/stavag.py's module docstring).

## What you get
**Array/dict form** returns `StavagResult`: `dvgs` (dict), `tvgs` (any), `modules` (any), `module_labels` (ndarray | NoneType), `module_sizes` (list | NoneType), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.uns['STAVAG_dvgs']` -- `{axis: {'Feature', 'Importance', ...}}` -- the card's export columns, plus `sps` on the single-baseline branch or `null_mean`/`pval` on the empirical branch. `Feature` holds gene labels from `var_names` when present, original column indices otherwise
- `data.uns['STAVAG_tvgs']` -- the same table for the temporal axis, when `temporal_key` is set
- `data.uns['STAVAG_modules']` -- `{'gene', 'linkage', 'corr', 'labels', 'sizes'}` -- the genes that entered, the complete-linkage matrix, the gene-by-gene correlation, the `n_modules` labels and the sorted cluster sizes
- `data.uns['STAVAG_summary']` -- the same summary the array form returns -- the per-axis DVG counts, the module cut and sizes, and which quantities are model-inferred
- `data.uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stavag/Case_I_STAVAG_on_2D_cSCC_data.md`), in the order it
runs it. The source repository's `tools/run_l2_stavag.py` reproduces this path on tutorial Case I;
its record is in that repository's `docs/acceptance.md`.

1. `sc.pp.normalize_total(adata, target_sum=1e4)` -- *Data loading*
   library-size normalise the counts.
2. `sc.pp.log1p(adata)` -- *Data loading*
   log transform.
3. `coord_dict = STAVAG.DVG_detection(adata, coords, threshold=0.05)` -- *Detect DVGs along y axis*
   fit one gain-importance booster per axis and keep genes above the shuffled baseline.
4. `Z, corr, df = STAVAG.gene_modules(adata, DVG_along_y_axis)` -- *Gene modules detection*
   correlate the y-axis DVGs and build their complete linkage.
5. `clusters = fcluster(Z, 6, criterion='maxclust')` -- *Gene modules detection*
   cut the dendrogram into six modules.

The L2 driver caps the gene universe at 2,000 by variance before `DVG_detection` -- the port's stand-in for scanpy's HVG subsetting -- and pins the booster seed where upstream leaves it unset.

## Where it lives

`statools.stavag` -- the schema above is emitted from this signature, so
`python -m statools schema stavag` is the authoritative copy at call time.
