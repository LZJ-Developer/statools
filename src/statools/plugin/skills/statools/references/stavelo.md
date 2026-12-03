# stavelo

## Use when
- The user asks in which direction cells move across a section and the
  data carries spliced and unspliced counts in two aligned layers.
- The user wants the gene-space velocity, not a summary score: the
  predicted `ds` is written per gene, next to the `alpha`/`beta`/
  `gamma` rates that produce it.
- The user wants to re-run the tutorial's model on their own section:
  the defaults are the tutorial's parameters and the graph is the
  tutorial's radius graph.

## Not for
- Arrows, a transition matrix, pseudotime, terminal states or latent
  time: those are scvelo's downstream (`velocity_graph`,
  `velocity_pseudotime`, `terminal_states`, `STAVelo.temporal`)
  and are not ported here; this entry ends at the velocity.
- A section without both layers: `layers['spliced']` and
  `layers['unspliced']` are the model's two inputs, so its
  absence is refused rather than replaced by an expression-only path.
- Spatial domains, marker genes or a cell-type call: use stagate,
  stamarker or stascan.
- A slice far above 10,000 spots, or a gene axis far wider than the
  selected set: the observed moments carry a dense `n x n` weight
  matrix and the two layers are densified at the input's gene width, so
  both grow with the input rather than with the model.

## Writes
- `data.layers['STAVelo_velocity']`: `(n_spots, n_vars)` predicted
  `ds` at the input's width; columns outside the selected gene set
  are NaN, because the model covers only that set. Upstream's
  `layers['velocity']`.
- `data.obsm['STAVelo_rates']`: `(n_spots, 3*n_gene)` --
  `alpha | beta | gamma` as three blocks, upstream's
  `obsm['rate']`, on the selected genes in
  `uns['STAVelo_genes']` order.
- `data.obsm['STAVelo_latent']`: the `(n_spots, 30)` encoder
  bottleneck (upstream's `obsm['rep_2']`).
- `data.uns['STAVelo_genes']`: the selected genes' labels, or their
  column indices when the object carries no `var_names`.
- `data.uns['STAVelo_summary']`: the same summary the array form
  returns -- the gene filter, the losses, the fit, the graph and what
  is model-inferred.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same arrays in a `StaveloResult`.

Measured facts, and what is not claimed
  On the tutorial's DLPFC 151676 slice the structural bar is met exactly
  (`tools/run_l2_stavelo.py`): 3,430 spots, 19,954 directed edges at
  `rad_cutoff=150` and 1,000 genes, which are the tutorial's own
  3430 / 19954 / 1000, in 1,000 epochs in 9.4 s of epoch loop (36.7 s
  when the GPU was shared; the fit is unchanged). The fit is a mean cosine
  of 0.660 on `ds` and 0.942 on `du` against the observed moments, and
  the field's smoothness (the velocity against its neighbourhood mean) is
  0.618; this entry at the defaults below gives 0.649 / 0.932 / 0.606 on
  the same spot set, the gap being its dense float32 weight matrix against
  the driver's sparse float64 one (the two targets differ by 1e-7
  relative). The tutorial prints no accuracy -- it draws the
  velocity field and a `velocity_graph` -- so this entry does not claim
  one: the cosines are the quantity the loss optimises and the smoothness
  is a property it does not ask for, and neither is an independent
  accuracy. No arrow direction, pseudotime, transition matrix or stage
  comparison is claimed; no run-to-run envelope has been measured.

  The spot set is yours: the tutorial's run starts from its loom
  intersected with the annotated Visium spots (3,430 of the file's 3,455
  rows), while this entry trains on every row passed and keeps the input's
  order. Passing the file's raw 3,455 rows reproduces neither the graph
  nor the fit, and the spots whose layers are all zero are counted in the
  summary rather than dropped.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
>>> rng = np.random.RandomState(0)
>>> s = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> u = rng.poisson(1.0, size=(120, 300)).astype(np.float32)
>>> s[:, :30] += 3.0
>>> res = stavelo({"spliced": s, "unspliced": u, "coords": coords},
...               n_epochs=10, n_hvg=500)
>>> res.velocity.shape, res.rates.shape, res.latent.shape
((120, 300), (120, 900), (120, 30))
>>> res.provenance["tool"], res.provenance["seed"]
('stavelo', 1234)
```

## Before you run this

**The input must carry**

- spliced and unspliced layers (refused as `missing_velocity_layers`)
- raw counts (refused as `invalid_data_type`)

**A wrong answer looks like**

- a graph built with self-loops -- W approaches I and the velocity becomes cancellation noise
- spot filtering that changes the edge count: 19,954 edges, or 23,495 with the unannotated spots kept

**Cost.** GPU; the 1,000-epoch tutorial epoch loop takes 9.4 s

**Parity with upstream.** `structural` -- 3,430 spots / 19,954 edges / 1,000 genes match the tutorial exactly; the tutorial prints no accuracy (docs/acceptance.md, STAVelo row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers, spot coordinates in obsm[spatial_key] and raw counts in layers['spliced'] and layers['unspliced'], or a dict with 'spliced', 'unspliced' (n x G counts), 'coords' (n x 2) and optionally 'genes'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. Exactly two columns are used; the radial graph is built from them. |
| `n_hvg` | int | `1000` | 100 .. 10000 | Genes the model, the rates and the velocity cover. The shared-count filter runs first, so the subset is drawn from the genes that survive it; clamped to that count. |
| `min_shared_counts` | int | `2` | 1 .. 100 | A gene survives when its spliced+unspliced total over the spots where both layers are positive reaches this (scvelo's filter_genes sums the two layers on the intersection of their >0 masks, not each total alone). 2 is the Visium and slide-seq tutorials' value; the Stereo-seq tutorials pass 1. It is a per-platform prior, not a measurement of this slice, so name the tutorial you followed. |
| `radius` | float | `150.0` | 1.0 .. 2000.0 | Radius-graph cutoff in coordinate units. The default is the tutorial's rad_cutoff=150 on Visium pixels, where the L2 run's graph is the tutorial's own 19,954 edges; on another platform 150 may be the wrong unit, and a graph whose median degree leaves [2, 30] is refused with a radius measured on this slice instead. |
| `n_epochs` | int | `1000` | 10 .. 5000 | Velocity-model epochs; each epoch is one full-batch forward, backward and Adam step. The default is the authors' 1000, which is also the budget the L2 row was measured at; a pilot run cuts it to the floor. |
| `lr` | float | `0.001` | 1e-05 .. 1.0 | Adam learning rate for the velocity model. |
| `seed` | int | `1234` |  | Seed for the encoder's initial weights. Every step is full-batch with no dropout, so a same-seed repeat draws the same weights and the steps carry no further randomness. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_hvg` -- no computable basis; name the evidence: the tutorial calls filter_and_normalize(min_shared_counts=2, n_top_genes=1000); tools/run_l2_stavelo.py prepares 1,000 genes, which is the tutorial's own gene count.
- `min_shared_counts` -- no computable basis; name the evidence: stavelo/T1_Human_DLPFC_Visium_151676.md:86 passes min_shared_counts=2; the Stereo-seq tutorials pass 1; the card keeps 2 as the default so earlier runs reproduce.
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `n_epochs` -- no computable basis; name the evidence: the tutorial's train_STAVelo call passes no n_epochs, so it runs the 1000 the signature declares; tools/run_l2_stavelo.py measured the row at 1000 epochs in 6.9 s.
- `lr` -- no computable basis; name the evidence: train_STAVelo's lr default is 1e-3 and the tutorial does not override it.
- `seed` -- no computable basis; name the evidence: stavelo/T1_Human_DLPFC_Visium_151676.md:118 passes random_seed=1234; tools/run_l2_stavelo.py constructs the model with seed 1234.

## What you get
**Array/dict form** returns `StaveloResult`: `velocity` (ndarray), `rates` (ndarray), `latent` (ndarray), `spliced` (ndarray), `unspliced` (ndarray), `gene_index` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.layers['STAVelo_velocity']` -- `(n_spots, n_vars)` predicted `ds` at the input's width; columns outside the selected gene set are NaN, because the model covers only that set. Upstream's `layers['velocity']`
- `layers['velocity']` -- `(n_spots, n_vars)` predicted `ds` at the input's width; columns outside the selected gene set are NaN, because the model covers only that set. Upstream's `layers['velocity']`
- `data.obsm['STAVelo_rates']` -- `(n_spots, 3*n_gene)` -- `alpha | beta | gamma` as three blocks, upstream's `obsm['rate']`, on the selected genes in `uns['STAVelo_genes']` order
- `obsm['rate']` -- `(n_spots, 3*n_gene)` -- `alpha | beta | gamma` as three blocks, upstream's `obsm['rate']`, on the selected genes in `uns['STAVelo_genes']` order
- `uns['STAVelo_genes']` -- `(n_spots, 3*n_gene)` -- `alpha | beta | gamma` as three blocks, upstream's `obsm['rate']`, on the selected genes in `uns['STAVelo_genes']` order
- `data.obsm['STAVelo_latent']` -- the `(n_spots, 30)` encoder bottleneck (upstream's `obsm['rep_2']`)
- `obsm['rep_2']` -- the `(n_spots, 30)` encoder bottleneck (upstream's `obsm['rep_2']`)
- `data.uns['STAVelo_genes']` -- the selected genes' labels, or their column indices when the object carries no `var_names`
- `data.uns['STAVelo_summary']` -- the same summary the array form returns -- the gene filter, the losses, the fit, the graph and what is model-inferred
- `data.uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stavelo/T1_Human_DLPFC_Visium_151676.md`), in the order it
runs it. The source repository's `tools/run_l2_stavelo.py` reproduces this path on the tutorial's
DLPFC slice; its record is in that repository's `docs/acceptance.md`.

1. `adata_raw = adata_raw[adata_raw.obs_names.isin(adata.obs_names)]` -- *Read data*
   keep the annotated Visium spots that are also in the loom.
2. `stv.filter_and_normalize(adata, min_shared_counts=2, n_top_genes=1000)` -- *Run model*
   filter on shared counts, scale each layer by its median, select genes by dispersion.
3. `stv.Cal_Spatial_Net(adata, rad_cutoff=150)` -- *Run model*
   build the radius graph over the spot coordinates.
4. `adata = stv.train_STAVelo(adata, loss_type='cosine', w1=1, w2=1, random_seed=1234, device='cuda:0')` -- *Run model*
   fit the rate head on the two cosine losses and write `layers['velocity']` and `obsm['rate']`.

The port re-implements `filter_and_normalize` and the observed `W @ X - X` moments instead of importing scvelo, and stops at the gene-space velocity: `velocity_graph`, `velocity_embedding_stream`, `latent_time` and PAGA are not ported.

## Where it lives

`statools.stavelo` -- the schema above is emitted from this signature, so
`python -m statools schema stavelo` is the authoritative copy at call time.
