# stalocator

## Use when
- The user has a dissociated scRNA-seq reference and a spatial section
  from the same tissue and asks where each reference cell would sit.
- The user asks whether a cell type is closer to one anatomical
  landmark than another (white matter, a niche, a lesion): name the
  landmark and the readout is each group's distance to it.
- The user wants the section laid onto its own coordinates as a
  self-consistency check before trusting the reference mapping.

## Not for
- Label transfer or data enhancement (upstream's `resolution="high"`):
  that path forces `cut_steps=1` and scores an optimal-transport plan
  against the section instead of localizing, which this entry point
  does not build. Its `ot` plan is not computed here at all.
- Aligning two spatial sections to each other: use staligner (no
  single-cell side).
- Domains on one section: use stagate or stacame.
- Two sections of different tissues: the reference and the section must
  share genes and a coordinate meaning (`coordinate_frame_mismatch`
  is raised when the coordinate extent is not finite).
- Fewer than 100 shared HVGs: the preprocessing refuses, as upstream
  does.

## Writes
- `ref.obs['x_map']` / `ref.obs['y_map']` and `ref.obsm
  ['STALocator']`: the predicted position per reference cell, in the
  section's units.
- `ref.obs['mapped']`: whether that position is within
  `rad_cutoff` of a real spot.
- `section.obsm['STALocator']`: the section mapped onto itself.
  The array form returns the same arrays in a `Result`.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> coords = rng.uniform(0.0, 1000.0, size=(150, 2))
>>> sec = rng.poisson(3.0, size=(150, 500)).astype(np.float32)
>>> ref = rng.poisson(3.0, size=(120, 500)).astype(np.float32)
>>> ref[:, :20] += 2.0
>>> out = stalocator({"x": ref, "groups": np.repeat(["a", "b"], 60)},
...                  {"x": sec, "coords": coords},
...                  n_genes=500, n_pcs=8, n_latent=8, n_epochs=100)
>>> out.map_A.shape, out.mapped.shape
((120, 2), (120,))
>>> bool(np.isfinite(out.map_A).all())
True
>>> out.provenance["tool"], out.provenance["seed"]
('stalocator', 123)
```

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `ref` | Any | required |  | Single-cell reference: an AnnData-like object with raw counts in X, or a dict with 'x' (n x G counts) and optionally 'groups' (one label per cell). |
| `section` | Any | required |  | Spatial section: an AnnData-like object with raw counts in X and coordinates under obsm, or a dict with 'x', 'coords' (n x 2) and optionally 'landmark' (bool mask). |
| `spatial_key` | str | `spatial` |  | obsm key holding the section's coordinates, in the section's own units. |
| `group_key` | str | None | None |  | ref.obs column with a cell-type label per cell. With a landmark it produces the per-group distance readout; without one it is only recorded. |
| `landmark_key` | str | None | None |  | section.obs column naming a landmark class (a white-matter layer, a niche). With landmark_value it turns on the distance readout. |
| `landmark_value` | str | None | None |  | The value of landmark_key whose spots are the landmarks. |
| `n_genes` | int | `4000` | 500 .. 20000 | HVGs requested per object before the intersection; the model sees only the shared ones. Clamped to gene count. |
| `n_pcs` | int | `30` | 2 .. 100 | PCA components of the concatenated blocks; this is the model's input width. |
| `n_latent` | int | `20` | 2 .. 64 | Latent width both encoders project into. |
| `n_epochs` | int | `10000` | 100 .. 100000 | Upstream's train_epoch; cut_steps splits it between the two phases, so the step count is this many in total. |
| `cut_steps` | float | `0.5` |  | Fraction of n_epochs spent on the integration phase; the rest is the localization phase. The tutorial's 0.5 is half and half. |
| `batch_size` | int | `200` | 16 .. 4096 | Rows per step, sampled with replacement from each side. |
| `sf_coord` | float | None | None | >= 1.0 | Divisor that puts the coordinates on a ~[-1, 1] scale for the localization loss. None derives it from the section's extent (half the longer span). |
| `rad_cutoff` | float | None | None | >= 0.0 | A predicted position counts as mapped when it is within this distance of a real spot, in coordinate units. None uses the section's measured median nearest-neighbour spacing. |
| `seed` | int | `123` |  | Seeds the weight draw, the batch sampler and the sliced-Wasserstein projections. |

The tutorial's path -- the call sequence `tools/run_l2_stalocator.py` reproduces --
is [docs/recipes/stalocator.md](../../../docs/recipes/stalocator.md).

## Returns

`Any`

## Where it lives

`statools.stalocator` -- the schema above is emitted from this signature, so
`python -m statools schema stalocator` is the authoritative copy at call time.
