# stamapper

## Use when
- The user has a labelled scRNA-seq reference and a spatial section
  from the same tissue, and asks what cell type each spot is.
- The user wants a class vocabulary that comes only from the reference,
  so a type absent from the reference cannot be invented.
- The user has no reference but a section that already carries labels,
  and wants the port's graph and classifier run on it: that is a
  transductive fit on the labels it trains on, not a held-out score.

## Not for
- A de novo partition with no reference and no labels: use stagate or
  stacame; this tool needs one of the two label sources.
- Where each reference cell physically sits: use stalocator, which
  moves cells; this labels spots.
- Cross-species gene spaces without a 1:1 symbol map: the join is on
  shared names, so unmatched biology is dropped.
- A section with fewer than 100 spots: the graph's precondition and
  the refusal's floor.

## Writes
- `data.obs['celltype_pred']`: the argmax class name per spot.
- `data.obsm['STAMAPPER']`: `(n_spots, n_classes)` float32 class
  probabilities from the classifier's softmax.
- `data.uns['STAMAPPER_classes']`: the class vocabulary the columns
  of `STAMAPPER` and the strings in `celltype_pred` name.
- `data.uns['STAMAPPER_summary']`: the array form's summary.
  The array form returns the same arrays in a `StamapperResult`.

The measured number is a fit on labels the model saw, not a held-out
estimate. On tutorial T1's section (18,586 spots x 161 genes, 100
whole-graph steps, seed 1234) the driver reports **accuracy 0.7277 /
macro F1 0.6056** against the section's own `celltype` column -- the
labels the model was trained on. The
tutorial's 0.869 / 0.596 transfers a 30,370-cell scRNA reference and is not
reproduced here: it is a different pipeline (CGCNet, expression-space
networks, 1000 epochs, dropout, h_dim=512), and the reference path this
entry accepts is the port's graph extended to reference cells, not that
pipeline.

The label vocabulary is the reference's (or, with no reference, the
section's own labels). With a reference the section rows carry a sentinel
class of weight 0 in the loss, because the head has no row mask; the
sentinel is dropped before the argmax, so it can never be predicted.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> coords = np.array([[i, j] for i in range(10) for j in range(12)],
...                   float) * 20.0
>>> labels = np.array(["A", "B"] * 60)
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :60] += (labels == "A")[:, None] * 3.0
>>> res = stamapper({"x": x, "coords": coords, "labels": labels},
...                 n_epochs=10, per_cell=10)
>>> res.predicted.shape, res.probabilities.shape, res.classes.tolist()
((120,), (120, 2), ['A', 'B'])
>>> res.provenance["tool"], res.provenance["seed"]
('stamapper', 1234)
```

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | The spatial section: an AnnData-like object with obs/obsm/layers, or a dict with 'x' (n x G counts), 'coords' (n x 2), and optionally 'genes' and 'labels'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the section's coordinates, in the section's own coordinate units. |
| `reference` | Any | None |  | Optional labelled scRNA reference: an AnnData-like object with counts in X and a label column, or a dict with 'x', 'labels' and optionally 'genes'. When given, the model trains on the reference's cells and the section's spots are predicted; when absent, the section's own label column is the training signal (the L2 driver's transductive fit). |
| `reference_key` | str | `celltype` |  | reference.obs column (or dict key 'labels') with one cell-type label per reference cell. These are the only classes the tool can predict. |
| `labels_key` | str | None | None |  | obs column (or dict key) with one label per section spot. Required when there is no reference (the fit trains on it); with a reference it is used only to score the transfer. None reads 'celltype' when present, else 'labels'/'truth' in the dict form. |
| `n_genes` | int | None | None | 2 .. 20000 | Gene panel size. None keeps every gene shared by the reference and the section (the L2 driver keeps all 161); a value selects that many by seurat variance on the concatenated matrix. Clamped to the shared panel. |
| `radius` | int | None | None | 1 .. 1000 | Radius-graph cutoff for the section's spatial 'similar_to' edges, in coordinate units. None derives it from the measured nearest-neighbour spacing (~2x nn_p50); the L2 driver's section derives 28. A radius leaving the graph's median degree outside [2, 30] is refused with the radius to retry. |
| `per_cell` | int | `20` | 1 .. 1000 | Expressed genes kept as 'express' edges per cell, sampled without replacement from that cell's positive entries. The L2 driver's 20; it bounds the graph's size, not which genes the model can see. |
| `n_epochs` | int | `100` | 10 .. 5000 | Whole-graph training steps. This is the model's whole budget. The L2 driver measured 100; the tutorial's pipeline.training defaults to 1000, and the measured 0.7277 belongs to 100. |
| `hidden` | int | `256` | 16 .. 2048 | Cell/gene hidden width. The L2 driver's 256; PARAMETERS.py's h_dim is 512, so a caller reproducing the authors' configuration passes 512. |
| `max_reference` | int | None | None | 2 .. 100000 | Cap on reference cells, sampled stratified by class so every class survives. None keeps the whole reference (the tutorial's protocol); the product card subsamples to 1000 for runtime. |
| `seed` | int | `1234` |  | Seeds the graph's edge sampling and the model's weight draw (module weights at seed, seed+1, seed+2). The L2 driver's 1234; the product card and the tutorial use 42. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_genes` -- no computable basis; name the evidence: tools/run_l2_stamapper.py prepares the section with x.shape[1] genes, i.e. all 161; the tutorial's preprocess_aligned selects a DEG/HVG panel instead, which this entry does not reproduce.
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `per_cell` -- no computable basis; name the evidence: tools/run_l2_stamapper.py builds the express relation at PER_CELL=20; the measured 367,312 edges are that graph.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stamapper.py: 100 steps, 3.5 s, accuracy 0.7277 / macro F1 0.6056 on 18,586 spots x 161 genes; pipeline.training(n_epochs=1000) in the authors' tutorial.
- `hidden` -- no computable basis; name the evidence: tools/run_l2_stamapper.py: CGGC(..., 256, 12, ...); upstream PARAMETERS.py _params_model: h_dim=512.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stamapper.py seeds its RNG and CGGC with 1234; the authors' tutorial uses 42.

## Returns

`Any`

## Where it lives

`statools.stamapper` -- the schema above is emitted from this signature, so
`python -m statools schema stamapper` is the authoritative copy at call time.
