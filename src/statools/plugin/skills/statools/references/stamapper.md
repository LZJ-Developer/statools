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
  The array form returns the same arrays in a `StamapperResult`;
  provenance and the run record are published in `data.uns['statools']`.

With a reference this is the tutorial's transfer task, and the port runs
it: on T1's pair (30,370-cell scRNA reference, 18,586 MERFISH spots, 154
shared genes, 12 reference classes) the 2,000-step minibatch-8192 run at
h_dim 512 scores **accuracy 0.8742-0.8765 / macro F1 0.5757-0.6518** over
seeds 1234/1/2/3, against the paper's 0.869 / 0.596 and the tracer's
measured 0.86495 / 0.59467. Without a reference, the transductive driver
(18,586 spots x 161 genes, 100 whole-graph steps, seed 1234) scores
**0.7277 / 0.6056** against the section's own `celltype` column -- a fit
on labels the model saw, not a held-out estimate. The remaining
differences from the authors' pipeline are structural (no `num>1`
ensemble, and the best step is chosen by section accuracy unless
`cluster_key` supplies a clustering to choose it by AMI); these are the
port's own runs, not upstream's. `dropout_hidden`/`dropout_attn`
default to PARAMETERS.py's 0.2/0.6, which train_minibatch keeps on while
it scores, so a default run now matches the authors' mode; the checkpoint
numbers quoted above were measured with both at 0.

The label vocabulary is the reference's (or, with no reference, the
section's own labels). The loss is over the training rows only -- the
reference's cells with a reference, else the section's labelled spots -- by
a device row mask; the classifier is `len(classes)`-way, so a class the
vocabulary lacks can never be predicted.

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

## Before you run this

**The input must carry**

- a reference with a class column (refused as `missing_labels_key`)
- a reference and a section that share genes (refused as `too_few_shared_genes`)

**A wrong answer looks like**

- a cell type absent from the reference still receives one of its classes
- macro F1 read as a stable number: four seeds span 0.5757-0.6518 while accuracy spans 0.8742-0.8765

**Cost.** GPU; 2,000 minibatch steps about 141 s at 18,586 spots, 500 whole-graph steps about 32 s (RTX 5090)

**Parity with upstream.** `close` -- accuracy 0.8742-0.8765 over four seeds against the paper's 0.869; macro F1 spans 0.5757-0.6518 (docs/acceptance.md, STAMapper row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | The spatial section: an AnnData-like object with obs/obsm/layers, or a dict with 'x' (n x G counts), 'coords' (n x 2), and optionally 'genes' and 'labels'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the section's coordinates, in the section's own coordinate units. |
| `reference` | Any | None |  | Optional labelled scRNA reference: an AnnData-like object with counts in X and a label column, or a dict with 'x', 'labels' and optionally 'genes'. When given, the model trains on the reference's cells and the section's spots are predicted; when absent, the section's own label column is the training signal (the L2 driver's transductive fit). |
| `reference_key` | str | `celltype` |  | reference.obs column (or dict key 'labels') with one cell-type label per reference cell. These are the only classes the tool can predict. |
| `labels_key` | str | None | None |  | obs column (or dict key) with one label per section spot. Required when there is no reference (the fit trains on it); with a reference it is used only to score the transfer. None reads 'celltype' when present, else 'labels'/'truth' in the dict form. |
| `cluster_key` | str | None | None |  | obs column (or dict key 'clusters') holding an existing clustering of the section -- upstream's ``key_clust``. When given, the best epoch is chosen by adjusted mutual information against it, as ``train_minibatch`` does from epoch 100 on, and the section labels only report a score. None chooses by held-out accuracy when section labels exist, else keeps the last step. |
| `n_genes` | int | None | None | 2 .. 20000 | Gene panel size. None keeps every gene shared by the reference and the section (the tutorial's pair shares 154, and its own branch for a panel under 2,000 genes is the whole shared panel); a value selects that many by seurat variance on the concatenated matrix. Clamped to the shared panel. |
| `per_cell` | int | None | None | 1 .. 1000 | Expressed genes kept as 'express' edges per cell, sampled without replacement from that cell's positive entries. None keeps every non-zero entry, which is upstream's ov_adj (the count matrix itself: 1,451,057 edges on the tutorial pair); an int bounds the graph instead and is a deviation. |
| `n_epochs` | int | `100` | 10 .. 5000 | Optimizer steps. This is the model's whole budget: one step is the whole training set at batch_size=None, else one minibatch. The tutorial's pipeline.training takes 1000 epochs at minibatch 8192; the L2 drivers run whole-graph at 100 (transductive) and 500 (the cross-platform driver, the budget upstream's own measurement used). |
| `batch_size` | int | None | None | 1 .. 100000 | Training rows per optimizer step. None is one whole-graph step per epoch; an int is upstream's minibatch protocol (pipeline.training's batch_size=8192): one permutation of the training rows per epoch, consumed batch by batch with a shorter tail batch (DataLoader(shuffle=True, drop_last=False)), and both loss normalisers taken over each batch. Propagation stays whole-graph, which is what upstream's fanout-50 sampler computes on this graph: its average degree is far below 50. |
| `patience` | int | None | None | 1 .. 5000 | With a scored transfer: stop after this many epochs without a new best held-out accuracy (one epoch is ``steps_per_epoch`` optimizer steps). None runs every step. No stop happens before epoch 500, which is upstream's own floor (``cur_stable_epoch > 100`` and ``_cur_epoch > 500``), so a run shorter than 500 epochs never stops early. The result always carries the logits of the best epoch, which is what _decide_checkpoint_backup keeps. |
| `hidden` | int | `256` | 16 .. 2048 | Cell/gene hidden width. The L2 driver's 256; PARAMETERS.py's h_dim is 512, so a caller reproducing the authors' configuration passes 512. |
| `dropout_hidden` | float | `0.2` | 0.0 .. 0.9 | Dropout on each layer's activated output during the training step (embed layer and both hidden applications, as BaseMixConvLayer.apply_out and GeneralRGCLayer._apply order it). PARAMETERS.py's dropout=0.2. Scoring ignores it: the logits are read in eval mode, as upstream's infer_for_nodes does. 0 is the path the float64 reference and the earlier PORTING.md numbers were measured with. |
| `dropout_attn` | float | `0.6` | 0.0 .. 0.9 | Train-mode dropout on the head's softmax'd attention coefficients, ahead of the message pass. PARAMETERS.py's attn_drop=0.6; 0 is eval. |
| `max_reference` | int | None | None | 2 .. 100000 | Cap on reference cells, sampled stratified by class so every class survives. None keeps the whole reference (the tutorial's protocol); the product card subsamples to 1000 for runtime. |
| `seed` | int | `1234` |  | Seeds the graph's edge sampling and the model's weight draw (module weights at seed, seed+1, seed+2). The L2 driver's 1234; the product card and the tutorial use 42. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_genes` -- no computable basis; name the evidence: preprocess_aligned: a panel under 2,000 genes takes vars_feat = vars_node = the shared genes; the L2 drivers keep every shared gene (tools/run_l2_stamapper_xfer.py: 154).
- `per_cell` -- no computable basis; name the evidence: upstream make_whole_net's ov_adj is the count matrix; every non-zero is an edge; tools/run_l2_stamapper_xfer.py measures 1,451,057 express edges on the 48,956-cell tutorial graph.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stamapper_xfer.py: 500 whole-graph steps, the budget of the upstream measurement; pipeline.training(n_epochs=1000, batch_size=8192) in the authors' tutorial.
- `batch_size` -- no computable basis; name the evidence: utils/train.py:train_minibatch builds DataLoader(g, {'cell': train_idx}, MultiLayerNeighborSampler(fanout=50), batch_size=8192); the measured graph's average degree is ~30 express / ~8 similar_to per cell, so fanout 50 covers every neighbour.
- `hidden` -- no computable basis; name the evidence: tools/run_l2_stamapper.py: CGGC(..., 256, 12, ...); upstream PARAMETERS.py _params_model: h_dim=512.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stamapper.py seeds its RNG and CGGC with 1234; the authors' tutorial uses 42.

## What you get
**Array/dict form** returns `StamapperResult`: `predicted` (ndarray), `classes` (ndarray), `probabilities` (ndarray), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `obs['celltype_pred']` -- the argmax class name per spot
- `obsm['STAMAPPER']` -- the (n_spots, n_classes) class probabilities from the classifier's softmax
- `uns['STAMAPPER_classes']` -- the class vocabulary the probability columns and the predicted names use
- `uns['STAMAPPER_summary']` -- the array form's summary
- `uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stamapper/Tutorials/Tutorial1_cell-type_annotation_on_scST_data_(with_pre-annotated_info).ipynb`), in the order it runs it. `tools/run_l2_stamapper_xfer.py` is the driver for this transfer task (`run_l2_stamapper.py` is the transductive fit, a different experiment) and reproduces the path on the tutorial's scST section; its numbers against the authors' own pipeline are in `docs/acceptance.md`.

1. `pipeline.training([adata_sc, adata_sp], dsnames, key_classes, batch_size=8192)` -- *Entry*
   run the annotation loop, once per `num` model.
2. `preprocess_aligned(adatas, key_class=key_class1, use_scnets=True, node_source='deg,hvg')` -- *Preparing the pair*
   join the reference and the section on shared genes and build the cell features.
3. `pp.filter_celltype_KNN(adata_sc, STAMapper_inputs, adata1, key_class1=key_class1)` -- *Preparing the pair*
   keep only same-label reference neighbours, the pairs `similar_to` is restricted to.
4. `main_for_aligned(..., do_normalize=True, batch_size=8192)` -- *Graph and training*
   normalise each block to its median library size, build the five-relation cell-gene graph (`make_whole_net`) and train the 12-head model on the reference's cells.
5. `gather_came_results(dpair, trainer, classes=classes, keys=keys, checkpoint='best')` -- *Readout*
   predict every section spot's class from the reference's label vocabulary.

The port's single `stamapper(section, reference=..., labels_key="celltype", n_epochs=500, batch_size=8192)` entry runs those four stages as one wgpu step. It keeps upstream's train-mode dropout on by default (`dropout_hidden=0.2` on each layer's activated output, embed layer included, and `dropout_attn=0.6` on the head's coefficients; 0 is the eval path the float64 reference is written against). It has no `num>1` ensemble. Given `cluster_key=`, a section clustering column, it picks the best epoch by AMI from epoch 100 on, which is `train_minibatch`'s rule without the `train_acc > 0.9` gate; without the column it falls back to the section's accuracy, and the provenance names which rule ran.

## Where it lives

`statools.stamapper` -- the schema above is emitted from this signature, so
`python -m statools schema stamapper` is the authoritative copy at call time.
