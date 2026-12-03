# stamarker

## Use when
- The user asks to split one section into spatial domains and wants
  the ensemble's consensus *and* each member's partition, rather than
  one model's answer.
- The user asks which genes mark each domain: the classifier's
  saliency map gives a per-domain, per-gene score and a marker list.
- The user wants to see whether the ensemble consensus actually agrees
  with its members before trusting it.

## Not for
- A single deterministic partition or a denoised expression matrix:
  use stagate, which is cheaper and reports one model.
- A spatial-ATAC section (spots x peaks): use seareg.
- Cross-section or cross-species correspondence: use stacame.
- A section with fewer than 100 spots, or coordinates that collapse
  onto one point: the graph refusal says which.

## Writes
- `data.obs['domain']`: the consensus domain id per spot, 0-based.
- `data.obsm['STAMarker_member_labels']`: `(n_spots, n_members)`,
  each member's partition, in member order.
- `data.obsm['STAMarker_members']`: `(n_spots, n_members*30)`, the
  member embeddings concatenated in member order.
- `data.layers['STAMarker_saliency']`: the mean relu-clipped saliency
  at the input's width; columns outside the selected HVG set are NaN,
  because no member's classifier covers them.
- `data.uns['STAMarker_markers']`: `{domain: [gene label, ...]}`;
  gene labels when the object carries `var_names`, column indices
  otherwise.
- `data.uns['STAMarker_summary']`: the same summary the array form
  returns -- every member's ARI, the consensus ARI, the domain sizes,
  the marker counts, the marker loss, and each member's classifier
  argmax class counts -- so the object form does not lose it.
- `data.uns['statools']`: provenance.
  The array form returns the same arrays in a `StamarkerResult`.

The consensus is not assumed to be better than its members. On DLPFC
151507 the five-member mean ARI is 0.5124 (spread 0.4920-0.5237) against
the tutorial's 0.5282, while the co-association consensus reaches 0.5229.
The consensus is above the member mean and inside the member spread, so
neither reading is called an improvement without a separate comparison.

The defaults are the L2 driver's protocol, with one exception:
`n_domains` has none, because every member and the consensus must be
cut at one count and only the caller knows where that count came from.
The authors' tutorial
configuration differs in five places: `seurat_v3` rather than `seurat`
for the HVG ranking, a fixed `rad_cutoff=150` rather than the derived
radius, 1000 rather than 400 autoencoder epochs, the encoder's
`lr=1e-4`/`weight_decay=1e-4` rather than `1e-3`/`0`, and a
`min_cells=50`/`min_counts=20` filter before the HVGs where this port
keeps every spot and gene so the output stays row-aligned with the input
object. The measured 0.5232 member mean and 0.5180 consensus belong to the
defaults below at `n_domains=7`, not to that configuration.

The marker stage trains each classifier on all spots, as the saliency
path needs a classifier for every spot; upstream instead holds out 10% and
samples it class-balanced. That difference changes the marker list, not
the domains. With `n_marker_epochs=0` the domain half still runs and the
marker half is absent, not silently replaced.

The classifier's loss is a real fork, because the authors' is degenerate.
`marker_loss="batch"` (the default) is upstream's composition -- a
softmax down the batch axis, then a class-axis cross-entropy on that
probability matrix. Its classifier predicts one class for nearly every
spot, so every domain's gradient is the same and the authors' table lists
the same genes for every domain. `marker_loss="class"` feeds the logits
straight to a class-axis cross-entropy, the standard classifier head: a
deviation from upstream, and the reading under which the marker list can
distinguish the domains. The default is unchanged, so a run that does not
name the loss stays comparable to the authors'; the summary and the record
say which one produced the table, and the summary carries the classifier's
argmax class counts next to it as the collapse check.

```python
>>> import numpy as np
>>> rng = np.random.RandomState(0)
>>> centres = np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 170.0]])
>>> blob = np.repeat(np.arange(3), 40)
>>> coords = centres[blob] + rng.normal(scale=12.0, size=(120, 2))
>>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
>>> x[:, :60] += blob[:, None] * 3.0
>>> res = stamarker({"x": x, "coords": coords}, n_domains=3, n_members=1,
...                 n_epochs=10, n_hvg=500, n_marker_epochs=0,
...                 cluster=lambda z, k: blob, cluster_name="test_blob")
>>> res.labels.shape, res.member_labels.shape, res.embeddings.shape
((120,), (1, 120), (1, 120, 30))
>>> res.provenance["tool"], res.provenance["seed"]
('stamarker', 42)
```

## Before you run this

**The input must carry**

- raw counts and coordinates (refused as `missing_spatial`)
- n_domains passed explicitly: the members and the consensus cut at one k

**A wrong answer looks like**

- member classifiers collapsing onto one domain while the consensus still looks reasonable; the class-axis loss is the measured fix
- a consensus presented as an improvement on its members -- it is not assumed to be

**Cost.** GPU; five members x 400 epochs take 95.5 s at tutorial scale (RTX 5090)

**Parity with upstream.** `within_spread` -- member ARI 0.4920-0.5237 against the tutorial's 0.5282; the consensus 0.5229 sits inside the member spread (docs/acceptance.md, STAMarker row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers and spot coordinates, or a dict with 'x' (n x G float32 counts), 'coords' (n x 2 or n x 3), and optionally 'genes' and 'truth'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. |
| `n_domains` | int | `7` | 2 .. 20 | Number of domains the consensus and every member are cut into. The default is the count the authors' tutorial uses -- every member and the consensus must share one count, so this cannot be swept per member. |
| `n_members` | int | `5` | 1 .. 50 | Number of autoencoders in the ensemble and classifiers in the marker stage. The tutorial's DLPFC notebook uses 5; the paper used 20. |
| `radius` | int | None | None | 1 .. 1000 | Radius-graph cutoff in coordinate units. None derives it from the measured nearest-neighbour spacing (~2x nn_p50); a radius leaving the graph's median degree outside [2, 30] is refused with the radius to retry. The authors' tutorial uses rad_cutoff=150 on Visium pixels; the L2 driver used the derived 274 on 151507. |
| `n_epochs` | int | `400` | 10 .. 5000 | Autoencoder epochs per member; this is the whole domain budget, spent once per member. The L2 driver measured 400; the authors' trainer.yaml asks for 1000. |
| `n_hvg` | int | `3000` | 500 .. 10000 | Genes kept before any model work; the saliency and the marker lists cover only these. Clamped to the gene count. |
| `hvg_flavor` | str | `seurat` | seurat, seurat_v3 | 'seurat' ranks normalised variance and needs only numpy; 'seurat_v3' ranks raw counts with scanpy's LOESS and needs statools[prep]. The two select different gene sets, so they are not spellings of one choice. |
| `seed` | int | `42` |  | Base seed; member m is seeded with seed + m, so the ensemble and its consensus are repeatable. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns each member's embedding into domains. 'mclust_eee' is the engine the tutorials use and the L2 driver measured. A callable is a test hook only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine. |
| `n_marker_epochs` | int | `300` | 0 .. 2000 | Epochs for each member's classifier, the model whose gradient is the saliency map. 0 skips the marker stage; the tutorial's classifier_trainer asks for 300. |
| `marker_alpha` | float | `1.5` | 0.0 .. 10.0 | The SVG cut: a gene is a marker of a domain when, after norming its saliency over the domain's spots and taking log(score + 1e-3), it lies above mean + marker_alpha*std. |
| `marker_loss` | str | `batch` | batch, class | The marker classifier's loss. 'batch' is upstream's: a softmax down the batch axis, then a class-axis cross-entropy on that probability matrix. It collapses -- the classifier predicts one class for nearly every spot, so the authors' marker table lists the same genes for every domain. 'class' feeds the logits straight to a class-axis cross-entropy, the standard classifier head; it is a deviation from upstream that keeps the classifier from collapsing. The default is upstream's, so a run that does not name the loss stays comparable to the authors'. |
| `truth_key` | str | None | None |  | obs column (or dict key) with one label per spot. When present, the summary reports every member's ARI and the consensus ARI against it; it is never shown to the model. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.
- `n_members` -- no computable basis; name the evidence: the tutorial notebook's STAMarker(5, ...)('set number of autoencoders to 5 to save the training time; in the paper, we used 20'); the L2 driver on 151507: five members, mean ARI 0.5232, consensus 0.5180.
- `radius` -- 1.1--3 x the measured `nn_p50`; aim 1.5--2.5.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stamarker.py's measured protocol: 400 epochs, 39.7 s for five members on DLPFC 151507; stamarker/tutorial/_params/trainer.yaml: stagate_trainer.max_epochs=1000 ('We used max_epochs: 1000 in all the experiments').
- `n_hvg` -- no computable basis; name the evidence: the tutorial calls prepare_data(n_top_genes=3000), and the upstream SpatialDataModule's default is 3000; tools/run_l2_stamarker.py prepares 3000 genes.
- `hvg_flavor` -- no computable basis; name the evidence: upstream stamarker/dataset.py:86 hardcodes highly_variable_genes(flavor='seurat_v3', n_top_genes=3000); tools/run_l2_stamarker.py measured with 'seurat'; its 0.5232 is not a seurat_v3 number.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stamarker.py seeds member m with 42 + m; upstream trains with seeds 0..n_members-1.
- `n_marker_epochs` -- no computable basis; name the evidence: stamarker/tutorial/_params/trainer.yaml: classifier_trainer.max_epochs=300; no marker readout has been measured for this port, so 300 is the tutorial's budget, not a reproduced number.
- `marker_alpha` -- no computable basis; name the evidence: the tutorial's Human-DLPFC notebook uses alpha=1.5; upstream utils.select_svgs defaults to alpha=1.5.
- `marker_loss` -- no computable basis; name the evidence: upstream stamarker/models.py feeds F.cross_entropy(StackMLPModule's softmax(dim=0) score, y); the authors' table lists the same genes for every domain; tools/run_l2_stamarker_markers.py scores both losses on DLPFC 151507 at the tutorial's 300 classifier epochs, against truth-derived layer markers.

## What you get
**Array/dict form** returns `StamarkerResult`: `labels` (ndarray), `member_labels` (ndarray), `embeddings` (ndarray), `saliency` (ndarray | NoneType), `gene_index` (ndarray), `markers` (dict), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obs['domain']` -- the consensus domain id per spot, 0-based
- `data.obsm['STAMarker_member_labels']` -- `(n_spots, n_members)`, each member's partition, in member order
- `data.obsm['STAMarker_members']` -- `(n_spots, n_members*30)`, the member embeddings concatenated in member order
- `data.layers['STAMarker_saliency']` -- the mean relu-clipped saliency at the input's width; columns outside the selected HVG set are NaN, because no member's classifier covers them
- `data.uns['STAMarker_markers']` -- `{domain: [gene label, ...]}`; gene labels when the object carries `var_names`, column indices otherwise
- `data.uns['STAMarker_summary']` -- the same summary the array form returns -- every member's ARI, the consensus ARI, the domain sizes, the marker counts, the marker loss, and each member's classifier argmax class counts -- so the object form does not lose it
- `data.uns['statools']` -- provenance

## The tutorial's path

The call sequence of the authors' tutorial on Human DLPFC 151507 (`pipeline.py`'s procedure on
its Human-DLPFC-10x-Visum case), in the order it runs it. This repository's
`tools/run_l2_stamarker.py` reproduces the domain half; numbers are in `docs/acceptance.md`.

1. `compute_spatial_net(ann_data, rad_cutoff=150)` -- *Spatial network*
   store the radius graph in `uns['Spatial_Net']`, the graph every member trains on.
2. `STAMarker(n=5, save_dir, config)` then `train_auto_encoders(data_module)` -- *Ensemble*
   train five leaky-attention graph autoencoders, one seed per member; the paper's n is 20.
3. `clustering(data_module, "mclust", cluster_params)` -- *Clustering*
   mclust EEE on each member's 30-d embedding at 7 domains.
4. `consensus_clustering(n_clusters=7)` -- *Consensus*
   co-association across members, cut by average linkage into 7 domains.
5. `train_classifiers(data_module, n_class)`, `compute_smaps(...)`, `select_svgs(..., alpha=1.5)` -- *Markers*
   classifier on the consensus labels, saliency backpropagated to expression, genes cut at mean + alpha*std.

The domain driver stops at the consensus partition (the marker stage is `tools/run_l2_stamarker_markers.py`); it ranks 3,000 HVGs with `seurat` on the normalised matrix and derives the radius, where the tutorial uses `seurat_v3` and `rad_cutoff=150`.

## Where it lives

`statools.stamarker` -- the schema above is emitted from this signature, so
`python -m statools schema stamarker` is the authoritative copy at call time.
