"""STAMapper design notes and constants: a reference's cell types, transferred onto
a section by one heterogeneous cell-gene graph.

The authors' tutorial (``pipeline.training`` -> ``main_for_aligned``) does four
things, and this entry keeps the same split:

1. **preprocess** (``preprocess_aligned``): align the reference and the section
   on a shared same-symbol gene panel, normalise each block, pick cell features;
2. **graph** (``AlignedDataPair.make_whole_net``): one graph over cell and gene
   nodes -- ``express`` cell->gene, ``expressed_by`` gene->cell, ``similar_to``
   cell->cell, and a self loop on each node type;
3. **train** (``CGGCNet.forward``, which ``CGCNet`` inherits): the embedding
   layer over ``express``/``self_loop_cell``, two applications of a shared
   five-relation hidden block, then a 12-head GAT over ``expressed_by`` with
   LayerNorm and label-smoothed, class-weighted cross-entropy. Upstream computes
   the loss on the reference cells only (``logits[train_idx]``) and predicts
   every cell;
4. **readout**: the argmax class per section spot, with the class vocabulary
   coming only from the reference's label column.

The port is the graph half: ``statools.kernels.stamapper.CGGC`` runs those
three modules as one wgpu step, and this file is the host layer the package did
not have -- the input contract, the gene join, the graph, the label encoding,
the score and the evidence record.

Measured facts. Runs on tutorial T1 (MERFISH hypothalamus, 18,586 spots x 161
genes, 154 shared genes; reference 30,370 cells, 12 classes). C is the
reference's class count, and the section rows carry no training label: a device
row mask keeps them out of the loss, so only the reference cells train. A
minibatch epoch is one permutation of the 30,370 training rows, consumed 8,192
at a time with a shorter tail (``DataLoader(shuffle=True, drop_last=False)``),
which is 4 optimizer steps; ``batch_size=None`` is one whole-graph step per
epoch.

* **Transfer** (``tools/run_l2_stamapper_xfer.py``, the tutorial's own task):
  the reference trains, the section is scored. Graph -- express 1,451,057
  edges, similar_to 392,090 directed (reference 234,990 restricted to
  same-label pairs / section 157,100). Seed 1234, h_dim 256: 500 whole-graph
  steps score **0.8642 / 0.6153**; 500 minibatch-8192 steps (125 epochs) score
  **0.8589 / 0.5374**. At 2,000 minibatch-8192 steps with h_dim 512 -- 500
  epochs, the budget of the upstream measurement -- seed 1234 scores
  **0.8765 / 0.6096**, and seeds 1/2/3 score 0.8756 / 0.6518,
  0.8757 / 0.5757 and 0.8742 / 0.6034. The authors' pipeline on the same pair
  scores 0.86495 / 0.59467 at 500 epochs (measured 2026-11-25 on their own
  code); the paper reports 0.869 / 0.596. The four 2,000-step runs are
  0.005-0.008 above the paper's 0.869 and 0.009-0.012 above the measured
  accuracy, and, except seed 2 (0.5757), 0.009-0.057 above the measured macro
  F1; the whole-graph run matches the measured accuracy to 0.0008 and beats
  the measured macro F1 by 0.021; the 125-epoch minibatch run is below both.
  ``patience=100`` with the epoch-500 floor never fires in the four 500-epoch
  runs (their best epochs are 162-364). Features are upstream's
  ``normalize_default(target_sum=None)``: scale each block to its median
  library size, then log1p, then a per-gene z-score. The 1e4 scaling the port
  used before was ablated **under the earlier sentinel-class protocol** (0.043
  accuracy / 0.022 macro F1 at 2,000 steps, seed 1234; 0.8316 vs 0.8746 and
  0.5839 vs 0.6058 in ``tools/ablate_stamapper_norm.py``); that ablation has
  not been re-run after the row-mask and epoch-traversal fixes, so its gap is
  not a current number. The port's earlier 0.4362 whole-graph score was the
  same 1e4 scaling.
* **Transductive** (``tools/run_l2_stamapper.py``, no reference): the section's
  own ``celltype`` column is the training signal, so every scored label
  entered the loss. 100 steps take 2.9 s and score **0.7277 / 0.6056**. This
  is a fit on labels the model saw, not a held-out estimate and not the
  tutorial's task.

Deviations from the authors' configuration that the defaults carry:

* ``n_epochs=100`` is the transductive driver's budget; the transfer driver
  passes 500 and ``pipeline.training`` defaults to 1000. A measured number
  belongs to the steps that produced it, and the record carries them.
* ``hidden=256`` is the driver's width; ``PARAMETERS.py`` sets ``h_dim=512``.
* **Minibatching is the loss, not the graph.** ``batch_size`` is upstream's
  epoch traversal: one permutation of the training rows per epoch, consumed
  batch by batch, the tail batch shorter (``DataLoader(shuffle=True,
  drop_last=False)``); both loss normalisers are taken over the batch, as
  ``train_minibatch`` does. Propagation still runs over the whole graph,
  which is the value of upstream's fanout-50 sampler here because its average
  degree is far below 50. The default ``batch_size=None`` is one whole-graph
  step per epoch, so a number measured before this parameter stays
  reproducible by leaving it out.
* Features are per-gene z-scores within each block (upstream's
  ``scale_within``/``unit_var``) of ``normalize_default(target_sum=None)``'s
  output: library-size scaling to the block's **median**, then log1p.
* The loss is sliced to the training rows by a device row mask: with a
  reference those are its cells, transductively the section's labelled spots.
  The classifier is ``len(classes)``-way; a row outside the mask carries a
  dummy label index that the mask excludes, so it neither trains nor is
  scored.
* ``n_genes=None`` keeps every shared gene (154 here). Setting it selects by
  ``seurat`` variance on the concatenated matrix; upstream's
  ``preprocess_aligned`` instead unions per-dataset DEG/HVG lists.
* A class absent from the reference can never be predicted, as upstream.
* ``unknown_detection``, ``gene_modules``, the per-class probability file and
  the ``num>1`` ensemble are not built here. No embedding is written.
"""

from __future__ import annotations

UPSTREAM_COMMIT = "28e06050e18340235dbd46929f8155411c2982a6"

# The L2 driver's constants (tools/run_l2_stamapper.py). The model width is the
# driver's 256, not PARAMETERS.py's 512; the tutorial's configuration is named
# in the deviations above. The attention head count, the smoothing and the
# optimiser are PARAMETERS.py / utils/train.py's own values, unchanged by the
# driver.
HIDDEN = 256
# Upstream's train-mode dropout (PARAMETERS.py: feat_drop=0, dropout=0.2 on the
# hidden applications, attn_drop=0.6 on the attention coefficients). It is on
# during `train_minibatch`'s optimisation steps and off for the scored logits:
# that loop reads the section's predictions from `infer_for_nodes`, which calls
# `model.train(False)`. Scoring the training forward's logits drops 60% of the
# head's attention coefficients and reports ~0.48 instead of ~0.86
# (measured 2026-12-02 on the tutorial pair).
DROPOUT_HIDDEN = 0.2
DROPOUT_ATTN = 0.6
HEADS = 12
LABEL_SMOOTHING = 0.1          # PARAMETERS.py _params_lossfunc smooth_eps
SLOPE = 0.05                   # PARAMETERS.py negative_slope
LR = 3e-4                      # utils/train.py:312
WEIGHT_DECAY = 1e-2            # utils/train.py:313
# train_minibatch's early-stop guard: ``if (cur_stable_epoch > 100) and
# (self._cur_epoch > 500): break``. Before epoch 500 the loop always runs on,
# however long the best epoch has stood.
STOP_FLOOR_EPOCH = 500
# train_minibatch only starts saving a checkpoint once ``_cur_epoch >=
# n_pass - 1``, and ``pipeline.training`` passes ``n_pass=100``.
AMI_FLOOR_EPOCH = 100
# ``similar_to``'s construction: ``preprocess_aligned(use_scnets=True,
# n_pcs=30, nneigh_scnet=5)`` -> ``quick_preprocess``' PCA(30) ->
# ``sc.pp.neighbors(n_pcs=30, n_neighbors=5)`` -> ``get_scnet``'s
# ``connectivities``. The two numbers are the tutorial's, not the driver's.
SIM_PCS = 30
SIM_NEIGHBORS = 5
# Every non-zero entry is an ``express`` edge, which is upstream's ``ov_adj``:
# the count matrix itself, not a sample of it. An int here bounds the graph.
PER_CELL = None
TARGET_SUM = 1e4
MIN_SHARED_GENES = 100         # the product card's precondition
