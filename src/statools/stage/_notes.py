"""STAGE as a public entry point: an encoder whose latent is the coordinate, read back as expression.

The authors' model (``STAGE/model.py``, ``STAGE/loss.py``) is one symmetric MLP
autoencoder, trained on a down-sampled half of a 10x section:

1. the encoder maps a spot's expression over the selected genes to a 2-D
   latent: G -> 1000 -> 500 -> 50 -> 10 -> 2, batch norm and ReLU between the
   blocks and the tutorial's ``relu`` flag on the two heads (``Encoder``,
   model.py:23-43). The decoder mirrors it: 2 -> 10 -> 50 -> 500 -> 1000 -> G
   (``Decoder``, model.py:46-66);
2. the latent is regressed onto the spot's scaled spatial coordinate:
   ``latent_loss = L1(z, coord) + w_w * sliced_wasserstein_distance(z, coord,
   1000)`` (``loss1`` + ``sliced_wasserstein_distance``, loss.py:74-99). The
   reconstruction is ``recon_loss = MSE(rec, x) + w_l1 * L1(rec, x)``
   (``loss2`` + ``loss1``), and ``total = 0.1 * latent_loss +
   0.1 * w_recon * recon_loss`` (model.py:250-254);
3. recovery, the path this entry ports: ``recovery_coord`` draws
   ``round(down_ratio * n)`` spots, the tutorial trains only on those, then
   calls ``decoder(coords)`` at every spot -- a decoder-only forward with no
   encoder -- and scores the recovered profile against the input with a
   per-gene Pearson (model.py:270-288). The coordinates are divided by
   ``coord_sf`` (model.py:189-194); on 10x Visium they are the array grid
   (``array_col, array_row``), not the pixel ``spatial`` embedding.

This module is the host side the L2 driver did by hand: read counts and
coordinates, prepare the matrix, draw the split, train the batch loop, read the
decoder and the encoder round trip back, and score them. The kernel is
``kernels/stage.py``; its L0 check is ``tests/check_stage.py``.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stage.py``)
-----------------------------------------------------------------
The L2 row was re-run on 2026-11-25 after the ``_prepare`` order fix:
``run_l2_stage.py 200 512 dump.npz`` then ``STAGE_SRC=upstream/stage
run_torch_stage.py --data dump.npz``, 600 steps (200 epochs x 3 batches of 512
on 1,715 training spots), the same matrix, split, batches and SWD projection
stream. With 3,000 HVGs by ``seurat`` and coordinates ``array_col,
array_row / 77``, the tutorial's readout ``decoder(coords)`` -- eval mode
upstream, the kernel's batch-statistics decode here -- is median per-gene
Pearson **0.168** upstream and **0.133** in this port; the encoder round trip
is **0.159** upstream and **0.158** here; per-gene agreement
between the two recoveries is median 0.729; a 1-hop spatial-mean control
scores **0.061**. The 0.035 gap is the **training trajectory, not the decode
path**: given the same weights and the same latent, the port's decode and
upstream's decoder agree at per-gene Pearson 1.0 (max |output difference|
1.6e-5), and decoding with the batch's statistics costs 0.0125 against
eval-mode running estimates on those same weights. Over ten seeds at this
200-epoch budget the port's ``decoder(coords)`` spans 0.0415-0.1638 (median
0.1323) and upstream's spans 0.1108-0.1740 (median 0.1550) -- overlapping
ranges around a median shift; at 1,000 epochs upstream reaches 0.255-0.269
and the port 0.170-0.192. The row names slice 151676, the file
``run_l2_stage.py`` reads. The tutorial
prints no number -- it shows a Pearson boxplot -- so the bar is the tutorial's
protocol on its input, with upstream as the reference.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints no Pearson value, no latent error and no held-out score;
it draws a boxplot over genes. This entry reports the median, 10th and 90th
percentile of the per-gene Pearson, the latent's distance to its coordinate,
and the loss trace. It does not claim a published score, an ARI (this tool
does not cluster), a denoising score, an absolute expression recovery, or that
the decoder beats the encoder round trip. The two sides do **not** share
initial weights: upstream is a torch rerun with torch's own init, this port
draws numpy weights from ``seed``, so the row compares two implementations on
one protocol, not one set of weights. The all-spot ``decoder(coords)`` readout
is in-sample for the trained half and genuinely held out for the other half
(the decoder never sees a held-out spot's expression); the summary reports the
held-out half separately. The encoder round trip is in-sample by construction:
it feeds the measured expression it is scored on through the encoder.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* input: ``get_data`` (dataset.py:10-62) takes an already-normalised matrix and
  the h5ad's ``highly_variable`` column; this entry normalises and selects
  3,000 HVGs itself (``seurat``), which is the L2 driver's matrix. A caller
  whose h5ad was prepared differently gets a different matrix and a different
  number;
* coordinates: the driver uses ``array_col, array_row / 77``; this entry takes
  whatever ``obsm[spatial_key]`` holds. The pixel ``spatial`` embedding is a
  different frame and must not be divided by 77;
* batch norm: upstream's readout calls ``decoder.eval()`` and uses running
  estimates accumulated in training; this kernel keeps none, so ``decode``
  uses the batch's statistics. On the current input upstream's
  batch-statistics path scores the same 0.168 as its eval path; on the earlier
  protocol the deviation cost 0.005 on the upstream side (0.165 -> 0.160);
* the training loop drops each epoch's remainder (full batches only), as the
  driver does; when a slice has fewer training spots than ``batch_size`` the
  batch is clamped to the training count, so an epoch is one batch instead of
  zero steps (the measured input has 1,715 > 512, so it is unchanged there);
* ``n_epochs`` defaults to the row's 200 (600 steps), not the tutorial's
  ``train_epoch=2000`` nor the driver's argv fallback of 30; the 0.133 is a
  600-step number;
* the tutorial's ``StepLR(step_size=500, gamma=1)`` leaves the learning rate
  unchanged, so the kernel's fixed ``lr`` is equivalent, not a simplification;
* only the 10x recovery path is ported. The tutorial's default
  ``experiment='generation'`` (a denser grid), ``higher_res`` and the
  Slide-seq ``3d_model`` path are not in this entry, and there is no
  ``experiment``/``data_type`` parameter to select them;
* upstream ``STAGE()`` writes ``encoder.pth``/``decoder.pth`` and h5ads; this
  entry writes into the object (or returns arrays) and saves no file.

Two input forms, one result, as in every other entry point: an AnnData-like
object is written in place and returned, a dict of arrays returns a
:class:`StageResult`. There is no ``n_domains``: this tool does not cluster, so
no domain count or ARI is part of its contract.
"""


# The authors' model (model.py:23-66): block widths before/after the 2-D
# latent, ReLU on every block and on the two heads (STAGE(relu=True), the
# tutorial's default).
ENC = (1000, 500, 50, 10)
DEC = (10, 50, 500, 1000)
XD = 2
RELU = True
# loss.py: the 1000 projections STAGE() asks for (model.py:250), the L1/MSE
# loss pair, and STAGE()'s three weights and Adam lr (model.py:224-225,
# 250-254). The L2 driver constructs ``Stage`` without overriding them.
N_PROJ = 1000
LR = 1e-3
W_RECON = 0.1
W_W = 0.1
W_L1 = 0.1
TARGET_SUM = 1e4

# kernels/stage.py: the sliced-Wasserstein sort carries ``1 << ceil(log2(B))``
# slots per projection row and refuses a batch above 1024. Batch norm is
# zero-variance at one row, so two rows is the hard floor; 16 is the smallest
# batch this entry accepts as meaningful.
MAX_BATCH = 1024

# The commit the vendored, patched source is pinned to
# (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "73954b44e999e456d494ed3b8316e0824bf54d74"
