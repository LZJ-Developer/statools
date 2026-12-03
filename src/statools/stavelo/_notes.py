"""STAVelo as a public entry point: a rate head, two cosines, a velocity field.

The authors' pipeline is one model and one prepended block
(``STAVelo/Train_STAVelo.py``, ``STAVelo/STAVelo.py``):

1. ``scvelo.pp.filter_and_normalize(min_shared_counts, n_top_genes)`` — keep a
   gene when its spliced+unspliced total over the spots where **both** layers
   are positive reaches ``min_shared_counts``; scale each layer by that layer's
   median pre-filter library size; then keep the ``n_top_genes`` with the
   highest Seurat dispersion on the unlogged scaled spliced matrix (20
   equal-width bins, z-scored within each). Nothing in this block is
   ``log1p``-transformed: scvelo 0.2.5 logs ``adata.X`` only, and the tutorial's
   ``X`` is its spliced matrix, so the model trains on the unlogged layers. The
   L2 driver calls the same ``_prepare`` because scvelo is a torch-era
   dependency this package does not take;
2. ``Cal_Spatial_Net(rad_cutoff)`` — a radius graph on the spot coordinates —
   plus ``utils.Transfer_pytorch_Data``'s ``G + I`` for message passing, and its
   ``_obs_deriv`` — ``W @ X - X`` with ``W`` the row-normalised
   inverse-distance matrix over the radius edges alone — as the target;
3. ``STAVelo.STAVelo``: conv1 attention, conv2 **plain** (``attention=False``
   returns the projection before the message pass, ``gat_conv.py:155-156``),
   conv3 tied-attention, conv4 plain, then ``softplus(x) + 1e-6`` split into
   ``alpha``/``beta``/``gamma`` and composed into ``ds = beta*u - gamma*s`` and
   ``du = alpha - beta*u``;
4. ``train_STAVelo``'s loop: Adam(``lr``, ``weight_decay``),
   ``clip_grad_norm_(5)``, and ``w1*(1 - cos(ds, ds_obs)) + w2*(1 - cos(du,
   du_obs))`` summed over spots and averaged;
5. the readout: ``layers['velocity']`` (``ds``), ``obsm['rate']`` (the
   ``alpha|beta|gamma`` triple) and ``obsm['rep_2']`` (the 30-d bottleneck).

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stavelo.py``)
-------------------------------------------------------------------
On the tutorial's DLPFC 151676 slice the structural bar is met exactly: 3,430
spots, 19,954 directed edges at ``rad_cutoff=150`` and 1,000 genes -- the
tutorial's own 3430 / 19954 / 1000 -- in 1,000 epochs in 9.4 s of epoch loop
(36.7 s on a repeat with concurrent GPU work; the fit is unchanged). With them
aligned the run reports a mean cosine of 0.660 on ``ds`` and 0.942 on ``du``
against the observed moments, and a velocity-field smoothness of 0.618. Two
causes of the earlier 3,455 / 23,495 mismatch were ours and both are the
caller's to repeat: the file's 3,455 spots include 25 with no layer (the
tutorial's loom-and-annotation intersection drops them), and the 19,954 excludes
the self-loops ``Cal_Spatial_Net`` removes before printing.

This entry, through the same ``_prepare`` and on that same spot set, keeps
3,430 spots, 19,954 loop-free edges of 23,384, median degree 6.0 (5.82 per
spot) and 1,000 genes from 6,441 that pass ``min_shared_counts=2``. Its fit is
0.655371 / 0.943450 / 0.612104 on already-dense layers, against the driver's
0.660 / 0.942 / 0.618 on the same preprocessing, graph and 1,000 genes. The
residual is the kernel's float32 training path; the observed moments are the
driver's arithmetic now (``_moments`` accumulates the row-normalised mean in
float64 edge by edge, and the two targets agree to float32 rounding
(max |difference| 1.1e-5 against values up to 1.2e2 on this slice)).
Earlier this entry scored 0.649 / 0.932 / 0.606 because it
held the weight matrix dense float32 instead.

Note that the shared-count rule is not the earlier ``min(spliced.sum,
unspliced.sum)``: on this slice the two keep 6,441 and 12,273 genes. scvelo sums
``spliced+unspliced`` only on spots where **both** layers are positive, which is
what ``_shared_counts`` computes.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The T1 notebook prints no accuracy: it draws the velocity field and a
``velocity_graph``. This tool reports what the objective optimises (mean cosine
of the predicted ``ds``/``du`` against the observed moments) and one property it
does not ask for (spatial smoothness of the field). Neither is an independent
accuracy -- there is no anchor, and a cosine against the derivative the loss was
trained on is a fit, not a validation. It does not claim: arrow direction, a
transition matrix, pseudotime, terminal states, latent time, a cell-type call,
or any comparison with a later stage. Those are scvelo's downstream (through
``STAVelo/velocity.py`` and ``STAVelo/temporal.py``) and are not ported: this
entry ends at the gene-space velocity. No run-to-run envelope has been measured;
the L2 row is one seed's numbers.

The spot set is the caller's. The tutorial's run starts from its loom
intersected with the annotated Visium spots (3,430 of the file's 3,455); this
entry trains on every row it is given, in the input's order, so passing the
file's raw 3,455 rows reproduces neither the 19,954-edge graph nor the fit.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* the two layers are read from ``adata.layers['spliced']``/``['unspliced']``,
  not from a Velocyto loom (``sc.read_loom``); producing them is the caller's
  step, and the tutorial's loom-and-annotation spot filter is not applied;
* every spot keeps a row: upstream's ``train_STAVelo`` drops spots absent from
  ``Spatial_Net`` and ``Transfer_pytorch_Data`` refuses a cell with no
  neighbour, while this entry keeps the input's rows aligned and records the
  spots whose layers are all zero;
* ``moments`` (``Ms``/``Mu``, the smoothed moments scvelo's velocity graph
  walks) is not computed: the model trains on ``utils._obs_deriv`` of the
  scaled layers, which is what upstream's own trainer feeds it;
* the observed moments' weight matrix is accumulated edge by edge in float64
  (``_edge_sum``) rather than held dense: same arithmetic as the driver's
  sparse float64 one (the targets agree to float32 rounding: max
  |difference| 1.1e-5 against values up to 1.2e2 on the tutorial slice),
  memory ``O(edges + n_genes * n_spots)``. The earlier dense float32
  matrix was 47 MB at the tutorial's 3,430 spots and 45 GB at 61,605
  (bincount's float64 ``n x n`` plus the float32 copy);
* the two layers are densified at the input's full gene width before the
  shared-count filter: peak memory is ``n_spots x n_genes_in`` float32 per layer
  -- 962 MB each on the tutorial file's 70,116 genes, of which the model keeps
  1,000 -- and the velocity layer is written at that width again;
* the per-layer scale is computed in float64 (the pre-filter row sums and their
  median) and applied to float32 layers, where scvelo's float32 layers would
  carry the last bit of the division; the selected gene set is the same;
* ``loss_type='mse'`` and ``model='KNN'`` are not ported: the port implements
  the cosine objective and the radius graph, which are the tutorial's and the
  only ones with a measured run. A KNN graph would be an unmeasured protocol.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays with ``spliced``, ``unspliced`` and ``coords`` returns a
:class:`StaveloResult`. There is no ``n_domains``: this tool does not cluster.
"""

# ``train_STAVelo(hidden_dims=[512, 30, 512])``: the encoder is four layers and
# upstream prepends the gene count, so the model sees F -> 512 -> 30 -> 512 ->
# 3F (STAVelo/STAVelo.py:17-27). The L2 driver passes the same triple.
HIDDEN = (512, 30, 512)

# ``train_STAVelo``'s optimiser defaults, which the tutorial call does not
# override and the L2 driver passes unchanged: Adam lr 1e-3, weight_decay 1e-4,
# clip_grad_norm_(5), and the two cosine terms weighted 1 and 1 (w1, w2).
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
TERM_W = (1.0, 1.0)

# The two layers upstream's trainer refuses to run without
# (Train_STAVelo.py:83-84) and the card names (config/tools/stavelo.json).
SPLICED = "spliced"
UNSPLICED = "unspliced"

# A ratio of |ds| to |s| below this means the neighbour mean collapsed onto the
# spot itself and the target is cancellation noise. The L2 driver refuses a run
# at this ratio; the constant is its guard.
NOISE_RATIO = 1e-3

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "26af281f07aff0c90bc95336acdbae4211b31041"
