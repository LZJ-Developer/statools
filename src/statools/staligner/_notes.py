"""STAligner as a public entry point: one stagate autoencoder, plus a cross-section triplet term.

The authors' pipeline (``train_STAligner.py``, pinned to ``7ccad57``) is five
stages, and this module keeps them separable in the order they run:

1. **read** a spot x gene matrix whose spots carry a section label. The
   tutorial concatenates per-section AnnData objects on their shared genes and
   copies the section into ``batch_name``; the entry takes the concatenated
   matrix and reads one column for the section.
2. **select features per section**, on each section's raw counts, and keep the
   columns every section selected. The tutorial calls
   ``sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=5000)``
   per section before ``ad.concat`` (``Tutorial_DLPFC.md:70``); the
   intersection is what the model can see. Normalisation to 1e4 and ``log1p``
   come after the subset, so the size factor is the shared block's total.
3. **build one radius graph per section** (``ST_utils.Cal_Spatial_Net``,
   ``rad_cutoff=150``) and join them block-diagonally by offsetting each
   section's edge indices, so no edge crosses sections. The L2 driver and this
   entry append self-loops; upstream's ``Cal_Spatial_Net`` has that block
   commented out (``ST_utils.py:85-88``).
4. **train**, which is two phases in one network (``train_STAligner.py:170-232``):
   the first ``pretrain_epochs`` steps minimise reconstruction only, then the
   reconstruction loss and ``TripletMarginLoss(margin=1.0, p=2, mean)`` are
   summed. The triplet set is rebuilt every ``rebuild_every`` epochs **from the
   model's own current latent** (``mnn_utils.create_dictionary_mnn`` ->
   ``aligner_triplets``): the anchor and its first mutual-nearest neighbour
   across a section pair are pulled together, and one uniformly drawn spot from
   the anchor's own section is pushed away.
5. **cluster** the joint latent with the named engine (the tutorials'
   ``ST_utils.mclust_R``), so one label means the same region in every section.

Measured facts
--------------
From ``docs/acceptance.md`` (row STAligner), produced by
``tools/run_l2_staligner.py`` on the four adjacent DLPFC sections
151673-151676:

* 14,364 spots in four sections; ``seurat_v3`` top 5,000 per section ->
  **1,125 shared genes**;
* a radius-150 graph of **97,560 directed edges** (self-loops included);
* **1,000 epochs = 500 plain + 500 triplet**, 90.0 s on this device path;
* ARI **0.6080** against the tutorial's **0.6260**, both clustered by mclust
  EEE;
* the same latent under k-means scores **0.3241**. That is why the engine name
  must travel with the number: 0.3241 is not a worse model, it is another
  clusterer on the same embedding. The pre-fix 0.5743 (measured before the
  ``_prepare`` normalisation order was fixed) is superseded.

What the tutorial does not print, and this entry does not claim
---------------------------------------------------------------
* No ARI: this entry partitions and reports per-section domain counts; an ARI
  needs the published layer labels, which the tool never sees. The 0.6080 is
  the L2 driver's number, not a number this entry computes.
* The 0.6080 was measured with the driver's float64 ``log1p`` normalisation
  over the intersection. This entry uses the shared ``statools.prep.normalise``
  (float32), so its own number is expected to agree to the third decimal, not
  bit for bit; it has not been re-measured here.
* One run at seed 42; no run-to-run envelope has been measured. The MNN anchor
  order is read from a Python ``set`` and therefore follows ``PYTHONHASHSEED``
  (the product card records two same-seed runs differing until it was pinned),
  so the MNN draws -- not the weights -- can change across processes.
* This is not a geometric registration: ``obsm['spatial']`` is left as it was,
  and "aligned" means one partition whose labels mean the same region in every
  section, not one coordinate system.
* The product card's per-section ``n_hvg`` default is 3,000; the measured row
  and the tutorial cell are 5,000, which is the default here. The card's
  reference-file plumbing (``--reference``) lives in the product runner, not in
  this entry.
* No denoised expression matrix is written: ``train_STAligner`` returns the
  embedding, and the ``STAGATE_ReX`` layer belongs to ``train_STAGATE``.

Deviations from the authors' configuration, and their consequence
-----------------------------------------------------------------
* Feature selection is the tutorial's per-section order, not a selection on the
  concatenated matrix. The two gene sets share only 277 of 1,125 genes on the
  L2 data (``tools/run_l2_staligner.py``), so an ARI from one is not the
  other's.
* ``Cal_Spatial_Net`` considers only the 50 nearest neighbours before applying
  the radius (``max_neigh=50``); ``statools._graph.radius_edges`` considers
  every pair inside the radius. At radius 150 on Visium (spot pitch 100 px) a
  spot has ~6 neighbours, so the cap never binds on the measured data; on a
  denser lattice it could.
* The pretrain is the driver's 500 epochs and the total is 1,000; upstream's
  own defaults are the same numbers but only through the fixed literal ``range(0,
  500)`` / ``range(500, n_epochs)`` in ``train_STAligner.py``.
* If ``pretrain_epochs=0`` the first triplet set is built from the model's own
  initial forward pass. The L2 driver instead warms it with a 50-d PCA of the
  expression matrix. At the default ``pretrain_epochs=500`` the PCA is never
  reached, so the measured number is unaffected; only a no-pretrain run sees
  the difference.
* Two input forms, one result, as in every other entry: an AnnData-like object
  (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
  arrays returns a :class:`StalignerResult`.
"""

# The vendored autoencoder and optimiser (train_STAligner.py:105-108,
# STAligner.py): hidden [512, 30], Adam lr 1e-3, weight decay 1e-4, gradient
# clip 5. The activation is Epoch's default sigmoid score, which is what the
# L2 driver ran (tools/run_l2_staligner.py:174 passes no activation).
HIDDEN = 512
LATENT = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
ACTIVATION = "sigmoid"

# Normalisation target, the tutorial's normalize_total(target_sum=1e4).
TARGET_SUM = 1e4

# The triplet loop (train_STAligner.py:194-232): upstream's
# TripletMarginLoss(margin=1.0) default, the hard-coded 500-epoch pretrain
# (train_STAligner.py:170), and the 100-epoch rebuild period (line 186).
MARGIN = 1.0
PRETRAIN_EPOCHS = 500
REBUILD_EVERY = 100

# The tutorial's own cells: Cal_Spatial_Net(rad_cutoff=150)
# (Tutorial_DLPFC.md:66), knn_neigh=50 (line 117), n_top_genes=5000 per section
# (line 70). The L2 driver repeats all three.
RADIUS = 150
K_MNN = 50
N_HVG = 5000
HVG_FLAVOR = "seurat_v3"

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "7ccad579186bf9b7af6792cc8c4624ad6580ecb8"
