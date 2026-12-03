"""STAX as a public entry point: a dual-head VAE over one spot graph, its domains.

The authors' pipeline (``STAX/STA``, upstream ``a5af4dac``) is three stages:

1. ``STA.pp.process_adata`` selects ``n_top_features`` genes by ``seurat_v3``
   on the **raw counts**, then normalises the whole matrix (``normalize_total``
   to 1e4, ``log1p``) and subsets it; ``STA.pp.process_graph`` builds the
   radius graph on the coordinates and stores ``G + I``. LSI is upstream's
   separate epigenomics input (``STA.pp.lsi``); this entry's measured protocol
   is expression.
2. ``STA.model.STAX`` -> ``Model.fit`` trains a variational graph autoencoder.
   The encoder is one attention head over the input, two heads for a residual
   hidden layer, and two heads each for the posterior mean and log variance
   (dgl ``GATConv`` with ``leaky_relu(0.2)`` scores; ``mean(-2)`` is a mean
   over heads). ``z`` is reparameterised from ``mu`` and ``var``; the decoder
   averages two attention heads into a batch-normed ``leaky_relu(0.01)``
   layer, then one output attention pass and ``relu``. The loss is
   ``alpha * mse(rec, x) + beta * KL(N(mu, var) || N(0, 1))``. Adam runs at
   1e-3 with weight decay 5e-4, the batch-norm parameters at 10x that rate, a
   linear warm-up over the first 10% of the epochs then a linear decay, and a
   gradient-norm clip of 10. ``h_dim=16`` and ``multiple=8`` make 128-wide
   hidden layers and a 16-d latent.
3. ``encode_batch(out='latent')`` returns the posterior mean (``mu``), which
   ``STA.tl.mclust_R`` partitions at the domain count with mclust EEE and then
   smooths with ``refine_label``: every spot takes the majority label among its
   50 nearest neighbours. ``encode_batch(out='impute')`` returns the decoder
   output clipped at 0.

Measured facts (``docs/acceptance.md``; ``tools/run_l2_stax.py all 300 0``)
--------------------------------------------------------------------------
On the twelve DLPFC sections of tutorial 1, at the driver's protocol -- 5,000
genes by ``seurat_v3`` on counts, the whole matrix normalised then subset, a
Radius-150 graph, 300 epochs at seed 0, seven domains except five for
151669-151672, mclust EEE on the 16-d latent mean, and ``mclust_R``'s
radius-50 smoothing -- this port's mean ARI is **0.5143 raw / 0.5407
smoothed** against the same twelve slices through upstream's ``Model.fit`` on
the same matrix, graph and engine at **0.5305 / 0.5579**. The paired mean
delta is -0.016 raw and -0.017 smoothed over a ``|delta|`` median of 0.054,
and the two sides cross per slice in both directions (151509: 0.462 vs 0.697;
151670: 0.353 vs 0.255). The tutorial's printed 0.5763 sits 0.018 above the
rerun. The optimisation dominates at this budget: upstream moves 0.02 at one
seed and the port 0.055 across seeds 0/1/2 on 151507. The partitions the two
implementations produce agree at ARI 0.654 raw / 0.705 smoothed across the
twelve (spread 0.506-0.893), so the plan's 0.8 agreement bar holds on two
slices, not in general. The honest claim is the same envelope as the rerun,
not a match to the paper.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints the smoothed ARI and a domain map. This entry also reports
the raw partition, the latent and the imputed matrix, but no held-out
correlation for the imputed matrix has been measured for this port (the plan's
5% generation bar is not established here), and no run-to-run envelope beyond
the seeds named above exists. The default ``n_domains=7`` is the tutorial's
count for eight of the twelve sections; 151669-151672 use 5, so a 12-slice mean
at seven is not that row's number for those four. It does not claim the latent
beats a PCA, and it does not claim the imputed matrix is better than the input.

Deviations from the authors' configuration, all recorded
--------------------------------------------------------
* radius is fixed at 150, the tutorial's Visium-pixel ``cutoff_list``; a slice
  in another unit that leaves the graph's median degree outside [2, 30] is
  refused with a radius measured on that slice, not silently re-scaled;
* clustering is ``mclust_eee`` through ``mclust_py`` rather than R's
  ``mclust_R`` through rpy2. Both sides of the L2 row used this engine, so the
  comparison is engine-matched, not a reproduction of the tutorial's R fit;
* smoothing is the same radius-50 majority rule, reimplemented on the shared
  chunked distance pass, where upstream calls sklearn's k-NN. On exact distance
  ties the neighbour order -- and therefore a spot's label -- can differ;
* the tutorial's ``process_data`` also concatenates several sections, writes
  pseudo-coordinates for a section without them and carries ``spot_quality``;
  this entry is one section with real coordinates, and none of that is used;
* LSI features are not part of this entry: ``prep.reduce_lsi`` reproduces
  upstream's LSI bit for bit (``tests/check_lsi.py``), but no STAX-on-LSI run
  has been measured, so the entry would be presenting an unmeasured path as if
  it were this tool's protocol.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StaxResult`. The defaults are the L2 driver's
protocol, which is the only protocol this port has measured end to end.
"""


# The vendored trainer's shape (upstream trainer.py:15-27, model.py:17-27,137-144):
# h_dim=16, multiple=8 (a 128-wide hidden layer), two attention heads, a 16-d
# latent; Adam lr 1e-3 / weight_decay 5e-4, the batch-norm group at 10x the
# rate, alpha=beta=1 and a gradient-norm clip of 10. The L2 driver passes the
# kernel's same defaults and only sets n_epoch and the seed.
HIDDEN = 16
MULTIPLE = 8
HEADS = 2
LATENT = HIDDEN
LR = 1e-3
WEIGHT_DECAY = 5e-4
GRAD_CLIP = 10.0
ALPHA = 1.0
BETA = 1.0

# The tutorial's readout (STA/tools/clustering.py:48-73): mclust_R's default
# smooth=True, radius=50 -- the majority label among the 50 nearest spots.
SMOOTH_RADIUS = 50

# The tutorial's protocol on Visium pixels (tools/run_l2_stax.py:42-52):
# n_top_features=5000 (seurat_v3 on counts), cutoff_list=[150].
N_HVG = 5000
RADIUS = 150
N_EPOCHS = 300
SEED = 0

# The commit the vendored source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "a5af4dac59774fadfea2197c108375c23bbe7c04"
