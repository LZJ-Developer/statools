"""STAMarker as a public entry point: an ensemble of domains, and their markers.

The authors' pipeline is three stages (``stamarker/pipeline.py``):

1. train ``n_members`` leaky-attention graph autoencoders, each on the same
   spot graph, and cluster every member's 30-d embedding into ``n_domains``;
2. combine the member partitions with a co-association matrix -- the share of
   members that put a pair of spots together -- and cut it into ``n_domains``
   by average linkage;
3. for each member, train the plain-linear MLP classifier on that member's
   embedding and the consensus labels, then backpropagate the selected class
   logits to the expression matrix. The mean, relu-clipped gradient is the
   saliency map, and a domain's marker genes are the columns whose L2 norm
   across that domain's spots is above ``mean + alpha * std`` of its log
   scores.

The consensus is *not* assumed to improve on the members. The measured L2 run
(``tools/run_l2_stamarker.py``, DLPFC 151507, five members, 400 epochs) gives a
member mean ARI of 0.5232 against the tutorial's 0.5282, and a co-association
consensus of 0.5180 -- below the member mean. The summary reports every member's
ARI and the consensus ARI separately, so that fact stays visible.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StamarkerResult`. The defaults are the L2 driver's
protocol, which is the only protocol this port has measured end to end. The
authors' tutorial configuration differs in five places, all recorded here and
next to the relevant parameters: ``seurat_v3`` rather than ``seurat`` for the
HVG ranking, a fixed ``rad_cutoff=150`` rather than the derived radius, 1000
rather than 400 autoencoder epochs, the encoder's
``lr=1e-4``/``weight_decay=1e-4`` rather than the driver's ``1e-3``/``0``, and
a ``min_cells=50``/``min_counts=20`` filter before the HVGs that this port
does not apply (every spot and gene is kept so rows stay aligned with the
input object). The measured 0.5232 belongs to the defaults below, not to the
tutorial's configuration.
"""

# The autoencoder the L2 driver ran: the four-layer attention encoder with
# leaky_relu(0.2) on the score. The tutorial's model.yaml asks for lr=1e-4 and
# weight_decay=1e-4; the L2 driver used 1e-3 and 0, and the measured number is
# the driver's, so those are the defaults here.
HIDDEN = 512
LATENT = 30
LR = 1e-3
WEIGHT_DECAY = 0.0
GRAD_CLIP = 5.0
TARGET_SUM = 1e4

# The tutorial's classifier: one hidden layer of 30 (StackClassifier's default
# hidden_dims, models.py:137), Adam at 1e-3 with decay 1e-4, StepLR(250, 0.5).
# The L2 driver stops before this stage, so this stage is the tutorial's, not a
# measured port result.
CLASSIFIER_HIDDEN = (30,)
CLASSIFIER_LR = 1e-3
CLASSIFIER_WEIGHT_DECAY = 1e-4
CLASSIFIER_STEP = 250
CLASSIFIER_GAMMA = 0.5

# Upstream's SVG rule: norm the saliency over a domain's spots, take
# log(score + 1e-3), and keep scores above mean + alpha*std. alpha=1.5 is the
# tutorial notebook's cell and utils.select_svgs' default.
MARKER_ALPHA = 1.5

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "0ef279ac90af8ac6921cf3d45e43a5c0c7da7bf8"
