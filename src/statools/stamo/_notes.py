"""STAMO as a public entry point: two modalities, one guidance graph, one joint latent.

Upstream is ``models/stamo.py``: ``STAMOTrainer.compute_losses`` (349),
``train_step`` (495) and ``fit`` (948); the graph attention layers and the two
negative-binomial decoders in ``models/sc.py``; the guidance graph in
``genomics.rna_anchored_guidance_graph`` (473); the minibatch collate in
``models/data.py`` (``AnnDataset`` 380, ``GraphDataset`` 800); the epoch loop in
``models/base.py`` (``Trainer.fit`` 116) with STAMO's plugins; and the
stage-2 anchor pairing in ``utils.FGWOT_mapping`` (1186). This package's
``kernels/stamo/`` holds the port of the step and of the host side; this
module puts the public contract around it. The entry is **torch-free**: it uses
numpy and the package's wgpu kernels, imports ``statools.kernels.stamo`` only
inside the functions that need it, and never imports torch, scanpy's LSI path,
pybedtools or a GTF reader.

What the entry runs, in order. The caller supplies two (or more) modalities on
the same spots: counts, spatial coordinates and, optionally, the encoder
representation. The entry validates them, optionally selects features and
derives a representation by library-size normalisation + ``log1p``, assembles
the guidance graph (the caller's edges, or the adapter's rank-paired fallback
when none is given), builds one symmetric radius graph per modality, constructs
the port's ``AnnDataset``/``GraphDataset`` collate, drives the port's
``Trainer`` through the port's ``fit`` for ``n_epochs``, reads each modality's
posterior mean from one full-batch encoder pass, and partitions the joint
latent into ``n_domains`` with a named engine. The array form returns a
:class:`StamoResult`; a mapping of AnnData-like objects is written in place and
returned.

Measured facts (``docs/acceptance.md`` and ``tools/run_l2_stamo.py``)
---------------------------------------------------------------------
The tutorial-level run is the workbench's ``service/tools/runners/stamo.py``:
it wires upstream's ``models.train`` (pretrain, then FGW anchor pairing, then
fine-tune with the pretrained weights), needs torch, and runs in a torch venv
that has no wgpu. It reports **no number** -- the tutorial plots a joint UMAP,
the domains on both sections and one cross-predicted marker -- so there is no
L2 ARI for STAMO to compare against. ``tools/run_l2_stamo.py`` records the
tutorial's protocol: RNA ``n_hvg=5000``, peaks ``n_peak=100000``,
``rad_cutoff=1.3`` in P22 array units, ``latent_dim=50``, ``max_epochs=300``,
``align_burnin=50``, ``batch_size=128``, ``n_domains=7``, clustering
``mclust``, seed 666.

What *is* measured is the port itself. ``tests/check_stamo.py`` holds one
training step -- every loss term, every forward tensor, every parameter
gradient and one update's parameter deltas -- against a float64 transcription
of the upstream source. ``tests/check_stamo_loop.py`` holds the host side
against **upstream's own functions and classes**: the guidance graph, both
datasets, the schedule and the epoch loop; 256 quantities, worst 0.07x its
bar, and five deliberate mutations each turn a named row red. Those are the
evidence for the pieces this entry composes; they are not evidence that this
entry reproduces the tutorial.

What this entry does not cover, and does not claim
--------------------------------------------------
* **The two-stage trajectory.** Upstream's ``models.train`` (143-264) pretrains
  with ``align_burnin=inf`` and ``safe_burnin=False``, encodes the pretrain
  latents, solves the FGW anchor pairing, renames the target's anchors to the
  source names, adopts the pretrain parameters and fine-tunes with seed+1.
  This entry runs **one** ``fit`` stage from a fresh initialisation; the
  pretrain/OT/fine-tune wiring and ``adopt_pretrained_model`` are not ported.
  ``kernels.stamo.anchor_pairs`` is the pairing solver, not wired into training
  here.
* **Data preparation.** The tutorial's RNA HVGs, the peak LSI block
  (``Epigenome_preprocess``), the GTF/bedtools genomic guidance graph and the
  workbench's ``Cal_Spatial_Net`` are the caller's (or the workbench's). This
  entry either reads a supplied representation or derives one by
  library-size normalisation + ``log1p``; for peaks that is *not* the
  tutorial's LSI representation.
* **Cross-modality pairing.** The modalities are assumed to be measured on the
  same spots in the same row order. Upstream uses the FGW pairing to match
  anchors on partially overlapping profiles; this entry's collate pairs row
  ``i`` with row ``i``.
* **Mixing quality.** No iLISI, ARI against a truth, or "domains are right" is
  claimed. ``summary['ari']['between_modalities']`` compares two
  model-inferred partitions with each other; it is a reading, not a bar.
* **The tutorial's numbers.** The tutorial prints none; this entry invents
  none. A domain partition it returns is a model output, labelled model-inferred.

Deviations from the authors' configuration, with their consequence
------------------------------------------------------------------
* one fit stage rather than pretrain + fine-tune (upstream spends the epoch
  budget twice; this entry spends it once, so it is not the same trajectory);
* the guidance graph is an explicit edge list; the tutorial's is built from a
  GTF and bedtools (the rank-paired fallback encodes rank adjacency, not
  genomics, and says so);
* the derived representation is the shared ``prep.normalise`` (target 1e4,
  ``log1p``), where the workbench's RNA path calls ``sc.pp.normalize_total``
  with scanpy's default target (the median library size); a caller who needs
  the tutorial's exact matrix supplies ``rep`` instead;
* the representation is supplied or log-normalised counts, not peak LSI;
* the spatial graph is the shared symmetric radius graph (``_graph``), where
  ``Cal_Spatial_Net`` keeps one direction per spot and caps each spot at
  ``max_neigh``; the edge-loss positives are the upper triangle either way;
* the radius is derived from the measured nearest-neighbour spacing by default,
  because the driver's ``1.3`` is P22's array unit and a fixed radius is not
  portable to another section; a radius outside the [2, 30] median-degree
  window is refused with a measured retry;
* ``n_features`` is the caller's (``None`` keeps every feature); the tutorial's
  5,000 genes and 100,000 peaks belong to the workbench's prep;
* ``n_domains`` defaults to the driver's 7, but the tutorial clusters with
  ``leiden`` at resolution 1.3 and names no count, so 7 is a choice, not the
  tutorial's count and not a published ARI's count;
* inference reads the posterior mean with batch statistics over all spots and
  dropout off; upstream's ``encode_data_minibatch`` runs the encoder in eval
  mode with the (unported) running batch-norm statistics.
"""

from __future__ import annotations

HIDDEN = 256
DISC_HIDDEN = 256
DROPOUT = 0.2
LR = 2e-3
RMS_ALPHA = 0.99
RMS_EPS = 1e-8
LAM_DATA = 1.0
LAM_KL = 1.0
LAM_GRAPH = 0.02
LAM_ALIGN = 0.05
LAM_COS = 0.02
LAM_GATE = 0.001

# `STAMOModel.fit`'s defaults the driver does not set: 10 negative endpoints per
# drawn edge, val_split 0.1 (required but unused -- upstream's validator is
# commented out), safe_burnin True, and 32 graph batches for the AUTO size.
NEG_SAMPLES = 10
VAL_SPLIT = 0.1
GRAPH_BATCHES = 32

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "bcaf45ba2a9f707f400d78032f37d55bdaadcac1"


