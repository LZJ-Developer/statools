"""STAMO as a public entry point: two modalities, one guidance graph, one joint latent.

Upstream is ``models/stamo.py``: ``STAMOTrainer.compute_losses`` (349),
``train_step`` (495) and ``fit`` (948); the graph attention layers and the two
negative-binomial decoders in ``models/sc.py``; the guidance graph in
``genomics.rna_anchored_guidance_graph`` (473); the minibatch collate in
``models/data.py`` (``AnnDataset`` 380, ``GraphDataset`` 800); the epoch loop in
``models/base.py`` (``Trainer.fit`` 116) with STAMO's plugins; and the
stage-2 anchor pairing in ``utils.FGWOT_mapping`` (1186). This package's
``kernels/stamo.py`` holds the port of the step and of the host side; this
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
``align_burnin=50``, ``data_batch_size=128``, ``n_domains=7``, clustering
``mclust``, seed 666.

What *is* measured is the port itself. ``tests/check_stamo.py`` holds one
training step -- every loss term, every forward tensor, every parameter
gradient and one update's parameter deltas -- against a float64 transcription
of the upstream source. ``tests/check_stamo_loop.py`` holds the host side
against **upstream's own functions and classes**: the guidance graph, both
datasets, the schedule and the epoch loop; 255 quantities, worst 0.11x its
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

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _graph, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError
from statools.stamarker import _ari

# The ARI formula is one fact and it already lives once, in stamarker; a shared
# `statools/_metrics.py` is the right home (reported rather than edited here).

# Upstream `STAMOTrainer.compile`'s defaults (stamo.py 224-254), which the
# workbench runner does not override: hidden 256, discriminator hidden 256,
# dropout 0.2, RMSprop at 2e-3 (alpha .99, eps 1e-8) and the six loss weights.
# `latent_dim` is a parameter below because the driver sets it.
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


@dataclass
class StamoResult:
    """What the array form returns: the latents, the partitions and the record.

    ``latent`` maps each modality's name to its ``(n_spots, latent_dim)``
    posterior mean; ``joint_latent`` is the same rows stacked in the order the
    modalities appear in ``data``. ``labels`` maps each modality to its slice
    of the joint partition, so the two sections are numbered on one scale.
    ``own_labels`` is the same shape from a partition of each modality's own
    latent, or ``None`` when ``skip_unimodal_clustering`` was set. Both label
    arrays are model-inferred. ``summary`` carries the domain sizes, the
    between-modality ARI and the evidence labels; ``provenance`` carries the
    parameters, the device, the upstream commit and the run record.
    """

    latent: dict
    joint_latent: np.ndarray
    labels: dict
    own_labels: dict | None
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stamo).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _domains_rule(n_domains) -> str:
    """The count is the driver's unless someone changed it; say which, and why."""
    dflt = inspect.signature(stamo).parameters["n_domains"].default
    return ("the L2 driver's count (the tutorial clusters with leiden at 1.3 "
            "and names no count; 7 is the product card's choice, not a "
            "published ARI's count)"
            if n_domains == dflt else "caller")


def _budget_rule(name, value, what) -> str:
    """A budget the driver fixed, and what running one stage changes about it."""
    dflt = inspect.signature(stamo).parameters[name].default
    if value != dflt:
        return "caller"
    return (f"the L2 driver's {what} ({dflt}); this entry runs one fit stage, "
            "not upstream's pretrain -> OT -> fine-tune pair")


def _model_inferred(own_labels) -> tuple:
    names = ["latent", "joint_latent", "labels"]
    if own_labels is not None:
        names.append("own_labels")
    return tuple(names)


def _evidence_labels(own_labels) -> dict:
    """Which quantities in this result are model outputs, said in one place."""
    out = {
        "latent": "model-inferred (the encoder's posterior mean after fit)",
        "joint_latent": "model-inferred (the modality latents stacked)",
        "labels": "model-inferred (the named engine's partition of the joint "
                  "latent)",
        "own_labels": "model-inferred (the named engine's partition of each "
                      "modality's own latent)",
        "ari_between_modalities": "derived from two model-inferred partitions; "
                                  "not an external truth and not a bar",
        "counts": "measured input counts; never imputed",
        "representation": "caller-supplied, or derived from the counts by "
                          "library-size normalisation + log1p (a model input)",
        "guidance": "measured edge list, or the rank-paired fallback (rank "
                    "adjacency, not genomics)",
        "graph": "measured radius graph; the degree statistics are this run's",
    }
    if own_labels is None:
        out.pop("own_labels")
    return out


def _params_record(mods, attrs, n_domains, cluster_engine, cluster_rule,
                   guidance_info, graph_stats, n_epochs, align_burnin,
                   latent_dim, data_batch_size, skip_unimodal, seed,
                   hyper, loss_first, loss_last) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence is this run's measurement, not the L2 row's number: the
    selected feature counts, the measured spacing and median degree, the graph
    sizes, and the first/last ``vae_loss``. A default that came from the driver
    says so; the one default that is only the card's choice -- ``n_domains`` --
    says that too.
    """
    radius_values, radius_evidence, derived = {}, {}, []
    for m in mods:
        g = graph_stats[m["name"]]
        radius_values[m["name"]] = float(g["radius"])
        radius_evidence[m["name"]] = {
            "nn_p50": (None if g["nn_p50"] is None
                       else round(float(g["nn_p50"]), 6)),
            "median_degree": round(float(g["median_degree"]), 6)}
        derived.append(g["nn_p50"] is not None)
    radius_rule = ("2 x median NN spacing" if all(derived)
                   else "caller" if not any(derived)
                   else "mixed: derived where nn_p50 is present, caller otherwise")
    features = {m["name"]: int(m["model_counts"].shape[1]) for m in mods}
    return {
        "modalities": _record.param(
            list(attrs["names"]),
            "the caller's mapping order; every modality is on the same spots"),
        "spatial_key": _record.param(
            attrs["spatial_key"],
            _rule("spatial_key", attrs["spatial_key"])),
        "rep_key": _record.param(
            attrs["rep_key"],
            "tool default (unchanged)" if attrs["rep_key"] ==
            inspect.signature(stamo).parameters["rep_key"].default else "caller"),
        "n_domains": _record.param(
            int(n_domains), _domains_rule(n_domains),
            evidence=({"domains": attrs["domains"]}
                      if attrs.get("domains") else None)),
        "n_features": _record.param(
            attrs["n_features"],
            "all features (no selection; the tutorial's 5,000 genes and "
            "100,000 peaks are the workbench adapter's prep)"
            if attrs["n_features"] is None
            else "caller's per-modality feature count",
            {"selected": features}),
        "hvg_flavor": _record.param(
            attrs["hvg_flavor"],
            "tool default (unchanged)" if attrs["hvg_flavor"] ==
            inspect.signature(stamo).parameters["hvg_flavor"].default
            else "caller"),
        "radius": _record.param(
            radius_values, radius_rule + " (per modality)", radius_evidence),
        "n_epochs": _record.param(
            int(n_epochs), _budget_rule("n_epochs", n_epochs, "per-stage budget"),
            {"epochs_run": int(attrs["epochs_run"]),
             "vae_loss_first": loss_first, "vae_loss_last": loss_last}),
        "align_burnin": _record.param(
            int(align_burnin),
            _budget_rule("align_burnin", align_burnin, "burn-in")),
        "latent_dim": _record.param(
            int(latent_dim),
            _budget_rule("latent_dim", latent_dim, "latent width"),
            evidence=({"latent_shape": attrs["latent_shape"]}
                      if attrs.get("latent_shape") else None)),
        "data_batch_size": _record.param(
            int(data_batch_size),
            _budget_rule("data_batch_size", data_batch_size, "spot minibatch"),
            evidence=({"steps": attrs["steps"]}
                      if attrs.get("steps") is not None else None)),
        "skip_unimodal_clustering": _record.param(
            bool(skip_unimodal),
            _rule("skip_unimodal_clustering", skip_unimodal),
            evidence=({"own_partitions": attrs["own_partitions"]}
                      if attrs.get("own_partitions") is not None else None)),
        "seed": _record.param(int(seed), _rule("seed", seed)),
        "cluster": _record.param(
            cluster_engine, cluster_rule,
            evidence=({"domains": attrs["domains"]}
                      if attrs.get("domains") else None)),
        "guidance": _record.param(
            guidance_info,
            "rank-paired cross-modality edges (rank adjacency, not genomics)"
            if guidance_info["source"] == "rank-paired"
            else "caller-supplied edges"),
        "graph_batch": _record.param(
            {"graph_batch_size": int(hyper["graph_batch_size"]),
             "patience": int(hyper["patience"]),
             "reduce_lr_patience": int(hyper["reduce_lr_patience"])},
            "upstream's AUTO: ceil(graph.size / 32) and resolve_hyperparams' "
            "effective-progress formulas"),
        "model": _record.param(
            {"hidden": HIDDEN, "disc_hidden": DISC_HIDDEN, "dropout": DROPOUT,
             "lr": LR, "rms_alpha": RMS_ALPHA, "rms_eps": RMS_EPS,
             "lam_data": LAM_DATA, "lam_kl": LAM_KL, "lam_graph": LAM_GRAPH,
             "lam_align": LAM_ALIGN, "lam_cos": LAM_COS, "lam_gate": LAM_GATE,
             "neg_samples": NEG_SAMPLES},
            "the port's Step defaults, which are upstream "
            "STAMOTrainer.compile's (stamo.py 224-254)"),
    }


@tool
def stamo(
    data: Annotated[dict, Param(
        description="Modalities on the same spots, keyed by modality name: "
                    "two or more values, each an AnnData-like object "
                    "(obs/obsm/layers, counts in layers['counts'] or .X, "
                    "coordinates in obsm[spatial_key]) or a dict with 'x' "
                    "(spots x features counts), 'coords', and optionally "
                    "'rep'/'genes'. Row i is the same spot in every modality.")],
    *,
    guidance: Annotated[Any, Param(
        description="The guidance graph over feature labels: a sequence of "
                    "edges (u, v[, weight[, sign]]), or {'edges': ...}. u/v are "
                    "feature names, or integer positions in the concatenated "
                    "feature order; weight defaults to 1.0 and sign to +1. "
                    "Every feature without a self-loop gets one. None builds "
                    "the rank-paired cross-modality graph -- feature rank i in "
                    "one modality linked to rank i in the others -- which "
                    "encodes rank adjacency, not genomics.")] = None,
    spatial_key: Annotated[str, Param(
        description="obsm key holding a modality's coordinates, in that "
                    "section's own coordinate units.",
        basis={"kind": "lookup", "by": "the input's obsm keys",
               "values": {"spatial": "the workbench adapter's coordinates"}})] = "spatial",
    rep_key: Annotated[str | None, Param(
        description="obsm key holding a modality's encoder representation (the "
                    "workbench's X_feat). None disables the lookup. A dict "
                    "modality uses 'rep' or 'representation' regardless. When "
                    "neither is present the representation is derived from the "
                    "counts by library-size normalisation + log1p -- for peaks "
                    "that is not the tutorial's LSI.",
        basis={"kind": "lookup", "by": "the workbench adapter's obsm keys",
               "values": {"X_feat": "configure_dataset(use_rep='X_feat')",
                          "None": "derive the representation from the counts"}})] = "X_feat",
    coords: Annotated[Any, Param(
        description="Shared (n_spots, 2) coordinates for modalities that carry "
                    "none; a modality's own coordinates win. Use this when the "
                    "two modalities are measured on one section.")] = None,
    n_domains: Annotated[int, Param(
        description="Domains the joint latent is cut into, and the same count "
                    "for each modality's own partition. The default is the L2 "
                    "driver's 7; the tutorial clusters with leiden at "
                    "resolution 1.3 and names no count, so 7 is a choice, not "
                    "a measured count.",
        ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: n_domains=7, the product card's default",
            ("the tutorial's Tutorial1_RNA_H3K27ac.ipynb clusters the joint "
             "latent with leiden at 1.3 and fixes no G, so no published ARI "
             "count exists to default to")]})] = 7,
    n_features: Annotated[Any, Param(
        description="Features kept per modality before the model: None keeps "
                    "every feature, an int applies to every modality, a dict "
                    "keyed by modality name overrides per modality. Only used "
                    "when no representation is supplied; a supplied "
                    "representation and a differing selection together are "
                    "refused. The tutorial's 5,000 genes and 100,000 peaks are "
                    "the workbench adapter's prep, not this entry's default.",
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamo.py: TUTORIAL n_hvg=5000, n_peak=100000, both "
             "selected by the workbench adapter"),
            ("kernels/stamo.py's module docstring: HVG selection, LSI/PCA and "
             "the spatial graph stay the caller's")]})] = None,
    hvg_flavor: Annotated[str, Param(
        description="Ranking used when n_features selects features: 'seurat_v3' "
                    "ranks raw counts with scanpy's LOESS (needs "
                    "statools[prep]); 'seurat' ranks normalised variance and "
                    "needs only numpy. Unused when a representation is "
                    "supplied or n_features is None.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            ("the workbench's _hvg_order ranks raw counts with "
             "highly_variable_genes(flavor='seurat_v3')")]})] = "seurat_v3",
    radius: Annotated[Any, Param(
        description="Radius-graph cutoff in coordinate units: a number for "
                    "every modality, or a dict keyed by modality name. None "
                    "derives it per modality from the measured nearest-neighbour "
                    "spacing (~2x nn_p50); a radius whose measured median "
                    "degree leaves [2, 30] is refused with a retry. The "
                    "tutorial's rad_cutoff=1.3 is P22's array unit, not a "
                    "universal default.",
        basis={"kind": "scale", "from": "nn_p50", "factor": [1.1, 3],
               "aim": [1.5, 2.5],
               "evidence": [("tools/run_l2_stamo.py: rad_cutoff=1.3 on P22, "
                             "whose coordinates are array units")]})] = None,
    n_epochs: Annotated[int, Param(
        description="Epochs of this entry's one fit stage. The driver asks "
                    "upstream's two-stage train for 300 epochs per stage; this "
                    "entry runs one stage, so 300 here is not the tutorial's "
                    "total budget. A pilot cuts it to 10.",
        ge=1, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamo.py: max_epochs=300, align_burnin=50, "
             "data_batch_size=128"),
            ("upstream models/__init__.py:190-250 runs the same fit_kws twice "
             "(pretrain with align_burnin=inf, then fine-tune)")]})] = 300,
    align_burnin: Annotated[int, Param(
        description="Epochs before the learning-rate reductions and early "
                    "stopping start (the adversarial noise anneals over the "
                    "same window). 0 disables the burn-in.",
        ge=0, le=5000,
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: align_burnin=50"]})] = 50,
    latent_dim: Annotated[int, Param(
        description="Width of each modality's latent and of the joint latent.",
        ge=2, le=512,
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: latent_dim=50",
            "STAMO's configure_dataset/train default is latent_dim=50"]})] = 50,
    data_batch_size: Annotated[int, Param(
        description="Spots per minibatch; the one-fetch cost is this many "
                    "spots plus each anchor's one-hop neighbours. The graph "
                    "minibatch is AUTO (ceil(graph.size / 32)).",
        ge=2, le=8192,
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: data_batch_size=128",
            "upstream STAMOModel.fit's default is 128"]})] = 128,
    skip_unimodal_clustering: Annotated[bool, Param(
        description="Skip the independent per-modality partitions. They are "
                    "what the between-modality ARI is computed from, so "
                    "skipping them leaves that reading absent rather than zero.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: skip_unimodal_clustering=False"]})] = False,
    seed: Annotated[int, Param(
        description="Base seed: weights, dropout, the reparameterisation noise, "
                    "the spatial negatives and both dataset shuffles are keyed "
                    "by it.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stamo.py: seed=666"]})] = 666,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns a latent into domains. "
                    "'mclust_eee' is the model the product's 'mclust' names "
                    "(one shared EEE covariance) and the engine the L2 driver "
                    "ran. A callable is a test hook only and must be named with "
                    "cluster_name.",
        choices=_clustering.ENGINES,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stamo.py: clustering='mclust'; the adapter maps it "
             "to mclust EEE"),
            ("the engine is part of the result: the same latent under another "
             "engine is a different partition")]})] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names a "
                    "built-in engine.")] = None,
) -> Any:
    """Integrate two modalities on one section into a joint latent and domains.

    Use when
        - The user has two modalities measured on the same spots -- the
          validated case is RNA plus CUT&Tag chromatin accessibility -- and
          wants one joint latent and one domain partition across both.
        - The user asks whether the two modalities put the same spots in the
          same domains: the independent per-modality partitions and their ARI
          are reported next to the joint one.
        - The user has a guidance graph over the features (or accepts the
          rank-paired fallback) and wants the port's graph encoder, collate and
          epoch loop to fit it torch-free.

    Not for
        - One modality: use stagate (domains) or seareg (a spot x peak matrix).
        - Two sections of the same tissue, or two species: use staligner or
          stacame; this entry pairs rows, not tissue regions.
        - A tutorial-level STAMO reproduction: upstream's pretrain -> FGW
          anchor pairing -> fine-tune-with-adopted-weights run needs torch and
          lives in the workbench runner. This entry is one fit stage from a
          fresh initialisation.
        - Genomic guidance from a GTF, or the peak LSI representation: the
          caller supplies the edges and the representation. Nothing here reads
          a GTF or runs bedtools.
        - A section whose dense n x n spatial adjacency (4 n^2 bytes per
          modality, held twice: once per dataset and once in the inference
          step) does not fit. The workbench's batched encoder is the path for
          that scale; this entry's inference pass is full-batch.

    Writes
        - ``data[m].obsm['STAMO']``: that modality's ``(n_spots, latent_dim)``
          posterior mean.
        - ``data[m].obs['STAMO_domain']``: that modality's slice of the joint
          partition, 0-based.
        - ``data[m].obs['STAMO_domain_own']``: the independent partition of
          that modality's own latent, absent when
          ``skip_unimodal_clustering`` is set.
        - ``data[m].uns['STAMO_summary']``: the domain sizes, the
          between-modality ARI and ``summary['evidence']``, which labels every
          model output as model-inferred.
        - ``data[m].uns['statools']``: the provenance and the run record.
        No expression matrix or reconstruction layer is written, and ``.X`` is
        never modified. The array form (a mapping of plain dicts) returns a
        :class:`StamoResult` with the same arrays instead.

    The tutorial prints no accuracy -- it plots a joint UMAP, the domains on
    both sections and one cross-predicted marker -- so this entry has no L2
    number to reproduce and does not claim one. What is measured is the port:
    one step against a float64 transcription (``check_stamo``) and the host
    side against upstream's own classes (``check_stamo_loop``, 255 quantities,
    worst 0.11x its bar). The defaults are the L2 driver's protocol, with the
    deviations and their consequences in the module docstring; the one
    default that is only the product card's choice is ``n_domains=7``, because
    the tutorial's leiden@1.3 names no count. The spatial graph is the shared
    symmetric radius graph, and the modalities are paired by row order, not by
    the FGW anchor mapping.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> coords = np.array([[i, j] for i in range(12) for j in range(10)],
    ...                   np.float64)
    >>> data = {}
    >>> for name, shift in (("RNA", 0.0), ("CT", 0.3)):
    ...     x = rng.poisson(1.0 + shift, size=(120, 60)).astype(np.float32)
    ...     x[:, 0] += (coords[:, 0] > 5).astype(np.float32) * 3.0
    ...     data[name] = {"x": x, "coords": coords}
    >>> thirds = lambda z, k: (np.arange(z.shape[0]) * k) // z.shape[0]
    >>> res = stamo(data, n_domains=3, n_epochs=2, data_batch_size=60,
    ...             latent_dim=8, cluster=thirds, cluster_name="test_thirds",
    ...             skip_unimodal_clustering=True)
    >>> res.latent["RNA"].shape, res.joint_latent.shape
    ((120, 8), (240, 8))
    >>> res.labels["RNA"].shape, res.provenance["tool"], res.provenance["seed"]
    ((120,), 'stamo', 666)
    """
    t0 = time.perf_counter()

    # Refuse an unknown engine or an unnamed callable before any model work:
    # the engine name is part of every domain number the tool reports.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]
    cluster_rule = ("caller-supplied callable" if callable(cluster)
                    else _rule("cluster", cluster))
    _check_scalars(n_domains, latent_dim, data_batch_size, n_epochs,
                   align_burnin)

    mods = _read_input(data, spatial_key, rep_key, coords)
    _prepare(mods, n_features, hvg_flavor)
    target = data if any(m["target"] is not None for m in mods) else None

    bundle = _build_guidance(guidance, mods)
    graph_stats = [_build_graph(m["coords"], _radius_value(radius, m["name"]))
                   for m in mods]
    for m, g in zip(mods, graph_stats):
        m["graph"] = g
        m["adj"] = _adjacency(g, m["coords"].shape[0])

    ann, gd = _assembled(mods, bundle)
    tr, hist, hyper = _train(ann, gd, bundle["idx"], int(n_epochs),
                             int(align_burnin), int(latent_dim),
                             int(data_batch_size), int(seed))
    first, last = _loss_span(hist)
    if hist.stop == "nan" or not (np.isfinite(first) and np.isfinite(last)):
        raise ToolError(
            "nonfinite_embedding",
            f"training stopped on a non-finite {hist.stop or 'loss'} "
            f"(vae_loss first {first!r}, last {last!r})",
            fix="re-run with fewer epochs or another seed; a non-finite step "
                "is a refusal, not a matrix of NaNs downstream",
            retry_with={"n_epochs": max(1, int(n_epochs) // 2),
                        "seed": int(seed) + 1},
        )
    latents = _encode(tr, mods, bundle, int(latent_dim), int(seed), int(n_epochs))

    n = mods[0]["x"].shape[0]
    names = [m["name"] for m in mods]
    joint = np.vstack(latents)
    joint_labels, joint_summary = _clustering.cluster(
        joint, int(n_domains), cluster, name=cluster_name)
    labels = {name: np.asarray(joint_labels[k * n:(k + 1) * n], np.int64)
              for k, name in enumerate(names)}
    own = {}
    own_summary = {}
    if not skip_unimodal_clustering:
        for k, name in enumerate(names):
            own[name], own_summary[name] = _clustering.cluster(
                latents[k], int(n_domains), cluster, name=cluster_name)
    own_labels = own if not skip_unimodal_clustering else None
    ari = _between_modalities(own_labels, names)

    guidance_info = bundle["info"]
    summary = {
        "evidence": _evidence_labels(own_labels),
        "modalities": {
            m["name"]: {"spots": int(m["x"].shape[0]),
                        "features": int(m["model_counts"].shape[1]),
                        "representation": int(m["rep_used"].shape[1]),
                        "counts_source": m["counts_source"],
                        "representation_source": m["rep_source"],
                        "selection": m["selection"]}
            for m in mods},
        "guidance": guidance_info,
        "graph": {m["name"]: _graph_summary(m["graph"]) for m in mods},
        "training": {
            "epochs": int(n_epochs),
            "epochs_run": len(hist.epochs),
            "steps": int(sum(e["steps"] for e in hist.epochs)),
            "stop": hist.stop,
            "best_epoch": hist.best_epoch,
            "restored": hist.restored,
            "align_burnin": int(align_burnin),
            "data_batch_size": int(data_batch_size),
            "graph_batch_size": int(hyper["graph_batch_size"]),
            "patience": int(hyper["patience"]),
            "reduce_lr_patience": int(hyper["reduce_lr_patience"]),
            "lr_final": float(tr.lr),
            "vae_loss_first": first,
            "vae_loss_last": last,
        },
        "domains": {
            name: {str(int(d)): int((labels[name] == d).sum())
                   for d in np.unique(labels[name])}
            for name in names},
        "own_domains": (None if own_labels is None else {
            name: {str(int(d)): int((own_labels[name] == d).sum())
                   for d in np.unique(own_labels[name])}
            for name in names}),
        "ari": ari,
        "clustering": {"joint": joint_summary,
                       "own": own_summary or None},
        "device": _device_name(tr.dev),
    }
    provenance = {
        "tool": "stamo",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "rep_key": rep_key,
            "n_domains": int(n_domains),
            "n_features": n_features,
            "hvg_flavor": hvg_flavor,
            "radius": {m["name"]: float(m["graph"]["radius"]) for m in mods},
            "n_epochs": int(n_epochs),
            "align_burnin": int(align_burnin),
            "latent_dim": int(latent_dim),
            "data_batch_size": int(data_batch_size),
            "skip_unimodal_clustering": bool(skip_unimodal_clustering),
            "seed": int(seed),
            "cluster": cluster_engine,
        },
        "model": {"hidden": HIDDEN, "disc_hidden": DISC_HIDDEN,
                  "dropout": DROPOUT, "lr": LR, "rms_alpha": RMS_ALPHA,
                  "rms_eps": RMS_EPS, "lam_data": LAM_DATA, "lam_kl": LAM_KL,
                  "lam_graph": LAM_GRAPH, "lam_align": LAM_ALIGN,
                  "lam_cos": LAM_COS, "lam_gate": LAM_GATE,
                  "neg_samples": NEG_SAMPLES},
        "guidance": guidance_info,
        "graph": {m["name"]: _graph_summary(m["graph"]) for m in mods},
        "training": summary["training"],
        "device": _device_name(tr.dev),
        "upstream_commit": UPSTREAM_COMMIT,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    attrs = {"names": names, "spatial_key": spatial_key, "rep_key": rep_key,
             "n_features": n_features, "hvg_flavor": hvg_flavor,
             "epochs_run": len(hist.epochs),
             "domains": {"joint": int(np.unique(joint_labels).size),
                         **{name: int(np.unique(labels[name]).size)
                            for name in names}},
             "latent_shape": [int(n), int(latent_dim)],
             "steps": int(sum(e["steps"] for e in hist.epochs)),
             "own_partitions": bool(own_labels is not None)}
    record_inputs = {}
    for m in mods:
        record_inputs[f"{m['name']}/counts"] = _record.digest(m["x"])
        record_inputs[f"{m['name']}/coords"] = _record.digest(m["coords"])
        if m["rep"] is not None:
            record_inputs[f"{m['name']}/rep"] = _record.digest(m["rep"])
    # The guidance graph is an input the caller can choose: two runs on the
    # same counts and different edges are different experiments, so the
    # resolved triplets are digested alongside the matrices.
    record_inputs["guidance/src"] = _record.digest(bundle["eidx"][0])
    record_inputs["guidance/dst"] = _record.digest(bundle["eidx"][1])
    record_inputs["guidance/weight"] = _record.digest(bundle["ewt"])
    record_inputs["guidance/sign"] = _record.digest(bundle["esgn"])
    record_outputs = {"joint_latent": _record.digest(joint)}
    for k, name in enumerate(names):
        record_outputs[f"{name}/latent"] = _record.digest(latents[k])
        record_outputs[f"{name}/labels"] = _record.digest(labels[name])
        if own_labels is not None:
            record_outputs[f"{name}/own_labels"] = _record.digest(
                own_labels[name])
    provenance["record"] = _record.build(
        tool="stamo",
        params=_params_record(
            mods, attrs, n_domains, cluster_engine, cluster_rule,
            guidance_info, {m["name"]: m["graph"] for m in mods}, n_epochs,
            align_burnin, latent_dim, data_batch_size,
            skip_unimodal_clustering, seed, hyper, first, last),
        inputs=record_inputs,
        outputs=record_outputs,
        device=_device_name(tr.dev),
        model_inferred=_model_inferred(own_labels),
        determinism={
            "class": "seed_sensitive",
            "note": "weights, dropout, the reparameterisation noise, the "
                    "spatial negatives and both dataset shuffles are keyed by "
                    "the seed; the tutorial prints no number and no run-to-run "
                    "envelope has been measured for this port",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StamoResult(latent={name: latents[k] for k, name in enumerate(names)},
                           joint_latent=joint, labels=labels,
                           own_labels=own_labels, summary=summary,
                           provenance=provenance)
    _write(target, latents, labels, own_labels, summary, provenance, names)
    return target


def _check_scalars(n_domains, latent_dim, data_batch_size, n_epochs,
                   align_burnin):
    """The values the schema ranges declare, checked where a crash would lie.

    ``latent_dim=0`` and a negative batch size fail inside a shader dispatch,
    where the cause is invisible; a refusal before any device work says what is
    wrong. The schema carries the same bounds, so an agent sees them too.
    """
    checks = (("latent_dim", latent_dim, 2), ("data_batch_size",
                                             data_batch_size, 2),
              ("n_epochs", n_epochs, 1), ("align_burnin", align_burnin, 0),
              ("n_domains", n_domains, 2))
    for name, value, low in checks:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ToolError(
                "invalid_data_type", f"{name}={value!r} is not an integer",
                fix=f"pass an integer {name} >= {low}")
        if int(value) < low:
            raise ToolError(
                "invalid_data_type", f"{name}={int(value)} is below {low}",
                fix=f"pass {name} >= {low}", retry_with={name: low})


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, rep_key, coords):
    """One dict per modality: counts, coordinates, representation, names, target.

    Duck typing rather than an anndata import, as in the other entries: the
    contract is ``obs``/``obsm``/``layers``. Counts are ``layers['counts']``
    when present (the workbench's convention) and ``.X`` otherwise; a dict
    modality reads ``'x'`` (or ``'counts'``). Every modality must have the same
    spot count, and a spot is row ``i`` in all of them; upstream's partial
    pairing is not exposed here.

    The checks happen before any graph or model work: a section with fewer than
    100 spots, a non-finite count or a coordinate array that does not line up
    is a refusal with a repair, not a crash in a dispatch.
    """
    if not isinstance(data, dict):
        raise ToolError(
            "invalid_data_type",
            f"expected a mapping of modality name -> object/dict, got "
            f"{type(data).__name__}",
            fix="pass {'RNA': <AnnData-like or dict>, 'CT': ...}; a single "
                "modality is stagate's or seareg's call, not this one",
        )
    if len(data) < 2:
        raise ToolError(
            "invalid_data_type",
            f"{len(data)} modalit{'y' if len(data) == 1 else 'ies'}; STAMO "
            "needs at least two",
            fix="pass two modalities on the same spots, e.g. 'RNA' and 'CT'",
        )
    names = [str(k) for k in data]
    if len(set(names)) != len(names):
        raise ToolError(
            "invalid_data_type",
            "two modality keys collapse to the same name after str()",
            fix="use distinct string keys",
        )

    shared = None
    if coords is not None:
        shared = np.asarray(coords, np.float64)
        if shared.ndim != 2 or shared.shape[1] < 2:
            raise ToolError(
                "missing_spatial",
                f"coords has shape {shared.shape}; expected (n_spots, 2)",
                fix="pass one x/y row per spot",
            )
        shared = shared[:, :2]
        if not np.isfinite(shared).all():
            raise ToolError(
                "missing_spatial", "the shared coords contain NaN or inf",
                fix="drop or impute the missing coordinates before calling",
            )

    mods, n_ref = [], None
    for entry, name in zip(data.values(), names):
        obj = all(hasattr(entry, a) for a in ("obs", "obsm", "layers"))
        if obj:
            if "counts" in entry.layers:
                x = _prep.dense(entry.layers["counts"])
                counts_source = "layers['counts']"
            else:
                x = _prep.dense(entry.X)
                counts_source = "X"
            c = _coords_for_object(entry, spatial_key, shared, name)
            rep = None
            rep_source = None
            if rep_key is not None and rep_key in entry.obsm:
                rep = np.asarray(entry.obsm[rep_key], np.float32)
                rep_source = f"obsm[{rep_key!r}]"
            var_names = getattr(entry, "var_names", None)
            genes = None if var_names is None else np.asarray(var_names, str)
            target = entry
        elif isinstance(entry, dict):
            x = entry.get("x", entry.get("counts"))
            if x is None:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} has no counts under 'x' (or 'counts')",
                    fix="pass the spot x feature count matrix under 'x'",
                )
            x = _prep.dense(x)
            counts_source = "dict['x']"
            c = entry.get("coords")
            if c is None:
                c = entry.get(spatial_key)
            if c is None:
                c = shared
            rep = entry.get("rep", entry.get("representation"))
            rep_source = "dict['rep']" if rep is not None else None
            if rep is None and rep_key is not None:
                rep = entry.get(rep_key)
                rep_source = f"dict[{rep_key!r}]" if rep is not None else None
            rep = None if rep is None else np.asarray(rep, np.float32)
            genes = entry.get("genes", entry.get("names"))
            genes = None if genes is None else np.asarray(genes, str)
            target = None
        else:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} is {type(entry).__name__}; expected an "
                "AnnData-like object or a dict",
                fix="pass an object with obs/obsm/layers, or "
                    "{'x': counts, 'coords': coordinates}",
            )

        if c is None:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} has no coordinates",
                fix="store them in obsm[spatial_key], pass 'coords' in the "
                    "dict, or pass shared coords= for all modalities",
            )
        coords_arr = np.asarray(c, np.float64)
        if coords_arr.ndim != 2 or coords_arr.shape[1] < 2:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} coordinates have shape {coords_arr.shape}; "
                "expected (n_spots, 2)",
                fix="pass one x/y row per spot",
            )
        coords_arr = coords_arr[:, :2]
        if not np.isfinite(coords_arr).all():
            raise ToolError(
                "missing_spatial",
                f"modality {name!r} coordinates contain NaN or inf",
                fix="drop or impute the missing coordinates before calling",
            )

        x = np.asarray(x, np.float32)
        if x.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts have shape {x.shape}; expected "
                "(n_spots, n_features)",
                fix="pass a two-dimensional spot x feature matrix",
            )
        n = int(x.shape[0])
        if n < 2:
            raise ToolError(
                "too_few_spots", f"modality {name!r} has {n} spot(s)",
                fix="pass an (n_spots, n_features) matrix with at least 100 "
                    "spots")
        if coords_arr.shape[0] != n:
            raise ToolError(
                "missing_spatial",
                f"modality {name!r}: {coords_arr.shape[0]} coordinates for "
                f"{n} spots",
                fix="pass one coordinate row per spot",
            )
        if shared is not None and shared.shape[0] != n:
            raise ToolError(
                "missing_spatial",
                f"shared coords have {shared.shape[0]} rows for modality "
                f"{name!r}'s {n} spots",
                fix="pass shared coords with one row per spot",
            )
        if n_ref is None:
            n_ref = n
        elif n != n_ref:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} has {n} spots; another modality has {n_ref}; "
                "this entry pairs row i with row i",
                fix="pass modalities measured on the same spots in the same "
                    "row order (the tutorial's case), or align them first",
            )
        if x.shape[1] < 1:
            raise ToolError(
                "too_few_hvgs", f"modality {name!r} has no features",
                fix="pass a matrix with at least two features")
        if not np.isfinite(x).all():
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts contain NaN or inf",
                fix="drop or impute non-finite counts before calling")
        if float(x.min()) < 0.0:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} counts have negative values",
                fix="pass raw or log-normalised non-negative counts")
        if genes is None:
            genes = np.asarray([f"{name}:{i}" for i in range(x.shape[1])], str)
        elif genes.size != x.shape[1]:
            raise ToolError(
                "invalid_data_type",
                f"modality {name!r} has {genes.size} feature names for "
                f"{x.shape[1]} columns",
                fix="pass one feature name per column, or leave the names out")
        if rep is not None:
            if rep.ndim != 2 or rep.shape[0] != n or rep.shape[1] < 1:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} representation has shape {rep.shape} "
                    f"for {n} spots; expected (n_spots, >=1)",
                    fix="pass one row per spot, or leave the representation out")
            if not np.isfinite(rep).all():
                raise ToolError(
                    "invalid_data_type",
                    f"modality {name!r} representation contains NaN or inf",
                    fix="drop or impute the missing representation values")

        mods.append({"name": name, "x": x, "coords": coords_arr,
                     "rep": rep, "rep_source": rep_source, "genes": genes,
                     "counts_source": counts_source, "target": target})
    forms = {m["target"] is not None for m in mods}
    if len(forms) > 1:
        raise ToolError(
            "invalid_data_type",
            "the mapping mixes AnnData-like objects and plain dicts; one "
            "return form cannot carry both",
            fix="pass all modalities as objects (written in place) or all as "
                "dicts (a StamoResult)",
        )
    if n_ref is not None and n_ref < 100:
        raise ToolError(
            "too_few_spots",
            f"{n_ref} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=10, not fewer spots)",
        )
    return mods


def _coords_for_object(entry, spatial_key, shared, name):
    """The object's own coords, the shared array, or a refusal naming a key."""
    if spatial_key in entry.obsm:
        return entry.obsm[spatial_key]
    if shared is not None:
        return shared
    available = sorted(k for k in entry.obsm
                       if np.asarray(entry.obsm[k]).ndim == 2)
    raise ToolError(
        "missing_spatial",
        f"modality {name!r}: obsm has no {spatial_key!r} entry; found "
        f"{available or 'none'}",
        fix="store the coordinates in obsm['spatial'], pass shared coords=, "
            "or pass spatial_key with the key that holds them",
        retry_with={"spatial_key": available[0]} if available else None,
    )


# ---------------------------------------------------------------- prep
def _n_features_for(spec, name, n_genes):
    """How many of this modality's features the model keeps; None = all."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        value = spec.get(name, spec.get(str(name)))
        if value is None:
            return None
    elif isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        value = int(spec)
    else:
        raise ToolError(
            "invalid_data_type",
            f"n_features={spec!r} is neither None, an int, nor a dict keyed by "
            "modality name",
            fix="pass None, an int, or {'RNA': 5000, 'CT': 100000}",
        )
    value = int(value)
    if value < 2:
        raise ToolError(
            "too_few_hvgs",
            f"n_features={value} for modality {name!r} selects fewer than two "
            "features",
            fix="raise n_features; a graph attention layer needs at least two "
                "input columns",
            retry_with={"n_features": 2},
        )
    return min(value, int(n_genes))


def _prepare(mods, n_features, flavor):
    """Fill each modality's model columns and representation, in one order.

    With a supplied representation, the counts keep their own width and no
    selection happens: the representation and the feature count would then
    describe two different column sets, which is refused rather than guessed.
    Without one, ``n_features`` selects the top-variance features through
    ``statools.prep`` and the representation is the library-size normalised,
    ``log1p``'d copy of those columns -- upstream's ``X_feat`` for RNA. The
    order is the shared one: for ``seurat`` the variance is ranked on the
    normalised full matrix, for ``seurat_v3`` on the raw counts.
    """
    if isinstance(n_features, dict):
        unknown = set(map(str, n_features)) - {m["name"] for m in mods}
        if unknown:
            raise ToolError(
                "invalid_data_type",
                f"n_features names {sorted(unknown)}, which are not modalities",
                fix=f"use the mapping's keys: {[m['name'] for m in mods]}",
            )
    for m in mods:
        x = m["x"]
        k = _n_features_for(n_features, m["name"], x.shape[1])
        if m["rep"] is not None:
            if k is not None and k != x.shape[1]:
                raise ToolError(
                    "invalid_data_type",
                    f"modality {m['name']!r} supplies a representation of "
                    f"{m['rep'].shape[1]} columns and n_features={k} for "
                    f"{x.shape[1]} count columns; the two cannot both decide "
                    "the model's column set",
                    fix="drop n_features when a representation is supplied, or "
                        "make n_features equal the count width",
                )
            m["model_counts"] = x
            m["rep_used"] = m["rep"]
            m["features"] = m["genes"]
            m["selection"] = "caller representation; all features kept"
            continue
        if x.shape[1] < 2:
            raise ToolError(
                "too_few_hvgs",
                f"modality {m['name']!r} has {x.shape[1]} feature(s)",
                fix="pass a matrix with at least two features",
            )
        if k is None:
            idx = np.arange(x.shape[1])
            m["selection"] = "all features (no selection)"
        else:
            idx = _prep.select_hvg(x, k, flavor)
            if idx.size < 2:
                raise ToolError(
                    "too_few_hvgs",
                    f"modality {m['name']!r}: only {idx.size} feature(s) were "
                    "selected",
                    fix="raise n_features or pass a matrix with more features",
                )
            m["selection"] = f"top {idx.size} by {flavor}"
        model = np.ascontiguousarray(x[:, idx])
        rep = np.ascontiguousarray(
            _prep.normalise(x[:, idx]) if flavor == "seurat_v3"
            else _prep.normalise(x)[:, idx])
        if model.shape[1] < 2:
            raise ToolError(
                "too_few_hvgs",
                f"modality {m['name']!r} keeps {model.shape[1]} feature(s)",
                fix="raise n_features or pass more features",
            )
        m["model_counts"] = model
        m["rep_used"] = rep
        m["features"] = np.asarray(m["genes"])[idx]
        m["rep_source"] = (m["rep_source"] or
                           f"derived by library-size normalisation + log1p "
                           f"({m['selection']})")


# ---------------------------------------------------------------- guidance
def _build_guidance(guidance, mods):
    """``(Guidance, vertices, idx, info)``: the model's cross-modality graph.

    Vertex order is the concatenated feature order of the modalities, in the
    caller's mapping order. A label that occurs in two modalities is refused,
    because the graph would collapse the two features into one vertex; the
    workbench prefixes the second modality's names for the same reason.
    Integer endpoints index the same concatenated order. Every feature without
    a self-loop gets one of weight 1 and sign +1, as upstream's assembly adds
    ``G + I``; loops the caller supplies are kept as given.
    """
    from statools.kernels.stamo import Guidance, edge_triplets

    vertices, index = [], {}
    for m in mods:
        for feature in m["features"]:
            label = str(feature)
            if label in index:
                raise ToolError(
                    "invalid_data_type",
                    f"feature label {label!r} occurs in more than one modality; "
                    "the guidance graph would merge the two features",
                    fix="prefix the second modality's feature names, e.g. "
                        "'CT|peak:1', or leave the names out to get generated "
                        "'<modality>:<i>' labels",
                )
            index[label] = len(vertices)
            vertices.append(label)
    n_vertices = len(vertices)

    def vertex(endpoint):
        if isinstance(endpoint, str):
            if endpoint not in index:
                sample = ", ".join(vertices[:4])
                raise ToolError(
                    "invalid_data_type",
                    f"guidance names the feature {endpoint!r}, which is not in "
                    f"the model's feature set (first: {sample}, ...)",
                    fix="name features that survived selection, or index them "
                        "by their position in the concatenated feature order",
                )
            return index[endpoint]
        if isinstance(endpoint, (int, np.integer)) and not isinstance(endpoint,
                                                                    bool):
            if 0 <= int(endpoint) < n_vertices:
                return int(endpoint)
            raise ToolError(
                "invalid_data_type",
                f"guidance endpoint {int(endpoint)} is outside "
                f"0..{n_vertices - 1}",
                fix="index the concatenated feature order, or pass feature names",
            )
        raise ToolError(
            "invalid_data_type",
            f"guidance endpoint {endpoint!r} is neither a feature name nor an "
            "integer index",
            fix="pass feature names or positions in the concatenated feature "
                "order",
        )

    if guidance is None:
        source = "rank-paired"
        edges = []
        width = min(len(m["features"]) for m in mods)
        for i in range(width):
            src = int(index[str(mods[0]["features"][i])])
            for m in mods[1:]:
                dst = int(index[str(m["features"][i])])
                edges.append((src, dst, 1.0, 1, "fwd"))
                edges.append((dst, src, 1.0, 1, "rev"))
    else:
        source = "caller"
        if isinstance(guidance, dict):
            if "edges" not in guidance:
                raise ToolError(
                    "invalid_data_type",
                    "a guidance dict must carry 'edges'",
                    fix="pass {'edges': [(u, v, weight, sign), ...]}, or a "
                        "plain sequence of edges",
                )
            edges_in = guidance["edges"]
        else:
            edges_in = guidance
        try:
            edges_in = list(edges_in)
        except TypeError as exc:
            raise ToolError(
                "invalid_data_type",
                f"guidance is {type(guidance).__name__}; expected a sequence of "
                "edges",
                fix="pass [(u, v), ...] or [(u, v, weight, sign), ...]",
            ) from exc
        edges = []
        for edge in edges_in:
            try:
                parts = list(edge)
            except TypeError as exc:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} is not a sequence",
                    fix="pass (u, v[, weight[, sign]]) per edge",
                ) from exc
            if len(parts) not in (2, 3, 4):
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has {len(parts)} entries; expected "
                    "2, 3 or 4",
                    fix="pass (u, v), (u, v, weight) or (u, v, weight, sign)",
                )
            u, v = vertex(parts[0]), vertex(parts[1])
            try:
                weight = 1.0 if len(parts) < 3 else float(parts[2])
                sign = 1 if len(parts) < 4 else int(parts[3])
            except (TypeError, ValueError) as exc:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has a non-numeric weight or sign",
                    fix="pass (u, v), (u, v, weight) or (u, v, weight, sign) "
                        "with a number for weight and +1/-1 for sign",
                ) from exc
            if not np.isfinite(weight) or weight < 0.0:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has weight {weight!r}; weights are "
                    "finite and non-negative",
                    fix="pass a non-negative edge weight, or omit it for 1.0",
                )
            if sign not in (-1, 1):
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has sign {sign!r}; upstream only "
                    "uses +1 and -1",
                    fix="pass sign +1 or -1, or omit it for +1",
                )
            edges.append((u, v, weight, sign,
                          "loop" if u == v else "fwd"))

    looped = {int(u) for u, v, _w, _s, _k in edges if int(u) == int(v)}
    loops = 0
    for i in range(n_vertices):
        if i not in looped:
            edges.append((i, i, 1.0, 1, "loop"))
            loops += 1
    cross = sum(1 for u, v, _w, _s, _k in edges if int(u) != int(v))
    if cross == 0:
        raise ToolError(
            "invalid_data_type",
            "the guidance graph has no edge between two different features",
            fix="add at least one cross-modality edge, or pass guidance=None "
                "for the rank-paired graph",
        )

    graph = Guidance.from_edges(
        vertices, [(vertices[u], vertices[v], w, s, kind)
                   for u, v, w, s, kind in edges])
    eidx, ewt, esgn = edge_triplets(graph, vertices)
    idx = [np.asarray([index[str(f)] for f in m["features"]], np.uint32)
           for m in mods]
    info = {"source": source, "vertices": int(n_vertices),
            "edges": int(eidx.shape[1]), "self_loops": int(sum(
                1 for u, v, _w, _s, _k in edges if int(u) == int(v))),
            "cross_edges": int(cross)}
    return {"graph": graph, "vertices": vertices, "idx": idx,
            "eidx": eidx, "ewt": ewt, "esgn": esgn, "info": info}


# ---------------------------------------------------------------- graph
def _radius_value(radius, name):
    """The radius for one modality: a number, a dict's entry, or None."""
    if radius is None:
        return None
    if isinstance(radius, dict):
        value = radius.get(name, radius.get(str(name)))
        if value is None:
            return None
    else:
        value = radius
    if isinstance(value, (int, float, np.integer, np.floating)) \
            and not isinstance(value, bool):
        value = float(value)
        if np.isfinite(value) and value > 0.0:
            return value
        raise ToolError(
            "implausible_radius",
            f"radius={value!r} for modality {name!r}; it must be finite and "
            "positive",
            fix="pass a positive radius in the slice's coordinate units, or "
                "None to derive it from the measured spacing",
            retry_with={"radius": None},
        )
    raise ToolError(
        "invalid_data_type",
        f"radius={radius!r} is neither a number nor a dict keyed by modality",
        fix="pass a number, {'RNA': 1.3, 'CT': 1.3}, or None",
    )


def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    if radius is not None:
        return max(1e-9, float(radius)), None
    p50 = _graph.nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "implausible_radius",
            f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
            "because the spots coincide or the coordinates are degenerate",
            fix="supply coordinates in the slice's own unit, or pass radius "
                "explicitly if the spots really sit on one point",
        )
    return max(1, min(1000, round(2.0 * p50))), p50


def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph`` with one.

    The retry value is measured on this slice by building graphs at candidate
    radii, not copied from a constant. Self-loops are appended, as upstream's
    ``Cal_Spatial_Net`` adds ``G + I`` after printing the neighbour count: a
    spot whose only evidence is its own expression still has a definition.
    """
    n = coords.shape[0]
    radius_used, p50 = _resolve_radius(coords, radius)
    src, dst, total = _graph.radius_edges(coords, radius_used)
    if src is None:
        return _refuse_graph(coords, radius_used, float(total) / n, True,
                             total, p50)
    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _refuse_graph(coords, radius_used, median_degree, False, total,
                             p50)
    loops = np.arange(n, dtype=np.int64)
    return {"radius": float(radius_used), "nn_p50": p50,
            "src": np.concatenate([src.astype(np.int64), loops]),
            "dst": np.concatenate([dst.astype(np.int64), loops]),
            "degree": degree, "median_degree": median_degree,
            "neighbour_edges": int(total), "self_loops": int(n)}


def _refuse_graph(coords, radius, median_degree, overflow, total, p50):
    if p50 is None:  # a caller's fixed radius: measure the spacing for the retry
        p50 = _graph.nn_spacing(coords)
    if not np.isfinite(p50) or p50 <= 0:
        raise ToolError(
            "empty_graph",
            f"radius {radius} gives median degree {median_degree:g} and the "
            "spots coincide, so no radius separates them",
            fix="check the coordinate unit; every spot sits on one point",
        )
    retry = _landed_radius(coords, radius, median_degree, p50)
    detail = (f"more than {total} directed edges" if overflow
              else f"median degree {median_degree:g}")
    raise ToolError(
        "empty_graph",
        f"radius {radius} gives {detail}; the admissible window is [2, 30]",
        fix="pass radius in retry_with: it is derived from this slice's "
            f"measured nearest-neighbour spacing (nn_p50 {p50:.4g})",
        retry_with={"radius": retry},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours and each following probe corrects with the degree just
    measured. Every candidate is verified by building the graph, because a
    retry that fails the same check is worse than no retry.
    """
    target, lo, hi = 6.0, 1, 1000
    n = coords.shape[0]
    cand = int(np.clip(round(radius * np.sqrt(target / max(median_degree, 0.25))),
                       lo, hi))
    measured = median_degree
    for _ in range(4):
        src, _, _ = _graph.radius_edges(coords, cand)
        if src is None:  # still far too dense
            measured = float(_graph.EDGE_LIMIT)
            nxt = int(np.clip(round(cand * np.sqrt(target / measured)), lo, hi))
        else:
            measured = float(np.median(np.bincount(src, minlength=n)))
            if 2 <= measured <= 30:
                return cand
            nxt = int(np.clip(round(cand * np.sqrt(target / max(measured, 0.25))),
                              lo, hi))
        if nxt == cand:
            break
        cand = nxt
    # The scaling did not converge (a clustered or lattice slice); fall back to
    # the spacing-derived radius and leave it to the caller's audit.
    return int(np.clip(round(2.0 * p50), lo, hi))


def _adjacency(graph, n):
    """The dense (n, n) adjacency the collate reads, self-loops included."""
    adj = np.zeros((n, n), np.float32)
    adj[graph["src"], graph["dst"]] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def _graph_summary(graph):
    return {"radius": float(graph["radius"]),
            "edges": int(graph["src"].size),
            "neighbour_edges": int(graph["neighbour_edges"]),
            "self_loops": int(graph["self_loops"]),
            "median_degree": float(graph["median_degree"]),
            "isolated_spots": int((graph["degree"] == 0).sum()),
            "nn_p50": (None if graph["nn_p50"] is None
                       else round(float(graph["nn_p50"]), 6))}


# ---------------------------------------------------------------- model
def _assembled(mods, bundle):
    """``(AnnDataset, GraphDataset)``: the port's collate, device-free.

    The five extracted blocks are in upstream's order -- counts, representation,
    batch index, cell-type label, discriminator weight -- then each modality's
    spatial submatrix, then the paired mask. The blocks the step does not read
    are upstream's defaults: batch index 0, label -1, weight 1. Every modality
    gets the same spot ids, so the shared view is ``n`` rows and the paired
    mask is all ones; a spot is row ``i`` everywhere.
    """
    from statools.kernels.stamo import AnnDataset, GraphDataset

    names = [m["name"] for m in mods]
    n = mods[0]["x"].shape[0]
    ids = [list(range(n)) for _ in names]
    arrays = {
        "x": [m["model_counts"] for m in mods],
        "xrep": [m["rep_used"] for m in mods],
        "xbch": [np.zeros(n, np.int64) for _ in names],
        "xlbl": [-np.ones(n, np.int64) for _ in names],
        "xdwt": [np.ones(n, np.float32) for _ in names],
    }
    ann = AnnDataset(ids, arrays, [m["adj"] for m in mods], mode="train")
    graph = GraphDataset(bundle["eidx"], bundle["ewt"], bundle["esgn"],
                         neg_samples=NEG_SAMPLES)
    return ann, graph


def _train(ann, graph, idx, n_epochs, align_burnin, latent_dim,
           data_batch_size, seed, dev=None):
    """Drive the port's ``Trainer`` through the port's ``fit``; return it.

    The loop owns the batching, the epoch order, the schedule and the
    checkpoint; the trainer owns the parameters and both RMSprop moments. The
    AUTO quantities are upstream's: the graph batch splits the sampled-edge
    count into 32, and the two patience values come from ``resolve_hyperparams``
    (the driver leaves them AUTO). ``dev`` is reused across calls and steps.
    """
    from statools.kernels.stamo import Trainer, fit, resolve_hyperparams

    hyper = resolve_hyperparams(
        ann.size, data_batch_size, LR, val_split=VAL_SPLIT,
        graph_size=graph.size, graph_batches=GRAPH_BATCHES)
    trainer = Trainer(
        idx, seed=int(seed), H=HIDDEN, L=int(latent_dim), hd=DISC_HIDDEN,
        dropout=DROPOUT, lam_data=LAM_DATA, lam_kl=LAM_KL,
        lam_graph=LAM_GRAPH, lam_align=LAM_ALIGN, lam_cos=LAM_COS,
        lam_gate_rec=LAM_GATE, lr=LR, rms_alpha=RMS_ALPHA, rms_eps=RMS_EPS,
        dev=dev)
    hist = fit(
        trainer, ann, graph, data_batch_size=int(data_batch_size),
        graph_batch_size=int(hyper["graph_batch_size"]),
        align_burnin=int(align_burnin), max_epochs=int(n_epochs),
        patience=int(hyper["patience"]),
        reduce_lr_patience=int(hyper["reduce_lr_patience"]),
        random_seed=int(seed), monitor="vae_loss")
    return trainer, hist, hyper


def _loss_span(hist):
    """``(first, last)`` ``vae_loss`` this run measured, as floats."""
    if not hist.epochs:
        return float("nan"), float("nan")
    first = float(hist.epochs[0]["metrics"].get("vae_loss", np.nan))
    last = float(hist.epochs[-1]["metrics"].get("vae_loss", np.nan))
    return first, last


def _encode(trainer, mods, bundle, latent_dim, seed, n_epochs):
    """Each modality's posterior mean from one full-batch encoder pass.

    The port keeps no running batch-norm statistics, so inference re-runs the
    encoder's training-mode statistics over every spot with dropout off; the
    buffer read is ``loc``, the quantity upstream's ``encode_data_minibatch``
    returns as ``u.mean``. The adjacency is the dense per-modality graph the
    training collate used, so the latent is not a minibatch average. A
    non-finite latent is a refusal with a cheaper retry, not a result.
    """
    from statools.kernels.stamo import Step, normalize_edges

    names = [m["name"] for m in mods]
    n = mods[0]["x"].shape[0]
    enorm = normalize_edges(bundle["eidx"], bundle["ewt"])
    guidance = (bundle["eidx"][0], bundle["eidx"][1], enorm, bundle["esgn"],
                None)
    step = Step(
        [m["model_counts"] for m in mods], [m["rep_used"] for m in mods],
        [m["adj"] for m in mods], np.ones((n, len(names)), np.float32),
        guidance, bundle["idx"], H=HIDDEN, L=int(latent_dim), hd=DISC_HIDDEN,
        seed=int(seed), dropout=0.0, lam_data=LAM_DATA, lam_kl=LAM_KL,
        lam_graph=LAM_GRAPH, lam_align=LAM_ALIGN, lam_cos=LAM_COS,
        lam_gate_rec=LAM_GATE, lr=LR, rms_alpha=RMS_ALPHA, rms_eps=RMS_EPS,
        init=trainer.params, dev=trainer.dev)
    step.forward()
    latents = [step.dev.read(f"k{k}_loc", (n, int(latent_dim))).astype(np.float32)
               for k in range(len(names))]
    for name, latent in zip(names, latents):
        if not np.isfinite(latent).all():
            raise ToolError(
                "nonfinite_embedding",
                f"modality {name!r}'s latent contains NaN or inf",
                fix="re-run with fewer epochs or another seed; inference "
                    "diverged after training did not",
                retry_with={"n_epochs": max(1, int(n_epochs) // 2),
                            "seed": int(seed) + 1},
            )
    return latents


def _between_modalities(own_labels, names):
    """Pairwise ARIs between the independent per-modality partitions.

    Upstream's workbench reports ``ari_rna_ct`` for exactly this comparison:
    do the two modalities put the same spots in the same domains? It is a
    reading of two model outputs against each other, never against a truth.
    """
    if own_labels is None:
        return None
    pairs = {}
    values = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}|{names[j]}"
            value = float(_ari(own_labels[names[i]], own_labels[names[j]]))
            pairs[key] = value
            values.append(value)
    return {"pairs": pairs, "mean": float(np.mean(values)) if values else None,
            "note": "two model-inferred partitions compared to each other; "
                    "not an external truth and not a bar"}


# ---------------------------------------------------------------- write
def _device_name(dev) -> str:
    """The adapter's own name, recorded so a timing can be traced to a card."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


def _write(data, latents, labels, own_labels, summary, provenance, names):
    """Write each AnnData-like modality's latent, domains and record in place."""
    for k, (entry, name) in enumerate(zip(data.values(), names)):
        if not all(hasattr(entry, a) for a in ("obs", "obsm", "layers")):
            continue  # a dict modality: the array form's Result carries it
        entry.obsm["STAMO"] = np.asarray(latents[k], np.float32)
        entry.obs["STAMO_domain"] = np.asarray(labels[name], np.int64)
        if own_labels is not None:
            entry.obs["STAMO_domain_own"] = np.asarray(
                own_labels[name], np.int64)
        entry.uns["STAMO_summary"] = summary
        _state.publish(entry, "stamo", provenance, obsm=("STAMO",),
                       obs=["STAMO_domain"] + (
                           ["STAMO_domain_own"]
                           if own_labels is not None else []),
                       uns=("STAMO_summary",))
