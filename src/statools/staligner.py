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


@dataclass
class StalignerResult:
    """What the array form returns: one joint latent and one joint partition.

    ``embedding`` is ``(n_spots, 30)`` on the input's row order, the latent
    every section was put into; ``labels`` is the 0-based joint partition of
    that latent, so a label means the same region in every section;
    ``slices`` is the section label this entry read for each row, returned so
    the caller can join the partition back to its sections.
    """

    embedding: np.ndarray
    labels: np.ndarray
    slices: np.ndarray
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(staligner).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _domains_rule(n_domains) -> str:
    """The count is the tutorial's unless someone changed it; say which."""
    dflt = inspect.signature(staligner).parameters["n_domains"].default
    return ("the tutorial's count (comparable to a published ARI)"
            if n_domains == dflt else "caller")


def _radius_rule(radius) -> str:
    """A fixed cutoff is the tutorial's number; None is derived per section."""
    if radius is None:
        return "2 x median NN spacing, derived per section"
    dflt = inspect.signature(staligner).parameters["radius"].default
    return ("the tutorial's fixed rad_cutoff=150 (Tutorial_DLPFC.md:66)"
            if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    dflt = inspect.signature(staligner).parameters["n_epochs"].default
    return ("the L2 driver's 1000 (500 plain + 500 triplet)"
            if n_epochs == dflt else "caller")


def _pretrain_rule(pretrain_epochs) -> str:
    dflt = inspect.signature(staligner).parameters["pretrain_epochs"].default
    return ("the L2 driver's 500 plain epochs (train_STAligner.py:170)"
            if pretrain_epochs == dflt else "caller")


def _hvg_rule(n_hvg, hvg_flavor) -> str:
    dflt = inspect.signature(staligner).parameters["n_hvg"].default
    dflt_flavor = inspect.signature(staligner).parameters["hvg_flavor"].default
    if n_hvg != dflt:
        return "caller"
    return ("the tutorial's per-section seurat_v3 top-5000 (Tutorial_DLPFC.md:70)"
            if hvg_flavor == dflt_flavor else
            "the tutorial's per-section top-5000, ranked by a caller-chosen "
            "flavor")


def _knn_rule(k_mnn) -> str:
    dflt = inspect.signature(staligner).parameters["k_mnn"].default
    return ("the tutorial's knn_neigh=50 (Tutorial_DLPFC.md:117)"
            if k_mnn == dflt else "caller")


def _rebuild_rule(rebuild_every) -> str:
    dflt = inspect.signature(staligner).parameters["rebuild_every"].default
    return ("the tutorial's 100-epoch rebuild (train_STAligner.py:186)"
            if rebuild_every == dflt else "caller")


def _margin_rule(margin) -> str:
    dflt = inspect.signature(staligner).parameters["margin"].default
    return ("upstream's TripletMarginLoss default 1.0" if margin == dflt
            else "caller")


def _params_record(spatial_key, slice_key, n_domains, radius, graph_stats,
                   n_epochs, pretrain_epochs, n_hvg, hvg_flavor, k_mnn,
                   rebuild_every, margin, seed, cluster_engine, per_section_hvg,
                   shared_hvg, cluster_rule=None) -> dict:
    """The params half of the record, each value next to the rule behind it.

    ``radius`` separates the tutorial's fixed cutoff from a radius derived from
    each section's measured spacing, and carries this run's measured
    ``nn_p50``/median degree rather than the row's 150. ``n_hvg`` carries both
    the per-section request and the intersection the model actually saw.
    """
    p50 = {s: g["nn_p50"] for s, g in graph_stats.items()}
    degree = {s: g["median_degree"] for s, g in graph_stats.items()}
    radius_param = _record.param(
        None if radius is None else int(radius), _radius_rule(radius),
        {"nn_p50": p50, "median_degree": degree})
    return {
        "spatial_key": _record.param(
            spatial_key, _rule("spatial_key", spatial_key)),
        "slice_key": _record.param(
            slice_key, _rule("slice_key", slice_key)),
        "n_domains": _record.param(int(n_domains),
                                   _domains_rule(n_domains)),
        "radius": radius_param,
        "n_epochs": _record.param(int(n_epochs), _epochs_rule(n_epochs)),
        "pretrain_epochs": _record.param(
            int(pretrain_epochs), _pretrain_rule(pretrain_epochs)),
        "n_hvg": _record.param(
            int(n_hvg), _hvg_rule(n_hvg, hvg_flavor),
            {"per_section": per_section_hvg, "shared": int(shared_hvg)}),
        "hvg_flavor": _record.param(
            hvg_flavor, _rule("hvg_flavor", hvg_flavor)),
        "k_mnn": _record.param(int(k_mnn), _knn_rule(k_mnn)),
        "rebuild_every": _record.param(
            int(rebuild_every), _rebuild_rule(rebuild_every)),
        "margin": _record.param(float(margin), _margin_rule(margin)),
        "seed": _record.param(int(seed), _rule("seed", seed)),
        "cluster": _record.param(
            cluster_engine,
            cluster_rule or _rule("cluster", cluster_engine)),
        "model": _record.param(
            {"hidden": [HIDDEN, LATENT], "lr": LR,
             "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
             "activation": ACTIVATION},
            "the vendored Trainer's constants (upstream 7ccad57)"),
    }


@tool
def staligner(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2), and a section label per spot under "
                    "'slices' (or the key named by slice_key).")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units.")] = "spatial",
    slice_key: Annotated[str, Param(
        description="obs column (or dict key) naming the section each spot "
                    "came from. At least two sections are required; the same "
                    "label means 'same section', and a section's spots must be "
                    "contiguous only in the sense that their rows share it.")] = "slice",
    n_domains: Annotated[int, Param(
        description="Number of domains the joint embedding is cut into. The "
                    "default is the count the authors' tutorial uses. One "
                    "partition covers every section, so every section reads "
                    "the same label for the same region -- that is the claim "
                    "the per-section counts in the summary can check.",
        ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "an obs column whose levels you would accept as the answer",
            "the tutorial's count, so an ARI is comparable to a published one",
            "a stated biological prior"]})] = 7,
    radius: Annotated[int | None, Param(
        description="Radius-graph cutoff in coordinate units, applied to every "
                    "section. The default is the tutorial's 150 on Visium "
                    "pixels. None derives one per section from its measured "
                    "nearest-neighbour spacing (~2x nn_p50). A radius leaving "
                    "any section's median degree outside [2, 30] is refused "
                    "with the radius measured on the section that failed.",
        ge=1, le=1000, unit="coordinate units",
        basis={"kind": "scale", "from": "nn_p50", "factor": [1.1, 3],
               "aim": [1.5, 2.5]})] = RADIUS,
    n_epochs: Annotated[int, Param(
        description="Total training epochs: pretrain_epochs of reconstruction "
                    "plus the rest with the triplet term. The L2 driver and the "
                    "tutorial both use 1000. A pilot run cuts it near the "
                    "floor but must stay above pretrain_epochs.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_staligner.py's measured protocol: 1000 epochs = "
             "500 plain + 500 triplet, 90.0 s on four DLPFC sections"),
            ("train_STAligner.py's default n_epochs=1000 with a hard-coded "
             "range(0, 500) pretrain")]})] = 1000,
    pretrain_epochs: Annotated[int, Param(
        description="Reconstruction-only epochs before the triplet term joins. "
                    "Must be below n_epochs, or the alignment phase never runs "
                    "and the result is stagate wearing an aligner's name; that "
                    "is refused rather than silently reported as aligned.",
        ge=0, le=5000,
        basis={"kind": "claim", "evidence": [
            "train_STAligner.py:170 hard-codes 500 pretrain epochs",
            "tools/run_l2_staligner.py's third argv default is 500"]})] = PRETRAIN_EPOCHS,
    n_hvg: Annotated[int, Param(
        description="Genes ranked per section, on that section's raw counts; "
                    "the model sees only the intersection of the sections' "
                    "lists, which can be far smaller. Clamped to the gene "
                    "count. The tutorial's and the measured row's value is "
                    "5000; the product card's own default is 3000.",
        ge=500, le=20000,
        basis={"kind": "claim", "evidence": [
            ("Tutorial_DLPFC.md:70: highly_variable_genes(flavor='seurat_v3', "
             "n_top_genes=5000) per section before ad.concat"),
            ("tools/run_l2_staligner.py: 5000 per section on four DLPFC "
             "sections leaves 1,125 shared genes")]})] = N_HVG,
    hvg_flavor: Annotated[str, Param(
        description="'seurat_v3' ranks raw counts with scanpy's LOESS and "
                    "needs statools[prep], which is the tutorial's selection; "
                    "'seurat' ranks normalised variance and needs only numpy. "
                    "The two select different gene sets; the intersection is "
                    "what the model trains on.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            ("Tutorial_DLPFC.md:70 uses flavor='seurat_v3' on raw counts "
             "before normalising"),
            ("tools/run_l2_staligner.py's --prep switch shows the two sets "
             "share only 277 of 1,125 genes on the L2 data")]})] = HVG_FLAVOR,
    k_mnn: Annotated[int, Param(
        description="Neighbours per direction in the cross-section MNN "
                    "search. A section pair's anchors are the mutual pairs "
                    "among its two kNN sets; every anchor contributes one "
                    "triplet per pair. Must not exceed the smallest section's "
                    "spot count -- that is refused with the count to retry.",
        ge=1, le=200,
        basis={"kind": "claim", "evidence": [
            "Tutorial_DLPFC.md:117 passes knn_neigh=50",
            "tools/run_l2_staligner.py's second argv default is 50"]})] = K_MNN,
    rebuild_every: Annotated[int, Param(
        description="Epochs between MNN rebuilds. The triplets are rebuilt "
                    "from the model's own current latent, not from a fixed "
                    "projection; a stale set pulls the encoder back toward "
                    "structure it has already left.",
        ge=1, le=1000,
        basis={"kind": "claim", "evidence": [
            ("train_STAligner.py:186 rebuilds when epoch % 100 == 0 after the "
             "pretrain"),
            ("tools/run_l2_staligner.py measured that building the triplets "
             "once from a fixed PCA made ARI fall with more training")]})] = REBUILD_EVERY,
    margin: Annotated[float, Param(
        description="TripletMarginLoss margin. Larger values demand a wider "
                    "anchor-positive/negative gap and are more aggressive; a "
                    "triplet already beyond it sends no gradient.",
        ge=0.0, le=10.0,
        basis={"kind": "claim", "evidence": [
            ("upstream's TripletMarginLoss(margin=margin) is called with the "
             "function's default margin=1.0")]})] = MARGIN,
    seed: Annotated[int, Param(
        description="Seed for the initial weights and the MNN negative draws. "
                    "The MNN anchor order is read from a Python set, so a "
                    "same-seed run in another process can differ unless "
                    "PYTHONHASHSEED is pinned.",
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_staligner.py uses seed 42",
            ("the product card records two same-seed runs differing until "
             "PYTHONHASHSEED was pinned")]})] = 42,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns the joint latent into "
                    "domains. 'mclust_eee' is the engine the tutorials use and "
                    "the L2 row measured. The engine is part of the result: "
                    "the same latent scores 0.3241 under k-means against "
                    "0.6080 under mclust EEE, so quote the engine with any "
                    "domain number. A callable is a test hook only and must be "
                    "named with cluster_name.",
        choices=_clustering.ENGINES)] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names "
                    "a built-in engine.")] = None,
) -> Any:
    """Align two or more spatial sections into one latent, then cut joint spatial domains.

    Use when
        - Two or more sections of the same tissue should share one domain
          labelling, so "domain 3" means the same region in every section
          rather than two independent partitions.
        - The sections are the same species and modality (counts plus x/y);
          no homolog table is needed.
        - The user wants a joint embedding (``obsm['STAligner']``) as well as
          the domains, to inspect where the sections were pulled together.
    Not for
        - One section: use stagate; a single section has no cross-section
          term and this tool refuses it.
        - Sections of different species, where genes do not share names: use
          stacame, which carries a homolog map.
        - A spatial-ATAC section: use seareg.
        - Marker genes per domain: use stamarker.
        - Two sections on different coordinate scales: one radius is applied
          to every section; the density refusal names the section that does
          not fit, and stacame has a per-section cutoff instead.
    Writes
        - ``data.obs['domain']``: the joint 0-based domain id per spot, in the
          input's row order. One label covers every section.
        - ``data.obsm['STAligner']``: the (n, 30) joint latent, the embedding
          the domains were cut from.
        - ``data.uns['STAligner_summary']``: the summary the array form
          returns, including ``slices_by_domain`` -- how many spots of each
          section land in each domain, which is the per-section check the
          product card names.
        - ``data.uns['statools']``: provenance and the run record.
        The section column named by ``slice_key`` is read and left as it is;
        the array form returns the same arrays in a :class:`StalignerResult`.

    The clustering engine is part of the result. ``cluster`` names it
    (``"mclust_eee"``, the tutorials' engine, is the default) and
    ``provenance['params']['cluster']`` carries the resolved name; quote that
    name whenever you quote a domain number, because the same STAligner latent
    scores 0.3241 under k-means and 0.6080 under mclust EEE. The 0.6080 is the
    L2 driver's ARI on the four DLPFC sections against published layer labels;
    this entry does not compute an ARI because it never sees the labels.

    The defaults are the tutorial's and the L2 driver's protocol: per-section
    ``seurat_v3`` top-5000, radius 150, 1,000 epochs = 500 plain + 500 triplet,
    ``knn_neigh`` 50, rebuilt every 100 epochs. The measured facts and every
    deviation -- including the shared float32 normalisation, the self-loops the
    driver adds and upstream's ``Cal_Spatial_Net`` does not, and the PCA warm
    start used only when ``pretrain_epochs=0`` -- are in the module docstring.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> base = np.array([[10.0 * (i % 12), 10.0 * (i // 12)] for i in range(120)])
    >>> coords = np.vstack([base, base + np.array([0.0, 300.0])])
    >>> slices = np.array(["A"] * 120 + ["B"] * 120)
    >>> x = rng.poisson(2.0, size=(240, 300)).astype(np.float32)
    >>> x[:, :30] += np.repeat([0.0, 1.0], 120)[:, None] * 3.0
    >>> res = staligner({"x": x, "coords": coords, "slices": slices},
    ...                 n_domains=3, n_epochs=10, pretrain_epochs=0, n_hvg=500,
    ...                 hvg_flavor="seurat", radius=20, k_mnn=5, rebuild_every=5,
    ...                 cluster=lambda z, k: np.arange(len(z)) % int(k),
    ...                 cluster_name="test_mod")
    >>> res.embedding.shape, res.labels.shape, res.slices.shape
    ((240, 30), (240,), (240,))
    >>> res.provenance["tool"], res.provenance["seed"]
    ('staligner', 42)
    """
    t0 = time.perf_counter()

    # Refuse what cannot be trained before any device work: an unnamed engine
    # or a schedule whose alignment phase never runs.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]
    cluster_rule = ("caller-supplied callable" if callable(cluster)
                    else _rule("cluster", cluster))
    _validate_schedule(n_epochs, pretrain_epochs, rebuild_every, k_mnn)

    x, coords, slices, names, target = _read_input(
        data, spatial_key, slice_key)

    sections = _sections(slices)
    if len(sections) < 2:
        raise ToolError(
            "invalid_experiment",
            f"{len(sections)} section(s); this tool aligns at least two",
            fix=f"pass a matrix whose {slice_key!r} labels at least two "
                "sections, or use stagate for a single section",
        )
    counts = {s: int((slices == s).sum()) for s in sections}
    smallest = min(counts.values())
    if int(k_mnn) > smallest:
        raise ToolError(
            "too_few_spots",
            f"k_mnn={int(k_mnn)} exceeds the smallest section "
            f"({smallest} spots), so its neighbour search cannot run",
            fix="pass k_mnn at or below the smallest section's spot count",
            retry_with={"k_mnn": max(1, smallest)},
        )

    matrix, gene_idx, per_section_hvg = _prepare(
        x, slices, int(n_hvg), hvg_flavor)

    src, dst, graph_stats = _build_section_graphs(coords, slices, radius)

    z, training, device = _train(
        matrix, src, dst, slices, names, int(n_epochs), int(pretrain_epochs),
        int(k_mnn), int(rebuild_every), float(margin), int(seed))
    _require_finite(z, "embedding")

    labels, clustering = _clustering.cluster(
        z, int(n_domains), cluster, name=cluster_name)
    n_domains_resolved = int(clustering["n_domains"])

    per_section = {s: int(counts[s]) for s in sections}
    summary = {
        "n_spots": int(x.shape[0]),
        "n_slices": len(sections),
        "slices": per_section,
        "domains": {str(int(v)): int((labels == v).sum())
                    for v in np.unique(labels)},
        "slices_by_domain": {
            str(int(d)): {s: int(((labels == d) & (slices == s)).sum())
                          for s in sections}
            for d in np.unique(labels)},
        "clustering": clustering,
        "graph": graph_stats,
        "training": training,
        "evidence": {
            "embedding": "model-inferred (STAGATE autoencoder plus the "
                         "cross-section triplet term)",
            "domains": "model-inferred (the joint latent, partitioned at "
                       "n_domains by the named engine)",
            "mnn_triplets": "model-dependent: built from the model's own "
                            "current latent at each rebuild",
            "graph": "measured from the input coordinates",
            "slices_by_domain": "counted from the model-inferred labels",
        },
        "device": device,
    }
    radius_by_section = {s: int(g["radius"]) for s, g in graph_stats.items()}
    provenance = {
        "tool": "staligner",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "slice_key": slice_key,
            "n_domains": n_domains_resolved,
            "radius": (None if radius is None else int(radius)),
            "radius_by_section": radius_by_section,
            "n_epochs": int(n_epochs),
            "pretrain_epochs": int(pretrain_epochs),
            "n_hvg": int(gene_idx.size),
            "hvg_flavor": hvg_flavor,
            "k_mnn": int(k_mnn),
            "rebuild_every": int(rebuild_every),
            "margin": float(margin),
            "seed": int(seed),
            "cluster": cluster_engine,
        },
        "model": {"hidden": [HIDDEN, LATENT], "lr": LR,
                  "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                  "activation": ACTIVATION},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record_of(
        _params_record(spatial_key, slice_key, n_domains, radius, graph_stats,
                       n_epochs, pretrain_epochs, n_hvg, hvg_flavor, k_mnn,
                       rebuild_every, margin, seed, cluster_engine,
                       per_section_hvg, int(gene_idx.size), cluster_rule),
        x, coords, slices, z, labels, device)

    if target is None:  # the array form
        return StalignerResult(embedding=z, labels=np.asarray(labels),
                               slices=slices, summary=summary,
                               provenance=provenance)
    _write(target, z, labels, summary, provenance)
    return target


# ---------------------------------------------------------------- validation
def _validate_schedule(n_epochs, pretrain_epochs, rebuild_every, k_mnn):
    """Refuse a schedule that would train without aligning, or divide by zero.

    The codes are existing ones: this package has no dedicated
    ``invalid_parameter``, and all three failures are about an experiment that
    cannot answer the question it names, so ``invalid_experiment`` carries them.
    """
    if int(rebuild_every) < 1:
        raise ToolError(
            "invalid_experiment",
            f"rebuild_every={rebuild_every!r}; the MNN schedule divides by it",
            fix="pass rebuild_every=100, the tutorial's period",
            retry_with={"rebuild_every": REBUILD_EVERY},
        )
    if int(k_mnn) < 1:
        raise ToolError(
            "invalid_experiment",
            f"k_mnn={k_mnn!r}; a neighbour search needs at least one",
            fix="pass k_mnn=50, the tutorial's value",
            retry_with={"k_mnn": K_MNN},
        )
    if int(n_epochs) <= int(pretrain_epochs):
        raise ToolError(
            "invalid_experiment",
            f"pretrain_epochs={int(pretrain_epochs)} is not below "
            f"n_epochs={int(n_epochs)}, so the triplet phase would never run; "
            "an alignment with no alignment term is stagate, not staligner",
            fix="lower pretrain_epochs, or raise n_epochs above it",
            retry_with={"pretrain_epochs": max(0, int(n_epochs) // 2)},
        )


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, slice_key):
    """``(x, coords, slices, names, object_or_None)`` for either input form.

    Duck typing rather than an anndata import, as in stagate. The section
    column is read here, because every later step needs it: the per-section
    feature selection, the per-section graph, and the MNN pairs. The input's
    width and gene labels are validated but not returned: this entry writes no
    gene-indexed output (STAligner returns the embedding, not a denoised
    matrix), so a returned ``n_vars`` would only be dead.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _prep.dense(data.X)
        if slice_key not in data.obs:
            raise ToolError(
                "missing_labels_key",
                f"obs has no {slice_key!r} column, so the sections cannot be "
                "told apart",
                fix="pass slice_key= with the column naming each section, or "
                    "use stagate for one section",
            )
        slices = _as_labels(data.obs[slice_key])
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        obs_names = getattr(data, "obs_names", None)
        names = None if obs_names is None else np.asarray(obs_names, str)
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates, 'slices': "
                    "section labels}, or an object with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        slices = data.get("slices", data.get(slice_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        if slices is None:
            raise ToolError(
                "missing_labels_key",
                "the array form needs one section label per spot under "
                "'slices'",
                fix="pass the section labels under 'slices', or use stagate "
                    "for one section",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        gene_names = data.get("genes")
        if gene_names is not None:
            gene_names = np.asarray(gene_names, str)
        names = data.get("names")
        if names is not None:
            names = np.asarray(names, str)
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if coords.ndim == 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have shape {coords.shape}; this entry builds a 2-D "
            "radius graph and will not silently drop a third axis",
            fix="pass (n_spots, 2) so each section's graph is the plane it "
                "was measured on",
        )
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    raw_slices = np.asarray(getattr(slices, "values", slices))
    if raw_slices.ndim != 1 or raw_slices.shape[0] != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"section labels have shape {raw_slices.shape} for {x.shape[0]} "
            "spots; expected one label per spot",
            fix="pass one section label per row",
        )
    if raw_slices.dtype.kind in "fc" and not np.isfinite(raw_slices).all():
        raise ToolError(
            "invalid_data_type", "section labels contain NaN or inf",
            fix="give every spot a section name",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass sections with at least 100 spots in total (a pilot "
                "budget is n_epochs=10, not fewer spots)",
        )
    if x.shape[1] < 1:
        raise ToolError(
            "too_few_hvgs", "the expression matrix has no genes",
            fix="pass a matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if names is not None and names.size != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"spot names has {names.size} entries for {x.shape[0]} spots",
            fix="pass one spot name per row, or leave the names out",
        )
    slices = raw_slices.astype(str)
    if names is None:
        # The MNN pairing keys its dictionaries by name; row ids are unique
        # across the concatenated matrix and need no object to supply them.
        names = np.array([str(i) for i in range(x.shape[0])])
    return x, coords[:, :2], slices, [str(n) for n in names], target


def _as_labels(column):
    """One string per row, from a pandas Series or a plain array."""
    return np.asarray(getattr(column, "values", column))


def _sections(slices):
    """Section names in first-appearance order, as the concatenation has them."""
    _, first = np.unique(np.asarray(slices, str), return_index=True)
    return [str(slices[i]) for i in sorted(int(v) for v in first)]


# ---------------------------------------------------------------- prep
def _prepare(x, slices, n_hvg, flavor):
    """``(matrix, gene_index, per_section_counts)`` on the shared gene block.

    The tutorial ranks raw counts per section (``Tutorial_DLPFC.md:70``),
    concatenates on the intersection, and only then normalises. The order is
    load-bearing: ``seurat_v3`` is defined on counts, and normalising after the
    subset divides by the shared block's total, which is the matrix upstream
    trains on. Selecting once on the concatenated matrix is a different gene
    set -- 277 of 1,125 genes overlap on the L2 data -- and is not this entry.
    """
    x = np.asarray(x, np.float32)
    sections = _sections(slices)
    idx = None
    per_section = {}
    for s in sections:
        rows = slices == s
        selected = _prep.select_hvg(x[rows], int(n_hvg), flavor)
        per_section[s] = int(selected.size)
        idx = selected if idx is None else np.intersect1d(idx, selected)
    if idx is None or idx.size < 2:
        raise ToolError(
            "too_few_shared_genes",
            f"the sections' HVG lists share {0 if idx is None else idx.size} "
            f"gene(s); per section: {per_section}",
            fix="raise n_hvg so each section's list is longer, or pass a "
                "matrix whose sections share more variable genes",
        )
    matrix = np.ascontiguousarray(
        _prep.normalise(x[:, idx], TARGET_SUM), np.float32)
    return matrix, idx, per_section


# ---------------------------------------------------------------- graph
def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    used, p50 = _graph.resolve_radius(coords, radius)
    if p50 is not None and (not np.isfinite(p50) or p50 <= 0):
        raise ToolError(
            "implausible_radius",
            f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
            "because the section's spots coincide or its coordinates are "
            "degenerate",
            fix="supply coordinates in the section's own unit, or pass radius "
                "explicitly if the spots really sit on one point",
        )
    return int(used), p50


def _build_graph(coords, radius):
    """Build and validate one section's graph, or refuse with a measured radius.

    The retry value is measured on this section by building graphs at candidate
    radii, not copied from a constant. Self-loops are appended, as the L2
    driver's ``stagate._graph`` does; the degree statistics are computed before
    the loops so they describe real neighbours.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _refuse_graph(coords, radius, float(total) / n, True, total)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _refuse_graph(coords, radius, median_degree, False, total)

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


def _refuse_graph(coords, radius, median_degree, overflow, total):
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
        f"radius {radius} gives {detail} on a section; the admissible window "
        "is [2, 30]",
        fix="pass radius in retry_with: it is derived from this section's "
            f"measured nearest-neighbour spacing (nn_p50 {p50:.4g})",
        retry_with={"radius": retry},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- the Visium hex lattice -- and each following probe corrects
    with the degree just measured. Every candidate is verified by building the
    graph, because a retry that fails the same check is worse than no retry.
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
    # The scaling did not converge (a clustered or lattice section); fall back
    # to the spacing-derived radius and leave it to the caller's audit.
    return int(np.clip(round(2.0 * p50), lo, hi))


def _build_section_graphs(coords, slices, radius):
    """``(src, dst, stats)``: one radius graph per section, joined by row.

    Per section, because an edge across sections would contradict the design:
    the cross-section relation belongs to the triplet term, not to the spatial
    adjacency. The section's local indices are mapped through the rows it
    actually occupies, so a union of sections that arrive interleaved is still
    the block-diagonal graph the tutorial builds.
    """
    sections = _sections(slices)
    srcs, dsts = [], []
    stats = {}
    for s in sections:
        rows = slices == s
        where = np.flatnonzero(rows)
        used, p50 = _resolve_radius(coords[rows], radius)
        src, dst, degree, median_degree = _build_graph(coords[rows], used)
        srcs.append(where[src])
        dsts.append(where[dst])
        stats[s] = {
            "radius": int(used),
            "edges": int(src.size),
            "median_degree": float(median_degree),
            "isolated_spots": int((degree == 0).sum()),
            "nn_p50": None if p50 is None else round(float(p50), 6),
        }
    return (np.concatenate(srcs).astype(np.uint32),
            np.concatenate(dsts).astype(np.uint32), stats)


# ---------------------------------------------------------------- model
def _train(matrix, src, dst, slices, names, n_epochs, pretrain_epochs, k_mnn,
           rebuild_every, margin, seed):
    """``(latent, training_stats, device)``: upstream's two-phase loop.

    The kernel imports live here so importing the module (and its schema) never
    loads wgpu. One ``RandomState(seed)`` draws the MNN negatives; ``Epoch``
    seeds the weights from the same seed, so same-seed runs repeat together.
    """
    from statools.kernels.mnn import aligner_triplets
    from statools.kernels.stagate_epoch import Epoch
    from statools.kernels.staligner import Triplets

    n = matrix.shape[0]
    ep = Epoch(matrix, src, dst, H=HIDDEN, L=LATENT, seed=int(seed), lr=LR,
               wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, activation=ACTIVATION)
    # The triplet draws are the caller's stream, as upstream's np.random seed.
    rng = np.random.RandomState(int(seed))
    trip = None
    triplet_counts = []
    reconstruction = {"first": None, "last": None}
    triplet_loss = {"first": None, "last": None}
    z = None
    for epoch in range(int(n_epochs)):
        ep.forward()
        z = ep.dev.read("z", (n, LATENT), ep.b).astype(np.float32)
        if epoch < int(pretrain_epochs):
            ep.backward()
        else:
            if trip is None or (epoch - int(pretrain_epochs)) % int(rebuild_every) == 0:
                anchor, positive, negative = aligner_triplets(
                    z, names, slices, int(k_mnn), rng=rng)
                if anchor.size == 0:
                    raise ToolError(
                        "invalid_experiment",
                        "the cross-section MNN search found no mutual nearest "
                        "pairs, so the alignment term has nothing to pull "
                        "together",
                        fix="raise k_mnn, or check the sections are the same "
                            "tissue on one expression scale",
                        retry_with={"k_mnn": max(int(k_mnn) * 2, 10)},
                    )
                trip = Triplets(ep.dev, z, anchor, positive, negative,
                                margin=float(margin))
                triplet_counts.append(int(anchor.size))
            value = trip.grad(z)
            if triplet_loss["first"] is None:
                triplet_loss["first"] = round(float(value), 6)
            triplet_loss["last"] = round(float(value), 6)
            ep.backward(dz_extra="tri_dz")
        ep.update()
        if epoch == 0:
            reconstruction["first"] = round(float(ep.loss()), 6)
        if epoch == int(n_epochs) - 1:
            reconstruction["last"] = round(float(ep.loss()), 6)
    training = {
        "epochs": int(n_epochs),
        "pretrain_epochs": int(pretrain_epochs),
        "triplet_epochs": int(n_epochs) - int(pretrain_epochs),
        "rebuild_every": int(rebuild_every),
        "k_mnn": int(k_mnn),
        "margin": float(margin),
        "triplets": triplet_counts,
        "reconstruction_loss": reconstruction,
        "triplet_loss": triplet_loss,
    }
    return z, training, _device_name(ep.dev)


def _require_finite(z, what):
    """Refuse a non-finite model output with the repair, not a traceback."""
    if not np.isfinite(z).all():
        raise ToolError(
            "nonfinite_embedding",
            f"the {what} contains NaN or inf",
            fix="training diverged; re-run with fewer epochs or another seed",
            retry_with={"n_epochs": 100},
        )


def _device_name(dev) -> str:
    """The adapter's own name, recorded so a timing can be traced to a card."""
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


# ---------------------------------------------------------------- record
def _record_of(params_record, x, coords, slices, z, labels, device) -> dict:
    """The run record: evidence only, with no verdict field by construction.

    Kept as a pure function of the run's arrays so the host tier can check its
    shape without a device.
    """
    return _record.build(
        tool="staligner",
        params=params_record,
        inputs={
            "x": _record.digest(x),
            "coords": _record.digest(coords),
            "slices": _record.digest(np.asarray(slices, str)),
        },
        outputs={
            "embedding": _record.digest(np.asarray(z)),
            "labels": _record.digest(np.asarray(labels, np.int64)),
        },
        device=device,
        model_inferred=("embedding", "labels"),
        determinism={
            "class": "seed_sensitive",
            "note": "the weights and the MNN negative draws are seeded from "
                    "seed, but the MNN anchor order is read from a Python set "
                    "and follows PYTHONHASHSEED, so a same-seed run in "
                    "another process can order its triplets differently; no "
                    "run-to-run envelope beyond the L2 row's single 0.6080 has "
                    "been measured, and the same latent's 0.3241 under k-means "
                    "is a clusterer difference, not run noise",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )


# ---------------------------------------------------------------- write
def _write(adata, z, labels, summary, provenance):
    """Write the joint latent, the joint partition, the summary and the record."""
    adata.obs["domain"] = np.asarray(labels, np.int64)
    adata.obsm["STAligner"] = np.asarray(z, np.float32)
    adata.uns["STAligner_summary"] = summary
    _state.publish(adata, "staligner", provenance, obsm=("STAligner",),
                   obs=("domain",), uns=("STAligner_summary",))
