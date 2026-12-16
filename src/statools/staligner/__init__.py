"""STAligner's entry point: one stagate autoencoder, plus a cross-section triplet term.

One stage per module: the input contract (``_input``), the per-section features
and graphs (``_features``), the two-phase trainer (``_train``), the run record
(``_readout``), the ruled parameter table (``_record_params``) and the
write-back (``_write``). The design notes, the constants and the measured
comparison live in ``_notes``; this file keeps the contract: the typed entry
point, its ``Result`` and the ``WRITES`` table.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _methods
from statools import _runrecord as _record
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.staligner import _notes as _notes
from statools.staligner._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StalignerResult,
)
from statools.staligner._features import (
    _build_graph,
    _build_section_graphs,
    _prepare,
)
from statools.staligner._input import (
    _read_input,
    _resolve_radius,
    _sections,
    _validate_schedule,
)
from statools.staligner._notes import (
    ACTIVATION,
    GRAD_CLIP,
    HIDDEN,
    HVG_FLAVOR,
    K_MNN,
    LATENT,
    LR,
    MARGIN,
    N_HVG,
    PRETRAIN_EPOCHS,
    RADIUS,
    REBUILD_EVERY,
    UPSTREAM_COMMIT,
    WEIGHT_DECAY,
)
from statools.staligner._readout import _record_of
from statools.staligner._record_params import _params_record
from statools.staligner._train import _train
from statools.staligner._write import _write

# The design notes lead the package docstring, exactly as they led this file's
# before the split: ``statools.staligner.__doc__`` still states the measured
# facts, and it states them from their one copy in ``_notes``, not a second.
__doc__ = (_notes.__doc__ or "").strip() + "\n\n" + (__doc__ or "").strip()

RESULT = StalignerResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="staligner",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    result_roles={
        "domain": ("obs", "domain", False),
        "embedding": ("obsm", "STAligner", False),
        "summary": ("uns", "STAligner_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "MARGIN",
    "N_HVG",
    "OPTIONAL_WRITES",
    "PRETRAIN_EPOCHS",
    "RADIUS",
    "REBUILD_EVERY",
    "RESULT",
    "WRITES",
    "StalignerResult",
    "_build_graph",
    "_build_section_graphs",
    "_params_record",
    "_prepare",
    "_read_input",
    "_record_of",
    "_resolve_radius",
    "_sections",
    "_validate_schedule",
    "staligner",
]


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
        The section column named by ``slice_key`` is read and left as it is;
        the array form returns the same arrays in a :class:`StalignerResult`.
        Provenance and the run record are published in ``data.uns['statools']``.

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
                    else _record.rule_for(staligner, "cluster", cluster))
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
    require_finite(z, "embedding", retry_with={"n_epochs": 100})

    labels, clustering = _clustering.cluster(
        z, int(n_domains), cluster, name=cluster_name)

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
    record_params = _params_record(
        spatial_key, slice_key, n_domains, radius, graph_stats,
        n_epochs, pretrain_epochs, n_hvg, hvg_flavor, k_mnn,
        rebuild_every, margin, seed, cluster_engine,
        per_section_hvg, int(gene_idx.size), cluster_rule)
    provenance = {
        "tool": "staligner",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(record_params),
        "model": {"hidden": [HIDDEN, LATENT], "lr": LR,
                  "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                  "activation": ACTIVATION},
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record_of(
        record_params, x, coords, slices, z, labels, device)

    if target is None:  # the array form
        return StalignerResult(embedding=z, labels=np.asarray(labels),
                               slices=slices, summary=summary,
                               provenance=provenance)
    _write(target, z, labels, summary, provenance)
    return target
