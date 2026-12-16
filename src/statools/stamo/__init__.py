"""STAMO's entry point: two modalities, one spatial domain partition.

One stage per module: input and preprocessing (``_input``), the guidance graph
(``_guidance``), the spatial graph (``_graph``), the trainer (``_train``), the
write-back (``_write``); the constants and the measured comparison live in
``_notes``. This file keeps the contract: the typed entry point, its ``Result``
and the ``WRITES`` table.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _methods
from statools import _runrecord as _record
from statools._device import device_name
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.stamo._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StamoResult,
)
from statools.stamo._graph import _adjacency, _build_graph, _graph_summary, _radius_value
from statools.stamo._guidance import _build_guidance
from statools.stamo._input import _check_scalars, _prepare, _read_input
from statools.stamo._notes import (
    DISC_HIDDEN,
    DROPOUT,
    HIDDEN,
    LAM_ALIGN,
    LAM_COS,
    LAM_DATA,
    LAM_GATE,
    LAM_GRAPH,
    LAM_KL,
    LR,
    NEG_SAMPLES,
    RMS_ALPHA,
    RMS_EPS,
    UPSTREAM_COMMIT,
)
from statools.stamo._record_params import _evidence_labels, _model_inferred, _params_record
from statools.stamo._train import (
    _assembled,
    _between_modalities,
    _encode,
    _loss_span,
    _train,
)
from statools.stamo._write import _write

RESULT = StamoResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="stamo",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    optional_links={"modality": {"guidance": "params.guidance"}},
    result_roles={
        "domain": ("obs", "STAMO_domain", False),
        "embedding": ("obsm", "STAMO", False),
        "own_domain": ("obs", "STAMO_domain_own", True),
        "summary": ("uns", "STAMO_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = ["OPTIONAL_WRITES", "RESULT", "WRITES", "StamoResult", "stamo"]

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
            ("kernels/stamo/'s module docstring: HVG selection, LSI/PCA and "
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
             "batch_size=128"),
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
    batch_size: Annotated[int, Param(
        description="Spots per minibatch (upstream: `data_batch_size`); the "
                    "one-fetch cost is this many "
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
    side against upstream's own classes (``check_stamo_loop``). The defaults are the L2 driver's protocol, with the
    deviations and their consequences in the module docstring; the one
    default that is only the product card's choice is ``n_domains=7``, because
    the tutorial's leiden@1.3 names no count. The spatial graph is the shared
    symmetric radius graph. Spatial negatives exclude self and both directions
    of each edge because the inner-product decoder is symmetric. Complete
    subgraphs contribute only the positive term. Modalities pair by row order.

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
    >>> res = stamo(data, n_domains=3, n_epochs=2, batch_size=60,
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
                    else _record.rule_for(stamo, "cluster", cluster))
    _check_scalars(n_domains, latent_dim, batch_size, n_epochs,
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
                             int(batch_size), int(seed))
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
    latents = _encode(tr, mods, int(seed), int(n_epochs))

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
            "batch_size": int(batch_size),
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
        "device": device_name(tr.dev),
    }
    provenance = {
        "tool": "stamo",
        "version": __version__,
        "seed": int(seed),
        "model": {"hidden": HIDDEN, "disc_hidden": DISC_HIDDEN,
                  "dropout": DROPOUT, "lr": LR, "rms_alpha": RMS_ALPHA,
                  "rms_eps": RMS_EPS, "lam_data": LAM_DATA, "lam_kl": LAM_KL,
                  "lam_graph": LAM_GRAPH, "lam_align": LAM_ALIGN,
                  "lam_cos": LAM_COS, "lam_gate": LAM_GATE,
                  "neg_samples": NEG_SAMPLES},
        "guidance": guidance_info,
        "graph": {m["name"]: _graph_summary(m["graph"]) for m in mods},
        "training": summary["training"],
        "device": device_name(tr.dev),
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
    # One ruled table: the record's params are these values with the rules
    # beside them, and ``provenance['params']`` is the same table projected
    # back to its values.
    params = _params_record(
        mods, attrs, n_domains, cluster_engine, cluster_rule,
        guidance_info, {m["name"]: m["graph"] for m in mods}, n_epochs,
        align_burnin, latent_dim, batch_size,
        skip_unimodal_clustering, seed, hyper, first, last)
    provenance["params"] = _record.flat(params)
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
        params=params,
        inputs=record_inputs,
        outputs=record_outputs,
        device=device_name(tr.dev),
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


