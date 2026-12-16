"""SEAREG's domain path as a public entry point: propagation, sampled BPR, domains.

The engine is ``kernels/seareg/``; this package is the host side. One stage
per module: ``_input`` (counts, peak filter, the three graphs), ``_train``
(single-slice BPR schedule), ``_multislice`` (balanced updates across
sections) and ``_readout`` (the domain and peak readouts). The design notes,
the constants and the measured comparison live in ``_notes``.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _methods, _state
from statools import _runrecord as _record
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError
from statools.seareg._contract import (
    OPTIONAL_WRITES,
    WRITES,
    SearegResult,
)
from statools.seareg._input import (
    _block_adjacency,
    _filter_peaks,
    _motif_edges,
    _read_input,
    _spatial_graph,
)
from statools.seareg._multislice import (
    _multislice_spatial,
    _slice_codes,
    _split_shards,
    _train_multislice,
)
from statools.seareg._notes import (
    CLIP,
    DECAY,
    DIM,
    DNA_ALPHA,
    DNA_DECAY,
    DNA_WEIGHT,
    KMER_CAP,
    LR,
    UPSTREAM_COMMIT,
)
from statools.seareg._readout import _readout
from statools.seareg._record_params import _params_record
from statools.seareg._train import _domain_contrast, _train

Result = SearegResult
RESULT = SearegResult

# SEAREG consumes the Link's spatial key and radius, but its propagation graph
# is symmetrically degree-normalised and carries no self loops, unlike the
# shared G + I constructor; it therefore keeps the graph in ``_input``.
METHOD = _methods.MethodSpec(
    verb="domain",
    method="seareg",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    result_roles={
        "domain": ("obs", "seareg_domain", False),
        "embedding": ("obsm", "SEAREG", False),
        "summary": ("uns", "seareg", False),
        "peaks": ("uns", "seareg_peaks", False),
        "motif": ("uns", "seareg_motif", True),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)


@tool
def seareg(
    data: Annotated[Any, Param(
        description="AnnData-like object whose X is a spot x peak count "
                    "matrix, or a dict with 'x' and 'coords'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units.")] = "spatial",
    n_domains: Annotated[int | None, Param(
        description="Number of domains to partition the section into. The "
                    "default is the count the authors' tutorial uses. None "
                    "asks the engine's BIC sweep over G in 4..12 to choose "
                    "instead -- on DLPFC that sweep does not recover the "
                    "annotation's own count, so treat it as a reading.",
        ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "an obs column whose levels you would accept as the answer",
            "the tutorial's count, so an ARI is comparable to a published one",
            "a stated biological prior"]})] = 7,
    n_epochs: Annotated[int, Param(
        description="Training epochs; each epoch is one optimizer step per "
                    "shard. A pilot run cuts it to the floor.",
        ge=10, le=2000)] = 500,
    latent_dim: Annotated[int, Param(
        description="Width of the spot/peak tables (upstream: `dim`, 64).",
        ge=8, le=256)] = DIM,
    seed: Annotated[int, Param(
        description="Seed for the tables and sampler. GPU reductions can vary "
                    "slightly between runs.")] = 1234,
    lr: Annotated[float, Param(
        description="Adam learning rate.", ge=1e-5, le=1e-1)] = LR,
    decay: Annotated[float, Param(
        description="Weighted ego L2 coefficient on the initial tables.",
        ge=0.0, le=1.0)] = DECAY,
    spatial_weight: Annotated[float, Param(
        description="Scale on the spatial propagation term (upstream's T1-T5 "
                    "values are 0.2-0.5).", ge=0.0, le=5.0,
        basis={"kind": "lookup", "by": "assay", "values": {
            "P22 ATAC": "0.5", "E13 ATAC": "0.5", "Tonsil ATAC": "0.2",
            "multislice embryo": "0.3"}})] = 0.5,
    spatial_neighbors: Annotated[int, Param(
        description="Spatial radius graph: the radius is this multiple of the "
                    "slice's smallest nearest-neighbour distance (upstream: "
                    "3-4).", ge=1, le=20,
        basis={"kind": "scale", "from": "nn_min", "factor": [2, 20],
               "aim": [3, 4]})] = 3,
    radius: Annotated[float | None, Param(
        description="Radius of the spot graph in coordinate units; None derives "
                    "it from the slice (spatial_neighbors x the smallest "
                    "nearest-neighbour distance).", ge=1e-9, le=1e9)] = None,
    slice_key: Annotated[str | None, Param(
        description="obs column naming the section each spot belongs to. Two "
                    "or more levels run SEAREG's multislice model (one sampler "
                    "per section, balanced updates, adaptive depth gate); "
                    "None runs the single-section model.")] = None,
    updates_per_epoch: Annotated[int, Param(
        description="Multislice only: balanced updates per epoch, each visiting "
                    "every section once (upstream T6: 20).", ge=1, le=200)] = 20,
    gate_permutations: Annotated[int, Param(
        description="Multislice only: permutations behind the gate's degree "
                    "null (upstream T6: 1000).", ge=10, le=5000)] = 1000,
    slice_shards: Annotated[list[int] | None, Param(
        description="Multislice only: one shard count per section, in the order "
                    "the slice levels first appear (upstream T6: "
                    "[10, 10, 20, 20]). None divides `shards` evenly.")] = None,
    shards: Annotated[int, Param(
        description="One optimizer step per shard. The tutorials use 10 (E13) "
                    "and 50 (P22); more shards means smaller steps.", ge=1, le=200)] = 10,
    negative_refresh: Annotated[int | None, Param(
        description="Epochs between negative draws. None uses 10 for a single "
                    "section and 5 for multislice. Set 5 for the upstream "
                    "single-section preset at up to 2,500 spots. Zero redraws "
                    "only on resharding (every 100 epochs).", ge=0)] = None,
    pn_r: Annotated[int, Param(
        description="Triplets per sampled (spot, positive peak) group.", ge=1, le=50)] = 10,
    motifs: Annotated[Any | None, Param(
        description="Optional binary peak x motif matrix, rows in the input's "
                    "own peak order (dense or sparse). Supplies the DNA term; "
                    "None runs without it and says so.")] = None,
    motif_names: Annotated[list[str] | None, Param(
        description="Optional motif ids, one per column of `motifs`; recorded "
                    "in the summary, never used for arithmetic.")] = None,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns the embedding into domains. "
                    "'mclust_eee' is the engine the tutorials use; it is the "
                    "default. The engine is part of the result: quote it with "
                    "every domain number, because another engine partitions "
                    "the same embedding differently. A callable is accepted "
                    "for tests and doctests only and must be named with "
                    "cluster_name.",
        choices=_clustering.ENGINES)] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names "
                    "a built-in engine; the name travels in the provenance "
                    "next to the domains it produced.")] = None,
) -> Any:
    """Identify spatial domains on a spatial-ATAC section with SEAREG's LightGCN.

    Use when
        - The input is a spot x peak count matrix with coordinates (spatial
          ATAC-seq or CUT&Tag) and the user wants a partition of the section.
        - The user wants the two-layer spot/peak embedding SEAREG propagates,
          which later questions about a region's open peaks can be read against:
          the propagated peak table and each peak's contrast to every domain
          are written on every run.
        - The user supplies a peak x motif annotation and wants the motif term
          included in training, and each motif's contrast to the domains.
    Not for
        - A measured binding or activity score: the propagated motif table and
          its per-domain cosine contrast are model readouts, not a measurement.
        - Differential accessibility between two regions: that is a comparison
          on the measured counts, not a model fit; use the region comparison.
        - Imputed accessibility at unobserved peaks: no imputation is produced.
        - A per-section independent model: pass slice_key and every section
          shares one training run through the adaptive depth gate.
    Writes
        - ``data.obs['seareg_domain']``: 0-based domain id per spot.
        - ``data.obsm['SEAREG']``: the (n, latent_dim) propagated spot embedding.
        - ``data.uns['seareg']``: the run's own numbers -- the peak filter,
          the graph statistics, the BPR history and the domain sizes.
        - ``data.uns['seareg_peaks']``: the propagated peak table (one row per
          kept peak) and each peak's cosine contrast to every domain
          (``domain``/``mean_in``/``mean_out``/``delta``). Ranking a domain's
          peaks on ``delta`` is the distal / regulatory readout's first step;
          :mod:`statools.seareg_regulatory` does the selection and the
          interval gate over the annotation's own flags.
        - ``data.uns['seareg_motif']`` (only when motifs are supplied): the
          propagated motif table ``kout``, the trained motif table, and the
          per-domain cosine contrast (``domain``/``mean_in``/``mean_out``/
          ``delta``), each motif a row.
        - ``data.uns['statools']``: provenance.
        The array form returns the same in a :class:`Result` (the peak block
        as ``Result.peak_activity``; the motif block as
        ``Result.motif_activity``).

    The clustering engine is part of the result. ``cluster`` names it
    (``"mclust_eee"``, the tutorials' engine, is the default) and
    ``provenance['params']['cluster']`` carries the resolved name; quote that
    name whenever you quote a domain count or an ARI, because another engine
    partitions the same embedding differently. A callable is a test hook and
    must be named with ``cluster_name``.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> gx, gy = np.meshgrid(np.arange(18) * 20.0, np.arange(10) * 20.0)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)  # 180 spots, 20 apart
    >>> blob = np.where(coords[:, 0] < 120, 0, np.where(coords[:, 1] < 100, 1, 2))
    >>> x = (rng.random((180, 400)) < 0.1).astype(np.float32)
    >>> x[:, :60] += (blob[:, None] == 0) * 3.0
    >>> x[:, 60:120] += (blob[:, None] == 1) * 3.0
    >>> res = seareg({"x": x, "coords": coords}, n_domains=3, n_epochs=10,
    ...               shards=4, cluster=lambda z, k: blob,
    ...               cluster_name="test_blob")
    >>> res.embedding.shape[0], res.labels.shape
    (180, (180,))
    >>> res.provenance["tool"], res.provenance["seed"]
    ('seareg', 1234)
    """
    t0 = time.perf_counter()

    # Refuse an unknown engine or an unnamed callable before the training
    # budget is spent on producing an embedding nothing will partition.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]

    if negative_refresh is None:
        refresh = 10 if slice_key is None else 5
    elif (isinstance(negative_refresh, (int, np.integer))
          and not isinstance(negative_refresh, bool) and negative_refresh >= 0):
        refresh = int(negative_refresh)
    else:
        raise ToolError("invalid_parameter", "negative_refresh must be a nonnegative integer",
                        fix="pass None for the mode default or 0 for reshard-only draws")

    counts, coords, names, target, n_spot, n_vars = _read_input(data, spatial_key)
    x, keep = _filter_peaks(counts, names, n_spot, n_vars)
    n_spot, n_peak = x["n_spot"], x["n_peak"]
    codes = slice_names = None
    if slice_key is not None:
        obs = getattr(target, "obs", None) if target is not None else None
        if obs is not None and slice_key in obs:
            values = obs[slice_key]
        elif isinstance(data, dict) and slice_key in data:
            values = data[slice_key]
        else:
            raise ToolError(
                "missing_slice_key",
                f"slice_key={slice_key!r} is neither an obs column nor a key "
                "of the array input",
                fix="pass an AnnData-like object with that obs column, a dict "
                    "with that key, or drop slice_key for the single-section "
                    "model")
        codes, slice_names = _slice_codes(values, slice_key)
        if motifs is not None:
            raise ToolError(
                "unsupported_input",
                "the multislice model does not use a motif table (upstream T6 "
                "has none); drop motifs or drop slice_key",
                fix="run the single-section model for the motif term")
    if n_peak < 10:
        raise ToolError(
            "no_open_peaks",
            f"{n_peak} peaks survived the frequency filter; the model needs a "
            "peak axis to propagate over",
            fix="check that X is a spot x peak matrix and that the peaks have "
                "genomic interval names (chr:start-end)",
        )

    motif = _motif_edges(motifs, n_vars, keep)
    if motif is None:
        dna = motif_deg = peak_motif_degree = None
    else:
        dna = _block_adjacency(motif["rows"], motif["cols"], n_peak,
                               motif["n_motif"])
        # Two different degrees, and they are not interchangeable: `rd` scales
        # the DNA term by how many motifs a *peak* carries (graph.py's
        # dna_peak), while `kmer_reg` weights each *motif* by how many peaks
        # carry it.
        peak_motif_degree = np.bincount(
            motif["rows"], minlength=n_peak).astype(np.float32)
        motif_deg = np.bincount(
            motif["cols"], minlength=motif["n_motif"]).astype(np.float32)

    adj = _block_adjacency(x["rows"], x["cols"], n_spot, n_peak)
    if codes is not None:
        spatial_triple, spatial_degree, slice_report = \
            _multislice_spatial(coords, codes, len(slice_names),
                                spatial_neighbors, radius)
        src_s, dst_s, att_s = spatial_triple
        r_by_slice = {}
        scale = np.zeros(n_spot, np.float32)
        for code, name in enumerate(slice_names):
            idx = np.flatnonzero(codes == code)
            r = float(np.mean(np.sqrt(
                np.maximum(spatial_degree[idx], 1e-8) /
                np.maximum(x["spot_degree"][idx], 1e-8))))
            r_by_slice[name] = r
            scale[idx] = r * float(spatial_weight)
        graph_stats = {"multislice": True, "slices": slice_report,
                       "r_by_slice": r_by_slice}
        rs = float(spatial_weight)
    else:
        spatial, spatial_degree, graph_stats = _spatial_graph(
            coords, spatial_neighbors, radius)
        rs = float(np.mean(np.sqrt(
            np.maximum(spatial_degree, 1e-8) /
            np.maximum(x["spot_degree"], 1e-8)))) * float(spatial_weight)
    rd = 0.0 if motif is None else float(np.mean(np.sqrt(
        np.maximum(peak_motif_degree, 1e-8) /
        np.maximum(x["peak_degree"], 1e-8)))) * DNA_WEIGHT

    # The COO order is an artefact of the container (AnnData, scipy and a dict
    # can list the same edges in different orders), so the digest is taken over
    # the sorted pairs: the same matrix must hash the same however it arrived.
    # ``_train`` builds its CSR from the same order, so it is sorted once here
    # and handed over rather than twice.
    edge_order = np.lexsort((x["cols"], x["rows"]))
    if codes is not None:
        if slice_shards is None:
            shards_by_slice = _split_shards(int(shards), len(slice_names))
        else:
            if len(slice_shards) != len(slice_names):
                raise ToolError(
                    "invalid_data_type",
                    f"slice_shards has {len(slice_shards)} entries for "
                    f"{len(slice_names)} sections",
                    fix="pass one shard count per section, in slice order")
            shards_by_slice = {i: int(v) for i, v in enumerate(slice_shards)}
        z, peak_table, training = _train_multislice(
            x, adj, coords, codes, slice_names, (src_s, dst_s, att_s), scale,
            n_epochs=int(n_epochs), latent_dim=int(latent_dim), seed=int(seed), lr=float(lr),
            decay=float(decay), shards_by_slice=shards_by_slice,
            pn_r=int(pn_r), updates_per_epoch=int(updates_per_epoch),
            gate_permutations=int(gate_permutations), negative_refresh=refresh,
        )
        motif_embedding = None
    else:
        z, motif_embedding, peak_table, training = _train(
            x, adj, spatial, dna, motif_deg, rs, rd,
            n_epochs=int(n_epochs), latent_dim=int(latent_dim), seed=int(seed), lr=float(lr),
            decay=float(decay), shards=int(shards), pn_r=int(pn_r),
            order=edge_order, negative_refresh=refresh,
        )

    labels, clustering = _clustering.cluster(
        _readout(z), n_domains, cluster, name=cluster_name)
    motif_activity = (None if motif_embedding is None else
                      _domain_contrast(z, motif_embedding["propagated"], labels))
    peak_contrast = _domain_contrast(z, peak_table, labels)
    # Asked for or chosen: the record's params carry that distinction, so the
    # provenance has to make it here, before the record is built.
    n_domains_requested = n_domains
    n_domains = int(clustering["n_domains"])
    if n_domains_requested is None:
        domains_origin = {
            "n_domains_rule": clustering.get("n_domains_rule"),
            "n_domains_bic": clustering.get("bic"),
            "n_domains_resolved": clustering.get("resolved"),
        }
    else:
        domains_origin = {}

    # One ruled table: the record's params are these values with the rules
    # beside them, and ``provenance['params']`` is the same table projected
    # back to its values. A second, hand-written table is how a value and its
    # rule drift apart.
    params = _params_record(
        spatial_key, n_domains, n_domains_requested, n_epochs, latent_dim, lr,
        decay, spatial_weight, spatial_neighbors, radius, shards, pn_r, seed,
        motif, cluster, cluster_engine, domains_origin, graph_stats, codes,
        slice_key, updates_per_epoch, gate_permutations, refresh, negative_refresh)
    sizes = {str(int(v)): int((labels == v).sum()) for v in np.unique(labels)}
    summary = {
        "n_spot": int(n_spot),
        "n_peak": int(n_peak),
        "peaks_filtered": int(n_vars - n_peak),
        "positives": int(x["rows"].size),
        "domains": {"n": len(sizes), "sizes": sizes},
        "clustering": clustering,
        "graph": graph_stats,
        "spatial": {"weight": float(spatial_weight), "rs": rs},
        "motifs": (None if motif is None else {
            "n": int(motif["n_motif"]),
            "edges": int(motif["rows"].size),
            "rd": rd,
            "activity": ("propagated kout = (D[p0;k0])_motif + "
                         "(D[p1;k1])_motif, per-domain contrast against the "
                         "spot embedding"),
            # the ids ride with the table they name; they are labels, never
            # arithmetic
            "names": None if motif_names is None else [str(v) for v in
                                                       motif_names],
        }),
        "peak_activity": {
            "table": "propagated peak table (D[p0;p1])_peak, one row per kept "
                     "peak",
            "contrast": "cosine contrast of each peak to each domain against "
                        "the spot embedding; a model readout, not a "
                        "differential-accessibility test",
        },
        "training": training,
        "evidence": {
            "domains": "model-inferred (SEAREG latent, partitioned at n_domains)",
            "embedding": "model-inferred",
            "peaks": "measured counts; no imputation",
            "peak_activity": ("model-inferred: the propagated peak table and "
                              "its cosine contrast to each domain; a ranking "
                              "of peaks per domain, not a measured binding"),
            "motif_activity": ("model-inferred: the propagated motif table and "
                               "its cosine contrast to each domain; neither is "
                               "a measured binding"),

        },
        "device": training["device"],
    }
    provenance = {
        "tool": "seareg",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "model": {"latent_dim": int(latent_dim), "lr": float(lr), "decay": float(decay),
                  "dna_decay": DNA_DECAY, "dna_alpha": DNA_ALPHA,
                  "grad_clip": CLIP, "kmer_cap": KMER_CAP},
        "device": training["device"],
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    edges = np.stack([x["rows"][edge_order], x["cols"][edge_order]], axis=1)
    provenance["record"] = _record.build(
        tool="seareg",
        params=params,
        inputs={"counts": _record.digest(edges),
                "coords": _record.digest(coords)},
        outputs={"embedding": _record.digest(z),
                 "labels": _record.digest(np.asarray(labels, np.int64))},
        device=training["device"],
        model_inferred=("embedding", "labels"),
        determinism={
            "class": "seed_sensitive",
            "note": "a refit moves the domain partition: two runs of the same "
                    "data on this machine scored a domain ARI of 0.55-0.60 "
                    "against each other, so compare within that envelope",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    activity = (None if motif_activity is None else {
        "embedding": motif_embedding["propagated"],
        "ego": motif_embedding["ego"],
        **{k: motif_activity[k] for k in ("domain", "mean_in", "mean_out",
                                          "delta")},
    })
    peaks_activity = {"embedding": peak_table, **peak_contrast}
    if target is None:
        return Result(embedding=z, labels=labels, summary=summary,
                      provenance=provenance, motif_activity=activity,
                      peak_activity=peaks_activity)
    target.obsm["SEAREG"] = z
    target.obs["seareg_domain"] = labels
    # The run's own numbers (peak filter, graph, BPR, sizes) travel with the
    # object so the product's runner can record them without re-deriving them
    # from the labels; `uns['statools']` stays the provenance shape every tool
    # writes.
    target.uns["seareg"] = summary
    if activity is not None:
        target.uns["seareg_motif"] = activity
    target.uns["seareg_peaks"] = peaks_activity
    return _state.publish(target, "seareg", provenance, writes=WRITES,
                          optional=OPTIONAL_WRITES)


