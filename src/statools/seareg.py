"""SEAREG's domain path as a public entry point: propagation, sampled BPR, domains.

The engine is ``kernels/seareg.py`` (two-layer LightGCN over the spot/peak block
adjacency, grouped sampled BPR, Adam, optional spatial and motif terms). This
module is the host side the tutorials' drivers did by hand for one fixed case:

* read a spot x peak count matrix and its coordinates;
* filter peaks the way the upstream preprocessing does (genomic intervals whose
  binary cell frequency stays inside ``[max(1, n*r), n*(1-r)]``);
* build the three graphs -- the block adjacency, the radius graph on the
  coordinates, and (when motifs are supplied) the peak/motif block;
* run the same schedule the tutorials use (one optimizer step per shard,
  negatives refreshed on a schedule, resharding every 100 epochs);
* cluster the propagated spot embedding into domains;
* when motifs are supplied, propagate them through the peak/motif block the
  way upstream does -- ``kout = k1 + k2`` -- and report each motif's cosine
  contrast to every domain (``analysis.py``'s motif branch);
* always, report the propagated peak table and each peak's cosine contrast to
  every domain -- the table the downstream regulatory analysis ranks peaks on
  (``seareg_regulatory`` does the selection and the interval gate).

``r_dna`` weights the peak half of each ``D`` application only; the motif
half of the propagation and the motif table's gradient are unweighted, as in
``model.py``'s ``p1 = p1 + r_dna * p1d`` / ``k1 = split(...)[1]`` pair. Domains
and embeddings are model-inferred; the peak counts this tool reads are
measured; nothing is imputed, and the motif contrast is a model readout, not a
measured binding.

Two input forms, one result, same as every other public tool: an AnnData-like
object is written in place and returned, a dict of arrays returns a Result.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _graph, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools import seareg_regulatory as _regulatory
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The upstream commit the product's card names. The port's L2 drivers record the
# same number. Since 2026-12-02 this is SEAREG's first public release (1.0.0,
# xmyjy/SEAREG): the private zhanglabtools mirror the port was transcribed from
# has been removed. The constants below were re-checked against 1.0.0's
# ``config.py``/``defaults.py``; the six tutorial inputs match its
# ``data/manifest.json`` byte for byte.
UPSTREAM_COMMIT = "ebb3a689f601fb31987421994bea6de6c53358a3"

# Upstream's model and optimiser settings (seareg/train.py, model.py): 64-d
# tables, Adam at 1e-3, ego L2 1e-3, motif-decay 1e-5 with alpha 0.5, global
# gradient clip 0.5 and the motif-row cap at 2x the floor.
DIM = 64
LR = 1e-3
DECAY = 1e-3
DNA_DECAY = 1e-5
DNA_ALPHA = 0.5
CLIP = 0.5
KMER_CAP = 2.0
# `graph.py`'s weight on the motif term.
DNA_WEIGHT = 0.1

# The authors' peak filter (`preprocessing.py`): these are the two ratios, not
# a tunable knob. A peak seen in too few spots cannot be a positive, and one
# seen in nearly every spot cannot tell any two regions apart.
PEAK_RATIO_SMALL = 0.01
PEAK_RATIO_LARGE = 0.005
SMALL_SLICE = 2500


@dataclass
class Result:
    """What the array form returns: the latent, the partition, and the record."""

    embedding: np.ndarray
    labels: np.ndarray
    summary: dict
    provenance: dict
    # only when the input carried motifs: the propagated motif table, its ego
    # table, and the per-domain cosine contrast (upstream's analysis.py)
    motif_activity: Any = None
    # the propagated peak table and its per-domain cosine contrast -- the table
    # the downstream regulatory analysis ranks peaks on
    peak_activity: Any = None


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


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
        description="Seed for the tables and the sampler; same-seed runs repeat "
                    "bit for bit on this device path.")] = 1234,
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
            gate_permutations=int(gate_permutations),
        )
        motif_embedding = None
    else:
        z, motif_embedding, peak_table, training = _train(
            x, adj, spatial, dna, motif_deg, rs, rd,
            n_epochs=int(n_epochs), latent_dim=int(latent_dim), seed=int(seed), lr=float(lr),
            decay=float(decay), shards=int(shards), pn_r=int(pn_r),
            order=edge_order,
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
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "n_domains": int(n_domains),
            **domains_origin,
            "n_epochs": int(n_epochs),
            "latent_dim": int(latent_dim),
            "lr": float(lr),
            "decay": float(decay),
            "spatial_weight": float(spatial_weight),
            "spatial_neighbors": int(spatial_neighbors),
            "radius": graph_stats.get("radius"),
            "shards": int(shards),
            "pn_r": int(pn_r),
            "seed": int(seed),
            "motifs": motif is not None,
            "cluster": cluster_engine,
            **({"slice_key": slice_key,
                "updates_per_epoch": int(updates_per_epoch),
                "gate_permutations": int(gate_permutations)}
               if codes is not None else {}),
        },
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
        params=provenance["params"],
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
    active = ["seareg", "seareg_peaks"] + (
        [] if activity is None else ["seareg_motif"])
    return _state.publish(target, "seareg", provenance, obsm=("SEAREG",),
                          obs=("seareg_domain",), uns=active)


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(counts, coords, peak_names, object_or_None, n_vars)``.

    ``counts`` is ``(rows, cols, data)`` in COO form without going through
    scipy: an AnnData's X is duck-typed for ``tocoo``, a dense array is scanned
    once. The peak axis is the model's second axis, so its names matter.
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
        matrix = data.X
        n_vars = int(getattr(data, "n_vars", 0))
        names = None
        var = getattr(data, "var_names", None)
        if var is not None:
            try:
                names = [str(v) for v in var]
            except TypeError:
                names = None
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        matrix = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if matrix is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (spots x peaks counts)",
                fix="pass the peak count matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        names = data.get("peaks")
        names = None if names is None else [str(v) for v in names]
        n_vars = 0
        target = None

    rows, cols, data_vals = _coo(matrix)
    shape = getattr(matrix, "shape", None)
    n_spot = int(shape[0]) if shape is not None else int(rows.max()) + 1
    n_vars = n_vars or (int(shape[1]) if shape is not None else int(cols.max()) + 1)
    if rows.size and int(rows.max()) >= n_spot:
        raise ToolError(
            "invalid_data_type",
            f"a non-zero entry names spot {int(rows.max())}, but the matrix has "
            f"{n_spot} rows",
            fix="the matrix's shape and its non-zero rows disagree",
        )
    coords = np.asarray(coords, np.float64)

    if rows.size == 0:
        raise ToolError(
            "no_open_peaks", "the count matrix has no non-zero entries",
            fix="pass a spot x peak count matrix with at least one open peak",
        )
    coords, _ = _prep.spatial_coords(coords, n_spot, "seareg")
    if n_spot < 100:
        raise ToolError(
            "too_few_spots",
            f"{n_spot} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots",
        )
    if not np.isfinite(data_vals).all():
        raise ToolError(
            "invalid_data_type", "the count matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if data_vals.min() < 0:
        raise ToolError(
            "invalid_data_type", "the count matrix has negative values",
            fix="pass raw non-negative counts",
        )
    return (rows.astype(np.int64), cols.astype(np.int64), data_vals), \
        coords, names, target, n_spot, n_vars


def _coo(matrix):
    """``(row, col, data)`` of a sparse or dense matrix, without importing scipy.

    Duplicates are summed and self-cancelling entries dropped, so the peak
    frequency and the spot degree both count a peak once per spot.
    """
    if hasattr(matrix, "tocoo"):
        coo = matrix.tocoo()
        rows = np.asarray(coo.row, np.int64)
        cols = np.asarray(coo.col, np.int64)
        vals = np.asarray(coo.data, np.float64)
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"the count matrix has shape {dense.shape}; expected 2-D",
                fix="pass a spots x peaks matrix",
            )
        rows, cols = np.nonzero(dense)
        vals = np.asarray(dense[rows, cols], np.float64)
    if rows.size:
        keys = rows * (int(cols.max()) + 1) + cols
        order = np.argsort(keys, kind="stable")
        keys, rows, cols, vals = keys[order], rows[order], cols[order], vals[order]
        first = np.r_[True, keys[1:] != keys[:-1]]
        if not first.all():
            summed = np.add.reduceat(vals, np.flatnonzero(first))
            keep = np.flatnonzero(first)
            rows, cols, vals = rows[keep], cols[keep], summed
    keep = vals > 0
    return rows[keep], cols[keep], vals[keep]


def _filter_peaks(counts, names, n_spot, n_vars):
    """The upstream peak filter, and the arrays the sampler reads.

    A peak is kept when its binary cell frequency lies inside the upstream
    window and -- when names are present -- it is a genomic interval. The
    window depends on the section's size, not on a default: 1% at 2,500 spots
    or fewer, 0.5% above.
    """
    rows, cols, _ = counts
    freq = np.bincount(cols, minlength=n_vars)
    ratio = PEAK_RATIO_SMALL if n_spot <= SMALL_SLICE else PEAK_RATIO_LARGE
    low = max(1, int(n_spot * ratio))
    high = int(n_spot * (1 - ratio))
    keep = (freq >= low) & (freq <= high)
    window = {"low": int(low), "high": int(high), "ratio": float(ratio)}

    if names is not None:
        if len(names) != n_vars:
            raise ToolError(
                "invalid_peak_names",
                f"{len(names)} peak names for {n_vars} columns",
                fix="one genomic interval per column, e.g. chr1:100-200",
            )
        genomic = np.array([_interval(v) is not None for v in names], bool)
        if not genomic.any():
            raise ToolError(
                "invalid_peak_names",
                "no column is named as a genomic interval "
                f"(first: {names[:3]!r})",
                fix="name the peaks chr:start-end (or chr-start-end); a gene "
                    "matrix is not the input this tool models",
            )
        keep &= genomic
        window["genomic_names"] = True
    else:
        window["genomic_names"] = False

    index = np.full(n_vars, -1, np.int64)
    index[keep] = np.arange(int(keep.sum()))
    sel = index[cols] >= 0
    rows = rows[sel]
    kept_cols = index[cols[sel]]
    n_peak = int(keep.sum())
    spot_degree = np.bincount(rows, minlength=n_spot).astype(np.float32)
    peak_degree = np.bincount(kept_cols, minlength=n_peak).astype(np.float32)
    return {
        "rows": rows.astype(np.int64),
        "cols": kept_cols.astype(np.int64),
        "n_spot": n_spot,
        "n_peak": n_peak,
        "kept": keep,
        "spot_degree": spot_degree,
        "peak_degree": peak_degree,
        "window": window,
    }, keep


_INTERVAL = re.compile(r"(chr.+?)[:_-](\d+)[_-](\d+)")


def _interval(name):
    """``chr:start-end`` / ``chr-start-end`` / ``chr_start_end``; None otherwise.

    The three spellings are the same interval. Upstream's data bundle writes
    peaks with underscores in ``motifs.h5`` and dashes in ``counts.h5ad``, so a
    regex that accepts one and refuses the other would fail the join for a
    reason that has nothing to do with the biology.
    """
    match = _INTERVAL.fullmatch(str(name))
    if match is None:
        return None
    chrom, start, stop = match.groups()
    return (chrom, int(start), int(stop))


def _motif_edges(motifs, n_vars, keep):
    """Binary peak x motif edges, rows filtered onto the kept peak axis."""
    if motifs is None:
        return None
    if hasattr(motifs, "tocoo"):
        coo = motifs.tocoo()
        rows = np.asarray(coo.row, np.int64)
        cols = np.asarray(coo.col, np.int64)
        n_motif = int(coo.shape[1])
    else:
        dense = np.asarray(motifs)
        if dense.ndim != 2:
            raise ToolError(
                "motif_peak_mismatch",
                f"motifs has shape {dense.shape}; expected peaks x motifs",
                fix="pass a 2-D binary peak x motif matrix",
            )
        rows, cols = np.nonzero(dense)
        n_motif = int(dense.shape[1])
    if rows.size and int(rows.max()) >= n_vars:
        raise ToolError(
            "motif_peak_mismatch",
            f"motif rows go to {int(rows.max())}, but the input has {n_vars} "
            "peaks",
            fix="align the motif rows to the input's peak order")
    if not n_motif:
        raise ToolError(
            "motif_peak_mismatch", "the motif matrix has no columns",
            fix="pass one column per motif, or omit motifs")
    keep_rows = keep[rows] if rows.size else np.zeros(0, bool)
    index = np.full(n_vars, -1, np.int64)
    index[keep] = np.arange(int(keep.sum()))
    return {"rows": index[rows[keep_rows]], "cols": cols[keep_rows],
            "n_motif": n_motif}


def _normalise_edges(src, dst, n):
    """``D^-1/2 A D^-1/2`` for an edge list that is already symmetric.

    The radius graph hands back both directions of every pair, so only the
    degrees are computed here. Building the transpose as well would duplicate
    every edge, double every degree, and halve every weight -- the same product,
    at twice the memory.
    """
    deg = np.bincount(src, minlength=n).astype(np.float32)
    inv = (1.0 / np.sqrt(np.maximum(deg, 1e-8))).astype(np.float32)
    return (src.astype(np.uint32), dst.astype(np.uint32),
            (inv[src] * inv[dst]).astype(np.float32))


def _block_adjacency(rows, cols, n_left, n_right):
    """Symmetric ``D^-1/2 (A + A^T) D^-1/2`` edges between two blocks.

    ``rows`` index the left block (spots, or peaks for the motif block) and are
    already relative to it; ``cols`` index the right block. The result is the
    full edge list over the union of both axes, which is what the engine's
    propagation reads.
    """
    right = cols + n_left
    src = np.concatenate([rows, right])
    dst = np.concatenate([right, rows])
    deg = np.bincount(src, minlength=n_left + n_right).astype(np.float32)
    inv = (1.0 / np.sqrt(np.maximum(deg, 1e-8))).astype(np.float32)
    att = (inv[src] * inv[dst]).astype(np.float32)
    # The right axis width is not recoverable from the edges (a motif with no
    # peak would vanish); callers that need it keep it in the summary.
    return src.astype(np.uint32), dst.astype(np.uint32), att


def _spatial_graph(coords, neighbors, radius):
    """The radius graph the spatial term propagates over, and its statistics."""
    smallest = _graph.nn_min_distance(coords)
    if not np.isfinite(smallest) or smallest <= 0:
        raise ToolError(
            "empty_graph",
            f"the smallest nearest-neighbour distance is {smallest!r}; no "
            "radius separates the spots",
            fix="check the coordinate unit; every spot may sit on one point",
        )
    used = float(radius) if radius is not None else float(neighbors) * smallest
    if used <= 0:
        raise ToolError(
            "implausible_radius", f"radius {used!r} is not positive",
            fix="pass a positive radius in the coordinates' own unit")
    # The authors' rule is a multiple of the *smallest* nearest-neighbour
    # distance, which is a lattice's spacing and an outlier on irregular spots.
    # When it leaves the graph empty the retry is the slice's median spacing,
    # measured here rather than guessed.
    p50 = _graph.nn_spacing(coords)
    retry = {"radius": round(2.0 * p50, 6)} if np.isfinite(p50) and p50 > 0 else None
    src, dst, total = _graph.radius_edges(coords, used)
    if src is None:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} gives {total} directed edges, more than the "
            f"graph's {_graph.EDGE_LIMIT} x spots ceiling",
            fix="lower spatial_neighbors, or pass radius explicitly",
            retry_with={"spatial_neighbors": max(1, int(neighbors) - 1)},
        )
    if total == 0:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} has no neighbours",
            fix="raise spatial_neighbors or pass a larger radius",
            retry_with=retry,
        )
    degree = np.bincount(src, minlength=coords.shape[0]).astype(np.float32)
    median = float(np.median(degree))
    if median < 1:
        raise ToolError(
            "empty_graph",
            f"radius {used:g} ({neighbors} x the smallest spacing "
            f"{smallest:.3g}) leaves a median degree of {median:g}; the "
            f"slice's median nearest-neighbour distance is {p50:.3g}",
            fix="the smallest spacing is an outlier here, so the upstream "
                "multiple is too small; pass radius= or raise spatial_neighbors",
            retry_with=retry,
        )
    adj = _normalise_edges(src, dst, coords.shape[0])
    return adj, degree, {
        "rule": "radius = spatial_neighbors x smallest nearest-neighbour distance"
                if radius is None else "radius supplied",
        "nn_min": round(float(smallest), 6),
        "nn_p50": round(float(p50), 6),
        "radius": round(float(used), 6),
        "edges": int(total),
        "median_degree": round(median, 3),
    }


# ---------------------------------------------------------------- training
class _Sampler:
    """Upstream's epoch sampler: same streams, shards, and negative draws.

    Transcribed from ``seareg/sampling.py`` through the driver's copy in
    ``tools/seareg_case.py``: a per-user seeded shuffle, a shard split of each
    user's positives, a reshard every ``reshard_every`` epochs, a negative
    refresh every ``negative_refresh``, and a collision-rejecting negative
    draw against the observed positives.
    """

    def __init__(self, x, *, seed, shards, pn_r, reshard_every=100,
                 negative_refresh=10):
        self.n_spot, self.n_peak = x.shape
        self.seed, self.shards, self.pn_r = int(seed), int(shards), int(pn_r)
        self.reshard_every, self.negative_refresh = reshard_every, negative_refresh
        rows, cols = x.nonzero()
        self.keys = np.sort(rows.astype(np.int64) * self.n_peak + cols)
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_spot)
        indptr, indices = x.indptr, x.indices
        self.fixed, self.initial = [], []
        for u in range(self.n_spot):
            rng = np.random.default_rng(seeds[u])
            pos = indices[indptr[u]:indptr[u + 1]].astype(np.int64, copy=True)
            rng.shuffle(pos)
            self.fixed.append(pos)
            self.initial.append(np.array_split(rng.permutation(len(pos)),
                                               self.shards)
                                if len(pos) else [np.empty(0, np.int64)] * self.shards)
        self._key = None
        self._batches = None
        self._raw_key = None
        self._raw_cache = None
        self._adj_key = None
        self._adj = {}

    def _observed(self, users, peaks):
        q = users * self.n_peak + peaks
        i = np.searchsorted(self.keys, q)
        return (i < len(self.keys)) & (
            self.keys[np.minimum(i, len(self.keys) - 1)] == q)

    def _raws(self, reshard):
        if self._raw_key == reshard:
            return self._raw_cache
        c = self
        seeds = (np.random.SeedSequence([c.seed, 0xABCDEF01, reshard]).spawn(c.n_spot)
                 if reshard else None)
        chunks = [np.array_split(np.random.default_rng(seeds[u]).permutation(len(ps)),
                                 c.shards)
                  if reshard else c.initial[u] for u, ps in enumerate(c.fixed)]
        raws, ids = [], np.arange(c.n_spot, dtype=np.int64)
        for s in range(c.shards):
            idx = [chunk[s] for chunk in chunks]
            cnt = np.fromiter((len(i) for i in idx), np.int64, c.n_spot)
            raws.append(np.stack([np.repeat(ids, cnt),
                                  np.concatenate([p[i] for p, i in zip(c.fixed, idx)])])
                        if cnt.sum() else None)
        self._raw_key, self._raw_cache = reshard, raws
        return raws

    def at_epoch(self, epoch):
        c = self
        reshard = (epoch // c.reshard_every) * c.reshard_every if c.reshard_every else 0
        neg_epoch = max(reshard, (epoch // c.negative_refresh) * c.negative_refresh
                        if c.negative_refresh else 0)
        if (reshard, neg_epoch) == self._key:
            return self._batches
        raws = self._raws(reshard)
        seeds = np.random.SeedSequence([c.seed, 0x9E3779B9, neg_epoch]).spawn(c.shards)
        tasks = [(shard, raw, seeds[shard]) for shard, raw in enumerate(raws)
                 if raw is not None]
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
                drawn = list(ex.map(lambda t: self._negatives(
                    np.repeat(t[1][0], c.pn_r), np.random.default_rng(t[2])), tasks))
        else:
            drawn = [self._negatives(np.repeat(t[1][0], c.pn_r),
                                     np.random.default_rng(t[2])) for t in tasks]
        batches = []
        for (shard, raw, _), neg in zip(tasks, drawn):
            users = np.repeat(raw[0], c.pn_r)
            positive = np.repeat(raw[1], c.pn_r)
            if self._adj_key != reshard:
                self._adj_key, self._adj = reshard, {}
            if shard not in self._adj:
                src, dst, att = _block_adjacency(
                    raw[0], raw[1], c.n_spot, c.n_peak)
                self._adj[shard] = (src, dst, att)
            batches.append({"users": users, "positive": positive,
                            "negative": neg, "adjacency": self._adj[shard],
                            "groups": users.size // c.pn_r})
        self._key, self._batches = (reshard, neg_epoch), batches
        return batches

    def _negatives(self, users, rng):
        neg = rng.integers(0, self.n_peak, size=len(users), dtype=np.int64)
        hit = self._observed(users, neg)
        attempt = 0
        while hit.any():
            i = np.flatnonzero(hit)
            draw = rng.integers(0, self.n_peak, size=len(i), dtype=np.int64)
            neg[i] = draw
            hit[i] = self._observed(users[i], draw)
            attempt += 1
            if attempt > 1000:
                raise ToolError(
                    "no_open_peaks",
                    "the negative draw could not find a free peak after 1000 "
                    "attempts; the matrix is too dense for sampled BPR",
                    fix="raise the peak filter ceiling or shard the input",
                )
        return neg


def _domain_contrast(z, table, labels):
    """Per-domain cosine contrast of a propagated table, upstream's scoring.

    The spot embedding and the table are L2-normalised by row; for each domain
    the in-domain and out-of-domain centroids of the spot embedding are
    computed, the table's rows are projected onto each, and ``delta = mean_in -
    mean_out``. It is the number the authors' downstream regulatory analysis
    ranks features by (``seareg/analysis.py: compute_domain_feature_scores``),
    not a binding measurement. The arithmetic is
    :func:`statools.seareg_regulatory.region_contrast`; only the key names
    differ, because upstream's table calls them domains.
    """
    got = _regulatory.region_contrast(table, z, labels)
    return {
        "domain": np.array([int(r) for r in got["region"]], np.int64),
        "mean_in": got["mean_in"].astype(np.float32),
        "mean_out": got["mean_out"].astype(np.float32),
        "delta": got["delta"].astype(np.float32),
    }


def _train(x, adj, spatial, dna, motif_deg, rs, rd, *, n_epochs, latent_dim, seed,
           lr, decay, shards, pn_r, order=None):
    """The single-slice loop from ``tools/run_l2_seareg.py``, for any section.

    Returns ``(spot_embedding, motif_embedding_or_None, peak_embedding,
    training)``: the propagated spot table, the motif table when the run had
    one, the propagated peak table, and the training statistics.
    """
    from statools.kernels.core import Device
    from statools.kernels.seareg import LightGCN, _batch_bytes

    n_spot, n_peak = x["n_spot"], x["n_peak"]
    n_motif = 0 if dna is None else int(motif_deg.size)

    # A CSR view of the binary matrix, which is all the sampler reads. The
    # caller already sorted the edges for the record's digest; reuse that.
    if order is None:
        order = np.lexsort((x["cols"], x["rows"]))
    rows, cols = x["rows"][order], x["cols"][order]
    counts = np.bincount(rows, minlength=n_spot)
    indptr = np.r_[0, np.cumsum(counts)].astype(np.int64)
    csr = _CSRView(indptr, cols.astype(np.int64), n_spot, n_peak)

    groups = int(x["rows"].size) // shards + 1
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shards * 1.3 / 2 ** 20) + 64
    dev = Device(0)
    model = LightGCN(dev, n_spot, n_peak, dim=latent_dim, seed=seed, n_kmer=n_motif,
                     batch_budget_mb=need_mb)
    if dna is not None:
        model.set_dna(dna[0], dna[1], dna[2], rd)
        w = np.maximum(motif_deg, 1.0) ** DNA_ALPHA
        w = w / (w.mean() + 1e-12)
        model.set_kmer_reg((DNA_DECAY * w / n_motif).astype(np.float32))
    model.set_spatial(spatial[0], spatial[1], spatial[2] * np.float32(rs))
    sampler = _Sampler(csr, seed=seed, shards=shards, pn_r=pn_r,
                       negative_refresh=10)
    full = model.prepare_graph(*adj, tag="sr_gfull")

    graphs, ego_cache, history = {}, {}, []
    model.set_ego_decay(decay)
    for epoch in range(n_epochs):
        t0 = time.perf_counter()
        batches = sampler.at_epoch(epoch)
        for shard, b in enumerate(batches):
            reshard = (epoch // 100) * 100
            neg_epoch = max(reshard, (epoch // 10) * 10)
            key = (reshard, shard)
            if key not in graphs:
                graphs[key] = model.prepare_graph(*b["adjacency"],
                                                  tag=f"sr_g{shard}")
            model.use_graph(graphs[key])
            ekey = (key, neg_epoch)
            if ekey not in ego_cache:
                users = b["users"].astype(np.uint32)
                pos = b["positive"].astype(np.uint32)
                neg = b["negative"].astype(np.uint32)
                T = users.size
                ego_cache[ekey] = (users.reshape(T // pn_r, pn_r)[:, 0].copy(),
                                   pos.reshape(T // pn_r, pn_r)[:, 0].copy(),
                                   neg, T)
            gu, gp, neg, T = ego_cache[ekey]
            model.batch(ekey, gu, gp, neg, 1.0 / T)
            model.step(lr=lr, weight_decay=0.0, ego=True, clip=CLIP,
                       kmer_cap=KMER_CAP)
            dev.sync()
        bpr = model.read_loss() / len(batches)
        history.append({"epoch": epoch + 1, "steps": len(batches),
                        "bpr": float(bpr),
                        "seconds": round(time.perf_counter() - t0, 4)})

    model.use_graph(full)
    model.propagate()
    dev.sync()
    z = dev.read("sr_uout", (n_spot, latent_dim)).astype(np.float32)
    peaks = model.peak_embedding().astype(np.float32)
    # kout = k1 + k2 (upstream's propagated motif table) and the motif table
    # itself; both are export-only outputs, None when the run has no motifs
    motif_embedding = (None if not n_motif else {
        "propagated": model.motif_embedding().astype(np.float32),
        "ego": dev.read("sr_kmer", (n_motif, latent_dim)).astype(np.float32),
    })

    steady = history[1:] or history
    steps = sum(r["steps"] for r in steady)
    wall = sum(r["seconds"] for r in steady)
    training = {
        "epochs": int(n_epochs),
        "steps": int(steps),
        "shards": int(shards),
        "pn_r": int(pn_r),
        "batch": {"reshard_every": 100, "negative_refresh": 10},
        "final_bpr": round(float(history[-1]["bpr"]), 6),
        "ms_step_steady": round(1000 * wall / steps, 3) if steps else None,
        "wall_s": round(sum(r["seconds"] for r in history), 3),
        "latent_dim": int(latent_dim),
        "device": _device_name(dev),
        "determinism": "seeded tables + sampler; the device path has no atomics",
    }
    return z, motif_embedding, peaks, training



# ------------------------------------------------------- multislice training
#
# T6's balanced loop, transcribed from ``tools/run_l2_seareg.py`` and upstream
# ``multislice/balanced.py``: one sampler per slice, ``updates_per_epoch``
# balanced updates (every slice visited in a rotated order, each slice's BPR
# scaled by 1/num_slices), one shared Adam step over the accumulated gradient,
# and the adaptive depth gate refreshed every 50 epochs from the first-layer
# message. The public path stays torch-free: the gate is the numpy
# transcription in ``kernels/seareg_gate.py`` and the device path is the same
# LightGCN kernel the single-slice path uses.


def _split_shards(total, n_slices):
    """One section's shard count: ``total`` divided as evenly as possible.

    Upstream's T6 config is not even (10/10/20/20); a caller that needs those
    numbers should pass a ``shards`` list later. Even division keeps the
    single ``shards`` parameter meaningful for any section count.
    """
    base, extra = divmod(int(total), int(n_slices))
    return {i: base + (1 if i < extra else 0)
            for i in range(int(n_slices))}


def _slice_codes(values, name):
    """``(codes, names)`` for a per-spot slice column; refuses one slice."""
    # A pandas Series/categorical, a list or an array: one conversion path.
    arr = np.asarray(values.astype(str) if hasattr(values, "astype")
                     else values).astype(str)
    uniques, first = np.unique(arr, return_index=True)
    order = np.argsort(first, kind="stable")
    names = [str(uniques[i]) for i in order]
    lookup = {n: i for i, n in enumerate(names)}
    codes = np.fromiter((lookup[v] for v in arr.tolist()), np.int64,
                        arr.size)
    if len(names) < 2:
        raise ToolError(
            "one_slice",
            f"obs[{name!r}] has a single level ({names[0] if names else 'empty'}); "
            "the multislice model needs at least two sections",
            fix="drop slice_key to run the single-section model, or fix the column",
        )
    return codes, names


def _multislice_spatial(coords, codes, n_slices, neighbors, radius):
    """Per-slice radius graphs, concatenated over the global spot axis.

    Upstream builds one radius graph per section (radius = ``neighbors`` x that
    section's smallest nearest-neighbour distance) and normalises the union, so
    a boundary between slices never gets an edge. Returns the normalised edge
    list, the raw (unscaled) per-spot degree, and a per-slice report.
    """
    srcs, dsts, report = [], [], []
    degree = np.zeros(coords.shape[0], np.float32)
    for code in range(n_slices):
        idx = np.flatnonzero(codes == code)
        if idx.size < 2:
            report.append({"slice": int(code), "spots": int(idx.size),
                           "edges": 0, "radius": None})
            continue
        c = coords[idx]
        smallest = _graph.nn_min_distance(c)
        if not np.isfinite(smallest) or smallest <= 0:
            raise ToolError(
                "empty_graph",
                f"slice {code}: the smallest nearest-neighbour distance is "
                f"{smallest!r}; no radius separates the spots",
                fix="check the coordinate unit; every spot may sit on one point",
            )
        used = float(radius) if radius is not None else float(neighbors) * smallest
        src, dst, total = _graph.radius_edges(c, used)
        if src is None or total == 0:
            raise ToolError(
                "empty_graph",
                f"slice {code}: radius {used:g} leaves no neighbour; the "
                f"slice's smallest spacing is {smallest:.3g}",
                fix="raise spatial_neighbors or pass radius explicitly",
                retry_with={"spatial_neighbors": max(1, int(neighbors) + 1)})
        srcs.append(idx[src])
        dsts.append(idx[dst])
        np.add.at(degree, idx[src], 1.0)
        report.append({"slice": int(code), "spots": int(idx.size),
                       "edges": int(total), "radius": float(used)})
    src = np.concatenate(srcs)
    dst = np.concatenate(dsts)
    return _normalise_edges(src, dst, coords.shape[0]), degree, report


class _CSR:
    """A minimal CSR matrix: ``tocoo`` and dense ``@``, no scipy.

    The adaptive gate walks a scipy CSR's edge list and multiplies it by dense
    arrays; both operations are a loop over rows here, which at 10k spots is
    cheaper than the import that would otherwise be required.
    """

    def __init__(self, indptr, indices, data, shape):
        self.indptr = np.asarray(indptr, np.int64)
        self.indices = np.asarray(indices, np.int64)
        self.data = np.asarray(data, np.float64)
        self.shape = tuple(int(v) for v in shape)

    def tocoo(self):
        class _Coo:
            pass

        coo = _Coo()
        counts = np.diff(self.indptr)
        coo.row = np.repeat(np.arange(self.shape[0]), counts)
        coo.col = self.indices
        coo.data = self.data
        coo.shape = self.shape
        return coo

    def __matmul__(self, other):
        other = np.asarray(other, np.float64)
        single = other.ndim == 1
        if single:
            other = other[:, None]
        vals = self.data[:, None] * other[self.indices]
        out = np.zeros((self.shape[0], other.shape[1]))
        # one C-level reduceat per column: the gate calls this once per
        # permutation, so a Python loop over rows would dominate its cost
        nonempty = self.indptr[1:] > self.indptr[:-1]
        starts = self.indptr[:-1][nonempty]
        if starts.size:
            out[nonempty] = np.add.reduceat(vals, starts, axis=0)
        return out[:, 0] if single else out


def _edges_to_csr(src, dst, att, n):
    """``(indptr, indices, data)`` of a symmetric edge list, row-major."""
    order = np.lexsort((dst, src))
    src, dst, att = src[order], dst[order], att[order]
    indptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n))].astype(np.int64)
    return indptr.astype(np.int64), dst.astype(np.int64), att.astype(np.float64)


class _SliceCSR:
    """One section's rows of the spot x peak matrix, in global peak ids."""

    def __init__(self, indptr, indices, spots, n_peak):
        self.indptr = indptr
        self.indices = indices
        self.shape = (int(spots.size), int(n_peak))

    def nonzero(self):
        counts = np.diff(self.indptr)
        rows = np.repeat(np.arange(self.indptr.size - 1), counts)
        return rows, self.indices


def _slice_csr(x, codes, code, spots):
    """``_SliceCSR`` for one section, from the global COO edge list."""
    rows, cols = x["rows"], x["cols"]
    take = codes[rows] == code
    local = np.searchsorted(spots, rows[take]).astype(np.int64)
    peaks = cols[take].astype(np.int64)
    order = np.lexsort((peaks, local))
    local, peaks = local[order], peaks[order]
    indptr = np.r_[0, np.cumsum(np.bincount(local, minlength=spots.size))]
    return _SliceCSR(indptr.astype(np.int64), peaks, spots, x["n_peak"])


def _selected_shards(epoch, budget, n_shards, seed, code):
    """Upstream ``selected_shard_indices``: independent seeded full passes."""
    picked, pass_index = [], 0
    while len(picked) < budget:
        rng = np.random.default_rng([seed, 0x5A17, epoch, code, pass_index])
        order = rng.permutation(n_shards).tolist()
        picked.extend(order[:budget - len(picked)])
        pass_index += 1
    return picked


def _shard_adjacency(usr_local, pk, spots, n_spot, n_peak):
    """Upstream's ``normalized_adjacency`` of one shard, in global ids."""
    u = spots[usr_local].astype(np.int64)
    p = pk.astype(np.int64) + n_spot
    src = np.concatenate([u, p])
    dst = np.concatenate([p, u])
    deg = np.bincount(dst, minlength=n_spot + n_peak).astype(np.float64)
    inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    att = (inv[dst] * inv[src]).astype(np.float32)
    return src.astype(np.uint32), dst.astype(np.uint32), att


def _first_layer_message(model, full, n_spot, latent_dim):
    """``h = (full @ [E_s; E_p])[:n_spot]``, the gate's evidence."""
    model._spmm(full.att, full.csr, "sr_emb", "sr_x1", model.n)
    model.dev.sync()
    return model.dev.read("sr_x1", (n_spot, latent_dim)).astype(np.float64)


def _train_multislice(x, adj, coords, codes, slice_names, spatial_base,
                      spatial_scale, *, n_epochs, latent_dim, seed, lr, decay,
                      shards_by_slice, pn_r, updates_per_epoch,
                      gate_permutations, refresh_every=50):
    """The balanced multislice loop; returns ``(z, peak_table, training)``."""
    from statools.kernels import seareg_gate as G
    from statools.kernels.core import Device
    from statools.kernels.seareg import LightGCN, _batch_bytes

    n_spot, n_peak = x["n_spot"], x["n_peak"]
    n_slices = len(slice_names)
    spots_by_slice = {code: np.flatnonzero(codes == code)
                      for code in range(n_slices)}
    # One CSR view per slice: the samplers and the resident-budget estimate
    # both read it, and rebuilding it rescans every COO row.
    views = {code: _slice_csr(x, codes, code, spots_by_slice[code])
             for code in range(n_slices)}
    samplers = {
        code: _Sampler(views[code], seed=seed + 100003 * (code + 1),
                       shards=shards_by_slice[code], pn_r=pn_r,
                       reshard_every=100, negative_refresh=5)
        for code in range(n_slices)
    }

    groups = 0
    for code in range(n_slices):
        edges = int(np.diff(views[code].indptr).sum())
        groups = max(groups, edges // shards_by_slice[code] // pn_r)
    shard_count = int(sum(shards_by_slice.values()))
    need_mb = int(_batch_bytes(groups, groups * pn_r) * shard_count * 1.5
                  / 2 ** 20) + 256
    dev = Device(0)
    model = LightGCN(dev, n_spot, n_peak, dim=latent_dim, seed=seed, n_kmer=0,
                     batch_budget_mb=need_mb)

    src, dst, att = spatial_base
    model.set_spatial(src, dst,
                      (att * spatial_scale[src]).astype(np.float32),
                      att_unscaled=att)
    full = model.prepare_graph(*adj, tag="sr_gfull")

    indptr, indices, data = _edges_to_csr(src, dst, att, n_spot)
    spatial = _CSR(indptr, indices, data, (n_spot, n_spot))
    gate = G.AdaptiveDepthGate(x["spot_degree"], coords, codes,
                               n_permutations=gate_permutations, seed=seed)
    gate.initialize(spatial)
    h = _first_layer_message(model, full, n_spot, latent_dim)
    gate.refresh(h, spatial)
    coef = gate.coefficients()
    model.set_gate(coef["gate"], coef["coefficient"])
    summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
    gate_log = [dict(epoch=0, **summary)]

    graph_cache, coef_cache, history = {}, {}, []
    started = time.perf_counter()
    for epoch in range(int(n_epochs)):
        t0 = time.perf_counter()
        reshard = (epoch // 100) * 100
        neg_epoch = max(reshard, (epoch // 10) * 10)
        coef_cache = {k: v for k, v in coef_cache.items() if k[1] == neg_epoch}
        batches, raw = {}, {}
        for code in range(n_slices):
            batches[code] = samplers[code].at_epoch(epoch)
            raw[code] = samplers[code]._raws(reshard)
        for k in [k for k in graph_cache if k[0] != reshard]:
            model.release_graph(graph_cache.pop(k))
        picked = {code: _selected_shards(epoch, updates_per_epoch,
                                         shards_by_slice[code], seed, code)
                  for code in range(n_slices)}
        model._zero("sr_grad", model.n * latent_dim)
        for u_i in range(int(updates_per_epoch)):
            offset = (epoch + u_i) % n_slices
            order = list(range(offset, n_slices)) + list(range(offset))
            for position, code in enumerate(order):
                shard = picked[code][u_i]
                b = batches[code][shard]
                key = (reshard, neg_epoch, code, shard)
                gkey = (reshard, code, shard)
                if gkey not in graph_cache:
                    r = raw[code][shard]
                    graph_cache[gkey] = model.prepare_graph(
                        *_shard_adjacency(r[0], r[1], spots_by_slice[code],
                                          n_spot, n_peak),
                        tag=f"sr_g{code}_{shard}")
                model.use_graph(graph_cache[gkey])
                users = spots_by_slice[code][b["users"]].astype(np.uint32)
                pos = b["positive"].astype(np.uint32)
                neg = b["negative"].astype(np.uint32)
                T = int(users.size)
                if key not in coef_cache:
                    cu = np.bincount(users, minlength=n_spot).astype(np.float64) / T
                    cp = ((np.bincount(pos, minlength=n_peak)
                           + np.bincount(neg, minlength=n_peak)).astype(np.float64)
                          / T)
                    coef_cache[key] = (cu, cp)
                model.batch(key, users, pos, neg,
                            np.float32(1.0 / (n_slices * T)))
                model.propagate()
                model.bpr_forward(read=False)
                model.bpr_grads()
                model.backward(accumulate=position > 0)
            cu = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][0]
                     for c in range(n_slices)) / n_slices
            cp = sum(coef_cache[(reshard, neg_epoch, c, picked[c][u_i])][1]
                     for c in range(n_slices)) / n_slices
            model.set_ego((decay * cu).astype(np.float32),
                          (decay * cp).astype(np.float32))
            model._ego()
            model.clip_grads(CLIP)
            model.adam(lr)
        dev.sync()
        epoch_bpr = model.read_loss() / updates_per_epoch
        refreshed = False
        if (epoch + 1) % refresh_every == 0:
            h = _first_layer_message(model, full, n_spot, latent_dim)
            gate.gate_epoch = epoch + 1
            gate.refresh_gate(h, spatial)
            gate.refresh(h, spatial)
            coef = gate.coefficients()
            model.set_gate(coef["gate"], coef["coefficient"])
            refreshed = True
            summary = {k: v for k, v in gate.summary().items() if k != "by_slice"}
            gate_log.append(dict(epoch=epoch + 1, **summary))
        history.append({"epoch": epoch + 1, "bpr": float(epoch_bpr),
                        "gate_refreshed": refreshed,
                        "seconds": round(time.perf_counter() - t0, 4)})
    wall = time.perf_counter() - started

    model.use_graph(full)
    model.propagate()
    dev.sync()
    z = dev.read("sr_uout", (n_spot, latent_dim)).astype(np.float32)
    peaks = model.peak_embedding().astype(np.float32)
    training = {
        "epochs": int(n_epochs),
        "updates_per_epoch": int(updates_per_epoch),
        "slices": {name: int(shards_by_slice[i])
                   for i, name in enumerate(slice_names)},
        "pn_r": int(pn_r),
        "gate": {"refreshed_every": int(refresh_every),
                 "permutations": int(gate_permutations),
                 "log": gate_log},
        "final_bpr": round(float(history[-1]["bpr"]), 6),
        "history": history,
        "wall_s": round(wall, 3),
        "latent_dim": int(latent_dim),
        "device": _device_name(dev),
        "determinism": "seeded tables + per-slice samplers; no atomics",
    }
    return z, peaks, training


class _CSRView:
    """The three CSR fields the sampler reads, from arrays we already have."""

    def __init__(self, indptr, indices, n_spot, n_peak):
        self.indptr, self.indices = indptr, indices
        self.shape = (n_spot, n_peak)

    def nonzero(self):
        rows = np.repeat(np.arange(self.shape[0], dtype=np.int64),
                         np.diff(self.indptr))
        return rows, self.indices


def _readout(z):
    """Row-L2 then PCA20, the authors' first two readout steps.

    The last step differs on purpose and is recorded: the authors bisect Louvain
    to exactly K communities; the product clusters at exactly K with mclust EEE,
    the same engine its other domain cards name. Both are "the embedding
    partitioned at K"; neither is a BIC search.
    """
    values = np.asarray(z, np.float64)
    norm = np.sqrt((values ** 2).sum(axis=1, keepdims=True))
    values = values / np.maximum(norm, 1e-12)
    k = int(min(20, values.shape[0] - 1, values.shape[1]))
    centered = values - values.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return (centered @ vt[:k].T).astype(np.float64)


def _device_name(dev):
    try:
        return str(dev.adapter.info.get("device"))
    except Exception:  # noqa: BLE001 - a name is not worth failing a run
        return "wgpu"
