"""Cross-species spatial domains: align two or more sections, then partition.

Upstream is ``STACAME_trainer``: one STAGATE autoencoder pretrained on each
species (and *continued* across species), then a joint phase where a decoder
reads that latent, a second encoder reads the joint homolog PCA, and four
objectives (reconstruction, triplet, MMD, adversarial) pull the species
together. This module is the same graph, wired the way the trainer wires it --
the four data bugs that kept the port from reproducing T4 are recorded in
``docs/tutorials/stacame.md`` and are all guarded here:

* **self-loops** -- ``Cal_Spatial_Net`` prints the radius graph *before*
  ``G + sp.eye(n)`` and the model reads the matrix after it;
* **row order** -- every joint tensor is stacked in one ``order`` tuple, so a
  graph and its input cannot end up on different rows;
* **MNN search space** -- mutual 1-NN on the raw homolog block
  (:func:`statools.kernels.mnn.mutual`), not on a PCA of a padded merge;
* **pretrain matrix** -- each species' own ``[homolog | specific]`` block,
  equal width by construction rather than by zero padding.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Annotated, Any

import numpy as np

from statools import _clustering, _graph, _methods, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.errors import ToolError

LATENT = 30
HIDDEN = 256
HIDDEN_AUX = 64
SPATIAL_KEY = "spatial"

# The vendored tree's base commit, as `upstream/MANIFEST.json` records it for
# every other tool: a record without it cannot say which upstream it matched.
UPSTREAM_COMMIT = "6801b6f09715fd4ac6d8de87aaf6e54153d5c4be"


@dataclass
class StacameResult:
    """What the array form returns: one latent and one label array per species.

    ``embedding[s]`` is the joint 30-d latent restricted to species ``s``'s
    spots, ``labels[s]`` the domain ids, both in that section's own row order.
    """

    embedding: dict
    labels: dict
    summary: dict
    provenance: dict = field(default_factory=dict)


WRITES = {
    "obsm": {"X_stacame": "the joint latent, one row per spot of that section"},
    "obs": {"stacame_domain": "domain label per spot, comparable across "
                              "sections rather than numbered within one"},
}
OPTIONAL_WRITES = {}

RESULT = StacameResult

METHOD = _methods.MethodSpec(
    verb="align",
    method="stacame",
    link_inputs={"spatial": {"spatial_key": "source.key",
                              "radius": "params.radius"}},
    optional_links={"species": {"homolog_map": "params.homolog_map"}},
    result_roles={
        "domain": ("obs", "stacame_domain", False),
        "embedding": ("obsm", "X_stacame", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)


@tool
def stacame(
    data: Annotated[dict, Param(
        description="Two or more sections, keyed by species or section name. "
                    "Each value is an AnnData-like object (counts in .X or "
                    ".layers['counts'], coordinates in .obsm['spatial']) or a "
                    "dict with 'x' (spots x genes counts) and 'coords'.")],
    *,
    homolog_map: Annotated[Any, Param(
        description="Homolog table: one column per key of `data`, one row per "
                    "homolog group, giving that species' gene name in that "
                    "column. Rows whose genes are missing from a section are "
                    "dropped. A list of tuples, a dict of columns, or a "
                    "pandas DataFrame; at most `n_homo` rows are used.")],
    n_domains: Annotated[int | None, Param(
        description="Domains per section. The default is the count the "
                    "authors' tutorial uses. None asks the engine's BIC sweep "
                    "over G in 4..12 to choose per section; that sweep does "
                    "not recover an annotation's own count, so treat it as a "
                    "reading.", ge=2, le=20,
        basis={"kind": "claim", "evidence": [
            "an obs column whose levels you would accept as the answer",
            "the tutorial's count, so an ARI is comparable to a published one",
            "a stated biological prior"]})] = 9,
    n_epochs: Annotated[int, Param(
        description="Joint-phase epochs; the tool's whole joint budget.",
        ge=10, le=5000)] = 1500,
    pretrain_epochs: Annotated[int, Param(
        description="Per-species STAGATE pretraining epochs. The network is "
                    "built for the first species and continued on the next, "
                    "as upstream does.", ge=0, le=2000)] = 500,
    n_hvg: Annotated[int, Param(
        description="Genes per species ranked by variance; the homolog genes "
                    "are subtracted from that ranking to form the "
                    "species-specific block.", ge=50, le=5000)] = 150,
    n_homo: Annotated[int, Param(
        description="Homolog groups kept for the shared block, in table order.",
        ge=20, le=2000)] = 200,
    target_sum: Annotated[Any, Param(
        description="Library-size target for normalize_total. A number, or a "
                    "dict keyed by species when the sections were sequenced "
                    "to different depths (the MERFISH tutorial uses 1e3 for "
                    "mouse and 1e4 for human).")] = 1e4,
    radius: Annotated[Any, Param(
        description="Radius-graph cutoff in the input's coordinate units: a "
                    "number or a dict keyed by species. None derives one per "
                    "section from its measured spacing.")] = None,
    spatial_key: Annotated[str, Param(
        description="obsm key holding coordinates, when the section is an "
                    "AnnData-like object.")] = SPATIAL_KEY,
    hvg_flavor: Annotated[str, Param(
        description="'seurat_v3' ranks raw counts with scanpy's LOESS and "
                    "needs statools[prep]; 'seurat' ranks normalised variance.",
        choices=("seurat", "seurat_v3"))] = "seurat_v3",
    concate_pca_dim: Annotated[int, Param(
        description="Width of the PCA the decoder reconstructs (merge_X is "
                    "scaled, then reduced to this rank).", ge=8, le=500)] = 200,
    aux_pca_dim: Annotated[int, Param(
        description="Width of the joint homolog PCA the second encoder reads.",
        ge=8, le=200)] = 32,
    mnn_k: Annotated[int, Param(
        description="Neighbours per direction in the mutual cross-species "
                    "pairing; 1 is the MERFISH tutorial's value.",
        ge=1, le=50)] = 1,
    mnn_pca_dim: Annotated[int, Param(
        description="Components of the homolog PCA the mutual pairing runs in. "
                    "Upstream's `pca_dim_before_mnn` with "
                    "`if_pca_before_mnn=True` is 50, and the tutorials set it; "
                    "0 pairs on the raw homolog block, which is what this tool "
                    "did before 2026-12-03 and why 61,605 spots yielded only "
                    "eight mutual pairs.",
        ge=0, le=200)] = 50,
    tri_beta: Annotated[float, Param(description="Weight of the triplet terms.",
                                    ge=0.0, le=100.0)] = 1.0,
    mmd_beta: Annotated[float, Param(description="Weight of the MMD term.",
                                     ge=0.0, le=100.0)] = 5.0,
    gan_beta: Annotated[float, Param(description="Weight of the adversarial term.",
                                     ge=0.0, le=100.0)] = 10.0,
    gan_epoch: Annotated[int, Param(description="Discriminator steps per joint "
                                    "epoch.", ge=1, le=20)] = 5,
    seed: Annotated[int, Param(description="Seed for weights, the MNN "
                               "negatives and the joint shuffle.")] = 666,
    cluster: Annotated[str, Param(
        description="Clustering engine that turns each section's latent into "
                    "domains. 'mclust_eee' is the engine the tutorials use; it "
                    "is the default. The engine is part of the result: quote "
                    "it with every domain number, because another engine "
                    "partitions the same latent differently. A callable is "
                    "accepted for tests and doctests only and must be named "
                    "with cluster_name.",
        choices=_clustering.ENGINES)] = _clustering.DEFAULT_ENGINE,
    cluster_name: Annotated[str | None, Param(
        description="Name recorded for a custom cluster callable. Required "
                    "when cluster is callable and refused when cluster names "
                    "a built-in engine; the name travels in the provenance "
                    "next to the domains it produced.")] = None,
) -> Any:
    """Align species and partition each section into spatial domains.

    Use when
        - Two or more sections come from the same tissue in different species
          and the user wants domains comparable *across* species.
        - The user asks to transfer annotations from one species' section to
          another's by matching tissue architecture.
    Not for
        - A single section: use stagate.
        - Sections of the same species: use staligner (it has no species term).
        - Marker genes: use stamarker.

    Writes
        - ``obsm['X_stacame']``: the joint latent, one row per spot of that
          section.
        - ``obs['stacame_domain']``: domain label per spot, comparable across
          sections rather than numbered within one.
        The AnnData form returns the same objects; the array form returns a
        :class:`StacameResult` with those arrays keyed by section. The run's
        provenance and record are published in ``uns['statools']``.

    The clustering engine is part of the result. ``cluster`` names it
    (``"mclust_eee"``, the tutorials' engine, is the default) and
    ``provenance['params']['cluster']`` carries the resolved name; quote that
    name whenever you quote a domain count or an ARI, because another engine
    partitions the same latent differently. A callable is a test hook and must
    be named with ``cluster_name``.

    >>> import numpy as np
    >>> rng = np.random.RandomState(0)
    >>> genes = [f"g{i}" for i in range(60)]
    >>> secs = {name: {"x": rng.poisson(2.0, size=(n, 60)).astype("float32"),
    ...                "coords": rng.uniform(0, 400, size=(n, 2)),
    ...                "genes": genes}
    ...         for name, n in (("mouse", 70), ("human", 60))}
    >>> res = stacame(secs, homolog_map={"mouse": genes, "human": genes},
    ...               n_domains=2, n_epochs=5, pretrain_epochs=0, n_hvg=50,
    ...               n_homo=20, hvg_flavor="seurat",
    ...               cluster=lambda z, k: np.zeros(len(z), int),
    ...               cluster_name="test_zeros")
    >>> sorted(res.labels), res.embedding["human"].shape
    (['human', 'mouse'], (60, 30))
    """
    t0 = time.perf_counter()

    # Refuse an unknown engine or an unnamed callable before the joint
    # training budget is spent producing a latent nothing will partition.
    cluster_engine = _clustering.resolve(cluster, name=cluster_name)[1]

    names, table = _read_homolog_map(homolog_map, list(data))
    sections = {k: _unpack(v, spatial_key) for k, v in data.items()}
    if len(sections) < 2:
        raise ToolError(
            "invalid_experiment",
            f"{len(sections)} section(s); this tool aligns at least two",
            fix="pass a dict of two or more sections, or use stagate for one",
        )

    order = tuple(sections)
    homo, spec = _blocks(sections, names, table, n_hvg, n_homo, hvg_flavor,
                         target_sum)
    max_spec = max(v.shape[1] for v in spec.values())
    # One window per species, not two: `STACAME_trainer.py:428` sizes the
    # block as `n_homo + max_spec * n_species`, and every section's specific
    # genes go to its own window by `sp_idx`.
    width = len(homo[order[0]][0]) + max_spec * len(order)
    if width < 4:
        raise ToolError(
            "too_few_shared_genes",
            f"the joint block is {width} columns",
            fix="pass a homolog table with more genes shared by every section",
        )

    merged = {s: _merge_block(homo[s][1], spec[s], max_spec,
                              order.index(s), width)
              for s in order}
    graph = {s: _spatial_graph(sections[s], _per(radius, s))
             for s in order}
    offsets = _offsets(sections, order)

    # ---- pretraining, continuing one network across the sections
    latent, pre_state = {}, None
    for s in order:
        pre_in = np.zeros((sections[s]["counts"].shape[0], len(homo[s][0]) + max_spec),
                          np.float32)
        pre_in[:, :len(homo[s][0])] = homo[s][1]
        pre_in[:, len(homo[s][0]):len(homo[s][0]) + spec[s].shape[1]] = spec[s]
        src, dst = graph[s]
        z, pre_state = _pretrain(pre_in, src, dst, pretrain_epochs, seed,
                                 state=pre_state)
        # standardise per section: conv1 is elu(x @ w1) and every node averages
        # its row with a partner's, so an uncentred latent makes that average
        # offset-dominated (see `docs/tutorials/stacame.md`)
        mu, sd = z.mean(0), z.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        latent[s] = np.ascontiguousarray((z - mu) / sd, np.float32)

    # ---- joint tensors, all stacked in `order`
    merge = np.concatenate([merged[s] for s in order])
    tgt = _prep.reduce_pca(merge, concate_pca_dim, scale=True)
    homo_x = np.concatenate([homo[s][1] for s in order])
    aux_x = _prep.reduce_pca(homo_x, aux_pca_dim, scale=False)
    x = np.concatenate([latent[s] for s in order])

    labels = np.concatenate([
        np.full(sections[s]["counts"].shape[0], i, np.uint32)
        for i, s in enumerate(order)])
    src = np.concatenate([graph[s][0] + offsets[s] for s in order])
    dst = np.concatenate([graph[s][1] + offsets[s] for s in order])
    mnn = _species_triplets(homo_x, labels, order, mnn_k, seed,
                            mnn_pca_dim)
    src, dst = _add_mnn_edges(src, dst, mnn)

    from statools.kernels.stacame_step import JointStep

    batch = min(sections[s]["counts"].shape[0] for s in order)
    step = JointStep(x, aux_x, src, dst, labels, mnn, tri_beta=tri_beta,
                     species_beta=tri_beta * 0.1, mmd_beta=mmd_beta,
                     gan_beta=gan_beta, gan_epoch=gan_epoch,
                     # The tutorial's own call passes `mmd_batch_size` = the
                     # smaller section's spot count (T4's 986; see
                     # `tools/run_l2_stacame.py`), not the upstream default
                     # 2048. The draw is without replacement, so the block
                     # cannot exceed the smallest section anyway.
                     mmd_batch=max(8, batch), seed=seed, tgt_x=tgt,
                     resample_mmd=True)
    for _ in range(int(n_epochs)):
        step.step(update=True, report=False)
    z = np.asarray(step.latent("A"), np.float64)

    out_z, out_l, out_k = {}, {}, {}
    for i, s in enumerate(order):
        rows = labels == i
        lab, part = _clustering.cluster(z[rows], n_domains, cluster,
                                        name=cluster_name)
        out_z[s], out_l[s], out_k[s] = z[rows], lab, part
    # Each section may end on a different count when the engine chose: the
    # sections are different tissues, and one number for both would be the
    # assumption the sweep exists to avoid making.
    recorded_domains = (int(n_domains) if n_domains is not None else
                        {s: int(out_k[s]["n_domains"]) for s in order})
    # Asked for or chosen per section: the same distinction the stagate record
    # makes with its params, kept here in the provenance this tool writes.
    domains_origin = ({} if n_domains is not None else {
        "n_domains_rule": _record.param(
            out_k[order[0]].get("n_domains_rule"),
            "the engine's own account of how it chose the count"),
        "n_domains_resolved": _record.param(
            {s: out_k[s].get("resolved") for s in order},
            "the count the engine settled on, per section"),
    })
    params = {
        "n_domains": _record.param(
            recorded_domains, _record.domains_rule(stacame, n_domains)),
        **domains_origin,
        "n_epochs": _record.param(
            int(n_epochs), _record.rule_for(stacame, "n_epochs", n_epochs)),
        "pretrain_epochs": _record.param(
            int(pretrain_epochs),
            _record.rule_for(stacame, "pretrain_epochs", pretrain_epochs)),
        "n_hvg": _record.param(
            int(n_hvg), _record.rule_for(stacame, "n_hvg", n_hvg)),
        "n_homo": _record.param(
            int(n_homo), _record.rule_for(stacame, "n_homo", n_homo)),
        "hvg_flavor": _record.param(
            hvg_flavor, _record.rule_for(stacame, "hvg_flavor", hvg_flavor)),
        "mnn_k": _record.param(
            int(mnn_k), _record.rule_for(stacame, "mnn_k", mnn_k)),
        "mnn_pca_dim": _record.param(
            int(mnn_pca_dim),
            _record.rule_for(stacame, "mnn_pca_dim", mnn_pca_dim)),
        "tri_beta": _record.param(
            float(tri_beta), _record.rule_for(stacame, "tri_beta", tri_beta)),
        "mmd_beta": _record.param(
            float(mmd_beta), _record.rule_for(stacame, "mmd_beta", mmd_beta)),
        "gan_beta": _record.param(
            float(gan_beta), _record.rule_for(stacame, "gan_beta", gan_beta)),
        "gan_epoch": _record.param(
            int(gan_epoch), _record.rule_for(stacame, "gan_epoch", gan_epoch)),
        "mmd_batch": _record.param(
            max(8, batch),
            "the smallest section's spot count, which is what the tutorial "
            "passes (T4's 986), because the blocks are drawn without "
            "replacement; upstream's own default is 2048"),
        "concate_pca_dim": _record.param(
            int(concate_pca_dim),
            _record.rule_for(stacame, "concate_pca_dim", concate_pca_dim)),
        "aux_pca_dim": _record.param(
            int(aux_pca_dim),
            _record.rule_for(stacame, "aux_pca_dim", aux_pca_dim)),
        "cluster": _record.param(
            cluster_engine,
            "caller-supplied callable" if callable(cluster)
            else _record.rule_for(stacame, "cluster", cluster)),
    }
    provenance = {
        "tool": "stacame",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "sections": {s: sections[s]["state"] for s in order},
        "homolog": {"requested": int(n_homo), "used": len(homo[order[0]][0]),
                    "mnn_pairs": int(mnn[0].size)},
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    record_inputs, record_outputs = {}, {}
    for s in order:
        record_inputs[f"counts.{s}"] = _record.digest(sections[s]["counts"])
        record_inputs[f"coords.{s}"] = _record.digest(sections[s]["coords"])
        record_outputs[f"embedding.{s}"] = _record.digest(out_z[s])
        record_outputs[f"labels.{s}"] = _record.digest(
            np.asarray(out_l[s], np.int64))
    provenance["record"] = _record.build(
        tool="stacame",
        params=params,
        inputs=record_inputs,
        outputs=record_outputs,
        model_inferred=("embedding", "labels"),
        determinism={
            "class": "seed_sensitive",
            "note": "a different seed refits both blocks; the tutorial's mouse "
                    "section averaged ARI 0.7335 over three seeds, and the "
                    "spread between seeds is where a difference belongs",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )
    result = StacameResult(embedding=out_z, labels=out_l,
                           summary={"sections": list(order),
                                    "mnn_pairs": int(mnn[0].size),
                                    "clustering": {s: out_k[s] for s in order}},
                           provenance=provenance)
    written = 0
    for s in order:
        obj = data[s]
        if hasattr(obj, "obsm"):
            obj.obsm["X_stacame"] = out_z[s]
            obj.obs["stacame_domain"] = out_l[s]
            if hasattr(obj, "uns"):
                _state.publish(obj, "stacame", provenance,
                               writes=WRITES, optional=OPTIONAL_WRITES)
            written += 1
    return data if written == len(order) else result


# ---------------------------------------------------------------- inputs
def _unpack(value, spatial_key):
    """``{'counts', 'coords', 'genes', 'state'}`` from either input form."""
    if isinstance(value, dict):
        x = _prep.dense(value["x"]) if "x" in value else None
        coords = value.get("coords")
        genes = value.get("genes")
        if genes is not None:
            genes = np.asarray(genes)
    else:
        layers = getattr(value, "layers", None)
        raw = layers["counts"] if layers is not None and "counts" in layers else value.X
        x = _prep.dense(raw)
        obsm = getattr(value, "obsm", None)
        coords = None if obsm is None or spatial_key not in obsm else \
            np.asarray(obsm[spatial_key], np.float64)[:, :2]
        var = getattr(value, "var_names", None)
        genes = None if var is None else np.asarray(var, str)
    if x is None:
        raise ToolError(
            "invalid_data_type", "a section has no 'x'",
            fix="pass {'x': counts, 'coords': xy} or an AnnData with .X",
        )
    if not np.isfinite(x).all() or x.min() < 0:
        raise ToolError(
            "invalid_data_type", "a section's counts are not finite and "
            "non-negative",
            fix="pass raw counts; normalisation happens inside the tool",
        )
    if coords is None:
        raise ToolError(
            "missing_spatial",
            "a section has no coordinates",
            fix=f"set .obsm['{spatial_key}'] (or the dict's 'coords') to the "
                "spot positions the radius graph is built on",
        )
    return {"counts": x, "coords": np.asarray(coords, np.float64),
            "genes": np.arange(x.shape[1]) if genes is None else genes,
            "state": {"n_spots": int(x.shape[0]), "n_genes": int(x.shape[1]),
                      "row_order": "input"}}


def _read_homolog_map(homolog_map, order):
    """``(column names, rows of gene names)`` from any table form."""
    if isinstance(homolog_map, dict):
        names = list(homolog_map)
        rows = list(zip(*(list(homolog_map[k]) for k in names)))
    elif hasattr(homolog_map, "columns"):          # a DataFrame
        names = [str(c) for c in homolog_map.columns]
        rows = list(homolog_map.itertuples(index=False, name=None))
    else:
        rows = [tuple(r) for r in homolog_map]
        names = list(order)
    if len(rows) and len(rows[0]) != len(names):
        raise ToolError(
            "incompatible_experiment",
            f"the homolog table has {len(rows[0])} columns for "
            f"{len(names)} sections",
            fix="give the table one column per section key, in the same order",
        )
    missing = [n for n in order if n not in names]
    if missing:
        raise ToolError(
            "incompatible_experiment",
            f"the homolog table has no column for {missing}",
            fix=f"add {' / '.join(missing)} as a column of gene names",
        )
    idx = [names.index(n) for n in order]
    return order, [[str(r[j]) for j in idx] for r in rows]


def _blocks(sections, order, table, n_hvg, n_homo, hvg_flavor, target_sum):
    """The shared homolog block and each section's species-specific block."""
    kept = []
    gene_sets = {s: set(sections[s]["genes"]) for s in order}
    for row in table:
        if all(g in gene_sets[s] for s, g in zip(order, row)):
            kept.append(row)
        if len(kept) >= n_homo:
            break
    if len(kept) < 20:
        raise ToolError(
            "too_few_shared_genes",
            f"{len(kept)} homolog genes are present in every section",
            fix="pass a homolog table whose genes are all in these sections, "
                "or fewer sections",
        )
    homo, spec = {}, {}
    for s in order:
        sec = sections[s]
        at = {g: i for i, g in enumerate(sec["genes"])}
        cols = np.array([at[row[order.index(s)]] for row in kept])
        norm = _prep.normalise(sec["counts"], _per(target_sum, s))
        homo[s] = (sec["genes"][cols], np.ascontiguousarray(norm[:, cols]))
        hvg = _prep.select_hvg(sec["counts"], n_hvg, hvg_flavor,
                               _per(target_sum, s))
        spec[s] = np.ascontiguousarray(norm[:, hvg[~np.isin(hvg, cols)]])
        sec["state"].update({"homolog_in_block": int(cols.size),
                             "specific_in_block": int(spec[s].shape[1]),
                             "target_sum": float(_per(target_sum, s))})
    return homo, spec


def _per(value, key):
    """A scalar parameter, or a per-section mapping of one."""
    return value[key] if isinstance(value, dict) else value


def _merge_block(homo_x, spec_x, max_spec, sp_idx, width):
    """``[homolog | own specific | zeros]`` -- `STACAME_trainer.py:429-445`.

    The trainer writes species ``sp_idx`` at
    ``specific_start_col = n_homo_genes + sp_idx * max_specific_genes``. Without
    the ``sp_idx`` offset every species' specific block landed in the same
    window: two species' different genes shared a PCA column, the rest of the
    block stayed identically zero, and ``scale`` then mixed them. The width is
    ``n_homo + max_spec * n_species`` for the same reason -- a literal 2 was
    right only for a two-species run.
    """
    block = np.zeros((homo_x.shape[0], width), np.float32)
    block[:, :homo_x.shape[1]] = homo_x
    start = homo_x.shape[1] + sp_idx * max_spec
    block[:, start:start + spec_x.shape[1]] = spec_x
    return block


def _spatial_graph(section, radius):
    """Directed radius edges **plus every self-loop**, as the trainer reads it.

    ``Cal_Spatial_Net`` prints the radius count before ``G + sp.eye(n)``; the
    model reads the matrix after it. All four GAT layers are
    ``add_self_loops=False``, so without these a node with in-degree 0 has a
    latent of exactly zero and no gradient.
    """
    coords = section["coords"]
    if radius is None:
        radius, _p50 = _graph.require_radius(coords, None)
    src, dst, _median = _graph.radius_edges(coords, float(radius))
    loop = np.arange(coords.shape[0], dtype=np.uint32)
    section["state"]["radius"] = float(radius)
    section["state"]["radius_edges"] = int(src.size)
    return (np.concatenate([src.astype(np.uint32), loop]),
            np.concatenate([dst.astype(np.uint32), loop]))


def _offsets(sections, order):
    out, acc = {}, 0
    for s in order:
        out[s] = acc
        acc += int(sections[s]["counts"].shape[0])
    return out


def _pretrain(x, src, dst, epochs, seed, state=None):
    from statools.kernels.stagate_epoch import Epoch

    ep = Epoch(np.ascontiguousarray(x, np.float32), src, dst, H=HIDDEN,
               L=LATENT, seed=seed, wd=1e-4, lr=1e-3, max_norm=5.0,
               activation="sigmoid")
    if state is not None:
        ep.load_state(state)
    for _ in range(int(epochs)):
        ep.epoch()
    return ep.dev.read("z", (x.shape[0], LATENT), ep.b).astype(np.float32), ep


# ---------------------------------------------------------------- pairing
def _species_triplets(homo_x, labels, order, k, seed, pca_dim=50):
    """Mutual k-NN across sections, in upstream's homolog-PCA space.

    Upstream pairs on ``obsm['homologs']``, which is the 50-component PCA of
    the concatenated homolog matrix when ``if_pca_before_mnn=True`` (both
    tutorials set it). Pairing on the raw block instead put 61,605 three-species
    spots at eight mutual pairs -- the normalized-log block keeps enough
    species-specific offset that almost no pair is mutual. ``pca_dim=0``
    restores the raw-block behaviour, for measuring that difference.

    The search space matters in the other direction too: a PCA of the padded
    merge is two thirds species-specific columns, in which the sections are far
    apart whatever the homolog block says. Pairs are visited in ``order``, as
    upstream's ``iter_comb`` does.
    """
    from itertools import combinations

    from statools.kernels.mnn import mutual

    if int(pca_dim) > 0 and homo_x.shape[1] > int(pca_dim):
        space = _prep.reduce_pca(homo_x, int(pca_dim), scale=False)
    else:
        space = homo_x
    rng = np.random.RandomState(seed)
    idx = {s: np.flatnonzero(labels == i) for i, s in enumerate(order)}
    anchors, positives = [], []
    for a, b in combinations(order, 2):
        pairs = sorted(mutual(space[idx[a]], space[idx[b]], k))
        if not pairs:
            raise ToolError(
                "too_few_shared_genes",
                f"no mutual nearest neighbour between {a!r} and {b!r}",
                fix="raise mnn_k, or check that the homolog block is on the "
                    "same gene scale in both sections",
                retry_with={"mnn_k": k * 5},
            )
        first = np.array([idx[a][i] for i, _ in pairs], np.uint32)
        second = np.array([idx[b][j] for _, j in pairs], np.uint32)
        anchors += [first, second]
        positives += [second, first]
    anchors = np.concatenate(anchors)
    positives = np.concatenate(positives)
    neg = np.where(labels[anchors] == 0,
                   rng.choice(idx[order[0]], anchors.size),
                   rng.choice(idx[order[1]], anchors.size)).astype(np.uint32)
    return (anchors.astype(np.uint32), positives.astype(np.uint32), neg)


def _add_mnn_edges(src, dst, mnn):
    """``if_knn_mnn_graph``: the pairs join the graph, both directions."""
    both_src = np.concatenate([mnn[0], mnn[1]]).astype(np.uint32)
    both_dst = np.concatenate([mnn[1], mnn[0]]).astype(np.uint32)
    return np.concatenate([src, both_src]), np.concatenate([dst, both_dst])
