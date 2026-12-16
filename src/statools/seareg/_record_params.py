"""The ruled parameter table SEAREG's record carries.

One table: the values with the rule that produced each one. ``provenance``
projects it back to bare values, so a value and its rule cannot drift apart.
"""
from __future__ import annotations

from statools import _runrecord as _record


def _params_record(
    spatial_key,
    n_domains,
    n_domains_requested,
    n_epochs,
    latent_dim,
    lr,
    decay,
    spatial_weight,
    spatial_neighbors,
    radius,
    shards,
    pn_r,
    seed,
    motif,
    cluster,
    cluster_engine,
    domains_origin,
    graph_stats,
    codes,
    slice_key,
    updates_per_epoch,
    gate_permutations,
    refresh,
    negative_refresh,
):
    # Deferred: the entry point imports this module, so the registered function
    # (whose signature the rules read) is looked up at call time.
    from statools.seareg import seareg

    params = {
        "spatial_key": _record.param(
            spatial_key,
            _record.rule_for(seareg, "spatial_key", spatial_key)),
        "n_domains": _record.param(
            int(n_domains), _record.domains_rule(seareg, n_domains_requested),
            evidence=(domains_origin or None)),
        "n_epochs": _record.param(
            int(n_epochs), _record.rule_for(seareg, "n_epochs", n_epochs)),
        "latent_dim": _record.param(
            int(latent_dim),
            _record.rule_for(seareg, "latent_dim", latent_dim)),
        "lr": _record.param(float(lr), _record.rule_for(seareg, "lr", lr)),
        "decay": _record.param(
            float(decay), _record.rule_for(seareg, "decay", decay)),
        "spatial_weight": _record.param(
            float(spatial_weight),
            _record.rule_for(seareg, "spatial_weight", spatial_weight)),
        "spatial_neighbors": _record.param(
            int(spatial_neighbors),
            _record.rule_for(seareg, "spatial_neighbors", spatial_neighbors)),
        "radius": _record.param(
            graph_stats.get("radius"),
            "caller" if radius is not None else
            "derived from this slice (spatial_neighbors x its smallest "
            "nearest-neighbour distance)"),
        "shards": _record.param(
            int(shards), _record.rule_for(seareg, "shards", shards)),
        "negative_refresh": _record.param(
            refresh, _record.rule_for(seareg, "negative_refresh", negative_refresh)),
        "pn_r": _record.param(
            int(pn_r), _record.rule_for(seareg, "pn_r", pn_r)),
        "seed": _record.param(
            int(seed), _record.rule_for(seareg, "seed", seed)),
        "motifs": _record.param(
            motif is not None,
            "caller supplied a peak x motif matrix" if motif is not None
            else "tool default (unchanged): no motif term"),
        "cluster": _record.param(
            cluster_engine,
            "caller-supplied callable" if callable(cluster)
            else _record.rule_for(seareg, "cluster", cluster)),
    }
    if codes is not None:
        params.update({
            "slice_key": _record.param(
                slice_key, _record.rule_for(seareg, "slice_key", slice_key)),
            "updates_per_epoch": _record.param(
                int(updates_per_epoch),
                _record.rule_for(seareg, "updates_per_epoch",
                                 updates_per_epoch)),
            "gate_permutations": _record.param(
                int(gate_permutations),
                _record.rule_for(seareg, "gate_permutations",
                                 gate_permutations)),
        })
    return params
