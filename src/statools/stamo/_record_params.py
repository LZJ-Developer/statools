"""The ruled parameter table STAMO's record carries."""
from __future__ import annotations

import inspect

from statools import _runrecord as _record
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
)


def _budget_rule(name, value, what) -> str:
    """A budget the driver fixed, and what running one stage changes about it."""
    # Deferred: the entry point imports this module.
    from statools.stamo import stamo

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
                   latent_dim, batch_size, skip_unimodal, seed,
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
    # Deferred: the entry point imports this module.
    from statools.stamo import stamo

    return {
        "modalities": _record.param(
            list(attrs["names"]),
            "the caller's mapping order; every modality is on the same spots"),
        "spatial_key": _record.param(
            attrs["spatial_key"],
            _record.rule_for(stamo, "spatial_key", attrs["spatial_key"])),
        "rep_key": _record.param(
            attrs["rep_key"],
            "tool default (unchanged)" if attrs["rep_key"] ==
            inspect.signature(stamo).parameters["rep_key"].default else "caller"),
        "n_domains": _record.param(
            int(n_domains),
            # STAMO's default is not a tutorial count: the tutorial clusters
            # with leiden at 1.3 and names no G. Saying "the tutorial's count"
            # here would be the one thing the record exists to prevent.
            ("the driver's 7; the tutorial clusters with leiden at 1.3 and "
             "fixes no count, so 7 is a choice and not a published ARI"
             if n_domains == inspect.signature(stamo)
             .parameters["n_domains"].default else "caller"),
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
        "batch_size": _record.param(
            int(batch_size),
            _budget_rule("batch_size", batch_size, "spot minibatch"),
            evidence=({"steps": attrs["steps"]}
                      if attrs.get("steps") is not None else None)),
        "skip_unimodal_clustering": _record.param(
            bool(skip_unimodal),
            _record.rule_for(stamo, "skip_unimodal_clustering", skip_unimodal),
            evidence=({"own_partitions": attrs["own_partitions"]}
                      if attrs.get("own_partitions") is not None else None)),
        "seed": _record.param(int(seed), _record.rule_for(stamo, "seed", seed)),
        "cluster": _record.param(
            cluster_engine, cluster_rule,
            evidence=({"domains": attrs["domains"]}
                      if attrs.get("domains") else None)),
        "guidance": _record.param(
            guidance_info,
            "rank-paired cross-modality edges (rank adjacency, not genomics)"
            if guidance_info["source"] == "rank-paired"
            else "caller-supplied edges"),
        "spatial_negatives": _record.param(
            "undirected_non_edges_v1",
            "symmetric decoder: exclude self and both directions of each edge; "
            "sample with replacement, positive term only on complete graphs"),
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


