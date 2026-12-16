"""Run records and reconstruction readouts."""
import inspect
import math
import time

import numpy as np

from statools import _runrecord as _record
from statools import _state
from statools._device import device_name
from statools._numeric import pearson_cols
from statools._version import __version__
from statools.kernels.stadiffuser._pipeline import (
    AE_DROPOUT,
    AE_FEED_FORWARD,
    AE_HIDDEN,
    GRAD_CLIP,
    LATENT,
    LR,
    N_TRAIN_TIMESTEPS,
    NEIGHBORS,
    POS_ENC_ROWS,
    WEIGHT_DECAY,
)

# The upstream commit the vendored, patched source is pinned to
# (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "eb591e8c4a078e59f46a99da641ba1b83e17c8f7"


def _pearson_summary(recon, matrix):
    """The L2 driver's readout: median and IQR of the per-gene Pearson."""
    r = pearson_cols(recon, matrix)
    q = np.nanpercentile(r, [25, 50, 75])
    return {
        "median": float(q[1]),
        "q25": float(q[0]),
        "q75": float(q[2]),
        "n_genes": int(np.isfinite(r).sum()),
        "note": "per-gene Pearson between the reconstruction and the "
                "training matrix; in-sample, not held out. The L2 row's "
                "0.111 (2000 epochs) is read against a PCA(32) ceiling of "
                "0.132, not against 1",
    }


def _radius_rule(stadiffuser, radius) -> str:
    """The radius is the tutorial's Visium cutoff unless the caller changed it."""
    dflt = inspect.signature(stadiffuser).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels"
            if radius == dflt else "caller")


def _epochs_rule(stadiffuser, n_epochs) -> str:
    """The default is the L2 driver's tracer, not the row's 2,000-epoch budget."""
    dflt = inspect.signature(stadiffuser).parameters["n_epochs"].default
    return ("the L2 driver's tracer budget (30); the row's 0.111 is at 2000"
            if n_epochs == dflt else "caller")


def _denoise_rule(stadiffuser, n_steps) -> str:
    dflt = inspect.signature(stadiffuser).parameters["n_denoise_steps"].default
    return ("the L2 driver's measured budget (100 steps)"
            if n_steps == dflt else "caller")


def _sample_rule(stadiffuser, n_steps) -> str:
    dflt = inspect.signature(stadiffuser).parameters["n_sampling_steps"].default
    return ("the tutorial's DDPMScheduler(1000)" if n_steps == dflt else "caller")


def _division_rule(stadiffuser, division) -> str:
    dflt = inspect.signature(stadiffuser).parameters["division"].default
    return ("the tutorial's new_spatial_division=125"
            if division == dflt else "caller")


def _seed_rule(stadiffuser, seed) -> str:
    dflt = inspect.signature(stadiffuser).parameters["seed"].default
    return ("the L2 driver's RandomState(1234)" if seed == dflt else "caller")


def _batch_rule(batch_size) -> str:
    if batch_size is None:
        return ("tool default (unchanged): one step over the whole slice per "
                "epoch, the L2 driver's protocol")
    return (f"caller: NeighborLoader batches of {int(batch_size)} seed spots, "
            f"fanout {NEIGHBORS[0]}/{NEIGHBORS[1]}, one step per sampled "
            "subgraph")


def _params_record(stadiffuser, spatial_key, radius, graph_stats, division, max_code,
                   n_epochs, ae_losses, recon_pearson, n_denoise_steps,
                   denoise_losses, predict_zero, n_sampling_steps, n_hvg,
                   hvg_flavor, selected_hvgs, seed, batch_size, sampler="ddpm") -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence carried next to each budget is what was measured *in this run*,
    not the row's number: a reader can then see whether a changed parameter
    moved the quantity it was supposed to move.
    """
    ae = {"epochs": int(n_epochs),
          "loss_first": round(float(ae_losses[0]), 6),
          "loss_last": round(float(ae_losses[-1]), 6),
          "recon_pearson_median": (None if recon_pearson is None
                                   else round(float(recon_pearson["median"]), 6))}
    dn = {"steps": int(n_denoise_steps),
          "loss_first": round(float(denoise_losses[0]), 6),
          "loss_last": round(float(denoise_losses[-1]), 6),
          "predict_zero": round(float(predict_zero), 6)}
    return {
        "spatial_key": _record.param(
            spatial_key,
            _record.rule_for(stadiffuser, "spatial_key", spatial_key)),
        "radius": _record.param(
            float(radius), _radius_rule(stadiffuser, radius),
            {"edges": int(graph_stats["edges"]),
             "median_degree": float(graph_stats["median_degree"])}),
        "division": _record.param(
            float(division), _division_rule(stadiffuser, division),
            {"max_code": max_code, "pos_enc_rows": POS_ENC_ROWS}),
        "n_epochs": _record.param(int(n_epochs), _epochs_rule(stadiffuser, n_epochs), ae),
        "batch_size": _record.param(
            None if batch_size is None else int(batch_size),
            _batch_rule(batch_size)),
        "n_denoise_steps": _record.param(
            int(n_denoise_steps), _denoise_rule(stadiffuser, n_denoise_steps), dn),
        "n_sampling_steps": _record.param(
            int(n_sampling_steps), _sample_rule(stadiffuser, n_sampling_steps) if sampler == "ddpm" else "DDIM trailing",
            {"schedule": schedule_name(sampler)}),
        "n_hvg": _record.param(
            int(n_hvg), _record.rule_for(stadiffuser, "n_hvg", n_hvg),
            {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(
            hvg_flavor,
            _record.rule_for(stadiffuser, "hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(stadiffuser, seed)),
        "model": _record.param(
            {"autoencoder": {"hidden": [AE_HIDDEN, LATENT],
                             "feed_forward": AE_FEED_FORWARD,
                             "dropout": AE_DROPOUT,
                             "lr": LR, "weight_decay": WEIGHT_DECAY,
                             "grad_clip": GRAD_CLIP},
             "denoiser": {"in_channels": 17, "sample_size": LATENT,
                          "block_out_channels": [32, 32, 64],
                          "lr": LR, "weight_decay": WEIGHT_DECAY,
                          "grad_clip": GRAD_CLIP,
                          "timesteps": N_TRAIN_TIMESTEPS}},
            "the vendors' product configuration (vae.SpaAE, models."
            "SpaUNet1DModel); the L2 driver passes the same optimiser values"),
    }


def schedule_name(sampler):
    return ("DDPMScheduler.set_timesteps" if sampler == "ddpm" else
            "DDIM trailing, eta=1, clipped epsilon recomputed, alpha_final=1")


def report(stadiffuser, sampler, denoiser, conditioning, dev, t0, x, coords, xs, src, degree, median_degree,
        n, k, batch_size, radius_used, n_epochs, ae_losses, denoise_losses,
        n_denoise_steps, predict_zero, n_sampling_steps, seed, spatial_key,
        division, spatial_stats, z_division, n_hvg, hvg_flavor, query,
        latent, recon, sampled_latent, sampled):
    device = device_name(dev)
    pearson = _pearson_summary(recon, xs)
    batch_info = None
    if batch_size is not None:
        batch_info = {
            "seed_spots": int(batch_size),
            "neighbors": list(NEIGHBORS),
            "seed_batches_per_epoch": math.ceil(n / int(batch_size)),
        }
    graph_stats = {
        "radius": float(radius_used),
        "edges": int(src.size),
        "median_degree": float(median_degree),
        "isolated_spots": int((degree == 0).sum()),
        "nn_p50": None,
    }
    summary = {
        "n_spot": n,
        "n_gene": k,
        "n_gene_input": int(x.shape[1]),
        "autoencoder": {
            "epochs": int(n_epochs),
            "loss_first": round(float(ae_losses[0]), 6),
            "loss_last": round(float(ae_losses[-1]), 6),
            "loss_last5_mean": round(float(np.mean(ae_losses[-5:])), 6),
            "latent_shape": [n, LATENT],
            "recon_pearson": pearson,
            "batch": batch_info,
        },
        "denoiser": {
            "steps": int(n_denoise_steps),
            "loss_first": round(float(denoise_losses[0]), 6),
            "loss_last": round(float(denoise_losses[-1]), 6),
            "loss_last5_mean": round(float(np.mean(denoise_losses[-5:])), 6),
            "predict_zero": round(float(predict_zero), 6),
            "timesteps": N_TRAIN_TIMESTEPS,
            "batch": batch_info,
        },
        "sampling": {
            "steps": int(n_sampling_steps),
            "schedule": schedule_name(sampler),
            "initial": "N(0, 1) at every spot",
            "seed": int(seed),
        },
        "graph": graph_stats,
        "spatial": spatial_stats,
        "query": None if query is None else {
            "points": int(query["coords"].shape[0]),
            "graph": query["graph"],
            "spatial": query["spatial"],
            "evidence": query["evidence"],
        },
        "evidence": {
            "input": "measured counts and coordinates; the input is not "
                     "imputed",
            "graph": "measured radius graph on this slice",
            "latent": "model-inferred (SpaAE encoder)",
            "recon": "model-inferred (SpaAE decoder); the Pearson is an "
                     "in-sample reconstruction readout, not a held-out score",
            "sampled_latent": f"model-inferred ({sampler.upper()}, direct SpaAE latent)",
            "sampled": "model-inferred (decoded fresh draw; not a denoised "
                       "copy of the measured spots)",
        },
        "device": device,
    }
    # One ruled table: the record's params are these values with the rules
    # beside them, and ``provenance['params']`` is the same table projected
    # back to its values.
    params = _params_record(
        stadiffuser, spatial_key, radius_used, graph_stats, division,
        spatial_stats.get("max_code"), n_epochs, ae_losses, pearson,
        n_denoise_steps, denoise_losses, predict_zero, n_sampling_steps,
        n_hvg, hvg_flavor, k, seed, batch_size, sampler)
    if denoiser == "mlp256":
        params["model"]["value"]["denoiser"] = {
            "width": 256, "blocks": 4, "spatial": 64, "time": 16, "sample_size": 32,
            "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP, "timesteps": 1000}
        params["model"]["rule"] = "experimental conditional MLP, direct SpaAE latent"
    for name, value in (("denoiser", denoiser), ("conditioning", conditioning)):
        params[name] = _record.param(value, _record.rule_for(stadiffuser, name, value))
    summary["denoiser"].update(model=denoiser, conditioning=conditioning)
    summary["sampling"].update(sampler=sampler, latent_scale="direct")
    params["sampler"] = _record.param(sampler, _record.rule_for(stadiffuser, "sampler", sampler))
    params["z_division"] = _record.param(
        None if z_division is None else float(z_division),
        _record.rule_for(stadiffuser, "z_division", z_division))
    if conditioning == "continuous":
        for key in ("division", "z_division"):
            params[key] = _record.param(params[key]["value"], "unused for continuous conditioning")
    params["generation"] = _record.param(
        {"version": "spaae-direct-v2", "training_seed": int(seed), "sampling_seed": int(seed),
         "latent_scale": "direct", "schedule": schedule_name(sampler)},
        "full in-place draw followed by a separate query draw when requested")
    params["coordinate_frame"] = _record.param(spatial_stats, "fit on training coordinates")
    provenance = {
        "tool": "stadiffuser",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(params),
        "model": params["model"]["value"],
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "graph": graph_stats,
        "spatial": spatial_stats,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    if query is not None:
        provenance["query"] = {
            "points": int(query["coords"].shape[0]),
            "graph": query["graph"],
            "spatial": query["spatial"],
            "evidence": query["evidence"],
        }
    outputs = {
        "latent": _record.digest(latent),
        "recon": _record.digest(recon),
        "sampled_latent": _record.digest(sampled_latent),
        "sampled": _record.digest(sampled),
    }
    inferred = ["latent", "recon", "sampled_latent", "sampled"]
    inputs = {"x": _record.digest(x), "coords": _record.digest(coords)}
    if query is not None:
        inputs["sample_coords"] = _record.digest(query["coords"])
        outputs["query_codes"] = _record.digest(query["codes"])
        outputs["query_latent"] = _record.digest(query["latent"])
        outputs["query_sampled"] = _record.digest(query["sampled"])
        inferred += ["query_latent", "query_sampled"]
    provenance["record"] = _record.build(
        tool="stadiffuser",
        params=params,
        inputs=inputs,
        outputs=outputs,
        device=device,
        model_inferred=tuple(inferred),
        determinism={
            "class": "seed_sensitive",
            "note": "One RandomState(seed) initializes both models and draws training noise. "
                    "Each in-place or query draw restarts from the same seed. Equal-sized "
                    "queries therefore share initial and step noise. Architectures consume "
                    "different numbers of initialization draws.",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    return summary, provenance


#: Every slot this tool writes on the object form; ``publish`` consumes the
#: same table, so the declared contract and the write site cannot disagree.
WRITES = {
    "obsm": {
        "STADIFFUSER": "the (n_spots, 32) sampled latent.",
        "STADIFFUSER_latent": "the (n_spots, 32) autoencoder latent the "
                              "denoiser trained on.",
    },
    "layers": {
        "STADIFFUSER_sampled": "the sampled expression at the input's width; "
                               "columns outside the HVG set are NaN.",
        "STADIFFUSER_recon": "the autoencoder's reconstruction, at the input's "
                             "width with the same NaN rule.",
    },
    "uns": {
        "STADIFFUSER_summary": "both loss traces, the in-sample recon Pearson, "
                               "the graph statistics and the evidence labels.",
        "STADIFFUSER_query": "the fresh latent draw and the decoded expression "
                             "at the query coordinates.",
    },
}

#: An output only some runs write: the query draw exists only when
#: ``sample_coords`` was given.
OPTIONAL_WRITES = {
    "uns": {
        "STADIFFUSER_query": "the fresh latent draw and the decoded expression "
                             "at the query coordinates, with the query graph's "
                             "statistics.",
    },
}

# ---------------------------------------------------------------- write

def _write(adata, latent, sampled_latent, recon, sampled, gene_idx, n_vars,
           summary, provenance, query=None):
    """Write both latents and both matrices, at the input's own width.

    A query draw sits at other coordinates, so it cannot go in ``obsm``/layers
    (which are one row per input spot); it goes to
    ``uns['STADIFFUSER_query']`` with the coordinates it was drawn at.
    """
    adata.obsm["STADIFFUSER"] = np.asarray(sampled_latent, np.float32)
    adata.obsm["STADIFFUSER_latent"] = np.asarray(latent, np.float32)
    for key, matrix in (("STADIFFUSER_sampled", sampled),
                        ("STADIFFUSER_recon", recon)):
        if gene_idx.size == n_vars:
            layer = np.asarray(matrix, np.float32)
        else:
            # The models cover only the selected genes; NaN is the honest
            # marker for "not computed", as in stagate's decoder layer.
            layer = np.full((matrix.shape[0], n_vars), np.nan, np.float32)
            layer[:, gene_idx] = matrix
        adata.layers[key] = layer
    adata.uns["STADIFFUSER_summary"] = summary
    if query is None:
        adata.uns.pop("STADIFFUSER_query", None)
    else:
        adata.uns["STADIFFUSER_query"] = {
            "coords": query["coords"],
            "codes": query["codes"],
            "spatial": query["spatial"],
            "latent": np.asarray(query["latent"], np.float32),
            "sampled": np.asarray(query["sampled"], np.float32),
            "n_hvg": int(gene_idx.size),
            "gene_index": np.asarray(gene_idx, np.int64),
            "graph": query["graph"],
            "evidence": query["evidence"],
        }
    _state.publish(adata, "stadiffuser", provenance, writes=WRITES,
                   optional=OPTIONAL_WRITES)
