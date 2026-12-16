"""STADiffuser public API. See PORTING.md for protocol and validation scope."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np

from statools import _state
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._stadiffuser_input import _build_graph, _prepare, _read_input, encode, prepare_query
from statools._stadiffuser_report import report
from statools.errors import ToolError
from statools.kernels.stadiffuser._pipeline import (
    AE_DROPOUT,
    AE_FEED_FORWARD,
    AE_HIDDEN,
    DIVISION,
    GRAD_CLIP,
    LATENT,
    LR,
    RADIUS,
    WEIGHT_DECAY,
    _sample,
    _train_autoencoder,
    _train_denoiser,
)


@dataclass
class StadiffuserResult:
    """What the array form returns: both latents, both matrices, the record.

    ``latent`` is the autoencoder's (n, 32) training latent, ``recon`` its
    (n, n_hvg) reconstruction. ``sampled_latent`` is the sampler's (n, 32) draw
    and ``sampled`` is that latent decoded to (n, n_hvg) expression; both are
    model-inferred. ``gene_index`` are the input's column positions for the
    selected HVGs, so a caller can put the matrices back on the input's width.
    """

    latent: np.ndarray | None
    sampled_latent: np.ndarray | None
    recon: np.ndarray | None
    sampled: np.ndarray | None
    gene_index: np.ndarray
    summary: dict
    provenance: dict
    # only when ``sample_coords`` was given: the draw at those coordinates,
    # with the graph those coordinates make. ``None`` means no query was run.
    query: dict | None = None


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

RESULT = StadiffuserResult


@tool
def stadiffuser(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2, or n x 3 for a stack), and optionally "
                    "'genes'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates, in the slice's own "
                    "coordinate units. Two columns (x/y) or three (x/y/z, the "
                    "third being the section's z) are read; more are refused.")] = "spatial",
    radius: Annotated[int, Param(
        description="Radius-graph cutoff in coordinate units. The default is "
                    "the tutorial's rad_cutoff=150 on Visium pixels, where the "
                    "L2 run's graph is edge-for-edge identical to the "
                    "tutorial's uns['spatial_net']; on another platform 150 may "
                    "be the wrong unit and the graph is refused with a radius "
                    "measured on this slice instead.",
        ge=1, le=1000, unit="coordinate units",
        basis={"kind": "scale", "from": "nn_p50", "factor": [1.1, 3],
               "aim": [1.5, 2.5]})] = RADIUS,
    n_epochs: Annotated[int, Param(
        description="Autoencoder epochs. The default is the L2 driver's "
                    "tracer (30), whose measured reconstruction is 0.005; the "
                    "row's 0.111 is at 2,000 epochs, so raise this for a "
                    "usable latent rather than reading the default as a "
                    "quality number.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stadiffuser.py: 30 epochs is its default; at 2,000 "
             "the port's median per-gene recon Pearson is 0.111 against the "
             "authors' 0.100 and a PCA(32) ceiling of 0.132"),
            "stadiffuser/cli.py --autoencoder-max-epochs defaults to 500"]})] = 30,
    batch_size: Annotated[int | None, Param(
        description="Seed spots per training batch. None runs one step over "
                    "the whole slice per epoch, the L2 driver's protocol and "
                    "the setting the 0.111 reconstruction row was measured "
                    "with. An int follows the authors' NeighborLoader: each "
                    "epoch walks the slice once in batches of this many seed "
                    "spots, each seed followed by up to 5 then 3 incoming "
                    "neighbours, one step per sampled subgraph and a cosine "
                    "learning-rate schedule over the epochs. The authors' "
                    "cli default is 64.",
        ge=1, le=100000)] = None,
    n_denoise_steps: Annotated[int, Param(
        description="Training batches for the denoiser, one batch per step "
                    "(full or neighbor batch). 100 is the L2 driver's measured budget; the "
                    "authors' cli runs 1,000 epochs of NeighborLoader batches.",
        ge=1, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stadiffuser.py measured loss 1.3336 -> 0.2793 in "
             "100 steps, against a predict-zero score of ~1.003"),
            "stadiffuser/cli.py --denoiser-max-epochs defaults to 1000"]})] = 100,
    denoiser: Annotated[str, Param(
        description="Original U-Net or experimental four-block conditional MLP.",
        choices=("unet", "mlp256"))] = "unet",
    conditioning: Annotated[str, Param(
        description="Quantized training frame or MLP-only continuous XY(Z) scaled "
                    "by training ranges. Continuous ignores divisors.",
        choices=("quantized", "continuous"))] = "quantized",
    sampler: Annotated[str, Param(
        description="DDPM uses leading steps. Experimental DDIM uses a trailing grid, "
                    "eta=1 and epsilon recomputed after clipping.",
        choices=("ddpm", "ddim"))] = "ddpm",
    n_sampling_steps: Annotated[int, Param(
        description="Reverse steps used to sample the latent. 1000 is the "
                    "tutorial's DDPM default. Short DDPM calls "
                    "set_timesteps, which applies the denoiser at larger jumps "
                    "than it was trained for, so it is a different trajectory "
                    "rather than a prefix of the 1000-step one.",
        ge=10, le=1000,
        basis={"kind": "claim", "evidence": [
            ("DDPMScheduler(num_train_timesteps=1000) is the tutorial's "
             "scheduler, and pipeline.simulate iterates its timesteps"),
            ("kernels/stadiffuser/ set_timesteps: 1000 // n, descending")]})] = 1000,
    n_hvg: Annotated[int, Param(
        description="Genes the autoencoder, the denoiser and the sampled "
                    "matrix cover; clamped to the input's gene count. Columns "
                    "outside this set are not modelled.",
        ge=500, le=10000,
        basis={"kind": "claim", "evidence": [
            ("the tutorial h5ad already carries 3,000 HVGs; "
             "tools/run_l2_stadiffuser.py prepares 3,000 with "
             "stagate._prepare(..., 'seurat')"),
            "the L2 row's 0.111 is a 3,000-gene number"]})] = 3000,
    hvg_flavor: Annotated[str, Param(
        description="'seurat' ranks normalised variance and needs only numpy; "
                    "'seurat_v3' ranks raw counts with scanpy's LOESS and needs "
                    "statools[prep]. The L2 row was measured with 'seurat'.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stadiffuser.py calls _prepare(..., 'seurat')",
            "the tutorial's h5ad arrives already subset to 3,000 HVGs"]})] = "seurat",
    division: Annotated[float, Param(
        description="Divisor that turns coordinates into the denoiser's "
                    "positional codes: q = round((coord - per-axis min) / "
                    "division), which must stay inside the 1000-row table. The "
                    "default is the tutorial's value on Visium pixels; another "
                    "unit is refused with a division measured on this slice.",
        ge=1.0, le=10000.0, unit="coordinate units",
        basis={"kind": "claim", "evidence": [
            ("stadiffuser/cli.py --new-spatial-division defaults to 125"),
            ("tools/run_l2_stadiffuser.py quantizes with division 125 and "
             "prints the largest code against pos_enc's 1000 rows")]})] = DIVISION,
    z_division: Annotated[float | None, Param(
        description="Divisor for the third coordinate of a 3-D stack; None "
                    "uses `division` for every axis. Upstream's 3-D card "
                    "takes a separate --new-spatial-z-division because the "
                    "section spacing is not the pixel spacing.",
        ge=1.0, le=10000.0, unit="coordinate units",
        basis={"kind": "claim", "evidence": [
            ("stadiffuser/cli.py --new-spatial-z-division is read only when "
             "--denoiser-3d is on, and quantize_coordination applies it to "
             "the third axis alone")]})] = None,
    sample_coords: Annotated[Any | None, Param(
        description="Coordinates to draw at with the trained models -- an "
                    "(m x 2) or (m x 3) array in the same frame as the input, "
                    "e.g. a new slice, a grid, or an oblique section's points. "
                    "None samples at the input's own spots. Upstream's "
                    "pipeline.simulate takes spatial_coord the same way.")] = None,
    frozen_bundle: Annotated[str | None, Param(
        description="Trusted sealed E0 w1_300-scaled or E5 e5-scaled run directory. "
                    "Query only. Specify mlp256 and continuous.")] = None,
    source_sha256: Annotated[str | None, Param(
        description="SHA-256 of the registered source file bound to the frozen model.")] = None,
    query_ids: Annotated[Any | None, Param(
        description="Unique integer or string identifiers in frozen sample_coords row order.")] = None,
    seed: Annotated[int, Param(
        description="Seed for the autoencoder weights, the denoiser weights, "
                    "the training noise draws and the sampling noise; same-seed "
                    "runs repeat on this device path.",
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stadiffuser.py constructs RandomState(1234) and uses "
             "it for both halves")]})] = 1234,
) -> Any:
    """Simulate a fresh spatial slice with a graph autoencoder and coordinate-conditioned diffusion.

    Use when
        - The user asks to simulate another slice of the same tissue at the
          same coordinates: the denoiser samples a latent per spot and the
          autoencoder decodes it into expression.
        - The user wants the autoencoder's latent and reconstruction alongside
          the generated slice, and the denoiser's noise-prediction loss, to
          judge whether either half trained.
        - The user asks whether a generator is merely a coordinate lookup: the
          real latent is returned next to the sampled one for that comparison.
        - The user wants a draw at coordinates the models did not see -- a new
          slice, a denser grid, an oblique section through a stack: pass
          ``sample_coords``. Training and query share one origin and axis
          scales. Use commensurate XYZ units for the radius graph. The default
          uses sinusoidal codes. Experimental mlp256 supports continuous
          coordinates and either sampler. Both models use direct SpaAE latents.
        - For a trusted frozen T4 bundle, pass frozen_bundle, source_sha256,
          query_ids and sample_coords in registered XYZ. Use denoiser="mlp256",
          conditioning="continuous", sampler="ddim", n_sampling_steps=100.
          E0 requires one dense section. E5 supports individual points or paths.
          Pass {} as the result container or an AnnData object. Only the query,
          summary and record are produced. Previous training slots are removed.
          Keep ordered IDs, source panel order and model-inferred evidence.
    Not for
        - Applying a frozen model to another dataset or coordinate system.
        - Denoising the measured spots: the sample is a fresh draw at the input
          coordinates, not a cleaned copy of the input; use stage's recovery
          mode for denoised expression at the measured spots.
        - Domain detection or cell typing: no clustering runs here, so there is
          no ``n_domains`` and no ARI; use stagate or stamarker for domains.
        - Spatially variable genes: use stavag, which tests genes against
          coordinates and reports a p-value.
        - For graph decoders, a section far larger than 3,431 spots: the autoencoder's attention
          is still dense over spots (n x n buffers), so memory grows
          quadratically even with neighbor batches during training.
        - Isolated query points with graph decoders. E5 accepts an isolated point.
          For graph decoders provide a graph with median degree 2 to 30
          and no isolated points. Predictions depend on the query neighborhood.
    Writes
        Frozen queries write only the three uns entries below.
        - ``data.obsm['STADIFFUSER']``: the ``(n_spots, 32)`` sampled latent.
        - ``data.obsm['STADIFFUSER_latent']``: the ``(n_spots, 32)``
          autoencoder latent the denoiser trained on.
        - ``data.layers['STADIFFUSER_sampled']``: the sampled expression at the
          input's width; columns outside the selected HVG set are NaN, because
          the models cover only that set. This is a fresh draw, not a denoised
          copy of ``data.X``.
        - ``data.layers['STADIFFUSER_recon']``: the autoencoder's
          reconstruction, at the input's width with the same NaN rule.
        - ``data.uns['STADIFFUSER_summary']``: the same summary the array form
          returns -- both loss traces, the in-sample recon Pearson, the graph
          statistics and what is model-inferred.
        - ``data.uns['STADIFFUSER_query']`` (only when ``sample_coords`` is
          given): the coordinates, the fresh latent draw and the decoded
          expression at those points, with the query graph's statistics. It
          is a draw, not measured expression at those points.
        - ``data.uns['statools']``: the provenance and the run record.
        The array form returns the same arrays in a :class:`StadiffuserResult`.

    Measured facts, and what is not claimed
        On DLPFC 151676 (3,431 spots x 3,000 genes) at radius 150 the port's
        graph is edge-for-edge identical to the tutorial's
        ``uns['spatial_net']``: 23,397 directed edges including self-loops. At
        2,000 autoencoder epochs the median per-gene reconstruction Pearson is
        0.111 against the authors' own model at 0.100 and a PCA(32) ceiling of
        0.132 (the best linear decoder of the authors' latent is 0.123); at the
        default 30 epochs it is 0.005 against the authors' 0.003. The denoiser's
        loss falls 1.3336 -> 0.2793 in 100 steps against a predict-zero score of
        ~1.003. The tutorial prints no reconstruction or sample-quality number
        -- it shows a denoised map and a Pearson violin -- so this entry reports
        an in-sample reconstruction readout and the training losses. It does not claim
        a held-out, denoising, ARI or tissue-comparison score for the sample.

    The measured matrix is log-normalised and cut to 3,000 HVGs, while the
    authors' ``cli.py`` feeds the h5ad's raw counts to the autoencoder (0.057
    against 0.111 at 2,000 epochs). The autoencoder is trained without dropout,
    where upstream draws a mask per batch; the denoiser sees the autoencoder's
    latent directly, where upstream min-max normalises it to [-1, 1] and
    denormalises after sampling; and every step sees all spots through one
    fixed graph, where upstream uses ``NeighborLoader`` mini-batches.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    >>> rng = np.random.RandomState(0)
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :30] += 3.0
    >>> res = stadiffuser({"x": x, "coords": coords}, n_epochs=10,
    ...                   n_hvg=500, n_denoise_steps=2, n_sampling_steps=10)
    >>> res.latent.shape, res.sampled.shape, res.gene_index.size
    ((120, 32), (120, 300), 300)
    >>> res.provenance["tool"], res.provenance["seed"]
    ('stadiffuser', 1234)
    """
    t0 = time.perf_counter()
    if denoiser not in ("unet", "mlp256") or conditioning not in ("quantized", "continuous") or (
            conditioning == "continuous" and denoiser != "mlp256"):
        raise ToolError("invalid_experiment", "unsupported denoiser and conditioning",
                        fix="choose quantized for unet, or use mlp256 for continuous")
    if (sampler not in ("ddpm", "ddim") or not isinstance(n_sampling_steps, (int, np.integer))
            or not 10 <= n_sampling_steps <= 1000):
        raise ToolError("invalid_experiment", "invalid reverse schedule",
                        fix="choose ddpm or ddim with 10 to 1000 reverse steps")

    if frozen_bundle is not None:
        from statools._stadiffuser_frozen import run
        if (denoiser != "mlp256" or conditioning != "continuous"
                or (radius, n_epochs, batch_size, n_denoise_steps, n_hvg, hvg_flavor,
                    division, z_division, spatial_key) !=
                   (RADIUS, 30, None, 100, 3000, "seurat", DIVISION, None, "spatial")):
            raise ToolError("invalid_experiment", "incompatible frozen configuration",
                            fix="select mlp256 and continuous and omit training options")
        return run(data, frozen_bundle, source_sha256, query_ids, sample_coords, seed,
                   n_sampling_steps, sampler, StadiffuserResult, WRITES)
    if source_sha256 is not None or query_ids is not None:
        raise ToolError("invalid_experiment", "query metadata without a frozen model",
                        fix="pass frozen_bundle or omit the frozen query metadata")

    # Validate the two scale parameters before any device work: a bad divisor
    # is cheaper to refuse than to discover after the autoencoder has trained.
    if any(not isinstance(v, (float, int, np.floating, np.integer))
           or not np.isfinite(v) or v <= 0
           for v in ([division] if z_division is None else [division, z_division])):
        raise ToolError(
            "coordinate_frame_mismatch",
            f"division={division!r}, z_division={z_division!r}; need a positive, "
            "finite divisor",
            fix="pass division=125, the tutorial's Visium-pixel value",
            retry_with={"division": DIVISION, "z_division": None},
        )
    if radius is None or int(radius) < 1:
        raise ToolError(
            "implausible_radius", f"radius={radius!r} is not positive",
            fix="pass radius=150, the tutorial's Visium-pixel value",
            retry_with={"radius": RADIUS},
        )

    x, coords, target, n_vars, _gene_names = _read_input(data, spatial_key)
    n = int(x.shape[0])

    radius_used = int(radius)
    q, spatial_stats = encode(coords, float(division), z_division, conditioning)
    if sample_coords is not None:
        qc, codes_q, spatial_q, src_q, dst_q, med_q = prepare_query(
            sample_coords, coords, division, z_division, conditioning, spatial_stats, radius_used)
        m = len(qc)

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = int(gene_idx.size)

    src, dst, degree, median_degree = _build_graph(coords, radius_used)

    from statools.kernels.core import Device
    from statools.kernels.stadiffuser import Autoencoder, Simulate
    dev = Device()
    rng = np.random.RandomState(int(seed))

    ae, latent, recon, ae_losses, w_ae = _train_autoencoder(
        dev, xs, src, dst, rng, int(n_epochs), batch_size)
    ae_retry = {"n_epochs": 10} if int(n_epochs) > 10 else None
    require_finite(latent, "the autoencoder latent", retry_with=ae_retry)
    require_finite(recon, "the autoencoder reconstruction", retry_with=ae_retry)

    train, denoise_losses, predict_zero, w_dn = _train_denoiser(
        dev, latent, q, rng, int(n_denoise_steps), batch_size, src, dst, denoiser)
    sampled_latent = _sample(train, n, int(seed), int(n_sampling_steps), sampler)
    require_finite(
        sampled_latent, "the sampled latent",
        fix="the sampler diverged; re-run with another seed",
        retry_with={"seed": int(seed) + 1})
    sampled = np.asarray(ae.decode(sampled_latent), np.float32)
    require_finite(
        sampled, "the decoded sample",
        fix="the decoder produced non-finite values from the sampled latent; "
            "re-run with another seed",
        retry_with={"seed": int(seed) + 1})

    # A draw at coordinates the models never trained on: upstream's
    # ``simulate(spatial_coord=...)`` path. The weights are the trained ones;
    # only the positional codes, the query graph and the buffers are new.
    query = None
    if sample_coords is not None:
        if denoiser == "mlp256":
            from statools.kernels.stadiffuser._mlp import MLPSample as Simulate
        tq = Simulate(dev, m, w_dn, codes_q, shared=train.shared_buffers())
        query_latent = _sample(tq, m, int(seed), int(n_sampling_steps), sampler)
        require_finite(
            query_latent, "the sampled latent at the query coordinates",
            fix="the sampler diverged; re-run with another seed",
            retry_with={"seed": int(seed) + 1})
        ae_q = Autoencoder(dev, m, w_ae, src_q, dst_q, shared=ae.shared_buffers(),
                           H=AE_HIDDEN, L=LATENT, F=AE_FEED_FORWARD,
                           drop=AE_DROPOUT, lr=LR, wd=WEIGHT_DECAY,
                           max_norm=GRAD_CLIP)
        query_sampled = np.asarray(ae_q.decode(query_latent), np.float32)
        require_finite(
            query_sampled, "the decoded sample at the query coordinates",
            fix="the decoder produced non-finite values; re-run with another "
                "seed",
            retry_with={"seed": int(seed) + 1})
        query = {
            "coords": qc.copy(),
            "codes": codes_q.astype(np.int32 if conditioning == "quantized" else np.float32),
            "latent": query_latent,
            "sampled": query_sampled,
            "graph": {"edges": int(src_q.size),
                      "median_degree": float(med_q)},
            "spatial": spatial_q,
            "evidence": f"model-inferred: a fresh {sampler.upper()} draw at these "
                        "coordinates, decoded by the trained autoencoder.",
        }

    summary, provenance = report(stadiffuser, sampler, denoiser, conditioning, dev, t0, x, coords, xs, src, degree, median_degree,
        n, k, batch_size, radius_used, n_epochs, ae_losses, denoise_losses,
        n_denoise_steps, predict_zero, n_sampling_steps, seed, spatial_key,
        division, spatial_stats, z_division, n_hvg, hvg_flavor, query,
        latent, recon, sampled_latent, sampled)
    if target is None:  # the array form
        return StadiffuserResult(
            latent=latent, sampled_latent=sampled_latent, recon=recon,
            sampled=sampled, gene_index=gene_idx, summary=summary,
            provenance=provenance, query=query)
    _write(target, latent, sampled_latent, recon, sampled, gene_idx, n_vars,
           summary, provenance, query)
    return target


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
