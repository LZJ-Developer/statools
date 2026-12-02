"""STADiffuser as a public entry point: an autoencoder, a DDPM, a sampled slice.

The authors' pipeline is two models and one loop:

1. a graph autoencoder (``vae.SpaAE``, ``gat_dim=[512, 32]``) reconstructs the
   expression matrix from a 32-d latent, one forward/backward/AdamW step per
   batch;
2. a coordinate-conditioned DDPM denoiser (``SpaUNet1DModel``, 17 input
   channels: one latent channel plus 16 Fourier timestep channels) learns to
   predict the noise added to that latent at a quantised spatial code;
3. ``pipeline.simulate`` starts from N(0, 1) at every spot, runs the 1000-step
   schedule, and decodes the sampled latent with the autoencoder. The result is
   a *fresh draw* at the input coordinates, not a denoised copy of the measured
   spots.

This module is the host side the L2 driver did by hand for one fixed case: read
counts + coordinates, prepare the matrix, build the radius graph, quantise the
coordinates for the denoiser's positional table, train both halves, sample, and
decode. The kernels are ``kernels/stadiffuser.py``; their diff test is
``tests/check_stadiffuser.py``.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stadiffuser.py``)
-----------------------------------------------------------------------
On DLPFC 151676 (3,431 spots x 3,000 genes) at radius 150 this port's graph is
edge-for-edge identical to the tutorial's ``uns['spatial_net']`` (23,397
directed edges including self-loops). At 2,000 autoencoder epochs the port's
median per-gene reconstruction Pearson is 0.111 against the authors' own
``SpaAE`` at 0.100; PCA(32) on the same matrix tops out at 0.132 and the best
linear decoder of the authors' latent reaches 0.123, so the number is bounded
by the 32-d bottleneck, not by training. At 30 epochs it is 0.005 (authors
0.003), which is why 30 is a tracer budget and the 0.111 row is at 2,000. The
denoiser's noise-prediction loss falls 1.3336 -> 0.2793 in 100 steps against a
predict-zero score of ~1.003.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The T1 notebook prints no reconstruction or sample-quality number; it shows a
denoised expression map and a Pearson violin. This tool reports the training
losses, an *in-sample* per-gene reconstruction Pearson, and the graph
statistics. It does not report a held-out score, an ARI, a denoising score for
the sampled slice, or a comparison with the measured tissue. The sample is a
fresh draw and is labelled model-inferred in ``summary['evidence']``.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* the measured matrix is library-size normalised, log1p'd and cut to 3,000
  HVGs, while the authors' ``cli.py`` feeds the h5ad's raw counts to the
  autoencoder (0.057 against 0.111 at 2,000 epochs on the same slice);
* the autoencoder is trained without dropout (the L2 driver's all-ones mask),
  where upstream ``train_autoencoder`` draws a fresh mask per batch;
* the denoiser is trained on the autoencoder's latent directly; upstream
  min-max normalises it to [-1, 1] before training and denormalises after
  sampling (``utils.MinMaxNormalize``), and that normalisation is not in the
  measured protocol;
* every step sees all spots through one fixed graph and one fixed coordinate
  table unless ``batch_size`` is set; that None default is the L2 driver's
  protocol and the setting the 0.111 row was measured with. ``batch_size``
  follows upstream's ``NeighborLoader`` (``num_neighbors=[5, 3]``, one step per
  sampled subgraph, cosine-annealed learning rate over the epochs), but the
  seed order and neighbour draws come from numpy's RNG, not torch's, so the
  batches are the same protocol and not the same draws;
* the sampler can draw at new coordinates (``sample_coords``) by building a
  second graph and positional table from the trained weights, which is the
  ``simulate`` path's degree of freedom;
* three-column coordinates use upstream's ``sinusoidal3d`` split (10/10/12
  channels at 32, ``modules.SpatialEncoding3D``) and its separate z divisor
  (``cli.py --new-spatial-z-division``). Both are transcribed from the source;
  no torch run of the 3-D card was scored against this port;
* the budget defaults are the L2 driver's (30 autoencoder epochs, 100 denoiser
  steps), not the authors' ``cli.py`` defaults (500 and 1,000).

Two input forms, one result, as in every other entry point: an AnnData-like
object is written in place and returned, a dict of arrays returns a
:class:`StadiffuserResult`. There is no ``n_domains``: this tool does not
cluster, so no domain count or ARI is part of its contract.
"""
from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _graph, _state
from statools import _runrecord as _record
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The authors' product configuration (vae.py:12-74, models.py:286-311):
# SpaAE gat_dim=[512, 32], block_out_dims=[32, 32], dropout 0.1 on the first
# in-GAT and last out-GAT; the UNet has sample_size 32.
LATENT = 32
AE_HIDDEN = 512
AE_FEED_FORWARD = 128
AE_DROPOUT = 0.1
# train_autoencoder / train_denoiser: AdamW lr 1e-4, weight_decay 1e-6,
# clip_grad_norm_(5). The L2 driver passes exactly these to both halves.
LR = 1e-4
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 5.0
TARGET_SUM = 1e4

# DDPMScheduler(num_train_timesteps=1000); the sampler's positional table has
# 1000 rows, indexed by the quantised coordinate.
N_TRAIN_TIMESTEPS = 1000
POS_ENC_ROWS = 1000
# The tutorial's new_spatial_division: q = round((coord - min(axis)) / division).
DIVISION = 125.0
# The tutorial's rad_cutoff on Visium pixels; the L2 driver measured 150.
RADIUS = 150
# The authors' NeighborLoader fanout (scripts/main.py:218, 321; dataset.py:60):
# five in-neighbours at the first hop, three at the second.
NEIGHBORS = (5, 3)
# --autoencoder-batch-size / --denoiser-batch-size defaults (cli.py:162, 182).
BATCH_SIZE = 64

# The upstream commit the vendored, patched source is pinned to
# (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "eb591e8c4a078e59f46a99da641ba1b83e17c8f7"


@dataclass
class StadiffuserResult:
    """What the array form returns: both latents, both matrices, the record.

    ``latent`` is the autoencoder's (n, 32) training latent, ``recon`` its
    (n, n_hvg) reconstruction. ``sampled_latent`` is the DDPM's (n, 32) draw
    and ``sampled`` is that latent decoded to (n, n_hvg) expression; both are
    model-inferred. ``gene_index`` are the input's column positions for the
    selected HVGs, so a caller can put the matrices back on the input's width.
    """

    latent: np.ndarray
    sampled_latent: np.ndarray
    recon: np.ndarray
    sampled: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict
    # only when ``sample_coords`` was given: the draw at those coordinates,
    # with the graph those coordinates make. ``None`` means no query was run.
    query: dict | None = None


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stadiffuser).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _radius_rule(radius) -> str:
    """The radius is the tutorial's Visium cutoff unless the caller changed it."""
    dflt = inspect.signature(stadiffuser).parameters["radius"].default
    return ("the tutorial's rad_cutoff=150 on Visium pixels"
            if radius == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """The default is the L2 driver's tracer, not the row's 2,000-epoch budget."""
    dflt = inspect.signature(stadiffuser).parameters["n_epochs"].default
    return ("the L2 driver's tracer budget (30); the row's 0.111 is at 2000"
            if n_epochs == dflt else "caller")


def _denoise_rule(n_steps) -> str:
    dflt = inspect.signature(stadiffuser).parameters["n_denoise_steps"].default
    return ("the L2 driver's measured budget (100 steps)"
            if n_steps == dflt else "caller")


def _sample_rule(n_steps) -> str:
    dflt = inspect.signature(stadiffuser).parameters["n_sampling_steps"].default
    return ("the tutorial's DDPMScheduler(1000)" if n_steps == dflt else "caller")


def _division_rule(division) -> str:
    dflt = inspect.signature(stadiffuser).parameters["division"].default
    return ("the tutorial's new_spatial_division=125"
            if division == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(stadiffuser).parameters["seed"].default
    return ("the L2 driver's RandomState(1234)" if seed == dflt else "caller")


def _batch_rule(batch_size) -> str:
    if batch_size is None:
        return ("tool default (unchanged): one step over the whole slice per "
                "epoch, the L2 driver's protocol")
    return (f"caller: NeighborLoader batches of {int(batch_size)} seed spots, "
            f"fanout {NEIGHBORS[0]}/{NEIGHBORS[1]}, one step per sampled "
            "subgraph")


def _params_record(spatial_key, radius, graph_stats, division, max_code,
                   n_epochs, ae_losses, recon_pearson, n_denoise_steps,
                   denoise_losses, predict_zero, n_sampling_steps, n_hvg,
                   hvg_flavor, selected_hvgs, seed, batch_size) -> dict:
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
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "radius": _record.param(
            int(radius), _radius_rule(radius),
            {"edges": int(graph_stats["edges"]),
             "median_degree": float(graph_stats["median_degree"])}),
        "division": _record.param(
            float(division), _division_rule(division),
            {"max_code": int(max_code), "pos_enc_rows": POS_ENC_ROWS}),
        "n_epochs": _record.param(int(n_epochs), _epochs_rule(n_epochs), ae),
        "batch_size": _record.param(
            None if batch_size is None else int(batch_size),
            _batch_rule(batch_size)),
        "n_denoise_steps": _record.param(
            int(n_denoise_steps), _denoise_rule(n_denoise_steps), dn),
        "n_sampling_steps": _record.param(
            int(n_sampling_steps), _sample_rule(n_sampling_steps),
            {"schedule": "DDPMScheduler.set_timesteps"}),
        "n_hvg": _record.param(int(n_hvg), _rule("n_hvg", n_hvg),
                               {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(hvg_flavor,
                                    _rule("hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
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
                    "(all spots). 100 is the L2 driver's measured budget; the "
                    "authors' cli runs 1,000 epochs of NeighborLoader batches.",
        ge=1, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stadiffuser.py measured loss 1.3336 -> 0.2793 in "
             "100 steps, against a predict-zero score of ~1.003"),
            "stadiffuser/cli.py --denoiser-max-epochs defaults to 1000"]})] = 100,
    n_sampling_steps: Annotated[int, Param(
        description="DDPM steps used to sample the latent. 1000 is the "
                    "tutorial's DDPMScheduler; a shorter value calls "
                    "set_timesteps, which applies the denoiser at larger jumps "
                    "than it was trained for, so it is a different trajectory "
                    "rather than a prefix of the 1000-step one.",
        ge=10, le=1000,
        basis={"kind": "claim", "evidence": [
            ("DDPMScheduler(num_train_timesteps=1000) is the tutorial's "
             "scheduler, and pipeline.simulate iterates its timesteps"),
            ("kernels/stadiffuser.py set_timesteps: 1000 // n, descending")]})] = 1000,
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
    seed: Annotated[int, Param(
        description="Seed for the autoencoder weights, the denoiser weights, "
                    "the training noise draws and the sampling noise; same-seed "
                    "runs repeat on this device path.",
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stadiffuser.py constructs RandomState(1234) and uses "
             "it for both halves")]})] = 1234,
) -> Any:
    """Simulate a fresh spatial slice with a graph autoencoder and a coordinate-conditioned DDPM.

    Use when
        - The user asks to simulate another slice of the same tissue at the
          same coordinates: the DDPM samples a latent per spot and the
          autoencoder decodes it into expression.
        - The user wants the autoencoder's latent and reconstruction alongside
          the generated slice, and the denoiser's noise-prediction loss, to
          judge whether either half trained.
        - The user asks whether a generator is merely a coordinate lookup: the
          real latent is returned next to the sampled one for that comparison.
        - The user wants a draw at coordinates the models did not see -- a new
          slice, a denser grid, an oblique section through a stack: pass
          ``sample_coords``. A three-column ``coords`` uses upstream's
          ``sinusoidal3d`` conditioning, so the stack's z enters the model.
    Not for
        - Denoising the measured spots: the sample is a fresh draw at the input
          coordinates, not a cleaned copy of the input; use stage's recovery
          mode for denoised expression at the measured spots.
        - Domain detection or cell typing: no clustering runs here, so there is
          no ``n_domains`` and no ARI; use stagate or stamarker for domains.
        - Spatially variable genes: use stavag, which tests genes against
          coordinates and reports a p-value.
        - A section far larger than 3,431 spots: the autoencoder's attention
          is still dense over spots (n x n buffers), so memory grows
          quadratically and upstream's mini-batch path is not part of this
          entry. A 3-D stack is supported as long as its whole spot count
          stays inside that budget.
    Writes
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

    # Validate the two scale parameters before any device work: a bad divisor
    # is cheaper to refuse than to discover after the autoencoder has trained.
    if division is None or not np.isfinite(division) or float(division) <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"division={division!r}; the positional code needs a positive, "
            "finite divisor",
            fix="pass division=125, the tutorial's Visium-pixel value",
            retry_with={"division": DIVISION},
        )
    if radius is None or int(radius) < 1:
        raise ToolError(
            "implausible_radius", f"radius={radius!r} is not positive",
            fix="pass radius=150, the tutorial's Visium-pixel value",
            retry_with={"radius": RADIUS},
        )

    x, coords, target, n_vars, _gene_names = _read_input(data, spatial_key)
    n = int(x.shape[0])

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = int(gene_idx.size)

    radius_used = int(radius)
    src, dst, degree, median_degree = _build_graph(coords, radius_used)
    q, spatial_stats = _quantise(coords, float(division))

    from statools.kernels.core import Device
    from statools.kernels.stadiffuser import Autoencoder, Train
    dev = Device()
    rng = np.random.RandomState(int(seed))

    ae, latent, recon, ae_losses, w_ae = _train_autoencoder(
        dev, xs, src, dst, rng, int(n_epochs), batch_size)
    ae_retry = {"n_epochs": 10} if int(n_epochs) > 10 else None
    _require_finite(latent, "the autoencoder latent", retry_with=ae_retry)
    _require_finite(recon, "the autoencoder reconstruction", retry_with=ae_retry)

    train, denoise_losses, predict_zero, w_dn = _train_denoiser(
        dev, latent, q, rng, int(n_denoise_steps), batch_size, src, dst)
    sampled_latent = _sample(train, n, int(seed), int(n_sampling_steps))
    _require_finite(
        sampled_latent, "the sampled latent",
        fix="the sampler diverged; re-run with another seed",
        retry_with={"seed": int(seed) + 1})
    sampled = np.asarray(ae.decode(sampled_latent), np.float32)
    _require_finite(
        sampled, "the decoded sample",
        fix="the decoder produced non-finite values from the sampled latent; "
            "re-run with another seed",
        retry_with={"seed": int(seed) + 1})

    # A draw at coordinates the models never trained on: upstream's
    # ``simulate(spatial_coord=...)`` path. The weights are the trained ones;
    # only the positional codes, the query graph and the buffers are new.
    query = None
    if sample_coords is not None:
        qc = np.asarray(sample_coords, np.float64)
        if qc.ndim != 2 or qc.shape[0] < 1 or qc.shape[1] != coords.shape[1]:
            raise ToolError(
                "missing_spatial",
                f"sample_coords has shape {qc.shape}; expected (m, "
                f"{coords.shape[1]}) -- one row per point to draw at, in the "
                "input's coordinate frame",
                fix="pass an (m, 2) grid (or (m, 3) for a stack) whose third "
                    "axis, when present, matches the input's",
            )
        if not np.isfinite(qc).all():
            raise ToolError(
                "missing_spatial", "sample_coords contains NaN or inf",
                fix="drop or impute the missing coordinates before calling",
            )
        codes_q, spatial_q = _quantise(qc, float(division), z_division)
        src_q, dst_q, _deg_q, med_q = _build_graph(qc, radius_used)
        m = int(qc.shape[0])
        tq = Train(dev, m, _merge_trained(w_dn, train), codes_q, lr=LR,
                   wd=WEIGHT_DECAY, max_norm=GRAD_CLIP)
        query_latent = _sample(tq, m, int(seed), int(n_sampling_steps))
        _require_finite(
            query_latent, "the sampled latent at the query coordinates",
            fix="the sampler diverged; re-run with another seed",
            retry_with={"seed": int(seed) + 1})
        ae_q = Autoencoder(dev, m, _merge_trained(w_ae, ae), src_q, dst_q,
                           H=AE_HIDDEN, L=LATENT, F=AE_FEED_FORWARD,
                           drop=AE_DROPOUT, lr=LR, wd=WEIGHT_DECAY,
                           max_norm=GRAD_CLIP)
        query_sampled = np.asarray(ae_q.decode(query_latent), np.float32)
        _require_finite(
            query_sampled, "the decoded sample at the query coordinates",
            fix="the decoder produced non-finite values; re-run with another "
                "seed",
            retry_with={"seed": int(seed) + 1})
        query = {
            "coords": qc.astype(np.float32),
            "codes": codes_q.astype(np.int32),
            "latent": query_latent,
            "sampled": query_sampled,
            "graph": {"edges": int(src_q.size),
                      "median_degree": float(med_q)},
            "spatial": spatial_q,
            "evidence": "model-inferred: a fresh DDPM draw at these "
                        "coordinates, decoded by the trained autoencoder. The "
                        "points are not measured spots, so there is no "
                        "expression to compare against at them.",
        }

    device = _device_name(dev)
    pearson = _pearson_summary(recon, xs)
    batch_info = None
    if batch_size is not None:
        batch_info = {
            "seed_spots": int(batch_size),
            "neighbors": list(NEIGHBORS),
            "seed_batches_per_epoch": math.ceil(n / int(batch_size)),
        }
    graph_stats = {
        "radius": int(radius_used),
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
            "schedule": "DDPMScheduler.set_timesteps",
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
            "sampled_latent": "model-inferred (DDPM sampler); the sampler is "
                              "diff-checked against the vendors' trajectory, "
                              "its output quality is not measured",
            "sampled": "model-inferred (decoded fresh draw; not a denoised "
                       "copy of the measured spots)",
        },
        "device": device,
    }
    provenance = {
        "tool": "stadiffuser",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "radius": int(radius_used),
            "division": float(division),
            "z_division": None if z_division is None else float(z_division),
            "n_epochs": int(n_epochs),
            "batch_size": None if batch_size is None else int(batch_size),
            "n_denoise_steps": int(n_denoise_steps),
            "n_sampling_steps": int(n_sampling_steps),
            "n_hvg": k,
            "hvg_flavor": hvg_flavor,
            "seed": int(seed),
        },
        "model": {
            "autoencoder": {"hidden": [AE_HIDDEN, LATENT],
                            "feed_forward": AE_FEED_FORWARD,
                            "dropout": AE_DROPOUT,
                            "lr": LR, "weight_decay": WEIGHT_DECAY,
                            "grad_clip": GRAD_CLIP},
            "denoiser": {"in_channels": 17, "sample_size": LATENT,
                         "block_out_channels": [32, 32, 64],
                         "lr": LR, "weight_decay": WEIGHT_DECAY,
                         "grad_clip": GRAD_CLIP,
                         "timesteps": N_TRAIN_TIMESTEPS},
        },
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
        outputs["query_latent"] = _record.digest(query["latent"])
        outputs["query_sampled"] = _record.digest(query["sampled"])
        inferred += ["query_latent", "query_sampled"]
    provenance["record"] = _record.build(
        tool="stadiffuser",
        params=_params_record(
            spatial_key, radius_used, graph_stats, division,
            spatial_stats["max_code"], n_epochs, ae_losses, pearson,
            n_denoise_steps, denoise_losses, predict_zero, n_sampling_steps,
            n_hvg, hvg_flavor, k, seed, batch_size),
        inputs=inputs,
        outputs=outputs,
        device=device,
        model_inferred=tuple(inferred),
        determinism={
            "class": "seed_sensitive",
            "note": "the autoencoder weights, the denoiser weights and the "
                    "training noise are drawn from one RandomState(seed); the "
                    "sampling noise from a fresh RandomState(seed). The L2 "
                    "driver measured recon Pearson 0.111 at 2000 epochs "
                    "(authors 0.100, PCA(32) 0.132) and denoiser loss "
                    "1.3336 -> 0.2793 in 100 steps, and no run-to-run envelope "
                    "beyond that has been measured for this tool",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StadiffuserResult(
            latent=latent, sampled_latent=sampled_latent, recon=recon,
            sampled=sampled, gene_index=gene_idx, summary=summary,
            provenance=provenance, query=query)
    _write(target, latent, sampled_latent, recon, sampled, gene_idx, n_vars,
           summary, provenance, query)
    return target


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(x, coords, object_or_None, n_vars, gene_names)`` for either form.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes. There is no truth argument -- this tool does not
    score against labels -- and no ``uns['spatial_net']`` is read: the port
    builds the tutorial's graph from the coordinates, and the L2 run proved the
    two edge lists identical on the tutorial slice.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them. The tutorial's "
                    "h5ad also carries uns['spatial_net']; this entry builds "
                    "the same graph from coordinates and cannot use a "
                    "precomputed net without them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _prep.dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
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
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 or n x 3 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2) or (n_spots, 3)",
            fix="pass one x/y (or x/y/z) row per spot",
        )
    if coords.shape[1] > 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; the denoiser's "
            "positional table is built for x/y or x/y/z",
            fix="pass two columns for a section, or three for a stack "
                "(the third is the section's z); extra columns are refused "
                "because upstream has no positional encoding for them",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "fewer epochs, not fewer spots)",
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
    return x, coords, target, n_vars or int(x.shape[1]), gene_names


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    The order is stagate's measured one: ``seurat`` ranks variance on the
    normalised full matrix and the model sees a slice of it, while
    ``seurat_v3`` ranks raw counts and normalises the subset (upstream's
    ``dataset.py`` order). The L2 row was measured with ``seurat``.
    """
    x = np.asarray(x, np.float32)
    idx = _prep.select_hvg(x, int(n_hvg), flavor)
    if idx.size < 2:
        raise ToolError(
            "too_few_hvgs", f"only {idx.size} gene(s) were selected",
            fix="raise n_hvg or pass a matrix with more genes",
        )
    matrix = np.ascontiguousarray(
        _prep.normalise(x[:, idx]) if flavor == "seurat_v3"
        else _prep.normalise(x)[:, idx])
    return matrix, idx


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph``.

    The retry radius is measured on this slice by building candidate graphs,
    not copied from a constant. Self-loops are appended, as upstream's
    ``prepare_dataset`` adds ``G + I`` to ``spatial_net`` -- the L2 run's
    23,397-edge count is the tutorial net plus one loop per spot.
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
        f"radius {radius} gives {detail}; the admissible window is [2, 30]",
        fix="pass radius in retry_with: it is derived from this slice's "
            f"measured nearest-neighbour spacing (nn_p50 {p50:.4g})",
        retry_with={"radius": retry},
    )


def _landed_radius(coords, radius, median_degree, p50):
    """A radius whose measured median degree is inside [2, 30].

    Degree grows roughly with r^2, so ``r * sqrt(6 / degree)`` aims at six
    neighbours -- the Visium hex lattice's count -- and each probe corrects
    with the degree just measured. Every candidate is verified by building the
    graph; only if none converges does this fall back to the spacing-derived
    radius.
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
    return int(np.clip(round(2.0 * p50), lo, hi))


# ---------------------------------------------------------------- spatial
def _quantise(coords, division, z_division=None):
    """``(codes, stats)``: upstream's ``quantize_coordination``, validated.

    Each axis is shifted by its own minimum and divided by its divisor -- x/y
    by ``division``, z by ``z_division`` when given (upstream's
    ``--new-spatial-z-division``) and by ``division`` otherwise. The code
    indexes the denoiser's 1000-row positional table, so a code past row 999
    is an out-of-unit input, not a kernel edge case. The retry divisor is the
    smallest one that keeps the whole input inside the table.
    """
    coords = np.asarray(coords, np.float64)
    extent = coords.max(axis=0) - coords.min(axis=0)
    span = float(np.max(extent))
    if not np.isfinite(span) or span <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            "all spots sit on one coordinate, so every positional code is 0",
            fix="check the coordinate unit and that the slice has extent",
        )
    divs = np.full(coords.shape[1], float(division))
    if coords.shape[1] == 3:
        divs[2] = float(division if z_division is None else z_division)
    codes = np.rint((coords - coords.min(axis=0)) / divs).astype(np.int64)
    top = int(codes.max())
    if top > POS_ENC_ROWS - 1:
        retry = max(float(division), float(np.ceil(
            float(np.max(extent[:2])) / (POS_ENC_ROWS - 1))))
        retry_with = {"division": retry}
        detail = f"division={float(division):g}"
        if coords.shape[1] == 3:
            # A constant z (one section) needs no divisor change; a zero
            # retry would be refused as a division by the caller.
            zretry = max(divs[2], float(np.ceil(
                float(extent[2]) / (POS_ENC_ROWS - 1))))
            retry_with["z_division"] = zretry
            detail += f", z_division={divs[2]:g}"
        raise ToolError(
            "coordinate_frame_mismatch",
            f"{detail} makes the largest positional code {top}, but the "
            f"denoiser's table has {POS_ENC_ROWS} rows and the input spans "
            f"{span:g} coordinate units",
            fix="pass the tutorial's 125 only on Visium pixels; on another "
                "unit use a divisor >= the axis span/(rows-1), given in "
                "retry_with",
            retry_with=retry_with,
        )
    stats = {"division": float(division), "max_code": top,
             "pos_enc_rows": POS_ENC_ROWS, "span": round(span, 6)}
    if coords.shape[1] == 3:
        stats["z_division"] = divs[2]
    return codes, stats


def _sampling_plan(steps):
    """``(timesteps, previous_timesteps)``: the scheduler's own lists.

    ``set_timesteps`` starts at ``1000 - 1000//n`` and descends by
    ``1000//n``; a shortened run is a different trajectory, not a prefix of
    the 1000-step one.
    """
    from statools.kernels.stadiffuser import prev_timestep, set_timesteps

    ts = set_timesteps(int(steps))
    return ts, [prev_timestep(t, int(steps)) for t in ts]


# ---------------------------------------------------------------- sampling
def _incoming_csr(src, dst, n):
    """``(indptr, rows)``: every node's in-neighbours, in edge order.

    The loader samples along ``edge_index[0] -> edge_index[1]``, so a batch
    node's candidates are the sources of its incoming edges. ``stable`` keeps
    one node's list in the input's own edge order, which is the order
    ``NeighborLoader`` draws from.
    """
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    order = np.argsort(dst, kind="stable")
    indptr = np.zeros(int(n) + 1, np.int64)
    np.cumsum(np.bincount(dst, minlength=int(n)), out=indptr[1:])
    return indptr, src[order]


def _neighbor_subgraph(indptr, rows, seeds, rng, n, neighbors=NEIGHBORS):
    """One ``NeighborLoader`` batch: seeds, then each hop's new nodes.

    Follows ``NeighborSampler``'s two-hop construction: hop ``t`` visits the
    nodes sampled so far *in order*, takes up to ``neighbors[t]`` in-neighbours
    per node without replacement (all of them when the degree is smaller; a
    draw of the degree's size ordered by ``randperm`` otherwise), appends the
    unseen ones in first-encounter order, and records each taken edge in
    traversal order. ``torch_sparse`` deduplicates edges, so an edge sampled at
    both hops appears once.
    """
    nodes = [np.asarray(seeds, np.int64)]
    cur = nodes[0]
    edges, seen_edge = [], set()
    seen = np.zeros(int(n), bool)
    seen[cur] = True
    for k in neighbors:
        k = int(k)
        fresh = []
        for v in cur:
            lo, hi = int(indptr[v]), int(indptr[v + 1])
            deg = hi - lo
            if deg == 0:
                continue
            pick = (np.arange(lo, hi) if deg <= k
                    else lo + rng.permutation(deg)[:k])
            for j in pick:
                u = int(rows[j])
                if (u, int(v)) not in seen_edge:
                    seen_edge.add((u, int(v)))
                    edges.append((u, int(v)))
                if not seen[u]:
                    seen[u] = True
                    fresh.append(u)
        if fresh:
            nodes.append(np.asarray(fresh, np.int64))
            cur = np.concatenate([cur, nodes[-1]])
    allnodes = np.concatenate(nodes)
    loc = np.full(int(n), -1, np.int64)
    loc[allnodes] = np.arange(allnodes.size)
    if edges:
        es = np.asarray([e[0] for e in edges], np.uint32)
        ed = np.asarray([e[1] for e in edges], np.uint32)
        es, ed = loc[es].astype(np.uint32), loc[ed].astype(np.uint32)
    else:
        es = ed = np.zeros(0, np.uint32)
    return allnodes, es, ed


def _neighbor_batches(src, dst, n, batch_size, rng):
    """The loader's epoch: every node once as a seed, in a fresh order.

    ``shuffle=True`` is the loader's default, so the seed permutation is drawn
    here, before the batches are cut; the neighbour draws continue the same
    stream.
    """
    indptr, rows = _incoming_csr(src, dst, n)
    seeds = rng.permutation(int(n))
    size = int(batch_size)
    return [_neighbor_subgraph(indptr, rows, seeds[i:i + size], rng, n)
            for i in range(0, int(n), size)]


# ---------------------------------------------------------------- model
def _train_autoencoder(dev, matrix, src, dst, rng, n_epochs, batch_size=None):
    """``(autoencoder, latent, recon, losses, weights)``: one step per epoch.

    ``weights`` is the dict at construction; the trained values are read back
    with ``autoencoder.params_now()`` when the model is reused at new
    coordinates (that call and this dict merge into the trained state).

    ``batch_size=None`` is the L2 driver's protocol: one step over the whole
    slice per epoch. An int is the authors' protocol: every epoch walks the
    slice once as NeighborLoader batches and takes one step per sampled
    subgraph, with a cosine-annealed learning rate over the epochs
    (``CosineAnnealingLR(optimizer, T_max=n_epochs)`` in ``train_autoencoder``
    and ``train_denoiser``). The reported loss is then the epoch's mean batch
    loss, not a whole-slice loss.

    The batched path keeps the weights and both Adam moments on the device and
    hands the buffers to the next batch's model (``Autoencoder(shared=...)``):
    only the subgraph-sized buffers are rebuilt, and nothing is read back until
    the end. That is ADR 0010's resident-parameter fix; the measured effect is
    in ``docs/acceptance.md``.
    """
    from statools.kernels.stadiffuser import Autoencoder, init_ae_weights

    n, G = matrix.shape
    w = init_ae_weights(rng, G, H=AE_HIDDEN, L=LATENT, F=AE_FEED_FORWARD)
    if batch_size is None:
        ae = Autoencoder(dev, n, w, src, dst, H=AE_HIDDEN, L=LATENT,
                         F=AE_FEED_FORWARD, drop=AE_DROPOUT, lr=LR,
                         wd=WEIGHT_DECAY, max_norm=GRAD_CLIP)
        losses = []
        for _ in range(int(n_epochs)):
            losses.append(float(ae.train_step(matrix)[0]))
        # get_recon's eval forward: masks None is all ones, so dropout is off.
        latent, recon = ae.run(matrix)
        return (ae, np.asarray(latent, np.float32),
                np.asarray(recon, np.float32), losses, w)

    shared = None
    losses = []
    for epoch in range(int(n_epochs)):
        lr = LR * 0.5 * (1.0 + math.cos(math.pi * epoch / int(n_epochs)))
        epoch_losses = []
        for nodes, bs, bd in _neighbor_batches(src, dst, n, batch_size, rng):
            if bs.size == 0:
                # every spot in this batch is isolated in the radius graph:
                # no attention to run and no gradient to take. The spots are
                # already counted in graph['isolated_spots'].
                continue
            xb = np.ascontiguousarray(matrix[nodes], np.float32)
            ae = Autoencoder(dev, nodes.size, w, bs, bd, H=AE_HIDDEN,
                             L=LATENT, F=AE_FEED_FORWARD, drop=AE_DROPOUT,
                             lr=lr, wd=WEIGHT_DECAY, max_norm=GRAD_CLIP,
                             shared=shared)
            epoch_losses.append(float(ae.train_step(xb)[0]))
            # the weights and both Adam moments stay on the device and are
            # handed to the next batch's model; only the subgraph-sized
            # buffers are rebuilt, and nothing is read back until the end
            shared = ae.shared_buffers()
            ae.release(keep_buffers=shared)
        losses.append(float(np.mean(epoch_losses)))
    ae = Autoencoder(dev, n, w, src, dst, H=AE_HIDDEN, L=LATENT,
                     F=AE_FEED_FORWARD, drop=AE_DROPOUT, lr=LR,
                     wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, shared=shared)
    latent, recon = ae.run(matrix)
    return (ae, np.asarray(latent, np.float32),
            np.asarray(recon, np.float32), losses, ae.params_now())


def _train_denoiser(dev, latent, codes, rng, n_steps, batch_size=None,
                    src=None, dst=None):
    """``(trainer, losses, predict_zero, weights)``: ``train_denoiser``'s loop.

    One timestep per spot and the noise are drawn here, not in the kernel:
    torch's global RNG is not reproducible across implementations, so the
    caller owns the draw. ``predict_zero`` is mean(noise^2) over those draws,
    the score a denoiser that predicts nothing would get. ``weights`` is the
    initial dict; the trained state is ``train.params_now()``.

    With ``batch_size`` each step is one NeighborLoader batch of latent rows
    and their positional codes, exactly the rows ``train_denoiser`` sees; the
    UNet reads no edges, so the edges only decide which spots share a step.
    The cosine schedule then runs over steps, the only axis this entry has.
    """
    from statools.kernels.stadiffuser import Train, init_weights

    n = int(latent.shape[0])
    w = init_weights(rng)
    if batch_size is None:
        train = Train(dev, n, w, codes, lr=LR, wd=WEIGHT_DECAY,
                      max_norm=GRAD_CLIP)
        losses, zero = [], []
        for _ in range(int(n_steps)):
            noise = rng.randn(n * LATENT).astype(np.float32)
            ts = rng.randint(0, N_TRAIN_TIMESTEPS, n)
            losses.append(
                float(train.train_step(latent.reshape(-1), noise, ts)[0]))
            zero.append(float(np.mean(noise ** 2)))
        return train, losses, float(np.mean(zero)), w

    shared = None
    stream = iter(())
    losses, zero = [], []
    for step in range(int(n_steps)):
        try:
            nodes, _bs, _bd = next(stream)
        except StopIteration:
            stream = iter(_neighbor_batches(src, dst, n, batch_size, rng))
            nodes, _bs, _bd = next(stream)
        m = nodes.size
        lr = LR * 0.5 * (1.0 + math.cos(math.pi * step / int(n_steps)))
        tr = Train(dev, m, w, np.asarray(codes)[nodes], lr=lr,
                   wd=WEIGHT_DECAY, max_norm=GRAD_CLIP, shared=shared)
        noise = rng.randn(m * LATENT).astype(np.float32)
        ts = rng.randint(0, N_TRAIN_TIMESTEPS, m)
        losses.append(float(tr.train_step(
            np.asarray(latent)[nodes].reshape(-1), noise, ts)[0]))
        zero.append(float(np.mean(noise ** 2)))
        shared = tr.shared_buffers()
        tr.release(keep_buffers=shared)
    train = Train(dev, n, w, codes, lr=LR, wd=WEIGHT_DECAY,
                  max_norm=GRAD_CLIP, shared=shared)
    return train, losses, float(np.mean(zero)), _merge_trained(w, train)



def _sample(train, n, seed, steps):
    """Run the DDPM from N(0, 1) at every spot and return the sampled latent.

    The noise stream is seeded with ``seed`` afresh rather than continuing the
    training stream: the sampled slice then does not change when the training
    budget changes. The L2 driver never sampled, so no driver rule exists for
    this draw; the kernel's sampler is what ``tests/check_stadiffuser.py``
    holds to the vendors' trajectory.
    """
    ts, prevs = _sampling_plan(steps)
    rng = np.random.RandomState(int(seed))
    train.set_x(rng.randn(n, LATENT).astype(np.float32))
    zs = [None if t == 0 else rng.randn(n * LATENT).astype(np.float32)
          for t in ts]
    train.run(ts, prevs, zs, record=False)
    return np.asarray(train.read("x", (n, LATENT)), np.float32)


def _merge_trained(initial, model):
    """The construction dict with the trained values read back from the device.

    ``params_now`` covers the tensors the optimiser owns; the frozen buffers
    (``pos_enc``, ``time_proj.weight``) come from the construction dict, so
    the merged state is exactly what the fitted model holds.
    """
    state = dict(initial)
    state.update(model.params_now())
    return state


def _require_finite(array, what, *, fix="training diverged; re-run with fewer "
                                        "epochs or another seed",
                   retry_with=None):
    """A diverged half is a refusal, not a matrix of NaNs downstream."""
    if not np.isfinite(array).all():
        raise ToolError(
            "nonfinite_embedding", f"{what} contains NaN or inf",
            fix=fix, retry_with=retry_with,
        )


# ---------------------------------------------------------------- readouts
def _pearson_cols(a, b):
    """One Pearson per column; a constant column is NaN, not 0/0."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    den[den == 0] = np.nan
    return (a * b).sum(axis=0) / den


def _pearson_summary(recon, matrix):
    """The L2 driver's readout: median and IQR of the per-gene Pearson."""
    r = _pearson_cols(recon, matrix)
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


# ---------------------------------------------------------------- write
def _device_name(dev) -> str:
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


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
    uns_keys = ["STADIFFUSER_summary"]
    if query is not None:
        adata.uns["STADIFFUSER_query"] = {
            "coords": np.asarray(query["coords"], np.float32),
            "latent": np.asarray(query["latent"], np.float32),
            "sampled": np.asarray(query["sampled"], np.float32),
            "n_hvg": int(gene_idx.size),
            "gene_index": np.asarray(gene_idx, np.int64),
            "graph": query["graph"],
            "evidence": query["evidence"],
        }
        uns_keys.append("STADIFFUSER_query")
    _state.publish(adata, "stadiffuser", provenance,
                   obsm=("STADIFFUSER", "STADIFFUSER_latent"),
                   uns=tuple(uns_keys))
