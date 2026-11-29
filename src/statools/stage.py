"""STAGE as a public entry point: an encoder whose latent is the coordinate, read back as expression.

The authors' model (``STAGE/model.py``, ``STAGE/loss.py``) is one symmetric MLP
autoencoder, trained on a down-sampled half of a 10x section:

1. the encoder maps a spot's expression over the selected genes to a 2-D
   latent: G -> 1000 -> 500 -> 50 -> 10 -> 2, batch norm and ReLU between the
   blocks and the tutorial's ``relu`` flag on the two heads (``Encoder``,
   model.py:23-43). The decoder mirrors it: 2 -> 10 -> 50 -> 500 -> 1000 -> G
   (``Decoder``, model.py:46-66);
2. the latent is regressed onto the spot's scaled spatial coordinate:
   ``latent_loss = L1(z, coord) + w_w * sliced_wasserstein_distance(z, coord,
   1000)`` (``loss1`` + ``sliced_wasserstein_distance``, loss.py:74-99). The
   reconstruction is ``recon_loss = MSE(rec, x) + w_l1 * L1(rec, x)``
   (``loss2`` + ``loss1``), and ``total = 0.1 * latent_loss +
   0.1 * w_recon * recon_loss`` (model.py:250-254);
3. recovery, the path this entry ports: ``recovery_coord`` draws
   ``round(down_ratio * n)`` spots, the tutorial trains only on those, then
   calls ``decoder(coords)`` at every spot -- a decoder-only forward with no
   encoder -- and scores the recovered profile against the input with a
   per-gene Pearson (model.py:270-288). The coordinates are divided by
   ``coord_sf`` (model.py:189-194); on 10x Visium they are the array grid
   (``array_col, array_row``), not the pixel ``spatial`` embedding.

This module is the host side the L2 driver did by hand: read counts and
coordinates, prepare the matrix, draw the split, train the batch loop, read the
decoder and the encoder round trip back, and score them. The kernel is
``kernels/stage.py``; its L0 check is ``tests/check_stage.py``.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stage.py``)
-----------------------------------------------------------------
The L2 row was re-run on 2026-11-25 after the ``_prepare`` order fix:
``run_l2_stage.py 200 512 dump.npz`` then ``STAGE_SRC=upstream/stage
run_torch_stage.py --data dump.npz``, 600 steps (200 epochs x 3 batches of 512
on 1,715 training spots), the same matrix, split, batches and SWD projection
stream. With 3,000 HVGs by ``seurat`` and coordinates ``array_col,
array_row / 77``, the tutorial's readout ``decoder(coords)`` -- eval mode
upstream, the kernel's batch-statistics decode here -- is median per-gene
Pearson **0.168** upstream and **0.133** in this port; the encoder round trip
is **0.159** upstream and **0.158** here; per-gene agreement
between the two recoveries is median 0.729; a 1-hop spatial-mean control
scores **0.061**. The 0.035 gap is the **training trajectory, not the decode
path**: given the same weights and the same latent, the port's decode and
upstream's decoder agree at per-gene Pearson 1.0 (max |output difference|
1.6e-5), and decoding with the batch's statistics costs 0.0125 against
eval-mode running estimates on those same weights. Over ten seeds at this
200-epoch budget the port's ``decoder(coords)`` spans 0.0415-0.1638 (median
0.1323) and upstream's spans 0.1108-0.1740 (median 0.1550) -- overlapping
ranges around a median shift; at 1,000 epochs upstream reaches 0.255-0.269
and the port 0.170-0.192. The row names slice 151676, the file
``run_l2_stage.py`` reads. The tutorial
prints no number -- it shows a Pearson boxplot -- so the bar is the tutorial's
protocol on its input, with upstream as the reference.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints no Pearson value, no latent error and no held-out score;
it draws a boxplot over genes. This entry reports the median, 10th and 90th
percentile of the per-gene Pearson, the latent's distance to its coordinate,
and the loss trace. It does not claim a published score, an ARI (this tool
does not cluster), a denoising score, an absolute expression recovery, or that
the decoder beats the encoder round trip. The two sides do **not** share
initial weights: upstream is a torch rerun with torch's own init, this port
draws numpy weights from ``seed``, so the row compares two implementations on
one protocol, not one set of weights. The all-spot ``decoder(coords)`` readout
is in-sample for the trained half and genuinely held out for the other half
(the decoder never sees a held-out spot's expression); the summary reports the
held-out half separately. The encoder round trip is in-sample by construction:
it feeds the measured expression it is scored on through the encoder.

Deviations from the authors' configuration, all recorded
-------------------------------------------------------
* input: ``get_data`` (dataset.py:10-62) takes an already-normalised matrix and
  the h5ad's ``highly_variable`` column; this entry normalises and selects
  3,000 HVGs itself (``seurat``), which is the L2 driver's matrix. A caller
  whose h5ad was prepared differently gets a different matrix and a different
  number;
* coordinates: the driver uses ``array_col, array_row / 77``; this entry takes
  whatever ``obsm[spatial_key]`` holds. The pixel ``spatial`` embedding is a
  different frame and must not be divided by 77;
* batch norm: upstream's readout calls ``decoder.eval()`` and uses running
  estimates accumulated in training; this kernel keeps none, so ``decode``
  uses the batch's statistics. On the current input upstream's
  batch-statistics path scores the same 0.168 as its eval path; on the earlier
  protocol the deviation cost 0.005 on the upstream side (0.165 -> 0.160);
* the training loop drops each epoch's remainder (full batches only), as the
  driver does; when a slice has fewer training spots than ``batch_size`` the
  batch is clamped to the training count, so an epoch is one batch instead of
  zero steps (the measured input has 1,715 > 512, so it is unchanged there);
* ``n_epochs`` defaults to the row's 200 (600 steps), not the tutorial's
  ``train_epoch=2000`` nor the driver's argv fallback of 30; the 0.133 is a
  600-step number;
* the tutorial's ``StepLR(step_size=500, gamma=1)`` leaves the learning rate
  unchanged, so the kernel's fixed ``lr`` is equivalent, not a simplification;
* only the 10x recovery path is ported. The tutorial's default
  ``experiment='generation'`` (a denser grid), ``higher_res`` and the
  Slide-seq ``3d_model`` path are not in this entry, and there is no
  ``experiment``/``data_type`` parameter to select them;
* upstream ``STAGE()`` writes ``encoder.pth``/``decoder.pth`` and h5ads; this
  entry writes into the object (or returns arrays) and saves no file.

Two input forms, one result, as in every other entry point: an AnnData-like
object is written in place and returned, a dict of arrays returns a
:class:`StageResult`. There is no ``n_domains``: this tool does not cluster, so
no domain count or ARI is part of its contract.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import numpy as np

from statools import _runrecord as _record
from statools import _state
from statools import prep as _prep
from statools._registry import tool
from statools._schema import Param
from statools.errors import ToolError

# The authors' model (model.py:23-66): block widths before/after the 2-D
# latent, ReLU on every block and on the two heads (STAGE(relu=True), the
# tutorial's default).
ENC = (1000, 500, 50, 10)
DEC = (10, 50, 500, 1000)
XD = 2
RELU = True
# loss.py: the 1000 projections STAGE() asks for (model.py:250), the L1/MSE
# loss pair, and STAGE()'s three weights and Adam lr (model.py:224-225,
# 250-254). The L2 driver constructs ``Stage`` without overriding them.
N_PROJ = 1000
LR = 1e-3
W_RECON = 0.1
W_W = 0.1
W_L1 = 0.1
TARGET_SUM = 1e4

# kernels/stage.py: the sliced-Wasserstein sort carries ``1 << ceil(log2(B))``
# slots per projection row and refuses a batch above 1024. Batch norm is
# zero-variance at one row, so two rows is the hard floor; 16 is the smallest
# batch this entry accepts as meaningful.
MAX_BATCH = 1024

# The commit the vendored, patched source is pinned to
# (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "73954b44e999e456d494ed3b8316e0824bf54d74"


@dataclass
class StageResult:
    """What the array form returns: both recoveries, the latent, the split.

    ``recovered`` is ``decoder(coords)`` at every spot -- the tutorial's
    recovery readout, a coordinate-conditioned profile rather than a cleaned
    copy of the input. ``roundtrip`` is ``decoder(encoder(X))``, the port's
    second readout. Both are ``(n_spots, n_hvg)``; ``latent`` is the
    ``(n_spots, 2)`` encoder output, ``train_index`` the spots the model
    trained on (a draw from ``seed``), and ``gene_index`` the input's column
    positions for the selected HVGs, so a caller can put a matrix back on the
    input's width.
    """

    recovered: np.ndarray
    roundtrip: np.ndarray
    latent: np.ndarray
    train_index: np.ndarray
    gene_index: np.ndarray
    summary: dict
    provenance: dict


def _package_version() -> str:
    try:
        return version("statools")
    except PackageNotFoundError:  # a checkout that was never installed
        return "0+unknown"


def _rule(name, value) -> str:
    """Whether ``value`` is the signature's default, carried through unchanged."""
    dflt = inspect.signature(stage).parameters[name].default
    return "tool default (unchanged)" if value == dflt else "caller"


def _coord_rule(coord_sf) -> str:
    """The divisor is the tutorial's 77 unless someone changed it."""
    dflt = inspect.signature(stage).parameters["coord_sf"].default
    return ("the tutorial's coord_sf=77 on the 10x array grid"
            if coord_sf == dflt else "caller")


def _split_rule(down_ratio) -> str:
    dflt = inspect.signature(stage).parameters["down_ratio"].default
    return ("the tutorial's down_ratio=0.5" if down_ratio == dflt else "caller")


def _batch_rule(batch_size) -> str:
    dflt = inspect.signature(stage).parameters["batch_size"].default
    return ("the tutorial's batch_size=512" if batch_size == dflt else "caller")


def _epochs_rule(n_epochs) -> str:
    """The default is the L2 row's 600-step protocol, not a tracer budget."""
    dflt = inspect.signature(stage).parameters["n_epochs"].default
    return ("the L2 row's 600-step protocol (200 epochs x 3 batches of 512); "
            "the driver's argv fallback is 30 and the tutorial asks for 2000"
            if n_epochs == dflt else "caller")


def _seed_rule(seed) -> str:
    dflt = inspect.signature(stage).parameters["seed"].default
    return "the tutorial's seed=1234" if seed == dflt else "caller"


def _params_record(spatial_key, coord_sf, coord_stats, down_ratio, n_epochs,
                   batch_size, batch_used, n_hvg, hvg_flavor, selected_hvgs,
                   seed, steps, per_epoch, loss_first, loss_last, trained,
                   held_out) -> dict:
    """The params half of the record, each value next to the rule behind it.

    The evidence carried next to each budget is what was measured *in this
    run* -- the split size, the graph-free coordinate span, the loss endpoints
    -- not the row's number, so a reader can see whether a changed parameter
    moved the quantity it was supposed to move.
    """
    return {
        "spatial_key": _record.param(spatial_key,
                                     _rule("spatial_key", spatial_key)),
        "coord_sf": _record.param(
            float(coord_sf), _coord_rule(coord_sf),
            {"span": coord_stats["span"],
             "span_scaled": coord_stats["span_scaled"],
             "max_abs_scaled": coord_stats["max_abs_scaled"]}),
        "down_ratio": _record.param(
            float(down_ratio), _split_rule(down_ratio),
            {"trained": int(trained), "held_out": int(held_out)}),
        "n_epochs": _record.param(
            int(n_epochs), _epochs_rule(n_epochs),
            {"steps": int(steps), "batches_per_epoch": int(per_epoch),
             "loss_first": round(float(loss_first), 6),
             "loss_last": round(float(loss_last), 6)}),
        "batch_size": _record.param(
            int(batch_size), _batch_rule(batch_size),
            {"batch_used": int(batch_used)}),
        "n_hvg": _record.param(
            int(n_hvg), _rule("n_hvg", n_hvg),
            {"selected": int(selected_hvgs)}),
        "hvg_flavor": _record.param(
            hvg_flavor, _rule("hvg_flavor", hvg_flavor)),
        "seed": _record.param(int(seed), _seed_rule(seed)),
        "model": _record.param(
            {"encoder": list(ENC) + [XD],
             "decoder": [XD] + list(DEC),
             "activation": "relu on every block and both heads",
             "batch_norm": "batch statistics; no running estimates",
             "lr": LR, "w_recon": W_RECON, "w_w": W_W, "w_l1": W_L1,
             "projections": N_PROJ},
            "the vendored model.py/loss.py constants (STAGE()'s defaults)",
        ),
    }


@tool
def stage(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers and spot "
                    "coordinates, or a dict with 'x' (n x G float32 counts), "
                    "'coords' (n x 2) in array-grid units, and optionally "
                    "'genes'.")],
    *,
    spatial_key: Annotated[str, Param(
        description="obsm key holding the spot coordinates. The tutorial's "
                    "coordinates are the 10x array grid (array_col, "
                    "array_row), not the pixel 'spatial' embedding; the two "
                    "are different frames.")] = "spatial",
    coord_sf: Annotated[float, Param(
        description="Divisor that scales coordinates into the latent's range: "
                    "z = coords / coord_sf. The tutorial's 77 puts the 10x "
                    "array grid at about 0..1 and recommends scaling the "
                    "maximum coordinate to around 1. A non-positive or "
                    "non-finite value is refused with coordinate_frame_"
                    "mismatch; the range below is a sanity guard on the "
                    "divisor, not a measured window.",
        ge=0.001, le=1000000.0, unit="coordinate units",
        basis={"kind": "claim", "evidence": [
            "STAGE(coord_sf=77) is the tutorial's 10x Visium value",
            ("tools/run_l2_stage.py divides array_col/array_row by "
             "COORD_SF=77.0")]})] = 77.0,
    down_ratio: Annotated[float, Param(
        description="Share of spots drawn at random to train on; the rest are "
                    "held out and only seen at readout through their "
                    "coordinates. 0.5 is the tutorial's value. Below 10% of a "
                    "100-spot pilot the split is too small to be a training "
                    "set.",
        ge=0.1, le=1.0,
        basis={"kind": "claim", "evidence": [
            "STAGE(down_ratio=0.5) is the tutorial's default",
            ("tools/run_l2_stage.py draws round(0.5 * n) spots from "
             "RandomState(1234).choice(replace=False)")]})] = 0.5,
    n_epochs: Annotated[int, Param(
        description="Training epochs; the tool's whole budget. The default is "
                    "the L2 row's protocol -- 200 epochs, three batches of 512 "
                    "at 1,715 training spots, 600 steps -- whose decoder "
                    "readout is 0.133. The driver's argv fallback is 30 (a "
                    "tracer) and the tutorial's train_epoch is 2000; neither "
                    "is a measured number for this port.",
        ge=10, le=5000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stage.py's measured protocol: 200 epochs x 3 "
             "batches = 600 steps, decoder 0.133 / roundtrip 0.158"),
            "STAGE(train_epoch=2000) is the tutorial's full budget",
            "the driver's argv fallback is 30"]})] = 200,
    batch_size: Annotated[int, Param(
        description="Spots per training step. The kernel's sliced-Wasserstein "
                    "sort carries at most 1024 slots per projection row and "
                    "batch norm needs more than one row, so the window is "
                    "16..1024; 512 is the tutorial's value. When a slice has "
                    "fewer training spots than this, the batch is clamped to "
                    "the training count.",
        ge=16, le=1024,
        basis={"kind": "claim", "evidence": [
            "STAGE(batch_size=512) is the tutorial's default",
            "kernels/stage.py:47 raises above a 1024-slot sort width"]})] = 512,
    n_hvg: Annotated[int, Param(
        description="Genes the encoder, the decoder and both recovered "
                    "matrices cover; clamped to the input's gene count. "
                    "Columns outside this set are not modelled.",
        ge=500, le=10000,
        basis={"kind": "claim", "evidence": [
            ("tools/run_l2_stage.py prepares 3,000 genes with "
             "stagate._prepare(..., 'seurat')"),
            ("upstream get_data takes the h5ad's precomputed "
             "var['highly_variable'], so the tutorial's own count is "
             "whatever its preprocessing wrote")]})] = 3000,
    hvg_flavor: Annotated[str, Param(
        description="'seurat' ranks normalised variance and needs only numpy; "
                    "'seurat_v3' ranks raw counts with scanpy's LOESS and "
                    "needs statools[prep]. The two select different gene "
                    "sets, so they are not spellings of one choice.",
        choices=("seurat", "seurat_v3"),
        basis={"kind": "claim", "evidence": [
            "tools/run_l2_stage.py measured with stagate._prepare(..., 'seurat')",
            ("upstream reads a precomputed highly_variable column and does "
             "not select HVGs itself")]})] = "seurat",
    seed: Annotated[int, Param(
        description="Seed for the split, the epoch permutations, the weights "
                    "and the sliced-Wasserstein projections; same-seed runs "
                    "repeat on this device path.",
        basis={"kind": "claim", "evidence": [
            "STAGE(seed=1234) is the tutorial's default",
            ("tools/run_l2_stage.py draws the split and the permutations from "
             "RandomState(1234) and seeds the SWD projections with "
             "np.random.seed(1234)")]})] = 1234,
) -> Any:
    """Recover expression from coordinates with an encoder whose latent is the spot's position.

    Use when
        - The user asks to recover an expression profile from spot
          coordinates, or to decode expression at coordinates that were not
          observed: the decoder alone maps a coordinate to a gene profile.
        - The user asks whether a model learned the section's geometry: the
          summary reports the latent's distance to its coordinate next to the
          loss trace.
        - The user wants a recovery readout that can be scored against the
          input, with the held-out half reported separately.
    Not for
        - Spatial domains or cell types: no clustering runs here, so there is
          no ``n_domains`` and no ARI; use stagate or stamarker.
        - The tutorial's default generation mode (a denser grid),
          ``higher_res``, or a 3-D/Slide-seq stack: only the 10x recovery path
          is ported, and a 3-D coordinate frame is refused.
        - Denoising the measured spots from their own expression: the decoder
          readout at a trained spot is a coordinate-conditioned fit, not a
          cleaned copy; use stagate's decoder layer for that.
        - A section with fewer than 100 spots, a collapsed coordinate frame,
          or a non-positive ``coord_sf``: each is refused with the code and
          the repair that names it.
    Writes
        - ``data.obsm['STAGE_latent']``: the ``(n_spots, 2)`` encoder latent.
        - ``data.layers['STAGE_recovered']``: ``decoder(coords)`` at every
          spot, at the input's width; columns outside the selected HVG set are
          NaN, because the decoder covers only that set.
        - ``data.layers['STAGE_roundtrip']``: ``decoder(encoder(X))`` at the
          same width and with the same NaN rule.
        - ``data.obs['STAGE_trained']``: True for the spots the model trained
          on and False for the held-out half.
        - ``data.uns['STAGE_summary']``: the same summary the array form
          returns -- the split, the loss endpoints, both Pearson readouts, the
          held-out half and the latent error.
        - ``data.uns['statools']``: the provenance and the run record.
        The array form returns the same arrays in a :class:`StageResult`.

    Measured facts, and what is not claimed
        On the L2 row's 600-step protocol (``tools/run_l2_stage.py 200 512``;
        200 epochs x 3 batches of 512 at 3,000 ``seurat`` HVGs, coordinates
        ``array_col, array_row / 77``), the tutorial's readout
        ``decoder(coords)`` -- eval mode upstream, batch statistics here -- is
        median per-gene Pearson 0.168 upstream and 0.133 here, the encoder
        round trip is 0.159 / 0.158, and per-gene agreement between the two
        recoveries is median 0.729. A 1-hop spatial-mean control scores 0.061.
        The 0.035 gap is the training trajectory, not the decode path: on the
        same weights and latent both decoders agree at per-gene Pearson 1.0
        (max |output difference| 1.6e-5), and batch statistics cost 0.0125
        against eval-mode running estimates. Ten seeds span 0.0415-0.1638
        (port, median 0.1323) and 0.1108-0.1740 (upstream, median 0.1550);
        at 1,000 epochs upstream reaches 0.255-0.269, the port 0.170-0.192.

        The tutorial prints no value -- it shows a Pearson boxplot -- so this
        entry does not claim a published score. It reports this run's median,
        p10 and p90 per-gene Pearson, the latent error and the losses. The
        all-spot decoder readout is in-sample on the trained half and held out
        on the other half; the summary reports the held-out half separately.
        The encoder round trip is in-sample by construction. The two sides of
        the L2 comparison do not share initial weights (torch's init upstream,
        numpy's from ``seed`` here), so the row is a protocol match, not a
        weight match. Only the 10x recovery path is ported; no generation
        grid, no 3-D stack, no file output.

    >>> import numpy as np
    >>> gx, gy = np.meshgrid(np.arange(12), np.arange(10))
    >>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(float)
    >>> rng = np.random.RandomState(0)
    >>> x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    >>> x[:, :30] += 3.0
    >>> res = stage({"x": x, "coords": coords}, n_epochs=10, n_hvg=500,
    ...             batch_size=60, coord_sf=11.0)
    >>> res.recovered.shape, res.roundtrip.shape, res.latent.shape
    ((120, 300), (120, 300), (120, 2))
    >>> res.train_index.size, res.provenance["tool"], res.provenance["seed"]
    (60, 'stage', 1234)
    """
    t0 = time.perf_counter()

    # Refuse a budget the kernel cannot run before any device work: the sort
    # width and batch norm have hard preconditions, and a split outside (0, 1]
    # is not a recovery experiment.
    _check_budget(n_epochs, batch_size)
    _check_ratio(down_ratio)

    x, coords, target, n_vars, _gene_names = _read_input(data, spatial_key)
    n = int(x.shape[0])

    xs, gene_idx = _prepare(x, int(n_hvg), hvg_flavor)
    k = int(gene_idx.size)

    coords_scaled, coord_stats = _scale_coords(coords, float(coord_sf))

    # The measured protocol has three independent streams: the split and the
    # epoch permutations from RandomState(seed), the sliced-Wasserstein
    # projections from np.random.seed(seed), and the weights from the model's
    # own RandomState(seed). A local RandomState reproduces the second stream
    # without touching the global numpy RNG.
    split_rng = np.random.RandomState(int(seed))
    train_index = _split_train(n, float(down_ratio), split_rng)
    n_train = int(train_index.size)
    batch_used = max(2, min(int(batch_size), n_train))

    from statools.kernels.stage import Stage
    model = Stage(batch=int(batch_size), genes=k, xd=XD, seed=int(seed),
                  lr=LR, w_recon=W_RECON, w_w=W_W, w_l1=W_L1, relu=RELU,
                  n_proj=N_PROJ)
    proj_rng = np.random.RandomState(int(seed))
    first, last, steps, per_epoch = _train(
        model, xs, coords_scaled, train_index, split_rng, proj_rng,
        int(n_epochs))
    recovered, roundtrip, latent = _readouts(
        model, xs, coords_scaled, int(batch_size), proj_rng)

    retry_budget = ({"n_epochs": 10} if int(n_epochs) > 10
                    else {"seed": int(seed) + 1})
    _require_finite(latent, "the encoder latent", retry_with=retry_budget)
    _require_finite(recovered, "the decoder(coords) readout",
                    retry_with=retry_budget)
    _require_finite(roundtrip, "the encoder round trip",
                    retry_with=retry_budget)

    device = _device_name(model.dev)
    held_out = np.ones(n, bool)
    held_out[np.asarray(train_index, np.int64)] = False
    n_held = int(held_out.sum())

    decoder_readout = _pearson_summary(recovered, xs)
    roundtrip_readout = _pearson_summary(roundtrip, xs)
    heldout_readout = (_pearson_summary(recovered, xs, held_out)
                       if n_held >= 2 else None)
    latent_error = _latent_error(latent, coords_scaled)

    summary = {
        "n_spot": n,
        "n_gene": k,
        "n_gene_input": int(x.shape[1]),
        "split": {
            "down_ratio": float(down_ratio),
            "trained": n_train,
            "held_out": n_held,
            "rule": "RandomState(seed).choice(n, round(down_ratio*n), "
                    "replace=False), then one permutation per epoch",
        },
        "training": {
            "epochs": int(n_epochs),
            "batch_size": int(batch_size),
            "batch_used": int(batch_used),
            "batches_per_epoch": int(per_epoch),
            "steps": int(steps),
            "loss_first": round(float(first[0]), 6),
            "loss_last": round(float(last[0]), 6),
            "latent_loss_last": round(float(last[1]), 6),
            "recon_loss_last": round(float(last[2]), 6),
            "projections": N_PROJ,
        },
        "readout": {
            "decoder_coords": decoder_readout,
            "decoder_coords_heldout": heldout_readout,
            "roundtrip": roundtrip_readout,
            "latent_coord_error": latent_error,
        },
        "coordinates": coord_stats,
        "evidence": {
            "input": "measured counts and coordinates; the input is not "
                     "imputed",
            "split": "measured draw from the seed (not a model output)",
            "latent": "model-inferred (encoder output)",
            "recovered": "model-inferred (decoder(coords)); the tutorial's "
                         "recovery readout, not a copy of the measured spots",
            "roundtrip": "model-inferred (decoder(encoder(X))); in-sample by "
                         "construction -- it sees the measured expression it "
                         "is scored on",
            "readout": "per-gene Pearson between a model output and the "
                       "prepared matrix; in-sample on the trained half, held "
                       "out on the untrained half for decoder_coords",
        },
        "device": device,
    }
    provenance = {
        "tool": "stage",
        "version": _package_version(),
        "seed": int(seed),
        "params": {
            "spatial_key": spatial_key,
            "coord_sf": float(coord_sf),
            "down_ratio": float(down_ratio),
            "n_epochs": int(n_epochs),
            "batch_size": int(batch_size),
            "n_hvg": k,
            "hvg_flavor": hvg_flavor,
            "seed": int(seed),
        },
        "model": {
            "encoder": list(ENC) + [XD],
            "decoder": [XD] + list(DEC),
            "activation": "relu on every block and both heads",
            "batch_norm": "batch statistics; no running estimates",
            "lr": LR, "w_recon": W_RECON, "w_w": W_W, "w_l1": W_L1,
            "projections": N_PROJ,
        },
        "device": device,
        "upstream_commit": UPSTREAM_COMMIT,
        "coordinates": coord_stats,
        "split": {"trained": n_train, "held_out": n_held},
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    provenance["record"] = _record.build(
        tool="stage",
        params=_params_record(
            spatial_key, coord_sf, coord_stats, down_ratio, n_epochs,
            batch_size, batch_used, n_hvg, hvg_flavor, k, seed, steps,
            per_epoch, first[0], last[0], n_train, n_held),
        inputs={"x": _record.digest(x), "coords": _record.digest(coords)},
        outputs={
            "latent": _record.digest(latent),
            "recovered": _record.digest(recovered),
            "roundtrip": _record.digest(roundtrip),
            "train_index": _record.digest(
                np.asarray(train_index, np.int64)),
        },
        device=device,
        model_inferred=("latent", "recovered", "roundtrip"),
        determinism={
            "class": "seed_sensitive",
            "note": "the split, the epoch permutations, the weights and the "
                    "sliced-Wasserstein projections all come from seed; no "
                    "run-to-run envelope has been measured for this tool. The "
                    "L2 row is one run at seed 1234 (decoder 0.133, roundtrip "
                    "0.158, upstream 0.168 / 0.159 at 600 steps), and the two "
                    "sides do not share initial weights",
        },
        upstream_commit=UPSTREAM_COMMIT,
    )

    if target is None:  # the array form
        return StageResult(
            recovered=recovered, roundtrip=roundtrip, latent=latent,
            train_index=np.asarray(train_index, np.int64),
            gene_index=gene_idx, summary=summary, provenance=provenance)
    _write(target, recovered, roundtrip, latent, train_index, gene_idx,
           n_vars, summary, provenance)
    return target


# ---------------------------------------------------------------- budgets
def _check_budget(n_epochs, batch_size):
    """Refuse a budget the kernel cannot honour, before any device work.

    ``kernels/stage.py`` sizes its sliced-Wasserstein sort at
    ``1 << ceil(log2(batch))`` and raises above 1024 slots; batch norm at one
    row has zero variance. Both are preconditions, not tuning choices.
    """
    if int(n_epochs) < 1:
        raise ToolError(
            "invalid_experiment",
            f"n_epochs={n_epochs!r}; a run needs at least one epoch",
            fix="pass n_epochs=10 for a pilot, or 200 for the L2 protocol",
            retry_with={"n_epochs": 10},
        )
    if int(batch_size) < 2 or int(batch_size) > MAX_BATCH:
        raise ToolError(
            "invalid_experiment",
            f"batch_size={batch_size!r}; the kernel's sort carries at most "
            f"{MAX_BATCH} slots and batch norm needs at least two rows",
            fix="pass batch_size=512, the tutorial's value",
            retry_with={"batch_size": 512},
        )


def _check_ratio(down_ratio):
    """The recovery split must leave a training set and not exceed the slice."""
    ratio = float(down_ratio)
    if not np.isfinite(ratio) or not (0.0 < ratio <= 1.0):
        raise ToolError(
            "invalid_experiment",
            f"down_ratio={down_ratio!r}; the recovery split is a share of the "
            "spots in (0, 1]",
            fix="pass down_ratio=0.5, the tutorial's value",
            retry_with={"down_ratio": 0.5},
        )


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(x, coords, object_or_None, n_vars, gene_names)`` for either form.

    Duck typing rather than an anndata import, as in every other entry: the
    contract is the three attributes, and the array path must not depend on
    the file layer.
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
                    "coordinates are the array grid, not the pixel embedding",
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
                "the array form needs data['coords'] (n x 2 coordinates)",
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
            "expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; this entry is the "
            "2-D recovery card (the 3d_model path is not ported)",
            fix="pass obsm['spatial'] with exactly two columns; this entry is "
                "the 2-D card, and a 3-D stack needs a different entry",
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
    return x, coords[:, :2], target, n_vars or int(x.shape[1]), gene_names


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    The order is the shared one: ``seurat`` ranks variance on the normalised
    full matrix and the model sees a slice of it; ``seurat_v3`` ranks raw
    counts and normalises the subset. The L2 row was measured with ``seurat``.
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


# ------------------------------------------------------------- coordinates
def _scale_coords(coords, coord_sf):
    """``(scaled, stats)``: ``coords / coord_sf``, with the frame validated.

    A non-positive divisor or a slice whose spots all sit on one point leaves
    the latent target degenerate, so both are refused here rather than after
    a training run. The statistics are this run's measurement, recorded so a
    caller can see whether the divisor put the grid where the tutorial puts
    it (about 0..1).
    """
    sf = float(coord_sf)
    if not np.isfinite(sf) or sf <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"coord_sf={coord_sf!r}; the latent target is coords / coord_sf, "
            "so the divisor must be positive and finite",
            fix="pass coord_sf=77 on the 10x array grid; on another platform "
                "scale the maximum coordinate to around 1",
            retry_with={"coord_sf": 77.0},
        )
    coords = np.asarray(coords, np.float32)
    span = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    if not np.isfinite(span) or span <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            "all spots sit on one coordinate; the latent is that point for "
            "every spot, so the decoder returns one profile for the section",
            fix="check the coordinate unit and that the slice has extent",
        )
    scaled = np.ascontiguousarray(coords / sf)
    stats = {
        "coord_sf": sf,
        "span": round(span, 6),
        "span_scaled": round(span / sf, 6),
        "max_abs_scaled": round(float(np.abs(scaled).max()), 6),
    }
    return scaled, stats


# ---------------------------------------------------------------- split
def _split_train(n, down_ratio, rng):
    """The tutorial's recovery split: ``round(ratio*n)`` spots, no replacement.

    Drawn from the caller's ``RandomState`` in the same order as
    ``recovery_coord`` (``np.random.choice`` on the training stream), so the
    caller's next draws -- the epoch permutations -- continue that stream.
    """
    _check_ratio(down_ratio)
    n = int(n)
    size = round(float(down_ratio) * n)
    if size < 2:
        raise ToolError(
            "too_few_spots",
            f"down_ratio={down_ratio!r} leaves {size} training spot(s) of {n}",
            fix="raise down_ratio; the split, not the section, is what is "
                "too small",
            retry_with={"down_ratio": 0.5},
        )
    return rng.choice(n, size=size, replace=False)


def _batch_starts(n_train, batch_size):
    """``(starts, batch_used)``: the tutorial's loop, remainder dropped.

    Upstream's ``DataLoader(drop_last=False)`` keeps the last short batch; the
    L2 driver's ``range(0, train.size - batch + 1, batch)`` drops it, and the
    measured row is the driver's. When the training set is smaller than the
    batch, the batch is clamped to it so an epoch is one batch rather than
    zero steps.
    """
    n_train = int(n_train)
    bs = max(2, min(int(batch_size), n_train))
    return list(range(0, n_train - bs + 1, bs)), bs


def _chunks(n, size):
    """``(start, count)`` readout chunks of at most ``size``, none of one row.

    A one-row chunk puts batch norm at zero variance and every hidden unit at
    its bias, so the last two chunks are rebalanced instead of decoding a
    single spot on its own.
    """
    n, size = int(n), max(2, min(int(size), int(n)))
    out, start = [], 0
    while start < n:
        take = min(size, n - start)
        if take == 1 and out and out[-1][1] >= 4:
            prev_start, prev = out.pop()
            half = prev // 2
            out.append((prev_start, half))
            out.append((prev_start + half, n - (prev_start + half)))
            break
        out.append((start, take))
        start += take
    return out


# ---------------------------------------------------------------- model
def _train(model, xs, coords, train_index, rng, proj_rng, n_epochs):
    """Run the tutorial's loop; ``(first_loss, last_loss, steps, per_epoch)``.

    One ``RandomState(seed)`` drives the split (already drawn) and the epoch
    permutations; a second of the same seed drives the projections, which is
    the upstream run's second stream. The loss is read at the first and the
    final step only -- enough to see the trajectory without a sync per step.
    """
    starts, bs = _batch_starts(train_index.size, model.B)
    per_epoch = len(starts)
    total = per_epoch * int(n_epochs)
    first = last = None
    step = 0
    for _ in range(int(n_epochs)):
        perm = rng.permutation(train_index)
        for start in starts:
            idx = perm[start:start + bs]
            model.set_batch(xs[idx], coords[idx])
            model.step(proj=model.proj(proj_rng))
            step += 1
            if step == 1:
                first = model.loss()
            if step == total:
                last = model.loss()
    return first, last, step, per_epoch


def _readouts(model, xs, coords, batch_size, proj_rng):
    """``(recovered, roundtrip, latent)``: the tutorial's readout and the port's.

    ``recovered`` is ``decoder(coords)`` with no encoder -- model.py:270, the
    path the tutorial's Pearson boxplot is drawn from. ``roundtrip`` is
    ``decoder(encoder(X))``, the second readout. Both are forward-only; the
    projection passed to the forward is irrelevant to the readout and is drawn
    once so the readout does not move the training stream.
    """
    n, k = xs.shape
    recovered = np.empty((n, k), np.float32)
    roundtrip = np.empty((n, k), np.float32)
    latent = np.empty((n, int(coords.shape[1])), np.float32)
    proj = model.proj(proj_rng)
    for start, take in _chunks(n, batch_size):
        idx = np.arange(start, start + take)
        model.set_batch(xs[idx], coords[idx])
        model.step(proj=proj, update=False, stop="forward")
        roundtrip[start:start + take] = model.dev.read("rec", (take, k))
        latent[start:start + take] = model.dev.read(
            "z", (take, int(coords.shape[1])))
    for start, take in _chunks(n, batch_size):
        idx = np.arange(start, start + take)
        recovered[start:start + take] = model.decode(coords[idx])
    return recovered, roundtrip, latent


def _require_finite(array, what, *, fix="training diverged; re-run with fewer "
                                        "epochs or another seed",
                   retry_with=None):
    """A diverged readout is a refusal, not a matrix of NaNs downstream."""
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


def _pearson_summary(a, b, mask=None):
    """The driver's readout: median and 10th/90th percentile per-gene Pearson."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    r = _pearson_cols(a, b)
    finite = r[np.isfinite(r)]
    if finite.size:
        q = np.percentile(finite, [10, 50, 90])
    else:
        q = np.array([np.nan, np.nan, np.nan])
    return {
        "median": float(q[1]),
        "p10": float(q[0]),
        "p90": float(q[2]),
        "n_genes": int(finite.size),
        "n_spots": int(a.shape[0]),
    }


def _latent_error(latent, coords):
    """``|z - coord|`` per spot: the driver's latent readout."""
    diff = np.abs(np.asarray(latent, np.float64)
                  - np.asarray(coords, np.float64)).max(axis=1)
    return {"median": float(np.median(diff)), "max": float(diff.max())}


# ---------------------------------------------------------------- write
def _device_name(dev) -> str:
    info = getattr(dev.adapter, "info", {})
    return str(info.get("device")) if hasattr(info, "get") else str(info)


def _write(adata, recovered, roundtrip, latent, train_index, gene_idx, n_vars,
           summary, provenance):
    """Write both recoveries, the latent, the split and the summary."""
    n = int(np.asarray(latent).shape[0])
    adata.obsm["STAGE_latent"] = np.asarray(latent, np.float32)
    for key, matrix in (("STAGE_recovered", recovered),
                        ("STAGE_roundtrip", roundtrip)):
        if gene_idx.size == n_vars:
            layer = np.asarray(matrix, np.float32)
        else:
            # The models cover only the selected genes; NaN is the honest
            # marker for "not computed", as in stagate's decoder layer.
            layer = np.full((n, n_vars), np.nan, np.float32)
            layer[:, gene_idx] = matrix
        adata.layers[key] = layer
    trained = np.zeros(n, bool)
    trained[np.asarray(train_index, np.int64)] = True
    adata.obs["STAGE_trained"] = trained
    adata.uns["STAGE_summary"] = summary
    _state.publish(adata, "stage", provenance, obsm=("STAGE_latent",),
                   obs=("STAGE_trained",), uns=("STAGE_summary",))
