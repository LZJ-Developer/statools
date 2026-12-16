"""STAGE's entry point: an encoder whose latent is the coordinate, read back as expression.

One stage per module: the parameters and inputs (``_input``), the HVG slice
(``_features``), the training loop (``_train``), the readouts (``_readout``)
and the write-back (``_write``); the ruled record lives in ``_record_params``.
The design notes live in ``_notes``; this file keeps the contract: the typed
entry point, its ``Result`` and ``WRITES``.
"""
from __future__ import annotations

import time
from typing import Annotated, Any

import numpy as np

from statools import _methods
from statools import _runrecord as _record
from statools._device import device_name
from statools._numeric import require_finite
from statools._registry import tool
from statools._schema import Param
from statools._version import __version__
from statools.stage._contract import (
    OPTIONAL_WRITES,
    WRITES,
    StageResult,
)
from statools.stage._features import _prepare
from statools.stage._input import (
    _batch_starts,
    _check_budget,
    _check_ratio,
    _chunks,
    _read_input,
    _scale_coords,
    _split_train,
)
from statools.stage._notes import (
    DEC,
    ENC,
    LR,
    N_PROJ,
    RELU,
    UPSTREAM_COMMIT,
    W_L1,
    W_RECON,
    W_W,
    XD,
)
from statools.stage._readout import _latent_error, _pearson_summary, _readouts
from statools.stage._record_params import _params_record
from statools.stage._train import _train
from statools.stage._write import _write

RESULT = StageResult

METHOD = _methods.MethodSpec(
    verb="dynamics",
    method="stage",
    link_inputs={"spatial": {"spatial_key": "source.key"}},
    result_roles={
        "recovered": ("layers", "STAGE_recovered", False),
        "latent": ("obsm", "STAGE_latent", False),
        "roundtrip": ("layers", "STAGE_roundtrip", False),
        "trained": ("obs", "STAGE_trained", False),
        "summary": ("uns", "STAGE_summary", False),
    },
)
_methods.register(METHOD, WRITES, OPTIONAL_WRITES, module=__name__)

__all__ = [
    "DEC",
    "ENC",
    "LR",
    "N_PROJ",
    "OPTIONAL_WRITES",
    "RELU",
    "RESULT",
    "UPSTREAM_COMMIT",
    "WRITES",
    "W_L1",
    "W_RECON",
    "W_W",
    "XD",
    "StageResult",
    "_batch_starts",
    "_check_budget",
    "_check_ratio",
    "_chunks",
    "_latent_error",
    "_params_record",
    "_pearson_summary",
    "_prepare",
    "_read_input",
    "_readouts",
    "_scale_coords",
    "_split_train",
    "_train",
    "_write",
    "stage",
]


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
    require_finite(latent, "the encoder latent", retry_with=retry_budget)
    require_finite(recovered, "the decoder(coords) readout",
                    retry_with=retry_budget)
    require_finite(roundtrip, "the encoder round trip",
                    retry_with=retry_budget)

    device = device_name(model.dev)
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
    # One ruled table: the record carries it, and ``params`` below is its
    # values only, so a default and its rule cannot drift apart.
    record_params = _params_record(
        spatial_key, coord_sf, coord_stats, down_ratio, n_epochs,
        batch_size, batch_used, n_hvg, hvg_flavor, k, seed, steps,
        per_epoch, first[0], last[0], n_train, n_held)
    provenance = {
        "tool": "stage",
        "version": __version__,
        "seed": int(seed),
        "params": _record.flat(record_params),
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
        params=record_params,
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
