"""Host-side helpers for :mod:`statools.stage` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError
from statools.stage._notes import MAX_BATCH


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
