"""Host-side helpers for :mod:`statools.stax` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, truth_key):
    """``(x, coords, object_or_None, n_vars, gene_names, truth)``.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes, and the array path must not depend on the file layer.
    ``truth`` is never passed to the model; it is only scored against. A
    coordinate frame with more than two columns is refused rather than
    truncated: the graph is the 2-D card, and silently dropping a column would
    change which spots are neighbours.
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
        x = _prep.dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        truth = None
        if truth_key is not None:
            if truth_key not in data.obs:
                raise ToolError(
                    "missing_labels_key",
                    f"obs has no {truth_key!r}; it has {sorted(data.obs)}",
                    fix="pass truth_key= with the column holding the labels, "
                        "or leave it out to skip the ARI report",
                )
            truth = _prep.as_labels(data.obs[truth_key])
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
        truth = None
        if truth_key is not None:
            if truth_key not in data:
                raise ToolError(
                    "missing_labels_key",
                    f"the dict has no {truth_key!r}; it has {sorted(data)}",
                    fix="pass truth_key= with the key holding the labels, or "
                        "leave it out to skip the ARI report",
                )
            truth = data[truth_key]
        elif "truth" in data:
            truth = data["truth"]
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
            "2-D card",
            fix="pass obsm['spatial'] with exactly two columns; for 3-D data, "
                "select a single 2-D section before analysis",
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
    if truth is not None:
        truth = np.asarray(getattr(truth, "values", truth))
        if truth.ndim != 1 or truth.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"truth has shape {truth.shape} for {x.shape[0]} spots; "
                "expected (n_spots,)",
                fix="pass one label per spot, or leave truth_key out",
            )
    return x, coords, target, n_vars or int(x.shape[1]), gene_names, truth


# ---------------------------------------------------------------- scoring
def _truth_mask(truth):
    """Spots whose truth label is present; a blank label is not a class."""
    t = np.asarray(getattr(truth, "values", truth))
    if t.dtype.kind in "fc":
        return np.isfinite(t)
    return ~np.isin(t.astype(str), tuple(_prep.BLANK_LABELS))
