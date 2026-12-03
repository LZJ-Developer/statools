"""Host-side helpers for :mod:`statools.stavelo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError
from statools.stavelo._notes import SPLICED, UNSPLICED


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(spliced, unspliced, coords, object_or_None, n_vars, gene_names)``.

    Duck typing rather than an anndata import, as in stagate. This is the one
    entry point whose input is two matrices of the same gene axis, so the
    contract is checked on both: a width mismatch is a refusal, never a
    truncation, because the two layers' columns must name the same genes.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        missing = [name for name in (SPLICED, UNSPLICED)
                   if name not in data.layers]
        if missing:
            raise ToolError(
                "missing_velocity_layers",
                f"layers has no {', '.join(repr(m) for m in missing)}; it has "
                f"{sorted(str(k) for k in data.layers) or 'none'}. This model's "
                f"two inputs are raw counts in layers['{SPLICED}'] and "
                f"layers['{UNSPLICED}']",
                fix="produce the two layers (scvelo's loom output, or the "
                    "workbench's stavelo runner) and store them on the object; "
                    "there is no expression-only path here, use stagate for "
                    "domains",
            )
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
        spliced = _prep.dense(data.layers[SPLICED])
        unspliced = _prep.dense(data.layers[UNSPLICED])
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the layers' width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'spliced': counts, 'unspliced': counts, "
                    "'coords': xy}, or an object with obs/obsm/layers",
            )
        missing = [name for name in (SPLICED, UNSPLICED) if name not in data]
        if missing:
            raise ToolError(
                "missing_velocity_layers",
                f"the dict has no {', '.join(repr(m) for m in missing)}; it "
                f"has {sorted(data)}. This model's two inputs are raw counts "
                f"under '{SPLICED}' and '{UNSPLICED}'",
                fix=f"pass the two count matrices under {SPLICED!r} and "
                    f"{UNSPLICED!r} on the same gene axis",
            )
        coords = data.get("coords", data.get(spatial_key))
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        spliced = _prep.dense(data[SPLICED])
        unspliced = _prep.dense(data[UNSPLICED])
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        target = None

    spliced = np.asarray(spliced, np.float32)
    unspliced = np.asarray(unspliced, np.float32)
    coords = np.asarray(coords, np.float64)
    for name, matrix in ((SPLICED, spliced), (UNSPLICED, unspliced)):
        if matrix.ndim != 2:
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer is {matrix.ndim}-d; expected spots x genes",
                fix="pass a 2-D count matrix per layer",
            )
    if spliced.shape != unspliced.shape:
        raise ToolError(
            "invalid_data_type",
            f"spliced is {spliced.shape} and unspliced is {unspliced.shape}; "
            "the two layers must share one spot set and one gene axis",
            fix="pass both layers on the same rows and columns (the order of "
                "your object's obs and var)",
        )
    if coords.ndim != 2 or coords.shape[0] != spliced.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {spliced.shape[0]} "
            "spots; expected (n_spots, 2)",
            fix="pass one x/y row per spot",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; this entry's card is "
            "the 2-D section",
            fix="pass obsm['spatial'] with exactly two columns; a 3-D stack "
                "needs the workbench's 3-D card",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if spliced.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{spliced.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "fewer epochs, not fewer spots)",
        )
    if spliced.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the layers carry {spliced.shape[1]} gene(s)",
            fix="pass at least two genes that appear in both layers",
        )
    for name, matrix in ((SPLICED, spliced), (UNSPLICED, unspliced)):
        if not np.isfinite(matrix).all():
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer contains NaN or inf",
                fix="drop or impute non-finite counts before calling",
            )
        if matrix.min() < 0:
            raise ToolError(
                "invalid_data_type",
                f"the {name} layer contains negative values",
                fix="pass raw counts; the shared-count filter and the "
                    "normalisation are defined on non-negative counts",
            )
    if gene_names is not None and gene_names.size != spliced.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for "
            f"{spliced.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if n_vars and n_vars != spliced.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"n_vars is {n_vars} but the layers carry {spliced.shape[1]} "
            "genes; a layer narrower than the object would misalign the write",
            fix="store the layers on the object's own gene axis",
        )
    return (spliced, unspliced, coords[:, :2], target,
            n_vars or int(spliced.shape[1]), gene_names)
