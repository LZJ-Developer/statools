"""Host-side helpers for :mod:`statools.staligner` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import _graph
from statools import prep as _prep
from statools.errors import ToolError
from statools.staligner._notes import K_MNN, REBUILD_EVERY


def _validate_schedule(n_epochs, pretrain_epochs, rebuild_every, k_mnn):
    """Refuse a schedule that would train without aligning, or divide by zero.

    The codes are existing ones: this package has no dedicated
    ``invalid_parameter``, and all three failures are about an experiment that
    cannot answer the question it names, so ``invalid_experiment`` carries them.
    """
    if int(rebuild_every) < 1:
        raise ToolError(
            "invalid_experiment",
            f"rebuild_every={rebuild_every!r}; the MNN schedule divides by it",
            fix="pass rebuild_every=100, the tutorial's period",
            retry_with={"rebuild_every": REBUILD_EVERY},
        )
    if int(k_mnn) < 1:
        raise ToolError(
            "invalid_experiment",
            f"k_mnn={k_mnn!r}; a neighbour search needs at least one",
            fix="pass k_mnn=50, the tutorial's value",
            retry_with={"k_mnn": K_MNN},
        )
    if int(n_epochs) <= int(pretrain_epochs):
        raise ToolError(
            "invalid_experiment",
            f"pretrain_epochs={int(pretrain_epochs)} is not below "
            f"n_epochs={int(n_epochs)}, so the triplet phase would never run; "
            "an alignment with no alignment term is stagate, not staligner",
            fix="lower pretrain_epochs, or raise n_epochs above it",
            retry_with={"pretrain_epochs": max(0, int(n_epochs) // 2)},
        )


def _read_input(data, spatial_key, slice_key):
    """``(x, coords, slices, names, object_or_None)`` for either input form.

    Duck typing rather than an anndata import, as in stagate. The section
    column is read here, because every later step needs it: the per-section
    feature selection, the per-section graph, and the MNN pairs. The input's
    width and gene labels are validated but not returned: this entry writes no
    gene-indexed output (STAligner returns the embedding, not a denoised
    matrix), so a returned ``n_vars`` would only be dead.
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
        if slice_key not in data.obs:
            raise ToolError(
                "missing_labels_key",
                f"obs has no {slice_key!r} column, so the sections cannot be "
                "told apart",
                fix="pass slice_key= with the column naming each section, or "
                    "use stagate for one section",
            )
        slices = _prep.as_labels(data.obs[slice_key])
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        obs_names = getattr(data, "obs_names", None)
        names = None if obs_names is None else np.asarray(obs_names, str)
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates, 'slices': "
                    "section labels}, or an object with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        slices = data.get("slices", data.get(slice_key))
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
        if slices is None:
            raise ToolError(
                "missing_labels_key",
                "the array form needs one section label per spot under "
                "'slices'",
                fix="pass the section labels under 'slices', or use stagate "
                    "for one section",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        gene_names = data.get("genes")
        if gene_names is not None:
            gene_names = np.asarray(gene_names, str)
        names = data.get("names")
        if names is not None:
            names = np.asarray(names, str)
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if coords.ndim == 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have shape {coords.shape}; this entry builds a 2-D "
            "radius graph and will not silently drop a third axis",
            fix="pass (n_spots, 2) so each section's graph is the plane it "
                "was measured on",
        )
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
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    raw_slices = np.asarray(getattr(slices, "values", slices))
    if raw_slices.ndim != 1 or raw_slices.shape[0] != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"section labels have shape {raw_slices.shape} for {x.shape[0]} "
            "spots; expected one label per spot",
            fix="pass one section label per row",
        )
    if raw_slices.dtype.kind in "fc" and not np.isfinite(raw_slices).all():
        raise ToolError(
            "invalid_data_type", "section labels contain NaN or inf",
            fix="give every spot a section name",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass sections with at least 100 spots in total (a pilot "
                "budget is n_epochs=10, not fewer spots)",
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
    if names is not None and names.size != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"spot names has {names.size} entries for {x.shape[0]} spots",
            fix="pass one spot name per row, or leave the names out",
        )
    slices = raw_slices.astype(str)
    if names is None:
        # The MNN pairing keys its dictionaries by name; row ids are unique
        # across the concatenated matrix and need no object to supply them.
        names = np.array([str(i) for i in range(x.shape[0])])
    return x, coords[:, :2], slices, [str(n) for n in names], target


def _sections(slices):
    """Section names in first-appearance order, as the concatenation has them."""
    _, first = np.unique(np.asarray(slices, str), return_index=True)
    return [str(slices[i]) for i in sorted(int(v) for v in first)]


def _resolve_radius(coords, radius):
    """``(radius, nn_p50_or_None)``; None derives it from the measured spacing."""
    used, p50 = _graph.resolve_radius(coords, radius)
    if p50 is not None and (not np.isfinite(p50) or p50 <= 0):
        raise ToolError(
            "implausible_radius",
            f"nearest-neighbour spacing is {p50!r}; no radius can be derived "
            "because the section's spots coincide or its coordinates are "
            "degenerate",
            fix="supply coordinates in the section's own unit, or pass radius "
                "explicitly if the spots really sit on one point",
        )
    return int(used), p50
