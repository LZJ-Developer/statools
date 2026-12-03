"""Host-side helpers for :mod:`statools.stamapper` (moved verbatim).

The entry point lives in the package ``__init__``; each module here owns one
stage of the pipeline so no file has to carry the whole tool: input contract,
feature/graph construction, the training driver and the write-back.
"""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError
from statools.stamapper._notes import HIDDEN


# ---------------------------------------------------------------- scalars
def _validate_scalars(per_cell, n_epochs, hidden, max_reference,
                      batch_size=None, patience=None):
    """Refuse a setting no device work can rescue, before building one.

    The signature's ranges catch a normal call; this catches a direct one and
    names the value. ``invalid_experiment`` is the closest existing code: the
    configuration cannot run, and the retry is the tool's default.
    """
    if int(n_epochs) < 1:
        raise ToolError(
            "invalid_experiment",
            f"n_epochs={n_epochs!r}; the floor is 1",
            fix="pass n_epochs=100, the L2 driver's value",
            retry_with={"n_epochs": 100},
        )
    if int(hidden) < 2:
        raise ToolError(
            "invalid_experiment",
            f"hidden={hidden!r}; the floor is 2",
            fix=f"pass hidden={HIDDEN}, the L2 driver's value",
            retry_with={"hidden": HIDDEN},
        )
    if per_cell is not None and int(per_cell) < 1:
        raise ToolError(
            "invalid_experiment",
            f"per_cell={per_cell!r}; an edge budget needs at least one gene "
            "per cell",
            fix="pass per_cell=None to keep every non-zero entry, which is "
                "upstream's graph",
            retry_with={"per_cell": None},
        )
    if max_reference is not None and int(max_reference) < 2:
        raise ToolError(
            "invalid_experiment",
            f"max_reference={max_reference!r}; a reference needs at least two "
            "cells",
            fix="leave max_reference=None to keep every reference cell",
            retry_with={"max_reference": None},
        )
    if batch_size is not None and int(batch_size) < 1:
        raise ToolError(
            "invalid_experiment",
            f"batch_size={batch_size!r}; a minibatch needs at least one cell",
            fix="pass batch_size=8192, upstream's DataLoader batch, or leave "
                "it out for whole-graph steps",
            retry_with={"batch_size": 8192},
        )
    if patience is not None and int(patience) < 1:
        raise ToolError(
            "invalid_experiment",
            f"patience={patience!r}; a stop window is at least one step",
            fix="pass patience=None to run every step",
            retry_with={"patience": None},
        )



# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, labels_key, cluster_key=None):
    """``(x, coords, object_or_None, n_vars, gene_names, labels, clusters)``.

    Duck typing rather than an anndata import, as in stagate. The section's
    labels are optional: without a reference they are the training signal, and
    with one they only score the transfer. ``clusters`` -- an existing
    clustering of the section -- is what upstream's ``key_clust`` selects the
    best epoch against; it is never supervision.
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
        labels = _target_labels_object(data, labels_key)
        clusters = None
        if cluster_key is not None:
            if cluster_key not in data.obs:
                raise ToolError(
                    "missing_labels_key",
                    f"obs has no {cluster_key!r}; it has {sorted(data.obs)}",
                    fix="pass cluster_key= with the column holding the "
                        "clustering, or leave it out and the best epoch is "
                        "chosen by held-out accuracy",
                )
            clusters = _prep.as_labels(data.obs[cluster_key])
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
        labels = _target_labels_dict(data, labels_key)
        clusters = None if cluster_key is None else data.get(cluster_key)
        if cluster_key is not None and clusters is None:
            raise ToolError(
                "missing_labels_key",
                f"the dict has no {cluster_key!r}; it has {sorted(data)}",
                fix="pass cluster_key= with the key holding the clustering, or "
                    "leave it out and the best epoch is chosen by held-out "
                    "accuracy",
            )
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
            f"the coordinates are {coords.shape[1]}-D; this graph is 2-D only",
            fix="pass the two axes obsm['spatial'][:, :2]; a stacked-section "
                "id or a depth is not a graph coordinate here",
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
                "n_epochs=10, not fewer spots)",
        )
    if x.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the expression matrix has {x.shape[1]} gene(s); the graph "
            "needs at least two",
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
    if float(x.max()) <= 0:
        raise ToolError(
            "invalid_data_type",
            "the expression matrix has no positive entry; every spot would "
            "have no 'express' edge",
            fix="pass raw counts, not an empty or all-zero matrix",
        )
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if labels is not None:
        labels = np.asarray(getattr(labels, "values", labels)).astype(str)
        if labels.ndim != 1 or labels.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"labels have shape {labels.shape} for {x.shape[0]} spots; "
                "expected (n_spots,)",
                fix="pass one label per spot, or leave labels_key out",
            )
    if clusters is not None:
        clusters = np.asarray(getattr(clusters, "values", clusters)).astype(str)
        if clusters.ndim != 1 or clusters.shape[0] != x.shape[0]:
            raise ToolError(
                "invalid_data_type",
                f"the clustering has shape {clusters.shape} for {x.shape[0]} "
                "spots; expected (n_spots,)",
                fix="pass one cluster id per spot, or leave cluster_key out",
            )
    return (x, coords, target, n_vars or int(x.shape[1]), gene_names, labels,
            clusters)


def _target_labels_object(obj, labels_key):
    """The section's label column, named explicitly or found by convention."""
    key = labels_key
    if key is None and "celltype" in obj.obs:
        key = "celltype"  # the L2 driver's column
    if key is None:
        return None
    if key not in obj.obs:
        raise ToolError(
            "missing_labels_key",
            f"obs has no {key!r}; it has {sorted(obj.obs)}",
            fix="pass labels_key= with the column holding the labels, or leave "
                "it out when a reference supplies the labels",
        )
    return _prep.as_labels(obj.obs[key])


def _target_labels_dict(data, labels_key):
    """The section's labels from a dict: the named key, else labels/truth."""
    if labels_key is not None and labels_key in data:
        return data[labels_key]
    if labels_key is not None:
        raise ToolError(
            "missing_labels_key",
            f"the dict has no {labels_key!r}; it has {sorted(data)}",
            fix="pass labels_key= with the key holding the labels, or leave it "
                "out when a reference supplies the labels",
        )
    for key in ("labels", "truth"):
        if key in data:
            return data[key]
    return None


def _read_reference(reference, reference_key):
    """``(x, labels, gene_names)`` for an optional reference, or three Nones.

    Rows whose label is a blank sentinel (``''``, ``'nan'``, ...) are dropped
    before training, as the product card says; a reference left with fewer than
    two labelled cells is refused.
    """
    if reference is None:
        return None, None, None
    if all(hasattr(reference, a) for a in ("obs", "obsm", "layers")):
        x = _prep.dense(reference.X)
        var_names = getattr(reference, "var_names", None)
        names = None if var_names is None else np.asarray(var_names, str)
        if reference_key not in reference.obs:
            raise ToolError(
                "missing_labels_key",
                f"the reference has no obs[{reference_key!r}]; it has "
                f"{sorted(reference.obs)}",
                fix="pass reference_key= with the cell-type column",
            )
        labels = _prep.as_labels(reference.obs[reference_key])
    elif isinstance(reference, dict):
        x = reference.get("x")
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the reference dict needs 'x' (n_cells x G counts)",
                fix="pass the reference matrix under 'x'",
            )
        x = _prep.dense(x)
        names = reference.get("genes")
        names = None if names is None else np.asarray(names, str)
        labels = reference.get(reference_key,
                               reference.get("labels",
                                             reference.get("truth")))
        if labels is None:
            raise ToolError(
                "missing_labels_key",
                "the reference dict has no label array",
                fix="pass 'labels' (or the key named by reference_key)",
            )
        labels = _prep.as_labels(labels)
    else:
        raise ToolError(
            "invalid_data_type",
            f"reference must be an AnnData-like object or a dict, got "
            f"{type(reference).__name__}",
            fix="pass the reference object, or {'x': counts, 'labels': ...}",
        )
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots",
            f"the reference matrix has shape {x.shape}; at least two cells "
            "are needed",
            fix="pass an (n_cells, n_genes) counts matrix",
        )
    if x.shape[1] < 2:
        raise ToolError(
            "too_few_hvgs",
            f"the reference has {x.shape[1]} gene(s); the graph needs two",
            fix="pass a reference matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the reference matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the reference matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    if names is not None and names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"reference gene names has {names.size} entries for "
            f"{x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    if labels.shape[0] != x.shape[0]:
        raise ToolError(
            "invalid_data_type",
            f"the reference has {labels.shape[0]} labels for {x.shape[0]} "
            "cells",
            fix="pass one label per reference cell",
        )
    keep = _valid_label_mask(labels)
    if int(keep.sum()) < 2:
        raise ToolError(
            "too_few_spots",
            f"the reference has {int(keep.sum())} labelled cell(s); the floor "
            "is 2",
            fix="pass a reference whose label column names its cell types",
        )
    return x[keep], labels[keep], names


def _valid_label_mask(labels):
    """Rows whose label is a class, not a blank/NA sentinel."""
    return ~np.isin(np.asarray(labels).astype(str),
                     tuple(_prep.BLANK_LABELS))

