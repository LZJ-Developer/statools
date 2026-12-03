"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools import prep as _prep
from statools.errors import ToolError
from statools.stascan._notes import (
    BATCH,
    CROP,
    IMAGE_SCALE,
    LR,
    N_EPOCHS,
    PATCH_SIZE,
    PATCH_SIZES,
    VALIDATION_FRACTION,
)


# ---------------------------------------------------------------- parameters
def _check_parameters(crop_size, patch_size, n_epochs, batch_size, lr,
                      validation_fraction, image_scale):
    """Refuse a scalar outside the declared window before any device work.

    The schema prints these windows; this makes them true at call time too.
    There is no dedicated parameter code in ``errors.py``, so a shape failure
    uses ``invalid_data_type`` (the package's generic input refusal) and a
    coordinate scale uses ``coordinate_frame_mismatch``; both carry the
    admissible value in ``retry_with``.
    """
    def bad(name, value, retry, why):
        raise ToolError(
            "invalid_data_type", f"{name}={value!r}; {why}",
            fix=f"pass {name}={retry!r}, the protocol's value",
            retry_with={name: retry},
        )

    if not (4 <= int(crop_size) <= 200):
        bad("crop_size", crop_size, CROP, "the pixel radius is outside [4, 200]")
    if int(patch_size) not in PATCH_SIZES:
        bad("patch_size", patch_size, PATCH_SIZE,
            f"the side must be one of {list(PATCH_SIZES)}; five 2x2 pools "
            "need a side divisible by 32")
    if not (1 <= int(n_epochs) <= 500):
        bad("n_epochs", n_epochs, N_EPOCHS, "the budget is outside [1, 500]")
    if not (1 <= int(batch_size) <= 256):
        bad("batch_size", batch_size, BATCH, "the batch size is outside [1, 256]")
    if not np.isfinite(lr) or not (1e-5 <= float(lr) <= 1e-1):
        bad("lr", lr, LR, "the learning rate is outside [1e-5, 1e-1]")
    if not (0.05 <= float(validation_fraction) <= 0.5):
        bad("validation_fraction", validation_fraction, VALIDATION_FRACTION,
            "the held-out share is outside [0.05, 0.5]")
    if not np.isfinite(image_scale) or float(image_scale) <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"image_scale={image_scale!r}; the coordinate frame needs a "
            "finite, positive multiplier",
            fix="pass image_scale=1.0 when the coordinates already are image "
                "pixels",
            retry_with={"image_scale": IMAGE_SCALE},
        )


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key, prior_key):
    """``(coords, prior_labels, object_or_None)`` for either input form.

    Duck typing rather than an anndata import, as in stagate. The expression
    matrix is never read: STASCAN's model sees pixels, coordinates and prior
    labels, and reading ``X`` would make the entry depend on a matrix it does
    not use.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot positions in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        if prior_key is None:
            raise ToolError(
                "missing_prior",
                "the object form needs the obs column holding the prior "
                f"labels; obs has {sorted(data.obs)}",
                fix="pass prior_key='<obs column>'; the dict form uses "
                    "'prior_labels' instead",
            )
        if prior_key not in data.obs:
            raise ToolError(
                "missing_prior",
                f"obs has no {prior_key!r}; it has {sorted(data.obs)}",
                fix="pass prior_key= with the column holding the prior labels",
            )
        prior = np.asarray(getattr(data.obs[prior_key], "values",
                                   data.obs[prior_key]))
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'coords': positions, 'prior_labels': labels}, or "
                    "an object with obs/obsm/layers",
            )
        coords = data.get("coords", data.get(spatial_key))
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 image pixel "
                "positions)",
                fix="pass the spot positions under 'coords', in the image's "
                    "pixel frame (x = column, y = row)",
            )
        prior = data.get("prior_labels")
        if prior is None and prior_key is not None:
            prior = data.get(prior_key)
        if prior is None:
            raise ToolError(
                "missing_prior",
                "the array form needs data['prior_labels'] (one label per "
                "spot, blank where the spot is not a prior)",
                fix="pass the prior under 'prior_labels'; STASCAN is "
                    "supervised and has no de-novo path",
            )
        target = None

    coords = np.asarray(coords, np.float64)
    if coords.ndim == 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have shape {coords.shape}; this entry's patches are "
            "cut from one 2-D image, so a 3-D (z, y, x) frame cannot be used",
            fix="pass (x, y) pixel positions in the image's 2-D frame; a 3-D "
                "stack is a different card",
        )
    if coords.ndim != 2 or coords.shape[0] < 1 or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape}; expected (n_spots, 2)",
            fix="pass one x/y row per spot, in the image's pixel frame",
        )
    if coords.shape[1] > 2:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns (a 3-D frame); a "
            "patch is cut at exactly two (x, y)",
            fix="pass a two-column coordinate array",
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    n = int(coords.shape[0])
    if n < 100:
        raise ToolError(
            "too_few_spots",
            f"{n} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "n_epochs=1, not fewer spots)",
        )
    prior = np.asarray(prior)
    if prior.ndim != 1 or prior.shape[0] != n:
        raise ToolError(
            "invalid_data_type",
            f"prior labels have shape {prior.shape} for {n} spots; expected "
            "(n_spots,)",
            fix="pass one label per spot, blank where the spot is not a prior",
        )
    return coords[:, :2], prior.astype(str), target


def _image(image):
    """``(pixels, divisor)``: the H&E array and the factor to reach [0, 1].

    A uint8 image stays uint8 -- only each patch is scaled, so a 1 GB float32
    copy of the full slide is never made. A float image must already be in
    [0, 1]; a 16-bit or negative image is refused rather than silently
    rescaled by the wrong divisor.
    """
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ToolError(
            "invalid_data_type",
            f"image has shape {a.shape}; expected (height, width, 3)",
            fix="pass an RGB H&E image; a grayscale (H, W) array has no "
                "colour channels, so convert it to RGB before calling",
        )
    if a.size == 0:
        raise ToolError(
            "invalid_data_type", "image is empty",
            fix="pass the H&E pixels the coordinates index",
        )
    if a.dtype == np.uint8:
        return a, 255.0
    if a.dtype.kind in "iu":
        raise ToolError(
            "invalid_data_type",
            f"image dtype {a.dtype} is not uint8",
            fix="convert the image to uint8 RGB (0..255) or to float in "
                "[0, 1]; another integer width would be divided by the wrong "
                "255",
        )
    if a.dtype.kind in "fc":
        if not np.isfinite(a).all():
            raise ToolError(
                "invalid_data_type", "image contains NaN or inf",
                fix="drop or impute non-finite pixels before calling",
            )
        if float(a.min()) < 0.0 or float(a.max()) > 1.0:
            raise ToolError(
                "invalid_data_type",
                f"float image spans [{float(a.min()):g}, {float(a.max()):g}], "
                "outside [0, 1]",
                fix="scale the image to [0, 1], or pass it as uint8 0..255",
            )
        return np.asarray(a, np.float32), 1.0
    raise ToolError(
        "invalid_data_type",
        f"image dtype {a.dtype} cannot be read as H&E pixels",
        fix="pass uint8 RGB (0..255) or float in [0, 1]",
    )


def _priors(values, n):
    """``(classes, class_index, prior_mask)`` from one label per spot.

    A blank label is not a class: ``prep.BLANK_LABELS`` is the one missing set
    every tool reads, so a missing label cannot become the class "nan".
    ``class_index`` is -1 on a non-prior spot, so the caller can address both
    arrays by row. Sorting the classes makes the map independent of the input's
    row order and is recorded as a deviation from the prelabelling header's
    order.
    """
    v = np.asarray(values).astype(str)
    mask = ~np.isin(v, list(_prep.BLANK_LABELS))
    labels = v[mask]
    classes = np.unique(labels)
    if labels.size < 2 or classes.size < 2:
        raise ToolError(
            "missing_prior",
            f"{int(labels.size)} prior spot(s) over {int(classes.size)} "
            "class(es); a supervised classifier needs at least two spots in "
            "two classes",
            fix="supply prior labels for at least two spots in two classes; "
                "the tutorial's joint strategy keeps 288 spots over four "
                "classes",
        )
    index = np.full(int(n), -1, np.int64)
    index[mask] = np.searchsorted(classes, labels)
    return classes, index, mask


