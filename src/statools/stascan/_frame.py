"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError
from statools.stascan._notes import CROP, IMAGE_SCALE


# ---------------------------------------------------------------- frame
def _frame(coords, image_hw, crop, image_scale):
    """``(pixel_indices, stats)``: scaled, rounded, and proven inside the image.

    The check is the patch's, not the coordinate's: a spot 10 pixels from the
    edge cannot yield a full ``2 x crop`` window. When a different scale or a
    smaller radius would fit *this* slice, the refusal carries that measured
    value; it is not copied from a constant, and the retry is verified by the
    same bounds check before it is offered.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    if not np.isfinite(image_scale) or float(image_scale) <= 0:
        raise ToolError(
            "coordinate_frame_mismatch",
            f"image_scale={image_scale!r}; the coordinate frame needs a "
            "finite, positive multiplier",
            fix="pass image_scale=1.0 when the coordinates already are image "
                "pixels",
            retry_with={"image_scale": IMAGE_SCALE},
        )
    if crop < 1:
        raise ToolError(
            "invalid_data_type", f"crop_size={crop}; a patch needs a radius >= 1",
            fix="pass crop_size=40, the tutorial's pixel radius",
            retry_with={"crop_size": CROP},
        )
    if 2 * crop > h or 2 * crop > w:
        retry = max(1, min(h, w) // 2)
        raise ToolError(
            "coordinate_frame_mismatch",
            f"a {2 * crop}-pixel patch cannot be cut from a {w}x{h} image",
            fix="pass a smaller crop_size, or an image at the coordinates' "
                "resolution",
            retry_with={"crop_size": retry},
        )
    scaled = np.asarray(coords, np.float64) * float(image_scale)
    idx = np.rint(scaled).astype(np.int64)
    lo = idx.min(axis=0)
    hi = idx.max(axis=0)
    if lo[0] < crop or lo[1] < crop:
        retry_crop = int(np.floor(float(lo.min())))
        # A smaller radius must still fit the far edge; otherwise the slice
        # needs a scale change too and no single retry lands.
        fits_far = (retry_crop >= 1 and bool(
            (hi <= np.asarray([w - retry_crop, h - retry_crop])).all()))
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the smallest scaled coordinate is ({int(lo[0])}, {int(lo[1])}) "
            f"and a {crop}-pixel radius would read outside the image",
            fix="pass coordinates in the image's pixel frame, or a smaller "
                "crop_size; a spot at the border has no full patch",
            retry_with={"crop_size": retry_crop} if fits_far else None,
        )
    if hi[0] > w - crop or hi[1] > h - crop:
        retry = _landed_scale(coords, (h, w), crop, float(image_scale))
        raise ToolError(
            "coordinate_frame_mismatch",
            f"the largest scaled coordinate is ({int(hi[0])}, {int(hi[1])}) "
            f"and a {crop}-pixel radius would read past the {w}x{h} image",
            fix="pass image_scale=image_width/fullres_width when the "
                "coordinates are full-resolution and the image is hires; the "
                "value in retry_with fits this slice when one exists",
            retry_with={"image_scale": retry} if retry is not None else None,
        )
    stats = {
        "image_scale": float(image_scale),
        "crop_size": int(crop),
        "patch_px": 2 * int(crop),
        "x_range": [int(lo[0]), int(hi[0])],
        "y_range": [int(lo[1]), int(hi[1])],
        "image_wh": [int(w), int(h)],
        "rounding_max": round(float(np.max(np.abs(scaled - idx))), 6),
    }
    return idx, stats


def _landed_scale(coords, image_hw, crop, current):
    """A scale whose rounded coordinates fit ``crop`` inside the image, or None.

    Scaling down moves the lower bound toward the border as well as the upper
    bound inward, so the admissible interval is
    ``[crop/lo, (size-crop)/hi]`` per axis; the largest admissible value is
    tried and then re-checked against the rounded coordinates, because a retry
    that fails the same check is worse than none.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    coords = np.asarray(coords, np.float64)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    upper = [w - crop, h - crop]
    candidates = []
    for axis in range(2):
        if hi[axis] > 0:
            candidates.append(upper[axis] / hi[axis])
    if not candidates:
        return None
    scale = float(min(candidates))
    if scale <= 0.0 or scale >= current:
        return None
    for axis in range(2):
        if lo[axis] > 0 and lo[axis] * scale < crop:
            return None
    idx = np.rint(coords * scale).astype(np.int64)
    if (idx.min(axis=0) < crop).any() or (idx.max(axis=0) > np.asarray(
            [w - crop, h - crop])).any():
        return None
    return round(scale, 6)


def _resize_nearest(patch, size):
    """PIL's NEAREST mapping: output ``i`` reads input ``floor((i+.5)*in/out)``."""
    h, w = patch.shape[:2]
    ys = np.floor((np.arange(size) + 0.5) * h / size).astype(np.intp)
    xs = np.floor((np.arange(size) + 0.5) * w / size).astype(np.intp)
    return patch[ys][:, xs]


def _patches(image, divisor, idx, crop, size):
    """``(n, size, size, 3)`` float32 in [0, 1], one resized patch per spot."""
    out = np.empty((idx.shape[0], int(size), int(size), 3), np.float32)
    scale = np.float32(1.0 / float(divisor))
    for i in range(idx.shape[0]):
        x, y = int(idx[i, 0]), int(idx[i, 1])
        patch = image[y - crop:y + crop, x - crop:x + crop]
        out[i] = _resize_nearest(
            patch.astype(np.float32, copy=False) * scale, int(size))
    return out


