"""Coordinate frames and the affine maps between them.

Split out of ``_scene`` for size, not for layering: this module is pure numpy
and knows nothing about tables, so it can be read and tested on its own.

One class carries every transform -- a section offset, a unit change, a
rotation -- because 2-D affine maps are 3x3 matrices: composition is a product
and inversion is an inverse, each written once and checked once. ``Frame``
holds the map into its parent, which is what makes "can these two elements be
compared" a walk up a chain instead of an assumption.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Affine:
    """A 2-D affine map: ``p' = M @ [x, y, 1]``, with ``M`` a 3x3."""

    matrix: np.ndarray

    def __post_init__(self):
        m = np.asarray(self.matrix, np.float64)
        if m.shape != (3, 3):
            raise ValueError(f"an affine matrix must be 3x3, got {m.shape}")
        if not np.isfinite(m).all():
            raise ValueError("the affine matrix has non-finite entries")
        object.__setattr__(self, "matrix", m)

    @classmethod
    def identity(cls):
        return cls(np.eye(3))

    @classmethod
    def translate(cls, dx, dy):
        return cls(np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]))

    @classmethod
    def scale(cls, sx, sy=None):
        return cls(np.array([[sx, 0.0, 0.0], [0.0, sx if sy is None else sy, 0.0],
                             [0.0, 0.0, 1.0]], np.float64))

    def apply(self, xy):
        xy = np.asarray(xy, np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"points must be (n, 2), got {xy.shape}")
        return xy @ self.matrix[:2, :2].T + self.matrix[:2, 2]

    def compose(self, after):
        """The map ``self`` then ``after``."""
        if not isinstance(after, Affine):
            raise TypeError(f"cannot compose an Affine with {type(after).__name__}")
        return Affine(after.matrix @ self.matrix)

    def inverse(self):
        """The map back. Raises when the map collapses the plane."""
        try:
            return Affine(np.linalg.inv(self.matrix))
        except np.linalg.LinAlgError:
            raise ValueError(
                "this transform is singular (a zero scale or a flattened axis) "
                "and has no inverse") from None


@dataclass(frozen=True)
class Frame:
    """A named coordinate system. ``xform`` maps this frame into ``parent``.

    The root frame (``parent=None``) is the scene's common frame, and has no
    transform to declare. Every other frame must state one: a frame that is
    assumed identical to its parent without saying so is the mistake this
    class exists to make impossible.
    """

    name: str
    parent: str | None = None
    xform: Affine | None = None

    def __post_init__(self):
        if self.parent is not None and not isinstance(self.parent, str):
            raise ValueError(
                f"frame {self.name!r}: parent must be a frame name, "
                f"got {type(self.parent).__name__}")
        if self.parent is None and self.xform is not None:
            raise ValueError(f"frame {self.name!r} is a root and has no parent to map into")
        if self.parent is not None:
            if self.xform is None:
                raise ValueError(
                    f"frame {self.name!r} has parent {self.parent!r} but no xform; "
                    "write Affine.identity() if the two really are the same coordinates")
            if not isinstance(self.xform, Affine):
                raise ValueError(
                    f"frame {self.name!r}: xform must be an Affine, "
                    f"got {type(self.xform).__name__}")
