"""SEAREG's two-layer LightGCN and its sampled, grouped BPR.

The engine is split one stage per module: the design notes and ``HDR``
(``_notes``), the WGSL programs (``_shaders_a``/``_shaders_b``) and their one
``SHADERS`` table (``_shaders``), the device plumbing (``_dispatch``), the
adjacency and resident batches (``_graph``), and ``LightGCN`` itself assembled
from a build, a forward and a backward mixin (``_lgn_*``, ``_lightgcn``).
The former module-level names remain importable from here.
"""

from statools.kernels.seareg._dispatch import (
    _CSR,
    _ensure,
    _grid,
    _ranges,
    _read_u32,
    _Rec,
    _replace,
    _rows_grid,
)
from statools.kernels.seareg._graph import (
    _Batch,
    _batch_bytes,
    _Graph,
    _Sorted,
)
from statools.kernels.seareg._lightgcn import LightGCN
from statools.kernels.seareg._shaders import SHADERS, attach

__all__ = [
    "SHADERS",
    "_CSR",
    "LightGCN",
    "_Batch",
    "_Graph",
    "_Rec",
    "_Sorted",
    "_batch_bytes",
    "_ensure",
    "_grid",
    "_ranges",
    "_read_u32",
    "_replace",
    "_rows_grid",
    "attach",
]
