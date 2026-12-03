"""The single ``SHADERS`` table and its one-time compilation onto a device.

Every WGSL program lives in ``_shaders_a``/``_shaders_b``; this module imports
them explicitly and names them exactly once. ``attach`` is the entry point the
engine calls before its first dispatch.
"""

from statools.kernels.seareg._shaders_a import (
    ADAM,
    ADD,
    CNT,
    COPY,
    EGO,
    PERM,
    SCAN1,
    SCAN2,
    SCAN3,
    SCORE,
    SORT,
    SPMM,
    ZERO,
)
from statools.kernels.seareg._shaders_b import (
    CAPLIM,
    CLIP,
    COEFC,
    FSUM,
    KCAP,
    PSUM,
    RECIP,
    RNORM,
    ROWLIN,
    ROWMUL,
    SCALE,
    SQSUM,
)

__all__ = ["SHADERS", "attach"]

SHADERS = {"sr_spmm": SPMM, "sr_copy": COPY, "sr_add": ADD, "sr_zero": ZERO,
           "sr_cnt": CNT, "sr_sort": SORT,
           "sr_scan1": SCAN1, "sr_scan2": SCAN2, "sr_scan3": SCAN3,
           "sr_score": SCORE, "sr_perm": PERM, "sr_ego": EGO, "sr_adam": ADAM,
           "sr_sq": SQSUM, "sr_clip": CLIP, "sr_scale": SCALE,
           "sr_psum": PSUM, "sr_fsum": FSUM, "sr_rnorm": RNORM,
           "sr_caplim": CAPLIM, "sr_kcap": KCAP, "sr_coefc": COEFC,
           "sr_rowmul": ROWMUL, "sr_rowlin": ROWLIN, "sr_recip": RECIP}

def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})
