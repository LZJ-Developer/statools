"""POT's semi-relaxed fused Gromov-Wasserstein solver, split by responsibility.

The design notes and the measured facts are in ``_notes``; the WGSL sources
and their table in ``_shaders``; the float64 transcription of POT in
``_reference``; and the resident solver in ``_fgw``. This file keeps the
surface the former ``kernels/gw.py`` had: ``attach`` and the names below.
``SemirelaxedFGW.__init__`` imports ``attach`` from here inside the method,
so the package can load the class without a module cycle.
"""
from statools.kernels.gw._fgw import SemirelaxedFGW
from statools.kernels.gw._reference import reference
from statools.kernels.gw._shaders import (
    COMBINE,
    MASK,
    MATVEC,
    ROWMIN,
    SHADERS,
    STATS,
    STRIDE_SLOT,
    UPDATE,
)

__all__ = [
    "COMBINE",
    "MASK",
    "MATVEC",
    "ROWMIN",
    "SHADERS",
    "STATS",
    "STRIDE_SLOT",
    "UPDATE",
    "SemirelaxedFGW",
    "attach",
    "reference",
]


def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})
