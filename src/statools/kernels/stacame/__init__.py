"""stacame's two numeric pieces on the wgpu path: MMD and the discriminator.

The design notes live in ``_notes``, every WGSL program and the single
``SHADERS`` table in ``_shaders``, and each class in its own module. This file
keeps the surface: ``attach`` and every name the former module exposed.
"""
from statools.kernels.stacame._discriminator import Discriminator
from statools.kernels.stacame._mmd import MMD
from statools.kernels.stacame._shaders import (
    BWSUM,
    CAT,
    D2DIR,
    D2MM,
    DIAG,
    INV,
    NORM,
    PAIR,
    SHADERS,
    SPLIT,
    STRIDE_SLOT,
)


def attach(dev):
    """Compile this module's shaders onto an existing device, once.

    ``Device`` builds its pipelines from ``core.SHADERS``; a tool that needs a
    kernel of its own adds it the same way rather than editing core. The bind
    groups are cached by pipeline object, so a second attach would invalidate
    the first call's cache -- hence the guard, not a rebuild.
    """
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


__all__ = [
    "BWSUM",
    "CAT",
    "D2DIR",
    "D2MM",
    "DIAG",
    "INV",
    "MMD",
    "NORM",
    "PAIR",
    "SHADERS",
    "SPLIT",
    "STRIDE_SLOT",
    "Discriminator",
    "attach",
]
