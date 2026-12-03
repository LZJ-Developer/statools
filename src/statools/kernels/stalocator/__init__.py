"""stalocator: the adversarial domain-translation core, slice by slice.

The notes that used to open this module live in ``_notes``; each shader, class
and host-side helper is in its own module, and this file keeps the surface.
"""
from statools.kernels.stalocator._bnstack import BNStack
from statools.kernels.stalocator._discriminator import Discriminator
from statools.kernels.stalocator._joint import JointStep
from statools.kernels.stalocator._mlp import MLP
from statools.kernels.stalocator._notes import SITE_DEC, SITE_ENC
from statools.kernels.stalocator._ot import OTPlan
from statools.kernels.stalocator._shaders import (
    SHADERS,
    STAL_CLAMP,
    STAL_CLAMPG,
    STAL_CORR,
    STAL_EXP,
    STAL_GAN,
    STAL_PLAN,
    STAL_RECIP,
)
from statools.kernels.stalocator._site import SiteStep
from statools.kernels.stalocator._slicedw import SlicedW
from statools.kernels.stalocator._write import _write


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
    "MLP",
    "SHADERS",
    "SITE_DEC",
    "SITE_ENC",
    "STAL_CLAMP",
    "STAL_CLAMPG",
    "STAL_CORR",
    "STAL_EXP",
    "STAL_GAN",
    "STAL_PLAN",
    "STAL_RECIP",
    "BNStack",
    "Discriminator",
    "JointStep",
    "OTPlan",
    "SiteStep",
    "SlicedW",
    "_write",
    "attach",
]
