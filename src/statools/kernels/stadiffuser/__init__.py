"""stadiffuser's sampler, trainer and autoencoder on the wgpu path.

One responsibility per module: the notes, constants and the shared WGSL header
(``_notes``), the shaders split by section (``_shaders_a``/``_shaders_b``/
``_shaders_c``) and their single table (``_shaders``), the host schedule
(``_schedule``), the parameter dictionaries (``_weights``), the sampler
(``_simulate``), the trainer (``_train``), the optimiser table both halves
share (``_opt``) and the autoencoder (``_autoencoder`` over its
``_ae_build``/``_ae_forward``/``_ae_backward`` mixins). This file keeps the
surface the single module used to expose.
"""
from statools.kernels.stadiffuser._autoencoder import Autoencoder
from statools.kernels.stadiffuser._notes import CUBIC, HDR1, LAT
from statools.kernels.stadiffuser._schedule import (
    prev_timestep,
    schedule,
    set_timesteps,
    step_coeffs,
)
from statools.kernels.stadiffuser._shaders import SHADERS, attach
from statools.kernels.stadiffuser._shaders_a import (
    ADD,
    ATT1D,
    CAT2,
    CONV1D,
    DDPM,
    DOWN1D,
    EMB,
    FOUR,
    GELU,
    GN1D,
    SPAT,
    SPAT3,
    UP1D,
)
from statools.kernels.stadiffuser._shaders_b import (
    ATTNB,
    CONVDB,
    CONVDW,
    CONVDX,
    EMBROWS,
    FOURROWS,
    GELUB,
    GNBDX,
    GNBP,
    QSAMPLE,
)
from statools.kernels.stadiffuser._shaders_c import (
    DOWNB,
    FINALN,
    SLICE1D,
    TRANS,
    UPB,
)
from statools.kernels.stadiffuser._simulate import Simulate
from statools.kernels.stadiffuser._train import Train
from statools.kernels.stadiffuser._weights import init_ae_weights, init_weights

__all__ = [
    "ADD",
    "ATT1D",
    "ATTNB",
    "CAT2",
    "CONV1D",
    "CONVDB",
    "CONVDW",
    "CONVDX",
    "CUBIC",
    "DDPM",
    "DOWN1D",
    "DOWNB",
    "EMB",
    "EMBROWS",
    "FINALN",
    "FOUR",
    "FOURROWS",
    "GELU",
    "GELUB",
    "GN1D",
    "GNBDX",
    "GNBP",
    "HDR1",
    "LAT",
    "QSAMPLE",
    "SHADERS",
    "SLICE1D",
    "SPAT",
    "SPAT3",
    "TRANS",
    "UP1D",
    "UPB",
    "Autoencoder",
    "Simulate",
    "Train",
    "attach",
    "init_ae_weights",
    "init_weights",
    "prev_timestep",
    "schedule",
    "set_timesteps",
    "step_coeffs",
]
