"""This module's shader table: one name -> WGSL source, in `attach`'s order."""

from statools.kernels.stamo._shaders_a import (
    AFF,
    LKY,
    LKYG,
    NB,
    SP,
    SPG,
)
from statools.kernels.stamo._shaders_b import (
    COSY,
    DSCL,
    EDGE,
    GATH,
    KLG,
    REP,
    RMS,
    RWS,
)

SHADERS = {"lky": LKY, "lkyg": LKYG, "sp": SP, "spg": SPG, "aff": AFF, "cosy": COSY,
           "nbdec": NB, "dscl": DSCL, "gath": GATH, "rws": RWS, "edge": EDGE,
           "klg": KLG, "rep": REP, "rms": RMS}
