"""The single ``SHADERS`` table and the ``attach`` that compiles it."""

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
    adamw8,
    sq1_8,
)

SHADERS = {
    "sd_conv1d": CONV1D, "sd_gelu": GELU, "sd_gn1d": GN1D, "sd_cat2": CAT2,
    "sd_spat": SPAT, "sd_spat3": SPAT3, "sd_four": FOUR, "sd_emb": EMB,
    "sd_down1d": DOWN1D,
    "sd_up1d": UP1D, "sd_att1d": ATT1D, "sd_ddpm": DDPM, "sd_add": ADD,
    "sd_qsamp": QSAMPLE, "sd_fourrows": FOURROWS, "sd_embrows": EMBROWS,
    "sd_convdw": CONVDW, "sd_convdb": CONVDB, "sd_convdX": CONVDX,
    "sd_gnbdx": GNBDX, "sd_gnbp": GNBP, "sd_gelub": GELUB, "sd_attnb": ATTNB,
    "sd_downb": DOWNB, "sd_upb": UPB, "sd_slice": SLICE1D,
    "sd_tr": TRANS, "sd_final": FINALN,
    "sd_adamw8": adamw8(), "sd_sq18": sq1_8(),
}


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
