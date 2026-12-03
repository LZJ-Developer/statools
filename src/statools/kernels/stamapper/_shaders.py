"""The single ``name -> WGSL`` table ``attach`` compiles pipelines from."""
from statools.kernels.stamapper._shaders_a import (
    SM_ATT,
    SM_DEN,
    SM_DOT,
    SM_EX,
    SM_LN,
    SM_LN_V,
    SM_LNB,
    SM_LNB_V,
    SM_LSCE,
    SM_MSG,
    SM_MX,
    SM_SCORE,
)
from statools.kernels.stamapper._shaders_b import (
    SM_AXPYR,
    SM_CSUM,
    SM_DABS,
    SM_DATT,
    SM_DES,
    SM_DM,
    SM_DOTB,
    SM_DU,
    SM_DXFS,
    SM_LKY,
    SM_LKYB,
    SM_RSUM,
    SM_RSUM_V,
    SM_SUMD,
)

SHADERS = {
    "sm_dot": SM_DOT, "sm_score": SM_SCORE, "sm_mx": SM_MX, "sm_ex": SM_EX,
    "sm_den": SM_DEN, "sm_att": SM_ATT, "sm_msg": SM_MSG, "sm_ln": SM_LN,
    "sm_lnb": SM_LNB, "sm_ln_v": SM_LN_V, "sm_lnb_v": SM_LNB_V,
    "sm_lsce": SM_LSCE, "sm_datt": SM_DATT,
    "sm_sumd": SM_SUMD, "sm_du": SM_DU, "sm_dotb": SM_DOTB,
    "sm_rsum": SM_RSUM, "sm_rsum_v": SM_RSUM_V,
    "sm_axpyr": SM_AXPYR, "sm_csum": SM_CSUM,
    "sm_lky": SM_LKY, "sm_lkyb": SM_LKYB, "sm_dm": SM_DM,
    "sm_dabs": SM_DABS, "sm_des": SM_DES, "sm_dxfs": SM_DXFS,
}
