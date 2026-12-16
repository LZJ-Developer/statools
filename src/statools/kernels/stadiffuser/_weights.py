"""Both parameter dictionaries, in torch's ``state_dict`` layout and names."""

import math

import numpy as np

from statools.kernels.stadiffuser._notes import LAT


# -------------------------------------------------------------- parameters
def init_weights(rng, dtype=np.float32):
    """Every parameter, in torch's ``state_dict`` layout and names.

    Drawn from ``rng`` because no checkpoint ships with the repo. The names are
    ``SpaUNet1DModel.state_dict()``'s, so a real ``.pth`` loads with two
    differences, both measured by ``tools/torch_diff_stadiffuser.py``: the
    spatial table is ``spa_encoder.pos_enc`` of shape (1, 1000, 32) upstream and
    ``pos_enc`` of (1000, 32) here, and upstream also registers six cubic
    resampling kernels as buffers (``*.down.kernel`` / ``*.up.kernel``) that
    this module hard-codes as ``CUBIC`` and ``2*CUBIC`` -- checked equal.
    Everything else maps 1:1 by name and shape. Scales are 1/sqrt(fan_in) so a
    60-layer stack stays in a sane range. GroupNorm's affine weights are drawn
    off 1/0 rather than initialised to it, so a port that forgets gamma/beta
    fails the diff test.
    """
    W = {}

    def u(shape, scale):
        return (rng.uniform(-1, 1, shape) * scale).astype(dtype)

    def res(prefix, cin, cmid, cout, last=False):
        W[prefix + ".conv_1.weight"] = u((cmid, cin, 5), 1 / math.sqrt(cin * 5))
        W[prefix + ".conv_1.bias"] = u((cmid,), 0.1 / math.sqrt(cin * 5))
        W[prefix + ".group_norm_1.weight"] = u((cmid,), 0.2) + 1
        W[prefix + ".group_norm_1.bias"] = u((cmid,), 0.2)
        W[prefix + ".conv_2.weight"] = u((cout, cmid, 5), 1 / math.sqrt(cmid * 5))
        W[prefix + ".conv_2.bias"] = u((cout,), 0.1 / math.sqrt(cmid * 5))
        if cin != cout:
            W[prefix + ".conv_skip.weight"] = u((cout, cin, 1), 1 / math.sqrt(cin))
        if not last:
            W[prefix + ".group_norm_2.weight"] = u((cout,), 0.2) + 1
            W[prefix + ".group_norm_2.bias"] = u((cout,), 0.2)

    def at(prefix, c):
        W[prefix + ".group_norm.weight"] = u((c,), 0.2) + 1
        W[prefix + ".group_norm.bias"] = u((c,), 0.2)
        for nm in ("query", "key", "value", "proj_attn"):
            W[prefix + f".{nm}.weight"] = u((c, c), 1 / math.sqrt(c))
            W[prefix + f".{nm}.bias"] = u((c,), 0.1 / math.sqrt(c))

    W.update(condition_weights(rng, dtype))
    for i, (cin, cmid, cout) in enumerate([(17, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"down_blocks.0.resnets.{i}", cin, cmid, cout)
    for i in range(3):
        res(f"down_blocks.1.resnets.{i}", 32, 32, 32)
    for i, (cin, cmid, cout) in enumerate([(32, 64, 64), (64, 64, 64), (64, 64, 64)]):
        res(f"down_blocks.2.resnets.{i}", cin, cmid, cout)
        at(f"down_blocks.2.attentions.{i}", cout)
    for i in range(6):
        res(f"mid_block.resnets.{i}", 64, 64, 64)
        at(f"mid_block.attentions.{i}", 64)
    for i, (cin, cmid, cout) in enumerate([(128, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"up_blocks.0.resnets.{i}", cin, cmid, cout)
        at(f"up_blocks.0.attentions.{i}", 32)
    for i, (cin, cmid, cout) in enumerate([(64, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"up_blocks.1.resnets.{i}", cin, cmid, cout)
    for i, (cin, cmid, cout) in enumerate([(64, 32, 32), (32, 32, 32), (32, 32, 1)]):
        res(f"up_blocks.2.resnets.{i}", cin, cmid, cout, last=(i == 2))
    return W


def init_ae_weights(rng, G, H=512, L=32, F=128, dtype=np.float32):
    """Every ``SpaAE`` parameter, in torch's ``state_dict`` layout and names.

    44 tensors in the product configuration: four `GATConv` (a ``lin.weight``
    and two attention vectors each -- no bias), and two attention blocks (three
    projections, two LayerNorms, a ``lin_proj`` and a two-layer feed-forward).
    Drawn from ``rng`` because no checkpoint ships with the repo; the diff test
    copies these exact bytes into torch, so the scale is only about keeping the
    stack in range.
    """
    W = {}

    def u(shape, scale):
        return (rng.uniform(-1, 1, shape) * scale).astype(dtype)

    def gat(pre, cin, cout):
        W[pre + ".lin.weight"] = u((cout, cin), math.sqrt(6.0 / (cin + cout)))
        for nm in ("att_src", "att_dst"):
            W[pre + "." + nm] = u((1, 1, cout), math.sqrt(6.0 / (2 * cout)))

    def lin(pre, cin, cout):
        W[pre + ".weight"] = u((cout, cin), 1 / math.sqrt(cin))
        W[pre + ".bias"] = u((cout,), 0.1 / math.sqrt(cin))

    gat("in_gat.0", G, H)
    gat("in_gat.1", H, L)
    for blk in ("encoder.0", "decoder.0"):
        for nm in ("query_projection", "key_projection", "value_projection"):
            lin(blk + ".attention." + nm, L, L)
        for nm in ("norm1", "norm2"):
            W[blk + "." + nm + ".weight"] = u((L,), 0.1) + 1
            W[blk + "." + nm + ".bias"] = u((L,), 0.1)
        lin(blk + ".lin_proj", L, L)
        lin(blk + ".feed_forward.0", L, F)
        lin(blk + ".feed_forward.2", F, L)
    gat("out_gat.0", L, H)
    gat("out_gat.1", H, G)
    return W


def condition_weights(rng, dtype=np.float32):
    W = {}
    W["time_proj.weight"] = rng.uniform(-1, 1, 8).astype(dtype)
    pe = np.zeros((1000, LAT))
    X = np.arange(1000, dtype=np.float64).reshape(-1, 1) / np.power(
        10000.0, np.arange(0, LAT, 2, dtype=np.float64) / LAT)
    pe[:, 0::2] = np.sin(X)
    pe[:, 1::2] = np.cos(X)
    W["pos_enc"] = pe.astype(dtype)
    return W
