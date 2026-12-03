"""The stride table and the dispatch helpers every layer shares."""
import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stamapper._shaders import SHADERS

# The uniform slot each of this module's strided kernels keeps its grid stride
# in -- or, for the three split kernels, its split count.  A zero stride is not
# a validation error in WebGPU: the loop never advances and the queue stops with
# no kernel error; a zero split count fails the index arithmetic outright.
STRIDE_SLOT = {"sm_dot": 3, "sm_score": 2, "sm_mx": 2, "sm_ex": 2,
               "sm_den": 2, "sm_att": 2, "sm_msg": 4, "sm_ln": 3, "sm_lnb": 2,
               "sm_ln_v": 3, "sm_lnb_v": 2,
               "sm_lsce": 4, "sm_datt": 4, "sm_sumd": 2, "sm_du": 2,
               "sm_dotb": 3, "sm_dabs": 3, "sm_des": 2, "sm_dxfs": 3,
               "sm_rsum": 2, "sm_rsum_v": 2,
               "sm_axpyr": 2, "sm_lky": 2, "sm_lkyb": 2, "sm_dm": 2,
               # the core kernel this module drives with a stride of its own
               "mul": 1}

def _split_part(dev, dst, nout, splits):
    """Where a split reduction's partials go: the destination itself at S=1.

    Aliasing ``dst`` at S=1 is what keeps the split kernel's arithmetic the
    serial kernel's -- one partial written straight out, no stacking pass.
    """
    return dst if splits == 1 else dev.scratch(splits * nout)


def _split_reduce(dev, cp, part, dst, nout, splits, scope):
    """``dst[i] = sum_s part[s*nout + i]``, the core SUMSTACK."""
    if splits == 1:
        return
    groups, stride = dev.grid(nout)
    dev.dispatch(cp, "sumstack", [part, dst], U(nout, splits, stride), groups,
                 scope=scope)


def _ln(dev, cp, bufs, rows, cols, eps, scope):
    """Affine LayerNorm, ``bufs`` = [V, GAM, BET, BS, XH, Z, Y, RSTD].

    vec4 rows when the channel count allows it -- bitwise the same sums, four
    times fewer loads and stores. The scalar kernel keeps an odd width (the
    head's C can be anything).
    """
    groups, stride = dev.grid(rows)
    if cols % 4:
        dev.dispatch(cp, "sm_ln", bufs, U(rows, cols, fbits(eps), stride),
                     groups, scope=scope)
        return
    dev.dispatch(cp, "sm_ln_v", bufs, U(rows, cols // 4, fbits(eps), stride),
                 groups, scope=scope)


def _lnb(dev, cp, bufs, rows, cols, scope):
    """LayerNorm's dx, ``bufs`` = [DY, XH, RSTD, GAM, DX]."""
    groups, stride = dev.grid(rows)
    if cols % 4:
        dev.dispatch(cp, "sm_lnb", bufs, U(rows, cols, stride), groups,
                     scope=scope)
        return
    dev.dispatch(cp, "sm_lnb_v", bufs, U(rows, cols // 4, stride), groups,
                 scope=scope)


def _rsum(dev, cp, bufs, nodes, width, acc, scope):
    """Per-edge sum into a node, ``bufs`` = [IDX, R0, R1, X, OUT].

    vec4 across the row when the width allows it (bitwise the same per-column
    sums, four times fewer loads); the scalar kernel keeps the odd widths.
    """
    if width % 4:
        groups, stride = dev.grid(nodes * width)
        dev.dispatch(cp, "sm_rsum", bufs, U(nodes, width, stride, acc), groups,
                     scope=scope)
        return
    nv = width // 4
    groups, stride = dev.grid(nodes * nv)
    dev.dispatch(cp, "sm_rsum_v", bufs, U(nodes, nv, stride, acc), groups,
                 scope=scope)


def attach(dev):
    """Compile this module's shaders onto an existing device, once.

    Same guard and same reason as ``stacame.attach``: bind groups are cached by
    pipeline object and a second attach would invalidate them.
    """
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


def _edge_index(dev, src, dst, n_gene, n_cell):
    """The two edge orders the passes need, built here rather than via Graph.

    ``Graph`` keys its buffers by fixed global names and builds its ranges for
    one ``n``; this graph has a different source and destination cardinality,
    so the arrays are built explicitly.  Cell order (destination-sorted) is
    where the per-spot softmax lives; gene order (source-sorted) is where the
    backward's gather back to the source features runs, with ``IDX`` mapping a
    gene-ordered edge to its position in the cell-ordered attention arrays.
    """
    src = np.asarray(src, np.uint32)
    dst = np.asarray(dst, np.uint32)
    pd = np.argsort(dst, kind="stable")
    src_c, dst_c = src[pd], dst[pd]
    c0 = np.searchsorted(dst_c, np.arange(n_cell), "left").astype(np.uint32)
    c1 = np.searchsorted(dst_c, np.arange(n_cell), "right").astype(np.uint32)
    ps = np.argsort(src, kind="stable")
    inv_pd = np.argsort(pd)
    idx = inv_pd[ps].astype(np.uint32)
    dstg = dst[ps]
    g0 = np.searchsorted(src[ps], np.arange(n_gene), "left").astype(np.uint32)
    g1 = np.searchsorted(src[ps], np.arange(n_gene), "right").astype(np.uint32)
    return {"SRC": dev.up(src_c), "DST": dev.up(dst_c),
            "SD": dev.up(c0), "ED": dev.up(c1),
            "IDX": dev.up(idx), "DSTG": dev.up(dstg),
            "SG": dev.up(g0), "EG": dev.up(g1)}


def _adam_step(dev, cp, b, pgrad, pshape, t, lr, wd, stat="stat"):
    """One Adam step over ``pgrad`` == [(parameter, gradient), ...].

    Same arithmetic as ``stagate_epoch.Epoch.apply``: core's ``adam`` kernel,
    torch's bias correction (``c1 = 1 - 0.9**t``), weight decay folded into
    the gradient, and the clip factor read from ``stat[2]`` on the device.
    """
    c1, c2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
    for pname, gname in pgrad:
        ln = int(np.prod(pshape[pname]))
        dev.dispatch(cp, "adam",
                     [pname, "m_" + pname, "v_" + pname, gname, stat],
                     U(ln, fbits(lr), fbits(wd), fbits(c1), fbits(c2)),
                     (ln + 63) // 64, scope=b)


def _edge_sets(dev, src, dst, n_src, n_dst, tag):
    """The two edge orders a relation needs, plus its inverse in-degree.

    ``SRC`` is the source of each destination-sorted edge (forward
    aggregation walks a destination's in-edges contiguously); ``DST`` is the
    destination of each source-sorted edge (the backward scatters a
    destination-row gradient back to the sources); ``SD``/``ED`` and
    ``SS``/``ES`` are the two range tables.  This is core's ``Graph`` split
    by relation, with independent source and destination cardinalities, which
    ``Graph`` cannot express.  ``INV`` is ``1/max(in-degree,1)`` -- the
    ``norm='right'`` divisor ``GraphConvLayer`` applies after aggregating
    (base_layers.py:899-907).
    """
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    assert src.size == dst.size
    if src.size == 0:
        # upstream skips a relation whose graph has no edge
        # (heteroframe.py:154-155), so an empty relation is dropped, not walked
        return {}, 0
    assert src.min() >= 0 and src.max() < n_src
    assert dst.min() >= 0 and dst.max() < n_dst
    pd = np.argsort(dst, kind="stable")
    ps = np.argsort(src, kind="stable")
    dst_d = dst[pd]
    src_s = src[ps]
    rng_d = np.arange(n_dst)
    rng_s = np.arange(n_src)
    deg = np.bincount(dst, minlength=n_dst)
    inv = (1.0 / np.maximum(deg, 1)).astype(np.float32)
    return {
        f"{tag}_SRC": dev.up(src[pd].astype(np.uint32)),
        f"{tag}_DST": dev.up(dst[ps].astype(np.uint32)),
        f"{tag}_SD": dev.up(np.searchsorted(dst_d, rng_d, "left").astype(np.uint32)),
        f"{tag}_ED": dev.up(np.searchsorted(dst_d, rng_d, "right").astype(np.uint32)),
        f"{tag}_SS": dev.up(np.searchsorted(src_s, rng_s, "left").astype(np.uint32)),
        f"{tag}_ES": dev.up(np.searchsorted(src_s, rng_s, "right").astype(np.uint32)),
        f"{tag}_INV": dev.up(inv),
    }, int(src.size)


def _xavier_uniform(rng, shape, gain):
    """torch's ``xavier_uniform_``: a = gain*sqrt(6/(fan_in+fan_out))."""
    a = gain * np.sqrt(6.0 / (shape[0] + shape[1]))
    return rng.uniform(-a, a, shape).astype(np.float32)
