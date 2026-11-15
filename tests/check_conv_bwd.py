"""conv's backward acceptance test: dX, dW and the pool gradient against float64.

The three new tensors are compared with a float64 reference built straight from
the definition -- dX is the sum over every tap whose output position lands on
that input pixel, dW is the im2col matrix times dY -- and the reference is
recomputed in float32 to measure the floor each bar is set from, the way
``check_conv.py`` does it.

Five shapes, chosen for the routes rather than for coverage theatre:

* VGG16's first layer -- 3 -> 64 on a 224 map, K=27, Cin=3. Its forward is the
  untiled boundary; the backward's boundaries are elsewhere and both are here:
  dX runs 3 of its 64 tile columns, and dW has one output tile, so this is the
  shape where the split-k is at its widest (512 chunks).
* a 64->128 layer on a 16x16 map, K=576: a middling K with 18 dW tiles.
* stride 2, pad 0 and stride 2, pad 1. The stride is the one field the backward
  uses differently from the forward (dX divides by it, dW multiplies), and pad 1
  with stride 2 is where the divisibility test and the pad meet.
* Cout=6: dX has no width precondition, so it is driven directly; conv_bwd is
  required to refuse the shape rather than write a dW whose rows no vec4 can
  hold.

Cross-checks, because agreeing with float64 does not prove the routes are the
ones intended: dW against the generic ``gemm`` on a materialised im2col, dX
against the generic ``gemm`` on the materialised operand, and both gradients
against central differences of the *forward* reference in float64. The float64
reference is the primary witness; the other two exist to disagree if the
analytic reference and the kernels share a misreading of the conventions.

The max pool gradient is exact -- it copies dY, it does no arithmetic -- so it
is compared for equality, not against a bar. The input is quantised so ties are
common: the forward's max is symmetric and leaves the tie's owner open, so the
kernel picks the first maximum in (top-left, top-right, bottom-left,
bottom-right) order and the reference uses the same rule.
"""
import numpy as np

from tests.check_conv import reference as ref_conv
from statools.kernels.core import Device, U


# ---------------------------------------------------------------- references
def out_size(hin, win, kh, kw, stride, pad):
    return ((hin + 2 * pad - kh) // stride + 1, (win + 2 * pad - kw) // stride + 1)


def ref_dx(x, w, dy, stride, pad):
    """dX by scattering each tap's dY through the einsum the forward used.

    The tap at (i, j) reads the padded input at oh*stride + i, so the same slice
    of the padded dX array is where that tap's contribution belongs. The
    accumulator takes the dtype of the inputs, so passing float32 tensors here
    is a float32 evaluation of this formula and passing float64 is the truth.
    """
    n, hin, win, cin = x.shape
    cout, _, kh, kw = w.shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    dyp = dy.reshape(n, oh, ow, cout)
    dxp = np.zeros((n, hin + 2 * pad, win + 2 * pad, cin), x.dtype)
    for i in range(kh):
        for j in range(kw):
            ys = slice(i, i + stride * oh, stride)
            xs = slice(j, j + stride * ow, stride)
            dxp[:, ys, xs, :] += np.einsum("nhwo,oc->nhwc", dyp, w[:, :, i, j])
    return dxp[:, pad:pad + hin, pad:pad + win, :]


def ref_dw(x, w, dy, stride, pad):
    """dW by contracting the same padded patches the forward multiply read."""
    n, hin, win, cin = x.shape
    cout, _, kh, kw = w.shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    dyp = dy.reshape(n, oh, ow, cout)
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    dw = np.zeros_like(w)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, i:i + stride * oh:stride, j:j + stride * ow:stride, :]
            dw[:, :, i, j] = np.einsum("nhwo,nhwc->oc", dyp, patch)
    # (K, Cout) with the forward's k = ic*ksz + t, which is w.reshape(Cout, K).T
    return dw.reshape(cout, -1).T


def ref_pool_bwd(x, dy):
    """Route each dY to the first maximum of its window, zeros elsewhere."""
    n, h, w, c = x.shape
    oh, ow = h // 2, w // 2
    blocks = x.reshape(n, oh, 2, ow, 2, c).transpose(0, 1, 3, 2, 4, 5)
    flat = blocks.reshape(n, oh, ow, 4, c)
    idx = flat.argmax(axis=3)                       # first occurrence, numpy rule
    g = np.zeros_like(flat)
    np.put_along_axis(g, idx[:, :, :, None, :], dy.reshape(n, oh, ow, 1, c), axis=3)
    return g.reshape(n, oh, ow, 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(n, h, w, c)


# ------------------------------------------------------------------- drivers
def run_bwd(dev, x, w, dy, shape, stride, pad):
    """One conv_bwd: dX and dW in one compute pass, no host sync inside it.

    The weight goes up in the forward's (K, Cout) layout -- the buffer conv and
    conv_bwd both take -- so the transpose happens on the host once, as it would
    for a loaded backbone.
    """
    n, hin, win, cin, cout, kh, kw = shape
    k = cin * kh * kw
    wt = np.ascontiguousarray(w.reshape(cout, -1).T)
    s = {"x": dev.up(x), "w": dev.up(wt), "dy": dev.up(dy),
         "dx": dev.buf((n, hin, win, cin)), "dw": dev.buf((k, cout))}
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    dev.conv_bwd(cp, "x", "w", "dy", "dx", "dw", shape, stride=stride, pad=pad, scope=s)
    cp.end()
    dev.queue.submit([enc.finish()])
    return (dev.read("dx", (n, hin, win, cin), s),
            dev.read("dw", (k, cout), s))


def run_dx(dev, x, w, dy, shape, stride, pad):
    """Drive conv2d_dx alone, with the uniform conv_bwd would have built.

    Repeated here rather than reaching into conv_bwd because conv_bwd refuses
    this shape (its dW needs Cout % 4 == 0); the packing is the kernel's
    contract, so a check that repeats it is also a check on the comment there.
    """
    n, hin, win, cin, cout, kh, kw = shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    wt = np.ascontiguousarray(w.reshape(cout, -1).T)
    s = {"w": dev.up(wt), "dy": dev.up(dy),
         "dx": dev.buf((n, hin, win, cin))}
    uni = U(n * hin * win, cin, kh * kw * cout, oh | ow << 16,
            hin | win << 16, cout,
            stride | kh << 8 | pad << 16 | kw << 24, 0)
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    dev.dispatch(cp, "conv2d_dx", ["dy", "w", "dx"], uni,
                 ((cin + 63) // 64, (n * hin * win + 63) // 64), scope=s)
    cp.end()
    dev.queue.submit([enc.finish()])
    return dev.read("dx", (n, hin, win, cin), s)


def im2col(x, shape, stride, pad):
    """(M, K) with the forward's k = ic*ksz + t, in float32 like the buffer."""
    n, hin, win, cin, cout, kh, kw = shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    ksz = kh * kw
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    a = np.empty((n * oh * ow, cin * ksz), np.float32)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, i:i + stride * oh:stride, j:j + stride * ow:stride, :]
            a[:, np.arange(cin) * ksz + i * kw + j] = patch.reshape(-1, cin)
    return a


def operand(x, w, dy, shape, stride, pad):
    """(M_in, ksz*Cout) and (ksz*Cout, Cin): dX as one matmul, the other route.

    Row p is input pixel p and column t*Cout + oc is the dY entry tap t reads
    there, which is what conv2d_dx generates inside its loader.
    """
    n, hin, win, cin, cout, kh, kw = shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    dyp = dy.reshape(n, oh, ow, cout)
    ksz = kh * kw
    g = np.zeros((n * hin * win, ksz * cout), np.float32)
    wred = np.empty((ksz * cout, cin), np.float32)
    for i in range(kh):
        for j in range(kw):
            t = i * kw + j
            wred[t * cout:(t + 1) * cout, :] = w[:, :, i, j]
            vh = [ih for ih in range(hin)
                  if ih + pad - i >= 0 and (ih + pad - i) % stride == 0
                  and (ih + pad - i) // stride < oh]
            vw = [iw for iw in range(win)
                  if iw + pad - j >= 0 and (iw + pad - j) % stride == 0
                  and (iw + pad - j) // stride < ow]
            if not vh or not vw:
                continue
            ohs = [(ih + pad - i) // stride for ih in vh]
            ows = [(iw + pad - j) // stride for iw in vw]
            for b in range(n):
                rows = ((b * hin + np.array(vh))[:, None] * win
                        + np.array(vw)[None, :]).reshape(-1)
                g[rows, t * cout:(t + 1) * cout] = \
                    dyp[b][np.ix_(ohs, ows)].reshape(-1, cout)
    return g, wred


def gemm_route(dev, a, b, shape_out, m, nn, kk, ast, bst):
    """C = A@B through the generic gemm, for the cross-checks."""
    s = {"a": dev.up(a), "b": dev.up(b), "c": dev.buf((m, nn))}
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    dev.gemm(cp, "a", "b", "c", m, nn, kk, ast, bst, scope=s)
    cp.end()
    dev.queue.submit([enc.finish()])
    return dev.read("c", shape_out, s)


# ---------------------------------------------------------------------- bars
def measure(got, want, floor_ref):
    """(error, bar, floor), all relative to the reference's own magnitude.

    ``floor_ref`` is this formula evaluated in float32; its distance from the
    float64 answer is the rounding a float32 evaluation of it cannot avoid, and
    the bar is 32x that (and never below 2e-6). The bar is fixed by the floor
    before ``got`` is looked at, so a kernel cannot move its own goal posts.
    """
    scale = np.abs(want).max()
    floor = np.abs(floor_ref - want).max() / scale
    bar = max(32 * floor, 2e-6)
    return np.abs(got - want).max() / scale, bar, floor


CASES = [
    # name,                N, H,  W, Cin, Cout, KH, KW, stride, pad
    ("vgg first 3x3x3-64", 1, 224, 224, 3, 64, 3, 3, 1, 1),
    ("64-128 3x3 16x16", 1, 16, 16, 64, 128, 3, 3, 1, 1),
    ("stride 2 pad 0", 2, 20, 20, 32, 64, 3, 3, 2, 0),
    ("stride 2 pad 1", 1, 15, 15, 32, 64, 3, 3, 2, 1),
]


def main():
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    rng = np.random.RandomState(11)
    worst = 0.0

    for name, n, hin, win, cin, cout, kh, kw, stride, pad in CASES:
        shape = (n, hin, win, cin, cout, kh, kw)
        oh, ow = out_size(hin, win, kh, kw, stride, pad)
        m = n * oh * ow
        x = rng.uniform(-1, 1, (n, hin, win, cin)).astype(np.float32)
        w = rng.uniform(-1, 1, (cout, cin, kh, kw)).astype(np.float32)
        dy = rng.uniform(-1, 1, (m, cout)).astype(np.float32)
        k = cin * kh * kw

        want_dx = ref_dx(x.astype(np.float64), w.astype(np.float64),
                         dy.astype(np.float64), stride, pad)
        want_dw = ref_dw(x.astype(np.float64), w.astype(np.float64),
                         dy.astype(np.float64), stride, pad)
        floor_dx = ref_dx(x, w, dy, stride, pad)
        floor_dw = ref_dw(x, w, dy, stride, pad)

        got_dx, got_dw = run_bwd(dev, x, w, dy, shape, stride, pad)

        # the split conv_bwd picks: same expressions, printed so a case that
        # silently runs one chunk cannot look like a case that runs many
        tiles = ((cout + 63) // 64) * ((k + 63) // 64)
        split = min(-(-512 // tiles), max(1, m // 64))
        split = -(-m // (-(-m // split)))

        for label, got, want, alt in (
                ("dX", got_dx, want_dx, floor_dx),
                ("dW", got_dw, want_dw, floor_dw)):
            d, bar, floor = measure(got, want, alt)
            worst = max(worst, d / bar)
            print(f"{name:<20} {'x'.join(map(str, shape)):<24} K={k:<5} "
                  f"split={split:<4} {label} {d:8.2e} floor {floor:6.1e} "
                  f"bar {bar:6.1e}  {'ok' if d < bar else 'FAIL'}", flush=True)

    # Cout % 4 != 0: dX has no width precondition, dW refuses.
    name = "cout 6 (no vec4)"
    n, hin, win, cin, cout, kh, kw, stride, pad = 2, 8, 12, 12, 6, 3, 3, 1, 1
    shape = (n, hin, win, cin, cout, kh, kw)
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    x = rng.uniform(-1, 1, (n, hin, win, cin)).astype(np.float32)
    w = rng.uniform(-1, 1, (cout, cin, kh, kw)).astype(np.float32)
    dy = rng.uniform(-1, 1, (n * oh * ow, cout)).astype(np.float32)
    want = ref_dx(x.astype(np.float64), w.astype(np.float64),
                  dy.astype(np.float64), stride, pad)
    got = run_dx(dev, x, w, dy, shape, stride, pad)
    d, bar, floor = measure(got, want, ref_dx(x, w, dy, stride, pad))
    worst = max(worst, d / bar)
    print(f"{name:<20} {'x'.join(map(str, shape)):<24} K={cin * kh * kw:<5} "
          f"{'':<10} dX {d:8.2e} floor {floor:6.1e} bar {bar:6.1e}  "
          f"{'ok' if d < bar else 'FAIL'}", flush=True)
    try:
        sb = {"x": dev.up(x), "w": dev.up(np.ascontiguousarray(
                  w.reshape(cout, -1).T)), "dy": dev.up(dy),
              "dx": dev.buf(x.shape), "dw": dev.buf((cin * kh * kw, cout))}
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        dev.conv_bwd(cp, "x", "w", "dy", "dx", "dw", shape,
                     stride=stride, pad=pad, scope=sb)
        cp.end()
        refused = False
    except ValueError:
        refused = True
    print(f"{'':<20} {'conv_bwd on Cout=6':<24} {'':<12}"
          f"{'refused' if refused else 'NOT REFUSED'}"
          f"  {'ok' if refused else 'FAIL'}", flush=True)
    worst = max(worst, 0.0 if refused else 1e9)

    # max pool backward. Quantised input so ties are frequent, and compared for
    # equality: a gradient scatter copies dY and rounds nothing. Two shapes,
    # because the pool grew a grid stride for STASCAN's batch: the second has
    # 6*112*112*64 = 4.8M outputs, 75,264 workgroups, and is swept in two
    # rounds -- the one path the forward's row in check_conv does not reach.
    for n, h, w, c in ((1, 32, 32, 64), (6, 224, 224, 64)):
        xp = np.round(rng.uniform(-2, 2, (n, h, w, c)), 1).astype(np.float32)
        gy = rng.uniform(-1, 1, (n, h // 2, w // 2, c)).astype(np.float32)
        s = {"x": dev.up(xp), "y": dev.buf((n, h // 2, w // 2, c)),
             "dy": dev.up(gy), "dx": dev.buf((n, h, w, c))}
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        dev.maxpool(cp, "x", "y", (n, h, w, c), scope=s)
        dev.maxpool_bwd(cp, "x", "dy", "dx", (n, h, w, c), scope=s)
        cp.end()
        dev.queue.submit([enc.finish()])
        got = dev.read("dx", (n, h, w, c), s)
        fwd = dev.read("y", (n, h // 2, w // 2, c), s)
        want = ref_pool_bwd(xp, gy)
        same = np.array_equal(got, want)
        blocks = xp.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 2, 4, 5)
        gb = got.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 2, 4, 5)
        flat = blocks.reshape(n, h // 2, w // 2, 4, c)
        gflat = gb.reshape(n, h // 2, w // 2, 4, c)
        sel = gflat != 0
        one = np.array_equal(sel.sum(axis=3),
                             np.ones((n, h // 2, w // 2, c), np.int64))
        picked = (flat * sel).sum(axis=3)
        onmax = np.array_equal(picked, fwd)
        ties = int((np.sort(flat, axis=3)[..., 3, :]
                    == np.sort(flat, axis=3)[..., 2, :]).sum())
        pool_ok = same and one and onmax
        worst = max(worst, 0.0 if pool_ok else 1e9)
        out = n * (h // 2) * (w // 2) * c
        rounds = -(-out // (65535 * 64))
        print(f"{'maxpool_back 2x2':<20} "
              f"{'x'.join(map(str, (n, h, w, c))):<24} rounds {rounds} "
              f"ties={ties:<6} {'exact' if same else 'MISMATCH':<10} "
              f"{'one-per-window' if one else 'COUNT WRONG':<15}"
              f"{'on the forward max' if onmax else 'NOT ON MAX'}"
              f"  {'ok' if pool_ok else 'FAIL'}", flush=True)

    worst = max(worst, main_cross(dev, rng), fd_witness(rng))

    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1.0 else 'FAIL'}")
    return worst


def main_cross(dev, rng):
    """The two gradients through a different multiplication on the same data.

    The shape is small but not degenerate: 16x16 with K=72 gives dW 2 output
    tiles and a 256-long reduction, so conv_bwd splits it into 4 chunks and the
    partial sums are grouped differently from the gemm's -- a cross-check that
    only bit-compares one accumulation order would agree trivially.

    Returns the worst of the two, as a fraction of its bar (2e-5): both sides are
    float32 and sum in a different order, so they cannot agree bitwise.
    """
    shape = (1, 16, 16, 8, 16, 3, 3)
    stride, pad = 1, 1
    n, hin, win, cin, cout, kh, kw = shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    m, k = n * oh * ow, cin * kh * kw
    x = rng.uniform(-1, 1, (n, hin, win, cin)).astype(np.float32)
    w = rng.uniform(-1, 1, (cout, cin, kh, kw)).astype(np.float32)
    dy = rng.uniform(-1, 1, (m, cout)).astype(np.float32)
    got_dx, got_dw = run_bwd(dev, x, w, dy, shape, stride, pad)
    want_dx = ref_dx(x.astype(np.float64), w.astype(np.float64),
                     dy.astype(np.float64), stride, pad)
    want_dw = ref_dw(x.astype(np.float64), w.astype(np.float64),
                     dy.astype(np.float64), stride, pad)

    # dW: A^T @ dY with A the im2col matrix, through the generic gemm (TN).
    a = im2col(x, shape, stride, pad)
    alt = gemm_route(dev, a, dy, (k, cout), k, cout, m, (1, k), (cout, 1))
    e_dw = np.abs(alt - got_dw).max() / np.abs(want_dw).max()
    print(f"{'dW vs gemm(im2col)':<20} {str(shape):<24} {'':<11} {'':<8} "
          f"{'':<10} agrees {e_dw:8.2e}  {'ok' if e_dw < 2e-5 else 'FAIL'}",
          flush=True)

    # dX: the operand conv2d_dx generates, materialised, through the same gemm.
    g, wred = operand(x, w, dy, shape, stride, pad)
    mi = n * hin * win
    alt = gemm_route(dev, g, wred, (mi, cin), mi, cin, kh * kw * cout,
                     (kh * kw * cout, 1), (cin, 1))
    e_dx = np.abs(alt.reshape(got_dx.shape) - got_dx).max() / np.abs(want_dx).max()
    print(f"{'dX vs gemm(operand)':<20} {str(shape):<24} {'':<11} {'':<8} "
          f"{'':<10} agrees {e_dx:8.2e}  {'ok' if e_dx < 2e-5 else 'FAIL'}",
          flush=True)
    return max(e_dw, e_dx) / 2e-5


def fd_witness(rng):
    """Central differences of the forward reference in float64, no GPU.

    This is the witness on the reference itself: ref_dx/ref_dw were derived by
    hand, while the finite difference of ``check_conv.reference`` is the
    definition of the derivative and shares no code with them. 2e-6 relative is
    the h=1e-5 truncation (h^2/6 of a smooth term) plus round-off, not a fitted
    number.
    """
    shape = (1, 5, 4, 2, 4, 2, 2)
    stride, pad = 1, 1
    n, hin, win, cin, cout, kh, kw = shape
    oh, ow = out_size(hin, win, kh, kw, stride, pad)
    m = n * oh * ow
    x = rng.uniform(-1, 1, (n, hin, win, cin)).astype(np.float64)
    w = rng.uniform(-1, 1, (cout, cin, kh, kw)).astype(np.float64)
    dy = rng.uniform(-1, 1, (m, cout)).astype(np.float64)
    h = 1e-5

    def loss():
        return float(np.sum(dy * ref_conv(x, w, stride, pad)))

    gx = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        old = x[i]
        x[i] = old + h
        up = loss()
        x[i] = old - h
        dn = loss()
        x[i] = old
        gx[i] = (up - dn) / (2 * h)
    gw = np.zeros_like(w)
    for i in np.ndindex(*w.shape):
        old = w[i]
        w[i] = old + h
        up = loss()
        w[i] = old - h
        dn = loss()
        w[i] = old
        gw[i] = (up - dn) / (2 * h)

    ax = ref_dx(x, w, dy, stride, pad)
    aw = ref_dw(x, w, dy, stride, pad)
    gwr = gw.reshape(cout, -1).T            # the same (K, Cout) ref_dw returns
    ex = np.abs(gx - ax).max() / np.abs(ax).max()
    ew = np.abs(gwr - aw).max() / np.abs(aw).max()
    ok = max(ex, ew) < 2e-6
    print(f"{'finite diff (float64)':<20} {str(shape):<24} {'':<11} {'':<8} "
          f"{'':<10} dX {ex:8.2e}  dW {ew:8.2e}  {'ok' if ok else 'FAIL'}",
          flush=True)
    return max(ex, ew) / 2e-6


if __name__ == "__main__":
    raise SystemExit(0 if main() < 1.0 else 1)
