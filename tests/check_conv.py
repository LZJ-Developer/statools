"""conv's acceptance test: both kernels against a float64 numpy reference.

Four shapes, chosen for the routes rather than for coverage theatre:

* VGG16's first layer -- N=1, 3x3x3 -> 64 on a 224 map, K=27. It routes to the
  tiled kernel; the untiled one is forced as well, so the smallest K still
  cross-checks both.
* a 64->128 layer on a 16x16 map, K=576: the same pair at a realistic K.
* stride 2 with pad 0, which packs a different pair of fields into ``p.g`` and
  changes the output size on both axes.
* Cout=6, the only route decision left: K=72 but Cout % 4 != 0, so the tiled
  path's vec4 stores cannot express the width and Device.conv must fall back.

Each shape is run through ``Device.conv`` (which picks a route) and then through
the *other* kernel explicitly, and the two GPU results are compared with each
other as well as with float64. Agreeing with float64 proves the kernel; the two
routes agreeing at the same shape proves the dispatch rule is a choice between
equivalents rather than a silent change of meaning.

The float32 floor is measured, not assumed: the reference is recomputed in
float32 and compared with its own float64 self. A convolution of a few hundred
nonzero products per output has no preconditioning left to blame a gap on, so
the bar is set at 32x that floor rather than tuned to the observed worst case.
"""
import numpy as np

from statools.kernels.core import Device, U


def reference(x, w, stride, pad):
    """(M, Cout) in float64, straight from the definition; x is NHWC."""
    n, hin, win, _ = x.shape
    cout, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    oh = (hin + 2 * pad - kh) // stride + 1
    ow = (win + 2 * pad - kw) // stride + 1
    out = np.zeros((n, cout, oh, ow), np.float64)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, i:i + stride * oh:stride, j:j + stride * ow:stride, :]
            out += np.einsum("nhwc,oc->nohw", patch, w[:, :, i, j])
    return out.transpose(0, 2, 3, 1).reshape(-1, cout)


def run(dev, x, wt, shape, stride, pad, route=None):
    """One dispatch; ``route`` forces a kernel so the two can be compared."""
    n, hin, win, cin, cout, kh, kw = shape
    xb = dev.up(np.ascontiguousarray(x))
    wb = dev.up(np.ascontiguousarray(wt))
    oh = (hin + 2 * pad - kh) // stride + 1
    ow = (win + 2 * pad - kw) // stride + 1
    m = n * oh * ow
    yb = dev.buf((m, cout))
    s = {"x": xb, "w": wb, "y": yb}
    seen = []
    real = dev.dispatch

    def spy(cp, name, bufs, uni, groups, scope=None):
        seen.append(name)
        real(cp, name, bufs, uni, groups, scope=scope)

    dev.dispatch = spy
    try:
        if route is None:
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            dev.conv(cp, "x", "w", "y", shape, stride=stride, pad=pad, scope=s)
            cp.end()
            dev.queue.submit([enc.finish()])
        else:
            k = cin * kh * kw
            uni = U(m, cout, k, 0, hin | win << 16, ow | cin << 16,
                    stride | kh << 8 | pad << 16 | kw << 24, oh * ow)
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            dev.dispatch(cp, route, ["x", "w", "y"], uni,
                         ((cout + 63) // 64, (m + 63) // 64)
                         if route == "conv2d" else (m + 63) // 64, scope=s)
            cp.end()
            dev.queue.submit([enc.finish()])
    finally:
        dev.dispatch = real
    y = np.frombuffer(dev.queue.read_buffer(yb, 0, m * cout * 4),
                      np.float32).reshape(m, cout)
    return y.astype(np.float64), seen[0]


CASES = [
    # name,               N, H, W, Cin, Cout, KH, KW, stride, pad, other route
    ("vgg first  3x3x3-64", 1, 224, 224, 3, 64, 3, 3, 1, 1, "conv_direct"),
    ("64-128 3x3 16x16", 1, 16, 16, 64, 128, 3, 3, 1, 1, "conv_direct"),
    ("stride 2 pad 0", 1, 20, 20, 32, 64, 3, 3, 2, 0, "conv_direct"),
    # Cout % 4 but not % 64: Device.conv keeps the 64-wide literal, the one
    # route the wider generated tiles never take. Without this row that kernel
    # is dispatched by no check at all.
    ("cout 32 (tiled fallback)", 1, 10, 10, 8, 32, 3, 3, 1, 1, "conv_direct"),
    ("cout 6 (no vec4)", 2, 8, 12, 12, 6, 3, 3, 1, 1, None),
]


def main():
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    rng = np.random.RandomState(7)
    worst = 0.0
    for name, n, hin, win, cin, cout, kh, kw, stride, pad, other in CASES:
        shape = (n, hin, win, cin, cout, kh, kw)
        x = rng.uniform(-1, 1, (n, hin, win, cin)).astype(np.float32)
        w = rng.uniform(-1, 1, (cout, cin, kh, kw)).astype(np.float32)
        wt = np.ascontiguousarray(w.reshape(cout, -1).T)   # (K, Cout)

        want = reference(x.astype(np.float64), w.astype(np.float64), stride, pad)
        scale = np.abs(want).max()
        floor = np.abs(reference(x, w, stride, pad) - want).max() / scale
        bound = bar(floor)
        got, route = run(dev, x, wt, shape, stride, pad)
        d = np.abs(got - want).max() / scale
        worst = max(worst, d / bound)
        print(f"{name:<20} {'x'.join(map(str, shape)):<26} K={cin * kh * kw:<5} "
              f"{route:<12} {d:8.2e}  floor {floor:6.1e}  "
              f"{'ok' if d < bound else 'FAIL'}", flush=True)

        if other is not None:
            alt, _ = run(dev, x, wt, shape, stride, pad, route=other)
            dd = np.abs(alt - got).max() / scale
            worst = max(worst, dd / bound)
            print(f"{'':<20} {other:<26} agrees with {route}: {dd:8.2e}"
                  f"  {'ok' if dd < bound else 'FAIL'}", flush=True)

    # max pool is exact -- a max moves no mantissa bit -- so it is compared for
    # equality, not against a bar. Two shapes: VGG's second stage, which fits
    # in one dispatch, and VGG's first stage six images deep, whose 4.8M
    # outputs are 75,264 workgroups -- 1.15x the 65,535 WebGPU allows, so that
    # row is the grid stride's own test (2 rounds; STASCAN's 32-image batch at
    # the same layer is 401,408 workgroups, 7 rounds).
    for n, h, w, c in ((1, 112, 112, 64), (6, 224, 224, 64)):
        xp = rng.uniform(-1, 1, (n, h, w, c)).astype(np.float32)
        s = {"x": dev.up(xp), "y": dev.buf((n, h // 2, w // 2, c))}
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        dev.maxpool(cp, "x", "y", (n, h, w, c), scope=s)
        cp.end()
        dev.queue.submit([enc.finish()])
        out = n * (h // 2) * (w // 2) * c
        got = np.frombuffer(dev.queue.read_buffer(s["y"], 0, out * 4),
                            np.float32).reshape(n, h // 2, w // 2, c)
        want = xp.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
        same = np.array_equal(got, want)
        worst = max(worst, 0.0 if same else 1e9)
        rounds = -(-out // (65535 * 64))
        print(f"{'maxpool 2x2':<20} {n}x{h}x{w}x{c:<18} rounds {rounds}  "
              f"{'exact' if same else 'MISMATCH':<12} "
              f"{'' if same else 'FAIL'}", flush=True)

    print(f"\nWORST OVERALL {worst:.2f}x its bar  "
          f"{'PASS' if worst < 1.0 else 'FAIL'}")
    return worst


def bar(floor):
    """32x the float32 floor, with a 2e-6 floor of its own for a tiny magnitude."""
    return max(32 * floor, 2e-6)


if __name__ == "__main__":
    raise SystemExit(0 if main() < 1.0 else 1)
