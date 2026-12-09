"""stascan backward, second cut: the conv's dX and dW apart, and the
non-conv passes that live beside them.

`ablate_stascan` found 277.9 ms per step: conv forward 65.4, conv backward
173.2, everything else 39.4. This splits those two remainders:

* conv_dx (gather over input positions) vs conv_dw (im2col over positions,
  split-k) per layer, at the golden shape;
* the per-layer bias-gradient `colsum`, which dispatches one workgroup per
  output channel and reads a strided column -- the parallelism suspect;
* one `actg`, `maxpool_bwd`, and the classifier's gemms, for scale.

The 277.9 ms baseline predates the 2026-12-03 re-tiling (8x8 blocks) and the
2026-12-07 split-geometry fix, so it is not comparable to today's step
(~143 ms); re-run `ablate_stascan` before quoting a step total. Re-run
2026-12-09, the split reads dX 49.5 ms vs dW 53.7 ms over 13 layers, the
colsum pass 3.2 ms and `actg` 3.2 ms in total, and `maxpool_bwd` 0.1 ms -- both
suspects are small, so the conv backward itself is the cost, roughly split
evenly between gather and im2col. The split lands on
`conv2d_dx_r8c8`/`conv2d_dw_r8c8` for wide layers rather than the 64-wide
fallback.

    python -m tools.ablate_stascan_bwd
"""
import time

import numpy as np

from statools.kernels.core import U
from statools.kernels.stascan_net import CHANNELS, StascanNet


def timed(label, fn, reps=3, batches=5):
    for _ in range(2):
        fn()
    dev = timed.dev
    dev.sync()
    xs = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dev.sync()
        xs.append((time.perf_counter() - t0) / reps * 1e3)
    xs.sort()
    print(f"  {label:<30}{xs[len(xs) // 2]:9.2f} ms", flush=True)
    return xs[len(xs) // 2]


def main():
    n, size = 32, 224
    net = StascanNet(4, batch=n, size=size, seed=1234)
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, (n, size, size, 3)).astype(np.float32)
    y = rng.randint(0, 4, n)
    net.set_input(x)
    net.train_step(x, y)
    net.dev.sync()
    dev, b = net.dev, net.b
    timed.dev = dev

    print("conv dX vs dW, per layer")
    tdx = tdw = 0.0
    for i, (cin, cout) in enumerate(CHANNELS):
        h, w = net.sizes[i]
        kh = kw = 3
        stride, pad = 1, 1
        oh = (h + 2 * pad - kh) // stride + 1
        ow = (w + 2 * pad - kw) // stride + 1
        k = cin * kh * kw
        m = n * oh * ow
        kred = kh * kw * cout

        def fdx(i=i, cin=cin, cout=cout, h=h, w=w, oh=oh, ow=ow, kred=kred):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "conv2d_dx", [f"c{i}_y", f"c{i}_w", f"c{i}_dx"],
                         U(n * h * w, cin, kred, oh | ow << 16,
                           h | w << 16, cout, 1 | 3 << 8 | 1 << 16 | 3 << 24, 0),
                         ((cin + 63) // 64, (n * h * w + 63) // 64), scope=b)
            cp.end()
            dev.submit(enc)

        # the same split rule Device.conv_bwd uses
        tiles = ((cout + 63) // 64) * ((k + 63) // 64)
        split = min(-(-512 // tiles), max(1, m // 64))
        length = -(-m // split)
        split = -(-m // length)

        def fdw(i=i, cin=cin, cout=cout, h=h, w=w, oh=oh, ow=ow, k=k, m=m,
                split=split, length=length):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            part = f"c{i}_w_g" if split == 1 else dev.scratch(split * k * cout)
            dev.dispatch(cp, "conv2d_dw", [net._src(i), f"c{i}_y", part],
                         U(k, cout, length, 0, h | w << 16, ow | cin << 16,
                           1 | 3 << 8 | 1 << 16 | 3 << 24, m),
                         ((cout + 63) // 64, (k + 63) // 64, split), scope=b)
            if split > 1:
                groups, gstride = dev.grid(k * cout)
                dev.dispatch(cp, "sumstack", [part, f"c{i}_w_g"],
                             U(k * cout, split, gstride), groups, scope=b)
            cp.end()
            dev.submit(enc)

        tdx += timed(f"c{i:2d} {cin:4d}->{cout:4d} dX", fdx)
        tdw += timed(f"c{i:2d} {cin:4d}->{cout:4d} dW (split {split})", fdw)
    print(f"  {'dX total':<30}{tdx:9.2f} ms")
    print(f"  {'dW total':<30}{tdw:9.2f} ms")

    print("\nthe per-layer non-conv passes")
    tac = tcs = 0.0
    for i, (cin, cout) in enumerate(CHANNELS):
        h, w = net.sizes[i]
        m = n * h * w
        gb, sb = dev.grid(m * cout)

        def fcol(i=i, m=m, cout=cout):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.colsum(cp, f"c{i}_y", f"c{i}_b_g", m, cout, scope=b)
            cp.end()
            dev.submit(enc)

        def fact(i=i, m=m, cout=cout, gb=gb, sb=sb):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "actg", [f"c{i}_y", f"c{i}_h",
                                      f"c{i}_dx"], U(m * cout, 0, sb), gb,
                         scope=b)
            cp.end()
            dev.submit(enc)

        tcs += timed(f"c{i:2d} colsum ({m * cout / 1e6:5.1f}M elems)", fcol)
        tac += timed(f"c{i:2d} actg   ({m * cout / 1e6:5.1f}M elems)", fact)
    print(f"  {'colsum total (13 layers)':<30}{tcs:9.2f} ms")
    print(f"  {'actg total (13 layers)':<30}{tac:9.2f} ms")

    def pool():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.maxpool_bwd(cp, "c12_h", "dfeat", "pool4_d", (n, 14, 14, 512),
                        scope=b)
        cp.end()
        dev.submit(enc)
    timed("maxpool_bwd (1, n=32)", pool)


if __name__ == "__main__":
    main()
