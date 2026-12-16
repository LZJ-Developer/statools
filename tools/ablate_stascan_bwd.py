"""Time the actual STASCAN convolution backward dispatches separately.

Capture the production launch plan once per shape. Replay the input
gradient and weight gradient (including split reduction) independently.
These isolated medians include synchronization and do not add up to the
training step. Use tools.ablate_stascan for phase timings.

    python -m tools.ablate_stascan_bwd
"""
import time
from unittest.mock import patch

import numpy as np

from statools.kernels.core import U
from statools.kernels.stascan_net import CHANNELS, POOL_AFTER, StascanNet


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
        # Record the same kernels, splits, scratch buffers and grids as
        # training. In particular there is no gradient for the RGB input.
        with patch.object(dev, "dispatch") as record:
            dev.conv_bwd(None, net._src(i), f"c{i}_w", f"c{i}_h",
                         f"c{i}_dx" if i else None, f"c{i}_w_g",
                         (n, h, w, cin, cout, 3, 3), pad=1, scope=b)
        dx = [c for c in record.call_args_list if c.args[1].startswith("conv2d_dx")]
        dw = [c for c in record.call_args_list if c.args[1].startswith("conv2d_dw")
              or c.args[1] == "sumstack"]
        assert len(dx) == int(i > 0) and dw and dx + dw == record.call_args_list

        def replay(calls):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            for call in calls:
                dev.dispatch(cp, *call.args[1:], **call.kwargs)
            cp.end()
            dev.submit(enc)

        if dx:
            tdx += timed(f"c{i:2d} {dx[0].args[1]}", lambda dx=dx: replay(dx))
        tdw += timed(f"c{i:2d} {dw[0].args[1]}", lambda dw=dw: replay(dw))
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
            dev.colsum(cp, f"c{i}_h", f"c{i}_b_g", m, cout, scope=b)
            cp.end()
            dev.submit(enc)

        dy = f"pool{POOL_AFTER[i]}_d" if i in POOL_AFTER else f"c{i + 1}_dx"

        def fact(i=i, m=m, cout=cout, gb=gb, sb=sb, dy=dy):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "actg", [f"c{i}_h", f"c{i}_h",
                                      dy], U(m * cout, 0, sb), gb,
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
