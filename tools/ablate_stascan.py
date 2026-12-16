"""stascan: where one 224^2 x 32 training step goes, layer by layer.

An ablation for ADR 0009's step 3 (layered measurement): the step is
forward -> loss -> backward -> SGD, and each of those is one submitted pass.
This times the four passes, then each of the thirteen convolutions on its own
(forward and backward) at the golden run's shape, so the conv kernel's share
of the backward is not guessed from the two totals.

    python -m tools.ablate_stascan
    python -m tools.ablate_stascan --compare-rgb
    python -m tools.ablate_stascan --compare-relu
"""
import argparse
import time

import numpy as np

from statools.kernels.stascan_net import CHANNELS, StascanNet


def timed(label, fn, reps=5, batches=7):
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


def count(label, fn, dev):
    """Dispatches + submits for one call of `fn`."""
    d, s = dev.dispatch, dev.submit
    n_d = [0]
    n_s = [0]

    def dispatch(*a, **k):
        n_d[0] += 1
        return d(*a, **k)

    def submit(*a, **k):
        n_s[0] += 1
        return s(*a, **k)

    dev.dispatch, dev.submit = dispatch, submit
    try:
        fn()
        dev.sync()
    finally:
        dev.dispatch, dev.submit = d, s
    print(f"  {label:<30} {n_d[0]:5d} dispatch  {n_s[0]:3d} submit")


def compare(net, x, y, *, relu):
    """Alternate full steps in both orders on one warmed-up device."""
    times = {"with": [], "without": []}
    backward = net.backward
    label = "retained preactivations" if relu else "RGB gradient"
    if relu:
        saved = sum(net.b[f"c{i}_y"].size for i in range(len(CHANNELS)))
        print("bytes saved without preactivations", saved)

    def with_rgb(*, input_grad):
        backward(input_grad=True)

    try:
        for i in range(17):
            for mode in (list(times) if i % 2 else reversed(times)):
                if relu:
                    net.capture_preactivations = mode == "with"
                else:
                    net.backward = with_rgb if mode == "with" else backward
                start = time.perf_counter()
                for _ in range(4):
                    net.train_step(x, y)
                net.dev.sync()
                if i:
                    times[mode].append((time.perf_counter() - start) * 250)
    finally:
        net.backward = backward
        net.capture_preactivations = relu
    for mode, samples in times.items():
        print(mode, label, "ms/step p10/p50/p90",
              np.percentile(samples, [10, 50, 90]))
    print("pairs faster without", label,
          int((np.asarray(times["with"]) > times["without"]).sum()), "/", len(times["with"]))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-rgb", action="store_true")
    group.add_argument("--compare-relu", action="store_true")
    args = parser.parse_args()
    n, size = 32, 224
    net = StascanNet(4, batch=n, size=size, seed=1234,
                     capture_preactivations=args.compare_relu)
    net.dev.sync()
    timed.dev = net.dev
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 1, (n, size, size, 3)).astype(np.float32)
    y = rng.randint(0, 4, n)
    net.set_input(x)
    net.train_step(x, y)          # compile shaders, fill buffers
    net.dev.sync()
    dev, b = net.dev, net.b

    if args.compare_rgb or args.compare_relu:
        compare(net, x, y, relu=args.compare_relu)
        return

    print("phase")
    tf = timed("forward", net.forward)
    tl = timed("loss", lambda: net.loss(y))

    def training_backward():
        net.backward(input_grad=False)

    tb = timed("backward", training_backward)
    ts = timed("step (sgd)", net.step)
    tot = tf + tl + tb + ts
    print(f"  {'sum':<30}{tot:9.2f} ms")

    print("\ndispatches")
    count("forward", net.forward, dev)
    count("loss", lambda: net.loss(y), dev)
    count("backward", training_backward, dev)
    count("step", net.step, dev)

    print("\nconv forward, per layer (the 3x3 itself, no bias/act/pool)")
    conv_f = 0.0
    for i, (cin, cout) in enumerate(CHANNELS):
        h, w = net.sizes[i]

        def f(i=i, cin=cin, cout=cout, h=h, w=w):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.conv(cp, net._src(i), f"c{i}_w", f"c{i}_h",
                     (n, h, w, cin, cout, 3, 3), pad=1, scope=b)
            cp.end()
            dev.submit(enc)

        conv_f += timed(f"c{i:2d} {cin:4d}->{cout:4d} {h:3d}x{w:<3d}", f)
    print(f"  {'conv forward total':<30}{conv_f:9.2f} ms")

    print("\nconv backward, per layer (dX except RGB, dW and split-k sum)")
    conv_b = 0.0
    for i, (cin, cout) in enumerate(CHANNELS):
        h, w = net.sizes[i]

        def f(i=i, cin=cin, cout=cout, h=h, w=w):
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.conv_bwd(cp, net._src(i), f"c{i}_w", f"c{i}_h",
                         f"c{i}_dx" if i else None,
                         f"c{i}_w_g", (n, h, w, cin, cout, 3, 3), pad=1,
                         scope=b)
            cp.end()
            dev.submit(enc)

        conv_b += timed(f"c{i:2d} {cin:4d}->{cout:4d} {h:3d}x{w:<3d}", f)
    print(f"  {'conv backward total':<30}{conv_b:9.2f} ms")

    print(f"\nconv fwd {conv_f:.2f} + bwd {conv_b:.2f} = {conv_f + conv_b:.2f} ms"
          f" of {tot:.2f} ms ({100 * (conv_f + conv_b) / tot:.0f}%)")


if __name__ == "__main__":
    main()
