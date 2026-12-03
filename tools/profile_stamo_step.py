"""Where a tutorial-scale STAMO step spends its time (ADR 0009 step 3).

    python tools/profile_stamo_step.py [epochs]

Drives ``tools/run_l2_stamo_port.py`` at its tutorial widths with timers on the
phases a step runs -- the collate, ``Step.__init__`` and its parts, the device
step, the read-backs -- and prints the mean per step. Clustering is stubbed to
trivial labels: it is a fixed tail whose cost has nothing to do with the step,
and leaving it in would put a 5-minute constant in front of a 15-second
measurement.

The point of the numbers is the ranking, not the absolute value: a step that
spends 46% of its time allocating zeroed buffers is fixed in the allocator, and
one that spends it in ``Step.step`` is fixed in a kernel.
"""
from __future__ import annotations

import collections
import time

T = collections.defaultdict(float)
N = collections.defaultdict(int)


def _wrap(obj, name, key):
    f = getattr(obj, name)

    def g(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[key] += time.perf_counter() - t
            N[key] += 1

    setattr(obj, name, g)


def main(argv=None) -> int:
    import importlib.util
    import sys
    from pathlib import Path

    if argv is None:
        argv = sys.argv[1:]
    epochs = int(argv[0]) if argv else 1

    from statools import _clustering
    from statools.kernels import stamo as K
    from statools.kernels.core import Device

    for name in ("_mk_params", "_mk_modalities", "_mk_guidance", "_mk_disc",
                 "_mk_cos", "_mk_noise", "_seed_opt_state", "_mk_loss_edges"):
        _wrap(K.Step, name, name.lstrip("_"))
    _wrap(K._graph_host, "_spatial_edges", "spatial_edges")
    _wrap(K.Step, "_graph", "graph_build")
    _wrap(K.Graph, "__init__", "Graph.init")
    for name in ("step", "params", "optimizer_state"):
        _wrap(K.Step, name, "device_" + name)
    _wrap(K.Trainer, "train_step", "train_step")
    for name in ("submit", "buf", "up", "dispatch", "forget"):
        _wrap(Device, name, "dev_" + name)
    _wrap(K.AnnDataset, "__getitem__", "collate")
    _wrap(K.GraphDataset, "__getitem__", "collate")

    def _stub(latent, n_domains, *a, **k):
        import numpy as np
        n = np.asarray(latent).shape[0]
        return np.arange(n) % max(int(n_domains), 2), {"stub": True}

    _clustering.cluster = _stub

    spec = importlib.util.spec_from_file_location(
        "drv", str(Path(__file__).with_name("run_l2_stamo_port.py")))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)

    t0 = time.perf_counter()
    rc = drv.main([str(epochs)])
    wall = time.perf_counter() - t0
    steps = max(N["train_step"], 1)
    print(f"\nprofile over {N['train_step']} steps, {wall:.1f} s wall "
          f"(clustering stubbed)")
    for k in sorted(T, key=lambda k: -T[k]):
        if k == "train_step":
            continue
        print(f"  {k:<18s}{T[k] / steps * 1e3:8.1f} ms/step"
              f"{T[k]:9.1f} s total{N[k] / steps:8.1f}/step")
    print(f"  {'TOTAL step':<18s}{T['train_step'] / steps * 1e3:8.1f} ms/step"
          f"{T['train_step']:9.1f} s total")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
