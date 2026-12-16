"""Replay the measured E0 2024/41 subset from a SHA-verified local bundle."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stadi_diffusion import encode
from stadi_freeze import digest
from stadi_metrics import bins, plane, stats, weights
from stadi_sections import Device, data

from statools.kernels.stadiffuser._mlp import MLPSample
from statools.kernels.stadiffuser._pipeline import _sample


def replay(dev, out):
    seal = json.loads(Path("exp/freeze.json").read_text())
    base = Path("exp/2024")
    path = base / "w1_300-scaled-41-500"
    files = [Path("fly.h5ad"), base / "w1_300.npz", path / "dn.npz", path / "frame.json"]
    for f in files + [path / f"{t}_0.npy" for t in (7, 4, 11)]:
        if digest(f) != seal["sha256"][str(f)]:
            raise ValueError(f"frozen input mismatch {f}")
    with np.load(path / "dn.npz") as d:
        w = {k: d[k] for k in d if k not in ("center", "half")}
        c, h = d["center"], d["half"]
    frame = json.loads((path / "frame.json").read_text())
    values = {}
    print(dev.adapter.info)
    for t in (7, 4, 11):
        q, y = data([t])[0]
        b = bins(q, np.array(seal["origin"]))
        m = plane(dev, q, weights(base / "w1_300.npz"))
        pos, _ = encode(q, 1.0, 0.1, "continuous", frame)
        net = MLPSample(dev, len(q), w, pos)
        ref = np.load(path / f"{t}_0.npy")
        samples = []
        for j in [0, 0, 1, 2]:
            start = time.perf_counter()
            z = _sample(net, len(q), 410000 + j, 100, "ddim") * h + c
            mid = time.perf_counter()
            pred = m.decode(z)
            end = time.perf_counter()
            frozen = m.decode(ref[j])
            scores = stats(pred, y, b)
            samples.append((pred[::37], frozen[::37]))
            print(
                t,
                j,
                "ms",
                (mid - start) * 1000,
                (end - mid) * 1000,
                "max latent difference",
                abs(z - ref[j]).max(),
                "PCC",
                scores["bin_r"],
                scores["gene_r"],
            )
        values[str(t)] = np.asarray(samples[1:])
        m.release()
        net.release()
    with open(out, "xb") as f:
        np.savez(f, **values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    replay(Device(args.gpu), args.out)
