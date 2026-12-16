"""E5 fixed-denoiser replay and pointwise decoding without target expression."""

import json
import sys
import time

import numpy as np
from stadi_diffusion import coords, encode
from stadi_metrics import weights
from stadi_sections import ROOT, Device

from statools.kernels.stadiffuser._counts import PointDecoder
from statools.kernels.stadiffuser._mlp import MLPSample
from statools.kernels.stadiffuser._pipeline import _sample

ARMS = ("hundred", "uniform", "ddpm", "permuted")


def replay(dev, ae, seed):
    base = ROOT / str(ae)
    root = base / f"e5-scaled-{seed}-500"
    if not (root / "done").exists():
        raise ValueError("unfinished training run")
    frame = json.loads((root / "frame.json").read_text())
    params = weights(base / "e5.npz")
    with np.load(root / "dn.npz") as d:
        w = {k: d[k] for k in d if k not in ("center", "half")}
        c, h = d["center"], d["half"]
    for t in (7, 4, 11):
        q = coords([t])
        pos, _ = encode(q, 1.0, 0.1, "continuous", frame)
        model = MLPSample(dev, len(q), w, pos)
        dec = PointDecoder(dev, len(q), params)
        for arm, steps in zip(ARMS, (100, 50, 1000, 100), strict=True):
            start = time.perf_counter()
            if arm == "permuted":
                z = np.load(root / f"{t}_1.npy")
            else:
                sampler = "ddpm" if steps == 1000 else "ddim"
                z = (
                    np.stack(
                        [_sample(model, len(q), 10000 * seed + j, steps, sampler) for j in range(3)]
                    )
                    * h
                    + c
                )
                if arm == "hundred":
                    np.testing.assert_array_equal(z, np.load(root / f"{t}_0.npy"))
            mid = time.perf_counter()
            pred = np.stack([dec.decode(v) for v in z])
            end = time.perf_counter()
            if not np.isfinite(pred).all():
                raise ValueError("nonfinite prediction")
            idx = np.random.default_rng(t * 100 + seed * 10).permutation(len(q))[: len(q) // 2]
            sub = PointDecoder(dev, len(idx), params)
            delta = sub.decode(z[0, idx]) - pred[0, idx]
            sub.release()
            if abs(delta).max() > 1e-4:
                raise ValueError("decoder depends on other queries")
            print(
                ae,
                seed,
                t,
                arm,
                mid - start,
                end - mid,
                np.sqrt(np.mean(delta**2)),
                abs(delta).max(),
            )
            np.save(root / f"{arm}{t}", pred)
        dec.release()
        model.release()
    (root / "decoded").touch()


if __name__ == "__main__":
    replay(Device(int(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]))
