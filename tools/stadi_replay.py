"""Replay a frozen denoiser without training. Compare samplers on common initial noise."""

import sys
import time

import numpy as np
from stadi_diffusion import coords, encode, predict
from stadi_sections import ROOT, TRAIN, Device


def replay(dev, seed):
    base = ROOT / str(seed)
    run = "w1_300-scaled-41-500"
    source = base / run
    _, frame = encode(coords(TRAIN), 1.0, 0.1, "continuous")
    with np.load(source / "dn.npz") as fd:
        w = {k: fd[k] for k in fd if k not in ("center", "half")}
        c, h = fd["center"], fd["half"]
    q = coords([7])
    for sampler in ("ddim", "ddpm"):
        dest = base / (run + "-" + sampler)
        dest.mkdir()
        start = time.monotonic()
        z = predict(dev, w, frame, q, 41, sampler=sampler, draws=10) * h + c
        print(seed, sampler, time.monotonic() - start)
        if sampler == "ddim":
            np.testing.assert_array_equal(z[:3], np.load(source / "7_0.npy"))
        np.save(dest / "7_0", z)
        (dest / "done").touch()


if __name__ == "__main__":
    replay(Device(int(sys.argv[1])), int(sys.argv[2]))
