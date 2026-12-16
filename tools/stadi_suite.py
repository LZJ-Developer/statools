"""Serial reproduction of the frozen T4 design, one AE seed per process."""

import sys

from stadi_align import align
from stadi_diffusion import job
from stadi_freeze import runs
from stadi_replay import replay
from stadi_sections import ROOT, WIDE, Device, fit


def suite(dev, seed):
    if seed not in (2024, 2025, 2026):
        raise ValueError("expected AE seed 2024, 2025 or 2026")
    root = ROOT / str(seed)
    root.mkdir(parents=True)
    fit(dev, seed, root)
    align(dev, seed, 1)
    if not WIDE:
        align(dev, seed, 0)
    for name in runs():
        if name.endswith(("-ddim", "-ddpm")):
            continue
        stage, mode, stream, epochs = name.split("-")
        job(dev, seed, stage, mode, int(stream), int(epochs))
    if not WIDE:
        replay(dev, seed)


if __name__ == "__main__":
    suite(Device(int(sys.argv[1])), int(sys.argv[2]))
