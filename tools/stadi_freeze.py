"""Seal whole-section runs before reading held-out counts. No truth arrays in this process."""

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from stadi_diffusion import coords, training_frame
from stadi_metrics import weights
from stadi_sections import ROOT, TRAIN, WIDE, Device, plane

MANIFEST = ROOT / "freeze.json"


def runs():
    yield "w1_300-scaled-41-500"
    if WIDE:
        return
    for seed in (42, 43):
        yield f"w1_300-scaled-{seed}-500"
    for mode in ("direct", "scaled"):
        for epochs in (25, 100):
            yield f"w1_300-{mode}-41-{epochs}"
    for mode in ("direct", "quantized"):
        yield f"w1_300-{mode}-41-500"
    for stage in ("pre200", "w1_10", "w1_50", "w0_300"):
        yield f"{stage}-scaled-41-500"
    for sampler in ("ddim", "ddpm"):
        yield "w1_300-scaled-41-500-" + sampler


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files():
    yield Path("fly.h5ad")
    code = Path(__file__).resolve().parents[1]
    yield from sorted((code / "src/statools").rglob("*.py"))
    yield from sorted((code / "tools").glob("stadi_*.py"))
    yield code / "tools/run_stadiffuser_gap.py"
    for seed in (2024, 2025, 2026):
        base = ROOT / str(seed)
        yield from sorted(base.glob("*.npz"))
        for name in runs():
            dest = base / name
            if not (dest / "done").is_file():
                raise ValueError(f"incomplete run {dest}")
            yield from sorted(dest.iterdir())


def hashes():
    code = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(code) if p.is_absolute() else p): digest(p) for p in files()}


def verify():
    seal = json.loads(MANIFEST.read_text())
    if hashes() != seal["sha256"]:
        raise ValueError("model, input, code or prediction changed since freeze")


def freeze(dev):
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    with h5py.File("fly.h5ad") as f:
        s = f["obs/slice_id"][:]
    order = {str(i): np.flatnonzero(s == i).tolist() for i in (*TRAIN, 7, 4, 11)}
    p = coords(TRAIN)
    for seed in (2024, 2025, 2026):
        base = ROOT / str(seed)
        for name in runs():
            dest = base / name
            if not (dest / "done").exists():
                raise ValueError(f"incomplete {dest}")
            replay = name.endswith(("-ddpm", "-ddim"))
            if not replay:
                kind = "quantized" if "quantized" in name else "continuous"
                _, frame = training_frame(p, kind)
                file = dest / "frame.json"
                if not file.exists():
                    file.write_text(json.dumps(frame))
                if json.loads(file.read_text()) != frame or not (dest / "dn.npz").exists():
                    raise ValueError(dest)
            for t in [7] if WIDE or replay else [7, 4, 11]:
                q = coords([t])
                if np.intersect1d(p[:, 2], q[:, 2]).size:
                    raise ValueError("query plane present during training")
                m = plane(dev, q, weights(base / (name.split("-")[0] + ".npz")))
                for shuffled in [0] if replay else [0, 1]:
                    path = dest / f"{t}_{shuffled}.npy"
                    z = np.load(path)
                    if z.shape != (10 if replay else 3, len(q), 32):
                        raise ValueError(path)
                    pred = np.stack([m.decode(row) for row in z])
                    if not np.isfinite(pred).all():
                        raise ValueError(path)
                    np.save(path.with_suffix(".expression.npy"), pred)
                m.release()
        print("decoded", seed)
    manifest = {
        "train": TRAIN,
        "rows": order,
        "origin": p[:, :2].min(0).tolist(),
        "main": "w1_300-scaled, DDIM100, per-draw raw_r",
        "fixed": "2024/w1_300",
        "sha256": hashes(),
    }
    with MANIFEST.open("x") as f:
        json.dump(manifest, f, sort_keys=True)
    print(MANIFEST, digest(MANIFEST))


if __name__ == "__main__":
    freeze(Device(int(sys.argv[1])))
