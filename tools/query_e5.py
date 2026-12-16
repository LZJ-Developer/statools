"""Explicit research query on a frozen E5 bundle, no target graph or expression."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stadi_diffusion import encode
from stadi_freeze import digest
from stadi_metrics import weights

from statools.kernels.core import Device
from statools.kernels.stadiffuser._counts import PointDecoder
from statools.kernels.stadiffuser._mlp import MLPSample
from statools.kernels.stadiffuser._pipeline import _sample


def query(dev, bundle, xyz, seed, draws=1):
    """Return log1p(10000 * probability), preserving the caller's row order."""
    xyz = np.asarray(xyz, float)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not 1 <= len(xyz) <= 65535
        or not np.isfinite(xyz).all()
        or draws < 1
        or seed < 0
        or seed + draws > 2**32
    ):
        raise ValueError("expected nonempty finite T4 XYZ, positive draws and valid seeds")
    root = bundle.parent.parent
    seal = root / "freeze.json"
    manifest = json.loads(seal.read_text())
    ae = bundle.parent / "e5.npz"
    dn = bundle / "dn.npz"
    frame = bundle / "frame.json"
    for path in (ae, dn, frame):
        key = str(Path("exp") / path.relative_to(root))
        if digest(path) != manifest["sha256"][key]:
            raise ValueError("frozen checkpoint mismatch")
    f = json.loads(frame.read_text())
    if f != manifest["frame"]:
        raise ValueError("unexpected coordinate frame")
    pos, _ = encode(xyz, 1.0, 0.1, "continuous", f)
    with np.load(dn) as d:
        w = {k: d[k] for k in d if k not in ("center", "half")}
        c, h = d["center"], d["half"]
    model = MLPSample(dev, len(xyz), w, pos)
    decoder = PointDecoder(dev, len(xyz), weights(ae))
    times = []
    values = []
    try:
        for j in range(draws):
            start = time.perf_counter()
            z = _sample(model, len(xyz), seed + j, 100, "ddim")
            mid = time.perf_counter()
            values.append(decoder.decode(z * h + c))
            times.append((mid - start, time.perf_counter() - mid))
    finally:
        decoder.release()
        model.release()
    info = {
        "kind": "generated",
        "method": "E5-DDIM100",
        "scale": "log1p(10000*rho)",
        "genes": "T4 panel column order",
        "seed": seed,
        "draws": draws,
        "frame": f,
        "seal": digest(seal),
        "ae": digest(ae),
        "dn": digest(dn),
        "seconds_sample_decode": times,
    }
    return np.stack(values), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("points", type=Path, help="npz containing ids and registered xyz")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--gpu", type=int)
    a = parser.parse_args()
    with np.load(a.points, allow_pickle=False) as inputs:
        ids, xyz = inputs["ids"], inputs["xyz"]
    if ids.shape != (len(xyz),) or len(np.unique(ids)) != len(ids):
        raise ValueError("one unique object ID required per point")
    result, info = query(Device(a.gpu), a.bundle, xyz, a.seed, a.draws)
    with a.output.open("xb") as f:
        np.savez(f, ids=ids, xyz=xyz, expression=result, metadata=json.dumps(info))
