"""T4 central ROI benchmark. Run freeze once, then score against the sealed archive."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np

from statools._stadiffuser_input import _build_graph, _prepare, encode
from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, Simulate
from statools.kernels.stadiffuser._mlp import MLPSample
from statools.kernels.stadiffuser._pipeline import _sample, _train_autoencoder, _train_denoiser

SEEDS = (2024, 2025, 2026)
TRAIN = (1, 2, 3, 5, 6, 8, 9, 13, 14)
ARMS = (("mlp256", "continuous"), ("mlp256", "quantized"), ("unet", "quantized"))
CASES = {
    "standard": (TRAIN, (7, 4, 11)),
    "wide": (tuple(i for i in TRAIN if i not in (6, 8)), (7,)),
}


def rows(f, ids):
    g = f["layers/counts"]
    p = g["indptr"][:]
    out = []
    for i in ids:
        sl = slice(p[i], p[i + 1])
        out.append(
            np.bincount(g["indices"][sl], weights=g["data"][sl], minlength=g.attrs["shape"][1])
        )
    return np.asarray(out, np.float32)


def roi(f, planes):
    c = f["obsm/spatial"][:]
    mask = np.isin(f["obs/slice_id"][:], planes) & (np.max(abs(c[:, :2]), axis=1) < 3)
    return np.flatnonzero(mask), c[mask] * 100.0


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(f, root, gap, seed):
    planes, targets = CASES[gap]
    ids, c = roi(f, planes)
    x, genes = _prepare(rows(f, ids), 500, "seurat")
    src, dst, *_ = _build_graph(c, 155)
    dev = Device()
    rng = np.random.RandomState(seed)
    ae, z, recon, losses, w = _train_autoencoder(dev, x, src, dst, rng, 30)
    state = rng.get_state()
    result = {"train": ids, "genes": genes, "recon": recon, "ae_losses": losses, "coords": c}
    weights = ae.params_now()
    result.update({"ae." + k: v for k, v in weights.items()})
    for net, mode in ARMS:
        rng.set_state(state)
        codes, frame = encode(c, 100.0, 10.0, mode)
        t = time.perf_counter()
        model, loss, _, init = _train_denoiser(dev, z, codes, rng, 20, denoiser=net)
        dev.queue.on_submitted_work_done_sync()
        key = net + "_" + mode
        result[key + "_loss"] = loss
        print(gap, seed, key, len(ids), "train", time.perf_counter() - t, flush=True)
        for target in targets:
            qi, qc = roi(f, [target])
            srcq, dstq, degree, _ = _build_graph(qc, 155)
            assert degree.min() > 0
            q, _ = encode(qc, 100.0, 10.0, mode, frame)
            sim = MLPSample if net == "mlp256" else Simulate
            tq = sim(dev, len(q), init, q, shared=model.shared_buffers())
            decoder = Autoencoder(dev, len(q), w, srcq, dstq, shared=ae.shared_buffers())
            result[f"ids{target}"] = qi
            result[f"coords{target}"] = qc
            t = time.perf_counter()
            draws = []
            for draw in range(10):
                latent = _sample(tq, len(q), 41000 + draw, 100, "ddim")
                draws.append(decoder.decode(latent))
                if not draw:
                    first = time.perf_counter() - t
            assert np.isfinite(draws).all()
            result[f"{key}_{target}"] = np.stack(draws)
            print(target, "first/repeat", first, (time.perf_counter() - t - first) / 9, flush=True)
            decoder.release()
        model.release()
    path = root / f"{gap}-{seed}.npz"
    np.savez(path, **result)
    path.with_suffix(".sha256").write_text(checksum(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("freeze", "score"))
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    with h5py.File(a.input) as f:
        if a.phase == "freeze":
            a.output.mkdir(parents=True)
            for gap in CASES:
                for seed in SEEDS:
                    freeze(f, a.output, gap, seed)
        else:
            from _stadiffuser_scores import score

            for gap in CASES:
                for seed in SEEDS:
                    path = a.output / f"{gap}-{seed}.npz"
                    if checksum(path) != path.with_suffix(".sha256").read_text():
                        raise ValueError(path)
            print(json.dumps(score(f, a.output, CASES, SEEDS, ARMS, rows), allow_nan=False))


if __name__ == "__main__":
    main()
