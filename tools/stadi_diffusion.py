"""Train one whole-stack MLP per budget with independently reset random streams."""

import json
import sys
import time

import h5py
import numpy as np
from stadi_sections import ROOT, SIZE, TRAIN, WIDE, Device

from statools._stadiffuser_input import encode
from statools.kernels.stadiffuser._mlp import MLPSample, MLPTrain, init_mlp
from statools.kernels.stadiffuser._pipeline import _sample

BATCH = 256


def coords(ids):
    with h5py.File("fly.h5ad") as f:
        s = f["obs/slice_id"][:]
        p = f["obsm/spatial"][:]
    return np.concatenate([p[s == i] for i in ids])


def target(z, mode):
    if mode not in ("direct", "scaled", "quantized") or not np.isfinite(z).all():
        raise ValueError("invalid conditioning arm or latent")
    if mode == "direct":
        return z, np.zeros(32, "f"), np.ones(32, "f")
    half = np.ptp(z, 0) * 0.5
    if np.any(half <= 0):
        raise ValueError("constant latent dimension")
    center = z.min(0) + half
    return (z - center) / half, center, half


def training_frame(p, encoding):
    codes, frame = encode(p, 1.0, 0.1, encoding)
    if encoding == "quantized":
        # Place the training XY range centrally in the table before fitting.
        # Preserve physical gaps and the Z origin. No query bounds used.
        pad = (999 - codes[:, :2].max(0)) // 2
        frame["origin"][:2] = (p[:, :2].min(0) - pad).tolist()
        frame["xy_padding"] = pad.tolist()
        codes, _ = encode(p, 1.0, 0.1, encoding, frame)
        frame["max_code"] = int(codes.max())
    return codes, frame


def train(dev, path, mode, seed, epochs):
    z, center, half = target(np.load(path)["z"], mode)
    p = coords(TRAIN)
    assert len(p) == len(z) == SIZE
    encoding = "quantized" if mode == "quantized" else "continuous"
    pos, frame = training_frame(p, encoding)
    w = init_mlp(np.random.RandomState(seed))
    if encoding == "quantized":
        table = MLPSample(dev, len(p), w, pos)
        pos = np.tile(table.read("spat", (len(p), 32)), (1, 2))
        table.release()
    model = MLPTrain(dev, BATCH, w, pos[:BATCH])
    order, noise, ts = [np.random.default_rng(seed * 1000 + i) for i in range(3)]
    start = time.monotonic()
    for ep in range(epochs):
        model.lr = 5e-5 * (1 + np.cos(np.pi * ep / epochs))
        for idx in order.permutation(len(p))[: len(p) // BATCH * BATCH].reshape(-1, BATCH):
            dev.queue.write_buffer(model.b["spat"], 0, np.ascontiguousarray(pos[idx]))
            model.forward_step(
                z[idx],
                noise.standard_normal((BATCH, 32), dtype=np.float32),
                ts.integers(1000, size=BATCH),
            )
            model.backward()
            model.reduce()
            model.apply()
        stats = model.stats()
        assert np.isfinite(stats).all()
        if ep == 0 or (ep + 1) % 25 == 0:
            print(path, mode, seed, epochs, ep + 1, model.step_no, stats, time.monotonic() - start)
    w.update(model.params_now())
    model.release()
    return w, center, half, frame


def predict(dev, w, frame, q, seed, permute=False, sampler="ddim", draws=3):
    pos, _ = encode(
        q,
        1.0,
        0.1,
        "quantized" if frame["encoding"] == "training-origin-v2" else "continuous",
        frame,
    )
    if permute:
        pos = pos[np.random.default_rng(27).permutation(len(q))]
    m = MLPSample(dev, len(q), w, pos)
    draws = np.stack(
        [
            _sample(m, len(q), seed * 10000 + j, 100 if sampler == "ddim" else 1000, sampler)
            for j in range(draws)
        ]
    )
    assert np.isfinite(draws).all()
    m.release()
    return draws


def job(dev, ae, stage, mode, seed, epochs):
    root = ROOT / str(ae)
    dest = root / f"{stage}-{mode}-{seed}-{epochs}"
    dest.mkdir()
    w, c, h, f = train(dev, root / (stage + ".npz"), mode, seed, epochs)
    np.savez(dest / "dn", center=c, half=h, **w)
    (dest / "frame.json").write_text(json.dumps(f))
    for t in [7] if WIDE else [7, 4, 11]:
        q = coords([t])
        for shuffle in (False, True):
            draws = predict(dev, w, f, q, seed, shuffle)
            np.save(dest / f"{t}_{int(shuffle)}", draws * h + c)
    (dest / "done").touch()


if __name__ == "__main__":
    gpu, ae, stage, mode, seed, epochs = sys.argv[1:]
    job(Device(int(gpu)), int(ae), stage, mode, int(seed), int(epochs))
