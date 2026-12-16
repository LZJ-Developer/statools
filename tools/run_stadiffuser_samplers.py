"""Post-hoc S07 schedule contrast. Require exact replay of frozen DDIM draws."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from _stadiffuser_scores import metrics, reconstruction
from run_stadiffuser_gap import checksum, rows

from statools._stadiffuser_input import _build_graph, _prepare, encode
from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, Simulate
from statools.kernels.stadiffuser._pipeline import _sample, _train_autoencoder, _train_denoiser
from statools.prep import normalise


def main(f, root):
    path = root / "standard-2024.npz"
    if checksum(path) != path.with_suffix(".sha256").read_text():
        raise ValueError(path)
    a = np.load(path)
    coords, qc = a["coords"], a["coords7"]
    train, genes = _prepare(rows(f, a["train"]), 500, "seurat")
    np.testing.assert_array_equal(genes, a["genes"])
    src, dst, *_ = _build_graph(coords, 155)
    dev, rng = Device(), np.random.RandomState(2024)
    ae, z, _, _, w = _train_autoencoder(dev, train, src, dst, rng, 30)
    c, frame = encode(coords, 100.0, 10.0, "quantized")
    q, _ = encode(qc, 100.0, 10.0, "quantized", frame)
    model, _, _, init = _train_denoiser(dev, z, c, rng, 20)
    tq = Simulate(dev, len(q), init, q, shared=model.shared_buffers())
    srcq, dstq, *_ = _build_graph(qc, 155)
    decoder = Autoencoder(dev, len(q), w, srcq, dstq, shared=ae.shared_buffers())
    draws = {}
    for sampler, steps in (("ddim", 100), ("ddpm", 100), ("ddpm", 1000)):
        pred = np.stack(
            [
                decoder.decode(_sample(tq, len(q), seed, steps, sampler))
                for seed in range(41000, 41010)
            ]
        )
        if sampler == "ddim":
            np.testing.assert_array_equal(pred, a["unet_quantized_7"])
        draws[sampler + str(steps)] = pred
    with (root / "samplers.npz").open("xb") as stream:
        np.savez(stream, **draws)
    raw = normalise(rows(f, a["ids7"]))[:, genes]
    fixed = reconstruction(dev, a, 7, raw)
    print(
        json.dumps(
            {k: {"raw": metrics(v, raw), "own_fixed": metrics(v, fixed)} for k, v in draws.items()},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with h5py.File(sys.argv[1]) as f:
        main(f, Path(sys.argv[2]))
