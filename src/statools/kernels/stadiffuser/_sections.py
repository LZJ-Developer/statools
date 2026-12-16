"""Shared-weight section training for E0 and E5. No dataset or storage policy."""

from contextlib import ExitStack
from itertools import pairwise

import numpy as np

from ._alignment import Pair, mutual
from ._autoencoder import Autoencoder
from ._counts import CountVAE, init_count
from ._mlp import MLPTrain, init_mlp
from ._weights import init_ae_weights


def _forward(model, rng, counts):
    if counts:
        if rng is None:
            mask = np.ones((model.n, model.H), "f")
            noise = np.zeros((model.n, model.L), "f")
        else:
            mask = (rng.random((model.n, model.H), dtype=np.float32) >= 0.1) / np.float32(0.9)
            noise = rng.standard_normal((model.n, model.L), dtype=np.float32)
        model.forward_count(mask, noise)
        return
    model.set_masks(
        None
        if rng is None
        else {k: rng.rand(model.e) >= prob for k, _, _, prob in model.gats if prob}
    )
    enc = model.dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    model.forward_layers(cp)
    cp.end()
    model.dev.submit(enc)


def _phase(dev, sections, weights, rng, counts, epochs, weight):
    paired = weight is not None
    with ExitStack() as cleanup:
        models = []
        for x, src, dst in sections:
            shared = models[0].shared_buffers() if models else None
            model = (CountVAE if counts else Autoencoder)(
                dev, len(x), weights, src, dst, shared=shared
            )
            cleanup.callback(model.release)
            (model.counts if counts else model.set_input)(x)
            models.append(model)
        pairs = []
        if paired:
            for a, b in pairwise(models):
                pair = Pair(a, b)
                cleanup.callback(pair.release)
                pairs.append(pair)

        def encode_all():
            for model in models:
                _forward(model, None, counts)
            return [model.latent() for model in models]

        step = 0
        for epoch in range(epochs):
            if paired and epoch % 50 == 0:
                matches = [mutual(a, b) for a, b in pairwise(encode_all())]
            beta = 1.0 if paired else epoch / (epochs - 1)
            for idx, a in enumerate(models[: len(models) - int(paired)]):
                a.lr = 5e-5 * (1 + np.cos(np.pi * epoch / epochs))
                a.step_no = step
                _forward(a, rng, counts)
                if paired:
                    pair = pairs[idx]
                    _forward(pair.b, rng, counts)
                    i, j = matches[idx]
                    draw = rng.integers if counts else rng.randint
                    pair.extra(i, j, (i + draw(1, a.n, len(i))) % a.n, weight)
                    if counts:
                        pair.b.backward_count(beta, True)
                    else:
                        pair.b.backward("triplet")
                if counts:
                    a.backward_count(beta, paired)
                elif paired:
                    a.backward("triplet")
                else:
                    a.backward()
                if paired:
                    pair.average()
                a.reduce()
                a.apply()
                step += 1
            stats = np.stack([m.stats() for m in models[: len(models) - int(paired)]])
            if not np.isfinite(stats).all():
                raise ValueError("nonfinite autoencoder loss or gradient")
        z = np.concatenate(encode_all())
        recon = np.concatenate(
            [m.read("expr", (m.n, m.G)) if counts else m.recon() for m in models]
        )
        return models[0].params_now(), z, recon, float(stats[:, 0].mean())


def autoencode(dev, sections, counts, seed, epochs, alignment):
    rng = np.random.default_rng(seed) if counts else np.random.RandomState(seed)
    weights = (init_count if counts else init_ae_weights)(rng, sections[0][0].shape[1])
    weights, z, recon, loss = _phase(dev, sections, weights, rng, counts, epochs, None)
    weight = 0.0
    if alignment:
        weight = 0.25 * loss / 0.33 if counts else 1.0
        if not counts:
            rng = np.random.RandomState((seed + 100) % 2**32)
        weights, z, recon, _ = _phase(dev, sections, weights, rng, counts, alignment, weight)
    return weights, z, recon, weight


def diffuse(dev, z, pos, seed, epochs):
    """Cosine schedule. Use full batches of 256 or the entire smaller panel."""
    half = np.ptp(z, 0) * 0.5
    if not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("constant or nonfinite latent dimension")
    center = z.min(0) + half
    target = (z - center) / half
    batch = min(256, len(z))
    weights = init_mlp(np.random.RandomState(seed))
    model = MLPTrain(dev, batch, weights, pos[:batch])
    order, noise, ts = [np.random.default_rng(seed * 1000 + i) for i in range(3)]
    try:
        for epoch in range(epochs):
            model.lr = 5e-5 * (1 + np.cos(np.pi * epoch / epochs))
            rows = order.permutation(len(z))[: len(z) // batch * batch]
            for idx in rows.reshape(-1, batch):
                dev.queue.write_buffer(model.b["spat"], 0, np.ascontiguousarray(pos[idx]))
                model.forward_step(
                    target[idx],
                    noise.standard_normal((batch, 32), dtype=np.float32),
                    ts.integers(1000, size=batch),
                )
                model.backward()
                model.reduce()
                model.apply()
            if not np.isfinite(model.stats()).all():
                raise ValueError("nonfinite denoiser loss or gradient")
        weights.update(model.params_now())
        weights.update(center=center, half=half)
        return weights, int(model.step_no)
    finally:
        model.release()
