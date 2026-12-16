"""Post-freeze scoring only. One registered XY location per spatial bin."""

import numpy as np

from statools._stadiffuser_input import _build_graph
from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder
from statools.prep import normalise


def corr(x, y, axis):
    x, y = x.astype(float), y.astype(float)
    x -= x.mean(axis, keepdims=True)
    y -= y.mean(axis, keepdims=True)
    d = np.sqrt((x * x).sum(axis) * (y * y).sum(axis))
    keep = d > 0
    return float(((x * y).sum(axis)[keep] / d[keep]).mean()), int(keep.sum())


def rms(x):
    return np.sqrt(np.mean(x.astype(float) ** 2, axis=(-2, -1)))


def metrics(draws, ref):
    mean = draws.mean(0)
    shuffle = np.random.RandomState(890).permutation(len(mean))
    centered = ref - ref.mean(0)
    rows = []
    for x in [*draws, mean]:
        spatial, valid = corr(x, ref, 0)
        rows.append(
            {
                "spot": corr(x, ref, 1)[0],
                "spatial": spatial,
                "valid_genes": valid,
                "centered": corr(x - x.mean(0), centered, 1)[0],
                "shuffled_spot": corr(x[shuffle], ref, 1)[0],
                "shuffled_spatial": corr(x[shuffle], ref, 0)[0],
            }
        )
    return {
        "draws": rows[:-1],
        "mean": rows[-1],
        "draw_rms_sd": float(rms(draws.std(0, ddof=1))),
        "energy": float(rms(draws - ref).mean() - 0.5 * rms(draws[:, None] - draws).mean()),
    }


def reconstruction(dev, archive, target, matrix):
    w = {k[3:]: archive[k] for k in archive if k.startswith("ae.")}
    src, dst, *_ = _build_graph(archive[f"coords{target}"], 155)
    model = Autoencoder(dev, len(matrix), w, src, dst)
    _, recon = model.run(matrix)
    model.release()
    return recon


def score(f, root, cases, seeds, arms, rows):
    dev = Device()
    out = []
    for gap, (_, targets) in cases.items():
        with np.load(root / f"{gap}-{seeds[0]}.npz") as fixed:
            for target in targets:
                ids = fixed[f"ids{target}"]
                coords = fixed[f"coords{target}"]
                assert len(np.unique(coords[:, :2], axis=0)) == len(ids)
                np.testing.assert_array_equal(coords, f["obsm/spatial"][:][ids] * 100)
                raw = normalise(rows(f, ids))[:, fixed["genes"]]
                common = reconstruction(dev, fixed, target, raw)
                for seed in seeds:
                    with np.load(root / f"{gap}-{seed}.npz") as a:
                        np.testing.assert_array_equal(a["genes"], fixed["genes"])
                        np.testing.assert_array_equal(a[f"ids{target}"], ids)
                        own = reconstruction(dev, a, target, raw)
                        for net, mode in arms:
                            draws = a[f"{net}_{mode}_{target}"]
                            for name, ref in (("raw", raw), ("own", own), ("fixed", common)):
                                out.append(
                                    dict(
                                        gap=gap,
                                        target=target,
                                        seed=seed,
                                        model=net,
                                        conditioning=mode,
                                        reference=name,
                                        **metrics(draws, ref),
                                    )
                                )
    return out
