"""Score sealed draws using the AE4 raw gene mask and separately named references."""

import csv
import sys

import numpy as np
from stadi_freeze import runs, verify
from stadi_metrics import bins, data, normalise, plane, reconstruct, stats, unit, weights
from stadi_sections import ROOT, TRAIN, WIDE, Device


def reference(x, b):
    x = x.astype(float)
    return unit(b @ x), unit(x), unit(x.T), unit((x - x.mean(0)).T)


def score(dev, t, pattern):
    if t not in ([7] if WIDE else [7, 4, 11]):
        raise ValueError("unknown evaluation section")
    verify()
    train = data()
    p = np.concatenate([p for p, x in train])
    q, c = data([t], True)[0]
    y = normalise(c).astype(float)
    b = bins(q, p[:, :2].min(0))
    assert WIDE or len(b) == {7: 73, 4: 79, 11: 81}[t]
    perm = np.random.default_rng(27 + t).permutation(len(q))
    raw = reference(y, b)
    mask = (b @ y).std(0) > 1e-12
    variable = y.std(0) > 1e-12
    scale = (b @ y).var(0).mean()
    fixed = reference(reconstruct(dev, ROOT / "2024/w1_300.npz", q, c), b)

    def metrics(a, refs):
        a = a.astype(float)
        r = reference(a, b)
        out = {"sd_ratio": np.sqrt((b @ a).var(0).mean() / scale)}
        for name, ref in refs.items():
            out[name + "_r"] = (r[0] * ref[0]).sum(0)[mask].mean()
            out["gene_" + name] = (r[1] * ref[1]).sum(0)[variable].mean()
            out["profile_" + name] = (r[2] * ref[2]).sum(0).mean()
            out["shuffled_" + name] = (r[2][:, perm] * ref[2]).sum(0).mean()
            out["residual_" + name] = (r[3] * ref[3]).sum(0).mean()
        out["shuffled_bin"] = (unit(b @ a[perm]) * raw[0]).sum(0)[mask].mean()
        return out

    nearest = []
    hi = np.searchsorted(TRAIN, t)
    for i in (hi - 1, hi):
        s, x = train[i]
        nearest.append(x[((q[:, None, :2] - s[:, :2]) ** 2).sum(2).argmin(1)])
    avg = np.concatenate([x for _, x in train]).astype(float).mean(0)
    for key, x in [("nearest", np.mean(nearest, 0)), ("mean", np.broadcast_to(avg, y.shape))]:
        values = metrics(x, {"raw": raw})
        if key == "mean":
            for field in ("raw_r", "gene_raw", "residual_raw", "sd_ratio", "shuffled_bin"):
                values[field] = 0.0
        yield dict(run=key, draw=0, **values)
    for root in sorted(ROOT.glob("20??")):
        models = {}
        for path in sorted(root.glob(pattern)):
            if path.name not in set(runs()):
                continue
            stage = path.name.split("-")[0]
            if stage not in models:
                m = plane(dev, q, weights(root / (stage + ".npz")))
                _, rec = m.run(y.astype("f"))
                refs = {"raw": raw, "own": reference(rec, b), "fixed": fixed}
                models[stage] = m, refs
                yield dict(run=f"{root.name}/{stage}/rec", draw=0, **metrics(rec, {"raw": raw}))
                for j in range(3):
                    x = np.random.default_rng(9000 + t * 10 + j).binomial(c.astype(int), 0.5)
                    _, rec = m.run(normalise(x))
                    yield dict(
                        run=f"{root.name}/{stage}/split", draw=j, **stats(rec, normalise(c - x), b)
                    )
            m, refs = models[stage]
            for shuffle in (0, 1):
                if not (path / f"{t}_{shuffle}.npy").exists():
                    continue
                tag = f"{root.name}/{path.name}/{shuffle}"
                a = np.load(path / f"{t}_{shuffle}.expression.npy").astype(float)
                rms = lambda x: np.sqrt(np.mean(x * x))
                spread = np.mean([rms(a[i] - a[j]) for i in range(len(a)) for j in range(i)])
                energy = np.mean([rms(x - y) for x in a]) - 0.5 * spread
                for j, x in enumerate([*a, a.mean(0)]):
                    yield dict(
                        run=tag,
                        draw=j if j < len(a) else "mean",
                        diversity=np.sqrt(a.var(0).mean()),
                        energy=energy,
                        **metrics(x, refs),
                    )
        for m, _ in models.values():
            m.release()


if __name__ == "__main__":
    gpu, t, pattern, dest = sys.argv[1:]
    rows = list(score(Device(int(gpu)), int(t), pattern))
    with open(dest, "x") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
