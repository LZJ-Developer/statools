"""Seal E5 predictions and score them on the AE4 measured and reconstructed references."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from replay_stadi_e5 import ARMS
from scipy.special import gammaln
from stadi_diffusion import coords, training_frame
from stadi_freeze import digest
from stadi_metrics import bins, normalise, reconstruct, stats, weights
from stadi_score import reference
from stadi_sections import ROOT, TRAIN, Device, data
from train_stadi_e5 import make

SEEDS = (2024, 2025, 2026)
STREAMS = (41, 42, 43)
FIXED = Path("../exp/2024/w1_300.npz")
SEAL = ROOT / "freeze.json"


def inventory():
    code = Path(__file__).resolve().parents[1]
    items = [Path("fly.h5ad"), FIXED]
    for seed in SEEDS:
        base = ROOT / str(seed)
        items.extend([base / "pre.npz", base / "e5.npz"])
        for s in STREAMS:
            path = base / f"e5-scaled-{s}-500"
            if not (path / "decoded").exists():
                raise ValueError(f"missing decoded predictions for {path}")
            for t in (7, 4, 11):
                for arm in ARMS:
                    pred = np.load(path / f"{arm}{t}.npy", mmap_mode="r")
                    if pred.shape != (3, len(coords([t])), 2000):
                        raise ValueError("wrong shape")
            items.extend(path.iterdir())
    items.extend((code / "src/statools").rglob("*.py"))
    for glob in ("stadi_*.py", "*_stadi_e5.py", "run_stadiffuser_gap.py"):
        items.extend((code / "tools").glob(glob))
    return {str(p.relative_to(code) if p.is_absolute() else p): digest(p) for p in items}


def freeze():
    prev = json.loads(Path("../exp/freeze.json").read_text())
    for f in ("fly.h5ad", "exp/2024/w1_300.npz"):
        if digest(Path("..") / f) != prev["sha256"][f]:
            raise ValueError("input or fixed reference differs from E0")
    _, frame = training_frame(coords(TRAIN), "continuous")
    for path in ROOT.glob("20??/e5-*/frame.json"):
        if json.loads(path.read_text()) != frame:
            raise ValueError("inconsistent conditioning")
    manifest = {
        "rows": prev["rows"],
        "train": TRAIN,
        "main": "hundred",
        "fixed": str(FIXED),
        "frame": frame,
        "sha256": inventory(),
    }
    with SEAL.open("x") as f:
        json.dump(manifest, f, sort_keys=True)
    print(digest(SEAL))


def likelihood(a, c, theta):
    # Post-hoc only. The inference path never receives the target depth.
    rho = np.expm1(a) / 1e4
    mu = rho * c.sum(1, keepdims=True)
    den = mu + theta
    ll = gammaln(theta + c) - gammaln(theta) - gammaln(1 + c)
    ll += theta * np.log(theta / den) + c * (np.log(mu.clip(1e-12)) - np.log(den))
    return -ll.mean()


def score(dev, t):
    if t not in (7, 4, 11) or inventory() != json.loads(SEAL.read_text())["sha256"]:
        raise ValueError("unknown section or freeze mismatch")
    q, c = data([t], True)[0]
    b = bins(q, coords(TRAIN)[:, :2].min(0))
    y = normalise(c).astype(float)
    perm = np.random.default_rng(27 + t).permutation(len(y))
    masks = [(b @ y).std(0) > 1e-12, y.std(0) > 1e-12]
    refs = {"raw": reference(y, b), "fixed": reference(reconstruct(dev, FIXED, q, c), b)}
    var = (b @ y).var(0).mean()
    depths = np.concatenate([counts.sum(1) for _, counts in data(counts=True)])
    for ae in SEEDS:
        base = ROOT / str(ae)
        for stage in ("pre", "e5"):
            w = weights(base / (stage + ".npz"))
            theta = np.exp(w["logtheta"].astype(float).clip(-8, 8))
            model = make(dev, w, q, c)
            _, rec = model.run_counts(c)
            yield dict(
                ae=ae,
                stage=stage,
                mode="recon",
                nll=likelihood(rec.astype(float), c, theta),
                **stats(rec, y, b),
            )
            for j in range(3):
                part = np.random.default_rng(9000 + t * 10 + j).binomial(c.astype(int), 0.5)
                _, split = model.run_counts(part)
                yield dict(
                    ae=ae,
                    stage=stage,
                    mode="split",
                    draw=j,
                    nll=likelihood(split.astype(float), c - part, theta),
                    **stats(split, normalise(c - part), b),
                )
            model.release()
        refs["own"] = reference(rec, b)
        for s in STREAMS:
            for arm in ARMS:
                a = np.load(base / f"e5-scaled-{s}-500/{arm}{t}.npy").astype(float)
                div = np.sqrt(a.var(0, ddof=1).mean())
                for j, x in enumerate([*a, a.mean(0)]):
                    row = {
                        "ae": ae,
                        "stage": "ae",
                        "mode": "gen" if j < 3 else "mean",
                        "seed": s,
                        "draw": j,
                        "sampler": arm,
                        "div": div,
                        "sd_ratio": np.sqrt((b @ x).var(0).mean() / var),
                    }
                    r = reference(x, b)
                    for name, ref in refs.items():
                        row[name + "_r"] = (r[0] * ref[0]).sum(0)[masks[0]].mean()
                        row["gene_" + name] = (r[1] * ref[1]).sum(0)[masks[1]].mean()
                        row["profile_" + name] = (r[2] * ref[2]).sum(0).mean()
                        row["shuffled_" + name] = (r[2][:, perm] * ref[2]).sum(0).mean()
                        row["residual_" + name] = (r[3] * ref[3]).sum(0).mean()
                    if arm == "hundred" and j < 3:
                        row["nll"] = likelihood(x, c, theta)
                        rng = np.random.default_rng(s * 10000 + t * 100 + j)
                        exposure = rng.choice(depths, len(c))[:, None]
                        mu = np.expm1(x) * exposure / 1e4
                        sim = rng.negative_binomial(theta, theta / (theta + mu))
                        row["zero_fraction"] = (sim == 0).mean()
                        row["truth_zero"] = (c == 0).mean()
                        row["depth_ratio"] = sim.sum() / c.sum()
                        for key, fun in (("mean_r", np.mean), ("var_r", np.var)):
                            row[key] = np.corrcoef(
                                np.log1p(fun(sim, axis=0)), np.log1p(fun(c, axis=0))
                            )[0, 1]
                    yield row


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        records = list(score(Device(int(sys.argv[1])), int(sys.argv[2])))
        with open(f"e5-{int(sys.argv[2])}.csv", "x") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
            )
            writer.writeheader()
            writer.writerows(records)
