"""Compare archive CSVs on identical section, stage, sampler, seed and draw keys."""

import csv
from pathlib import Path

import numpy as np

CORE = [
    "raw_r",
    "gene_raw",
    "own_r",
    "gene_own",
    "profile_raw",
    "shuffled_raw",
    "residual_raw",
    "profile_own",
    "sd_ratio",
    "div",
]
COUNT = ["nll", "zero_fraction", "truth_zero", "depth_ratio", "mean_r", "var_r"]


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(rows, keys):
    if len(rows) != 27 or {(int(r["ae"]), int(r["seed"]), int(r["draw"])) for r in rows} != {
        (a, s, j) for a in (2024, 2025, 2026) for s in (41, 42, 43) for j in range(3)
    }:
        raise ValueError("expected 3 x 3 x 3 unique runs")
    fields = {k: np.mean([float(r[k]) for r in rows]) for k in keys}
    if not np.isfinite(list(fields.values())).all():
        raise ValueError("nonfinite metric")
    return fields


def compare():
    for t in (7, 4, 11):
        local = read(f"e5-{t}.csv")
        for method in ("Next E0", "Next E5", "statools E5"):
            for arm in ("ddpm", "hundred", "uniform", "permuted"):
                if method.startswith("Next"):
                    if arm == "permuted":
                        continue
                    rows = [
                        dict(r, ae=str(seed))
                        for seed in range(2024, 2027)
                        for r in read(Path("archive") / str(seed) / f"{arm}{t}.csv")
                        if r["arm"] == method[-2:] and r["mode"] == "gen" and r["stage"] == "ae"
                    ]
                else:
                    rows = [r for r in local if r["mode"] == "gen" and r["sampler"] == arm]
                keys = CORE + (COUNT if arm == "hundred" and method.endswith("E5") else [])
                out = summarize(rows, keys)
                if arm == "ddpm":
                    base = out
                ratios = [out[k] / base[k] for k in ("raw_r", "own_r")]
                yield dict(
                    section=t,
                    model=method,
                    sampler=arm,
                    **out,
                    raw_ratio=ratios[0],
                    own_ratio=ratios[1],
                    pass98=min(ratios) >= 0.98,
                )


if __name__ == "__main__":
    result = list(compare())
    with open("comparison.csv", "x") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in result for k in r)))
        writer.writeheader()
        writer.writerows(result)
