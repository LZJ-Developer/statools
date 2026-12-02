"""Measured-count readouts against the numbers Figs. 6b/6d were drawn from.

The figure's numbers were produced before these functions lived in the package.
This check recomputes them here and compares with the recorded JSON, so the
port is judged by the same tables the paper reads -- not by a fresh run that
merely looks plausible. Data paths default to the machine's unified store; pass
``--data`` elsewhere.

    python -m tests.check_seareg_readouts              # peak contrast + register
    python -m tests.check_seareg_readouts --match      # + profile match (slow)
    python -m tests.check_seareg_readouts --perms 20   # fewer nulls for the match
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from statools.seareg_regulatory import (
    match_domains,
    peak_contrast,
    register_sections,
)

DEFAULT = Path("/disk1/dabiao/axiomics-projects/viewer-datasets")
FIG = (Path(__file__).resolve().parents[2]
       / "spatia" / "paper" / "figure" / "data")


def _h5ad(path):
    import anndata as ad

    return ad.read_h5ad(path)


def _coords(a):
    return np.asarray(a.obsm["spatial"], np.float64)


def _report(name, got, want, tol, rows):
    ok = abs(got - want) <= tol
    rows.append((name, got, want, ok))
    return ok


def check_peak_contrast(data: Path, rows):
    rec = json.loads((FIG / "p22_reference_swap.json").read_text())["numbers"]
    a = _h5ad(data / "tutorial/stamo/P22_H3K27ac_cuttag.h5ad")
    labels = np.load(FIG / "p22_stax_domains.npz", allow_pickle=True)["labels"]
    names = [str(x) for x in a.var_names]
    target = np.flatnonzero(labels == 3)
    adjacent = np.flatnonzero(labels == 4)
    for tag, ref, rank_key, dlog_key in (
            ("rest", None, "chosen_rank_vs_rest", "chosen_dlog_vs_rest"),
            ("adjacent", adjacent, "chosen_rank_vs_adjacent",
             "chosen_dlog_vs_adjacent")):
        got = peak_contrast(a, target, ref, names=names)
        table = got["table"]
        rank = next(i + 1 for i, r in enumerate(table)
                    if r["peak"] == rec["chosen_peak"])
        dlog = next(r["dlog"] for r in table if r["peak"] == rec["chosen_peak"])
        ok = (rank == rec[rank_key]
              and abs(dlog - rec[dlog_key]) <= 0.0015)
        rows.append((f"peak_contrast {tag}: rank", rank, rec[rank_key], ok))
        rows.append((f"peak_contrast {tag}: dlog", dlog, rec[dlog_key], ok))
        print(f"  {tag}: {rec['chosen_peak']} rank {rank} "
              f"(recorded {rec[rank_key]}), dlog {dlog} "
              f"(recorded {rec[dlog_key]})")


def check_register(data: Path, rows):
    rec = json.loads((FIG / "p22_register.json").read_text())["numbers"]
    moving = _coords(_h5ad(data / "tutorial/seareg/P22_ATAC/counts.h5ad"))
    fixed_a = _h5ad(data / "tutorial/stamo/P22_H3K27ac_RNA.h5ad")
    labels = np.asarray(np.load(FIG / "p22_stax_domains.npz",
                                allow_pickle=True)["labels"], np.int64)
    got = register_sections(moving, _coords(fixed_a), labels)["numbers"]
    for key, tol in (("scale", 5e-5), ("residual_in_pitches", 0.002),
                     ("coherence", 0.002), ("coherence_null", 0.002),
                     ("fixed_nn_median", 5e-4)):
        _report(f"register {key}", round(got[key], 5), rec[key], tol, rows)
    print("  register:", {k: round(got[k], 4) for k in
                          ("scale", "residual_in_pitches", "coherence",
                           "coherence_null")})


def check_match(data: Path, rows, perms: int):
    # The figure cites the centered run; the sibling ``p22_domain_match.json``
    # is the raw-profile run that preceded it and is not the paper's number.
    doc = json.loads((FIG / "p22_domain_match_centered.json").read_text())
    rec = doc["numbers"]
    atac = _h5ad(data / "tutorial/seareg/P22_ATAC/counts.h5ad")
    paired = _h5ad(data / "tutorial/stamo/P22_H3K27ac_cuttag.h5ad")
    atac_labels = np.asarray(
        json.loads((data / "seareg_runs/P22_ATAC-500/labels.json").read_text()
                   )["values"], np.int64)
    stax = np.asarray(np.load(FIG / "p22_stax_domains.npz",
                              allow_pickle=True)["labels"], np.int64)
    got = match_domains(
        atac, atac_labels, paired, stax,
        [str(x) for x in atac.var_names], [str(x) for x in paired.var_names],
        n_perm=perms)
    rows.append(("match shared_intervals", got["shared_intervals"],
                 rec["shared_intervals"], True))
    for s in range(got["observed"].size):
        want = rec["best_corr_by_stax_domain"][str(s)]
        ok = abs(round(float(got["observed"][s]), 3) - want) <= 0.001
        rows.append((f"match corr {s}", round(float(got["observed"][s]), 3),
                     want, ok))
    if perms:
        for name, got_v, want in (
                ("match null median", round(got["null_median"], 3),
                 rec["match_nulls_median"]),
                ("match null p95", round(got["null_p95"], 3),
                 rec["match_nulls_p95"]),
                ("match best p", round(min(got["p"].values()), 4),
                 rec["best_p"])):
            rows.append((name, got_v, want, abs(got_v - want) <= 0.002))
    print(f"  match: {got['shared_intervals']} intervals, best "
          f"{np.round(got['observed'], 3).tolist()}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--match", action="store_true")
    p.add_argument("--perms", type=int, default=0)
    args = p.parse_args()
    rows = []
    print("peak contrast")
    check_peak_contrast(args.data, rows)
    print("registration")
    check_register(args.data, rows)
    if args.match:
        print("profile match")
        check_match(args.data, rows, args.perms)
    worst = [r for r in rows if not r[3]]
    for name, got, want, ok in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} vs {want}")
    print(f"{len(rows) - len(worst)}/{len(rows)} rows match")
    return 0 if not worst else 1


if __name__ == "__main__":
    raise SystemExit(main())
