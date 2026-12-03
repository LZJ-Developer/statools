"""Measured-count readouts against the numbers Figs. 6b/6d were drawn from.

The figure's numbers were produced before these functions lived in the package.
This check recomputes them here and compares with the recorded JSON, so the
port is judged by the same tables the paper reads -- not by a fresh run that
merely looks plausible.

    python -m tests.check_seareg_readouts                    # peak contrast + register
    python -m tests.check_seareg_readouts --match --perms 200  # + match and its nulls
    python -m tests.check_seareg_readouts --perms 20         # fewer nulls for the match

The full set is 17 compared rows plus the 3 permutation-null rows. Without
``--match`` the profile-match rows do not run; without ``--perms`` the null rows
do not run. Those rows are printed as SKIP and counted, and the check exits 77
(not a pass) unless every row ran -- the default invocation is a fast subset,
not the acceptance number. Paths are resolved through ``tools/_data.py``
(``STATOOLS_DATA`` / ``STATOOLS_SPATIA``, then ``tools/.data_root`` /
``tools/.spatia_root``); when an input is absent the check prints what is
missing and exits 77 (SKIP).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from statools.seareg_regulatory import (
    match_domains,
    peak_contrast,
    register_sections,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _data import data as data_path
from _data import spatia

from tests import SKIP

NULL_ROWS = ("match null median", "match null p95", "match best p")


def _require(paths):
    """Exit 77 naming every absent input: not a pass, but not a crash either."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        for path in missing:
            print(f"SKIP: missing {path}")
        print("SKIP: configure STATOOLS_DATA / STATOOLS_SPATIA or write "
              "tools/.data_root / tools/.spatia_root")
        raise SystemExit(SKIP)


def _dataset_root(arg):
    if arg is not None:
        return Path(arg)
    try:
        return Path(data_path())
    except SystemExit as exc:
        print(f"SKIP: {exc.code}")
        raise SystemExit(SKIP) from None


def _figure_dir():
    try:
        return Path(spatia("paper", "figure", "data"))
    except SystemExit as exc:
        print(f"SKIP: {exc.code}")
        raise SystemExit(SKIP) from None


def _h5ad(path):
    import anndata as ad

    return ad.read_h5ad(path)


def _coords(a):
    return np.asarray(a.obsm["spatial"], np.float64)


def _report(name, got, want, tol, rows):
    ok = abs(got - want) <= tol
    rows.append((name, got, want, ok))
    return ok


def check_peak_contrast(data: Path, fig: Path, rows):
    rec = json.loads((fig / "p22_reference_swap.json").read_text())["numbers"]
    a = _h5ad(data / "tutorial/stamo/P22_H3K27ac_cuttag.h5ad")
    labels = np.load(fig / "p22_stax_domains.npz", allow_pickle=True)["labels"]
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


def check_register(data: Path, fig: Path, rows):
    rec = json.loads((fig / "p22_register.json").read_text())["numbers"]
    moving = _coords(_h5ad(data / "tutorial/seareg/P22_ATAC/counts.h5ad"))
    fixed_a = _h5ad(data / "tutorial/stamo/P22_H3K27ac_RNA.h5ad")
    labels = np.asarray(np.load(fig / "p22_stax_domains.npz",
                                allow_pickle=True)["labels"], np.int64)
    got = register_sections(moving, _coords(fixed_a), labels)["numbers"]
    for key, tol in (("scale", 5e-5), ("residual_in_pitches", 0.002),
                     ("coherence", 0.002), ("coherence_null", 0.002),
                     ("fixed_nn_median", 5e-4)):
        _report(f"register {key}", round(got[key], 5), rec[key], tol, rows)
    print("  register:", {k: round(got[k], 4) for k in
                          ("scale", "residual_in_pitches", "coherence",
                           "coherence_null")})


def check_match(data: Path, fig: Path, rows, perms: int, skipped):
    # The figure cites the centered run; the sibling ``p22_domain_match.json``
    # is the raw-profile run that preceded it and is not the paper's number.
    doc = json.loads((fig / "p22_domain_match_centered.json").read_text())
    rec = doc["numbers"]
    atac = _h5ad(data / "tutorial/seareg/P22_ATAC/counts.h5ad")
    paired = _h5ad(data / "tutorial/stamo/P22_H3K27ac_cuttag.h5ad")
    atac_labels = np.asarray(
        json.loads((data / "seareg_runs/P22_ATAC-500/labels.json").read_text()
                   )["values"], np.int64)
    stax = np.asarray(np.load(fig / "p22_stax_domains.npz",
                              allow_pickle=True)["labels"], np.int64)
    got = match_domains(
        atac, atac_labels, paired, stax,
        [str(x) for x in atac.var_names], [str(x) for x in paired.var_names],
        n_perm=perms)
    ok = got["shared_intervals"] == rec["shared_intervals"]
    rows.append(("match shared_intervals", got["shared_intervals"],
                 rec["shared_intervals"], ok))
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
    else:
        for name in NULL_ROWS:
            skipped.append((name, "--perms 0"))
    print(f"  match: {got['shared_intervals']} intervals, best "
          f"{np.round(got['observed'], 3).tolist()}")


def _unrun_match_rows(fig: Path, skipped):
    """Name the match rows that a run without ``--match`` leaves unverified."""
    rec = json.loads((fig / "p22_domain_match_centered.json").read_text()
                     )["numbers"]
    skipped.append(("match shared_intervals", "--match not given"))
    for s in rec["best_corr_by_stax_domain"]:
        skipped.append((f"match corr {s}", "--match not given"))
    for name in NULL_ROWS:
        skipped.append((name, "--match not given"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=None,
                   help="dataset root (default: STATOOLS_DATA / tools/.data_root)")
    p.add_argument("--match", action="store_true")
    p.add_argument("--perms", type=int, default=0)
    args = p.parse_args()

    root = _dataset_root(args.data)
    fig = _figure_dir()
    needed = [
        fig / "p22_reference_swap.json",
        root / "tutorial/stamo/P22_H3K27ac_cuttag.h5ad",
        fig / "p22_stax_domains.npz",
        fig / "p22_register.json",
        root / "tutorial/seareg/P22_ATAC/counts.h5ad",
        root / "tutorial/stamo/P22_H3K27ac_RNA.h5ad",
        # read even by a run without --match, to name the skipped rows
        fig / "p22_domain_match_centered.json",
    ]
    if args.match:
        needed.append(root / "seareg_runs/P22_ATAC-500/labels.json")
    _require(needed)

    rows = []
    skipped = []
    print("peak contrast")
    check_peak_contrast(root, fig, rows)
    print("registration")
    check_register(root, fig, rows)
    if args.match:
        print("profile match")
        check_match(root, fig, rows, args.perms, skipped)
    else:
        _unrun_match_rows(fig, skipped)
    worst = [r for r in rows if not r[3]]
    for name, got, want, ok in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} vs {want}")
    for name, reason in skipped:
        print(f"SKIP {name} ({reason})")
    print(f"{len(rows) - len(worst)}/{len(rows)} rows match, "
          f"{len(skipped)} skipped")
    if worst:
        return 1
    if skipped:
        print("SKIP: unrun rows are unverified -- this is not a pass")
        return SKIP
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
