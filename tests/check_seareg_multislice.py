"""The public multislice entry against the L2 driver's first negative refresh.

``tools/run_l2_seareg.py Embryo_multislice --epochs 6`` implements upstream
T6's balanced loop (``seareg/multislice/balanced.py:train_epoch``) directly on
the kernels. ``statools.seareg(..., slice_key=...)`` is a second implementation
of the same loop, written for the package: same four embryo sections, same
per-slice samplers (``seed + 100003*(code+1)``), same 20 rotated balanced
updates per epoch, same shared Adam and gate refresh. Running both on the
tutorial's counts, seed and schedule must land on the same bpr sequence; these
numbers are the driver's log from 2026-12-16. Epoch six is the first to
use refreshed negative IDs. The original two-epoch check missed a stale
GPU batch key at that boundary.

The graph build is the package's own (``spatial_neighbors`` x per-slice
minimum NN, no cross-slice edges), so this compares the whole public path, not
just the optimizer. The full 500-epoch tutorial is a different question -- it
is checked by ``tools/run_l2_seareg.py`` against the shipped history table.

    python -m tests.check_seareg_multislice [--data DIR] [--epochs 6]

The dataset root is resolved through ``tools/_data.py`` (``STATOOLS_DATA``,
then ``tools/.data_root``); if the tutorial counts are absent the check prints
what is missing and exits 77 (SKIP).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from statools import seareg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _data import data as data_path

from tests import SKIP

REL = "tutorial/seareg/Embryo_multislice/counts.h5ad"
# Driver log, printed to 6 decimals.
WANT = {1: 0.680126, 2: 0.555086, 3: 0.415434,
        4: 0.384485, 5: 0.382940, 6: 0.382217}
TOL = 1e-6


def _dataset_root(arg):
    if arg is not None:
        return Path(arg)
    try:
        return Path(data_path())
    except SystemExit as exc:
        print(f"SKIP: {exc.code}")
        raise SystemExit(SKIP) from None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None,
                    help="dataset root (default: STATOOLS_DATA / tools/.data_root)")
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args(argv)

    counts = _dataset_root(args.data) / REL
    if not counts.exists():
        print(f"SKIP: missing {counts}")
        print("SKIP: configure STATOOLS_DATA or write tools/.data_root")
        raise SystemExit(SKIP)

    import anndata as ad

    a = ad.read_h5ad(counts)
    t0 = time.time()
    res = seareg(
        a, slice_key="sample_id", n_domains=7, n_epochs=args.epochs,
        latent_dim=64, seed=1234, lr=1e-3, decay=1e-3,
        spatial_weight=0.3, spatial_neighbors=4, shards=10, pn_r=5,
        updates_per_epoch=20, slice_shards=[10, 10, 20, 20],
        gate_permutations=1000,
        cluster=lambda z, k: np.arange(len(z)) % 7, cluster_name="toy",
    )
    tr = res.uns["seareg"]["training"]
    slices = tr["slices"]
    shards = sum(slices.values())
    ok = (list(slices.values()) == [10, 10, 20, 20]
          and tr["batch"]["negative_refresh"] == 5
          and [row["epoch"] for row in tr["history"]] == list(range(1, args.epochs + 1)))
    print(f"slices {slices} shards={shards} {'ok' if ok else 'MISMATCH'}")
    for row in tr["history"]:
        want = WANT.get(row["epoch"])
        if want is None:
            print(f"epoch {row['epoch']} bpr={row['bpr']:.6f} "
                  f"(no recorded row)")
            continue
        good = abs(row["bpr"] - want) <= TOL
        ok = ok and good
        print(f"epoch {row['epoch']} bpr={row['bpr']:.6f} want={want:.6f} "
              f"{'ok' if good else 'MISMATCH'}")
    print(f"training wall {tr['wall_s']:.1f} s, "
          f"whole call {time.time() - t0:.1f} s")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
