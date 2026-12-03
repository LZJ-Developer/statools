"""L2 for the ``stalocator`` *tool* (not the two-stage driver): T2 end to end.

``tools/run_l2_stalocator.py`` proves the two phases on the tutorial's data but
is two stages in two interpreters, and its scanpy half is a transcription of
``Model.preprocess``. This calls ``statools.stalocator`` -- the public entry
point -- in one interpreter, with the tutorial's own parameters, then prints
the tutorial readout: each cell type's distance to the nearest white-matter
spot, taken back out of ``ref.obs['mapped']`` and ``obsm['STALocator']`` the
way a caller would.

Every number below is the one T2's notebook passes to ``Model(...)``.
``sf_coord=6000`` and ``rad_cutoff=140/sqrt(3)`` are DLPFC quantities; left
out, the tool derives them from the section.

    python tools/run_l2_stalocator_tool.py [n_epochs] [seed]

Writes ``/tmp/l2_stalocator/tool_<seed>.json``.
"""
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
from _data import data

from statools import stalocator
from statools.stalocator import _nearest

ROOT = data("tutorial/stalocator")
TRUTH = (data("tutorial/stagate/Data/DLPFC_annotations/151673_truth.txt"))
OUT = "/tmp/l2_stalocator"

SELECT_POP = ["L2/3 IT", "L4 IT", "L5 ET", "L5 IT", "L5/6 NP", "L6 CT",
              "L6 IT", "L6 IT Car3", "Oligodendrocyte"]


def main(argv):
    n_epochs = int(argv[1]) if len(argv) > 1 else 10000
    seed = int(argv[2]) if len(argv) > 2 else 123

    ref = ad.read_h5ad(f"{ROOT}/MTG_scRNAseq_down_1w.h5ad")
    sec = ad.read_h5ad(f"{ROOT}/DLPFC_151673.h5ad")
    truth = pd.read_csv(TRUTH, sep="\t", header=None, index_col=0)
    truth.columns = ["layer"]
    layers = truth.loc[sec.obs_names, "layer"].astype(str).values
    sec.obs["layer"] = layers
    coords = np.asarray(sec.obsm["spatial"], float)[:, :2]
    wm = coords[layers == "WM"]
    print(f"reference {ref.shape}, section {sec.shape}, WM spots {len(wm)}")

    t0 = time.perf_counter()
    stalocator(ref, sec, group_key="celltype", landmark_key="layer",
               landmark_value="WM", n_genes=4000, n_pcs=30, latent_dim=20,
               n_epochs=n_epochs, cut_steps=0.5, batch_size=200,
               sf_coord=6000.0, rad_cutoff=140 / np.sqrt(3), seed=seed)
    seconds = time.perf_counter() - t0

    prov = ref.uns["statools"]
    geometry = prov["geometry"]
    mapped = np.asarray(ref.obs["mapped"], bool)
    print(f"\nshared genes {prov['params']['shared_genes']}, "
          f"mapped {mapped.sum()} / {mapped.shape[0]} "
          f"({100 * mapped.mean():.1f}%)")
    print(f"ran {prov['params']['n_epochs']} epochs in {seconds:.1f} s "
          f"({prov['steps']['integration']} + "
          f"{prov['steps']['localization']} steps)")
    print(f"  integ {prov['losses']['integration']}")
    print(f"  site  {prov['losses']['localization']}")

    position = np.asarray(ref.obsm["STALocator"], np.float64)
    celltype = ref.obs["celltype"].astype(str).values
    groups = {}
    print(f"\n{'cell type':>16s}  {'n':>5s}  {'median':>9s}  {'p25':>8s} "
          f"{'p75':>8s}   distance to WM (µm)")
    for pop in SELECT_POP:
        sel = mapped & (celltype == pop)
        if not sel.any():
            continue
        d = _nearest(position[sel], wm)
        groups[pop] = {"n": int(sel.sum()), "median": float(np.median(d)),
                       "p25": float(np.percentile(d, 25)),
                       "p75": float(np.percentile(d, 75))}
        print(f"{pop:>16s}  {groups[pop]['n']:5d}  "
              f"{groups[pop]['median']:9.1f}  {groups[pop]['p25']:8.1f}  "
              f"{groups[pop]['p75']:8.1f}")
    print(f"\ngeometry: sf_coord {geometry['sf_coord']:.1f}, "
          f"rad_cutoff {geometry['rad_cutoff']:.2f}, "
          f"nn_p50 {geometry['nn_p50']}")

    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/tool_{seed}.json"
    with open(path, "w") as fh:
        json.dump({"seed": seed, "epochs": n_epochs,
                   "mapped": int(mapped.sum()), "stats": groups,
                   "seconds": seconds, "losses": prov["losses"],
                   "geometry": geometry}, fh, indent=1)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
