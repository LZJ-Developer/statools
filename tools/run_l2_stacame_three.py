"""Three-species STACAME on the tutorial's hippocampus set (mouse, marmoset, macaque).

The recorded run of this exact configuration (2026-12-07, an ad-hoc script) is
the one ``PORTING.md`` cites for Fig. 5: mouse 4,540 / marmoset 28,566 /
macaque 28,499 spots, 2,000 shared homolog genes, 5,298 mutual MNN pairs,
**24:26 wall / ``runtime_s`` 1,459.6, 98 % of it CPU, 41.3 GB peak RSS**. All
three sections came back with ``n_domains_resolved=false``: the BIC sweep
prefers G=12, the upper edge of the pre-declared range ``SWEEP = (4, 12)``, so
12 is where the range stops -- not a count the data chose. Read it as "12,
unresolved at the sweep edge", and say "declared upper bound" next to every use
of the number. Widening was tried on 2026-12-09 against this run's saved latent
(G = 4..24): mouse peaks at 23 only 55.3 BIC units above 24 on a curve still
rising, marmoset and macaque stay on the new upper edge (margins 6,147 and
2,642), so a larger range moves the stopping point without settling the count.
``SWEEP`` is one module constant shared by stagate, seareg, stamarker and
stacame; changing it changes the recorded rule for all four. Do not read 12 as
a biological domain count, and do not read a single seed as a seed spread.

What this driver reproduces: that run's parameter set exactly -- ``n_domains=
None``, 2,000 joint epochs, 300 pretraining epochs per species, 500 HVGs, 2,000
homolog genes, ``target_sum=2e4``, radius 1.3 for every species,
``concate_pca_dim=128``, ``mnn_k=1``, ``tri_beta=5.0``, ``mmd_beta=1.0``,
``gan_beta=5.0``, ``hvg_flavor="seurat_v3"``, ``seed=666``.

What it does not: the wall time is this machine's and is not portable (the
41.3 GB peak is the clustering delta at this spot count, so it follows the
data); and it goes through the packaged entry point, whose per-species
specific-gene window is shared across sections (the T4 driver wires one window
per species and scores higher -- see ``docs/acceptance.md``). That difference
is accepted here because this run is the Fig. 5 shelf, not a T4 scoring run.

The data root comes from ``_data`` (``tools/.data_root`` or ``$STATOOLS_DATA``),
never a path in this file. Outputs land in ``--out`` (default
``work/stacame_three``): ``latent.npz`` and ``labels.npz`` with one array per
species, and ``regions.json`` with the region column, in section order.

    python tools/run_l2_stacame_three.py                     # the recorded run
    python tools/run_l2_stacame_three.py --epochs 30 \\
        --pretrain-epochs 8 --n-domains 12 --max-spots 4000  # cheap smoke

A smoke has to cap spots as well as epochs. Clustering cost is independent of
the training budget: ``_hcvvv.linkage_vvv`` agglomerates every spot in Python
over a dense ``(2n-1)**2`` float64 delta matrix -- 26.1 GB at n=28,566, most of
the recorded 41.3 GB peak -- so one 28k section is a multi-minute stage with a
26 GB transient. Measured on the recorded run's own latent rows: mclust(12)
takes 5.3 s at 4,000 rows and 18.9 s at 8,000 (about 3 min extrapolated to
28,566); an under-trained, near-random latent is several times slower, so the
smoke below is sized for that case. ``--max-spots`` subsamples each section
(seeded by the run seed) so HVG/PCA/graph/MNN still run over all three species;
it changes graph density and is not comparable to the recorded run.
``--n-domains`` pins the count and skips the BIC sweep. Omitting both is the
recorded behaviour.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from _data import data

import statools

REL = "tutorial/stacame/hippocampus/2_Hippocampus"
FILES = {
    "Mouse": "Mouse/T315_STACAME.h5ad",
    "Marmoset": "Marmoset/T447_STACAME.h5ad",
    "Macaque": "Macaque/T36_STACAME.h5ad",
}
HOMOLOG = "Mouse_Marmoset_Macaque.tsv"

# The 2026-12-07 run, verbatim. The three names with defaults below
# (`n_domains`, `n_epochs`, `pretrain_epochs`) are the only ones the entry
# accepts as smoke overrides.
RECORDED = {
    "n_domains": None,
    "n_epochs": 2000,
    "pretrain_epochs": 300,
    "n_hvg": 500,
    "n_homo": 2000,
    "target_sum": 2e4,
    "radius": {"Mouse": 1.3, "Marmoset": 1.3, "Macaque": 1.3},
    "concate_pca_dim": 128,
    "mnn_k": 1,
    "tri_beta": 5.0,
    "mmd_beta": 1.0,
    "gan_beta": 5.0,
    "hvg_flavor": "seurat_v3",
    "seed": 666,
}


def homolog_map(base: Path) -> dict:
    """One row per 1:1 ortholog group named in all three species."""
    df = pd.read_csv(base / HOMOLOG, sep="\t")
    df = df.dropna(subset=["Gene name", "White-tufted-ear marmoset gene name",
                           "Macaque gene name"])
    for col in ("White-tufted-ear marmoset homology type",
                "Macaque homology type"):
        df = df[df[col] == "ortholog_one2one"]
    return {"Mouse": df["Gene name"].to_numpy(),
            "Marmoset": df["White-tufted-ear marmoset gene name"].to_numpy(),
            "Macaque": df["Macaque gene name"].to_numpy()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--epochs", type=int, default=RECORDED["n_epochs"],
                   help="joint-phase epochs (recorded: 2000)")
    p.add_argument("--pretrain-epochs", type=int,
                   default=RECORDED["pretrain_epochs"],
                   help="per-species pretraining epochs (recorded: 300)")
    p.add_argument("--n-domains", type=int, default=None,
                   help="pin the domain count; default None runs the BIC "
                        "sweep G=4..12, which is the recorded run")
    p.add_argument("--max-spots", type=int, default=0,
                   help="subsample each section to at most this many spots "
                        "(0 = all, the recorded run); smoke/profiling only, "
                        "it changes graph density")
    p.add_argument("--data", type=Path, default=None,
                   help=f"data directory (default: {REL} under tools/.data_root)")
    p.add_argument("--out", type=Path, default=Path("work/stacame_three"),
                   help="output directory for latent.npz, labels.npz, "
                        "regions.json (default: work/stacame_three)")
    args = p.parse_args(argv)
    base = args.data if args.data is not None else Path(data(REL))

    t0 = time.perf_counter()
    sections = {s: ad.read_h5ad(base / rel) for s, rel in FILES.items()}
    if args.max_spots:
        rng = np.random.RandomState(RECORDED["seed"])
        for s, a in sections.items():
            if a.shape[0] > args.max_spots:
                rows = np.sort(rng.choice(a.shape[0], args.max_spots,
                                          replace=False))
                sections[s] = a[rows].copy()
    homo = homolog_map(base)
    print("loaded " + ", ".join(f"{s} {a.shape[0]}x{a.shape[1]}"
                                for s, a in sections.items())
          + f"; {len(homo['Mouse'])} 1:1 ortholog groups", flush=True)

    kw = {k: v for k, v in RECORDED.items()
          if k not in ("n_domains", "n_epochs", "pretrain_epochs")}
    res = statools.stacame(
        sections, homolog_map=homo,
        n_domains=args.n_domains,
        n_epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        **kw)
    wall = time.perf_counter() - t0
    # The AnnData form returns the input objects with the writes applied, so
    # the provenance read here is the one published on disk.
    prov = res["Mouse"].uns["statools"]

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "latent.npz",
             **{s: a.obsm["X_stacame"] for s, a in res.items()})
    np.savez(args.out / "labels.npz",
             **{s: np.asarray(a.obs["stacame_domain"]) for s, a in res.items()})
    (args.out / "regions.json").write_text(json.dumps(
        {s: np.asarray(a.obs["region_name"].astype(str)).tolist()
         for s, a in res.items()}))

    params = prov["params"]
    print(json.dumps({
        "wall_s": round(wall, 1),
        "runtime_s": prov["runtime_s"],
        "homolog_used": prov["homolog"]["used"],
        "mnn_pairs": prov["homolog"]["mnn_pairs"],
        "n_domains": params["n_domains"],
        "n_domains_resolved": params.get("n_domains_resolved"),
        "domains_per_section": {
            s: int(np.unique(np.asarray(a.obs["stacame_domain"])).size)
            for s, a in res.items()},
        "latent_shapes": {s: list(a.obsm["X_stacame"].shape)
                          for s, a in res.items()},
        "out": str(args.out),
    }, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
