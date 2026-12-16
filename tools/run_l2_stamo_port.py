"""Tutorial-scale L2 for the STAMO **port**: upstream's P22 RNA + CUT&Tag pair.

    python tools/run_l2_stamo_port.py [epochs] [--seed=666] [--data=DIR]

Upstream's row in ``docs/acceptance.md`` ran the torch package
(``tools/run_l2_stamo.py``). This runs ``statools.stamo`` on the same two files
and prints what can be compared with that run: the guidance graph's size, the
epochs actually run, the joint partition's sizes, and the two-modality latent
ARI.

Three deviations are printed with the result, because they change the number and
not only its precision:

* one fit stage, where upstream does pretrain -> FGW anchor pairing ->
  fine-tune (``stamo.py`` module docstring);
* peaks are represented by library-size normalised ``log1p`` counts, not the
  tutorial's LSI -- the h5ad carries no ``obsm['X_feat']``;
* the partition is cut by mclust EEE; upstream used a tied GMM.

Features are cut to the widths upstream trained on (4,527 RNA genes, 17,391
peaks) so both models see the same column counts. The sets differ, and that is
where the guidance edge counts part: upstream selects the 100,000 high-variance
peaks out of the file's 125,158 (`n_peak`), builds the graph over them, and
keeps the 17,391 reachable from RNA HVGs (gene-proximal by construction,
~17,550 gene-peak pairs); this driver keeps the top-variance columns, only
6,928 of which intersect a gene window (7,049 pairs).
"""
from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import numpy as np

from statools import prep
from statools.kernels.stamo import rna_anchored_guidance_graph
from statools.stamo import stamo

N_RNA, N_CT = 4527, 17391


def _data_dir() -> Path:
    root = Path(__file__).with_name(".data_root")
    base = Path(root.read_text().strip()) if root.is_file() else None
    if base is None:
        raise SystemExit("tools/.data_root is missing; set STATOOLS_DATA instead")
    return base / "tutorial" / "stamo"


def _gtf(path: Path) -> dict[str, tuple[str, int, int, str]]:
    """``symbol -> (chrom, start, stop, strand)`` from a GENCODE GTF."""
    out: dict[str, tuple[str, int, int, str]] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            name = None
            for part in f[8].split(";"):
                part = part.strip()
                if part.startswith("gene_name "):
                    name = part.split(" ", 1)[1].strip().strip('"')
                    break
            if not name or name in out:
                continue
            out[name] = (f[0], int(f[3]) - 1, int(f[4]), f[6])
    return out


def _peaks(names) -> dict[str, tuple[str, int, int]]:
    """``chrN-a-b`` peak labels -> ``(chrom, start, stop)``."""
    out = {}
    for name in names:
        chrom, start, stop = str(name).rsplit("-", 2)
        out[str(name)] = (chrom, int(start), int(stop))
    return out


def _load(path: Path):
    import anndata as ad

    data = ad.read_h5ad(path)
    x = np.asarray(data.X.todense() if hasattr(data.X, "todense") else data.X,
                   np.float32)
    coords = np.asarray(data.obsm["spatial"], np.float32)
    return x, coords, [str(v) for v in data.var_names]


def _edge_list(rna, peaks):
    graph, (propagated,) = rna_anchored_guidance_graph(rna, [peaks])
    edges = [(u, v, float(w), int(s)) for u, v, w, s, _kind
             in graph.edge_names()]
    return edges, int(sum(propagated))


def main(argv=None, *, profile_only=False) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("epochs", nargs="?", type=int, default=300)
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--n-domains", type=int, default=7)
    p.add_argument("--n-rna", type=int, default=N_RNA)
    p.add_argument("--n-ct", type=int, default=N_CT)
    p.add_argument("--skip-unimodal-clustering", action="store_true",
                   help="fit only joint domains; omit per-modality partitions and ARI")
    p.add_argument("--data", type=Path, default=None)
    args = p.parse_args(argv)

    root = args.data or _data_dir()
    t0 = time.perf_counter()

    gtf = _gtf(root / "gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz")
    rna_x, rna_coords, rna_names = _load(root / "P22_H3K27ac_RNA.h5ad")
    ct_x, ct_coords, ct_names = _load(root / "P22_H3K27ac_cuttag.h5ad")

    # Keep only genes the GTF can place: a feature with no coordinates gets no
    # guidance edge, and it would spend a column of the model on nothing.
    placeable = np.array([n in gtf for n in rna_names])
    rna_x = rna_x[:, placeable]
    rna_names = [n for n, ok in zip(rna_names, placeable) if ok]
    rna_idx = prep.select_hvg(rna_x, min(args.n_rna, rna_x.shape[1]))
    ct_idx = prep.select_hvg(ct_x, min(args.n_ct, ct_x.shape[1]))
    rna_x, rna_names = rna_x[:, rna_idx], [rna_names[i] for i in rna_idx]
    ct_x, ct_names = ct_x[:, ct_idx], [ct_names[i] for i in ct_idx]
    print(f"features: RNA {len(rna_names)}  CT {len(ct_names)}"
          f"  ({time.perf_counter() - t0:.1f} s)")

    rna_bed = {
        "name": rna_names,
        "chrom": [gtf[n][0] for n in rna_names],
        "start": np.array([gtf[n][1] for n in rna_names], np.int64),
        "stop": np.array([gtf[n][2] for n in rna_names], np.int64),
        "strand": [gtf[n][3] for n in rna_names],
        "highly_variable": np.ones(len(rna_names), bool),
    }
    peak_bed = {}
    for name in ct_names:
        chrom, start, stop = _peaks([name])[name]
        peak_bed.setdefault("name", []).append(name)
        peak_bed.setdefault("chrom", []).append(chrom)
        peak_bed.setdefault("start", []).append(start)
        peak_bed.setdefault("stop", []).append(stop)
    peak_bed["start"] = np.array(peak_bed["start"], np.int64)
    peak_bed["stop"] = np.array(peak_bed["stop"], np.int64)
    peak_bed["highly_variable"] = np.ones(len(ct_names), bool)

    t1 = time.perf_counter()
    edges, propagated = _edge_list(rna_bed, peak_bed)
    print(f"guidance: {len(rna_names) + len(ct_names)} vertices, "
          f"{len(edges)} edges, {propagated} peaks reached "
          f"({time.perf_counter() - t1:.1f} s)")

    t2 = time.perf_counter()
    result = stamo(
        {"RNA": {"x": rna_x, "coords": rna_coords, "genes": rna_names},
         "CT": {"x": ct_x, "coords": ct_coords, "genes": ct_names}},
        guidance=edges,
        rep_key=None,
        n_features=None,
        n_domains=args.n_domains,
        n_epochs=args.epochs,
        align_burnin=50,
        latent_dim=50,
        batch_size=128,
        radius={"RNA": 1.3, "CT": 1.3},
        seed=args.seed,
        cluster="mclust_eee",
        skip_unimodal_clustering=args.skip_unimodal_clustering,
    )
    summary = result.summary
    print(f"stamo call: {time.perf_counter() - t2:.1f} s  {summary['training']}")
    if profile_only:
        print("Clustering stubbed for profiling. No domain or ARI results.")
        return 0
    print(f"domains: {summary['domains']}")
    if args.skip_unimodal_clustering:
        print("Joint domains only. No between-modality ARI.")
    else:
        print(f"between-modality ARI: {summary['ari']}")
    print("deviations: one fit stage; log1p peak representation; mclust EEE")
    # The upstream run this is compared with (docs/acceptance.md): the authors'
    # torch package on the same two files, 300-epoch ceiling with early stop at
    # 91, 1,371 s.
    print(f"graph: {len(rna_names) + len(ct_names)} nodes / {len(edges)} edges "
          f"here, against 21,918 / 57,018 upstream")
    print(f"upstream: 7 domains, ARI 0.5029, 91/300 epochs, 1,371 s; "
          f"this run asked for {args.epochs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
