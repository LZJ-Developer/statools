"""P22 upstream baseline. Run in a separate STAMO + bedtools environment.

    python tools/run_l2_stamo.py 300 --clustering=tied_gmm --out=/tmp/l2_stamo

Use --gtf for a nonstandard annotation path. The torch-free port has its
own driver, run_l2_stamo_port.py. See docs/acceptance.md for protocol limits.
"""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from _data import data


def _pybedtools_shim():
    """Write a real file when pybedtools is handed in-memory intervals.

    pybedtools 0.12 dropped two of ``__init__``'s input branches: a
    ``DataFrame`` and an iterator of ``Interval`` both fall through to
    ``fn = fn`` and are stringified later, so ``bedtools sort`` reads "less
    than 3 columns at line 1" -- and with ``stream=True`` it yields *zero*
    rows instead of raising, which would build an empty guidance graph and a
    silently worse run. STAMO hands both shapes to BedTool
    (``genomics.window_graph`` gets a DataFrame, ``Bed.to_bedtool`` a
    generator of Intervals), so the tutorial's genomic guidance cannot be
    built without this. Neither missing branch needs pybedtools changed: a
    tab-separated temp file is what both of them used to produce.
    """
    import pathlib

    import pandas as pd
    import pybedtools

    original = pybedtools.BedTool.__init__

    def _init(self, fn=None, *args, **kwargs):
        if isinstance(fn, pd.DataFrame):
            fn = pybedtools.BedTool.from_dataframe(fn).fn
        elif (fn is not None
              and not isinstance(fn, (str, pathlib.PurePath,
                                      pybedtools.BedTool, list, tuple))
              and hasattr(fn, "__iter__") and not hasattr(fn, "read")):
            path = pybedtools.BedTool._tmp()
            with open(path, "w") as fh:
                fh.writelines(str(iv).strip() + "\n" for iv in fn)
            fn = path
        original(self, fn, *args, **kwargs)

    pybedtools.BedTool.__init__ = _init


def prepare(root, gtf, stamo):
    """P22 shares barcodes. Keep raw counts alongside RNA log counts and peak LSI."""
    import anndata as ad
    import scanpy as sc
    from scipy.sparse import csr_matrix

    rna = ad.read_h5ad(root / "P22_H3K27ac_RNA.h5ad")
    ct = ad.read_h5ad(root / "P22_H3K27ac_cuttag.h5ad")
    if not rna.obs_names.is_unique or not ct.obs_names.is_unique:
        raise ValueError("P22 requires unique barcodes")
    ct = ct[rna.obs_names].copy()
    for a in (ct, rna):
        a.layers["counts"] = csr_matrix(a.layers.get("counts", a.X), dtype=np.float32)
    lsi = stamo.utils.Epigenome_preprocess([ct], n_peak=100000, key="X_lsi")
    sc.pp.highly_variable_genes(ct, n_top_genes=100000, flavor="seurat_v3", layer="counts")
    ct = ct[:, ct.var.highly_variable].copy()
    ct.X = ct.layers["counts"].copy()
    ct.obsm["X_feat"] = np.asarray(lsi, dtype=np.float32)
    peak = ct.var_names.str.split(r"[:-]")
    for i, key in enumerate(("chrom", "chromStart", "chromEnd")):
        ct.var[key] = peak.str[i] if i == 0 else peak.str[i].astype(int)
    sc.pp.highly_variable_genes(rna, n_top_genes=5000, flavor="seurat_v3", layer="counts")
    ranks = rna.var.query("highly_variable").highly_variable_rank
    rna = rna[:, ranks.sort_values(kind="stable").index].copy()
    rna.X = rna.layers["counts"].copy()
    sc.pp.normalize_total(rna)
    sc.pp.log1p(rna)
    stamo.data.get_gene_annotation(rna, gtf=str(gtf), gtf_by="gene_name")
    rna = rna[:, rna.var.chrom.notna()].copy()
    graph = stamo.genomics.rna_anchored_guidance_graph(rna, ct, propagate_highly_variable=True)
    graph = graph.subgraph([name for a in (rna, ct) for name in a.var_names[a.var.highly_variable]]).copy()
    rna, ct = (a[:, a.var_names.isin(graph.nodes)].copy() for a in (rna, ct))
    rna.obsm["X_feat"] = rna.X.toarray().astype(np.float32)
    stamo.graph.check_graph(graph, [rna, ct], cov="error", attr="error", loop="error", sym="warn")
    blocks = {"RNA": rna, "CT": ct}
    for name, a in blocks.items():
        a.var["highly_variable"] = True
        stamo.models.configure_dataset(a, "NB", use_highly_variable=True, use_rep="X_feat",
                                       use_layer="counts", use_obs_names=True)
        stamo.utils.Cal_Spatial_Net(a, rad_cutoff=1.3, verbose=False)
        if not len(a.uns["Spatial_Net"]):
            raise ValueError(f"{name}: empty spatial graph")
        a.obs_names = a.obs_names + "_" + name
    return blocks, graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=int, nargs="?", default=300)
    parser.add_argument("--out", type=Path, default=Path("/tmp/l2_stamo"))
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--gtf", type=Path)
    parser.add_argument("--clustering", choices=("tied_gmm", "mclust"), default="tied_gmm")
    args = parser.parse_args()
    root = Path(data("tutorial/stamo"))
    gtf = args.gtf or root / "gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz"
    if not gtf.is_file():
        parser.error(f"missing GTF: {gtf}")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    binary = shutil.which("bedtools")
    if not binary:
        parser.error("bedtools is required for genomic guidance")
    _pybedtools_shim()
    import STAMO
    import torch
    from sklearn.metrics import adjusted_rand_score

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    STAMO.config.BEDTOOLS_PATH = str(Path(binary).parent)
    if os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available():
        # Upstream NVML indexes physical devices, torch indexes the visible subset.
        STAMO.models.autodevice = STAMO.models.stamo.autodevice = lambda: torch.device("cuda:0")
    blocks, graph = prepare(root, gtf, STAMO)
    report = {"seed": args.seed, "max_epochs": args.epochs, "clustering": args.clustering,
              "shapes": {k: a.shape for k, a in blocks.items()},
              "spatial_edges": {k: len(a.uns["Spatial_Net"]) for k, a in blocks.items()},
              "nodes": len(graph), "edges": graph.number_of_edges()}
    print(report, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model = STAMO.models.train(
        blocks, graph, init_kws={"latent_dim": 50, "random_seed": args.seed},
        fit_kws={"directory": str(args.out / "stamo"), "max_epochs": args.epochs,
                 "align_burnin": 50, "data_batch_size": 128}, OT_pair=[("RNA", "CT")])
    z = [np.asarray(model.encode_data_minibatch(k, a), dtype=np.float64)
         for k, a in blocks.items()]
    if not all(np.isfinite(x).all() for x in z):
        raise ValueError("nonfinite embedding")

    def cluster(x):
        if args.clustering == "mclust":
            from statools._clustering import mclust_labels
            return mclust_labels(x, 7)[0]
        from sklearn.mixture import GaussianMixture
        return GaussianMixture(7, covariance_type="tied", max_iter=200,
                               random_state=args.seed).fit_predict(x)

    joint = cluster(np.vstack(z))
    labels = [cluster(x) for x in z]
    report["ari_rna_ct"] = adjusted_rand_score(*labels)
    report["sizes"] = np.unique(joint, return_counts=True)[1].tolist()
    np.savez(args.out / "embeddings.npz", rna=z[0], ct=z[1], joint=joint,
             labels_rna=labels[0], labels_ct=labels[1],
             barcodes=blocks["RNA"].obs_names.str[:-4].to_numpy(dtype=str))
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
