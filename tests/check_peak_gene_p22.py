"""The P22 peak-gene table, recomputed by the package and compared to Fig. 6c.

``peak_gene_association`` used to live only in
``paper/figure/data/probe_peak_gene_p22.py``. The numbers the figure cites
(9,205 genes tested, 39,898 pairs, 13,147 at BH < 0.05, Plp1's 0.185 beside a
0.015 null median) are recorded in ``paper/facts.json``; this check recomputes
them through the package entry and compares with the figure's own JSON, so the
package is judged by the table the paper read, not by a fresh plausible run.

    python -m tests.check_peak_gene_p22
    python -m tests.check_peak_gene_p22 --data <viewer-datasets>

Inputs are the tutorial STAMO pair and the mouse GTF in the unified store.
About three minutes on this machine: 9,205 genes times their 12 in-window
peaks and 30 null peaks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from statools.seareg_regulatory import peak_gene_association

DEFAULT = Path("/disk1/dabiao/axiomics-projects/viewer-datasets")
FIG = (Path(__file__).resolve().parents[2]
       / "spatia" / "paper" / "figure" / "data")
KEYS = ("genes_tested", "pairs_tested", "pairs_padj_0.05", "best_rho",
        "median_abs_rho", "median_gene_null", "window_bp")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT))
    parser.add_argument("--json", default=str(FIG / "p22_peak_gene.json"))
    args = parser.parse_args()
    base = Path(args.data) / "tutorial" / "stamo"
    gtf = (base / "gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz")

    import anndata as ad

    rna = ad.read_h5ad(base / "P22_H3K27ac_RNA.h5ad")
    ct = ad.read_h5ad(base / "P22_H3K27ac_cuttag.h5ad")
    out = peak_gene_association(rna, ct, rna.var_names, ct.var_names, gtf)

    recorded = json.loads(Path(args.json).read_text())
    want = recorded["numbers"]
    got = out["numbers"]
    for key in KEYS:
        assert got[key] == want[key], f"{key}: port {got[key]} vs {want[key]}"
    assert out["top"][0]["gene"] == recorded["top"][0]["gene"]
    assert out["top"][0]["peak"] == recorded["top"][0]["peak"]
    assert out["per_gene_best"]["Plp1"]["rho"] == 0.185
    print(f"PASS  {got['pairs_tested']} pairs over {got['genes_tested']} genes; "
          f"{got['pairs_padj_0.05']} at padj<0.05; best |rho| {got['best_rho']} "
          f"({out['top'][0]['gene']}); median null {got['median_gene_null']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
