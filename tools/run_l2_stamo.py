"""L2 for stamo on tutorial T1 (P22: RNA + H3K27ac on the same 9,370 spots).

The tutorial prints no accuracy -- it plots a joint UMAP, the domains on both
sections and one cross-predicted marker -- so the bar is "runs on the
tutorial's own input with the tutorial's own parameters, and the output has
the structure the tutorial shows": two modalities through one genomic
guidance graph, a joint latent, and domains written on both halves.

This driver does not re-implement the assembly: the workbench already has one
(`service/tools/runners/stamo.py`, which builds the modality blocks, the
guidance graph, the spatial graphs, the OT alignment and the joint fit). What
this adds is the tutorial's parameters and the two input files, so the L2 run
is the product path rather than a side script.

    # in the env that carries STAMO and bedtools
    SPATIA_STAMO_GTF=<gencode.vM25 ... .gtf.gz> \
        python tools/run_l2_stamo.py [n_epochs] [--out=<dir>]

Tutorial parameters this sets (`Tutorial1_RNA_H3K27ac.ipynb`): n_hvg 5000 on
the RNA counts, n_peak 100000 for the peak LSI block, `rad_cutoff=1.3` -- the
P22 coordinates are array units, not micrometres, which is why the card's
Visium default of 250 would cover the whole section here. n_domains has no
tutorial value (the notebook clusters the joint latent with leiden at 1.3), so
it stays at the card's 7 and is reported as a choice, not a result.
"""
import os
import sys
import time

from _data import data, spatia

ROOT = data("tutorial/stamo")

TUTORIAL = {
    "n_hvg": 5000,        # sc.pp.highly_variable_genes(strna, n_top_genes=5000)
    "n_peak": 100000,     # Epigenome_preprocess(n_peak=100000)
    "rad_cutoff": 1.3,    # Cal_Spatial_Net(adata, rad_cutoff=1.3), array units
}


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

    # ``STAMO.config.BEDTOOLS_PATH`` feeds ``set_bedtools_path``, which stores
    # the value as a *directory* and appends ``bedtools`` when it shells out.
    # The workbench passes the executable itself (``.../bin/bedtools`` + os.sep),
    # so the command becomes ``.../bin/bedtools/bedtools`` and raises
    # NotADirectoryError -- which pybedtools then fails to explain (KeyError on
    # its errno table). Normalise to the directory here; STAMO.utils binds this
    # name at import time, so patching before the runner imports STAMO is what
    # makes the patch take.
    from pybedtools import helpers

    original_set = helpers.set_bedtools_path

    def _set_path(path=""):
        text = "" if not path else str(path).rstrip("/")
        if text and os.path.basename(text) == "bedtools":
            text = os.path.dirname(text)
        return original_set(text)

    helpers.set_bedtools_path = _set_path


def _wire_environment():
    """Make ``python tools/run_l2_stamo.py`` enough to run inside the STAMO env.

    Two things are not on that interpreter's path: the workbench's alias
    package (``spatia_stamo`` binds the vendored/installed ``STAMO``), which
    lives in the source tree, and ``bedtools``, which sits next to the
    interpreter and which STAMO checks by shelling out (exit 127 otherwise --
    a bare ``PATH`` miss, not a missing install).
    """
    for path in (spatia("algorithms/common/src"),
                 spatia("algorithms/aliases/src")):
        if path not in sys.path:
            sys.path.append(path)
    bin_dir = os.path.dirname(sys.executable)
    os.environ.setdefault("SPATIA_STAMO_BEDTOOLS", bin_dir)
    # pybedtools decides at *import* whether `sortBed` and friends exist, from
    # the path it resolves then and caches for the session. The workbench sets
    # STAMO.config.BEDTOOLS_PATH later, inside the runner -- too late, and the
    # symptom is `NotImplementedError: "sortBed" does not appear to be
    # installed` even though `bedtools --version` works. PATH and
    # BEDTOOLS_PATH therefore have to be in place before anything imports it.
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("BEDTOOLS_PATH", os.path.join(bin_dir, "bedtools"))


def main(argv):
    _wire_environment()
    epochs = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else 300
    out = next((a.split("=", 1)[1] for a in argv[1:] if a.startswith("--out=")),
               "/tmp/l2_stamo")
    seed = next((int(a.split("=", 1)[1]) for a in argv[1:]
                 if a.startswith("--seed=")), 666)
    # the tutorial clusters the joint latent with leiden at 1.3 (no fixed G);
    # mclust is the card's default engine and needs `mclust_py`, which the
    # STAMO environment does not carry, so tied_gmm is the fallback there
    clustering = next((a.split("=", 1)[1] for a in argv[1:]
                       if a.startswith("--clustering=")), "mclust")
    _pybedtools_shim()
    sys.path.insert(0, spatia())
    import anndata as ad
    import service.tools.runners.stamo as runner

    rna = f"{ROOT}/P22_H3K27ac_RNA.h5ad"
    cut = f"{ROOT}/P22_H3K27ac_cuttag.h5ad"
    adata = ad.read_h5ad(rna)
    params = dict(TUTORIAL, latent_dim=50, max_epochs=epochs, align_burnin=50,
                  data_batch_size=128, n_domains=7, clustering=clustering,
                  skip_unimodal_clustering=False, seed=seed)
    print(f"{adata.n_obs} spots x {adata.n_vars} RNA features; "
          f"reference {cut}")
    print(f"params {params}")
    print(f"gtf {os.environ.get('SPATIA_STAMO_GTF', '<unset: rank-paired graph>')}")
    t0 = time.perf_counter()
    result = runner.run(adata=adata, params=params, out=out,
                       input_path=rna, reference=cut)
    print(f"\n{time.perf_counter() - t0:.1f} s")
    print(f"{'tutorial':>22s}  no number (joint UMAP + domains + cross-predict)")
    for k in sorted(result["result"]):
        v = result["result"][k]
        s = str(v)
        print(f"{k:>22s}  {s[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
