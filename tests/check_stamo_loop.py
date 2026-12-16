"""STAMO's host side: the guidance graph, the minibatch collate, the epoch loop.

``check_stamo.py`` covers one training step.  This covers what the step is fed
and how many times:

* the **guidance graph** -- ``genomics.rna_anchored_guidance_graph`` (473) with
  its ``window_graph`` sweep (372), ``interval_dist`` (352),
  ``dist_power_decay`` (445), ``Bed.expand`` (185) and the
  ``compose_multigraph`` / ``reachable_vertices`` / self-loop stage of
  ``graph.py`` -- built on the tutorial's input shape (RNA genes with strand
  and genomic coordinates, peaks with coordinates, HVG propagation) and
  compared against **upstream's own function** on that input.  The
  comparison is by edge multiset, not order: upstream's self-loop stage
  iterates a ``set`` of feature names (genomics.py 583-589), so the order of
  features that take part in no overlap edge -- and therefore the graph's
  edge order -- changes with ``PYTHONHASHSEED`` between runs.  The port fixes
  first-seen order, which is what a graph loaded back from graphml needs;
* the **collate** -- ``AnnDataset`` (data.py 380, ``__getitem__`` 524,
  ``_get_idx_pmsk`` 453, ``propose_shuffle`` 753) and ``GraphDataset`` (800,
  ``graph2triplet`` 866, ``propose_shuffle`` 925), compared against
  **upstream's own classes** on the same input and seeds: the shared view, the
  paired mask, the epoch permutation, the one-hop neighbour expansion, the
  spatial submatrix, the graph's edge sample and its negative endpoints;
* the **schedule** -- ``compute_losses``' ``anneal`` (368-369) for
  ``align_burnin`` of a count, ``None`` and ``inf``, and ``STAMOModel.fit``'s
  AUTO formulas (1000-1032), against a float64 transcription;
* the **epoch loop** -- ``Trainer.fit`` (base.py 117) with the
  ``LRScheduler`` and ``EarlyStopping`` plugins (plugins.py 176, 64): the
  per-epoch fetch order, the graph loader's cycling and reshuffling, the
  learning-rate reductions, the checkpoint/early-stop/restore bookkeeping,
  and **one full epoch's parameter trajectory**;
* what ``fit`` hands the step: ``enorm = normalize_edges(eidx, ewt)`` over the
  whole guidance graph (stamo.py 598-604), cleared afterwards (678-684);
* the **port's own trainer and step**: ``stamo.Trainer`` + ``stamo.Step``
  driven by ``stamo.fit`` for two epochs, against the same float64
  transcription, with the graph fetch and the whole graph as *different* edge
  sets in each step (stamo.py 401 vs 405), the RMSprop state carried between
  steps, and the step's keyed draws.

Which upstream tree this compares against.  :func:`_upstream` imports the copy
``$STAMO_SRC`` names, or else the vendored patched checkout under ``spatia``'s
``algorithms/packages/stamo/STAMO`` -- the one the product runs.  In that copy
``AnnDataset.__getitem__`` expands each fetch with the precomputed one-hop
in-neighbour table ``_expand_neighbors`` (data.py 495, 552) rather than
``k_hop_subgraph`` per fetch, and builds the spatial submatrix with
``torch.from_numpy`` (data.py 567); the stand-in module provides it.

Why upstream's own code can run here.  PyTorch, pybedtools, bedtools,
``ignite``, ``dill``, ``sparse``, ``pynvml``, ``ot`` and ``annoy`` are not
installed in this interpreter (the port needs wgpu; upstream needs torch).
The guidance graph and the two datasets, however, are pandas/networkx/numpy
code, so :func:`_upstream` supplies stand-ins for ``bedtools sort``'s sorted
interval stream and for the handful of tensor operations the datasets perform
(``as_tensor``, ``from_numpy``, ``eye``, ``cat``, ``unique``,
``index_select``).  Nothing upstream computes *from the graph* is replaced.
The stand-ins are pinned by the witnesses below: the neighbour expansion is
recomputed independently from the adjacency, and every drawn negative must be
absent from the edge set.

What is *not* covered, and why:

* **the fetch order**.  Upstream's ``DataLoader`` draws ``randperm`` from a
  ``torch.Generator``; this port substitutes a numpy permutation with the same
  per-pass seed (both visit every fetch exactly once).  Reproducing torch's
  sampler would mean re-implementing torch's MT19937 stream, which is not the
  loop's arithmetic.  The counts -- one fetch per row, the graph loader's
  recycling -- are checked;
* **validation**.  Upstream has none: ``val_split`` is required but unused,
  the split and the validator are commented out (stamo.py 613-616, 640-650)
  and ``val_loader`` is ``None``, so early stopping monitors the training
  average.  The check runs exactly that;
* **a step's random draws**.  Dropout masks and reparameterisation noise are
  inputs in this package (see ``stamo.Step``), and ``stamo.step_noise`` keys
  them by the step index; both trajectories hand the two sides the same arrays
  from that stream, so a draw-order divergence would show as a trajectory
  divergence, not as a shared input.

The bar.  Per quantity, ``32x`` the floor a float32 evaluation of the reference
measures, never below ``2e-6`` -- the rule the other float64 transcriptions
use.  Combinatorial quantities (an edge set, an index array, a count) are
compared for equality instead, and their rows say ``exact``.  The trajectory's
floor is the same reference loop evaluated in float32.

A shared-derivation warning, the class of error the acceptance ladder says a
float64 check cannot see: the schedule formulas and the two plugin state
machines are transcribed from the same lines the port was written from.  They
are checked for arithmetic against those lines, not against a different
reading of the paper; the graph and the collate do not have this problem
because their reference is the upstream code.
"""
import math
import os
import types

import numpy as np

from statools.kernels import stamo as S
from tests import SKIP
from tests.check_stamo import du_fwd, fwd, num_grad, rms_step

BAR_MIN = 2e-6
BAR_FACTOR = 32.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# $STAMO_SRC points at a copy elsewhere; by default the patched upstream sits
# in `spatia`'s `algorithms/packages`, beside this checkout.
STAMO_CANDIDATES = tuple(s for s in (
    os.environ.get("STAMO_SRC"),
    # The vendored checkout that sits beside this repo. It carries the
    # ``STAMO/`` package the guard below looks for; the ``spatia`` copy does
    # not, so without this candidate the check SKIPped on a machine that has
    # the reference -- and a check that can never run is not a cautious one,
    # it is an absent one. Order matters: the first candidate holding a
    # ``STAMO/`` wins, and ``$STAMO_SRC`` still overrides both.
    os.path.abspath(os.path.join(ROOT, os.pardir, ".statools", "src", "STAMO")),
    os.path.abspath(os.path.join(
        ROOT, os.pardir, "spatia", "algorithms", "packages", "stamo", "STAMO")),
) if s)


# ------------------------------------------------------------------- rows
class Rows:
    """One line per quantity; a row is over its bar when ratio > 1."""

    def __init__(self, title):
        self.title = title
        self.rows = []

    def num(self, name, got, ref64, ref32):
        w = np.asarray(ref64, np.float64)
        g = np.asarray(got, np.float64)
        a = np.asarray(ref32, np.float64)
        scale = max(float(np.abs(w).max()) if w.size else 0.0, 1e-30)
        floor = float(np.abs(a - w).max()) / scale if w.size else 0.0
        bar = max(BAR_MIN, BAR_FACTOR * floor)
        rel = float(np.abs(g - w).max()) / scale if w.size else 0.0
        self.rows.append((name, rel, bar, "num"))

    def exact(self, name, ok):
        self.rows.append((name, 0.0 if ok else 1.0, 1.0, "exact"))

    def report(self):
        print(f"\n{self.title}")
        worst, bad = 0.0, 0
        for name, rel, bar, kind in self.rows:
            r = rel / bar if kind == "num" else (0.0 if rel == 0.0
                                                 else float("inf"))
            worst = max(worst, r)
            if r > 1.0:
                bad += 1
                print(f"  FAIL {name:<44} "
                      + (f"{rel:.2e}  bar {bar:.1e}" if kind == "num"
                         else "differs"))
            elif r > 0.25:
                print(f"  {name:<44} "
                      + (f"{rel:9.2e}  bar {bar:8.1e}" if kind == "num"
                         else "exact") + f"  {r:6.2f}x")
        n_exact = sum(1 for row in self.rows if row[3] == "exact")
        print(f"  {len(self.rows)} quantities ({n_exact} exact), {bad} over "
              f"the bar, worst {worst:.2f}x")
        return worst


# ------------------------------------------------------- upstream, as a library
class _Tensor:
    """The tensor operations upstream's ``k_hop_subgraph`` performs.

    ``data.py:88-115`` needs ``new_empty``, ``fill_``, item assignment,
    ``index_select``, ``cat`` and ``unique`` on int masks and index arrays.
    This is dense numpy; nothing arithmetic.
    """

    device = "cpu"

    def __init__(self, a):
        self.a = np.asarray(a)

    def new_empty(self, n, dtype=None):
        return _Tensor(np.zeros(n, bool))

    def size(self, i):
        return self.a.shape[i]

    def fill_(self, v):
        self.a[...] = v
        return self

    def __setitem__(self, k, v):
        self.a[k] = v.a if isinstance(v, _Tensor) else v

    def __getitem__(self, k):
        return _Tensor(self.a[k.a] if isinstance(k, _Tensor) else self.a[k])

    def __len__(self):
        return len(self.a)

    def __iter__(self):
        if self.a.ndim == 2:
            return iter([_Tensor(r) for r in self.a])
        return iter(self.a)

    def to(self, device):
        return self

    def flatten(self):
        return _Tensor(self.a.reshape(-1))

    def numpy(self):
        return self.a

    def unique(self, return_inverse=False):
        u = np.unique(self.a)
        if return_inverse:
            return _Tensor(u), _Tensor(np.zeros(u.size, np.int64))
        return _Tensor(u)


def _as_np(x):
    return np.asarray(x.a if isinstance(x, _Tensor) else x)


def _upstream():
    """Import the vendored STAMO without the pieces this interpreter lacks.

    ``scipy.stats`` is imported before the torch stand-in because scipy's
    array-api compatibility layer probes ``sys.modules['torch']``.  The
    stand-ins replace module-level names only; the functions compared below
    are upstream's own.
    """
    src = os.environ.get("STAMO_SRC") or next(
        (s for s in STAMO_CANDIDATES if os.path.isdir(os.path.join(s, "STAMO"))),
        None)
    if src is None:
        # No upstream checkout: the comparison cannot run. SKIP (77), not a
        # failure -- the gate counts it as unverified, which is what it is.
        print("SKIP: set STAMO_SRC to the directory containing STAMO/; "
              "the guidance graph and the collate are compared against "
              "upstream's own functions")
        raise SystemExit(SKIP)
    if src not in os.sys.path:
        os.sys.path.insert(0, src)
    import scipy.stats  # noqa: F401  (before the torch stand-in)

    pb = types.ModuleType("pybedtools")
    pbc = types.ModuleType("pybedtools.cbedtools")
    pbh = types.ModuleType("pybedtools.helpers")

    class Interval:
        def __init__(self, chrom, start, stop, name=None, score=".",
                     strand="."):
            self.chrom, self.start, self.stop = chrom, int(start), int(stop)
            self.name, self.score, self.strand = name, score, strand

    class BedTool:
        """pybedtools' interval stream; ``sort`` is bedtools': chrom, start."""

        def __init__(self, it):
            self._v = list(it)

        def sort(self, stream=False):
            return BedTool(sorted(self._v,
                                  key=lambda i: (i.chrom, i.start, i.stop)))

        def __iter__(self):
            return iter(self._v)

    pbc.Interval = Interval
    pb.BedTool = BedTool
    pb.Interval = Interval
    pb.cleanup = lambda *a, **k: None
    pbh.set_bedtools_path = lambda *a, **k: None
    for name, mod in (("pybedtools", pb), ("pybedtools.cbedtools", pbc),
                      ("pybedtools.helpers", pbh)):
        os.sys.modules[name] = mod

    t = types.ModuleType("torch")
    tn = types.ModuleType("torch.nn")
    tnm = types.ModuleType("torch.nn.modules")
    tnb = types.ModuleType("torch.nn.modules.batchnorm")
    tud = types.ModuleType("torch.utils.data")

    class _Dataset:
        def __init__(self, *a, **k):
            pass

    class _DataLoader:
        def __init__(self, *a, **k):
            pass

    tnb._NormBase = type("_NormBase", (), {})
    tn.Module = type("Module", (), {})
    tn.modules = tnm
    tnm.batchnorm = tnb
    t.nn = tn
    t.utils = types.SimpleNamespace(data=tud)
    tud.Dataset = _Dataset
    tud.DataLoader = _DataLoader
    t.Tensor = _Tensor
    t.device = lambda *a, **k: "cpu"
    # utils.get_default_numpy_dtype reads str(torch.get_default_dtype())
    t.get_default_dtype = lambda: "torch.float32"
    t.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace())
    t.cuda = types.SimpleNamespace(empty_cache=lambda: None)
    t.bool = bool
    t.tensor = lambda x, **k: _Tensor(x)
    t.as_tensor = lambda x, **k: _Tensor(x)
    # the vendored copy's AnnDataset builds the spatial submatrix with
    # ``torch.from_numpy(adj[idx][:, idx].toarray())`` (data.py:567)
    t.from_numpy = lambda x, **k: _Tensor(x)
    t.LongTensor = lambda x: _Tensor(x)
    t.FloatTensor = lambda x: _Tensor(np.asarray(x, np.float32))
    t.eye = lambda n: _Tensor(np.eye(n))
    t.index_select = lambda m, d, idx, out=None: (
        out.__setitem__(slice(None), _Tensor(m.a[idx.a])) if out is not None
        else _Tensor(m.a[idx.a]))
    t.cat = lambda xs: _Tensor(np.concatenate(
        [x.a if isinstance(x, _Tensor) else np.asarray(x) for x in xs]))
    for name, mod in (("torch", t), ("torch.nn", tn),
                      ("torch.nn.modules", tnm),
                      ("torch.nn.modules.batchnorm", tnb),
                      ("torch.utils", t.utils), ("torch.utils.data", tud)):
        os.sys.modules[name] = mod

    nv = types.ModuleType("pynvml")
    nv.nvmlInit = lambda *a, **k: None
    nv.nvmlShutdown = lambda: None
    nv.nvmlDeviceGetCount = lambda: 0
    nv.nvmlDeviceGetHandleByIndex = lambda i: None
    nv.nvmlDeviceGetName = lambda h: b""
    nv.nvmlDeviceGetMemoryInfo = lambda h: None
    os.sys.modules["pynvml"] = nv
    os.sys.modules["ot"] = types.ModuleType("ot")
    os.sys.modules["ot"].emd = lambda *a, **k: None
    os.sys.modules["annoy"] = types.ModuleType("annoy")
    os.sys.modules["annoy"].AnnoyIndex = type("AnnoyIndex", (), {})

    import importlib
    pkg = types.ModuleType("STAMO")
    pkg.__path__ = [os.path.join(src, "STAMO")]
    pkg.__package__ = "STAMO"
    pkg.version = lambda name: "0"
    os.sys.modules["STAMO"] = pkg
    genomics = importlib.import_module("STAMO.genomics")
    # bedtools sorts and streams the intervals; the BedTool stand-in above
    # already does, so only the binary check is skipped
    genomics.check_deps = lambda *a, **k: None
    models = types.ModuleType("STAMO.models")
    models.__path__ = [os.path.join(src, "STAMO", "models")]
    models.__package__ = "STAMO.models"
    os.sys.modules["STAMO.models"] = models
    data = importlib.import_module("STAMO.models.data")
    num = importlib.import_module("STAMO.num")
    return types.SimpleNamespace(genomics=genomics, data=data, num=num,
                                 src=src)


# ------------------------------------------------------------- the guidance case
def guidance_case():
    """The tutorial's input shape: RNA genes with strand, one peak modality.

    ``Tutorial1`` reads ``chrom``/``chromStart``/``chromEnd`` from a GTF for
    the RNA modality and splits them out of the peaks' ``var_names``, marks
    HVGs on both, and calls ``rna_anchored_guidance_graph(rna, atac)`` with the
    defaults (``gene_region="combined"``, ``promoter_len=2000``,
    ``extend_range=0``).  Starts are distinct per chromosome so the interval
    sort has no tie to break.
    """
    rna = {
        "name": [f"g{i}" for i in range(9)],
        "chrom": ["chr1", "chr1", "chr1", "chr1", "chr1", "chr2", "chr2",
                  "chr2", "chr2"],
        "start": np.array([100, 900, 2500, 4200, 6000, 300, 1800, 3500, 5200]),
        "stop": np.array([800, 1700, 3300, 5000, 6800, 1100, 2600, 4300, 6000]),
        "strand": ["+", "-", "+", "-", "+", "+", "-", "+", "-"],
        "highly_variable": [True, False, True, True, False, True, True,
                            False, True],
    }
    peaks = {
        "name": ["chr1:700-1000", "chr1:2600-3000", "chr1:4400-4700",
                 "chr2:500-900", "chr2:3900-4200", "chr2:5500-5900"],
        "chrom": ["chr1", "chr1", "chr1", "chr2", "chr2", "chr2"],
        "start": np.array([700, 2600, 4400, 500, 3900, 5500]),
        "stop": np.array([1000, 3000, 4700, 900, 4200, 5900]),
        "highly_variable": [False] * 6,
    }
    return rna, peaks


def _upstream_guidance(up, rna, peaks, **kws):
    from anndata import AnnData

    def adata(ds, with_strand):
        a = AnnData(np.zeros((2, len(ds["name"]))))
        a.var_names = ds["name"]
        a.var["chrom"] = ds["chrom"]
        a.var["chromStart"] = ds["start"]
        a.var["chromEnd"] = ds["stop"]
        if with_strand:
            a.var["strand"] = ds["strand"]
        a.var["highly_variable"] = ds["highly_variable"]
        return a

    r, p = adata(rna, True), adata(peaks, False)
    graph = up.genomics.rna_anchored_guidance_graph(r, p, **kws)
    return graph, np.asarray(p.var["highly_variable"], bool)


def _nx_edges(graph):
    """``(u, v, kind) -> (weight, sign)`` from an ``nx.MultiDiGraph``."""
    out = {}
    for (u, v, _key), attrs in graph.edges.items():
        out[(u, v, attrs["type"])] = (float(attrs["weight"]),
                                      int(attrs["sign"]))
    return out


def guidance_section(rows, up, rna, peaks):
    for tag, kws in (("tutorial", {}),
                     ("extend500", {"extend_range": 500}),
                     ("promoter", {"gene_region": "promoter",
                                   "promoter_len": 1500}),
                     ("genebody", {"gene_region": "gene_body"})):
        ug, u_hvg = _upstream_guidance(up, rna, peaks, **kws)
        pg, p_hvg = S.rna_anchored_guidance_graph(rna, [peaks], **kws)
        ue = _nx_edges(ug)
        pe = {(u, v, kind): (w, s) for u, v, w, s, kind in pg.edge_names()}
        rows.exact(f"guide[{tag}].vertices", set(ug.nodes) == set(pg.names))
        rows.exact(f"guide[{tag}].edges", set(ue) == set(pe))
        shared = sorted(set(ue) & set(pe))
        rows.num(f"guide[{tag}].weights", [pe[k][0] for k in shared],
                 [ue[k][0] for k in shared],
                 [np.float32(ue[k][0]) for k in shared])
        rows.exact(f"guide[{tag}].signs",
                   all(ue[k][1] == pe[k][1] for k in shared))
        rows.exact(f"guide[{tag}].hvg_propagated",
                   np.array_equal(u_hvg, p_hvg[0]))

        # the tutorial's subgraph to the highly variable features, and the
        # sorted vertex list STAMOModel is constructed with
        keep = [n for n, h in zip(rna["name"], rna["highly_variable"]) if h]
        keep += [n for n, h in zip(peaks["name"], u_hvg) if h]
        usub, psub = ug.subgraph(keep), pg.subgraph(keep)
        rows.exact(f"guide[{tag}].hvf_edges",
                   set(_nx_edges(usub)) == {(u, v, kind) for u, v, _w, _s, kind
                                            in psub.edge_names()})
        rows.exact(f"guide[{tag}].vertices_sorted",
                   sorted(usub.nodes) == sorted(psub.names))

    # independent witnesses: edges are twice the overlap pairs plus one loop
    # per feature, and the extend-500 weights are the decay formula
    g, _ = S.rna_anchored_guidance_graph(rna, [peaks], extend_range=500)
    kinds = [k for _u, _v, _w, _s, k in g.edge_names()]
    rows.exact("guide.witness_edge_count",
               len(kinds) == 2 * kinds.count("fwd") + kinds.count("loop"))
    dists = [500, 250, 0, 1999]
    want = [((abs(d) + 1000) / 1000.0) ** -0.75 for d in dists]
    rows.num("guide.witness_decay", [S.dist_power_decay(d) for d in dists],
             want, [np.float32(w) for w in want])


# ---------------------------------------------------------------- collate case
def collate_case(features=None):
    """Two modalities that partly share cell names, with spatial sectors.

    Modality 0 has ``s0..s4``; modality 1 has ``s1, s3`` (shared, so the
    paired mask has both-modality rows) plus ``t1, t2``.  Each modality's
    adjacency is a ring with self-loops -- what ``Cal_Spatial_Net`` leaves in
    ``uns['adj']``/``uns['edgeList']``.
    """
    rng = np.random.RandomState(2)
    adjs = []
    for n in (5, 4):
        a = np.zeros((n, n), np.float64)
        for i in range(n):
            a[i, i] = 1.0
            a[i, (i + 1) % n] = 1.0
            a[(i + 1) % n, i] = 1.0
        adjs.append(a)
    return {
        "features": features or [[f"f0_{i}" for i in range(4)],
                                 [f"f1_{i}" for i in range(3)]],
        "xuids": [["s0", "s1", "s2", "s3", "s4"], ["s1", "s3", "t1", "t2"]],
        "x": [rng.randint(0, 5, (5, 4)).astype(np.float32),
              rng.randint(0, 5, (4, 3)).astype(np.float32)],
        "xrep": [rng.randn(5, 2).astype(np.float32),
                 rng.randn(4, 2).astype(np.float32)],
        "xbch": [np.zeros(5, np.int64), np.zeros(4, np.int64)],
        "xlbl": [-np.ones(5, np.int64), -np.ones(4, np.int64)],
        "xdwt": [np.ones(5, np.float32), np.ones(4, np.float32)],
        "adjs": adjs,
    }


def _upstream_ann(up, case):
    """Upstream's ``AnnDataset`` on the same arrays.

    ``configure_dataset`` (models/__init__.py 24) lives in a package whose
    import pulls dill/ignite/torch_geometric, so its output dictionary is
    written out here, field for field (prob model, HVG features, layer, rep,
    no batches/cell types/discriminator weights, ``use_obs_names``).
    """
    import scipy.sparse as sp
    from anndata import AnnData

    adatas, configs = [], []
    for k, names in enumerate(case["xuids"]):
        a = AnnData(np.asarray(case["x"][k]))
        a.obs_names = names
        a.var_names = list(case["features"][k])
        a.layers["counts"] = a.X.copy()
        a.obsm["X_rep"] = np.asarray(case["xrep"][k])
        a.uns["adj"] = sp.csr_matrix(np.asarray(case["adjs"][k]))
        a.uns["edgeList"] = np.nonzero(a.uns["adj"])
        adatas.append(a)
        configs.append({
            "prob_model": "NB", "use_highly_variable": True,
            "features": a.var_names.to_numpy().tolist(), "use_layer": "counts",
            "use_rep": "X_rep", "rep_dim": case["xrep"][k].shape[1],
            "use_batch": None, "batches": None, "use_cell_type": None,
            "cell_types": None, "use_dsc_weight": None, "use_obs_names": True,
        })
    return up.data.AnnDataset(adatas, configs, mode="train")


def _port_ann(case):
    return S.AnnDataset(case["xuids"], {
        "x": case["x"], "xrep": case["xrep"], "xbch": case["xbch"],
        "xlbl": case["xlbl"], "xdwt": case["xdwt"]}, case["adjs"],
        mode="train")


def _port_graph_from_nx(rows, tag, graph):
    """The port's ``Guidance`` from upstream's graph, in upstream's order."""
    g = S.Guidance.from_edges(
        list(graph.nodes),
        [(u, v, float(attrs["weight"]), int(attrs["sign"]), attrs["type"])
         for (u, v, _key), attrs in graph.edges.items()])
    vertices = sorted(graph.nodes)
    want = [(vertices.index(u), vertices.index(v))
            for (u, v, _k) in graph.edges]
    got = list(zip(*S.edge_triplets(g, vertices)[0]))
    rows.exact(f"{tag}.triplet_index", want == got)
    return g, vertices


def graph_numerics_section(rows, up, g, vertices):
    """``num.vertex_degrees`` (315) and ``num.normalize_edges`` (349), against
    upstream's own functions on the guidance graph's triplets.

    ``normalize_edges(eidx, ewt)`` is what ``fit`` hands the graph encoder, and
    the sampler's probabilities are built from ``vertex_degrees``; both are
    dtype-sensitive (float32 accumulation and division), so the comparison is
    on the exact arrays.
    """
    eidx, ewt, _esgn = S.edge_triplets(g, vertices)
    for direction in ("in", "out", "both"):
        rows.num(f"graph.vertex_degrees.{direction}",
                 S.vertex_degrees(eidx, ewt, direction=direction),
                 up.num.vertex_degrees(eidx, ewt, direction=direction),
                 np.asarray(up.num.vertex_degrees(eidx, ewt,
                                                  direction=direction),
                            np.float32))
    for method in ("in", "out", "sym", "keepvar"):
        want = up.num.normalize_edges(eidx, ewt, method)
        rows.num(f"graph.normalize_edges.{method}",
                 S.normalize_edges(eidx, ewt, method), want,
                 np.asarray(want, np.float32))


def collate_section(rows, up, rna, peaks):
    import pandas as pd

    ug, _ = _upstream_guidance(up, rna, peaks)
    g, vertices = _port_graph_from_nx(rows, "collate", ug)

    # ---- the graph dataset: probabilities, edge sample, negatives
    u_gd = up.data.GraphDataset(ug, pd.Index(vertices), neg_samples=3,
                                weighted_sampling=True, deemphasize_loops=True)
    p_gd = S.GraphDataset(*S.edge_triplets(g, vertices), neg_samples=3)
    rows.exact("collate.graph_eidx", np.array_equal(
        u_gd.eidx, S.edge_triplets(g, vertices)[0]))
    rows.exact("collate.graph_effective_enum",
               p_gd.effective_enum == u_gd.effective_enum)
    rows.exact("collate.graph_size", p_gd.size == u_gd.size)
    rows.num("collate.graph_vprob", p_gd.vprob, u_gd.vprob,
             np.asarray(u_gd.vprob, np.float32))
    rows.num("collate.graph_eprob", p_gd.eprob, u_gd.eprob,
             np.asarray(u_gd.eprob, np.float32))
    u_gd.prepare_shuffle(num_workers=0, random_seed=5)
    p_gd.prepare_shuffle(random_seed=5)
    known = {(int(i), int(j), int(s)) for (i, j), s in
             zip(u_gd.eidx.T, u_gd.esgn)}
    for epoch in range(3):
        u_gd.shuffle()
        p_gd.shuffle()
        rows.exact(f"collate.neg[{epoch}].edges",
                   sorted(map(tuple, u_gd.samp_eidx.T.tolist())) ==
                   sorted(map(tuple, p_gd.samp_eidx.T.tolist())))
        rows.num(f"collate.neg[{epoch}].weights", p_gd.samp_ewt,
                 u_gd.samp_ewt, np.asarray(u_gd.samp_ewt, np.float32))
        rows.exact(f"collate.neg[{epoch}].signs",
                   np.array_equal(u_gd.samp_esgn, p_gd.samp_esgn))
        # witnesses from upstream's own rules: the positives are real edges,
        # every negative is absent from the edge set, the ratio is 1:3
        pos = u_gd.samp_ewt > 0
        rows.exact(f"collate.neg[{epoch}].positives_are_edges",
                   all((int(i), int(j), int(s)) in known
                       for (i, j), s in zip(u_gd.samp_eidx.T[pos].tolist(),
                                            u_gd.samp_esgn[pos].tolist())))
        rows.exact(f"collate.neg[{epoch}].negatives_absent",
                   all((int(i), int(j), int(s)) not in known
                       for (i, j), s in zip(u_gd.samp_eidx.T[~pos].tolist(),
                                            u_gd.samp_esgn[~pos].tolist())))
        rows.exact(f"collate.neg[{epoch}].positive_count",
                   int(pos.sum()) == u_gd.effective_enum)

    # ---- the data dataset: the view, the paired mask, the neighbour expansion
    graph_numerics_section(rows, up, g, vertices)
    case = collate_case()
    u_ad, p_ad = _upstream_ann(up, case), _port_ann(case)
    rows.exact("collate.view_idx", list(u_ad.view_idx) == list(p_ad.view_idx))
    rows.exact("collate.view_pmsk",
               np.array_equal(u_ad.shuffle_pmsk, p_ad.shuffle_pmsk))
    rows.exact("collate.view_index_map",
               np.array_equal(u_ad.shuffle_idx, p_ad.shuffle_idx))
    u_ad.prepare_shuffle(num_workers=0, random_seed=11)
    p_ad.prepare_shuffle(random_seed=11)
    for epoch in range(2):
        u_ad.shuffle()
        p_ad.shuffle()
        rows.exact(f"collate.ann_shuffle[{epoch}].idx",
                   np.array_equal(u_ad.shuffle_idx, p_ad.shuffle_idx))
        rows.exact(f"collate.ann_shuffle[{epoch}].pmsk",
                   np.array_equal(u_ad.shuffle_pmsk, p_ad.shuffle_pmsk))
    u_ad.getitem_size = p_ad.getitem_size = 2
    rows.exact("collate.ann_len", len(u_ad) == len(p_ad))
    for i in range(len(u_ad)):
        ui = [_as_np(x) for x in u_ad[i]]
        pi = [np.asarray(x) for x in p_ad[i]]
        ok = len(ui) == len(pi)
        for j, (a, b) in enumerate(zip(ui, pi)):
            ok &= a.shape == b.shape and np.array_equal(
                a.astype(np.float64), b.astype(np.float64))
            if not ok:
                print(f"  item {i}[{j}]: upstream {a.shape}, port {b.shape}")
                break
        rows.exact(f"collate.item[{i}]", ok)
        if not ok:
            break

    # witness: what the collate added to the anchors is exactly the set of
    # one-hop predecessors in that modality's adjacency, and the anchors are
    # the first rows.  Recomputed here from the adjacency, not read back.
    anchors = p_ad.shuffle_idx[0:2].T
    ok = True
    for k, adj in enumerate(case["adjs"]):
        pred = np.flatnonzero((adj[:, anchors[k]] > 0).any(axis=1))
        expect = np.unique(np.concatenate([anchors[k], pred])).size
        block = np.asarray(p_ad[0][k])
        ok &= block.shape[0] == expect
        ok &= np.array_equal(np.asarray(case["x"][k])[anchors[k]], block[:2])
    rows.exact("collate.neighbour_witness", ok)
    return case, g, vertices, u_gd


# ------------------------------------------------------------------- the loop
def ref_anneal(epoch, burnin):
    """``compute_losses`` 368-369, transcribed."""
    return max(1 - (epoch - 1) / burnin, 0) if burnin else 0


def ref_resolve(size, batch, lr, val_split, graph_size):
    """``STAMOModel.fit`` 1000-1032, transcribed."""
    per_epoch = size * (1 - val_split) / batch

    def auto(prg):
        return max(math.ceil(prg / lr / per_epoch), math.ceil(prg))

    return {"graph_batch_size": math.ceil(graph_size / 32),
            "align_burnin": auto(8.0), "max_epochs": auto(48.0),
            "patience": auto(4.0), "reduce_lr_patience": auto(2.0)}


def ref_epochs(data, graph, epochs, seed, data_batch_size=2,
               graph_batch_size=4):
    """``ParallelDataLoader`` + ``DataLoader`` iteration, transcribed.

    ``DataLoader.__iter__`` (data.py 935) reshuffles its dataset first, and the
    parallel loader restarts a cycled loader when it runs out (953-992).  The
    fetch order inside a pass comes from torch's sampler; the substitution is a
    numpy permutation with the same per-pass seed (see the module note).
    """
    out = []
    data.getitem_size = data_batch_size
    graph.getitem_size = graph_batch_size
    data.prepare_shuffle(num_workers=0, random_seed=seed)
    graph.prepare_shuffle(num_workers=0, random_seed=seed)
    passes = 0
    for epoch in range(1, epochs + 1):
        data.shuffle()
        order = np.random.RandomState(seed + epoch - 1).permutation(len(data))
        graph.shuffle()
        passes += 1
        gorder = np.random.RandomState(seed + passes - 1).permutation(len(graph))
        gpos, used, batches = 0, [], []
        for i in order:
            if gpos >= len(gorder):
                graph.shuffle()
                passes += 1
                gorder = np.random.RandomState(
                    seed + passes - 1).permutation(len(graph))
                gpos = 0
            used.append(int(gorder[gpos]))
            batches.append((data[int(i)], graph[int(gorder[gpos])]))
            gpos += 1
        out.append({"epoch": epoch, "order": [int(i) for i in order],
                    "graph_order": used, "batches": batches,
                    "graph_passes": passes})
    return out


def ref_plugins(script, *, align_burnin, safe_burnin, patience,
                reduce_lr_patience, wait_n_lrs, max_epochs, lr=2e-3):
    """``LRScheduler`` (plugins.py 176) and ``EarlyStopping`` (64), transcribed.

    ``ReduceLROnPlateau(mode="min", threshold=1e-4, factor=0.1, cooldown=0,
    eps=1e-8)``; both plugins fire when ``epoch > burnin`` and the
    checkpoint/early-stop pair also wait for ``n_lrs >= wait_n_lrs``.  The
    checkpoint (``n_saved=1``) keeps the best ``-metric`` so far and is
    restored at the end unless it was saved on a NaN epoch.
    """
    burnin = align_burnin if safe_burnin else 0
    best, bad, n_lrs = None, 0, 0
    es_best, es_bad = None, 0
    ck_epoch, ck_score = None, None
    out, stop = [], None
    for epoch in range(1, max_epochs + 1):
        metric = script[epoch - 1]
        if reduce_lr_patience is not None and epoch > burnin:
            if best is None or metric < best * (1.0 - 1e-4):
                best, bad = metric, 0
            else:
                bad += 1
            if bad > reduce_lr_patience:
                new = max(lr * 0.1, 0.0)
                if lr - new > 1e-8:
                    lr = new
                    n_lrs += 1
                bad = 0
        out.append({"epoch": epoch, "metric": metric, "lr": lr,
                    "n_lrs": n_lrs})
        if patience is not None and epoch > burnin and n_lrs >= wait_n_lrs:
            score = -metric
            if ck_score is None or score > ck_score:
                ck_epoch, ck_score = epoch, score
            if es_best is None:
                es_best = score
            elif score > es_best:
                es_best, es_bad = score, 0
            else:
                es_bad += 1
                if es_bad >= patience:
                    stop = "early_stop"
                    break
    return {"epochs": out, "stop": stop or "max_epochs",
            "best_epoch": ck_epoch, "restored": ck_epoch is not None}


class ScriptedTrainer:
    """Returns a per-epoch metric; the loop's bookkeeping is what is tested."""

    def __init__(self, script, lr=2e-3):
        self.script = script
        self.lr = lr
        self.epoch = 0
        self.graph = None
        self.calls = 0

    def set_graph(self, eidx, enorm, esgn):
        self.graph = np.asarray(enorm, np.float64).copy()

    def clear_graph(self):
        self.graph = None

    def train_step(self, batch, gbatch, epoch, anneal):
        self.calls += 1
        self.epoch = epoch
        return {"vae_loss": float(self.script[epoch - 1])}

    def snapshot(self):
        return {"epoch": self.epoch}

    def restore(self, snap):
        self.epoch = snap["epoch"]


class RecordingTrainer(ScriptedTrainer):
    def __init__(self, script):
        super().__init__(script)
        self.seen = []

    def train_step(self, batch, gbatch, epoch, anneal):
        self.seen.append((epoch, round(float(anneal), 12),
                          np.asarray(batch[0]).shape[0],
                          np.asarray(gbatch[0]).shape[1]))
        return super().train_step(batch, gbatch, epoch, anneal)


def schedule_section(rows):
    for epoch, burnin in ((1, None), (1, 3), (3, 3), (4, 3), (5, 3), (2, 1),
                          (1, 1), (3, 2.5), (3, float("inf")),
                          (1, float("inf"))):
        want = ref_anneal(epoch, burnin)
        rows.num(f"schedule.anneal.e{epoch}.burnin{burnin}",
                 S.anneal_at(epoch, burnin), np.float64(want),
                 np.float32(want))
    for size, batch, lr, gsize in ((1000, 128, 2e-3, 1000), (57, 4, 1e-3, 40)):
        want = ref_resolve(size, batch, lr, 0.1, gsize)
        got = S.resolve_hyperparams(size, batch, lr, 0.1, gsize)
        for key in want:
            rows.num(f"schedule.{key}.{size}.{batch}.{lr}", got[key],
                     np.float64(want[key]), np.float32(want[key]))
    # upstream's fit refuses an unresolved burn-in (stamo.py 588-592)
    try:
        S.fit(ScriptedTrainer([1.0]), None, None, align_burnin=None,
              max_epochs=1, graph_batch_size=1)
        refused = False
    except ValueError:
        refused = True
    rows.exact("schedule.align_burnin_none_refused", refused)


def plugins_section(rows, case, g, vertices):
    # script, align_burnin, patience, reduce_lr_patience, wait_n_lrs,
    # safe_burnin; the last is models.train's pretrain stage: an infinite
    # anneal with safe_burnin=False, so the plugins run from epoch 1
    scripts = [
        ([1.0, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0, 1.0, 1.0],
         1, 2, 1, 1, True),
        ([1.0, 0.9, 0.95, 0.96, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
         1, 1, 1, 2, True),
        ([1.0, 0.9, 0.95, 0.96, 0.97, 0.98], 1, 2, 1, 1, False),
        ([1.0, 0.99, 0.98, 0.97, 0.96, 0.95], 1, 1, 2, 1, True),
        ([1.0, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99], float("inf"), 2, 1, 1, False),
    ]
    eidx, ewt, esgn = S.edge_triplets(g, vertices)
    for tag, (script, burnin, patience, rlr, wait, safe) in enumerate(scripts):
        data = _port_ann(case)
        gd = S.GraphDataset(eidx, ewt, esgn, neg_samples=3, getitem_size=3)
        want = ref_plugins(script, align_burnin=burnin, safe_burnin=safe,
                           patience=patience, reduce_lr_patience=rlr,
                           wait_n_lrs=wait, max_epochs=len(script))
        tr = ScriptedTrainer(script)
        hist = S.fit(tr, data, gd, data_batch_size=2, graph_batch_size=3,
                     align_burnin=burnin, safe_burnin=safe,
                     max_epochs=len(script), patience=patience,
                     reduce_lr_patience=rlr, wait_n_lrs=wait, random_seed=3)
        rows.exact(f"plugins[{tag}].epochs_run",
                   len(hist.epochs) == len(want["epochs"]))
        for a, b in zip(hist.epochs, want["epochs"]):
            rows.num(f"plugins[{tag}].lr.e{a['epoch']}", a["lr"], b["lr"],
                     np.float32(b["lr"]))
            rows.exact(f"plugins[{tag}].n_lrs.e{a['epoch']}",
                       a["n_lrs"] == b["n_lrs"])
        rows.exact(f"plugins[{tag}].stop", hist.stop == want["stop"])
        rows.exact(f"plugins[{tag}].best_epoch",
                   (hist.best_epoch or 0) == (want["best_epoch"] or 0))
        rows.exact(f"plugins[{tag}].restored",
                   hist.restored == want["restored"])
        rows.exact(f"plugins[{tag}].restored_state",
                   (tr.epoch if hist.restored else None) ==
                   (want["best_epoch"] if hist.restored else None))


def order_section(rows, up, case, g, vertices):
    import pandas as pd

    eidx, ewt, esgn = S.edge_triplets(g, vertices)
    epochs = 3
    ug = _upstream_graph(up)
    want = ref_epochs(_upstream_ann(up, case),
                      up.data.GraphDataset(ug, pd.Index(sorted(ug.nodes)),
                                           neg_samples=3, weighted_sampling=True,
                                           deemphasize_loops=True),
                      epochs, seed=7)
    data = _port_ann(case)
    graph = S.GraphDataset(eidx, ewt, esgn, neg_samples=3, getitem_size=4)
    tr = RecordingTrainer([1.0] * 100)
    hist = S.fit(tr, data, graph, data_batch_size=2, graph_batch_size=4,
                 align_burnin=2, max_epochs=epochs, random_seed=7)
    for got, exp in zip(hist.epochs, want):
        rows.exact(f"order.e{got['epoch']}.data_fetches",
                   got["order"] == exp["order"])
        rows.exact(f"order.e{got['epoch']}.graph_fetches",
                   got["graph_order"] == exp["graph_order"])
        rows.exact(f"order.e{got['epoch']}.graph_passes",
                   got["graph_passes"] == exp["graph_passes"])
        rows.exact(f"order.e{got['epoch']}.steps",
                   got["steps"] == len(exp["batches"]))
        rows.num(f"order.e{got['epoch']}.anneal", got["anneal"],
                 ref_anneal(got["epoch"], 2),
                 np.float32(ref_anneal(got["epoch"], 2)))
    # the loop's own step records: each data fetch once, the anneal per step
    rows.exact("order.steps_recorded",
               len(tr.seen) == sum(e["steps"] for e in hist.epochs))
    rows.num("order.seen_anneal", [a for _e, a, _s, _g in tr.seen],
             [ref_anneal(e, 2) for e, _a, _s, _g in tr.seen],
             [np.float32(ref_anneal(e, 2)) for e, _a, _s, _g in tr.seen])
    # the full graph handed to set_graph, then cleared
    rows.exact("order.graph_cleared", tr.graph is None)


# ------------------------------------------------- the trajectory (real step)
def _spatial_pairs(adj, rng):
    """``sc.STAGATE.forward`` 152-166: upper triangle, then PyG negatives."""
    i, j = np.nonzero(adj > 0)
    keep = i <= j
    pi, pj = i[keep], j[keep]
    known = {(int(a), int(b)) for a, b in zip(pi, pj)}
    known |= {(b, a) for a, b in known}
    ni, nj = [], []
    tries = 0
    while len(ni) < pi.size:
        a, b = rng.randint(0, adj.shape[0], 2)
        tries += 1
        if tries > 100000:
            raise RuntimeError("no valid negative pair: the subgraph has too "
                               "few nodes for its positive edges")
        if a == b or (int(a), int(b)) in known:
            continue
        ni.append(a)
        nj.append(b)
    return (np.concatenate([pi, ni]), np.concatenate([pj, nj]),
            np.concatenate([np.ones(pi.size), np.zeros(len(ni))]).astype(
                np.float32))


def _format_data(items, K):
    """``STAMOTrainer.format_data`` (stamo.py 284): the flat batch, by block."""
    items = list(items)
    return {"x": items[0:K], "xrep": items[K:2 * K],
            "xbch": items[2 * K:3 * K], "xlbl": items[3 * K:4 * K],
            "xdwt": items[4 * K:5 * K], "adj": items[5 * K:6 * K],
            "adj_raw": items[6 * K:7 * K], "pmsk": items[7 * K],
            "eidx": items[7 * K + 1], "ewt": items[7 * K + 2],
            "esgn": items[7 * K + 3]}


class RefTrainer:
    """One upstream ``train_step`` (stamo.py 495) in float64, carried.

    The step's arithmetic is ``check_stamo``'s reference (``fwd``, ``du_fwd``,
    ``num_grad``, ``rms_step``); this wraps it so the *loop* can drive it: the
    parameters and the two RMSprop square averages carry across steps, and the
    draws are taken per step from a seeded stream (the package's resident-draw
    contract).  With ``draws`` set, the per-step arrays (noise, dropout masks,
    the spatial edge pairs) come from that callable instead of ``self.rng``,
    which is how the port's ``Trainer`` and this reference are handed identical
    inputs.

    ``set_graph`` decides the encoder's edge set: ``d["g"]`` is the whole graph
    when it was installed (upstream's ``self.eidx``/``self.enorm``/``self.esgn``,
    stamo.py 401), and ``d["gl"]`` is always the fetch's own edges, which is
    what the graph loss scores (stamo.py 405).
    """

    def __init__(self, params0, idx, V, H, L, hd, cfg, seed=1,
                 dt=np.float64, draws=None):
        self.dt = dt
        self.h = 1e-6 if dt is np.float64 else 1e-2
        self.p = {k: np.array(v, dt) for k, v in params0.items()}
        self.sq = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.idx, self.V = [np.asarray(a, np.int64) for a in idx], V
        self.H, self.L, self.hd = H, L, hd
        self.cfg = dict(cfg)
        self.lr = float(cfg["lr"])
        self.rng = np.random.RandomState(seed)
        self.draws = draws
        self.steps = 0
        self.full = None
        self.full_seen = None
        self.du_names = ("dW0", "db0", "dW1", "db1", "dW2", "db2")

    def set_graph(self, eidx, enorm, esgn):
        self.full = (np.asarray(eidx).copy(), np.asarray(enorm).copy(),
                     np.asarray(esgn).copy())
        self.full_seen = self.full

    def clear_graph(self):
        self.full = None

    def snapshot(self):
        # upstream's DiskSaver saves {"net": ..., "trainer": ...}, and
        # STAMOTrainer.state_dict() holds both optimisers' state dicts
        # (stamo.py 733-743), so the checkpoint carries the RMSprop moments
        # along with the weights
        return {"params": {k: v.copy() for k, v in self.p.items()},
                "sq": {k: v.copy() for k, v in self.sq.items()}}

    def restore(self, snap):
        self.p = {k: v.copy() for k, v in snap["params"].items()}
        self.sq = {k: v.copy() for k, v in snap["sq"].items()}

    def _case(self, batch, anneal):
        K, B = len(batch["x"]), int(batch["pmsk"].shape[0])
        d = {"K": K, "batch": B, "V": self.V, "H": self.H, "L": self.L,
             "hd": self.hd, "pmsk": np.asarray(batch["pmsk"], np.float64)}
        d["F"] = [a.shape[1] for a in batch["x"]]
        d["M"] = [a.shape[0] for a in batch["xrep"]]
        d["x"] = [np.asarray(a, np.float64)[:B] for a in batch["x"]]
        d["rep"] = [np.asarray(a, np.float64) for a in batch["xrep"]]
        d["mask"] = [np.asarray(a, np.float64) > 0 for a in batch["adj"]]
        d["idx"] = self.idx
        dt = self.dt
        if self.draws is not None:
            dr = self.draws(step=self.steps, M=d["M"], n=K * B,
                            adj=[np.asarray(a) for a in batch["adj"]],
                            anneal=anneal)
            self.steps += 1
            d["eps"] = [np.asarray(a, dt) for a in dr["eps"]]
            d["dm"] = [np.asarray(a, dt) for a in dr["dm"]]
            d["geps"] = np.asarray(dr["geps"], dt)
            d["dum"] = [np.asarray(a, dt) for a in dr["dum"]]
            d["noise"] = (None if dr["noise"] is None
                          else np.asarray(dr["noise"], dt))
            d["sp"] = [(np.asarray(s, np.int64), np.asarray(t_, np.int64),
                        np.asarray(y, np.float64))
                       for s, t_, y in dr["sp"]]
        else:
            d["eps"] = [self.rng.randn(m, self.L) for m in d["M"]]
            d["dm"] = [(self.rng.rand(m, self.H) < 0.8) / 0.8 for m in d["M"]]
            d["geps"] = self.rng.randn(self.V, self.L)
            d["dum"] = [(self.rng.rand(2 * B, self.hd) < 0.8) / 0.8
                        for _ in range(2)]
            d["noise"] = self.rng.randn(2 * B, self.L) if anneal else None
            d["sp"] = [_spatial_pairs(a, self.rng) for a in batch["adj"]]
        d["duy"] = np.concatenate([np.full(B, k) for k in range(K)])
        eidx = np.asarray(batch["eidx"])
        ewt = np.asarray(batch["ewt"], np.float64)
        esgn = np.asarray(batch["esgn"], np.float64)
        if self.full is None:
            d["g"] = (eidx[0], eidx[1], S.normalize_edges(eidx, ewt), esgn,
                      (ewt != 0).astype(np.float64))
        else:
            feidx, fnorm, fsgn = self.full
            d["g"] = (np.asarray(feidx)[0], np.asarray(feidx)[1],
                      np.asarray(fnorm, np.float64),
                      np.asarray(fsgn, np.float64), None)
        d["gl"] = (eidx[0], eidx[1], ewt, esgn)
        d["_anneal"] = anneal
        return d

    def train_step(self, batch, gbatch, epoch, anneal):
        batch = _format_data(list(batch) + list(gbatch), len(self.idx))
        d, dt, h = self._case(batch, anneal), self.dt, self.h
        p, sq, cfg = self.p, self.sq, self.cfg
        terms, _T, c = fwd(p, d, cfg, dt)
        ucat = np.concatenate([c["enc"][k]["loc"][:d["batch"]]
                               for k in range(d["K"])], 0)
        if anneal and d["noise"] is not None:
            ucat = ucat + dt(anneal * 1.5) * d["noise"]
        du_fwd(ucat, p, d, dt)
        gdu = num_grad(
            lambda q: dt(cfg["lam_align"]) * du_fwd(ucat, q, d, dt)[0],
            p, self.du_names, dt, h)
        for name in self.du_names:
            p[name], sq[name] = rms_step(p[name], gdu[name], sq[name],
                                         dt(self.lr), dt(cfg["alpha"]),
                                         dt(cfg["eps"]))
        du_after = {k: p[k].copy() for k in self.du_names}

        def gen(q):
            tt, _, cc = fwd(q, d, cfg, dt)
            u = np.concatenate([cc["enc"][k]["loc"][:d["batch"]]
                                for k in range(d["K"])], 0)
            if anneal and d["noise"] is not None:
                u = u + dt(anneal * 1.5) * d["noise"]
            return (tt["vae_loss"]
                    - dt(cfg["lam_align"]) * du_fwd(u, du_after, d, dt)[0])

        names = [k for k in p if k not in self.du_names]
        grads = num_grad(gen, p, names, dt, h)
        for name in names:
            p[name], sq[name] = rms_step(p[name], grads[name], sq[name],
                                         dt(self.lr), dt(cfg["alpha"]),
                                         dt(cfg["eps"]))
        return {"vae_loss": float(terms["vae_loss"])}


def _init_params(dims, rng):
    H, L, hd, R, F, V, K = dims
    p = {}
    for k in range(K):
        for nm, shp, sc in (("W0", (R[k], H), .5), ("a10", (H,), .5),
                            ("a20", (H,), .5), ("Wl", (H, L), .5),
                            ("a1l", (L,), .5), ("a2l", (L,), .5),
                            ("Ws", (H, L), .5), ("a1s", (L,), .5),
                            ("a2s", (L,), .5), ("scale", (F[k],), .5),
                            ("bias", (F[k],), .5), ("lth", (F[k],), .7),
                            ("bng", (H,), .1), ("bnb", (H,), .1)):
            v = rng.randn(*shp) * sc
            p[f"k{k}_{nm}"] = v + (1.0 if nm == "bng" else 0.0)
    for nm, shp, sc in (("vrepr", (V, L), .5), ("gWl", (L, L), .5),
                        ("gbl", (L,), .3), ("gWs", (L, L), .5),
                        ("gbs", (L,), .3), ("dW0", (L, hd), .5),
                        ("db0", (hd,), .2), ("dW1", (hd, hd), .3),
                        ("db1", (hd,), .2), ("dW2", (hd, K), .3),
                        ("db2", (K,), .2)):
        p[nm] = rng.randn(*shp) * sc
    return p


def _run(trainer, data, graph, epochs, seed):
    """``fit`` over the datasets, recording the parameters after each step."""
    trail = []
    step = trainer.train_step

    def train_step(batch, gbatch, epoch, anneal):
        out = step(batch, gbatch, epoch, anneal)
        trail.append({k: v.copy() for k, v in trainer.p.items()})
        return out

    trainer.train_step = train_step
    hist = S.fit(trainer, data, graph, data_batch_size=2, graph_batch_size=4,
                 align_burnin=2, max_epochs=epochs, random_seed=seed)
    return hist, trail


def _run_ref(trainer, data, graph, epochs, seed):
    trail = []
    step = trainer.train_step

    def train_step(batch, gbatch, epoch, anneal):
        out = step(batch, gbatch, epoch, anneal)
        trail.append({k: v.copy() for k, v in trainer.p.items()})
        return out

    trainer.train_step = train_step
    recs = ref_epochs(data, graph, epochs, seed)
    trainer.set_graph(np.asarray(graph.eidx), S.normalize_edges(
        np.asarray(graph.eidx), np.asarray(graph.ewt)), np.asarray(graph.esgn))
    for rec in recs:
        anneal = ref_anneal(rec["epoch"], 2)
        for dbatch, gbatch in rec["batches"]:
            trainer.train_step([_as_np(x) for x in dbatch],
                               [_as_np(x) for x in gbatch],
                               rec["epoch"], anneal)
    return {"epochs": recs, "trail": trail, "full": trainer.full}


def trajectory_section(rows, up, case, g, vertices):
    import pandas as pd

    H, L, hd = 3, 2, 3
    genes = [n for n in vertices if not n.startswith("chr")]
    peaks = [n for n in vertices if n.startswith("chr")]
    case = collate_case(features=[genes[:4], peaks[:3]])
    K = len(case["xuids"])
    V = len(vertices)
    F = [a.shape[1] for a in case["x"]]
    R = [a.shape[1] for a in case["xrep"]]
    idx = [np.asarray([vertices.index(n) for n in case["features"][k]],
                      np.int64) for k in range(K)]
    cfg = {"lam_data": 1.0, "lam_kl": 1.0, "lam_graph": 0.02,
           "lam_align": 0.05, "lam_cos": 0.02, "lam_gate": 0.001,
           "lr": 2e-3, "alpha": 0.99, "eps": 1e-8, "mw": [1.0, 1.0]}
    params0 = _init_params((H, L, hd, R, F, V, K), np.random.RandomState(13))
    epochs = 2

    ug = _upstream_graph(up)
    u_gd = up.data.GraphDataset(ug, pd.Index(sorted(ug.nodes)), neg_samples=1,
                                weighted_sampling=True, deemphasize_loops=True,
                                getitem_size=4)
    eidx, ewt, esgn = S.edge_triplets(g, vertices)

    def datasets():
        return (_port_ann(case),
                S.GraphDataset(eidx, ewt, esgn, neg_samples=1, getitem_size=4))

    want = _run_ref(RefTrainer(params0, idx, V, H, L, hd, cfg, seed=17),
                    _upstream_ann(up, case), u_gd, epochs, seed=9)
    want32 = _run_ref(
        RefTrainer(params0, idx, V, H, L, hd, cfg, seed=17, dt=np.float32),
        _upstream_ann(up, case), u_gd, epochs, seed=9)
    data, graph = datasets()
    tr = RefTrainer(params0, idx, V, H, L, hd, cfg, seed=17)
    hist, trail = _run(tr, data, graph, epochs, seed=9)

    rows.exact("trajectory.steps",
               len(hist.epochs) == len(want["epochs"]) and
               len(trail) == len(want["trail"]))
    rows.exact("trajectory.stopped_cleanly", hist.stop == "max_epochs")
    for step, (got, ref, ref32) in enumerate(
            zip(trail, want["trail"], want32["trail"])):
        for name in ref:
            rows.num(f"trajectory.s{step}.{name}", got[name], ref[name],
                     ref32[name])
    rows.exact("trajectory.full_graph",
               tr.full_seen is not None and want["full"] is not None
               and np.array_equal(tr.full_seen[1], want["full"][1]))
    rows.exact("trajectory.graph_cleared", tr.full is None)


def port_step_section(rows, up, case, g, vertices):
    """The port's own ``Trainer`` + ``Step`` driven by the port's ``fit``.

    The section above drives the *loop* with a numpy stand-in on both sides, so
    nothing there shows that ``Step`` survives more than one call.  Here the
    port's trainer builds the port's step, and the four things a loop must get
    right are separate:

    * the graph split.  ``fit`` hands the *whole* guidance graph to
      ``set_graph`` and every ``GraphDataset`` fetch to ``train_step``; the
      encoder reads the first (stamo.py 401) and the graph loss the second
      (stamo.py 405).  The rows below check that the fetched edge set is
      strictly smaller than the whole graph, that every drawn positive is a
      real edge, every negative is absent, and -- the point of the split --
      that the trajectory matches a reference that reads the same two sets;
    * the optimizer state.  Two steps from the same weights and draws differ
      only in the RMSprop second moment; one run carries it, one zeroes it
      between the steps, and the second step's parameters must differ;
    * the draws.  ``Trainer`` keys them by the step index; the same step re-run
      from a fresh trainer must reproduce the first run's parameters, which is
      how the reference below gets identical inputs without sampling torch's
      RNG;
    * the step is the port's.  ``got`` is ``S.Trainer`` + ``S.Step`` on the
      device; ``ref64``/``ref32`` are ``check_stamo``'s float64/float32
      transcription, whose forward reads the same split, so the bar is the
      float32 floor exactly as in the trajectory above.

    The reference is driven from the batches the port's ``fit`` actually
    produced, in order: the data and graph items come from the port's
    ``AnnDataset``/``GraphDataset``, not from a hand-built batch.
    """
    H, L, hd = 3, 2, 3
    genes = [n for n in vertices if not n.startswith("chr")]
    peaks = [n for n in vertices if n.startswith("chr")]
    case = collate_case(features=[genes[:4], peaks[:3]])
    K = len(case["xuids"])
    eidx, ewt, esgn = S.edge_triplets(g, vertices)
    idx = [np.asarray([vertices.index(n) for n in case["features"][k]],
                      np.int64) for k in range(K)]
    # the step's V comes from the guidance graph's largest edge index; the
    # feature map must not point past it (an isolated vertex has no row)
    V = int(eidx.max()) + 1
    if max(int(a.max()) for a in idx) >= V:
        raise AssertionError(
            f"a feature maps to vertex {max(int(a.max()) for a in idx)} but "
            f"the guidance graph's last edge vertex is {V - 1}")
    rows.exact("portstep.vertex_coverage", V == len(vertices))
    F = [a.shape[1] for a in case["x"]]
    R = [a.shape[1] for a in case["xrep"]]
    cfg = {"lam_data": 1.0, "lam_kl": 1.0, "lam_graph": 0.02,
           "lam_align": 0.05, "lam_cos": 0.02, "lam_gate": 0.001,
           "lr": 2e-3, "alpha": 0.99, "eps": 1e-8, "mw": [1.0, 1.0]}
    params0 = {k: np.asarray(v, np.float32) for k, v in
               _init_params((H, L, hd, R, F, V, K),
                            np.random.RandomState(13)).items()}
    seed, epochs = 17, 2
    enorm = S.normalize_edges(eidx, ewt)

    def draws(**kw):
        """The same keyed stream ``Trainer`` draws from, rebuilt here."""
        return S.step_noise(seed, kw["step"], M=kw["M"], H=H, L=L, hd=hd,
                            V=V, n=kw["n"], dropout=0.2, anneal=kw["anneal"],
                            adj=kw["adj"])

    def trainer(draws_fn=None):
        return S.Trainer(
            idx, seed=seed, H=H, L=L, hd=hd, dropout=0.2,
            lam_data=cfg["lam_data"], lam_kl=cfg["lam_kl"],
            lam_graph=cfg["lam_graph"], lam_align=cfg["lam_align"],
            lam_cos=cfg["lam_cos"], lam_gate_rec=cfg["lam_gate"],
            modality_weight=cfg["mw"], lr=cfg["lr"], rms_alpha=cfg["alpha"],
            rms_eps=cfg["eps"],
            params={k: v.copy() for k, v in params0.items()}, draws=draws_fn)

    tr = trainer()                      # its own keyed draws (the default)
    runs = []
    step = tr.train_step

    def record(batch, gbatch, epoch, anneal):
        out = step(batch, gbatch, epoch, anneal)
        runs.append({"inputs": (batch, gbatch, epoch, anneal),
                     "params": {k: v.copy() for k, v in tr.params.items()},
                     "optimizer": {k: v.copy()
                                   for k, v in tr.optimizer.items()}})
        return out

    tr.train_step = record
    graph = S.GraphDataset(eidx, ewt, esgn, neg_samples=1, getitem_size=4)
    hist = S.fit(tr, _port_ann(case), graph, data_batch_size=2,
                 graph_batch_size=4, align_burnin=2, max_epochs=epochs,
                 random_seed=9)

    rows.exact("portstep.epochs", len(hist.epochs) == epochs)
    rows.exact("portstep.steps", len(runs) >= 4 and
               len(runs) == sum(e["steps"] for e in hist.epochs))
    rows.exact("portstep.stopped_cleanly", hist.stop == "max_epochs")
    rows.exact("portstep.full_graph",
               tr.full_seen is not None
               and np.array_equal(tr.full_seen[1], enorm))
    rows.exact("portstep.graph_cleared", tr.full is None and tr._guidance_cache is None)
    # The dispatch pool pins the buffers each bind group was built from, and
    # this trainer builds a fresh Step -- both modalities' dense (M, F)
    # representations included -- per step. Without Device.forget the pool
    # holds one set per step and the tutorial-scale run dies of device memory
    # after a handful of them; here the last step's forget leaves it empty.
    rows.exact("portstep.pool_bounded", len(tr.dev._slot) <= 4)
    print(f"  the port's fit: {len(hist.epochs)} epochs, {len(runs)} steps, "
          f"{hist.epochs[0]['steps']} per epoch, dispatch pool "
          f"{len(tr.dev._slot)} entries")

    # ---- the loss edges really are the fetch's, not the whole graph
    whole = {(int(i), int(j), int(s)) for (i, j), s in zip(eidx.T, esgn)}
    for i, rec in enumerate(runs):
        ge, gw, gs = (np.asarray(a) for a in rec["inputs"][1])
        pos = gw > 0
        rows.exact(f"portstep.s{i}.loss_edges_minibatch",
                   gw.size < eidx.shape[1]
                   and all((int(a), int(b), int(s)) in whole for (a, b), s in
                           zip(ge.T[pos].tolist(), gs[pos].tolist())))
        rows.exact(f"portstep.s{i}.loss_negatives_absent",
                   all((int(a), int(b), int(s)) not in whole for (a, b), s in
                       zip(ge.T[~pos].tolist(), gs[~pos].tolist())))
    counts = [int(np.asarray(r["inputs"][1][1]).size) for r in runs]
    print(f"  graph fetch {counts[0]} edges per step against the whole "
          f"graph's {eidx.shape[1]}")

    # ---- the optimizer's second moment carries
    def two_steps(carry, *, rebuild=False):
        t = trainer(draws)
        t.set_graph(eidx, enorm, esgn)
        out = []
        first = None
        for rec in runs[:2]:
            if rebuild and first is not None:
                t.set_graph(eidx, enorm, esgn)
                rows.exact("portstep.graph_invalidated", t._guidance_cache is None)
            t.train_step(*rec["inputs"])
            if first is None:
                first = t._guidance_cache
            elif carry:
                rows.exact("portstep.graph_rebuilt" if rebuild else "portstep.graph_reused",
                           first is not None and (t._guidance_cache is first) != rebuild)
            out.append({k: v.copy() for k, v in t.params.items()})
            if not carry:
                t.optimizer = {k: np.zeros_like(v)
                               for k, v in t.optimizer.items()}
        return out

    carried, reset = two_steps(True), two_steps(False)
    rebuilt = two_steps(True, rebuild=True)
    rows.exact("portstep.graph_cache_bitwise",
               all(np.array_equal(carried[1][k], rebuilt[1][k]) for k in carried[1]))
    gap = max(float(np.abs(carried[1][k] - reset[1][k]).max())
              for k in carried[1])
    rows.exact("portstep.opt_state_carried", gap > 0.0)
    # the trainer's own keyed draws and the rebuilt ones are the same, on both
    # of the two replayed steps -- the reference's step counter is its own
    same = all(np.array_equal(carried[i][k], runs[i]["params"][k])
               for i in (0, 1) for k in carried[i])
    rows.exact("portstep.keyed_draws_match", same)
    print(f"  second step: carrying the RMSprop moments moves the weights by "
          f"{gap:.2e} against zeroing them")

    # ---- the trajectory against the float64 transcription, same split
    def drive(dt, full=True):
        ref = RefTrainer(params0, idx, V, H, L, hd, cfg, seed=seed, dt=dt,
                         draws=draws)
        if full:                       # the encoder's whole graph
            ref.set_graph(eidx, enorm, esgn)
        trail = []
        for rec in runs:
            batch, gbatch, epoch, anneal = rec["inputs"]
            ref.train_step(list(batch), list(gbatch), epoch, anneal)
            trail.append({k: v.copy() for k, v in ref.p.items()})
        return trail

    ref64, ref32 = drive(np.float64), drive(np.float32)
    for step, (rec, want, want32) in enumerate(zip(runs, ref64, ref32)):
        for name in want:
            rows.num(f"portstep.s{step}.{name}", rec["params"][name],
                     want[name], want32[name])

    # Witness: a reference that feeds the fetch's edges to *both* halves --
    # the single-set behaviour ``Step`` had before ``loss_edges`` -- must land
    # outside the bar, or the trajectory above could not see the split.
    wrong = drive(np.float64, full=False)
    sens = 0.0
    for name in ref64[0]:
        w = np.asarray(ref64[0][name], np.float64)
        a = np.asarray(ref32[0][name], np.float64)
        g = np.asarray(wrong[0][name], np.float64)
        scale = max(float(np.abs(w).max()), 1e-30)
        floor = float(np.abs(a - w).max()) / scale
        bar = max(BAR_MIN, BAR_FACTOR * floor)
        sens = max(sens, (float(np.abs(g - w).max()) / scale) / bar)
    rows.exact("portstep.split_is_visible", sens > 1.0)
    print(f"  one edge set for both halves would miss the bar by {sens:.1f}x "
          f"on step 0")


_UPSTREAM = None
_GUIDE_CACHE = {}


def _upstream_graph(up):
    if "g" not in _GUIDE_CACHE:
        _GUIDE_CACHE["g"] = _upstream_guidance(up, *guidance_case())[0]
    return _GUIDE_CACHE["g"]


def main():
    global _UPSTREAM
    _UPSTREAM = _upstream()
    print(f"upstream: {_UPSTREAM.src} -- its own guidance graph and datasets, "
          f"with stand-ins only for pybedtools' interval stream and the "
          f"tensor calls its datasets make (the one-hop expansion is "
          f"_expand_neighbors, data.py 495)")
    rna, peaks = guidance_case()

    rows = Rows("the guidance graph, against upstream's own "
                "rna_anchored_guidance_graph")
    guidance_section(rows, _UPSTREAM, rna, peaks)
    w1 = rows.report()

    rows = Rows("the collate, against upstream's own AnnDataset and "
                "GraphDataset")
    case, g, vertices, _u_gd = collate_section(rows, _UPSTREAM, rna, peaks)
    w2 = rows.report()

    rows = Rows("the schedule and the epoch loop")
    schedule_section(rows)
    plugins_section(rows, case, g, vertices)
    order_section(rows, _UPSTREAM, case, g, vertices)
    w3 = rows.report()

    rows = Rows("one full epoch's parameter trajectory")
    trajectory_section(rows, _UPSTREAM, case, g, vertices)
    w4 = rows.report()

    rows = Rows("the port's Trainer and Step through the port's fit")
    port_step_section(rows, _UPSTREAM, case, g, vertices)
    w5 = rows.report()

    worst = max(w1, w2, w3, w4, w5)
    print(f"\nworst deviation is {worst:.2f}x its bar")
    return worst


if __name__ == "__main__":
    w = main()
    print(f"\nWORST OVERALL {w:.2f}x its bar  {'PASS' if w <= 1.0 else 'FAIL'}")
    raise SystemExit(0 if w <= 1.0 else 1)
