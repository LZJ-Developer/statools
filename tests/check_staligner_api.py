"""The public contract of ``statools.staligner``: schema, errors, both input forms.

The shape follows ``check_stagate_api.py``: the emitted schema is the signature
(a drifted schema is worse than none), a failure is a ``ToolError`` an agent can
act on, and the same call works on a duck-typed object and on a dict of arrays.

What is not diffed here: the epoch kernel (``check_epoch``), the triplet kernel
(``check_staligner``) and the MNN construction (``check_mnn``). This check
answers "can a caller use it": the joint latent and partition have the right
shapes and are finite, provenance and the run record say what ran, the
per-section counts add up, and the documented repair paths (``empty_graph``'s
retry radius, ``too_few_spots``' ``k_mnn``) are real.

    python -m tests.check_staligner_api
"""
import inspect
import os
import sys
import time
import typing

import numpy as np

import statools
from statools import describe
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.staligner import StalignerResult, staligner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The L2 driver's parameter window; the emitted schema must carry exactly this.
RANGES = {"n_domains": (2, 20), "radius": (1, 1000),
          "n_epochs": (10, 5000), "pretrain_epochs": (0, 5000),
          "n_hvg": (500, 20000), "k_mnn": (1, 200),
          "rebuild_every": (1, 1000), "margin": (0.0, 10.0)}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"], "cluster": ["mclust_eee"]}
TYPES = {"spatial_key": "str", "slice_key": "str", "n_domains": "int",
         "radius": "int | None", "n_epochs": "int", "pretrain_epochs": "int",
         "n_hvg": "int", "hvg_flavor": "str", "k_mnn": "int",
         "rebuild_every": "int", "margin": "float", "seed": "int",
         "cluster": "str", "cluster_name": "str | None"}
# The tutorial's and the L2 driver's protocol, value for value.
DEFAULTS = {"n_domains": 7, "radius": 150, "n_epochs": 1000,
            "pretrain_epochs": 500, "n_hvg": 5000, "hvg_flavor": "seurat_v3",
            "k_mnn": 50, "rebuild_every": 100, "margin": 1.0, "seed": 42,
            "slice_key": "slice"}
DEFAULTS_NONE = ()


class Verdict:
    def __init__(self):
        self.n = self.failed = self.skipped = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}{'' if ok else '  ' + str(detail)}")

    def skip(self, name):
        """A claim that could not run. Counted, printed, never passed."""
        self.skipped += 1
        print(f"  .... {name}")


def _grid(side=12, rows=10, spacing=10.0, offset=(0.0, 0.0)):
    pts = np.array([[spacing * (i % side), spacing * (i // side)]
                    for i in range(side * rows)], np.float64)
    return pts + np.asarray(offset, np.float64)


def fixture(seed=0, n_genes=300):
    """Two 120-spot lattices, 10 px apart, with one section effect."""
    rng = np.random.RandomState(seed)
    coords = np.vstack([_grid(), _grid(offset=(0.0, 300.0))])
    slices = np.array(["A"] * 120 + ["B"] * 120)
    x = rng.poisson(2.0, size=(240, n_genes)).astype(np.float32)
    x[:, :30] += np.repeat([0.0, 1.0], 120)[:, None] * 3.0
    return {"x": x, "coords": coords, "slices": slices}, slices


def _small(**over):
    """The cheap end-to-end call: every range satisfied, the device tiny."""
    kwargs = {"n_domains": 7, "n_epochs": 12, "pretrain_epochs": 2,
              "n_hvg": 500, "hvg_flavor": "seurat", "radius": 20,
              "k_mnn": 50, "rebuild_every": 5,
              "cluster": lambda z, k: np.arange(len(z)) % int(k),
              "cluster_name": "test_mod"}
    kwargs.update(over)
    return kwargs


def check_schema(V):
    spec = describe(staligner)
    sig = inspect.signature(staligner)
    hints = typing.get_type_hints(staligner, include_extras=True)
    emitted = spec["params"]

    V.claim("schema emits every parameter, in signature order",
            [p["name"] for p in emitted] == list(sig.parameters),
            [p["name"] for p in emitted])
    for p, (name, sp) in zip(emitted, sig.parameters.items()):
        V.claim(f"  {name}: default and required flag match the signature",
                p["default"] == (None if sp.default is inspect.Parameter.empty
                                 else sp.default)
                and p["required"] == (sp.default is inspect.Parameter.empty),
                p)
        base, *rest = typing.get_args(hints[name])
        meta = next((r for r in rest if isinstance(r, Param)), None)
        V.claim(f"  {name}: Annotated[..., Param] and a note",
                meta is not None and bool(meta.description)
                and p["type"] == _type_name(base), p)
        if name in TYPES:
            V.claim(f"  {name}: type is {TYPES[name]}", p["type"] == TYPES[name],
                    p["type"])
        if name in RANGES:
            ge, le = RANGES[name]
            V.claim(f"  {name}: range is {ge}..{le}",
                    p.get("ge") == ge and p.get("le") == le, p)
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}", p.get("enum") == ENUMS[name],
                    p)
        if name in DEFAULTS_NONE:
            V.claim(f"  {name}: default is None", p["default"] is None,
                    p.get("default"))
        if name in DEFAULTS:
            V.claim(f"  {name}: default is {DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (staligner.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(staligner) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    module_doc = sys.modules["statools.staligner"].__doc__ or ""
    V.claim("the module docstring states the measured ARI and its engine",
            "0.6080" in module_doc and "0.3241" in module_doc)
    registered = schema("staligner")
    V.claim("the function is registered under its own name",
            registered["id"] == "staligner"
            and registered["module"] == "statools.staligner")


def check_errors(V):
    try:
        ToolError("definitely_not_a_code", "x")
    except ValueError:
        V.claim("an unknown failure code raises ValueError", True)
    else:
        V.claim("an unknown failure code raises ValueError", False)
    err = ToolError("empty_graph", "x", retry_with={"radius": 7})
    V.claim("a known code carries its retry_with",
            err.code == "empty_graph" and err.retry_with == {"radius": 7}
            and err.as_dict()["retry_with"] == {"radius": 7})


def _walk_verdict(node, path="$"):
    """Every key on the path to a forbidden field, or an empty list."""
    bad = []
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k).lower() in ("verdict", "passed"):
                bad.append(f"{path}.{k}")
            bad += _walk_verdict(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            bad += _walk_verdict(v, f"{path}[{i}]")
    return bad


def check_end_to_end(V):
    data, slices = fixture()
    t0 = time.perf_counter()
    res = staligner(data, **_small())
    secs = time.perf_counter() - t0
    print(f"  e2e: 240 spots in 2 sections, 300 genes, 12 epochs in {secs:.2f} s")
    V.claim("returns a StalignerResult", isinstance(res, StalignerResult))
    V.claim("embedding is (240, 30), float32 and finite",
            res.embedding.shape == (240, 30) and np.isfinite(res.embedding).all()
            and res.embedding.dtype == np.float32, res.embedding.shape)
    V.claim("labels are one 0-based id per spot from the supplied callable",
            res.labels.shape == (240,)
            and sorted(set(res.labels.tolist())) == list(range(7)),
            sorted(set(res.labels.tolist())))
    V.claim("slices echo the input's section label per row",
            res.slices.shape == (240,) and res.slices.tolist() == slices.tolist())
    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "staligner"
            and prov.get("version") == statools.__version__, prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov.get("seed") == 42 and prov["params"]["seed"] == 42
            and prov["params"]["hvg_flavor"] == "seurat"
            and prov["params"]["cluster"] == "test_mod"
            and prov["params"]["k_mnn"] == 50
            and prov["params"]["n_domains"] == 7
            and 1 <= prov["params"]["radius"] <= 1000, prov.get("params"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats exist per section: edges > 0, median in [2, 30]",
            set(graph) == {"A", "B"} and all(
                g.get("edges", 0) > 0 and 2 <= g.get("median_degree", 0) <= 30
                for g in graph.values()), graph)
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))

    summary = res.summary
    V.claim("summary counts every spot into the requested domains",
            sum(summary["domains"].values()) == 240
            and len(summary["domains"]) == 7, summary["domains"])
    V.claim("slices_by_domain adds up to each section's spot count",
            set(summary["slices_by_domain"]) == set(summary["domains"])
            and all(
                sum(row[s] for row in summary["slices_by_domain"].values())
                == summary["slices"][s] for s in ("A", "B")),
            summary["slices_by_domain"])
    V.claim("training reports the two phases and the triplet rebuilds",
            summary["training"]["epochs"] == 12
            and summary["training"]["pretrain_epochs"] == 2
            and summary["training"]["triplet_epochs"] == 10
            and len(summary["training"]["triplets"]) >= 2
            and summary["training"]["reconstruction_loss"]["first"] is not None,
            summary["training"])
    evidence = summary.get("evidence", {})
    V.claim("summary evidence labels every model output model-inferred",
            "model-inferred" in evidence.get("embedding", "")
            and "model-inferred" in evidence.get("domains", "")
            and "model-dependent" in evidence.get("mnn_triplets", ""), evidence)

    rec = prov.get("record", {})
    V.claim("the run record names the tool and is a completed run",
            rec.get("tool") == "staligner" and rec.get("status") == "completed",
            (rec.get("tool"), rec.get("status")))
    V.claim("the record carries no verdict field anywhere",
            _walk_verdict(rec) == [], _walk_verdict(rec))
    V.claim("model_inferred lists the embedding and the labels",
            rec.get("model_inferred") == ["embedding", "labels"],
            rec.get("model_inferred"))
    V.claim("every record parameter has a value and a prose rule",
            all(isinstance(v, dict) and "value" in v and "rule" in v
                for v in rec["params"].values()), rec["params"])
    params = rec["params"]
    V.claim("the radius's rule marks the caller's value as the caller's",
            params["radius"]["value"] == 20 and params["radius"]["rule"] == "caller",
            params["radius"])
    V.claim("the radius carries this run's measured median degree",
            params["radius"]["evidence"]["median_degree"]["A"] > 0,
            params["radius"]["evidence"])
    V.claim("the count's rule names the tutorial, so an ARI is comparable",
            "tutorial's count" in params["n_domains"]["rule"], params["n_domains"])
    V.claim("n_hvg carries the per-section request and the shared count",
            params["n_hvg"]["evidence"]["per_section"] == {"A": 300, "B": 300}
            and params["n_hvg"]["evidence"]["shared"] <= 300,
            params["n_hvg"]["evidence"])
    V.claim("the epoch budget's rule marks a caller budget as the caller's",
            params["n_epochs"]["rule"] == "caller"
            and params["pretrain_epochs"]["rule"] == "caller",
            (params["n_epochs"]["rule"], params["pretrain_epochs"]["rule"]))
    V.claim("the MNN neighbour default is the tutorial's knn_neigh=50",
            "knn_neigh=50" in params["k_mnn"]["rule"], params["k_mnn"]["rule"])
    V.claim("the seed's rule says it was the default, unchanged",
            params["seed"] == {"value": 42,
                               "rule": "tool default (unchanged)"}, params["seed"])
    V.claim("the record digests both inputs and both outputs",
            set(rec["inputs"]) == {"x", "coords", "slices"}
            and set(rec["outputs"]) == {"embedding", "labels"}, rec)


def check_empty_graph(V):
    data, _slices = fixture()
    try:
        staligner(data, **_small(radius=1))
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph", exc.code == "empty_graph",
                exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a larger measured radius",
                isinstance(retry, int) and retry > 1, exc.retry_with)
        if not isinstance(retry, int):
            return
        try:
            again = staligner(data, **_small(radius=retry))
        except ToolError as second:
            V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                    second.code != "empty_graph", second.code)
        else:
            V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                    again.embedding.shape == (240, 30))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a larger measured radius", False)


def _refused(V, name, data, code, **kwargs):
    try:
        staligner(data, **kwargs)
    except ToolError as exc:
        V.claim(name, exc.code == code, (exc.code, exc.message))
        return exc
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim(name, False, f"{type(exc).__name__}: {exc}")
    else:
        V.claim(name, False, "no error")
    return None


def check_refusals(V):
    data, slices = fixture()
    _refused(V, "a missing section column is a labels failure",
             {"x": data["x"], "coords": data["coords"]},
             "missing_labels_key", **_small())
    _refused(V, "one section is refused before training",
             {"x": data["x"], "coords": data["coords"],
              "slices": ["A"] * 240}, "invalid_experiment", **_small())
    exc = _refused(V, "k_mnn above the smallest section is refused",
                   {"x": data["x"], "coords": data["coords"], "slices": slices},
                   "too_few_spots", **_small(k_mnn=121))
    if exc is not None:
        V.claim("its retry names the smallest section's spot count",
                exc.retry_with == {"k_mnn": 120}, exc.retry_with)
    _refused(V, "a pretrain that swallows the triplet phase is refused",
             data, "invalid_experiment", **_small(n_epochs=10, pretrain_epochs=10))
    bad = data["x"].copy()
    bad[0, 0] = np.nan
    _refused(V, "non-finite counts are an invalid data type",
             {"x": bad, "coords": data["coords"], "slices": slices},
             "invalid_data_type", **_small())
    _refused(V, "3-D coordinates are refused, not silently truncated",
             {"x": data["x"], "coords": np.dstack([data["coords"]] * 2),
              "slices": slices}, "invalid_data_type", **_small())

    # Disjoint per-section HVG lists: host-only, before the graph or device.
    rng = np.random.RandomState(1)
    n, g = 60, 1200
    x = rng.poisson(1.0, size=(2 * n, g)).astype(np.float32)
    x[:n, :600] *= 40.0
    x[n:, 600:] *= 40.0
    coords = np.vstack([_grid(6, 10), _grid(6, 10, offset=(0.0, 200.0))])
    _refused(V, "sections whose HVG lists do not intersect are refused",
             {"x": x, "coords": coords,
              "slices": np.array(["A"] * n + ["B"] * n)},
             "too_few_shared_genes", **_small(n_hvg=500))


def check_in_place(V):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, x, coords, slices):
            self.X = x
            self.obs = {"slice": np.asarray(slices)}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.n_vars = int(x.shape[1])
            self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])
            self.obs_names = np.array([f"s{i}" for i in range(x.shape[0])])

    data, slices = fixture()
    adata = Fake(data["x"], data["coords"], slices)
    before_x = adata.X.copy()
    before_slices = adata.obs["slice"].copy()
    out = staligner(adata, **_small(n_domains=3))
    V.claim("the object form writes into the object and returns it",
            out is adata)
    V.claim("obs['domain'] and obsm['STAligner'] are written",
            adata.obs["domain"].shape == (240,)
            and adata.obsm["STAligner"].shape == (240, 30))
    V.claim("the object form does not rewrite X",
            np.array_equal(adata.X, before_x))
    V.claim("the section column it read is left as it was",
            np.array_equal(adata.obs["slice"], before_slices))
    V.claim("uns carries the summary and the provenance",
            adata.uns["STAligner_summary"]["n_spots"] == 240
            and adata.uns["statools"]["tool"] == "staligner"
            and adata.uns["statools"]["params"]["cluster"] == "test_mod")


def main():
    print("statools.staligner: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("empty_graph repair")
    check_empty_graph(V)
    print("refusals")
    check_refusals(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
