"""The public contract of ``statools.stagate``: schema, errors, both input forms.

The other twelve tools copy this file's shape, so what is checked here is the
contract rather than a number: the emitted schema is the signature (a drifted
schema is worse than none), a failure is a ``ToolError`` an agent can act on,
and the same call works on a duck-typed object and on a dict of arrays.

The model itself is not diffed here -- ``check_epoch`` holds the kernel against
its float64 reference. This check answers "can a caller use it": the three
outputs have the right shapes and are finite, provenance says what ran, and the
two documented repair paths (``empty_graph``'s retry radius, a missing
clustering engine) actually work.

    python -m tests.check_stagate_api
"""
import inspect
import os
import sys
import time
import typing

import numpy as np

import statools
from statools import describe, stagate
from statools._clustering import mclust_labels as _mclust_labels
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stagate import Result

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The card's parameter window; the emitted schema must carry exactly this.
RANGES = {"n_domains": (2, 20), "radius": (1, 1000),
          "n_epochs": (10, 5000), "n_hvg": (500, 10000)}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"], "cluster": ["mclust_eee"]}
TYPES = {"spatial_key": "str", "n_domains": "int | None", "n_epochs": "int",
         "n_hvg": "int", "hvg_flavor": "str", "seed": "int",
         "cluster": "str", "cluster_name": "str | None"}
# n_domains defaults to the tutorial's own count -- a convention every ARI
# benchmark fixes, and the record says so in those words. radius has no default
# because it is derived from the slice.
DEFAULTS_NONE = ("radius",)
DEFAULTS = {"n_domains": 7}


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


def fixture(seed=0):
    """Three well-separated Gaussian blobs, 200 spots each, 300 genes."""
    rng = np.random.RandomState(seed)
    centres = np.array([[0.0, 0.0], [2000.0, 0.0], [1000.0, 1700.0]])
    truth = np.repeat(np.arange(3), 200)
    coords = centres[truth] + rng.normal(scale=150.0, size=(600, 2))
    x = rng.poisson(2.0, size=(600, 300)).astype(np.float32)
    x[:, :60] += truth[:, None] * 3.0
    return {"x": x, "coords": coords}, truth


def check_schema(V):
    spec = describe(stagate)
    sig = inspect.signature(stagate)
    hints = typing.get_type_hints(stagate, include_extras=True)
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
            V.claim(f"  {name}: type is {TYPES[name]}", p["type"] == TYPES[name], p["type"])
        if name in RANGES:
            ge, le = RANGES[name]
            V.claim(f"  {name}: range is {ge}..{le}",
                    p.get("ge") == ge and p.get("le") == le, p)
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}", p.get("enum") == ENUMS[name], p)
        if name in DEFAULTS_NONE:
            V.claim(f"  {name}: default is None, so the tool never picks it",
                    p["default"] is None, p.get("default"))
        if name in DEFAULTS:
            V.claim(f"  {name}: default is the tutorial's {DEFAULTS[name]}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"]) and spec["summary"] == (stagate.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stagate) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    registered = schema("stagate")
    V.claim("the function is registered under its own name",
            registered["id"] == "stagate" and registered["module"] == "statools.stagate")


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


def check_end_to_end(V):
    data, truth = fixture()
    t0 = time.perf_counter()
    res = stagate(data, n_domains=3, n_epochs=30, cluster=lambda z, k: truth,
                  cluster_name="test_truth")
    secs = time.perf_counter() - t0
    print(f"  e2e: 600 spots, 300 genes, 30 epochs in {secs:.2f} s")
    V.claim("returns a Result dataclass", isinstance(res, Result))
    V.claim("embedding is (600, 30) and finite",
            res.embedding.shape == (600, 30) and np.isfinite(res.embedding).all()
            and res.embedding.dtype == np.float32, res.embedding.shape)
    V.claim("denoised is (600, 300), finite and clipped at 0",
            res.denoised.shape == (600, 300) and np.isfinite(res.denoised).all()
            and float(res.denoised.min()) >= 0.0, res.denoised.shape)
    V.claim("labels are one 0-based id per spot from the supplied callable",
            res.labels.shape == (600,) and sorted(set(res.labels.tolist())) == [0, 1, 2],
            sorted(set(res.labels.tolist())))
    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stagate"
            and prov.get("version") == statools.__version__, prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov.get("seed") == 42 and prov["params"]["seed"] == 42
            and prov["params"]["hvg_flavor"] == "seurat"
            and prov["params"]["cluster"] == "test_truth"
            and 1 <= prov["params"]["radius"] <= 1000
            and prov["params"]["n_hvg"] <= 300, prov.get("params"))
    V.claim("the run record carries the clustering engine by name",
            prov["record"]["params"]["cluster"]
            == {"value": "test_truth", "rule": "caller-supplied callable"},
            prov.get("record", {}).get("params", {}).get("cluster"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats: edges > 0, median degree inside [2, 30]",
            graph.get("edges", 0) > 0 and 2 <= graph.get("median_degree", 0) <= 30, graph)
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0, prov.get("runtime_s"))
    V.claim("summary counts every spot into the requested domains",
            sum(res.summary["domains"].values()) == 600
            and len(res.summary["domains"]) == 3, res.summary["domains"])


def check_empty_graph(V):
    data, _truth = fixture()

    try:
        stagate(data, radius=1, n_domains=3, n_epochs=10)
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph", exc.code == "empty_graph",
                exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a larger measured radius",
                isinstance(retry, int) and retry > 1, exc.retry_with)
        if not isinstance(retry, int):
            return
        try:
            again = stagate(data, radius=retry, n_domains=3, n_epochs=10)
        except ToolError as second:
            V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                    second.code != "empty_graph", second.code)
        else:
            V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                    again.embedding.shape == (600, 30))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a larger measured radius", False)


def check_clustering_engine(V):
    import importlib.util

    present = importlib.util.find_spec("mclust_py") is not None
    if present:
        rng = np.random.RandomState(0)
        z = np.concatenate([rng.randn(50, 30) + v for v in (0, 10, 20)])
        labels, info = _mclust_labels(z.astype(np.float32), 3)
        V.claim("the real mclust engine partitions three separated blobs",
                labels.shape == (150,) and sorted(set(labels.tolist())) == [0, 1, 2]
                and info["method"] == "mclust_eee", info)
    else:
        V.skip("the real mclust engine partitions three separated blobs "
               "(mclust_py is absent: pip install statools[cluster]); the "
               "no-engine assertion below still covers the installed behaviour")

    data, truth = fixture()

    try:
        stagate(data, n_domains=3, n_epochs=10, cluster=lambda z, k: truth)
    except ToolError as exc:
        V.claim("an unnamed cluster callable is refused",
                exc.code == "invalid_clustering_method"
                and "cluster_name" in exc.fix, (exc.code, exc.fix))
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim("an unnamed cluster callable is refused", False,
                f"{type(exc).__name__}: {exc}")
    else:
        V.claim("an unnamed cluster callable is refused", False, "no error")

    try:
        stagate(data, n_domains=3, n_epochs=10, cluster="kmeans")
    except ToolError as exc:
        V.claim("an engine name that is not implemented is refused",
                exc.code == "invalid_clustering_method"
                and "mclust_eee" in exc.fix, (exc.code, exc.fix))
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim("an engine name that is not implemented is refused", False,
                f"{type(exc).__name__}: {exc}")
    else:
        V.claim("an engine name that is not implemented is refused", False,
                "no error")

    saved = sys.modules.get("mclust_py", _ABSENT)
    sys.modules["mclust_py"] = None  # makes `import mclust_py` raise ImportError
    try:
        stagate(data, n_domains=3, n_epochs=10)
    except ToolError as exc:
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine",
                exc.code == "unknown_clustering_engine"
                and "[cluster]" in exc.fix, (exc.code, exc.fix))
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine",
                False, f"{type(exc).__name__}: {exc}")
    else:
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine", False, "no error")
    finally:
        if saved is _ABSENT:
            del sys.modules["mclust_py"]
        else:
            sys.modules["mclust_py"] = saved


def check_in_place(V):
    class Fake:
        """Only the three attributes the contract names; no anndata import."""

        def __init__(self, x, coords):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}

    rng = np.random.RandomState(1)
    centres = np.array([[0.0, 0.0], [400.0, 0.0], [200.0, 350.0]])
    truth = np.repeat(np.arange(3), 60)
    coords = centres[truth] + rng.normal(scale=40.0, size=(180, 2))
    x = rng.poisson(2.0, size=(180, 600)).astype(np.float32)
    adata = Fake(x, coords)
    out = stagate(adata, n_domains=3, n_epochs=10, n_hvg=500,
                  cluster=lambda z, k: truth, cluster_name="test_truth")
    V.claim("the object form writes into the object and returns it", out is adata)
    V.claim("obs['domain'], obsm['STAGATE'] are written",
            adata.obs["domain"].shape == (180,)
            and adata.obsm["STAGATE"].shape == (180, 30))
    layer = adata.layers["STAGATE_ReX"]
    # 500 of 600 genes are selected, so the uncovered columns are NaN and the
    # layer keeps the input's width instead of silently misaligning genes.
    V.claim("layers['STAGATE_ReX'] keeps the input width and marks the rest NaN",
            layer.shape == (180, 600) and int(np.isnan(layer).all(axis=0).sum()) == 100,
            layer.shape)
    V.claim("uns['statools'] carries the provenance",
            adata.uns["statools"]["tool"] == "stagate"
            and adata.uns["statools"]["params"]["cluster"] == "test_truth")


class _Absent:
    pass


_ABSENT = _Absent()


def main():
    print("statools.stagate: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("empty_graph repair")
    check_empty_graph(V)
    print("clustering engine")
    check_clustering_engine(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
