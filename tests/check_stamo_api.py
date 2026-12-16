"""The public contract of ``statools.stamo``: schema, errors, both input forms.

The port's step and host side are held against upstream by ``check_stamo`` and
``check_stamo_loop``; this check answers the other question -- can a caller use
the entry point? The schema is the signature (a drifted schema is worse than
none), a refusal is a ``ToolError`` an agent can act on, and the same call works
on a mapping of plain dicts and on a mapping of AnnData-like objects.

What is asserted about the result: the shapes and dtypes of the latents and
labels, that every model output is labelled model-inferred in
``summary['evidence']``, that the record carries value + rule + evidence for
the parameters that matter and no verdict field, and that the documented repair
paths (``empty_graph``'s radius, ``n_features``'s floor, the missing spatial
key) actually work.

    python -m tests.check_stamo_api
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
from statools._schema import Param
from statools.errors import ToolError
from statools.stamo import StamoResult, stamo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The card's parameter window; the emitted schema must carry exactly this.
RANGES = {"n_domains": (2, 20), "n_epochs": (1, 5000),
          "align_burnin": (0, 5000), "latent_dim": (2, 512),
          "batch_size": (2, 8192)}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"], "cluster": ["mclust_eee"]}
TYPES = {"data": "dict", "guidance": "Any", "spatial_key": "str",
         "rep_key": "str | None", "coords": "Any", "n_domains": "int",
         "n_features": "Any", "hvg_flavor": "str", "radius": "Any",
         "n_epochs": "int", "align_burnin": "int", "latent_dim": "int",
         "batch_size": "int", "skip_unimodal_clustering": "bool",
         "seed": "int", "cluster": "str", "cluster_name": "str | None"}
DEFAULTS = {"spatial_key": "spatial", "rep_key": "X_feat", "n_domains": 7,
            "hvg_flavor": "seurat_v3", "n_epochs": 300, "align_burnin": 50,
            "latent_dim": 50, "batch_size": 128,
            "skip_unimodal_clustering": False, "seed": 666,
            "cluster": "mclust_eee"}
DEFAULTS_NONE = ("guidance", "coords", "n_features", "radius", "cluster_name")


class Verdict:
    def __init__(self):
        self.n = self.failed = self.skipped = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}"
              f"{'' if ok else '  ' + str(detail)}")

    def skip(self, name):
        """A claim that could not run. Counted, printed, never passed."""
        self.skipped += 1
        print(f"  .... {name}")


def fixture(seed=0, n=200, g=120):
    """Three spatial blobs on a 20 x 10 lattice, two modalities on the same spots."""
    rng = np.random.RandomState(seed)
    coords = np.array([[i * 1.0, j * 1.0] for i in range(n // 10) for j in range(10)],
                      np.float64)
    truth = np.repeat(np.arange(3), [n // 3, n // 3, n - 2 * (n // 3)])
    data = {}
    for name, shift in (("RNA", 0.0), ("CT", 0.4)):
        x = rng.poisson(1.5 + shift, size=(n, g)).astype(np.float32)
        x[:, :g // 3] += truth[:, None] * 2.0
        data[name] = {"x": x, "coords": coords,
                      "genes": [f"{name}:{i}" for i in range(g)]}
    return data, truth


def thirds(z, k):
    """One integer label per row in k contiguous blocks; valid for any length."""
    return (np.arange(z.shape[0]) * int(k)) // z.shape[0]


def check_schema(V):
    spec = describe(stamo)
    sig = inspect.signature(stamo)
    hints = typing.get_type_hints(stamo, include_extras=True)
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
        args = typing.get_args(hints[name])
        meta = next((r for r in args if isinstance(r, Param)), None)
        V.claim(f"  {name}: Annotated[..., Param] with a note",
                meta is not None and bool(meta.description), p)
        if name in TYPES:
            V.claim(f"  {name}: type is {TYPES[name]}",
                    p["type"] == TYPES[name], p["type"])
        if name in RANGES:
            ge, le = RANGES[name]
            V.claim(f"  {name}: range is {ge}..{le}",
                    p.get("ge") == ge and p.get("le") == le, p)
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}",
                    p.get("enum") == ENUMS[name], p)
        if name in DEFAULTS_NONE:
            V.claim(f"  {name}: default is None",
                    p["default"] is None, p.get("default"))
        if name in DEFAULTS:
            V.claim(f"  {name}: default is {DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"]) and spec["summary"]
            == (stamo.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stamo) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("the docstring says what it does not claim, on one line",
            "does not claim" in doc)
    registered = schema("stamo")
    V.claim("the function is registered under its own name",
            registered["id"] == "stamo"
            and registered["module"] == "statools.stamo")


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
    data, _truth = fixture()
    t0 = time.perf_counter()
    res = stamo(data, n_domains=3, n_epochs=2, batch_size=100,
                latent_dim=6, cluster=thirds, cluster_name="test_thirds")
    secs = time.perf_counter() - t0
    print(f"  e2e: 200 spots, 2 modalities x 120 features, 2 epochs in "
          f"{secs:.2f} s")
    V.claim("returns a StamoResult", isinstance(res, StamoResult))
    V.claim("each modality's latent is (200, 6), float32 and finite",
            all(v.shape == (200, 6) and v.dtype == np.float32
                and np.isfinite(v).all() for v in res.latent.values()),
            {k: v.shape for k, v in res.latent.items()})
    V.claim("the joint latent stacks the modalities in mapping order",
            res.joint_latent.shape == (400, 6)
            and np.array_equal(res.joint_latent[:200], res.latent["RNA"]),
            res.joint_latent.shape)
    V.claim("each modality gets its slice of the joint partition",
            all(lab.shape == (200,) and lab.dtype == np.int64
                and set(np.unique(lab)) <= {0, 1, 2}
                for lab in res.labels.values()),
            {k: np.unique(v).tolist() for k, v in res.labels.items()})
    V.claim("the independent per-modality partitions are present",
            res.own_labels is not None
            and all(lab.shape == (200,) for lab in res.own_labels.values()),
            None if res.own_labels is None
            else {k: v.shape for k, v in res.own_labels.items()})
    V.claim("domain counts partition every spot",
            all(sum(v.values()) == 200 for v in res.summary["domains"].values()),
            res.summary["domains"])
    V.claim("the between-modality ARI is reported as a pair, not a bar",
            res.summary["ari"]["pairs"].keys() == {"RNA|CT"}
            and "not an external truth" in res.summary["ari"]["note"],
            res.summary["ari"])
    evidence = res.summary["evidence"]
    V.claim("every model output is labelled model-inferred",
            all("model-inferred" in evidence[k]
                for k in ("latent", "joint_latent", "labels", "own_labels")),
            evidence)
    graph = res.summary["graph"]
    V.claim("each modality's radius graph is inside the [2, 30] degree window",
            all(2 <= s["median_degree"] <= 30 and s["edges"] > 0
                and s["radius"] > 0 for s in graph.values()), graph)
    V.claim("the rank-paired guidance graph is counted, and named as such",
            res.summary["guidance"]["source"] == "rank-paired"
            and res.summary["guidance"]["vertices"] == 240
            and res.summary["guidance"]["self_loops"] == 240,
            res.summary["guidance"])
    prov = res.provenance
    V.claim("provenance names the tool, version and seed",
            prov.get("tool") == "stamo"
            and prov.get("version") == statools.__version__
            and prov.get("seed") == 666, (prov.get("tool"), prov.get("seed")))
    V.claim("provenance records the resolved parameters",
            prov["params"]["n_domains"] == 3
            and prov["params"]["latent_dim"] == 6
            and prov["params"]["batch_size"] == 100
            and all(1 <= r for r in prov["params"]["radius"].values())
            and prov["params"]["cluster"] == "test_thirds", prov["params"])
    V.claim("provenance names the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    V.claim("runtime_s is measured and training recorded its own numbers",
            prov.get("runtime_s", 0) > 0
            and prov["training"]["epochs_run"] == 2
            and np.isfinite(prov["training"]["vae_loss_last"]),
            prov.get("runtime_s"))

    rec = prov["record"]
    V.claim("the record is a completed run with no verdict field",
            rec.get("status") == "completed" and "verdict" not in rec)
    V.claim("the run identifies the spatial negative sampler",
            rec["params"]["spatial_negatives"]["value"] == "undirected_non_edges_v1")
    V.claim("the record lists every model output",
            set(rec["model_inferred"]) == {"latent", "joint_latent", "labels",
                                           "own_labels"},
            rec["model_inferred"])
    V.claim("the record's n_domains is the caller's value with its rule",
            rec["params"]["n_domains"]["value"] == 3
            and rec["params"]["n_domains"]["rule"] == "caller",
            rec["params"]["n_domains"])
    V.claim("the record's model outputs carry this run's shapes as evidence",
            rec["params"]["n_domains"]["evidence"]["domains"]
            == {"joint": 3, "RNA": 2, "CT": 2}
            and rec["params"]["latent_dim"]["evidence"]["latent_shape"]
            == [200, 6]
            and rec["params"]["batch_size"]["evidence"]["steps"] == 4
            and rec["params"]["skip_unimodal_clustering"]["evidence"]
            ["own_partitions"] is True,
            {k: rec["params"][k].get("evidence") for k in
             ("n_domains", "latent_dim", "batch_size",
              "skip_unimodal_clustering")})
    V.claim("the record's epochs carry this run's loss span as evidence",
            rec["params"]["n_epochs"]["evidence"]["epochs_run"] == 2
            and np.isfinite(rec["params"]["n_epochs"]["evidence"]
                            ["vae_loss_first"]),
            rec["params"]["n_epochs"])
    V.claim("the record's radius carries the measured spacing",
            all("nn_p50" in v for v in
                rec["params"]["radius"]["evidence"].values()),
            rec["params"]["radius"])
    V.claim("the record's guidance says which graph was built",
            rec["params"]["guidance"]["value"]["source"] == "rank-paired"
            and rec["params"]["guidance"]["rule"].startswith("rank-paired"))
    V.claim("the record's model is the port's Step default",
            rec["params"]["model"]["value"]["hidden"] == 256
            and rec["params"]["model"]["value"]["lr"] == 2e-3,
            rec["params"]["model"])
    V.claim("the record's determinism is a class and a note, not a pass",
            rec["determinism"]["class"] == "seed_sensitive"
            and bool(rec["determinism"]["note"]))
    V.claim("the record's inputs and outputs are digests",
            all("sha256" in d for d in rec["inputs"].values())
            and all("sha256" in d for d in rec["outputs"].values()))

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                assert key != "verdict", key
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    try:
        walk(rec)
    except AssertionError as exc:
        V.claim("no 'verdict' key anywhere in the record", False, exc)
    else:
        V.claim("no 'verdict' key anywhere in the record", True)


def check_refusals(V):
    data, _truth = fixture(n=120, g=30)
    tiny = {"n_domains": 3, "n_epochs": 1, "batch_size": 60,
            "latent_dim": 4, "cluster": thirds,
            "cluster_name": "test_thirds"}

    def refused(name, code, fn, retry_key=None):
        try:
            fn()
        except ToolError as exc:
            ok = exc.code == code
            if retry_key is not None:
                ok = ok and retry_key in exc.retry_with
            V.claim(name, ok, (exc.code, exc.retry_with, exc.message))
            return exc
        except Exception as exc:  # noqa: BLE001 - anything else is the finding
            V.claim(name, False, f"{type(exc).__name__}: {exc}")
        else:
            V.claim(name, False, "no error")
        return None

    refused("a non-mapping is refused", "invalid_data_type",
            lambda: stamo([data]))
    refused("one modality is refused", "invalid_data_type",
            lambda: stamo({"RNA": data["RNA"]}, **tiny))
    small = {name: {"x": e["x"][:50], "coords": e["coords"][:50],
                    "genes": e["genes"]} for name, e in data.items()}
    refused("fewer than 100 spots is refused with too_few_spots",
            "too_few_spots", lambda: stamo(small, **tiny))
    no_coords = {name: {"x": e["x"], "genes": e["genes"]}
                 for name, e in data.items()}
    refused("a modality without coordinates is missing_spatial",
            "missing_spatial", lambda: stamo(no_coords, **tiny))
    bad = {name: {"x": e["x"].copy(), "coords": e["coords"],
                  "genes": e["genes"]} for name, e in data.items()}
    bad["RNA"]["x"][0, 0] = np.nan
    refused("non-finite counts are invalid_data_type", "invalid_data_type",
            lambda: stamo(bad, **tiny))
    refused("n_features below two is refused with the admissible value",
            "too_few_hvgs", lambda: stamo(data, n_features=1, **tiny),
            "n_features")
    dup = {name: {"x": e["x"], "coords": e["coords"],
                  "genes": list(data["RNA"]["genes"])}
           for name, e in data.items()}
    refused("a label in two modalities is refused before merging vertices",
            "invalid_data_type", lambda: stamo(dup, **tiny))
    refused("an unknown guidance label is refused", "invalid_data_type",
            lambda: stamo(data, guidance=[("nope", "RNA:0")], **tiny))
    refused("a guidance sign other than +/-1 is refused", "invalid_data_type",
            lambda: stamo(data, guidance=[("RNA:0", "CT:0", 1.0, 2)], **tiny))
    refused("an unnamed cluster callable is refused",
            "invalid_clustering_method",
            lambda: stamo(data, n_domains=3, n_epochs=1, batch_size=60,
                          latent_dim=4, cluster=thirds))
    engine_less = {k: v for k, v in tiny.items() if k != "cluster"}
    refused("an engine name that is not implemented is refused",
            "invalid_clustering_method",
            lambda: stamo(data, cluster="kmeans", **engine_less))

    # The empty graph's retry is measured on this slice and lands.
    exc = refused("a too-small radius is refused with empty_graph",
                  "empty_graph", lambda: stamo(data, radius=0.1, **tiny),
                  "radius")
    if exc is None:
        return
    retry = exc.retry_with.get("radius")
    V.claim("empty_graph's retry_with carries a larger measured radius",
            isinstance(retry, (int, float)) and retry > 0.1, exc.retry_with)
    try:
        again = stamo(data, radius=retry, n_domains=3, n_epochs=1,
                      batch_size=60, latent_dim=4, cluster=thirds,
                      cluster_name="test_thirds", skip_unimodal_clustering=True)
    except ToolError as second:
        V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                second.code != "empty_graph", second.code)
    else:
        V.claim("re-running with retry_with['radius'] does not raise empty_graph",
                2 <= again.summary["graph"]["RNA"]["median_degree"] <= 30,
                again.summary["graph"])

    class Fake:
        def __init__(self, x, obsm):
            self.X = x
            self.obs = {}
            self.obsm = obsm
            self.layers = {}
            self.uns = {}
            self.var_names = np.asarray([f"g{i}" for i in range(x.shape[1])])
            self.n_vars = x.shape[1]

    obj = Fake(data["RNA"]["x"], {"other": data["RNA"]["coords"]})
    ct = Fake(data["CT"]["x"], {"spatial": data["CT"]["coords"]})
    exc = refused("an object without the spatial key offers another key",
                  "missing_spatial",
                  lambda: stamo({"RNA": obj, "CT": ct}, **tiny))
    if exc is not None:
        V.claim("the missing key is named in retry_with",
                exc.retry_with == {"spatial_key": "other"}, exc.retry_with)
    refused("a mapping that mixes objects and dicts is refused",
            "invalid_data_type",
            lambda: stamo({"RNA": Fake(data["RNA"]["x"],
                                       {"spatial": data["RNA"]["coords"]}),
                           "CT": data["CT"]}, **tiny))


def check_missing_engine(V):
    # `sys.modules['mclust_py'] = None` makes the next import raise even when
    # the engine is installed, so this path is tested either way.
    data, _truth = fixture(n=100, g=8)
    saved = sys.modules.get("mclust_py", _ABSENT)
    sys.modules["mclust_py"] = None  # makes `import mclust_py` raise ImportError
    try:
        stamo(data, n_epochs=1, batch_size=100, latent_dim=2,
              skip_unimodal_clustering=True)
    except ToolError as exc:
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine",
                exc.code == "unknown_clustering_engine" and "[cluster]" in exc.fix,
                (exc.code, exc.fix))
    except Exception as exc:  # noqa: BLE001
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine", False,
                f"{type(exc).__name__}: {exc}")
    else:
        V.claim("the default engine without mclust_py raises "
                "unknown_clustering_engine", False, "no error")
    finally:
        if saved is _ABSENT:
            del sys.modules["mclust_py"]
        else:
            sys.modules["mclust_py"] = saved


class _Absent:
    pass


_ABSENT = _Absent()


def check_in_place(V):
    class Fake:
        """Only the four attributes the contract names; no anndata import."""

        def __init__(self, x, coords, prefix):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.var_names = np.asarray([f"{prefix}:{i}"
                                         for i in range(x.shape[1])])
            self.n_vars = x.shape[1]

    rng = np.random.RandomState(3)
    coords = np.array([[i, j] for i in range(15) for j in range(10)],
                      np.float64)
    data = {}
    for name in ("RNA", "CT"):
        x = rng.poisson(1.5, size=(150, 40)).astype(np.float32)
        data[name] = Fake(x, coords, name)
    before = {name: obj.X.copy() for name, obj in data.items()}
    out = stamo(data, n_domains=3, n_epochs=1, batch_size=75,
                latent_dim=4, cluster=thirds, cluster_name="test_thirds",
                skip_unimodal_clustering=True)
    V.claim("the object form writes into the objects and returns the mapping",
            out is data)
    V.claim("obsm['STAMO'] and obs['STAMO_domain'] are written",
            all(obj.obsm["STAMO"].shape == (150, 4)
                and obj.obs["STAMO_domain"].shape == (150,)
                for obj in data.values()))
    V.claim("the skipped per-modality partition is absent, not zero",
            all("STAMO_domain_own" not in obj.obs for obj in data.values()))
    V.claim("uns['STAMO_summary'] and uns['statools'] are written",
            all(obj.uns["statools"]["tool"] == "stamo"
                and obj.uns["STAMO_summary"]["guidance"]["source"]
                == "rank-paired" for obj in data.values()))
    V.claim("the input matrix is not modified",
            all(np.array_equal(data[name].X, before[name]) for name in data))


def main():
    print("statools.stamo: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("refusals and repairs")
    check_refusals(V)
    print("clustering engine")
    check_missing_engine(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
