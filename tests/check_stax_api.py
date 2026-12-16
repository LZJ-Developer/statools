"""The public contract of ``statools.stax``: schema, errors, both input forms.

The model is held to its float64 reference by ``tests/check_stax.py`` and its
cross-step buffers by ``tests/check_stax_steps.py``. This check answers the
different question a caller asks: can this be used? The emitted schema is the
signature, each refusal is a ``ToolError`` with a code and a repair, the same
call works on a duck-typed object and on a dict, both partitions are written,
and the record says which quantities are model-inferred and carries no verdict.

The fixture is a 12 x 10 lattice at the Visium-like pitch (100 coordinate
units), so the tutorial's radius 150 lands inside the graph's [2, 30] degree
window without a retry. Every budget is at the floor of its schema range, so
the check is a contract check, not an ARI run: the L2 number belongs to
``docs/acceptance.md`` and twelve real sections.

    python -m tests.check_stax_api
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
from statools.stax import StaxResult, stax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

RANGES = {"n_domains": (2, 20), "radius": (1, 1000), "n_epochs": (10, 5000),
          "n_hvg": (500, 10000), "smooth_radius": (1, 500)}
TYPES = {"spatial_key": "str", "n_domains": "int", "radius": "int",
         "n_epochs": "int", "n_hvg": "int", "hvg_flavor": "str", "seed": "int",
         "cluster": "str", "cluster_name": "str | None",
         "smooth_radius": "int", "truth_key": "str | None"}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"], "cluster": ["mclust_eee"]}
# The defaults are the L2 driver's protocol: 150 is the tutorial's rad_cutoff,
# 300/0 are the tutorial's own model call, 5,000 is its n_top_features, 7 is
# its domain count for eight of the twelve sections, 50 is mclust_R's smoothing.
DEFAULTS = {"spatial_key": "spatial", "n_domains": 7, "radius": 150,
            "n_epochs": 300, "n_hvg": 5000, "hvg_flavor": "seurat_v3",
            "seed": 0, "cluster": "mclust_eee", "smooth_radius": 50}


class Verdict:
    def __init__(self):
        self.n = self.failed = self.skipped = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}"
              f"{'' if ok else '  ' + str(detail)}")

    def skip(self, name):
        self.skipped += 1
        print(f"  .... {name}")


def fixture(seed=0):
    """120 spots on a 100-unit lattice, 600 genes, three label bands."""
    rng = np.random.RandomState(seed)
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    x = rng.poisson(2.0, size=(coords.shape[0], 600)).astype(np.float32)
    codes = np.repeat(np.arange(3), 40)
    truth = np.repeat(np.array(["a", "b", "c"]), 40)
    x[:, :60] += codes[:, None] * 3.0
    return {"x": x, "coords": coords, "truth": truth}, codes


def _no_verdict(obj):
    if isinstance(obj, dict):
        assert "verdict" not in obj, obj
        for value in obj.values():
            _no_verdict(value)
    elif isinstance(obj, list):
        for value in obj:
            _no_verdict(value)


def check_schema(V):
    spec = describe(stax)
    sig = inspect.signature(stax)
    hints = typing.get_type_hints(stax, include_extras=True)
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
            V.claim(f"  {name}: type is {TYPES[name]}",
                    p["type"] == TYPES[name], p["type"])
        if name in RANGES:
            ge, le = RANGES[name]
            V.claim(f"  {name}: range is {ge}..{le}",
                    p.get("ge") == ge and p.get("le") == le, p)
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}",
                    p.get("enum") == ENUMS[name], p)
        if name in DEFAULTS:
            V.claim(f"  {name}: default is the measured protocol's "
                    f"{DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stax.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stax) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring states what is measured and what is not claimed",
            "Measured facts" in doc and "does not claim" in doc)
    registered = schema("stax")
    V.claim("the function is registered under its own name",
            registered["id"] == "stax"
            and registered["module"] == "statools.stax")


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


def _run(data, codes, **over):
    params = {"n_domains": 3, "n_epochs": 10, "n_hvg": 500,
              "hvg_flavor": "seurat", "seed": 7,
              "cluster": lambda z, k: codes, "cluster_name": "test_truth"}
    params.update(over)
    return stax(data, **params)


def check_end_to_end(V):
    data, codes = fixture()
    t0 = time.perf_counter()
    res = _run(data, codes)
    secs = time.perf_counter() - t0
    print(f"  e2e: 120 spots, 600 genes, 10 epochs in {secs:.2f} s")
    V.claim("returns a StaxResult dataclass", isinstance(res, StaxResult),
            type(res))
    V.claim("latent is (120, 16) float32 and finite",
            res.latent.shape == (120, 16)
            and res.latent.dtype == np.float32
            and np.isfinite(res.latent).all(), (res.latent.shape,
                                                res.latent.dtype))
    V.claim("impute is (120, 500), finite and clipped at 0",
            res.impute.shape == (120, 500)
            and res.impute.dtype == np.float32
            and np.isfinite(res.impute).all()
            and float(res.impute.min()) >= 0.0, res.impute.shape)
    V.claim("the raw partition is one int id per spot from the callable",
            res.domain.shape == (120,) and res.domain.dtype == np.int64
            and sorted(set(res.domain.tolist())) == [0, 1, 2],
            sorted(set(res.domain.tolist())))
    V.claim("the smoothed partition is one int id per spot",
            res.domain_smoothed.shape == (120,)
            and res.domain_smoothed.dtype == np.int64
            and set(res.domain_smoothed.tolist()) <= {0, 1, 2},
            sorted(set(res.domain_smoothed.tolist())))
    V.claim("gene_index names 500 of the input's 600 columns",
            res.gene_index.shape == (500,)
            and np.unique(res.gene_index).size == 500
            and int(res.gene_index.min()) >= 0
            and int(res.gene_index.max()) < 600, res.gene_index[:5])

    prov = res.provenance
    rec = prov["record"]
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stax"
            and prov.get("version") == statools.__version__,
            (prov.get("tool"), prov.get("version")))
    V.claim("provenance records the resolved parameters",
            prov["params"]["seed"] == 7
            and prov["params"]["n_hvg"] == 500
            and prov["params"]["radius"] == 150
            and prov["params"]["n_epochs"] == 10
            and prov["params"]["n_domains"] == 3
            and prov["params"]["hvg_flavor"] == "seurat"
            and prov["params"]["cluster"] == "test_truth"
            and prov["params"]["smooth_radius"] == 50, prov.get("params"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats: edges > 0 and median degree inside [2, 30]",
            graph.get("edges", 0) > 0
            and 2 <= graph.get("median_degree", 0) <= 30, graph)
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))

    V.claim("the record's params carry value + rule + evidence",
            all("value" in p and "rule" in p for p in rec["params"].values())
            and rec["params"]["radius"]["evidence"] == {
                "edges": graph["edges"],
                "median_degree": graph["median_degree"]}
            and rec["params"]["n_hvg"]["evidence"] == {"selected": 500}
            and rec["params"]["n_epochs"]["evidence"]["epochs"] == 10,
            rec["params"].get("n_hvg"))
    V.claim("the record distinguishes the default radius from caller budgets",
            "rad_cutoff=150" in rec["params"]["radius"]["rule"]
            and rec["params"]["smooth_radius"]["rule"].startswith(
                "Python 50-neighbour")
            and rec["params"]["n_epochs"]["rule"] == "caller"
            and rec["params"]["n_domains"]["rule"] == "caller"
            and rec["params"]["seed"]["rule"] == "caller")
    V.claim("the record keeps the smoothing's measured effect",
            rec["params"]["smooth_radius"]["evidence"] == {
                "labels_changed": res.summary["labels_changed_by_smoothing"]},
            rec["params"]["smooth_radius"])
    V.claim("the record marks every model output as model-inferred",
            set(rec["model_inferred"]) == {
                "latent", "impute", "domain", "domain_smoothed"},
            rec["model_inferred"])
    V.claim("the record has a determinism class and a status, not a verdict",
            rec["determinism"]["class"] == "seed_sensitive"
            and rec["status"] == "completed"
            and "verdict" not in rec)
    try:
        _no_verdict(rec)
    except AssertionError:
        V.claim("no nested field is named verdict", False, rec)
    else:
        V.claim("no nested field is named verdict", True)
    V.claim("inputs and outputs carry digests",
            {"x", "coords", "truth"} <= set(rec["inputs"])
            and {"latent", "impute", "domain", "domain_smoothed"}
            <= set(rec["outputs"])
            and all("sha256" in d for d in rec["outputs"].values()))

    summary = res.summary
    V.claim("summary labels the model-inferred quantities",
            all("model-inferred" in summary["evidence"][k]
                for k in ("latent", "impute", "domain", "domain_smoothed")),
            summary["evidence"])
    V.claim("summary counts every spot into both partitions",
            sum(summary["domains"].values()) == 120
            and sum(summary["domains_smoothed"].values()) == 120,
            (summary["domains"], summary["domains_smoothed"]))
    V.claim("summary reports both ARIs against the supplied truth",
            summary["ari"]["truth"] == "supplied"
            and summary["ari"]["raw"] == 1.0
            and isinstance(summary["ari"]["smoothed"], float)
            and summary["ari"]["smoothed"] <= 1.0, summary["ari"])
    V.claim("summary reports the imputation and the training trace",
            summary["impute"]["clipped_at_zero"] is True
            and summary["impute"]["shape"] == [120, 500]
            and summary["training"]["epochs"] == 10
            and summary["training"]["latent_shape"] == [120, 16],
            summary["training"])


def check_graph_repair(V):
    data, codes = fixture()
    try:
        _run(data, codes, radius=10)
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph",
                exc.code == "empty_graph", exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a measured radius",
                isinstance(retry, int) and retry > 10, exc.retry_with)
        if not isinstance(retry, int):
            return
        try:
            again = _run(data, codes, radius=retry)
        except ToolError as second:
            V.claim("re-running with retry_with['radius'] does not raise "
                    "empty_graph", second.code != "empty_graph", second.code)
        else:
            V.claim("re-running with retry_with['radius'] does not raise "
                    "empty_graph", again.latent.shape == (120, 16))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a measured radius", False)


def check_scalar_refusals(V):
    data, codes = fixture()
    for name, over, retry in (
            ("radius", {"radius": 0}, {"radius": 150}),
            ("smooth_radius", {"smooth_radius": 0}, {"smooth_radius": 50})):
        try:
            _run(data, codes, **over)
        except ToolError as exc:
            V.claim(f"a non-positive {name} is refused with its tutorial value",
                    exc.code == "implausible_radius"
                    and exc.retry_with == retry, (exc.code, exc.retry_with))
        else:
            V.claim(f"a non-positive {name} is refused with its tutorial value",
                    False, "no error")

    for name, over, retry in (
            ("n_epochs", {"n_epochs": 0}, {"n_epochs": 300}),
            ("n_domains", {"n_domains": 1}, {"n_domains": 7})):
        try:
            _run(data, codes, **over)
        except ToolError as exc:
            V.claim(f"a {name} below its floor is refused before training",
                    exc.code == "invalid_experiment"
                    and exc.retry_with == retry, (exc.code, exc.retry_with))
        else:
            V.claim(f"a {name} below its floor is refused before training",
                    False, "no error")


def check_input_refusals(V):
    data, codes = fixture()

    try:
        _run({"x": data["x"]}, codes)
    except ToolError as exc:
        V.claim("a dict without coordinates raises missing_spatial",
                exc.code == "missing_spatial" and "coords" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a dict without coordinates raises missing_spatial", False)

    try:
        _run({"x": data["x"][:60], "coords": data["coords"][:60]}, codes)
    except ToolError as exc:
        V.claim("fewer than 100 spots raises too_few_spots",
                exc.code == "too_few_spots", exc.code)
    else:
        V.claim("fewer than 100 spots raises too_few_spots", False)

    three = np.column_stack([data["coords"], np.zeros(120)])
    try:
        _run({"x": data["x"], "coords": three}, codes)
    except ToolError as exc:
        V.claim("a 3-D coordinate frame is refused, not silently truncated",
                exc.code == "invalid_data_type"
                and "2-D" in (exc.message + exc.fix), (exc.code, exc.fix))
    else:
        V.claim("a 3-D coordinate frame is refused, not silently truncated",
                False)

    negative = data["x"].copy()
    negative[0, 0] = -1.0
    try:
        _run({"x": negative, "coords": data["coords"]}, codes)
    except ToolError as exc:
        V.claim("negative counts raise invalid_data_type",
                exc.code == "invalid_data_type" and "negative" in exc.message,
                (exc.code, exc.message))
    else:
        V.claim("negative counts raise invalid_data_type", False)

    try:
        _run({"x": data["x"][:, :1], "coords": data["coords"]}, codes)
    except ToolError as exc:
        V.claim("one gene raises too_few_hvgs", exc.code == "too_few_hvgs",
                exc.code)
    else:
        V.claim("one gene raises too_few_hvgs", False)

    try:
        _run(data, codes, truth_key="nope")
    except ToolError as exc:
        V.claim("a truth_key the dict does not carry raises missing_labels_key",
                exc.code == "missing_labels_key", exc.code)
    else:
        V.claim("a truth_key the dict does not carry raises missing_labels_key",
                False)


def check_in_place(V):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, x, coords):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.n_vars = int(x.shape[1])
            self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])

    data, codes = fixture()
    adata = Fake(data["x"], data["coords"])
    x_before = adata.X.copy()
    out = _run(adata, codes)
    V.claim("the object form writes into the object and returns it", out is adata)
    V.claim("obs carries both the raw and the smoothed partition",
            adata.obs["STAX_domain"].shape == (120,)
            and adata.obs["STAX_domain_smoothed"].shape == (120,))
    V.claim("obsm carries the 16-d latent",
            adata.obsm["STAX"].shape == (120, 16))
    layer = adata.layers["STAX_impute"]
    # 500 of 600 genes are selected, so the uncovered columns are NaN and the
    # layer keeps the input's width instead of silently misaligning genes.
    V.claim("layers keep the input width and mark the uncovered genes NaN",
            layer.shape == (120, 600)
            and int(np.isnan(layer).all(axis=0).sum()) == 100
            and float(np.nanmin(layer)) >= 0.0,
            (layer.shape, int(np.isnan(layer).all(axis=0).sum())))
    V.claim("the object's X is not overwritten",
            np.array_equal(adata.X, x_before))
    V.claim("uns carries the summary and the provenance",
            adata.uns["STAX_summary"]["device"]
            == adata.uns["statools"]["device"]
            and adata.uns["statools"]["tool"] == "stax"
            and adata.uns["statools"]["params"]["n_epochs"] == 10)


def main():
    print("statools.stax: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("empty_graph repair")
    check_graph_repair(V)
    print("scalar refusals")
    check_scalar_refusals(V)
    print("input refusals")
    check_input_refusals(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
