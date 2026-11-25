"""The public contract of ``statools.stavag``: schema, errors, both input forms.

The statistic itself is held against upstream's own functions by
``tests/check_stavag.py``; what this file checks is what a caller can depend on:
the emitted schema is the signature, a failure is a ``ToolError`` with a repair,
the same call works on a duck-typed object and on a dict of arrays, and the run
record carries evidence rather than a verdict.

The end-to-end fixture is a 12 x 10 lattice of 120 spots with two planted gene
blocks, one predicting x and one y. LightGBM is given upstream's 1000-tree
booster, so one call is a few seconds; the refusals are all before the first
fit.

    python -m tests.check_stavag_api
"""
import doctest
import importlib
import inspect
import os
import sys
import time
import typing

import numpy as np

import statools
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stavag import StavagResult, stavag

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The card's window; the emitted schema must carry exactly this.
RANGES = {"n_hvg": (500, 10000), "threshold": (0.001, 0.5),
          "num_perm": (1, 1000), "n_module_genes": (2, 2000),
          "n_modules": (2, 100)}
TYPES = {"spatial_key": "str", "n_hvg": "int", "threshold": "float",
         "num_perm": "int", "sps": "bool", "temporal_key": "str | None",
         "modules": "bool", "n_module_genes": "int", "n_modules": "int",
         "seed": "int"}
# The L2 driver's protocol: the tutorial's parameters, never the row's numbers.
DEFAULTS = {"n_hvg": 2000, "threshold": 0.05, "num_perm": 1, "sps": False,
            "modules": True, "n_module_genes": 1000, "n_modules": 6, "seed": 0}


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
    """120 spots on a lattice, 300 genes: 10 predict x, 10 predict y."""
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    x[:, :10] += (coords[:, 0] / 100.0)[:, None] * 2.0
    x[:, 10:20] += (coords[:, 1] / 100.0)[:, None] * 2.0
    names = [f"g{i}" for i in range(300)]
    return {"x": x, "coords": coords, "genes": names}, names


class _FakeAnnData:
    """Only the attributes the duck-typed contract names; no anndata import."""

    def __init__(self, x, coords, names):
        self.X = x
        self.obs = {}
        self.obsm = {"spatial": coords}
        self.layers = {}
        self.uns = {}
        self.var_names = np.asarray(names, str)


def check_schema(V):
    spec = schema("stavag")
    sig = inspect.signature(stavag)
    hints = typing.get_type_hints(stavag, include_extras=True)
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
        if name in DEFAULTS:
            V.claim(f"  {name}: default is the driver's {DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stavag.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stavag) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("the docstring says what is not claimed, contiguously",
            "does not claim" in doc)
    V.claim("the function is registered under its own name",
            spec["id"] == "stavag" and spec["module"] == "statools.stavag")
    V.claim("there is no n_domains: this tool does not partition spots",
            "n_domains" not in sig.parameters)
    V.claim("the module emits no verdict field in its schema",
            "verdict" not in _walk_keys(spec))


def check_errors(V):
    try:
        ToolError("definitely_not_a_code", "x")
    except ValueError:
        V.claim("an unknown failure code raises ValueError", True)
    else:
        V.claim("an unknown failure code raises ValueError", False)
    err = ToolError("invalid_num_perm", "x", retry_with={"num_perm": 1})
    V.claim("a known code carries its retry_with",
            err.code == "invalid_num_perm" and err.retry_with == {"num_perm": 1}
            and err.as_dict()["retry_with"] == {"num_perm": 1})


def check_doctest(V):
    results = doctest.testmod(importlib.import_module("statools.stavag"), verbose=False)
    V.claim("the docstring example runs",
            results.attempted > 0 and results.failed == 0, results)


def check_end_to_end(V):
    data, names = fixture()
    res = stavag(data, n_hvg=500, seed=0)
    V.claim("returns a StavagResult", isinstance(res, StavagResult))
    V.claim("both spatial axes are reported", set(res.dvgs) == {"x", "y"},
            sorted(res.dvgs))
    for axis, table in res.dvgs.items():
        V.claim(f"{axis}: Feature/Importance are equal-length 1-D arrays",
                table.feature.ndim == 1
                and table.feature.size == table.importance.size,
                (table.feature.shape, table.importance.shape))
        V.claim(f"{axis}: gain is finite, non-negative and sorted descending",
                np.isfinite(table.importance).all()
                and float(table.importance.min()) >= 0.0
                and bool(np.all(np.diff(table.importance) <= 0)),
                table.importance[:3])
        V.claim(f"{axis}: the planted gene is reported",
                any(str(g) in names[:10] for g in table.feature)
                if axis == "x" else any(str(g) in names[10:20]
                                        for g in table.feature),
                list(table.feature[:3]))
    V.claim("the variance cap is clamped to the gene count",
            res.summary["n_hvg_used"] == 300, res.summary["n_hvg_used"])
    V.claim("summary counts match the tables",
            res.summary["n_dvgs"] == {"x": len(res.dvgs["x"]),
                                      "y": len(res.dvgs["y"])},
            res.summary["n_dvgs"])
    V.claim("the default branch runs the modules pass",
            res.modules is not None and res.module_labels is not None
            and res.module_sizes is not None, res.summary["modules"])
    if res.modules is not None:
        V.claim("module labels cover every module gene, one cut id each",
                res.module_labels.shape == (res.modules.gene.size,)
                and res.module_labels.min() >= 0
                and int(res.module_labels.max()) + 1 == len(res.module_sizes),
                (res.module_labels.shape, res.module_sizes))
        V.claim("module sizes sum to the genes that entered",
                sum(res.module_sizes) == res.modules.gene.size
                and len(res.module_sizes) <= 6,
                (res.module_sizes, res.modules.gene.size))
        V.claim("the linkage and correlation keep their shapes",
                res.modules.linkage.shape
                == (res.modules.gene.size - 1, 4)
                and res.modules.corr.shape
                == (res.modules.gene.size, res.modules.gene.size),
                (res.modules.linkage.shape, res.modules.corr.shape))
    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stavag"
            and prov.get("version") == statools.__version__,
            prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov.get("seed") == 0 and prov["params"]["seed"] == 0
            and prov["params"]["threshold"] == 0.05
            and prov["params"]["num_perm"] == 1
            and prov["params"]["modules"] is True
            and prov["params"]["n_modules"] == 6, prov.get("params"))
    V.claim("provenance names the host device and the upstream commit",
            "LightGBM" in prov.get("device", "")
            and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))
    check_record(V, res)


def check_record(V, res):
    rec = res.provenance["record"]
    V.claim("the record is a completed run state, not a verdict",
            rec["status"] == "completed"
            and "verdict" not in _walk_keys(rec)
            and "passed" not in _walk_keys(rec), rec["status"])
    p = rec["params"]
    V.claim("threshold carries its value, rule and this run's counts",
            p["threshold"]["value"] == 0.05
            and "threshold=0.05" in p["threshold"]["rule"]
            and p["threshold"]["evidence"]["n_dvgs"]
            == res.summary["n_dvgs"], p["threshold"])
    V.claim("n_hvg carries the selected count as evidence",
            p["n_hvg"]["value"] == 500
            and p["n_hvg"]["evidence"]["selected"] == 300
            and p["n_hvg"]["evidence"]["genes_in"] == 300, p["n_hvg"])
    V.claim("the module cut carries the sizes as evidence",
            p["n_modules"]["value"] == 6
            and p["n_modules"]["evidence"]["sizes"] == res.module_sizes,
            p["n_modules"])
    V.claim("the booster is recorded whole, with gain importance",
            p["model"]["value"]["importance_type"] == "gain"
            and p["model"]["value"]["n_estimators"] == 1000, p["model"])
    V.claim("inputs and outputs are digests",
            {"x", "coords"} <= set(rec["inputs"])
            and {"x_feature", "x_importance", "module_labels"}
            <= set(rec["outputs"]), sorted(rec["outputs"]))
    V.claim("every model output is listed as model-inferred",
            rec["model_inferred"] == ["dvgs", "modules"], rec["model_inferred"])
    V.claim("determinism is declared seed-sensitive",
            rec["determinism"]["class"] == "seed_sensitive"
            and "RandomState" in rec["determinism"]["note"],
            rec["determinism"]["class"])
    V.claim("summary['evidence'] labels each model output model-inferred",
            "model-inferred" in res.summary["evidence"]["dvg"]
            and "model-inferred" in res.summary["evidence"]["modules"],
            res.summary["evidence"])
    V.claim("summary says there is no published value to compare",
            "no published value" in res.summary["evidence"]["compared_to"],
            res.summary["evidence"]["compared_to"])


def check_modules_absent(V):
    data, _ = fixture()
    res = stavag(data, n_hvg=500, modules=False)
    V.claim("modules=False returns no modules rather than an empty one",
            res.modules is None and res.module_labels is None
            and res.module_sizes is None
            and res.summary["modules"] is None, res.summary["modules"])
    V.claim("modules=False still reports the DVG tables",
            set(res.dvgs) == {"x", "y"})
    V.claim("modules=False is labelled 'not run' in the evidence",
            res.summary["evidence"]["modules"] == "not run",
            res.summary["evidence"]["modules"])


def check_object_form(V):
    data, names = fixture()
    adata = _FakeAnnData(data["x"], data["coords"], names)
    before = adata.X.copy()
    out = stavag(adata, n_hvg=500)
    V.claim("the object form writes into the object and returns it",
            out is adata)
    V.claim("data.X is not modified", np.array_equal(adata.X, before))
    V.claim("uns['STAVAG_dvgs'] holds both axes with gene labels",
            set(adata.uns["STAVAG_dvgs"]) == {"x", "y"}
            and adata.uns["STAVAG_dvgs"]["x"]["Feature"].dtype.kind == "U"
            and set(adata.uns["STAVAG_dvgs"]["x"]["Feature"].tolist())
            <= set(names), list(adata.uns["STAVAG_dvgs"])[:1])
    V.claim("uns['STAVAG_modules'] carries the linkage, corr and cut",
            {"gene", "linkage", "corr", "labels", "sizes"}
            <= set(adata.uns["STAVAG_modules"]))
    V.claim("uns['STAVAG_summary'] and uns['statools'] are written",
            adata.uns["STAVAG_summary"]["n_hvg_used"] == 300
            and adata.uns["statools"]["tool"] == "stavag")
    V.claim("no temporal table is written when no temporal axis exists",
            "STAVAG_tvgs" not in adata.uns)


def check_temporal(V):
    """One successful TVG run: the wiring the refusals cannot prove."""
    data, names = fixture()
    adata = _FakeAnnData(data["x"], data["coords"], names)
    adata.obs = {"time": np.linspace(0.0, 1.0, 120)}
    out = stavag(adata, n_hvg=500, temporal_key="time")
    V.claim("a temporal axis is fitted and written in uns['STAVAG_tvgs']",
            out is adata and "STAVAG_tvgs" in adata.uns
            and "Feature" in adata.uns["STAVAG_tvgs"],
            sorted(adata.uns))
    summary = adata.uns["STAVAG_summary"]
    V.claim("summary counts the T table and names its key",
            summary["n_tvgs"] is not None
            and summary["n_tvgs"] == adata.uns["STAVAG_tvgs"]["Feature"].size
            and summary["temporal_key"] == "time", summary["n_tvgs"])
    V.claim("the record lists tvgs as model-inferred",
            "tvgs" in adata.uns["statools"]["record"]["model_inferred"]
            and adata.uns["statools"]["params"]["temporal_key"] == "time",
            adata.uns["statools"]["record"]["model_inferred"])


def check_refusals(V):
    data, _ = fixture()

    small, _ = fixture()
    small["x"] = small["x"][:99]
    small["coords"] = small["coords"][:99]
    _expect(V, "99 spots -> too_few_spots", small, "too_few_spots", n_hvg=500)

    one_col = {"x": data["x"], "coords": data["coords"][:, :1]}
    _expect(V, "one coordinate column -> missing_spatial", one_col,
            "missing_spatial", n_hvg=500)

    five = np.column_stack([data["coords"], data["coords"][:, 0],
                            data["coords"][:, 1], data["coords"][:, 0]])
    _expect(V, "five coordinate columns -> invalid_data_type",
            {"x": data["x"], "coords": five}, "invalid_data_type", n_hvg=500)

    bad = data["x"].copy()
    bad[0, 0] = np.nan
    _expect(V, "NaN counts -> invalid_data_type",
            {"x": bad, "coords": data["coords"]}, "invalid_data_type",
            n_hvg=500)

    _expect(V, "one gene -> too_few_hvgs",
            {"x": data["x"][:, :1], "coords": data["coords"]},
            "too_few_hvgs", n_hvg=500)

    for bad_perm, retry in ((0, 1), (2, 1), (99, 1), (1001, 1000)):
        code, exc = _expect(V, f"num_perm={bad_perm} -> invalid_num_perm",
                            data, "invalid_num_perm", n_hvg=500,
                            num_perm=bad_perm)
        if code:
            V.claim(f"num_perm={bad_perm}'s retry is admissible",
                    exc.retry_with.get("num_perm") == retry, exc.retry_with)

    code, exc = _expect(V, "threshold=2.0 -> invalid_data_type", data,
                        "invalid_data_type", n_hvg=500, threshold=2.0)
    if code:
        # threshold=0.05 is the default and the end-to-end call above proves it
        # runs, so the repair is checked by value, not by a second fit.
        V.claim("threshold's retry is the tutorial's 0.05",
                exc.retry_with == {"threshold": 0.05}, exc.retry_with)

    code, exc = _expect(V, "n_module_genes=1 -> no_module_genes", data,
                        "no_module_genes", n_hvg=500, n_module_genes=1)
    if code:
        V.claim("n_module_genes' retry is 2",
                exc.retry_with == {"n_module_genes": 2}, exc.retry_with)

    code, exc = _expect(V, "n_modules=1 -> no_module_genes", data,
                        "no_module_genes", n_hvg=500, n_modules=1)
    if code:
        V.claim("n_modules' retry is 2",
                exc.retry_with == {"n_modules": 2}, exc.retry_with)

    _expect(V, "a missing temporal key -> missing_temporal_key", data,
            "missing_temporal_key", n_hvg=500, temporal_key="time")

    constant = dict(data, obs={"time": np.ones(120)})
    _expect(V, "a constant temporal axis -> temporal_axis_constant", constant,
            "temporal_axis_constant", n_hvg=500, temporal_key="time")

    check_missing_lightgbm(V, data)


def check_missing_lightgbm(V, data):
    import builtins
    from unittest import mock

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "lightgbm":
            raise ModuleNotFoundError("No module named 'lightgbm'")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=blocked):
        try:
            stavag(data, n_hvg=500)
        except ToolError as exc:
            V.claim("missing lightgbm -> hvg_failed",
                    exc.code == "hvg_failed", exc.code)
            V.claim("the fix names pip install statools[lgbm]",
                    "statools[lgbm]" in exc.fix, exc.fix)
        else:
            V.claim("missing lightgbm -> hvg_failed", False, "no ToolError")
            V.claim("the fix names pip install statools[lgbm]", False)


def _expect(V, name, data, code, **kwargs):
    """Claim a refusal; return ``(matched, error)`` so retry_with can be checked."""
    try:
        stavag(data, **kwargs)
    except ToolError as exc:
        V.claim(name, exc.code == code, exc.code)
        return exc.code == code, exc
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim(name, False, f"{type(exc).__name__}: {exc}")
    else:
        V.claim(name, False, "no error")
    return False, None


def _walk_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _walk_keys(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk_keys(value)


def main():
    t0 = time.perf_counter()
    print("statools.stavag: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("doctest")
    check_doctest(V)
    print("end to end (dict form, modules on)")
    check_end_to_end(V)
    print("modules off")
    check_modules_absent(V)
    print("end to end (object form)")
    check_object_form(V)
    print("temporal axis")
    check_temporal(V)
    print("refusals")
    check_refusals(V)
    elapsed = time.perf_counter() - t0
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims in {elapsed:.1f} s"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
