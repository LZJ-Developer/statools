"""The public contract of ``statools.stage``: schema, errors, both input forms.

The kernel is held against its float64 reference by ``tests/check_stage.py``.
This check answers the different question a caller asks: can this be used? The
emitted schema is the signature, each refusal is a ``ToolError`` with a code
and a repair, the same call works on a duck-typed object and on a dict, and the
record says which quantities are model-inferred and carries no verdict.

The fixture is a 16 x 16 lattice at a 10-unit pitch (0..150) and 600 genes, so
the tutorial's ``coord_sf=77`` puts the grid at about 0..2 -- the scale the
tutorial's own array grid has -- and 500 of the 600 genes survive selection.

    python -m tests.check_stage_api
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
from statools.stage import StageResult, stage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

RANGES = {"coord_sf": (0.001, 1000000.0), "down_ratio": (0.1, 1.0),
          "n_epochs": (10, 5000), "batch_size": (16, 1024),
          "n_hvg": (500, 10000)}
TYPES = {"spatial_key": "str", "coord_sf": "float", "down_ratio": "float",
         "n_epochs": "int", "batch_size": "int", "n_hvg": "int",
         "hvg_flavor": "str", "seed": "int"}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"]}
# The defaults are the tutorial's / the L2 row's protocol: 77 and 0.5 and 512
# are the tutorial's; 200 is the row's 600-step protocol; 3000 and seurat are
# the driver's matrix; 1234 is the tutorial's seed.
DEFAULTS = {"spatial_key": "spatial", "coord_sf": 77.0, "down_ratio": 0.5,
            "n_epochs": 200, "batch_size": 512, "n_hvg": 3000,
            "hvg_flavor": "seurat", "seed": 1234}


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
    """256 spots on a 10-unit lattice, 600 genes, one enriched block."""
    rng = np.random.RandomState(seed)
    gx, gy = np.meshgrid(np.arange(16) * 10.0, np.arange(16) * 10.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    x = rng.poisson(2.0, size=(coords.shape[0], 600)).astype(np.float32)
    x[:, :60] += 3.0
    return {"x": x, "coords": coords}


def _no_verdict(obj):
    if isinstance(obj, dict):
        assert "verdict" not in obj, obj
        for value in obj.values():
            _no_verdict(value)
    elif isinstance(obj, list):
        for value in obj:
            _no_verdict(value)


def check_schema(V):
    spec = describe(stage)
    sig = inspect.signature(stage)
    hints = typing.get_type_hints(stage, include_extras=True)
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
            V.claim(f"  {name}: enum is {ENUMS[name]}", p.get("enum") == ENUMS[name], p)
        if name in DEFAULTS:
            V.claim(f"  {name}: default is the measured protocol's "
                    f"{DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("there is no n_domains: this tool does not cluster",
            "n_domains" not in sig.parameters)
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stage.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stage) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring states what is measured and what is not claimed",
            "Measured facts" in doc and "does not claim" in doc)
    registered = schema("stage")
    V.claim("the function is registered under its own name",
            registered["id"] == "stage"
            and registered["module"] == "statools.stage")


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


def check_doctest(V):
    """The docstring's example is executable, not decoration."""
    import doctest
    import importlib

    result = doctest.testmod(importlib.import_module("statools.stage"), verbose=False)
    print(f"  doctest: {result.attempted} examples, {result.failed} failed")
    V.claim("the docstring's doctest runs and passes", result.failed == 0,
            result)


def _run(data, **over):
    params = {"n_epochs": 10, "batch_size": 64, "n_hvg": 500}
    params.update(over)
    return stage(data, **params)


def check_end_to_end(V):
    data = fixture()
    t0 = time.perf_counter()
    res = _run(data)
    secs = time.perf_counter() - t0
    print(f"  e2e: 256 spots, 600 genes, 10 epochs, 2 batches of 64 "
          f"in {secs:.2f} s")
    V.claim("returns a StageResult dataclass", isinstance(res, StageResult),
            type(res))
    V.claim("recovered and roundtrip are (256, 500) float32 and finite",
            res.recovered.shape == res.roundtrip.shape == (256, 500)
            and res.recovered.dtype == res.roundtrip.dtype == np.float32
            and np.isfinite(res.recovered).all()
            and np.isfinite(res.roundtrip).all(),
            (res.recovered.shape, res.roundtrip.shape))
    V.claim("latent is (256, 2) float32 and finite",
            res.latent.shape == (256, 2) and res.latent.dtype == np.float32
            and np.isfinite(res.latent).all(), res.latent.shape)
    V.claim("train_index is the tutorial's random half",
            res.train_index.shape == (128,)
            and np.unique(res.train_index).size == 128
            and int(res.train_index.min()) >= 0
            and int(res.train_index.max()) < 256, res.train_index[:5])
    V.claim("gene_index names 500 of the input's 600 columns",
            res.gene_index.shape == (500,)
            and np.unique(res.gene_index).size == 500
            and int(res.gene_index.min()) >= 0
            and int(res.gene_index.max()) < 600, res.gene_index[:5])

    prov = res.provenance
    rec = prov["record"]
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stage"
            and prov.get("version") == statools.__version__,
            (prov.get("tool"), prov.get("version")))
    V.claim("provenance records the resolved parameters, with no n_domains",
            prov["params"]["seed"] == 1234
            and prov["params"]["n_hvg"] == 500
            and prov["params"]["coord_sf"] == 77.0
            and prov["params"]["down_ratio"] == 0.5
            and prov["params"]["n_epochs"] == 10
            and prov["params"]["batch_size"] == 64
            and prov["params"]["hvg_flavor"] == "seurat"
            and "n_domains" not in prov["params"], prov.get("params"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    V.claim("provenance records the coordinate span it measured",
            prov["coordinates"]["coord_sf"] == 77.0
            and prov["coordinates"]["span"] == 150.0
            and 1.9 <= prov["coordinates"]["span_scaled"] <= 2.0,
            prov.get("coordinates"))
    V.claim("provenance records the split and the runtime",
            prov["split"] == {"trained": 128, "held_out": 128}
            and prov.get("runtime_s", 0) > 0,
            (prov.get("split"), prov.get("runtime_s")))

    V.claim("the record's params carry value + rule + evidence",
            all("value" in p and "rule" in p for p in rec["params"].values())
            and rec["params"]["n_hvg"]["evidence"] == {"selected": 500}
            and set(rec["params"]["coord_sf"]["evidence"])
            == {"span", "span_scaled", "max_abs_scaled"}
            and rec["params"]["down_ratio"]["evidence"]
            == {"trained": 128, "held_out": 128},
            rec["params"].get("n_hvg"))
    V.claim("the record distinguishes the tutorial's defaults from caller "
            "budgets",
            rec["params"]["coord_sf"]["rule"]
            == "the tutorial's coord_sf=77 on the 10x array grid"
            and rec["params"]["down_ratio"]["rule"]
            == "the tutorial's down_ratio=0.5"
            and rec["params"]["seed"]["rule"] == "the tutorial's seed=1234"
            and rec["params"]["n_epochs"]["rule"] == "caller"
            and rec["params"]["batch_size"]["rule"] == "caller"
            and rec["params"]["n_hvg"]["rule"] == "caller",
            {k: v["rule"] for k, v in rec["params"].items()})
    V.claim("the record marks every model output as model-inferred",
            set(rec["model_inferred"])
            == {"latent", "recovered", "roundtrip"}, rec["model_inferred"])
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
            {"x", "coords"} <= set(rec["inputs"])
            and {"latent", "recovered", "roundtrip", "train_index"}
            <= set(rec["outputs"])
            and all("sha256" in d for d in rec["outputs"].values()))

    summary = res.summary
    V.claim("summary labels the model-inferred quantities",
            all("model-inferred" in summary["evidence"][k]
                for k in ("latent", "recovered", "roundtrip")),
            summary["evidence"])
    V.claim("summary reports both halves and the readout separately",
            summary["split"]["trained"] == 128
            and summary["split"]["held_out"] == 128
            and summary["readout"]["decoder_coords_heldout"]["n_spots"] == 128
            and summary["readout"]["decoder_coords"]["n_spots"] == 256
            and summary["readout"]["roundtrip"]["n_spots"] == 256,
            summary["readout"])
    V.claim("summary reports the loop, the loss endpoints and the latent error",
            summary["training"]["steps"] == 20
            and summary["training"]["batches_per_epoch"] == 2
            and np.isfinite(summary["training"]["loss_first"])
            and np.isfinite(summary["training"]["loss_last"])
            and 0.0 <= summary["readout"]["latent_coord_error"]["median"]
            <= 3.0,
            summary["training"])


def check_determinism(V):
    """The seed's promise: same seed repeats, another seed moves the result."""
    data = fixture()
    a = _run(data)
    b = _run(data)
    oa = a.provenance["record"]["outputs"]
    ob = b.provenance["record"]["outputs"]
    V.claim("two same-seed runs produce identical output digests",
            oa == ob,
            {k: (oa[k]["sha256"][:10], ob[k]["sha256"][:10]) for k in oa})
    c = _run(data, seed=7)
    V.claim("a different seed changes the split and the recovered matrix",
            not np.array_equal(a.train_index, c.train_index)
            and oa["recovered"]
            != c.provenance["record"]["outputs"]["recovered"])


def check_coordinate_repair(V):
    data = fixture()
    try:
        _run(data, coord_sf=0.0)
    except ToolError as exc:
        V.claim("a non-positive coord_sf raises coordinate_frame_mismatch",
                exc.code == "coordinate_frame_mismatch", exc.code)
        V.claim("its retry_with carries the tutorial's 77",
                exc.retry_with == {"coord_sf": 77.0}, exc.retry_with)
        try:
            again = _run(data, coord_sf=exc.retry_with["coord_sf"])
        except ToolError as second:
            V.claim("re-running with retry_with['coord_sf'] does not raise "
                    "coordinate_frame_mismatch",
                    second.code != "coordinate_frame_mismatch", second.code)
        else:
            V.claim("re-running with retry_with['coord_sf'] does not raise "
                    "coordinate_frame_mismatch",
                    again.latent.shape == (256, 2))
    else:
        V.claim("a non-positive coord_sf raises coordinate_frame_mismatch",
                False, "no error")
        V.claim("its retry_with carries the tutorial's 77", False)

    collapsed = np.zeros((256, 2))
    try:
        _run({"x": data["x"], "coords": collapsed})
    except ToolError as exc:
        V.claim("a collapsed coordinate frame is refused with a reason",
                exc.code == "coordinate_frame_mismatch"
                and "one coordinate" in exc.message, (exc.code, exc.message))
    else:
        V.claim("a collapsed coordinate frame is refused with a reason", False)


def check_budget_refusals(V):
    data = fixture()
    for over, retry in (({"down_ratio": 1.5}, {"down_ratio": 0.5}),
                        ({"batch_size": 2048}, {"batch_size": 512}),
                        ({"n_epochs": 0}, {"n_epochs": 10})):
        key = next(iter(over))
        try:
            _run(data, **over)
        except ToolError as exc:
            V.claim(f"{key} outside the runnable window raises "
                    "invalid_experiment",
                    exc.code == "invalid_experiment", exc.code)
            V.claim(f"its retry_with carries {retry}",
                    exc.retry_with == retry, exc.retry_with)
        else:
            V.claim(f"{key} outside the runnable window raises "
                    "invalid_experiment", False, "no error")
            V.claim(f"its retry_with carries {retry}", False)


def check_input_refusals(V):
    data = fixture()
    try:
        _run({"x": data["x"]})
    except ToolError as exc:
        V.claim("a dict without coordinates raises missing_spatial",
                exc.code == "missing_spatial" and "coords" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a dict without coordinates raises missing_spatial", False)

    try:
        _run({"x": data["x"][:60], "coords": data["coords"][:60]})
    except ToolError as exc:
        V.claim("fewer than 100 spots raises too_few_spots",
                exc.code == "too_few_spots", exc.code)
    else:
        V.claim("fewer than 100 spots raises too_few_spots", False)

    three = np.column_stack([data["coords"], np.zeros(256)])
    try:
        _run({"x": data["x"], "coords": three})
    except ToolError as exc:
        V.claim("a 3-D coordinate frame is refused, not silently truncated",
                exc.code == "invalid_data_type" and "2-D" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a 3-D coordinate frame is refused, not silently truncated",
                False)

    negative = data["x"].copy()
    negative[0, 0] = -1.0
    try:
        _run({"x": negative, "coords": data["coords"]})
    except ToolError as exc:
        V.claim("negative counts raise invalid_data_type",
                exc.code == "invalid_data_type" and "negative" in exc.message,
                (exc.code, exc.message))
    else:
        V.claim("negative counts raise invalid_data_type", False)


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

    data = fixture()
    adata = Fake(data["x"], data["coords"])
    x_before = adata.X.copy()
    out = _run(adata)
    V.claim("the object form writes into the object and returns it",
            out is adata)
    V.claim("obsm['STAGE_latent'] is the (256, 2) latent",
            adata.obsm["STAGE_latent"].shape == (256, 2))
    recovered = adata.layers["STAGE_recovered"]
    roundtrip = adata.layers["STAGE_roundtrip"]
    # 500 of 600 genes are selected, so the uncovered columns are NaN and the
    # layers keep the input's width instead of silently misaligning genes.
    V.claim("layers keep the input width and mark the uncovered genes NaN",
            recovered.shape == roundtrip.shape == (256, 600)
            and int(np.isnan(recovered).all(axis=0).sum()) == 100
            and int(np.isnan(roundtrip).all(axis=0).sum()) == 100,
            (recovered.shape, int(np.isnan(recovered).all(axis=0).sum())))
    V.claim("obs['STAGE_trained'] marks the tutorial's random half",
            adata.obs["STAGE_trained"].dtype == bool
            and adata.obs["STAGE_trained"].shape == (256,)
            and int(adata.obs["STAGE_trained"].sum()) == 128)
    V.claim("the object's X is not overwritten: the readout goes to a layer",
            np.array_equal(adata.X, x_before))
    V.claim("uns carries the summary and the provenance",
            adata.uns["STAGE_summary"]["device"]
            == adata.uns["statools"]["device"]
            and adata.uns["statools"]["tool"] == "stage"
            and adata.uns["statools"]["params"]["n_epochs"] == 10)


def main():
    print("statools.stage: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("doctest")
    check_doctest(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("same-seed repeatability")
    check_determinism(V)
    print("coordinate repair")
    check_coordinate_repair(V)
    print("budget refusals")
    check_budget_refusals(V)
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
