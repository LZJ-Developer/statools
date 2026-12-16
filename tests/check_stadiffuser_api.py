"""The public contract of ``statools.stadiffuser``: schema, errors, both forms.

The kernels are held against their float64 reference by
``tests/check_stadiffuser.py``. This check answers the different question a
caller asks: can this be used? The emitted schema is the signature, each
refusal is a ``ToolError`` with a code and a repair, the same call works on a
duck-typed object and on a dict, and the record says which quantities are
model-inferred and carries no verdict.

The fixture is a 15 x 15 lattice at the Visium-like pitch (100 coordinate
units), so the tutorial's radius 150 lands inside the graph's [2, 30] degree
window without a retry and the positional codes stay inside the 1000-row
table.

    python -m tests.check_stadiffuser_api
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
from statools.stadiffuser import StadiffuserResult, stadiffuser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

RANGES = {"radius": (1, 1000), "n_epochs": (10, 5000),
          "n_denoise_steps": (1, 5000), "n_sampling_steps": (10, 1000),
          "n_hvg": (500, 10000), "division": (1.0, 10000.0)}
TYPES = {"spatial_key": "str", "radius": "float", "n_epochs": "int",
         "n_denoise_steps": "int", "n_sampling_steps": "int", "n_hvg": "int",
         "hvg_flavor": "str", "division": "float", "seed": "int"}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"]}
# The defaults are the L2 driver's protocol: 150 is the tutorial's rad_cutoff,
# 30/100 are the driver's budgets, 1000 is the tutorial's DDPM schedule.
DEFAULTS = {"spatial_key": "spatial", "radius": 150, "n_epochs": 30,
            "n_denoise_steps": 100, "n_sampling_steps": 1000,
            "n_hvg": 3000, "hvg_flavor": "seurat", "division": 125.0,
            "seed": 1234}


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
    """225 spots on a 100-unit lattice, 600 genes, one enriched block."""
    rng = np.random.RandomState(seed)
    gx, gy = np.meshgrid(np.arange(15) * 100.0, np.arange(15) * 100.0)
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
    spec = describe(stadiffuser)
    sig = inspect.signature(stadiffuser)
    hints = typing.get_type_hints(stadiffuser, include_extras=True)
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
    V.claim("there is no n_domains: this tool does not cluster",
            "n_domains" not in sig.parameters)
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stadiffuser.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stadiffuser) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring states what is measured and what is not claimed",
            "Measured facts" in doc and "does not claim" in doc)
    registered = schema("stadiffuser")
    V.claim("the function is registered under its own name",
            registered["id"] == "stadiffuser"
            and registered["module"] == "statools.stadiffuser")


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


def _run(data, **over):
    params = {"n_epochs": 10, "n_denoise_steps": 2, "n_sampling_steps": 10,
              "n_hvg": 500, "seed": 7}
    params.update(over)
    return stadiffuser(data, **params)


def check_end_to_end(V):
    data = fixture()
    t0 = time.perf_counter()
    res = _run(data)
    secs = time.perf_counter() - t0
    print(f"  e2e: 225 spots, 600 genes, 10 epochs, 2 denoise steps, "
          f"10 sampling steps in {secs:.2f} s")
    V.claim("returns a StadiffuserResult dataclass",
            isinstance(res, StadiffuserResult), type(res))
    V.claim("latent and sampled_latent are (225, 32) float32 and finite",
            res.latent.shape == (225, 32)
            and res.sampled_latent.shape == (225, 32)
            and res.latent.dtype == res.sampled_latent.dtype == np.float32
            and np.isfinite(res.latent).all()
            and np.isfinite(res.sampled_latent).all(),
            (res.latent.shape, res.sampled_latent.shape))
    V.claim("recon and sampled are (225, 500) and finite",
            res.recon.shape == res.sampled.shape == (225, 500)
            and np.isfinite(res.recon).all()
            and np.isfinite(res.sampled).all(),
            (res.recon.shape, res.sampled.shape))
    V.claim("gene_index names 500 of the input's 600 columns",
            res.gene_index.shape == (500,)
            and np.unique(res.gene_index).size == 500
            and int(res.gene_index.min()) >= 0
            and int(res.gene_index.max()) < 600, res.gene_index[:5])

    prov = res.provenance
    rec = prov["record"]
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stadiffuser"
            and prov.get("version") == statools.__version__,
            (prov.get("tool"), prov.get("version")))
    V.claim("provenance records the resolved parameters, with no n_domains",
            prov["params"]["seed"] == 7
            and prov["params"]["n_hvg"] == 500
            and prov["params"]["radius"] == 150
            and prov["params"]["division"] == 125.0
            and prov["params"]["n_epochs"] == 10
            and prov["params"]["n_denoise_steps"] == 2
            and prov["params"]["n_sampling_steps"] == 10
            and "n_domains" not in prov["params"], prov.get("params"))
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
            and rec["params"]["n_hvg"]["evidence"] == {"selected": 500},
            rec["params"].get("n_hvg"))
    V.claim("the record distinguishes the default radius from caller budgets",
            "rad_cutoff=150" in rec["params"]["radius"]["rule"]
            and rec["params"]["n_epochs"]["rule"] == "caller"
            and rec["params"]["n_denoise_steps"]["rule"] == "caller"
            and rec["params"]["seed"]["rule"] == "caller")
    V.claim("the record marks every model output as model-inferred",
            set(rec["model_inferred"]) == {
                "latent", "recon", "sampled_latent", "sampled"},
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
            {"x", "coords"} <= set(rec["inputs"])
            and {"latent", "recon", "sampled_latent", "sampled"}
            <= set(rec["outputs"])
            and all("sha256" in d for d in rec["outputs"].values()))

    summary = res.summary
    V.claim("summary labels the model-inferred quantities",
            all("model-inferred" in summary["evidence"][k]
                for k in ("latent", "recon", "sampled_latent", "sampled")),
            summary["evidence"])
    V.claim("summary reports both loss traces and the recon readout",
            summary["autoencoder"]["epochs"] == 10
            and summary["autoencoder"]["loss_first"]
            > summary["autoencoder"]["loss_last"]
            and 0.0 <= summary["denoiser"]["predict_zero"] <= 2.0
            and "median" in summary["autoencoder"]["recon_pearson"],
            summary["autoencoder"])
    V.claim("summary says the sample is a fresh draw, not a denoised copy",
            "not a denoised copy" in summary["evidence"]["sampled"])


def check_graph_repair(V):
    data = fixture()
    try:
        _run(data, radius=1)
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph",
                exc.code == "empty_graph", exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a measured radius",
                isinstance(retry, int) and retry > 1, exc.retry_with)
        if not isinstance(retry, int):
            return
        try:
            again = _run(data, radius=retry)
        except ToolError as second:
            V.claim("re-running with retry_with['radius'] does not raise "
                    "empty_graph", second.code != "empty_graph", second.code)
        else:
            V.claim("re-running with retry_with['radius'] does not raise "
                    "empty_graph",
                    again.latent.shape == (225, 32))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a measured radius", False)


def check_spatial_repair(V):
    data = fixture()
    try:
        _run(data, division=1.0)
    except ToolError as exc:
        V.claim("a division that puts a code past the 1000-row table raises "
                "coordinate_frame_mismatch",
                exc.code == "coordinate_frame_mismatch", exc.code)
        retry = exc.retry_with.get("division")
        # The lattice spans 1400 units; ceil(1400 / 999) = 2.
        V.claim("retry_with carries the smallest division that fits the table",
                retry == 2.0, exc.retry_with)
    else:
        V.claim("a division that puts a code past the 1000-row table raises "
                "coordinate_frame_mismatch", False, "no error")
        V.claim("retry_with carries the smallest division that fits the table",
                False)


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

    three = np.column_stack([data["coords"], np.zeros(225)])
    res3 = _run({"x": data["x"], "coords": three})
    V.claim("a three-column frame takes the 3-D positional encoding",
            res3.latent.shape == (225, 32)
            and np.isfinite(res3.latent).all(), res3.latent.shape)
    four = np.column_stack([data["coords"], np.zeros(225), np.zeros(225)])
    try:
        _run({"x": data["x"], "coords": four})
    except ToolError as exc:
        V.claim("a four-column frame is refused, not silently truncated",
                exc.code == "invalid_data_type" and "three" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a four-column frame is refused, not silently truncated",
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
        """Only the four attributes the contract names; no anndata import."""

        def __init__(self, x, coords):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.n_vars = int(x.shape[1])

    data = fixture()
    adata = Fake(data["x"], data["coords"])
    x_before = adata.X.copy()
    xy = data["coords"]
    adata.obsm["spatial"] = np.column_stack((xy, (np.arange(len(xy)) % 2)*20.))
    adata.uns["statools"] = {"runs": {"stagate": {"tool": "stagate"}}}
    q = adata.obsm["spatial"][:45].copy()
    q[:, 2] = 10.
    for bad, code in ((q[:1], "empty_graph"), (q-10000, "coordinate_frame_mismatch"),
                      (q*np.nan, "missing_spatial"), (q[:, :2], "missing_spatial"),
                      (np.vstack((q, [8000., 8000., 10.])), "empty_graph")):
        try:
            _run(adata, sample_coords=bad)
        except ToolError as exc:
            V.claim("invalid query refused before publishing", exc.code == code
                    and "STADIFFUSER_summary" not in adata.uns)
        else:
            V.claim("invalid query refused", False)
    _run(adata, sample_coords=q, z_division=1., denoiser="mlp256", sampler="ddim")
    draw = adata.uns["STADIFFUSER_query"]
    V.claim("training Z scale and query rows survive writeback",
            np.all(draw["codes"][:,2] == 10) and np.array_equal(q, draw["coords"])
            and draw["sampled"].shape == (45, 500))
    out = _run(adata)
    V.claim("no stale query, other provenance survives",
            "STADIFFUSER_query" not in adata.uns and "stagate" in adata.uns["statools"]["runs"])
    r = _run({"x": data["x"], "coords": adata.obsm["spatial"]}, sample_coords=q,
             sampler="ddim", denoiser="mlp256", conditioning="continuous", batch_size=128)
    V.claim("continuous positions and experimental method recorded",
            r.query["codes"].shape == (45,64) and np.all(r.query["codes"][:,2] == 0)
            and r.provenance["params"]["sampler"] == "ddim"
            and r.provenance["model"]["denoiser"]["blocks"] == 4)
    V.claim("the object form writes into the object and returns it", out is adata)
    V.claim("obsm carries the sampled and the training latent",
            adata.obsm["STADIFFUSER"].shape == (225, 32)
            and adata.obsm["STADIFFUSER_latent"].shape == (225, 32))
    sampled = adata.layers["STADIFFUSER_sampled"]
    recon = adata.layers["STADIFFUSER_recon"]
    # 500 of 600 genes are selected, so the uncovered columns are NaN and the
    # layer keeps the input's width instead of silently misaligning genes.
    V.claim("layers keep the input width and mark the uncovered genes NaN",
            sampled.shape == recon.shape == (225, 600)
            and int(np.isnan(sampled).all(axis=0).sum()) == 100
            and int(np.isnan(recon).all(axis=0).sum()) == 100,
            (sampled.shape, int(np.isnan(sampled).all(axis=0).sum())))
    V.claim("the object's X is not overwritten: the sample is a fresh draw "
            "written to a layer", np.array_equal(adata.X, x_before))
    V.claim("uns carries the summary and the provenance",
            adata.uns["STADIFFUSER_summary"]["device"]
            == adata.uns["statools"]["device"]
            and adata.uns["statools"]["tool"] == "stadiffuser"
            and adata.uns["statools"]["params"]["n_epochs"] == 10)


def main():
    print("statools.stadiffuser: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("empty_graph repair")
    check_graph_repair(V)
    print("positional-code repair")
    check_spatial_repair(V)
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
