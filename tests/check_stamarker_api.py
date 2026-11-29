"""The public contract of ``statools.stamarker``: schema, refusals, both forms.

The kernels are held against their float64 references by
``tests/check_stamarker.py`` and the host arithmetic by
``tests/quick/test_stamarker_host.py``. This check answers the caller's
question: can this be used, and does its contract say what it does?

The marker loss is the reason this file now exists: ``marker_loss`` is a fork
with two admissible values, upstream's ``"batch"`` as the default, and a
record rule per value. The checks here pin the emitted schema (enum, default,
basis), the refusal of an unknown value before any device work, and that a run
of each loss completes, writes its loss and the classifier's argmax counts
into the summary and the record, and that the two runs differ in those fields.

The fixture is three Gaussian blobs, 200 spots each and 300 genes: the shapes
and the contract are the same code path as the tutorial's 4,226 spots and
3,000 genes, and one member with ten autoencoder epochs and five marker epochs
keeps the check cheap. The marker cut is alpha=0 so that the presence of a
marker list is not a threshold accident.

    python -m tests.check_stamarker_api
"""
import inspect
import os
import sys
import time
import typing

import numpy as np

from statools import describe
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stamarker import StamarkerResult, stamarker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

RANGES = {"n_domains": (2, 20), "n_members": (1, 50), "radius": (1, 1000),
          "n_epochs": (10, 5000), "n_hvg": (500, 10000),
          "n_marker_epochs": (0, 2000), "marker_alpha": (0.0, 10.0)}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"],
         "cluster": ["mclust_eee"],
         "marker_loss": ["batch", "class"]}
TYPES = {"spatial_key": "str", "n_domains": "int", "n_members": "int",
         "radius": "int | None", "n_epochs": "int", "n_hvg": "int",
         "hvg_flavor": "str", "seed": "int", "cluster": "str",
         "cluster_name": "str | None", "n_marker_epochs": "int",
         "marker_alpha": "float", "marker_loss": "str",
         "truth_key": "str | None"}
DEFAULTS = {"n_domains": 7, "n_members": 5, "radius": None, "n_epochs": 400,
            "n_hvg": 3000, "hvg_flavor": "seurat", "seed": 42,
            "cluster": "mclust_eee", "n_marker_epochs": 300,
            "marker_alpha": 1.5, "marker_loss": "batch", "truth_key": None}

LOSSES = {"batch": "upstream's batch-axis softmax (the authors' table "
                   "collapses)",
          "class": "class-axis cross-entropy, a deviation that keeps the "
                   "classifier from collapsing"}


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
    """Three well-separated Gaussian blobs, 200 spots each, 300 genes."""
    rng = np.random.RandomState(seed)
    centres = np.array([[0.0, 0.0], [2000.0, 0.0], [1000.0, 1700.0]])
    truth = np.repeat(np.arange(3), 200)
    coords = centres[truth] + rng.normal(scale=150.0, size=(600, 2))
    x = rng.poisson(2.0, size=(600, 300)).astype(np.float32)
    x[:, :60] += truth[:, None] * 3.0
    return {"x": x, "coords": coords}, truth


def check_schema(V):
    spec = describe(stamarker)
    sig = inspect.signature(stamarker)
    hints = typing.get_type_hints(stamarker, include_extras=True)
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
            V.claim(f"  {name}: default is {DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("data is required, and n_domains is explicit rather than swept",
            {p["name"]: p for p in emitted}["data"]["required"]
            and "n_domains" in sig.parameters
            and sig.parameters["n_domains"].default == 7)
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stamarker.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stamarker) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring states the loss fork and keeps upstream as the default",
            "marker_loss" in doc and "deviation" in doc
            and "collapse" in doc)
    registered = schema("stamarker")
    V.claim("the function is registered under its own name",
            registered["id"] == "stamarker"
            and registered["module"] == "statools.stamarker")


def check_marker_loss_schema(V):
    params = {p["name"]: p for p in describe(stamarker)["params"]}
    loss = params["marker_loss"]
    V.claim("marker_loss has exactly two values, upstream's first",
            loss["enum"] == ["batch", "class"], loss.get("enum"))
    V.claim("the default is upstream's 'batch', so an unnamed run is comparable",
            loss["default"] == "batch", loss.get("default"))
    V.claim("the basis is a claim with its evidence",
            loss["basis"]["kind"] == "claim" and loss["basis"]["evidence"],
            loss.get("basis"))
    V.claim("the note names the collapse and the deviation",
            "batch axis" in loss["note"] and "class-axis" in loss["note"]
            and "collaps" in loss["note"], loss.get("note"))
    V.claim("the two losses reach the caller as one recorded choice",
            any("run_l2_stamarker_markers" in e
                for e in loss["basis"]["evidence"]))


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


def check_marker_loss_refusal(V):
    data, _truth = fixture()
    try:
        stamarker(data, n_domains=3, marker_loss="ce")
    except ToolError as exc:
        V.claim("an unknown marker loss is refused before any device work",
                exc.code == "invalid_clustering_method", exc.code)
        V.claim("the refusal names the value and the two admissible ones",
                "marker_loss='ce'" in exc.message
                and "'batch'" in exc.fix and "'class'" in exc.fix,
                (exc.message, exc.fix))
        V.claim("the repair is upstream's default",
                exc.retry_with == {"marker_loss": "batch"}, exc.retry_with)
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim("an unknown marker loss is refused before any device work",
                False, f"{type(exc).__name__}: {exc}")
    else:
        V.claim("an unknown marker loss is refused before any device work",
                False, "no error")


def _run(data, truth, loss):
    return stamarker(data, n_domains=3, n_members=1, n_epochs=10, n_hvg=500,
                     n_marker_epochs=5, marker_alpha=0.0, marker_loss=loss,
                     cluster=lambda z, k: truth, cluster_name="test_truth")


def check_loss_runs(V):
    data, truth = fixture()
    results = {}
    for loss in ("batch", "class"):
        t0 = time.perf_counter()
        res = _run(data, truth, loss)
        results[loss] = res
        print(f"  e2e loss={loss}: 600 spots, 300 genes, 1 member, "
              f"10 autoencoder + 5 marker epochs in "
              f"{time.perf_counter() - t0:.2f} s")
        V.claim(f"loss={loss}: returns a StamarkerResult",
                isinstance(res, StamarkerResult), type(res))
        V.claim(f"loss={loss}: labels are one 0-based domain per spot",
                res.labels.shape == (600,)
                and sorted(set(res.labels.tolist())) == [0, 1, 2],
                sorted(set(res.labels.tolist())))
        V.claim(f"loss={loss}: saliency is (600, 300) over the selected genes",
                res.saliency is not None and res.saliency.shape == (600, 300)
                and np.isfinite(res.saliency).all()
                and float(res.saliency.min()) >= 0.0, res.saliency.shape)
        V.claim(f"loss={loss}: markers exist for every domain at alpha=0",
                all(str(d) in res.markers for d in range(3))
                and any(res.markers.values()),
                {k: len(v) for k, v in res.markers.items()})
        summary = res.summary["markers"]
        V.claim(f"loss={loss}: the summary names the loss",
                summary["loss"] == loss, summary.get("loss"))
        argmax = summary["classifier_argmax"]
        V.claim(f"loss={loss}: the collapse check counts every spot into "
                f"one of the domains",
                argmax is not None and len(argmax["per_member"]) == 1
                and len(argmax["per_member"][0]) == 3
                and sum(argmax["per_member"][0]) == 600
                and 0.0 < argmax["max_share"] <= 1.0, argmax)
        prov = res.provenance
        V.claim(f"loss={loss}: provenance records the loss twice "
                f"(params and classifier)",
                prov["params"]["marker_loss"] == loss
                and prov["classifier"]["loss"] == loss,
                (prov["params"]["marker_loss"], prov["classifier"]["loss"]))
        rec = prov["record"]["params"]["marker_loss"]
        V.claim(f"loss={loss}: the record's rule is the loss's identity",
                rec["value"] == loss and rec["rule"] == LOSSES[loss], rec)
        V.claim(f"loss={loss}: the run record marks the markers model-inferred",
                "markers" in prov["record"]["model_inferred"]
                and "saliency" in prov["record"]["model_inferred"],
                prov["record"]["model_inferred"])
        V.claim(f"loss={loss}: a truth column was not supplied, so no ARI is "
                f"invented",
                res.summary["ari"]["truth"] is None
                and res.summary["ari"]["consensus"] is None,
                res.summary["ari"])
    V.claim("the two losses are distinguishable in their own records",
            results["batch"].provenance["record"]["params"]["marker_loss"]
            != results["class"].provenance["record"]["params"]["marker_loss"])
    V.claim("the domains are identical between the two losses (the fork is "
            "the marker stage only)",
            np.array_equal(results["batch"].labels, results["class"].labels))
    return results


def check_in_place(V, truth):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, x, coords):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.n_vars = x.shape[1]
            self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])

    data, _truth = fixture()
    adata = Fake(data["x"], data["coords"])
    out = stamarker(adata, n_domains=3, n_members=1, n_epochs=10, n_hvg=500,
                    n_marker_epochs=5, marker_alpha=0.0, marker_loss="class",
                    cluster=lambda z, k: truth, cluster_name="test_truth")
    V.claim("the object form writes into the object and returns it",
            out is adata)
    V.claim("obs['domain'] and the two obsm entries are written",
            adata.obs["domain"].shape == (600,)
            and adata.obsm["STAMarker_member_labels"].shape == (600, 1)
            and adata.obsm["STAMarker_members"].shape == (600, 30))
    V.claim("layers['STAMarker_saliency'] keeps the input width",
            adata.layers["STAMarker_saliency"].shape == (600, 300))
    V.claim("uns carries the markers, the summary and the loss",
            adata.uns["STAMarker_markers"]
            and adata.uns["STAMarker_summary"]["markers"]["loss"] == "class"
            and adata.uns["statools"]["params"]["marker_loss"] == "class")


def main():
    print("statools.stamarker: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("marker_loss schema")
    check_marker_loss_schema(V)
    print("errors")
    check_errors(V)
    print("marker_loss refusal")
    check_marker_loss_refusal(V)
    print("both losses end to end (dict form)")
    check_loss_runs(V)
    print("end to end (object form)")
    _data, truth = fixture()
    check_in_place(V, truth)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
