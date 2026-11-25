"""The public contract of ``statools.stamapper``: schema, errors, both input forms.

The model's arithmetic is held against its float64 reference by
``tests/check_stamapper.py``; this file answers "can a caller use it". The
emitted schema must be the signature (a drifted schema is worse than none), a
failure must be a ``ToolError`` with a repair, and one call must work on a
duck-typed object and on a dict of arrays. It also exercises the reference
input form, because that is the tutorial's task and the schema now accepts it,
and walks the run record for a verdict -- the record deliberately has none.

    python -m tests.check_stamapper_api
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
from statools.stamapper import StamapperResult, stamapper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The card's parameter window; the emitted schema must carry exactly this.
RANGES = {"n_genes": (2, 20000), "radius": (1, 1000), "per_cell": (1, 1000),
          "n_epochs": (10, 5000), "hidden": (16, 2048),
          "max_reference": (2, 100000)}
TYPES = {"spatial_key": "str", "reference": "Any", "reference_key": "str",
         "labels_key": "str | None", "n_genes": "int | None",
         "radius": "int | None", "per_cell": "int", "n_epochs": "int",
         "hidden": "int", "max_reference": "int | None", "seed": "int"}
DEFAULTS = {"spatial_key": "spatial", "reference": None,
            "reference_key": "celltype", "labels_key": None, "n_genes": None,
            "radius": None, "per_cell": 20, "n_epochs": 100, "hidden": 256,
            "max_reference": None, "seed": 1234}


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


def fixture(seed=0):
    """Three well-separated Gaussian blobs, 200 spots each, 300 genes."""
    rng = np.random.RandomState(seed)
    centres = np.array([[0.0, 0.0], [2000.0, 0.0], [1000.0, 1700.0]])
    truth = np.repeat(np.arange(3), 200)
    coords = centres[truth] + rng.normal(scale=150.0, size=(600, 2))
    x = rng.poisson(2.0, size=(600, 300)).astype(np.float32)
    x[:, :60] += truth[:, None] * 3.0
    labels = np.array(["A", "B", "C"])[truth]
    return {"x": x, "coords": coords, "labels": labels,
            "genes": [f"g{i}" for i in range(300)]}, truth, labels


def reference_fixture(n=120, g=300, seed=1):
    """Two reference classes over the same gene panel as ``fixture``."""
    rng = np.random.RandomState(seed)
    x = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    labels = np.array(["refA", "refB"])[np.arange(n) % 2]
    x[:, :60] += (labels == "refA")[:, None] * 3.0
    return {"x": x, "labels": labels, "genes": [f"g{i}" for i in range(g)]}


def check_schema(V):
    spec = describe(stamapper)
    sig = inspect.signature(stamapper)
    hints = typing.get_type_hints(stamapper, include_extras=True)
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
            want = DEFAULTS[name]
            V.claim(f"  {name}: default is {want!r}",
                    p["default"] == want, p.get("default"))
        if name == "n_genes":
            evidence = " ".join(p.get("basis", {}).get("evidence", []))
            V.claim("  n_genes: None means the L2 driver's all-genes protocol",
                    p["default"] is None
                    and "run_l2_stamapper.py" in evidence, p.get("basis"))
    V.claim("the schema does not add a domain count: this tool classifies",
            "n_domains" not in [p["name"] for p in emitted])
    V.claim("the reference is a first-class, optional input",
            any(p["name"] == "reference" and p["default"] is None
                for p in emitted))
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stamapper.__doc__ or "").strip()
            .split("\n")[0])
    doc = inspect.getdoc(stamapper) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring says the measured score is a fit on labels seen",
            "a fit on labels the model saw" in doc)
    registered = schema("stamapper")
    V.claim("the function is registered under its own name",
            registered["id"] == "stamapper"
            and registered["module"] == "statools.stamapper")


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


def _walk_no_verdict(value, path=""):
    bad = []
    if isinstance(value, dict):
        for k, v in value.items():
            if "verdict" in str(k).lower() or "passed" in str(k).lower():
                bad.append(f"{path}.{k}")
            bad.extend(_walk_no_verdict(v, f"{path}.{k}"))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            bad.extend(_walk_no_verdict(v, f"{path}[{i}]"))
    return bad


def check_end_to_end(V):
    data, _truth, labels = fixture()
    t0 = time.perf_counter()
    res = stamapper(data, n_epochs=10, per_cell=10)
    secs = time.perf_counter() - t0
    print(f"  e2e: 600 spots, 300 genes, 10 steps in {secs:.2f} s")
    V.claim("returns a StamapperResult", isinstance(res, StamapperResult))
    V.claim("predicted is one class name per spot, from the vocabulary",
            res.predicted.shape == (600,)
            and set(res.predicted.tolist()) <= set(labels.tolist()),
            res.predicted.shape)
    V.claim("classes is the sorted section vocabulary",
            res.classes.tolist() == ["A", "B", "C"], res.classes.tolist())
    V.claim("probabilities are (600, 3), float32, finite, and rows sum to 1",
            res.probabilities.shape == (600, 3)
            and res.probabilities.dtype == np.float32
            and np.isfinite(res.probabilities).all()
            and np.allclose(res.probabilities.sum(axis=1), 1.0, atol=1e-5),
            res.probabilities.shape)
    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stamapper"
            and prov.get("version") == statools.__version__, prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov.get("seed") == 1234 and prov["params"]["seed"] == 1234
            and prov["params"]["n_epochs"] == 10
            and prov["params"]["per_cell"] == 10
            and prov["params"]["n_reference"] == 0
            and prov["params"]["n_target"] == 600
            and 1 <= prov["params"]["radius"] <= 1000
            and prov["params"]["selected_genes"] <= 300, prov.get("params"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats: express and spatial edges > 0, median degree in [2, 30]",
            graph.get("express_edges", 0) > 0
            and graph.get("similar_to_edges", 0) > 0
            and 2 <= graph.get("median_degree", 0) <= 30, graph)
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))
    score = res.summary["score"]
    V.claim("the summary scores the fit and says the labels were seen",
            score is not None and 0.0 <= score["accuracy"] <= 1.0
            and 0.0 <= score["macro_f1"] <= 1.0
            and "transductive" in score["kind"]
            and "labels the model saw" in score["caveat"], score)
    V.claim("summary counts every spot into a predicted class",
            sum(res.summary["prediction"]["counts"].values()) == 600,
            res.summary["prediction"]["counts"])
    V.claim("summary labels every model output as model-inferred",
            all("model-inferred" in v
                for v in res.summary["evidence"].values()),
            res.summary["evidence"])
    V.claim("summary carries the measured L2 pair and the tutorial's number",
            res.summary["l2"]["measured"]["accuracy"] == 0.7277
            and res.summary["l2"]["measured"]["macro_f1"] == 0.6056
            and res.summary["l2"]["tutorial"]["accuracy"] == 0.869
            and "labels the model saw"
            in res.summary["l2"]["caveat"], res.summary["l2"])

    record = prov["record"]
    V.claim("the run record says completed and carries no verdict",
            record.get("status") == "completed"
            and record.get("schema") == "statools.run/1"
            and not _walk_no_verdict(record), _walk_no_verdict(record))
    V.claim("record params carry value + rule + evidence for this run",
            record["params"]["n_epochs"]["value"] == 10
            and record["params"]["n_epochs"]["rule"] == "caller"
            and isinstance(record["params"]["n_epochs"]["evidence"]
                           ["last_loss"], float)
            and record["params"]["n_genes"]["rule"]
            .startswith("the L2 driver keeps every gene")
            and record["params"]["radius"]["value"]
            == prov["params"]["radius"], record["params"])
    V.claim("record inputs/outputs are digests with shape and dtype",
            record["inputs"]["x"]["shape"] == [600, 300]
            and len(record["inputs"]["x"]["sha256"]) == 64
            and record["outputs"]["probabilities"]["shape"] == [600, 3]
            and record["outputs"]["predicted"]["shape"] == [600],
            record["outputs"])
    V.claim("the record lists every model output as model_inferred",
            {"probabilities", "predicted", "score"}
            <= set(record["model_inferred"]), record["model_inferred"])
    V.claim("determinism is seed_sensitive with a measured note",
            record["determinism"]["class"] == "seed_sensitive"
            and "0.7277" in record["determinism"]["note"],
            record["determinism"])


def check_refusals(V):
    data, _truth, _labels = fixture()

    bare = {"x": data["x"], "coords": data["coords"]}
    try:
        stamapper(bare, n_epochs=10)
    except ToolError as exc:
        V.claim("no reference and no section labels raises missing_reference",
                exc.code == "missing_reference"
                and "reference=" in exc.fix, (exc.code, exc.fix))
    except Exception as exc:  # noqa: BLE001 - any other failure is the finding
        V.claim("no reference and no section labels raises missing_reference",
                False, f"{type(exc).__name__}: {exc}")
    else:
        V.claim("no reference and no section labels raises missing_reference",
                False, "no error")

    try:
        stamapper({"x": data["x"]}, n_epochs=10)
    except ToolError as exc:
        V.claim("missing coordinates raise missing_spatial",
                exc.code == "missing_spatial", exc.code)
    else:
        V.claim("missing coordinates raise missing_spatial", False, "no error")

    short = {"x": data["x"][:99], "coords": data["coords"][:99],
             "labels": data["labels"][:99]}
    try:
        stamapper(short, n_epochs=10)
    except ToolError as exc:
        V.claim("99 spots raise too_few_spots", exc.code == "too_few_spots",
                exc.code)
    else:
        V.claim("99 spots raise too_few_spots", False, "no error")

    negative = {"x": -data["x"], "coords": data["coords"],
                "labels": data["labels"]}
    try:
        stamapper(negative, n_epochs=10)
    except ToolError as exc:
        V.claim("negative counts raise invalid_data_type",
                exc.code == "invalid_data_type", exc.code)
    else:
        V.claim("negative counts raise invalid_data_type", False, "no error")

    one_gene = {"x": data["x"][:, :1], "coords": data["coords"],
                "labels": data["labels"]}
    try:
        stamapper(one_gene, n_epochs=10)
    except ToolError as exc:
        V.claim("a one-gene matrix raises too_few_hvgs",
                exc.code == "too_few_hvgs", exc.code)
    else:
        V.claim("a one-gene matrix raises too_few_hvgs", False, "no error")

    try:
        stamapper(data, radius=1, n_epochs=10)
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph",
                exc.code == "empty_graph", exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a measured radius",
                isinstance(retry, int) and 1 < retry <= 1000, exc.retry_with)
        if isinstance(retry, int):
            try:
                again = stamapper(data, radius=retry, n_epochs=10)
            except ToolError as second:
                V.claim("re-running with retry_with['radius'] does not raise "
                        "empty_graph", second.code != "empty_graph", second.code)
            else:
                V.claim("re-running with retry_with['radius'] does not raise "
                        "empty_graph", again.predicted.shape == (600,))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a measured radius", False)

    # The reference refusals are cheap: they fail before any device work.
    reference = reference_fixture()
    no_labels = {"x": reference["x"], "genes": reference["genes"]}
    try:
        stamapper(data, reference=no_labels, n_epochs=10)
    except ToolError as exc:
        V.claim("a reference without labels raises missing_labels_key",
                exc.code == "missing_labels_key", exc.code)
    else:
        V.claim("a reference without labels raises missing_labels_key", False,
                "no error")

    disjoint = reference_fixture()
    disjoint["genes"] = [f"other{i}" for i in range(300)]
    try:
        stamapper(data, reference=disjoint, n_epochs=10)
    except ToolError as exc:
        V.claim("disjoint gene panels raise too_few_shared_genes",
                exc.code == "too_few_shared_genes", exc.code)
    else:
        V.claim("disjoint gene panels raise too_few_shared_genes", False,
                "no error")


def check_reference(V):
    data, truth, _labels = fixture()
    reference = reference_fixture()
    labels = np.where(truth == 0, "refA", "refB")
    target = dict(data)
    target["labels"] = labels
    t0 = time.perf_counter()
    res = stamapper(target, reference=reference, n_epochs=10, per_cell=10)
    print(f"  reference e2e: 120 reference cells + 600 spots, "
          f"10 steps in {time.perf_counter() - t0:.2f} s")
    V.claim("the reference's vocabulary is the class vocabulary",
            res.classes.tolist() == ["refA", "refB"], res.classes.tolist())
    V.claim("predictions are over the reference's classes only",
            set(res.predicted.tolist()) <= {"refA", "refB"},
            res.predicted.tolist()[:10])
    V.claim("the summary records the reference and its sentinel",
            res.summary["reference"]["present"] is True
            and res.summary["reference"]["cells"] == 120
            and res.summary["training"]["sentinel_class"] == 2,
            res.summary["reference"])
    V.claim("the transfer is scored on the section's labels",
            res.summary["score"] is not None
            and "reference transfer" in res.summary["score"]["kind"]
            and 0.0 <= res.summary["score"]["accuracy"] <= 1.0,
            res.summary["score"])
    record = res.provenance["record"]
    V.claim("the record names the reference cells and its output digests",
            record["params"]["n_reference"]["value"] == 120
            and record["params"]["classes"]["value"] == ["refA", "refB"]
            and record["inputs"]["reference_x"]["shape"] == [120, 300]
            and record["outputs"]["probabilities"]["shape"] == [600, 2],
            record["params"]["n_reference"])


def check_in_place(V):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, x, coords, obs):
            self.X = x
            self.obs = obs
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}
            self.n_vars = x.shape[1]
            self.var_names = np.array([f"g{i}" for i in range(x.shape[1])])

    data, _truth, labels = fixture()
    x0 = data["x"].copy()
    adata = Fake(data["x"], data["coords"], {"celltype": labels})
    out = stamapper(adata, n_epochs=10, per_cell=10)
    V.claim("the object form writes into the object and returns it", out is adata)
    V.claim("obs['celltype_pred'] and obsm['STAMAPPER'] are written",
            adata.obs["celltype_pred"].shape == (600,)
            and adata.obsm["STAMAPPER"].shape == (600, 3),
            (adata.obs["celltype_pred"].shape,
             adata.obsm["STAMAPPER"].shape))
    V.claim("uns carries the vocabulary, the summary and the provenance",
            adata.uns["STAMAPPER_classes"] == ["A", "B", "C"]
            and adata.uns["STAMAPPER_summary"]["target"]["spots"] == 600
            and adata.uns["statools"]["tool"] == "stamapper")
    V.claim("X is unchanged",
            np.array_equal(adata.X, x0), np.max(np.abs(adata.X - x0)))


def main():
    print("statools.stamapper: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("refusals")
    check_refusals(V)
    print("reference form")
    check_reference(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
