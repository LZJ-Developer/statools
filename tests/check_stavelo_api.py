"""The public contract of ``statools.stavelo``: schema, errors, both input forms.

``check_stagate_api`` is the shape every tool's API check copies, and the claims
here are the same kind: the emitted schema is the signature (a drifted schema is
worse than none), a failure is a ``ToolError`` an agent can act on, and one call
works on a duck-typed object and on a dict of arrays.

The model itself is not diffed here -- ``check_stavelo`` holds the kernel's
gradients against their float64 reference. This check answers "can a caller use
it": the two layers are read from either form, the velocity and the rate triple
have the right shapes and are finite, the gene filter and the graph are recorded
with this run's numbers, and the documented repair paths (``empty_graph``'s
retry radius, the missing-layer refusal naming what it needs) actually work.

    python -m tests.check_stavelo_api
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
from statools.stavelo import StaveloResult, stavelo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

# The published parameter window; the emitted schema must carry exactly this.
RANGES = {"n_hvg": (100, 10000), "min_shared_counts": (1, 100),
          "radius": (1.0, 2000.0), "n_epochs": (10, 5000), "lr": (1e-5, 1.0)}
TYPES = {"spatial_key": "str", "n_hvg": "int", "min_shared_counts": "int",
         "radius": "float", "n_epochs": "int", "lr": "float", "seed": "int"}
DEFAULTS = {"spatial_key": "spatial", "n_hvg": 1000, "min_shared_counts": 2,
            "radius": 150.0, "n_epochs": 1000, "lr": 1e-3, "seed": 1234}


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


def fixture(seed=0, n=120, g=300, step=100.0):
    """A lattice of spots with spliced/unspliced counts that share genes."""
    rng = np.random.RandomState(seed)
    gx, gy = np.meshgrid(np.arange(12) * step, np.arange(10) * step)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
    spliced = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    unspliced = rng.poisson(1.5, size=(n, g)).astype(np.float32)
    spliced[:, :30] += 3.0
    return {"spliced": spliced, "unspliced": unspliced, "coords": coords}


def check_schema(V):
    spec = describe(stavelo)
    sig = inspect.signature(stavelo)
    hints = typing.get_type_hints(stavelo, include_extras=True)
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
        if name == "data":
            continue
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
        if name in DEFAULTS:
            V.claim(f"  {name}: default is {DEFAULTS[name]!r}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    V.claim("this tool does not cluster, so the schema has no n_domains",
            "n_domains" not in [p["name"] for p in emitted])
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stavelo.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stavelo) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring says what is not claimed",
            "does not claim" in doc)
    registered = schema("stavelo")
    V.claim("the function is registered under its own name",
            registered["id"] == "stavelo"
            and registered["module"] == "statools.stavelo",
            registered["module"])


def check_errors(V):
    try:
        ToolError("definitely_not_a_code", "x")
    except ValueError:
        V.claim("an unknown failure code raises ValueError", True)
    else:
        V.claim("an unknown failure code raises ValueError", False)
    err = ToolError("empty_graph", "x", retry_with={"radius": 7.0})
    V.claim("a known code carries its retry_with",
            err.code == "empty_graph" and err.retry_with == {"radius": 7.0}
            and err.as_dict()["retry_with"] == {"radius": 7.0})


def check_end_to_end(V):
    data = fixture()
    t0 = time.perf_counter()
    res = stavelo(data, n_epochs=10, n_hvg=500)
    secs = time.perf_counter() - t0
    n, k = 120, data["spliced"].shape[1]
    print(f"  e2e: {n} spots, {k} genes, 10 epochs in {secs:.2f} s")

    V.claim("returns a StaveloResult dataclass", isinstance(res, StaveloResult))
    V.claim(f"velocity is ({n}, {k}) and finite",
            res.velocity.shape == (n, k) and np.isfinite(res.velocity).all()
            and res.velocity.dtype == np.float32, res.velocity.shape)
    V.claim(f"rates is ({n}, {3 * k}) with the alpha|beta|gamma blocks",
            res.rates.shape == (n, 3 * k) and np.isfinite(res.rates).all(),
            res.rates.shape)
    V.claim("every rate is positive (softplus + 1e-6)",
            float(res.rates.min()) > 0.0, float(res.rates.min()))
    V.claim("latent is (120, 30)",
            res.latent.shape == (n, 30) and np.isfinite(res.latent).all(),
            res.latent.shape)
    V.claim("the velocity is beta*u - gamma*s recomputed from the result",
            np.allclose(res.velocity,
                        res.rates[:, k:2 * k] * res.unspliced
                        - res.rates[:, 2 * k:] * res.spliced, atol=1e-4),
            float(np.abs(res.velocity
                         - (res.rates[:, k:2 * k] * res.unspliced
                            - res.rates[:, 2 * k:] * res.spliced)).max()))
    V.claim("gene_index maps the model's columns back to the input",
            res.gene_index.shape == (k,) and res.gene_index.max() < k
            and res.spliced.shape == (n, k))

    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stavelo"
            and prov.get("version") == statools.__version__, prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov.get("seed") == 1234 and prov["params"]["n_epochs"] == 10
            and prov["params"]["n_hvg"] == k
            and prov["params"]["min_shared_counts"] == 2
            and prov["params"]["radius"] == 150.0, prov.get("params"))
    V.claim("provenance records the adapter and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats: edges > 0, median degree inside [2, 30]",
            graph.get("edges", 0) > 0 and 2 <= graph.get("median_degree", 0) <= 30,
            graph)
    V.claim("graph stats separate the edges from their self-loops",
            graph["edges"] - graph["edges_without_loops"] == n, graph)
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0)

    rec = prov["record"]
    V.claim("the record names the tool and the run state",
            rec["tool"] == "stavelo" and rec["status"] == "completed")
    V.claim("every recorded parameter has a value and a rule",
            all("value" in p and "rule" in p for p in rec["params"].values()),
            [k for k, p in rec["params"].items() if "rule" not in p])
    V.claim("the radius's rule names the tutorial's cutoff",
            rec["params"]["radius"]["rule"]
            == "the tutorial's rad_cutoff=150 on Visium pixels",
            rec["params"]["radius"])
    V.claim("the radius's evidence is this run's measured graph",
            rec["params"]["radius"]["evidence"]["edges"] == graph["edges"],
            rec["params"]["radius"])
    V.claim("the epochs' evidence is this run's losses and fit",
            "loss_first" in rec["params"]["n_epochs"]["evidence"]
            and "cos_ds" in rec["params"]["n_epochs"]["evidence"],
            rec["params"]["n_epochs"])
    V.claim("n_hvg carries the genes that survived the shared-count filter",
            rec["params"]["n_hvg"]["evidence"]["genes_passing_min_shared"] == k,
            rec["params"]["n_hvg"])
    V.claim("the record's model block is the authors' configuration",
            rec["params"]["model"]["value"]["hidden"] == [512, 30, 512]
            and rec["params"]["model"]["value"]["loss"] == "cosine",
            rec["params"]["model"])
    V.claim("the record names every model output as model-inferred",
            sorted(rec["model_inferred"]) == ["latent", "rates", "velocity"],
            rec["model_inferred"])
    V.claim("the record states the determinism class and its note",
            rec["determinism"]["class"] == "seed_sensitive"
            and "RandomState(seed)" in rec["determinism"]["note"],
            rec["determinism"])
    V.claim("the record carries input and output digests",
            rec["inputs"]["spliced"]["sha256"] != rec["inputs"]["unspliced"]["sha256"]
            and set(rec["outputs"]) == {"velocity", "rates", "latent"},
            list(rec["outputs"]))
    V.claim("the record has no verdict field, at any depth", _no_verdict(rec))

    labels = res.summary["evidence"]
    V.claim("summary['evidence'] labels the velocity as model-inferred",
            "model-inferred" in labels["velocity"]
            and "model-inferred" in labels["rates"]
            and "model-inferred" in labels["latent"], labels)
    V.claim("summary['evidence'] labels the moments as measured, not inferred",
            "measured from the input" in labels["observed_moments"])
    V.claim("summary['evidence'] says the downstream is not computed",
            labels["downstream"].startswith("not computed"))
    V.claim("the fit is reported with its caveat",
            "cos_ds" in res.summary["fit"] and "not an independent accuracy"
            in res.summary["fit"]["note"], res.summary["fit"])
    V.claim("the gene filter is reported with the rule that produced it",
            res.summary["gene_filter"]["genes_selected"] == k
            and "spots where both layers are positive"
            in res.summary["gene_filter"]["rule"]
            and "unlogged" in res.summary["gene_filter"]["rule"],
            res.summary["gene_filter"])

    # The record publishes "a same-seed repeat is bit-exact", so the claim is
    # checked rather than asserted: two more runs at the tracer budget.
    again = stavelo(data, n_epochs=10, n_hvg=500)
    other = stavelo(data, n_epochs=10, n_hvg=500, seed=7)
    V.claim("a same-seed repeat is bit-exact, as the record's note says",
            np.array_equal(res.velocity, again.velocity)
            and np.array_equal(res.rates, again.rates)
            and np.array_equal(res.latent, again.latent))
    V.claim("another seed refits, so the result is seed-sensitive",
            not np.array_equal(res.velocity, other.velocity))


def _no_verdict(obj):
    if isinstance(obj, dict):
        if "verdict" in obj:
            return False
        return all(_no_verdict(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_verdict(v) for v in obj)
    return True


def check_refusals(V):
    data = fixture()

    for drop in ("spliced", "unspliced"):
        broken = {k: v for k, v in data.items() if k != drop}
        try:
            stavelo(broken, n_epochs=10)
        except ToolError as exc:
            V.claim(f"a dict without {drop!r} raises missing_velocity_layers",
                    exc.code == "missing_velocity_layers", exc.code)
            V.claim(f"  the refusal names {drop!r} and the other layer",
                    f"'{drop}'" in exc.message and "'spliced'" in exc.message
                    and "'unspliced'" in exc.message, exc.message)
        except Exception as exc:  # noqa: BLE001 - any other failure is the finding
            V.claim(f"a dict without {drop!r} raises missing_velocity_layers",
                    False, f"{type(exc).__name__}: {exc}")
        else:
            V.claim(f"a dict without {drop!r} raises missing_velocity_layers",
                    False, "no error")

    class _NoLayers:
        def __init__(self, d):
            self.X = d["spliced"]
            self.obs = {}
            self.obsm = {"spatial": d["coords"]}
            self.layers = {"spliced": d["spliced"]}
            self.uns = {}

    try:
        stavelo(_NoLayers(data), n_epochs=10)
    except ToolError as exc:
        V.claim("the object form refuses a missing layer the same way",
                exc.code == "missing_velocity_layers"
                and "'unspliced'" in exc.message, (exc.code, exc.message))
    else:
        V.claim("the object form refuses a missing layer the same way", False)

    short = {"spliced": data["spliced"][:60], "unspliced": data["unspliced"][:60],
             "coords": data["coords"][:60]}
    try:
        stavelo(short, n_epochs=10)
    except ToolError as exc:
        V.claim("60 spots raise too_few_spots and name the floor",
                exc.code == "too_few_spots" and "100" in exc.message, exc.code)
    else:
        V.claim("60 spots raise too_few_spots and name the floor", False,
                "no error")

    try:
        stavelo(dict(data, unspliced=data["unspliced"][:, :-1]), n_epochs=10)
    except ToolError as exc:
        V.claim("layers of different widths are refused, not truncated",
                exc.code == "invalid_data_type" and "one gene axis" in exc.message,
                (exc.code, exc.message))
    else:
        V.claim("layers of different widths are refused, not truncated", False,
                "no error")

    try:
        stavelo(data, radius=0.0, n_epochs=10)
    except ToolError as exc:
        V.claim("a non-positive radius raises implausible_radius with a retry",
                exc.code == "implausible_radius"
                and exc.retry_with == {"radius": 150.0}, (exc.code, exc.retry_with))
    else:
        V.claim("a non-positive radius raises implausible_radius with a retry",
                False, "no error")

    try:
        stavelo(data, radius=1.0, n_epochs=10)
    except ToolError as exc:
        V.claim("a too-small radius raises empty_graph",
                exc.code == "empty_graph", exc.code)
        retry = exc.retry_with.get("radius")
        V.claim("empty_graph's retry_with carries a measured radius",
                isinstance(retry, float) and retry > 1.0, exc.retry_with)
        if isinstance(retry, float):
            try:
                again = stavelo(data, radius=retry, n_epochs=10)
            except ToolError as second:
                V.claim("re-running with retry_with['radius'] does not raise "
                        "empty_graph", second.code != "empty_graph", second.code)
            else:
                V.claim("re-running with retry_with['radius'] does not raise "
                        "empty_graph",
                        again.velocity.shape == (120, 300))
    else:
        V.claim("a too-small radius raises empty_graph", False, "no error")
        V.claim("empty_graph's retry_with carries a measured radius", False)


def check_in_place(V):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, spliced, unspliced, coords):
            self.X = np.zeros_like(spliced)          # deliberately not the input
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.layers = {"spliced": spliced, "unspliced": unspliced}
            self.uns = {}
            self.n_vars = int(spliced.shape[1])
            self.var_names = np.array([f"g{i}" for i in range(spliced.shape[1])],
                                      object)

    rng = np.random.RandomState(1)
    gx, gy = np.meshgrid(np.arange(15) * 100.0, np.arange(12) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    spliced = rng.poisson(2.0, size=(180, 600)).astype(np.float32)
    unspliced = rng.poisson(1.5, size=(180, 600)).astype(np.float32)
    adata = Fake(spliced, unspliced, coords)
    out = stavelo(adata, n_epochs=10, n_hvg=500)

    V.claim("the object form writes into the object and returns it", out is adata)
    V.claim("obsm['STAVelo_latent'] and obsm['STAVelo_rates'] are written",
            adata.obsm["STAVelo_latent"].shape == (180, 30)
            and adata.obsm["STAVelo_rates"].shape == (180, 1500),
            (adata.obsm["STAVelo_latent"].shape,
             adata.obsm["STAVelo_rates"].shape))
    layer = adata.layers["STAVelo_velocity"]
    # 500 of 600 genes are selected, so the uncovered columns are NaN and the
    # layer keeps the input's width instead of silently misaligning genes.
    V.claim("layers['STAVelo_velocity'] keeps the input width and marks the "
            "rest NaN",
            layer.shape == (180, 600) and int(np.isnan(layer).all(axis=0).sum()) == 100,
            layer.shape)
    V.claim("the written genes are labels, one per rate column",
            len(adata.uns["STAVelo_genes"]) == 500
            and all(isinstance(g, str) for g in adata.uns["STAVelo_genes"]),
            adata.uns["STAVelo_genes"][:3])
    V.claim("X and the input layers are not overwritten",
            not adata.X.any()
            and np.array_equal(adata.layers["spliced"], spliced)
            and np.array_equal(adata.layers["unspliced"], unspliced))
    V.claim("uns['STAVelo_summary'] and uns['statools'] are written",
            adata.uns["STAVelo_summary"]["n_gene"] == 500
            and adata.uns["statools"]["tool"] == "stavelo")


def main():
    print("statools.stavelo: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("refusals and their repairs")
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
