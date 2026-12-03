"""The public contract of ``statools.stascan``: schema, errors, both forms.

The kernels are held against their float64 reference by
``tests/check_stascan.py`` and ``tools/torch_diff_stascan.py``. This check
answers the different question a caller asks: can this be used? The emitted
schema is the signature, each refusal is a ``ToolError`` with a code and a
repair, the same call works on a duck-typed object and on a dict, and the
record says which quantities are model-inferred and carries no verdict.

The fixture is a 10 x 10 lattice of pixel positions on a 400 x 400 image, with
two prior classes, a 32-pixel patch side and one epoch: the tutorial's
protocol is 224 pixels and 200 epochs, but the shapes and the contract are the
same code path and the check stays cheap. The real VGG16 checkpoint, when it
is present in ``.statools/cache``, is the one the run reads; without it the
training claims are skipped rather than compared against a substitute.

    python -m tests.check_stascan_api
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
from statools import describe
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stascan import StascanResult, _default_weights, stascan

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests import SKIP

RANGES = {"crop_size": (4, 200), "n_epochs": (1, 500), "batch_size": (1, 256),
          "lr": (1e-5, 1e-1), "validation_fraction": (0.05, 0.5),
          "image_scale": (1e-4, 100.0)}
ENUMS = {"patch_size": [32, 64, 96, 128, 160, 192, 224]}
TYPES = {"spatial_key": "str", "prior_key": "str | None",
         "crop_size": "int", "patch_size": "int", "n_epochs": "int",
         "batch_size": "int", "lr": "float", "validation_fraction": "float",
         "seed": "int", "split_seed": "int", "image_scale": "float",
         "weights": "str | None"}
# The L2 driver's protocol: the tutorial's crop radius and resize target, the
# driver's 200-epoch budget and batch, the tutorial's SGD lr and seed, and the
# driver's separate split seed.
DEFAULTS = {"spatial_key": "spatial", "prior_key": None, "crop_size": 40,
            "patch_size": 224, "n_epochs": 200, "batch_size": 32, "lr": 1e-3,
            "validation_fraction": 0.2, "seed": 1234, "split_seed": 0,
            "image_scale": 1.0, "weights": None}

WEIGHTS = _default_weights()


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


def fixture():
    """100 pixel positions on a 400 x 400 image, alternating two classes."""
    rng = np.random.RandomState(0)
    image = rng.randint(0, 256, (400, 400, 3), np.uint8)
    gx, gy = np.meshgrid(np.arange(10) * 30.0 + 80,
                         np.arange(10) * 30.0 + 80)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    prior = np.array(["A", "B"] * 50)
    return {"coords": coords, "prior_labels": prior}, image


def _no_verdict(obj):
    if isinstance(obj, dict):
        assert "verdict" not in obj, obj
        for value in obj.values():
            _no_verdict(value)
    elif isinstance(obj, list):
        for value in obj:
            _no_verdict(value)


def check_schema(V):
    spec = describe(stascan)
    sig = inspect.signature(stascan)
    hints = typing.get_type_hints(stascan, include_extras=True)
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
                    f"{DEFAULTS[name]!r}", p["default"] == DEFAULTS[name],
                    p.get("default"))
    V.claim("data and image are required, so the entry never invents them",
            {p["name"]: p for p in emitted}["data"]["required"]
            and {p["name"]: p for p in emitted}["image"]["required"])
    V.claim("there is no n_domains: this tool does not cluster",
            "n_domains" not in sig.parameters)
    V.claim("summary is the docstring's first line and non-empty",
            bool(spec["summary"])
            and spec["summary"] == (stascan.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stascan) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("docstring states what is measured and what is not claimed",
            "Measured facts" in doc and "does not claim" in doc)
    registered = schema("stascan")
    V.claim("the function is registered under its own name",
            registered["id"] == "stascan"
            and registered["module"] == "statools.stascan")
    V.claim("the argument basis travels: crop and split name their sources",
            any(p["name"] == "crop_size" and p.get("basis") for p in emitted)
            and any(p["name"] == "split_seed" and p.get("basis")
                    for p in emitted))


def check_errors(V):
    try:
        ToolError("definitely_not_a_code", "x")
    except ValueError:
        V.claim("an unknown failure code raises ValueError", True)
    else:
        V.claim("an unknown failure code raises ValueError", False)
    err = ToolError("missing_prior", "x", retry_with={"prior_key": "layer"})
    V.claim("a known code carries its retry_with",
            err.code == "missing_prior"
            and err.retry_with == {"prior_key": "layer"}
            and err.as_dict()["retry_with"] == {"prior_key": "layer"})


def _run(data, image, **over):
    # weights is left at its default: the checkpoint the L2 driver searched
    # for is the one this run reads, and the provenance then says "cache".
    params = {"patch_size": 32, "n_epochs": 1, "batch_size": 8}
    params.update(over)
    return stascan(data, image=image, **params)


def check_doctest(V):
    if WEIGHTS is None:
        V.skip("the docstring example runs (the Keras checkpoint is absent)")
        return
    t0 = time.perf_counter()
    result = doctest.testmod(importlib.import_module("statools.stascan"), verbose=False)
    print(f"  doctest: {result.attempted} examples, "
          f"{result.failed} failed in {time.perf_counter() - t0:.2f} s")
    V.claim("the docstring example runs", result.failed == 0, result)


def check_end_to_end(V):
    if WEIGHTS is None:
        V.skip("the dict form trains and returns a result "
               "(the Keras checkpoint is absent)")
        return
    data, image = fixture()
    t0 = time.perf_counter()
    res = _run(data, image)
    secs = time.perf_counter() - t0
    print(f"  e2e: 100 crops of 32x32, 2 classes, 1 epoch in {secs:.2f} s")
    V.claim("returns a StascanResult dataclass",
            isinstance(res, StascanResult), type(res))
    V.claim("labels are one class name per spot and classes are sorted prior "
            "labels",
            res.labels.shape == (100,) and res.labels.dtype.kind == "U"
            and res.classes.tolist() == ["A", "B"], res.classes)
    V.claim("class_index is one 0-based id per spot",
            res.class_index.shape == (100,)
            and np.issubdtype(res.class_index.dtype, np.integer)
            and set(res.class_index.tolist()) <= {0, 1}, res.class_index[:5])
    V.claim("probabilities are (100, 2) float32, finite, one per class",
            res.probabilities.shape == (100, 2)
            and res.probabilities.dtype == np.float32
            and np.isfinite(res.probabilities).all()
            and np.allclose(res.probabilities.sum(axis=1), 1.0, atol=1e-6))
    V.claim("the labels are the argmax of the probabilities",
            np.array_equal(res.class_index,
                           res.probabilities.argmax(axis=1)))

    prov = res.provenance
    rec = prov["record"]
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "stascan"
            and prov.get("version") == statools.__version__,
            (prov.get("tool"), prov.get("version")))
    V.claim("provenance records the resolved parameters, with no n_domains",
            prov["params"]["patch_size"] == 32
            and prov["params"]["n_epochs"] == 1
            and prov["params"]["batch_size"] == 8
            and prov["params"]["seed"] == 1234
            and prov["params"]["split_seed"] == 0
            and prov["params"]["image_scale"] == 1.0
            and prov["params"]["crop_size"] == 40
            and "n_domains" not in prov["params"], prov.get("params"))
    V.claim("provenance records the adapter, the weights and the upstream "
            "commit",
            bool(prov.get("device"))
            and prov["weights"]["source"] == "cache"
            and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("weights")))
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))

    V.claim("the record's params carry value + rule + evidence",
            all("value" in p and "rule" in p for p in rec["params"].values())
            and rec["params"]["crop_size"]["evidence"] == {
                "patch_px": 80, "resized_to": 32}
            and rec["params"]["weights"]["evidence"] == {"kernels": 13},
            rec["params"].get("weights"))
    V.claim("the record distinguishes the protocol's defaults from caller "
            "values",
            "demo1.md:36" in rec["params"]["crop_size"]["rule"]
            and rec["params"]["patch_size"]["rule"].startswith("caller")
            and rec["params"]["n_epochs"]["rule"] == "caller"
            and rec["params"]["batch_size"]["rule"] == "caller"
            and rec["params"]["seed"]["rule"]
            == "the authors' tutorial seed (1234)"
            and rec["params"]["split_seed"]["rule"].startswith(
                "the L2 driver's split")
            and rec["params"]["validation_fraction"]["rule"].startswith(
                "the tutorial's per-class"),
            rec["params"].get("split_seed"))
    V.claim("the record's split evidence counts this run's prior spots",
            rec["params"]["validation_fraction"]["evidence"]["train"] == 80
            and rec["params"]["validation_fraction"]["evidence"][
                "validation"] == 20,
            rec["params"]["validation_fraction"])
    V.claim("the record marks every model output as model-inferred",
            set(rec["model_inferred"]) == {
                "labels", "class_index", "probabilities"},
            rec["model_inferred"])
    V.claim("the record has a determinism class and a status, not a verdict",
            rec["determinism"]["class"] == "seed_sensitive"
            and rec["status"] == "completed" and "verdict" not in rec)
    try:
        _no_verdict(rec)
    except AssertionError:
        V.claim("no nested field is named verdict", False, rec)
    else:
        V.claim("no nested field is named verdict", True)
    V.claim("inputs and outputs carry digests",
            {"image", "coords", "prior_labels"} <= set(rec["inputs"])
            and {"labels", "class_index", "probabilities"}
            <= set(rec["outputs"])
            and all("sha256" in d for d in rec["outputs"].values()))

    summary = res.summary
    V.claim("summary labels the model-inferred quantities",
            all("model-inferred" in summary["evidence"][k]
                for k in ("labels", "class_index", "probabilities")),
            summary["evidence"])
    V.claim("summary reports the tutorial's split and a held-out accuracy",
            summary["n_prior"] == 100 and summary["classes"] == ["A", "B"]
            and summary["split"]["train"] == 80
            and summary["split"]["validation"] == 20
            and summary["validation"]["n"] == 20
            and 0.0 <= summary["validation"]["accuracy"] <= 1.0,
            summary["validation"])
    V.claim("summary's held-out note says it is not an independent benchmark",
            "not an independent benchmark" in summary["validation"]["note"])
    V.claim("summary keeps the epoch trace the object form would lose",
            len(summary["history"]["loss"]) == 1
            and len(summary["history"]["val_accuracy"]) == 1
            and summary["training"]["epochs"] == 1)


def check_frame_repairs(V):
    if WEIGHTS is None:
        V.skip("the frame refusals retry and land "
               "(the Keras checkpoint is absent)")
        return
    data, image = fixture()

    far = {"coords": data["coords"] + np.array([200.0, 200.0]),
           "prior_labels": data["prior_labels"]}
    try:
        _run(far, image, crop_size=20)
    except ToolError as exc:
        V.claim("coordinates past the image raise coordinate_frame_mismatch",
                exc.code == "coordinate_frame_mismatch", exc.code)
        retry = exc.retry_with.get("image_scale")
        V.claim("the retry carries a measured scale below 1",
                isinstance(retry, float) and 0.0 < retry < 1.0, exc.retry_with)
        if isinstance(retry, float):
            try:
                again = _run(far, image, crop_size=20, image_scale=retry)
            except ToolError as second:
                V.claim("re-running with retry_with['image_scale'] lands",
                        second.code != "coordinate_frame_mismatch", second.code)
            else:
                V.claim("re-running with retry_with['image_scale'] lands",
                        again.probabilities.shape == (100, 2))
    else:
        V.claim("coordinates past the image raise coordinate_frame_mismatch",
                False, "no error")
        V.claim("the retry carries a measured scale below 1", False)

    border = {"coords": data["coords"] - np.array([70.0, 70.0]),
              "prior_labels": data["prior_labels"]}
    try:
        _run(border, image)
    except ToolError as exc:
        V.claim("a border spot raises coordinate_frame_mismatch",
                exc.code == "coordinate_frame_mismatch", exc.code)
        retry = exc.retry_with.get("crop_size")
        V.claim("the retry carries the smaller radius that fits",
                isinstance(retry, int) and 1 <= retry < 40, exc.retry_with)
        if isinstance(retry, int):
            try:
                again = _run(border, image, crop_size=retry)
            except ToolError as second:
                V.claim("re-running with retry_with['crop_size'] lands",
                        second.code != "coordinate_frame_mismatch", second.code)
            else:
                V.claim("re-running with retry_with['crop_size'] lands",
                        again.probabilities.shape == (100, 2))
    else:
        V.claim("a border spot raises coordinate_frame_mismatch", False,
                "no error")
        V.claim("the retry carries the smaller radius that fits", False)


def check_input_refusals(V):
    data, image = fixture()

    try:
        stascan(42, image=image)
    except ToolError as exc:
        V.claim("a bare integer raises invalid_data_type",
                exc.code == "invalid_data_type" and "coords" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a bare integer raises invalid_data_type", False)

    try:
        stascan({"prior_labels": data["prior_labels"]}, image=image)
    except ToolError as exc:
        V.claim("a dict without coordinates raises missing_spatial",
                exc.code == "missing_spatial" and "coords" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a dict without coordinates raises missing_spatial", False)

    try:
        _run({"coords": data["coords"][:99],
              "prior_labels": data["prior_labels"][:99]}, image)
    except ToolError as exc:
        V.claim("fewer than 100 spots raises too_few_spots",
                exc.code == "too_few_spots", exc.code)
    else:
        V.claim("fewer than 100 spots raises too_few_spots", False)

    three = np.column_stack([data["coords"], np.zeros(100)])
    try:
        _run({"coords": three, "prior_labels": data["prior_labels"]}, image)
    except ToolError as exc:
        V.claim("a 3-D coordinate frame is refused, not truncated",
                exc.code == "invalid_data_type" and "3-D" in exc.message,
                (exc.code, exc.message))
    else:
        V.claim("a 3-D coordinate frame is refused, not truncated", False)

    try:
        _run({"coords": data["coords"]}, image)
    except ToolError as exc:
        V.claim("a dict without prior labels raises missing_prior",
                exc.code == "missing_prior" and "supervised" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a dict without prior labels raises missing_prior", False)

    try:
        _run({"coords": data["coords"],
              "prior_labels": data["prior_labels"][:60]}, image)
    except ToolError as exc:
        V.claim("a prior list of the wrong length raises invalid_data_type",
                exc.code == "invalid_data_type" and "prior labels" in exc.message,
                (exc.code, exc.message))
    else:
        V.claim("a prior list of the wrong length raises invalid_data_type",
                False)

    try:
        _run(data, np.zeros((400, 400), np.uint8))
    except ToolError as exc:
        V.claim("a grayscale image is refused, not broadcast",
                exc.code == "invalid_data_type" and "grayscale" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("a grayscale image is refused, not broadcast", False)

    try:
        _run(data, np.full((400, 400, 3), 2.0, np.float32))
    except ToolError as exc:
        V.claim("a float image outside [0, 1] is refused",
                exc.code == "invalid_data_type" and "outside [0, 1]"
                in exc.message, (exc.code, exc.message))
    else:
        V.claim("a float image outside [0, 1] is refused", False)

    try:
        _run(data, image, crop_size=3)
    except ToolError as exc:
        V.claim("a crop radius outside the schema's window is refused "
                "before any device work",
                exc.code == "invalid_data_type"
                and exc.retry_with == {"crop_size": 40},
                (exc.code, exc.retry_with))
    else:
        V.claim("a crop radius outside the schema's window is refused "
                "before any device work", False)

    try:
        _run(data, image, patch_size=48)
    except ToolError as exc:
        V.claim("a patch side the kernel cannot halve is refused",
                exc.code == "invalid_data_type"
                and exc.retry_with == {"patch_size": 224},
                (exc.code, exc.retry_with))
    else:
        V.claim("a patch side the kernel cannot halve is refused", False)

    try:
        _run(data, image, image_scale=0.0)
    except ToolError as exc:
        V.claim("a non-positive image_scale raises coordinate_frame_mismatch",
                exc.code == "coordinate_frame_mismatch"
                and exc.retry_with == {"image_scale": 1.0},
                (exc.code, exc.retry_with))
    else:
        V.claim("a non-positive image_scale raises coordinate_frame_mismatch",
                False)

    # No device is constructed before _weights_path, so this refusal is cheap.
    try:
        _run(data, image, weights="/nonexistent/vgg16.h5")
    except ToolError as exc:
        V.claim("a missing checkpoint raises missing_vgg16_weights",
                exc.code == "missing_vgg16_weights"
                and "statools[keras]" in exc.fix, (exc.code, exc.fix))
    else:
        V.claim("a missing checkpoint raises missing_vgg16_weights", False)


def check_in_place(V):
    if WEIGHTS is None:
        V.skip("the object form writes in place "
               "(the Keras checkpoint is absent)")
        return

    class Fake:
        """Only the four attributes the contract names; no anndata import."""

        def __init__(self, coords, labels):
            self.X = np.zeros((coords.shape[0], 1), np.float32)
            self.obs = {"prior": labels}
            self.obsm = {"spatial": coords}
            self.layers = {}
            self.uns = {}

    data, image = fixture()
    adata = Fake(data["coords"], data["prior_labels"])
    x_before = adata.X.copy()
    out = _run(adata, image, prior_key="prior")
    V.claim("the object form writes into the object and returns it",
            out is adata)
    V.claim("obs carries the label and the class index",
            np.asarray(adata.obs["stascan_label"]).shape == (100,)
            and np.asarray(adata.obs["stascan_class"]).shape == (100,)
            and set(np.asarray(adata.obs["stascan_class"]).tolist()) <= {0, 1})
    V.claim("obsm carries the probabilities",
            adata.obsm["STASCAN_probabilities"].shape == (100, 2))
    V.claim("the object's X is not overwritten",
            np.array_equal(adata.X, x_before))
    V.claim("uns carries the summary and the provenance",
            adata.uns["STASCAN_summary"]["validation"]["n"] == 20
            and adata.uns["statools"]["tool"] == "stascan"
            and adata.uns["statools"]["params"]["patch_size"] == 32)


def main():
    print("statools.stascan: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("doctest")
    check_doctest(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("pixel-frame repairs")
    check_frame_repairs(V)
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
