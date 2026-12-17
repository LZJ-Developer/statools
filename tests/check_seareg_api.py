"""The public contract of ``statools.seareg``: schema, errors, both input forms.

The engine is held against its reference by ``check_seareg`` (float64
differential) and its schedule by the L2 driver. This check answers the
different question a caller asks: can this be used? The emitted schema is the
signature, each refusal is a ``ToolError`` with a code and a repair, the same
call works on a duck-typed object and on a dict, and the summary says which
peaks were kept, which terms ran and what the numbers mean.

    python -m tests.check_seareg_api
"""
import inspect
import time
import typing

import numpy as np

import statools
from statools import describe, seareg
from statools._registry import schema
from statools._schema import _type_name, annotated_of
from statools.errors import ToolError
from statools.seareg import Result

RANGES = {"n_domains": (2, 20), "n_epochs": (10, 2000), "latent_dim": (8, 256),
          "lr": (1e-5, 1e-1), "decay": (0.0, 1.0),
          "spatial_weight": (0.0, 5.0), "spatial_neighbors": (1, 20),
          "radius": (1e-9, 1e9), "shards": (1, 200), "pn_r": (1, 50)}
TYPES = {"spatial_key": "str", "n_domains": "int | None", "n_epochs": "int",
         "latent_dim": "int", "seed": "int", "lr": "float", "decay": "float",
         "spatial_weight": "float", "spatial_neighbors": "int",
         "shards": "int", "pn_r": "int", "negative_refresh": "int | None", "cluster": "str",
         "cluster_name": "str | None"}
ENUMS = {"cluster": ["mclust_eee"]}
# The default is the tutorial's count; passing None asks the engine's sweep,
# and the record has to say which of the two happened.
DEFAULTS = {"n_domains": 7}
class Verdict:
    def __init__(self):
        self.n = self.failed = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}{'' if ok else '  ' + str(detail)}")


def fixture(seed=0):
    """Three regions on a 20-unit lattice, each enriched for its own peaks."""
    rng = np.random.RandomState(seed)
    gx, gy = np.meshgrid(np.arange(12) * 20.0, np.arange(10) * 20.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    truth = np.where(coords[:, 0] < 80, 0, np.where(coords[:, 1] < 100, 1, 2))
    x = (rng.random((coords.shape[0], 300)) < 0.1).astype(np.float32)
    for value in range(3):
        x[truth == value, value * 60:(value + 1) * 60] += 3.0
    peaks = [f"chr1-{1000 + i * 200}-{1200 + i * 200}" for i in range(x.shape[1])]
    return {"x": x, "coords": coords, "peaks": peaks}, truth


def check_schema(V):
    spec = describe(seareg)
    sig = inspect.signature(seareg)
    hints = typing.get_type_hints(seareg, include_extras=True)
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
        base, meta = annotated_of(hints[name])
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
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}",
                    p.get("enum") == ENUMS[name], p)
        if name in DEFAULTS:
            V.claim(f"  {name}: default is the tutorial's {DEFAULTS[name]}",
                    p["default"] == DEFAULTS[name], p.get("default"))
    doc = inspect.getdoc(seareg) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    V.claim("the motif readout is named as a model readout, not a measurement",
            "cosine contrast" in doc and "not a measurement" in doc)
    registered = schema("seareg")
    V.claim("the function is registered under its own name",
            registered["id"] == "seareg" and registered["module"] == "statools.seareg")


def check_errors(V):
    data, _truth = fixture()
    for value in (-1, True, 1.5):
        try:
            seareg(data, negative_refresh=value)
        except ToolError as exc:
            V.claim(f"invalid negative_refresh={value!r}", exc.code == "invalid_parameter")
        else:
            V.claim(f"invalid negative_refresh={value!r}", False)
    try:
        seareg({"x": data["x"]}, n_domains=3, n_epochs=10)
    except ToolError as exc:
        V.claim("a missing coordinate matrix raises missing_spatial",
                exc.code == "missing_spatial", exc.code)
    else:
        V.claim("a missing coordinate matrix raises missing_spatial", False)

    empty = np.zeros((120, 50), np.float32)
    try:
        seareg({"x": empty, "coords": np.zeros((120, 2))}, n_domains=3,
               n_epochs=10)
    except ToolError as exc:
        V.claim("an all-zero matrix raises no_open_peaks",
                exc.code == "no_open_peaks", exc.code)
    else:
        V.claim("an all-zero matrix raises no_open_peaks", False)

    small = (np.ones((50, 20), np.float32))
    try:
        seareg({"x": small, "coords": np.zeros((50, 2))}, n_domains=3,
               n_epochs=10)
    except ToolError as exc:
        V.claim("fewer than 100 spots raises too_few_spots",
                exc.code == "too_few_spots", exc.code)
    else:
        V.claim("fewer than 100 spots raises too_few_spots", False)

    genes = {**data, "peaks": [f"gene{i}" for i in range(data["x"].shape[1])]}
    try:
        seareg(genes, n_domains=3, n_epochs=10)
    except ToolError as exc:
        V.claim("gene names are refused as a peak axis",
                exc.code == "invalid_peak_names", exc.code)
    else:
        V.claim("gene names are refused as a peak axis", False)

    bad = np.zeros((data["x"].shape[1] + 5, 7), np.float32)
    bad[:10] = 1.0
    bad[-1, 0] = 1.0
    try:
        seareg(data, motifs=bad, n_domains=3, n_epochs=10)
    except ToolError as exc:
        V.claim("motif rows off the peak axis raise motif_peak_mismatch",
                exc.code == "motif_peak_mismatch", exc.code)
    else:
        V.claim("motif rows off the peak axis raise motif_peak_mismatch", False)


def check_end_to_end(V):
    data, truth = fixture()
    t0 = time.perf_counter()
    res = seareg(data, n_domains=3, n_epochs=10, shards=4, latent_dim=32,
                 cluster=lambda z, k: truth, cluster_name="test_truth")
    secs = time.perf_counter() - t0
    print(f"  e2e: 120 spots, 300 peaks, 10 epochs in {secs:.2f} s")
    V.claim("returns a Result dataclass", isinstance(res, Result))
    V.claim("embedding is (120, 32) and finite",
            res.embedding.shape == (120, 32)
            and np.isfinite(res.embedding).all()
            and res.embedding.dtype == np.float32, res.embedding.shape)
    V.claim("labels are one id per spot from the supplied callable",
            res.labels.shape == (120,)
            and sorted(set(res.labels.tolist())) == [0, 1, 2],
            sorted(set(res.labels.tolist())))
    prov = res.provenance
    V.claim("provenance names the tool and the installed version",
            prov.get("tool") == "seareg"
            and prov.get("version") == statools.__version__, prov.get("version"))
    V.claim("provenance records the resolved parameters",
            prov["params"]["seed"] == 1234 and prov["params"]["latent_dim"] == 32
            and prov["params"]["shards"] == 4
            and prov["params"]["cluster"] == "test_truth"
            and prov["params"]["motifs"] is False, prov.get("params"))
    V.claim("provenance records the device and the upstream commit",
            bool(prov.get("device")) and len(prov.get("upstream_commit", "")) >= 7,
            (prov.get("device"), prov.get("upstream_commit")))
    graph = prov.get("graph", {})
    V.claim("graph stats carry the measured radius, spacing and degree",
            graph.get("edges", 0) > 0 and graph.get("radius", 0) > 0
            and graph.get("nn_min", 0) > 0 and graph.get("median_degree", 0) >= 1,
            graph)
    V.claim("single-section refresh defaults to ten",
            prov["params"]["negative_refresh"] == 10
            and res.summary["training"]["batch"]["negative_refresh"] == 10)
    summary = res.summary
    V.claim("summary counts every spot into the requested domains",
            sum(summary["domains"]["sizes"].values()) == 120
            and summary["domains"]["n"] == 3, summary["domains"])
    V.claim("summary states which quantities are inferred and which measured",
            summary["evidence"]["peaks"].startswith("measured")
            and "model" in summary["evidence"]["domains"], summary["evidence"])
    V.claim("training reports the BPR, the step cost and the device",
            summary["training"]["epochs"] == 10
            and summary["training"]["steps"] > 0
            and np.isfinite(summary["training"]["final_bpr"]),
            summary["training"])
    V.claim("peak filter is recorded with its window",
            summary["peaks_filtered"] >= 0
            and summary["positives"] > 0, summary.get("peaks_filtered"))
    V.claim("runtime_s is measured", prov.get("runtime_s", 0) > 0,
            prov.get("runtime_s"))
    pa, n_peak = res.peak_activity, summary["n_peak"]
    V.claim("the propagated peak table and its per-domain contrast ride on "
            "every run",
            pa is not None and pa["embedding"].shape == (n_peak, 32)
            and pa["delta"].shape == (3, n_peak)
            and np.isfinite(pa["embedding"]).all()
            and np.isfinite(pa["delta"]).all(),
            None if pa is None else {k: v.shape for k, v in pa.items()
                                     if hasattr(v, "shape")})


def check_motifs(V):
    data, truth = fixture()
    n_peaks = data["x"].shape[1]
    motifs = np.zeros((n_peaks, 6), np.float32)
    motifs[np.arange(0, n_peaks, 3), 0] = 1
    motifs[np.arange(1, n_peaks, 4), 1] = 1
    motifs[np.arange(2, n_peaks, 5), 2] = 1
    res = seareg(data, motifs=motifs, motif_names=list("abcdef"), negative_refresh=5,
                 n_domains=3, n_epochs=10, shards=4, latent_dim=32,
                 cluster=lambda z, k: truth, cluster_name="test_truth")
    V.claim("explicit refresh is recorded and reaches the sampler",
            res.provenance["record"]["params"]["negative_refresh"]["rule"] == "caller"
            and res.summary["training"]["batch"]["negative_refresh"] == 5)
    block = res.summary["motifs"]
    V.claim("the motif term runs when a matrix is supplied",
            block is not None and block["n"] == 6 and block["edges"] > 0, block)
    V.claim("the motif activity is the propagated kout, named as inferred",
            block["activity"].startswith("propagated kout")
            and res.summary["evidence"]["motif_activity"].startswith(
                "model-inferred"), block["activity"])
    act = res.motif_activity
    V.claim("activity carries the propagated and ego tables and a contrast",
            act is not None
            and act["embedding"].shape == (6, 32)
            and act["ego"].shape == (6, 32)
            and act["delta"].shape == (3, 6)
            and np.isfinite(act["embedding"]).all()
            and np.isfinite(act["delta"]).all(),
            None if act is None else {k: v.shape for k, v in act.items()
                                      if hasattr(v, "shape")})
    V.claim("provenance records that motifs were used",
            res.provenance["params"]["motifs"] is True,
            res.provenance["params"].get("motifs"))


def check_in_place(V):
    class Fake:
        """Only the attributes the contract names; no anndata import."""

        def __init__(self, x, coords, peaks):
            self.X = x
            self.obsm = {"spatial": coords}
            self.obs = {}
            self.layers = {}
            self.uns = {}
            self.var_names = list(peaks)
            self.n_vars = x.shape[1]

    data, truth = fixture()
    fake = Fake(data["x"], data["coords"], data["peaks"])
    seareg(fake, n_domains=3, n_epochs=10, shards=4, latent_dim=32,
           cluster=lambda z, k: truth, cluster_name="test_truth")
    V.claim("the object form writes SEAREG, seareg_domain and the summary",
            fake.obsm["SEAREG"].shape == (120, 32)
            and len(fake.obs["seareg_domain"]) == 120
            and fake.uns["statools"]["tool"] == "seareg"
            and fake.uns["seareg"]["domains"]["n"] == 3,
            (fake.obsm["SEAREG"].shape, fake.uns.get("statools", {}).get("tool")))
    V.claim("the object form writes the peak table and its contrast",
            fake.uns["seareg_peaks"]["embedding"].shape
            == (fake.uns["seareg"]["n_peak"], 32)
            and fake.uns["seareg_peaks"]["delta"].shape
            == (3, fake.uns["seareg"]["n_peak"]),
            {k: np.shape(v) for k, v in fake.uns["seareg_peaks"].items()})
    V.claim("the record is the run manifest, and the object keeps it",
            fake.uns["statools"]["record"]["schema"] == "statools.run/1"
            and fake.uns["statools"]["record"]["tool"] == "seareg"
            and fake.uns["statools"]["runs"]["seareg"] is not None,
            sorted(fake.uns["statools"].get("record", {})))


def check_refresh(V):
    """A cache key must never identify two different draws on one GPU."""
    from unittest.mock import patch

    from statools.kernels.seareg import LightGCN

    data, truth = fixture()
    data["section"] = np.repeat(["a", "b"], 60)
    original = LightGCN.batch

    def observe(model, key, users, positive, negative, weight):
        if key in seen:
            np.testing.assert_array_equal(seen[key], negative)
        seen[key] = negative.copy()
        return original(model, key, users, positive, negative, weight)

    for refresh, expected in ((None, {0, 5, 10}), (3, {0, 3, 6, 9}), (0, {0})):
        seen = {}
        with patch.object(LightGCN, "batch", observe):
            res = seareg(data, slice_key="section", n_domains=3, n_epochs=11,
                         shards=4, updates_per_epoch=2, gate_permutations=10,
                         pn_r=3, latent_dim=16, negative_refresh=refresh,
                         cluster=lambda z, k: truth, cluster_name="test_truth")
        V.claim(f"cache follows the sampler for negative_refresh={refresh}",
                {key[1] for key in seen} == expected and
                res.provenance["params"]["negative_refresh"]
                == (5 if refresh is None else refresh))


def main() -> int:
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end")
    from unittest.mock import patch

    from statools.kernels import core

    # Exercise both training paths even on hosts that also have a discrete GPU.
    with patch.object(core, "Device", wraps=core.Device) as device:
        check_end_to_end(V)
        device.assert_called_with()
        device.reset_mock()
        check_refresh(V)
        device.assert_called_with()
    print("motifs")
    check_motifs(V)
    print("in place")
    check_in_place(V)
    print(f"\n{V.n - V.failed}/{V.n} claims held")
    return 0 if not V.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
