"""The public contract of ``statools.stalocator``: schema, forms, failures.

``check_stagate_api`` pins the shape the other entry points copy; this pins the
one place stalocator differs -- it takes a *pair* of inputs, so the gene join,
the coordinate frame and the landmark readout each have their own failure and
their own repair. The two model halves are held against float64 references in
``check_stalocator`` / ``check_stalocator_site``; nothing here re-derives them.

    python -m tests.check_stalocator_api
"""
import inspect
import typing

import numpy as np

import statools
from statools import describe, stalocator
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stalocator import Result

RANGES = {"n_genes": (500, 20000), "n_pcs": (2, 100), "latent_dim": (2, 64),
          "n_epochs": (100, 100000), "batch_size": (16, 4096),
          "sf_coord": (1.0, None), "rad_cutoff": (0.0, None)}
TYPES = {"spatial_key": "str", "group_key": "str | None",
         "landmark_key": "str | None", "landmark_value": "str | None",
         "n_genes": "int", "n_pcs": "int", "latent_dim": "int",
         "n_epochs": "int", "cut_steps": "float", "batch_size": "int",
         "sf_coord": "float | None", "rad_cutoff": "float | None",
         "seed": "int"}


class Verdict:
    def __init__(self):
        self.n = self.failed = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}"
              f"{'' if ok else '  ' + str(detail)}")


class Frame:
    """A duck-typed AnnData: obs/obsm/var_names/uns, nothing else needed."""

    def __init__(self, x, genes, coords=None, **columns):
        self.X = x
        self.var_names = list(genes)
        self.obs = {k: np.asarray(v) for k, v in columns.items()}
        self.obsm = {} if coords is None else {"spatial": coords}
        self.uns = {}


def fixture(seed=0, n_ref=140, n_sec=160, genes=300, shift=0):
    """Two related blobs: the reference carries a subpopulation the section has not."""
    rng = np.random.RandomState(seed)
    names = np.array([f"G{i}" for i in range(genes)])
    coords = rng.uniform(0.0, 1000.0, size=(n_sec, 2))
    sec = rng.poisson(3.0, size=(n_sec, genes)).astype(np.float32)
    ref = rng.poisson(3.0, size=(n_ref, genes)).astype(np.float32)
    ref[:, 30:60] += 4.0 * (np.arange(n_ref) % 2)[:, None]
    groups = np.where(np.arange(n_ref) % 2 == 0, "a", "b")
    landmark = np.zeros(n_sec, bool)
    landmark[: n_sec // 5] = True
    ref = Frame(ref, names[shift: shift + genes], groups=groups)
    sec = Frame(sec, names[shift: shift + genes], coords=coords,
                layer=np.where(landmark, "LM", "rest"))
    return ref, sec, landmark


def check_schema(V):
    spec = describe(stalocator)
    sig = inspect.signature(stalocator)
    hints = typing.get_type_hints(stalocator, include_extras=True)
    emitted = spec["params"]

    V.claim("schema emits every parameter, in signature order",
            [p["name"] for p in emitted] == list(sig.parameters),
            [p["name"] for p in emitted])
    for p, (name, sp) in zip(emitted, sig.parameters.items()):
        V.claim(f"  {name}: default and required flag match the signature",
                p["default"] == (None if sp.default is inspect.Parameter.empty
                                 else sp.default)
                and p["required"] == (sp.default is inspect.Parameter.empty), p)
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
    doc = inspect.getdoc(stalocator) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    registered = schema("stalocator")
    V.claim("the function is registered under its own name",
            registered["id"] == "stalocator"
            and registered["module"] == "statools.stalocator")
    V.claim("the registry exposes both completed tools",
            {"stagate", "stalocator"} <= {t["id"] for t in schema()["tools"]},
            [t["id"] for t in schema()["tools"]])


def check_array_form(V):
    ref, sec, landmark = fixture()
    res = stalocator({"x": ref.X, "groups": ref.obs["groups"],
                      "genes": ref.var_names},
                     {"x": sec.X, "coords": sec.obsm["spatial"],
                      "landmark": landmark, "genes": sec.var_names},
                     n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100,
                     sf_coord=500.0, rad_cutoff=60.0)
    V.claim("returns a Result dataclass", isinstance(res, Result))
    V.claim("map_A is (n_ref, 2) and finite",
            res.map_A.shape == (140, 2) and np.isfinite(res.map_A).all(),
            res.map_A.shape)
    V.claim("map_B is (n_sec, 2) and finite",
            res.map_B.shape == (160, 2) and np.isfinite(res.map_B).all(),
            res.map_B.shape)
    V.claim("mapped is one bool per reference cell",
            res.mapped.shape == (140,) and res.mapped.dtype == bool,
            (res.mapped.shape, res.mapped.dtype))
    V.claim("every shared gene is used when n_genes covers the panel",
            res.summary["shared_genes"] == 300, res.summary["shared_genes"])
    V.claim("the landmark readout covers both cell types",
            sorted(res.groups) == ["a", "b"], sorted(res.groups))
    V.claim("each group row carries n / median / p25 / p75",
            all(set(v) == {"n", "median", "p25", "p75"}
                for v in res.groups.values()), res.groups)
    prov = res.provenance
    V.claim("provenance names the tool, the version and the upstream commit",
            prov["tool"] == "stalocator"
            and prov["version"] == statools.__version__
            and len(prov["upstream_commit"]) >= 7,
            (prov["tool"], prov["version"]))
    V.claim("provenance records both phases' step counts",
            prov["steps"]["integration"] == 50
            and prov["steps"]["localization"] == 50,
            prov["steps"])
    V.claim("the phase weights are the tutorial's, and distinct",
            prov["model"]["lambdalat"] == 10.0
            and prov["model"]["lambdarec"] == 0.1
            and prov["model"]["lamAE"] == 10.0
            and prov["model"]["ot"] is False, prov["model"])
    V.claim("explicit geometry is recorded unchanged",
            prov["geometry"]["sf_coord"] == 500.0
            and prov["geometry"]["rad_cutoff"] == 60.0, prov["geometry"])


def check_derived_geometry(V):
    ref, sec, _ = fixture()
    res = stalocator({"x": ref.X, "groups": ref.obs["groups"],
                      "genes": ref.var_names},
                     {"x": sec.X, "coords": sec.obsm["spatial"],
                      "genes": sec.var_names},
                     n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100)
    geo = res.provenance["geometry"]
    span = float(np.max(np.ptp(sec.obsm["spatial"], axis=0)))
    V.claim("sf_coord defaults to half the section's longer span",
            abs(geo["sf_coord"] - span / 2.0) < 1e-6, (geo["sf_coord"], span))
    V.claim("rad_cutoff defaults to the measured nearest-neighbour spacing",
            geo["nn_p50"] is not None
            and abs(geo["rad_cutoff"] - geo["nn_p50"]) < 1e-6, geo)


def check_object_form(V):
    ref, sec, _ = fixture()
    out = stalocator(ref, sec, group_key="groups", landmark_key="layer",
                     landmark_value="LM", n_genes=300, n_pcs=8, latent_dim=8,
                     n_epochs=100)
    V.claim("the object form returns the reference it wrote into", out is ref)
    V.claim("obs carries x_map / y_map / mapped",
            {"x_map", "y_map", "mapped"} <= set(ref.obs), sorted(ref.obs))
    V.claim("obsm['STALocator'] is the (n, 2) map on both sides",
            ref.obsm["STALocator"].shape == (140, 2)
            and sec.obsm["STALocator"].shape == (160, 2),
            (ref.obsm["STALocator"].shape, sec.obsm["STALocator"].shape))
    V.claim("uns['statools'] holds the provenance and the run record",
            ref.uns.get("statools", {}).get("tool") == "stalocator"
            and ref.uns["statools"]["record"]["schema"] == "statools.run/1")


def check_errors(V):
    ref, sec, _ = fixture()
    nothing = {"x": ref.X, "genes": ref.var_names}

    def fails(code, fn, label):
        try:
            fn()
        except ToolError as exc:
            V.claim(label, exc.code == code, exc.code)
            return exc
        V.claim(label, False, "no error")
        return None

    fails("missing_spatial",
          lambda: stalocator(nothing, {"x": sec.X, "genes": sec.var_names},
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "a section with no coordinates raises missing_spatial")

    fails("coordinate_frame_mismatch",
          lambda: stalocator(nothing, {"x": sec.X,
                                       "coords": sec.obsm["spatial"][:10],
                                       "genes": sec.var_names},
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "coordinates shorter than the matrix raise coordinate_frame_mismatch")

    stacked = np.column_stack([sec.obsm["spatial"], np.arange(160.0)])
    fails("coordinate_frame_mismatch",
          lambda: stalocator(nothing, {"x": sec.X, "coords": stacked,
                                       "genes": sec.var_names},
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "3-D coordinates are refused, not silently sliced to x/y")

    other = {"x": sec.X, "coords": sec.obsm["spatial"],
             "genes": [f"X{i}" for i in range(300)]}
    exc = fails("too_few_shared_genes",
                lambda: stalocator(nothing, other, n_genes=300, n_pcs=8,
                                   latent_dim=8, n_epochs=100),
                "disjoint gene panels raise too_few_shared_genes")
    if exc is not None:
        V.claim("too_few_shared_genes carries a larger n_genes to retry",
                isinstance(exc.retry_with.get("n_genes"), int)
                and exc.retry_with["n_genes"] > 300, exc.retry_with)

    fails("missing_labels_key",
          lambda: stalocator(ref, sec, group_key="not_a_column",
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "an unknown group_key raises missing_labels_key")

    fails("missing_labels_key",
          lambda: stalocator(ref, sec, landmark_key="layer",
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "a landmark_key without landmark_value raises missing_labels_key")

    fails("missing_prior",
          lambda: stalocator(ref, sec, landmark_key="layer",
                             landmark_value="nope", n_genes=300, n_pcs=8,
                             latent_dim=8, n_epochs=100),
          "a landmark value no spot carries raises missing_prior")

    bad = np.array(ref.X, copy=True)
    bad[0, 0] = np.nan
    fails("invalid_data_type",
          lambda: stalocator({"x": bad, "genes": ref.var_names},
                             {"x": sec.X, "coords": sec.obsm["spatial"],
                              "genes": sec.var_names},
                             n_genes=300, n_pcs=8, latent_dim=8, n_epochs=100),
          "a NaN in the reference raises invalid_data_type")


def main():
    V = Verdict()
    for check in (check_schema, check_array_form, check_derived_geometry,
                  check_object_form, check_errors):
        print(f"\n{check.__name__[6:]}")
        check(V)
    print(f"\n{V.n - V.failed}/{V.n} claims passed")
    return 0 if V.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
