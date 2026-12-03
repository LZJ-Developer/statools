"""The public contract of ``statools.stacame``: schema, errors, both input forms.

Same five parts as ``check_stagate_api`` -- typed signature, an emitted schema
that is that signature, actionable ``ToolError``s, a narrative docstring with a
runnable example, and one call that works on both input forms. What is checked
*here* is the contract; the arithmetic is ``check_stacame_step``'s, and the
reproduction is ``tools/run_l2_stacame.py``'s.

Three failure paths get their own section because they are the ones a caller
hits first: one section (not an alignment problem), a homolog table that does
not cover every section, and sections with no shared genes.

    python -m tests.check_stacame_api
"""
import inspect
import time
import typing

import numpy as np

import statools
from statools import describe, stacame
from statools._registry import schema
from statools._schema import Param, _type_name
from statools.errors import ToolError
from statools.stacame import StacameResult

RANGES = {"n_domains": (2, 20), "n_epochs": (10, 5000),
          "pretrain_epochs": (0, 2000), "n_hvg": (50, 5000), "n_homo": (20, 2000),
          "mnn_k": (1, 50), "mnn_pca_dim": (0, 200)}
ENUMS = {"hvg_flavor": ["seurat", "seurat_v3"], "cluster": ["mclust_eee"]}


class Verdict:
    def __init__(self):
        self.n = self.failed = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}{'' if ok else '  ' + str(detail)}")


def fixture(seed=0):
    """Two sections over the same 60 genes, with two blobs each."""
    rng = np.random.RandomState(seed)
    genes = [f"g{i}" for i in range(60)]
    out, truth = {}, {}
    for name, n_spots, shift in (("mouse", 80, 0.0), ("human", 70, 0.5)):
        blob = np.repeat([0, 1], n_spots // 2)
        coords = np.where(blob[:, None] == 0, [0.0, 0.0], [300.0, 0.0])
        coords = coords + rng.normal(scale=30.0, size=(n_spots, 2))
        x = rng.poisson(2.0, size=(n_spots, 60)).astype(np.float32)
        x[:, :20] += blob[:, None] * 4.0
        x[:, 20:40] += shift
        out[name] = {"x": x, "coords": coords, "genes": genes}
        truth[name] = blob
    return out, truth, {"mouse": genes, "human": genes}


def check_schema(V):
    spec = describe(stacame)
    sig = inspect.signature(stacame)
    hints = typing.get_type_hints(stacame, include_extras=True)
    V.claim("schema emits every parameter, in signature order",
            [p["name"] for p in spec["params"]] == list(sig.parameters),
            [p["name"] for p in spec["params"]])
    for p, (name, sp) in zip(spec["params"], sig.parameters.items()):
        V.claim(f"  {name}: default and required flag match the signature",
                p["default"] == (None if sp.default is inspect.Parameter.empty
                                 else sp.default)
                and p["required"] == (sp.default is inspect.Parameter.empty), p)
        base, *rest = typing.get_args(hints[name])
        meta = next((r for r in rest if isinstance(r, Param)), None)
        V.claim(f"  {name}: Annotated[..., Param] with a note",
                meta is not None and bool(meta.description)
                and p["type"] == _type_name(base), p)
        if name in RANGES:
            ge, le = RANGES[name]
            V.claim(f"  {name}: range is {ge}..{le}",
                    p.get("ge") == ge and p.get("le") == le, p)
        if name in ENUMS:
            V.claim(f"  {name}: enum is {ENUMS[name]}",
                    p.get("enum") == ENUMS[name], p)
    V.claim("summary is the docstring's first line",
            spec["summary"] == (stacame.__doc__ or "").strip().split("\n")[0])
    doc = inspect.getdoc(stacame) or ""
    V.claim("docstring carries Use when / Not for / Writes / an example",
            all(s in doc for s in ("Use when", "Not for", "Writes", ">>>")))
    registered = schema("stacame")
    V.claim("registered under its own name and module",
            registered["id"] == "stacame"
            and registered["module"] == "statools.stacame")


def check_errors(V):
    data, _truth, table = fixture()

    try:
        stacame({"mouse": data["mouse"]}, homolog_map=table, n_epochs=10)
    except ToolError as exc:
        V.claim("one section raises invalid_experiment",
                exc.code == "invalid_experiment" and "stagate" in exc.fix,
                (exc.code, exc.fix))
    else:
        V.claim("one section raises invalid_experiment", False, "no error")

    try:
        stacame(data, homolog_map={"mouse": table["mouse"]}, n_epochs=10)
    except ToolError as exc:
        V.claim("a table without every section raises incompatible_experiment",
                exc.code == "incompatible_experiment", exc.code)
    else:
        V.claim("a table without every section raises incompatible_experiment",
                False, "no error")

    disjoint = {"mouse": [f"m{i}" for i in range(40)],
                "human": [f"h{i}" for i in range(40)]}
    try:
        stacame(data, homolog_map=disjoint, n_epochs=10)
    except ToolError as exc:
        V.claim("no shared genes raises too_few_shared_genes",
                exc.code == "too_few_shared_genes", exc.code)
        V.claim("the failure names the homolog table as the thing to fix",
                "homolog" in exc.fix, exc.fix)
    else:
        V.claim("no shared genes raises too_few_shared_genes", False, "no error")


def check_end_to_end(V):
    data, _truth, table = fixture()
    t0 = time.perf_counter()
    res = stacame(data, homolog_map=table, n_domains=2, n_epochs=20,
                  pretrain_epochs=10, n_hvg=50, n_homo=20, mnn_k=1,
                  cluster=lambda z, k: np.zeros(len(z), int),
                  cluster_name="test_zeros")
    secs = time.perf_counter() - t0
    print(f"  e2e: 150 spots over 2 sections, 20 epochs in {secs:.2f} s")
    V.claim("returns a StacameResult", isinstance(res, StacameResult))
    V.claim("one embedding and one label array per section",
            sorted(res.embedding) == ["human", "mouse"]
            and sorted(res.labels) == ["human", "mouse"])
    V.claim("embeddings are (spots, 30) and finite",
            all(v.shape == (data[s]["x"].shape[0], 30) and np.isfinite(v).all()
                for s, v in res.embedding.items()),
            {s: v.shape for s, v in res.embedding.items()})
    V.claim("labels are one id per spot", all(
        v.shape == (data[s]["x"].shape[0],) for s, v in res.labels.items()))
    prov = res.provenance
    V.claim("provenance names the tool and the version",
            prov.get("tool") == "stacame"
            and prov.get("version") == statools.__version__)
    V.claim("provenance records the clustering engine by name",
            prov["params"]["cluster"] == "test_zeros", prov.get("params"))
    V.claim("provenance records the mutual-pair count",
            prov["homolog"]["mnn_pairs"] > 0, prov.get("homolog"))
    V.claim("provenance records per-section prep state",
            all("radius_edges" in prov["sections"][s]
                and prov["sections"][s]["row_order"] == "input"
                for s in ("mouse", "human")), prov.get("sections"))


def check_in_place(V):
    class Fake:
        """Only what the contract names -- no anndata import."""

        def __init__(self, x, coords, genes):
            self.X = x
            self.obs = {}
            self.obsm = {"spatial": coords}
            self.uns = {}
            self.var_names = np.asarray(genes)

    data, _truth, table = fixture()
    objs = {s: Fake(d["x"], d["coords"], d["genes"]) for s, d in data.items()}
    out = stacame(objs, homolog_map=table, n_domains=2, n_epochs=20,
                  pretrain_epochs=10, n_hvg=50, n_homo=20,
                  cluster=lambda z, k: np.zeros(len(z), int),
                  cluster_name="test_zeros")
    V.claim("the object form writes into the objects and returns them",
            out is objs)
    V.claim("obsm['X_stacame'], obs['stacame_domain'], uns['statools'] written",
            all(objs[s].obsm["X_stacame"].shape == (objs[s].X.shape[0], 30)
                and objs[s].obs["stacame_domain"].shape == (objs[s].X.shape[0],)
                and objs[s].uns["statools"]["tool"] == "stacame"
                for s in objs))
    V.claim("each object carries the run record and its run history",
            all(objs[s].uns["statools"]["record"]["schema"]
                == "statools.run/1"
                and "stacame" in objs[s].uns["statools"]["runs"]
                for s in objs))


def main():
    print("statools.stacame: public contract\n")
    V = Verdict()
    print("schema")
    check_schema(V)
    print("errors")
    check_errors(V)
    print("end to end (dict form)")
    check_end_to_end(V)
    print("end to end (object form)")
    check_in_place(V)
    passed = V.n - V.failed
    print(f"\n{'PASS' if not V.failed else 'FAIL'} {passed}/{V.n} claims")
    raise SystemExit(0 if V.failed == 0 else 1)


if __name__ == "__main__":
    main()
