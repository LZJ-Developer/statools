"""The ADR 0013 first-phase tracer bullet, end to end.

One object carries a spatial Link; STAGATE and STAX consume the same Link
descriptor through ``st.domain`` and write role-named results beside each
other, while the direct entry points stay on their raw keys and the numeric
outputs agree. The check also holds the Link h5ad round-trip (with optional
edges) and the rerun cleanup / explicit ``key_added`` contract.

    python -m tests.check_verbs
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import statools as st
from statools import _links
from tests import SKIP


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
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rng = np.random.RandomState(0)
    x = rng.poisson(2.0, size=(120, 600)).astype(np.float32)
    codes = np.repeat(np.arange(3), 40)
    x[:, :60] += codes[:, None] * 3.0
    return x, coords, codes


def adata_of(ad, x, coords):
    a = ad.AnnData(X=x.copy())
    a.obsm["spatial"] = coords.copy()
    return a


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def check_tracer(ad, x, coords, codes, V):
    blob = lambda z, k: codes
    stagate_common = {"n_domains": 3, "n_epochs": 10, "n_hvg": 500,
                      "hvg_flavor": "seurat", "seed": 42, "cluster": blob,
                      "cluster_name": "fixture_blob"}
    stax_common = {"n_domains": 3, "n_epochs": 10, "n_hvg": 500,
                   "hvg_flavor": "seurat", "seed": 0, "cluster": blob,
                   "cluster_name": "fixture_blob", "smooth_radius": 5}

    direct = adata_of(ad, x, coords)
    st.stagate(direct, radius=150, **stagate_common)
    verb = adata_of(ad, x, coords)
    x_before, coords_before = verb.X.copy(), verb.obsm["spatial"].copy()
    ret = st.link(verb, radius=150)
    V.claim("st.link returns the same object", ret is verb)
    link = verb.uns["statools"]["links"]["spatial"]
    V.claim("st.link writes a descriptor with no edges",
            link["link_type"] == "spatial"
            and link["params"] == {"radius": 150}
            and "edges" not in link
            and link["source"]["key"] == "spatial", link)

    ret = st.domain(verb, method="stagate", **stagate_common)
    V.claim("st.domain returns the same object", ret is verb)
    V.claim("verb leaves the direct raw keys absent",
            "domain" not in verb.obs and "STAGATE" not in verb.obsm
            and "STAGATE_ReX" not in verb.layers)
    V.claim("stagate role keys carry the direct results",
            same(verb.obs["domain_stagate"], direct.obs["domain"])
            and same(verb.obsm["embedding_stagate"], direct.obsm["STAGATE"])
            and same(verb.layers["denoised_stagate"],
                     direct.layers["STAGATE_ReX"]))
    V.claim("input X and coordinates are not modified",
            same(verb.X, x_before)
            and same(verb.obsm["spatial"], coords_before))
    record = verb.uns["statools"]["runs"]["stagate"]
    V.claim("one run record carries verb, resolution and output keys",
            list(verb.uns["statools"]["runs"]) == ["stagate"]
            and record["verb"] == "domain" and record["method"] == "stagate"
            and record["resolution"]["spatial"]["source"] == "default_key"
            and record["resolution"]["spatial"]["key"] == "spatial"
            and record["resolution"]["spatial"]["params"] == {"radius": 150}
            and record["output_keys"]["domain"] == {
                "slot": "obs", "key": "domain_stagate"}
            and "sha256" in record["outputs"]["embedding"], record)

    direct_stax = adata_of(ad, x, coords)
    st.stax(direct_stax, radius=150, **stax_common)
    st.domain(verb, method="stax", **stax_common)
    V.claim("verb leaves stax raw keys absent",
            "STAX_domain" not in verb.obs and "STAX" not in verb.obsm
            and "STAX_impute" not in verb.layers
            and "STAX_summary" not in verb.uns)
    V.claim("stax role keys carry the direct results",
            same(verb.obs["domain_stax"], direct_stax.obs["STAX_domain"])
            and same(verb.obs["domain_smoothed_stax"],
                     direct_stax.obs["STAX_domain_smoothed"])
            and same(verb.obsm["embedding_stax"], direct_stax.obsm["STAX"])
            and same(verb.layers["imputed_stax"],
                     direct_stax.layers["STAX_impute"])
            and verb.uns["summary_stax"] == direct_stax.uns["STAX_summary"])
    V.claim("both methods coexist on one Link and keep two records",
            "domain_stagate" in verb.obs and "domain_stax" in verb.obs
            and sorted(verb.uns["statools"]["runs"]) == ["stagate", "stax"]
            and verb.uns["statools"]["runs"]["stax"]["resolution"]["spatial"]
            ["params"] == {"radius": 150}
            and "links" in verb.uns["statools"]
            and verb.uns["statools"]["links"]["spatial"]["key"] == "spatial")

    src, _dst, _degree, _median = _links.spatial_graph(
        coords, {"radius": 150})
    src = np.asarray(src)
    edges = _links.edges_for(verb, "spatial")
    V.claim("edges_for builds the same CSR as the shared constructor",
            edges["kind"] == "csr"
            and np.array_equal(edges["shape"], np.array([120, 120], np.int64))
            and edges["indptr"].dtype == np.int64
            and edges["indices"].dtype == np.int64
            and int(edges["indptr"][-1]) == int(src.size)
            and _links.links_of(verb)["spatial"].get("edges") is None)
    V.claim("both methods consumed the same spatial graph size",
            direct.uns["statools"]["graph"]["edges"] == int(src.size)
            and direct_stax.uns["statools"]["graph"]["edges"] == int(src.size))

    st.domain(verb, method="stagate", key_added="custom_domains",
              **stagate_common)
    V.claim("key_added renames only the primary role",
            "custom_domains" in verb.obs
            and "domain_stagate" not in verb.obs
            and "embedding_stagate" in verb.obsm
            and verb.uns["statools"]["runs"]["stagate"]["output_keys"]
            ["domain"]["key"] == "custom_domains")
    st.domain(verb, method="stagate", **stagate_common)
    V.claim("explicit key_added survives the next default run",
            "custom_domains" in verb.obs and "domain_stagate" in verb.obs)
    return verb


def check_h5ad_roundtrip(ad, x, coords, V):
    roundtrip = adata_of(ad, x, coords)
    st.link(roundtrip, radius=150)
    ids = np.asarray(roundtrip.obs_names, dtype=str)
    n = ids.size
    csr = {
        "kind": "csr",
        "indptr": np.arange(n + 1, dtype=np.int64),
        "indices": np.arange(n, dtype=np.int64),
        "weights": np.ones(n, dtype=np.float64),
        "shape": np.array([n, n], dtype=np.int64),
        "directed": True,
    }
    pairs = {
        "kind": "pairs",
        "source_idx": np.array([0, 1], dtype=np.int64),
        "target_idx": np.array([1, 2], dtype=np.int64),
        "weights": np.array([0.5, 0.75], dtype=np.float32),
    }
    base = {
        "source": {"ids": ids, "frame": "global", "key": "spatial"},
        "target": {"same": True},
        "producer": "method",
    }
    _links.add_link(roundtrip, {
        **base, "key": "learned_csr", "link_type": "learned",
        "params": {"k": 1}, "edges": csr}, "learned_csr")
    _links.add_link(roundtrip, {
        **base, "key": "learned_pairs", "link_type": "learned",
        "params": {"k": 2}, "edges": pairs}, "learned_pairs")

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "roundtrip.h5ad"
        roundtrip.write_h5ad(path)
        back = ad.read_h5ad(path)
        try:
            back.write_h5ad(Path(td) / "again.h5ad")
        except Exception as exc:  # noqa: BLE001
            rewritten = f"{type(exc).__name__}: {exc}"
        else:
            rewritten = None

    link = back.uns["statools"]["links"]["spatial"]
    V.claim("spatial Link survives write_h5ad -> read_h5ad",
            link["link_type"] == "spatial"
            and link["params"] == {"radius": 150}
            and "edges" not in link
            and same(np.asarray(link["source"]["ids"]), ids))
    got_csr = back.uns["statools"]["links"]["learned_csr"]
    got_edges = got_csr["edges"]
    V.claim("CSR edges round-trip with dtype and content",
            got_edges["kind"] == "csr"
            and got_edges["indptr"].dtype == np.int64
            and got_edges["indices"].dtype == np.int64
            and got_edges["weights"].dtype == np.float64
            and got_edges["shape"].dtype == np.int64
            and np.array_equal(got_edges["indptr"], csr["indptr"])
            and np.array_equal(got_edges["indices"], csr["indices"])
            and np.array_equal(got_edges["weights"], csr["weights"])
            and bool(got_edges["directed"]) is True)
    got_pairs = back.uns["statools"]["links"]["learned_pairs"]["edges"]
    V.claim("pairs edges round-trip with dtype and content",
            got_pairs["source_idx"].dtype == np.int64
            and got_pairs["target_idx"].dtype == np.int64
            and got_pairs["weights"].dtype == np.float32
            and np.array_equal(got_pairs["source_idx"], pairs["source_idx"])
            and np.array_equal(got_pairs["weights"], pairs["weights"]))
    _links.validate_link(back, link)
    _links.validate_link(back, got_csr)
    editable = (
        np.array_equal(_links.edges_for(back, "learned_csr")["indices"],
                       csr["indices"])
        and np.array_equal(_links.edges_for(back, "learned_pairs")["indices"],
                           pairs["target_idx"]))
    V.claim("Links validate and edges_for works after reload", editable)
    V.claim("re-written h5ad stays serializable", rewritten is None, rewritten)


def check_precomputed(ad, x, coords, codes, V):
    blob = lambda z, k: codes
    common = {"n_domains": 3, "n_epochs": 10, "n_hvg": 500,
              "hvg_flavor": "seurat", "seed": 42, "cluster": blob,
              "cluster_name": "fixture_blob"}
    direct = adata_of(ad, x, coords)
    st.stagate(direct, radius=150, **common)
    verb = adata_of(ad, x, coords)
    st.link(verb, radius=150, precompute=True)
    link = verb.uns["statools"]["links"]["spatial"]
    V.claim("precompute Link stores CSR and coordinate digest",
            link["edges"]["kind"] == "csr"
            and isinstance(link["source"].get("coords_digest"), str)
            and _links.edges_for(verb, "spatial")["kind"] == "csr")
    old = _links._graph.radius_edges
    _links._graph.radius_edges = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("precomputed CSR was not consumed"))
    try:
        st.domain(verb, method="stagate", **common)
        hook_ok, detail = True, ""
    except AssertionError as exc:
        hook_ok, detail = False, str(exc)
    finally:
        _links._graph.radius_edges = old
    V.claim("stagate consumed the precomputed CSR without rebuilding",
            hook_ok, detail)
    V.claim("precomputed CSR gives the direct stagate result",
            same(verb.obs["domain_stagate"], direct.obs["domain"])
            and same(verb.obsm["embedding_stagate"], direct.obsm["STAGATE"])
            and same(verb.layers["denoised_stagate"],
                     direct.layers["STAGATE_ReX"]))


def check_new_link_h5ad(ad, x, coords, V):
    obj = adata_of(ad, x, coords)
    st.link(obj, radius=150, precompute=True)
    st.link(obj, link_type="species",
            homolog_map={"human": ["g0", "g1"], "mouse": ["m0", "m1"]})
    st.link(obj, link_type="modality",
            guidance=[("g0", "m0", 2.0, -1)])
    st.link(obj, link_type="learned", edges=[(0, 1, 0.5)], key_added="explicit")
    st.link(obj, link_type="slice", edges=[(0, "ref_1")],
            target_ids=["ref_0", "ref_1"], target_object="ref",
            key_added="cross")
    before = _links.edges_for(obj, "spatial")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "links.h5ad"
        try:
            obj.write_h5ad(path)
            back = ad.read_h5ad(path)
            back.write_h5ad(Path(td) / "again.h5ad")
        except Exception as exc:  # noqa: BLE001
            V.claim("new Link types write_h5ad -> read_h5ad", False,
                    f"{type(exc).__name__}: {exc}")
            return
    table = _links.links_of(back)
    try:
        for key in ("spatial", "species", "modality", "explicit", "cross"):
            _links.validate_link(back, table[key], key=key)
        got = _links.edges_for(back, "spatial")
        cross = _links.edges_for(back, "cross")
        ok = (np.array_equal(got["indptr"], before["indptr"])
              and np.array_equal(got["indices"], before["indices"])
              and table["species"]["params"]["homolog_map"]["human"].tolist()
              == ["g0", "g1"]
              and table["modality"]["params"]["guidance"]["signs"].tolist()
              == [-1]
              and table["explicit"]["edges"]["source_idx"].tolist() == [0]
              and np.array_equal(cross["shape"], np.array([120, 2], np.int64))
              and cross["indices"].tolist() == [1]
              and table["cross"]["target"]["object"] == "ref")
    except Exception as exc:  # noqa: BLE001
        V.claim("new Link types write_h5ad -> read_h5ad", False,
                f"{type(exc).__name__}: {exc}")
        return
    V.claim("new Link types write_h5ad -> read_h5ad", ok)


def check_verb_h5ad(ad, verb, V):
    """A verb's role results and run record stay serializable as h5ad."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "verb.h5ad"
        try:
            verb.write_h5ad(path)
            back = ad.read_h5ad(path)
        except Exception as exc:  # noqa: BLE001
            V.claim("verb results write_h5ad -> read_h5ad", False,
                    f"{type(exc).__name__}: {exc}")
            return
    record = back.uns["statools"]["runs"]["stagate"]
    V.claim("verb results write_h5ad -> read_h5ad",
            "domain_stagate" in back.obs
            and "embedding_stagate" in back.obsm
            and "domain_stax" in back.obs
            and back.uns["statools"]["links"]["spatial"]["key"] == "spatial"
            and record["verb"] == "domain"
            and record["resolution"]["spatial"]["key"] == "spatial"
            and record["output_keys"]["domain"]["key"] == "domain_stagate")


def main():
    print("statools verbs: ADR 0013 tracer bullet\n")
    try:
        import anndata as ad
    except ImportError:
        print("SKIP anndata is not installed")
        raise SystemExit(SKIP)
    x, coords, codes = fixture()
    V = Verdict()
    verb = check_tracer(ad, x, coords, codes, V)
    print("h5ad round-trip")
    check_precomputed(ad, x, coords, codes, V)
    check_h5ad_roundtrip(ad, x, coords, V)
    check_new_link_h5ad(ad, x, coords, V)
    check_verb_h5ad(ad, verb, V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
