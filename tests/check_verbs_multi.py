"""ADR 0013 phase 2: multi-object methods through the mapping verb input.

STACAME (sections/species), STAMO (modalities) and STALocator (reference and
section) wrap each caller object in its own staging proxy, resolve one spatial
Link per object, and commit role keys to every object. These checks run the
direct entry point and the verb on the same fixtures and compare their outputs.

    python -m tests.check_verbs_multi
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import statools as st
from tests import SKIP
from tests.check_verbs import Verdict, same
from tests.check_verbs_methods import close


def check_stacame(ad, V):
    genes = [f"g{i}" for i in range(60)]

    def make(seed, n):
        rng = np.random.RandomState(seed)
        x = rng.poisson(2.0, size=(n, 60)).astype(np.float32)
        sec = ad.AnnData(X=x)
        sec.obsm["spatial"] = rng.uniform(0, 400, size=(n, 2))
        sec.var_names = genes
        return sec

    def fixture():
        return {"mouse": make(0, 70), "human": make(1, 60)}

    common = {"homolog_map": {"mouse": genes, "human": genes},
              "n_domains": 2, "n_epochs": 10, "pretrain_epochs": 0,
              "n_hvg": 50, "n_homo": 20, "hvg_flavor": "seurat",
              "cluster": lambda z, k: np.zeros(len(z), int),
              "cluster_name": "test_zeros"}
    radii = {"mouse": 200.0, "human": 250.0}
    direct = fixture()
    st.stacame(direct, radius=radii, **common)
    verb = fixture()
    for name, sec in verb.items():
        st.link(sec, radius=radii[name])
    ret = st.align(verb, method="stacame", **common)
    V.claim("stacame mapping verb carries direct results",
            ret is verb
            and same(verb["mouse"].obs["domain_stacame"],
                     direct["mouse"].obs["stacame_domain"])
            and same(verb["human"].obs["domain_stacame"],
                     direct["human"].obs["stacame_domain"])
            and close(verb["mouse"].obsm["embedding_stacame"],
                      direct["mouse"].obsm["X_stacame"])
            and close(verb["human"].obsm["embedding_stacame"],
                      direct["human"].obsm["X_stacame"]))
    V.claim("stacame per-object Links resolve and raw keys stay absent",
            "stacame_domain" not in verb["mouse"].obs
            and "X_stacame" not in verb["mouse"].obsm
            and verb["mouse"].uns["statools"]["runs"]["stacame"]
            ["resolution"]["spatial"]["params"] == {"radius": 200.0}
            and verb["human"].uns["statools"]["runs"]["stacame"]
            ["resolution"]["spatial"]["params"] == {"radius": 250.0})

    linked = fixture()
    for name, sec in linked.items():
        st.link(sec, radius=radii[name])
    st.link(linked, link_type="species",
            homolog_map={"mouse": genes, "human": genes})
    linked_common = {k: v for k, v in common.items() if k != "homolog_map"}
    st.align(linked, method="stacame", **linked_common)
    V.claim("stacame species Link supplies homolog_map",
            same(linked["mouse"].obs["domain_stacame"],
                 direct["mouse"].obs["stacame_domain"])
            and same(linked["human"].obs["domain_stacame"],
                     direct["human"].obs["stacame_domain"])
            and linked["mouse"].uns["statools"]["runs"]["stacame"]
            ["resolution"]["species"]["key"] == "species"
            and linked["human"].uns["statools"]["runs"]["stacame"]
            ["resolution"]["species"]["source"] == "default_key")


def check_stamo(ad, V):
    coords = np.array([[i, j] for i in range(12) for j in range(10)],
                      np.float64)

    def make():
        out = {}
        for name, seed, shift in (("RNA", 0, 0.0), ("CT", 1, 0.3)):
            rng = np.random.RandomState(seed)
            x = rng.poisson(1.0 + shift, size=(120, 60)).astype(np.float32)
            x[:, 0] += (coords[:, 0] > 5).astype(np.float32) * 3.0
            obj = ad.AnnData(X=x)
            obj.obsm["spatial"] = coords.copy()
            obj.var_names = [f"{name}:{i}" for i in range(60)]
            out[name] = obj
        return out

    thirds = lambda z, k: (np.arange(z.shape[0]) * k) // z.shape[0]
    common = {"n_domains": 3, "n_epochs": 2, "batch_size": 60,
              "latent_dim": 8, "cluster": thirds,
              "cluster_name": "test_thirds"}
    radii = {"RNA": 2, "CT": 3}
    direct = make()
    st.stamo(direct, radius=radii, **common)
    verb = make()
    for name, obj in verb.items():
        st.link(obj, radius=radii[name])
    st.align(verb, method="stamo", **common)
    V.claim("stamo mapping verb carries direct results",
            all(same(verb[name].obs["domain_stamo"],
                     direct[name].obs["STAMO_domain"])
                and close(verb[name].obsm["embedding_stamo"],
                          direct[name].obsm["STAMO"])
                and same(verb[name].obs["own_domain_stamo"],
                         direct[name].obs["STAMO_domain_own"])
                for name in direct))
    V.claim("stamo per-object Links resolve and raw keys stay absent",
            all("STAMO_domain" not in verb[name].obs
                and "STAMO" not in verb[name].obsm
                and verb[name].uns["statools"]["runs"]["stamo"]
                ["resolution"]["spatial"]["params"]["radius"] == radii[name]
                for name in verb))
    st.align(verb, method="stamo", skip_unimodal_clustering=True, **common)
    V.claim("stamo rerun drops the optional own-domain role on every object",
            all("own_domain_stamo" not in verb[name].obs
                and "own_domain" not in verb[name].uns["statools"]["runs"]
                ["stamo"]["output_keys"]
                for name in verb))

    guidance = [("RNA:0", "CT:0", 2.0, -1), ("RNA:1", "CT:1", 1.0, 1)]
    direct_guided = make()
    st.stamo(direct_guided, radius=radii, guidance=guidance, **common)
    linked = make()
    for name, obj in linked.items():
        st.link(obj, radius=radii[name])
    st.link(linked, link_type="modality", guidance=guidance)
    st.align(linked, method="stamo", **common)
    V.claim("stamo modality Link supplies guidance",
            all(same(linked[name].obs["domain_stamo"],
                     direct_guided[name].obs["STAMO_domain"])
                and close(linked[name].obsm["embedding_stamo"],
                          direct_guided[name].obsm["STAMO"])
                and linked[name].uns["statools"]["runs"]["stamo"]
                ["resolution"]["modality"]["key"] == "modality"
                for name in linked))


def check_stalocator(ad, V):
    rng = np.random.RandomState(0)
    coords = rng.uniform(0.0, 1000.0, size=(150, 2))
    sec_x = rng.poisson(3.0, size=(150, 500)).astype(np.float32)
    ref_x = rng.poisson(3.0, size=(120, 500)).astype(np.float32)
    ref_x[:, :20] += 2.0

    def make():
        ref = ad.AnnData(X=ref_x.copy())
        ref.obs["groups"] = np.repeat(["a", "b"], 60)
        section = ad.AnnData(X=sec_x.copy())
        section.obsm["spatial"] = coords.copy()
        return ref, section

    common = {"n_genes": 500, "n_pcs": 8, "latent_dim": 8, "n_epochs": 100}
    ref_d, sec_d = make()
    st.stalocator(ref_d, sec_d, **common)
    ref_v, sec_v = make()
    ret = st.align({"ref": ref_v, "section": sec_v}, method="stalocator",
                   **common)
    V.claim("stalocator mapping verb carries direct results",
            ret["ref"] is ref_v and ret["section"] is sec_v
            and close(ref_v.obsm["mapping_stalocator"],
                      ref_d.obsm["STALocator"])
            and same(ref_v.obs["mapped_stalocator"], ref_d.obs["mapped"])
            and close(sec_v.obsm["mapping_stalocator"],
                      sec_d.obsm["STALocator"]))
    V.claim("stalocator role keys publish to ref and section only",
            "STALocator" not in ref_v.obsm
            and "STALocator" not in sec_v.obsm
            and "x_map" not in ref_v.obs
            and "x_map_stalocator" in ref_v.obs
            and "x_map_stalocator" not in sec_v.obs
            and "mapping_stalocator" in sec_v.obsm
            and "mapping" in sec_v.uns["statools"]["runs"]["stalocator"]
            ["output_keys"]
            and "x_map" not in sec_v.uns["statools"]["runs"]["stalocator"]
            ["output_keys"])


CHECKS = (
    ("stacame", check_stacame),
    ("stamo", check_stamo),
    ("stalocator", check_stalocator),
)


def main():
    print("statools verbs: multi-object methods\n")
    try:
        import anndata as ad
    except ImportError:
        print("SKIP anndata is not installed")
        raise SystemExit(SKIP)
    V = Verdict()
    for name, fn in CHECKS:
        print(name)
        fn(ad, V)
    passed = V.n - V.failed
    verdict = "FAIL" if V.failed else "SKIP" if V.skipped else "PASS"
    print(f"\n{verdict} {passed}/{V.n} claims"
          + (f", {V.skipped} skipped -- unverified" if V.skipped else ""))
    raise SystemExit({"PASS": 0, "SKIP": SKIP, "FAIL": 1}[verdict])


if __name__ == "__main__":
    main()
