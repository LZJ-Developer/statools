"""ADR 0013 phase 2: each newly wired method through ``st.domain/align/dynamics``.

The phase-1 tracer bullet for STAGATE/STAX lives in ``tests/check_verbs.py``.
Here every other single-object method runs once on a small fixture through its
direct entry point and once through the verb facade, and checks that the role
keys carry the same result, raw keys stay absent, and the run record names the
resolved Link. Optional-role cleanup is exercised on STADiffuser's query draw.

    python -m tests.check_verbs_methods
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import statools as st
from tests import SKIP
from tests.check_verbs import Verdict, adata_of, same


def close(a, b, atol=1e-4):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=1e-4,
                                              equal_nan=True)


def deep_same(a, b):
    if isinstance(a, dict):
        return (isinstance(b, dict) and set(a) == set(b)
                and all(deep_same(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return (isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(deep_same(x, y) for x, y in zip(a, b)))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            return bool(np.allclose(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    return a == b


def resolution_radius(obj, method):
    return obj.uns["statools"]["runs"][method]["resolution"]["spatial"]["params"]


def check_stamarker(ad, V):
    rng = np.random.RandomState(0)
    centres = np.array([[0.0, 0.0], [200.0, 0.0], [100.0, 170.0]])
    blob = np.repeat(np.arange(3), 40)
    coords = centres[blob] + rng.normal(scale=12.0, size=(120, 2))
    x = rng.poisson(2.0, size=(120, 600)).astype(np.float32)
    x[:, :60] += blob[:, None] * 3.0
    common = {"n_domains": 3, "n_members": 1, "n_epochs": 10, "n_hvg": 500,
                  "n_marker_epochs": 0, "cluster": lambda z, k: blob,
                  "cluster_name": "fixture_blob"}
    direct = adata_of(ad, x, coords)
    st.stamarker(direct, radius=20, **common)
    verb = adata_of(ad, x, coords)
    st.link(verb, radius=20)
    ret = st.domain(verb, method="stamarker", **common)
    V.claim("stamarker verb carries direct results",
            ret is verb
            and same(verb.obs["domain_stamarker"], direct.obs["domain"])
            and same(verb.obsm["members_stamarker"],
                     direct.obsm["STAMarker_members"])
            and same(verb.obsm["member_labels_stamarker"],
                     direct.obsm["STAMarker_member_labels"])
            and close(verb.layers["saliency_stamarker"],
                      direct.layers["STAMarker_saliency"])
            and verb.uns["markers_stamarker"]
            == direct.uns["STAMarker_markers"])
    V.claim("stamarker role keys and record",
            "domain" not in verb.obs
            and "STAMarker_members" not in verb.obsm
            and "STAMarker_saliency" not in verb.layers
            and "STAMarker_summary" not in verb.uns
            and resolution_radius(verb, "stamarker") == {"radius": 20})


def check_seareg(ad, V):
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(18) * 20.0, np.arange(10) * 20.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    blob = np.where(coords[:, 0] < 120, 0,
                    np.where(coords[:, 1] < 100, 1, 2))
    x = (rng.random((180, 400)) < 0.1).astype(np.float32)
    x[:, :60] += (blob[:, None] == 0) * 3.0
    x[:, 60:120] += (blob[:, None] == 1) * 3.0
    peaks = [f"chr1:{i * 1000 + 1}-{i * 1000 + 1000}" for i in range(400)]

    def make():
        a = adata_of(ad, x, coords)
        a.var_names = peaks
        return a

    common = {"n_domains": 3, "n_epochs": 10, "shards": 4,
                  "cluster": lambda z, k: blob, "cluster_name": "fixture_blob"}
    direct = make()
    st.seareg(direct, radius=60.0, **common)
    verb = make()
    st.link(verb, radius=60.0)
    st.domain(verb, method="seareg", **common)
    V.claim("seareg verb carries direct results",
            same(verb.obs["domain_seareg"], direct.obs["seareg_domain"])
            and close(verb.obsm["embedding_seareg"], direct.obsm["SEAREG"])
            and "peaks_seareg" in verb.uns
            and "motif_seareg" not in verb.uns)
    V.claim("seareg role keys and record",
            "seareg_domain" not in verb.obs and "SEAREG" not in verb.obsm
            and "seareg" not in verb.uns and "seareg_peaks" not in verb.uns
            and resolution_radius(verb, "seareg") == {"radius": 60.0})


def check_staligner(ad, V):
    rng = np.random.RandomState(0)
    base = np.array([[10.0 * (i % 12), 10.0 * (i // 12)]
                     for i in range(120)])
    coords = np.vstack([base, base + np.array([0.0, 300.0])])
    slices = np.array(["A"] * 120 + ["B"] * 120)
    x = rng.poisson(2.0, size=(240, 600)).astype(np.float32)
    x[:, :30] += np.repeat([0.0, 1.0], 120)[:, None] * 3.0

    def make():
        a = adata_of(ad, x, coords)
        a.obs["slice"] = slices
        return a

    common = {"n_domains": 3, "n_epochs": 10, "pretrain_epochs": 0, "n_hvg": 500,
                  "hvg_flavor": "seurat", "k_mnn": 5, "rebuild_every": 5,
                  "cluster": lambda z, k: np.arange(len(z)) % int(k),
                  "cluster_name": "fixture_mod"}
    direct = make()
    st.staligner(direct, radius=20, **common)
    verb = make()
    st.link(verb, radius=20)
    st.align(verb, method="staligner", **common)
    V.claim("staligner verb carries direct results",
            same(verb.obs["domain_staligner"], direct.obs["domain"])
            and close(verb.obsm["embedding_staligner"],
                      direct.obsm["STAligner"])
            and deep_same(verb.uns["summary_staligner"],
                          direct.uns["STAligner_summary"]))
    V.claim("staligner role keys and record",
            "domain" not in verb.obs and "STAligner" not in verb.obsm
            and "STAligner_summary" not in verb.uns
            and resolution_radius(verb, "staligner") == {"radius": 20})


def check_stamapper(ad, V):
    rng = np.random.RandomState(0)
    coords = np.array([[i, j] for i in range(10) for j in range(12)],
                      float) * 20.0
    labels = np.array(["A", "B"] * 60)
    x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    x[:, :60] += (labels == "A")[:, None] * 3.0
    ref = ad.AnnData(X=x[:60].copy())
    ref.obs["celltype"] = labels[:60]
    common = {"n_epochs": 10, "per_cell": 10}
    direct = adata_of(ad, x, coords)
    st.stamapper(direct, reference=ref, **common)
    verb = adata_of(ad, x, coords)
    st.link(verb, radius=30)
    st.align(verb, method="stamapper", reference=ref, **common)
    V.claim("stamapper verb carries direct results",
            same(verb.obs["prediction_stamapper"],
                 direct.obs["celltype_pred"])
            and close(verb.obsm["probabilities_stamapper"],
                      direct.obsm["STAMAPPER"])
            and deep_same(verb.uns["classes_stamapper"],
                          direct.uns["STAMAPPER_classes"]))
    V.claim("stamapper role keys and record",
            "celltype_pred" not in verb.obs and "STAMAPPER" not in verb.obsm
            and "STAMAPPER_classes" not in verb.uns
            and "STAMAPPER_summary" not in verb.uns
            and resolution_radius(verb, "stamapper") == {"radius": 30})


def check_stascan(ad, V):
    gx, gy = np.meshgrid(np.arange(10) * 40.0 + 100,
                         np.arange(10) * 40.0 + 100)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    image = np.random.RandomState(1).randint(0, 256, (600, 600, 3), np.uint8)
    prior = np.array(["A", "B"] * 50)
    common = {"crop_size": 20, "patch_size": 32, "n_epochs": 1, "batch_size": 8}

    def make():
        a = adata_of(ad, np.zeros((100, 1), np.float32), coords)
        a.obs["prior"] = prior
        return a

    direct = make()
    st.stascan(direct, image=image, prior_key="prior", **common)
    verb = make()
    st.link(verb, radius=30)
    st.align(verb, method="stascan", image=image, prior_key="prior",
             **common)
    V.claim("stascan verb carries direct results",
            same(verb.obs["label_stascan"], direct.obs["stascan_label"])
            and same(verb.obs["class_stascan"], direct.obs["stascan_class"])
            and close(verb.obsm["probabilities_stascan"],
                      direct.obsm["STASCAN_probabilities"]))
    V.claim("stascan role keys and record",
            "stascan_label" not in verb.obs
            and "stascan_class" not in verb.obs
            and "STASCAN_probabilities" not in verb.obsm
            and "STASCAN_summary" not in verb.uns
            and resolution_radius(verb, "stascan") == {"radius": 30})


def check_stavelo(ad, V):
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rng = np.random.RandomState(0)
    s = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    u = rng.poisson(1.5, size=(120, 300)).astype(np.float32)

    def make():
        a = ad.AnnData(X=s.copy())
        a.obsm["spatial"] = coords.copy()
        a.layers["spliced"] = s.copy()
        a.layers["unspliced"] = u.copy()
        return a

    common = {"n_hvg": 100, "n_epochs": 10}
    direct = make()
    st.stavelo(direct, radius=150.0, **common)
    verb = make()
    st.link(verb, radius=150.0)
    st.dynamics(verb, method="stavelo", **common)
    V.claim("stavelo verb carries direct results",
            close(verb.layers["velocity_stavelo"],
                  direct.layers["STAVelo_velocity"], atol=1e-5)
            and close(verb.obsm["rates_stavelo"], direct.obsm["STAVelo_rates"],
                      atol=1e-5)
            and close(verb.obsm["latent_stavelo"],
                      direct.obsm["STAVelo_latent"], atol=1e-5)
            and deep_same(verb.uns["genes_stavelo"],
                          direct.uns["STAVelo_genes"]))
    V.claim("stavelo role keys and float-radius record",
            "STAVelo_velocity" not in verb.layers
            and "STAVelo_rates" not in verb.obsm
            and "STAVelo_summary" not in verb.uns
            and resolution_radius(verb, "stavelo") == {"radius": 150.0})


def check_stage(ad, V):
    gx, gy = np.meshgrid(np.arange(12), np.arange(10))
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(float)
    rng = np.random.RandomState(0)
    x = rng.poisson(2.0, size=(120, 600)).astype(np.float32)
    x[:, :30] += 3.0
    common = {"n_epochs": 10, "n_hvg": 500, "batch_size": 60, "coord_sf": 11.0}
    direct = adata_of(ad, x, coords)
    st.stage(direct, **common)
    verb = adata_of(ad, x, coords)
    st.link(verb, radius=2)
    st.dynamics(verb, method="stage", **common)
    V.claim("stage verb carries direct results",
            close(verb.obsm["latent_stage"], direct.obsm["STAGE_latent"])
            and close(verb.layers["recovered_stage"],
                      direct.layers["STAGE_recovered"])
            and close(verb.layers["roundtrip_stage"],
                      direct.layers["STAGE_roundtrip"])
            and same(verb.obs["trained_stage"], direct.obs["STAGE_trained"]))
    V.claim("stage role keys and record",
            "STAGE_latent" not in verb.obsm
            and "STAGE_recovered" not in verb.layers
            and "STAGE_trained" not in verb.obs
            and "STAGE_summary" not in verb.uns
            and resolution_radius(verb, "stage") == {"radius": 2})


def check_stadiffuser(ad, V):
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    qgx, qgy = np.meshgrid(np.arange(3) * 100.0, np.arange(3) * 100.0)
    qcoords = np.stack([qgx.ravel(), qgy.ravel()], axis=1)
    rng = np.random.RandomState(0)
    x = rng.poisson(2.0, size=(120, 600)).astype(np.float32)
    x[:, :30] += 3.0
    common = {"n_epochs": 10, "n_hvg": 500, "n_denoise_steps": 2,
                  "n_sampling_steps": 10}
    direct = adata_of(ad, x, coords)
    st.stadiffuser(direct, radius=150, sample_coords=qcoords, **common)
    verb = adata_of(ad, x, coords)
    st.link(verb, radius=150)
    st.dynamics(verb, method="stadiffuser", sample_coords=qcoords, **common)
    V.claim("stadiffuser verb carries direct results",
            close(verb.layers["sampled_stadiffuser"],
                  direct.layers["STADIFFUSER_sampled"])
            and close(verb.layers["recon_stadiffuser"],
                      direct.layers["STADIFFUSER_recon"])
            and close(verb.obsm["sampled_latent_stadiffuser"],
                      direct.obsm["STADIFFUSER"])
            and close(verb.uns["query_stadiffuser"]["sampled"],
                      direct.uns["STADIFFUSER_query"]["sampled"]))
    V.claim("stadiffuser raw keys absent and query role recorded",
            "STADIFFUSER" not in verb.obsm
            and "STADIFFUSER_sampled" not in verb.layers
            and "STADIFFUSER_query" not in verb.uns
            and "query" in verb.uns["statools"]["runs"]["stadiffuser"]
            ["output_keys"])
    st.dynamics(verb, method="stadiffuser", **common)
    V.claim("stadiffuser rerun without query cleans the optional role",
            "query_stadiffuser" not in verb.uns
            and "query" not in verb.uns["statools"]["runs"]["stadiffuser"]
            ["output_keys"])


def check_stavag(ad, V):
    gx, gy = np.meshgrid(np.arange(12) * 100.0, np.arange(10) * 100.0)
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    rng = np.random.RandomState(0)
    x = rng.poisson(2.0, size=(120, 300)).astype(np.float32)
    x[:, :10] += (coords[:, 0] / 100.0)[:, None] * 2.0
    x[:, 10:20] += (coords[:, 1] / 100.0)[:, None] * 2.0
    common = {"n_hvg": 500, "num_perm": 1}

    def make():
        a = adata_of(ad, x, coords)
        a.var_names = [f"g{i}" for i in range(300)]
        return a

    direct = make()
    st.stavag(direct, **common)
    verb = make()
    st.link(verb, radius=150)
    st.dynamics(verb, method="stavag", **common)
    V.claim("stavag verb carries direct results",
            deep_same(verb.uns["dvgs_stavag"], direct.uns["STAVAG_dvgs"])
            and deep_same(verb.uns["modules_stavag"],
                          direct.uns["STAVAG_modules"])
            and deep_same(verb.uns["summary_stavag"],
                          direct.uns["STAVAG_summary"]))
    V.claim("stavag role keys and record",
            "STAVAG_dvgs" not in verb.uns
            and "STAVAG_modules" not in verb.uns
            and "STAVAG_tvgs" not in verb.uns
            and "STAVAG_summary" not in verb.uns
            and resolution_radius(verb, "stavag") == {"radius": 150})


CHECKS = (
    ("stamarker", check_stamarker),
    ("seareg", check_seareg),
    ("staligner", check_staligner),
    ("stamapper", check_stamapper),
    ("stascan", check_stascan),
    ("stavelo", check_stavelo),
    ("stage", check_stage),
    ("stadiffuser", check_stadiffuser),
    ("stavag", check_stavag),
)


def main():
    print("statools verbs: phase-2 method wiring\n")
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
