"""L2 for stalocator on tutorial T2 (human MTG scRNA-seq -> DLPFC 151673).

Both halves of ``Model.train``, on the tutorial's own two files with the
tutorial's own weights::

    integration   z_A, z_B, both fakes, two discriminators, nine losses
                  5,000 steps   (train_epoch=10000 x cut_steps=0.5)
                  -> ``JointStep``
    localization  m_B = E_s(z_B), s_Brecon = D_s(m_B)
                  loss_lat = L1(m_B, c_B) + 0.1*SWD(m_B, c_B)
                  loss_rec = MSE(s_Brecon, z_B) + 0.1*L1(s_Brecon, z_B)
                  5,000 steps
                  -> ``SiteStep``

then the tutorial's readout: ``map_A = E_s(E_A(x_A)) * sf_coord`` for every
reference cell, the keep filter (predicted position within ``rad_cutoff`` of a
spot), and the per-cell-type distance from each predicted cell to the nearest
**WM** spot -- the boxplot the notebook draws.

Weights: ``lambdacos=2, lambdaSWD=5`` are the integration weights the notebook
passes; ``lambdalat=10, lambdarec=0.1`` belong to the *localization* phase and
never reach ``JointStep``. ``lambdaAE``/``lambdaLA``/``lambdaGAN`` are not
passed by the notebook and stay at their class defaults (10 / 10 / 1).

Two stages, because no single interpreter has both scanpy and the port:

    # 1, in an env with scanpy + scikit-misc
    python tools/run_l2_stalocator.py --prep
    # 2, in the statools env
    python tools/run_l2_stalocator.py [steps] [--init=<torch_init.npz>]
"""
import json
import sys
import time

import numpy as np
from _data import data

ROOT = data("tutorial/stalocator")
TRUTH = (data("tutorial/stagate/Data/DLPFC_annotations/151673_truth.txt"))
EMB = "/tmp/l2_stalocator/emb.npz"

SELECT_POP = ["L2/3 IT", "L4 IT", "L5 ET", "L5 IT", "L5/6 NP", "L6 CT",
              "L6 IT", "L6 IT Car3", "Oligodendrocyte"]

TUTORIAL = {
    "batch_size": 200,
    "train_epoch": 10000,
    "cut_steps": 0.5,
    "sf_coord": 6000,
    "rad_cutoff": 140 / np.sqrt(3),
    "seed": 123,
    "lambdacos": 2.0,
    "lambdaSWD": 5.0,
    "lambdalat": 10.0,     # localization phase only
    "lambdarec": 0.1,      # localization phase only
    "ot": False,
    # class defaults the notebook does not override
    "lambdaGAN": 1.0,
    "lambdaAE": 10.0,
    "lambdaLA": 10.0,
    "npcs": 30,
    "n_latent": 20,
    "n_coord": 2,
    "hvg_num": 4000,
}


def prep(ref_path, tgt_path, out_npz):
    """Upstream's preprocess, transcribed; also the labels the readout needs."""
    import os

    import anndata as ad
    import pandas as pd
    import scanpy as sc
    from sklearn.decomposition import PCA

    ref = ad.read_h5ad(ref_path)
    tgt = ad.read_h5ad(tgt_path)
    for frame in (ref, tgt):
        sc.pp.filter_genes(frame, min_cells=3)
    print(f"reference {ref.shape}, section {tgt.shape}")

    # model.py:111-121 -- ranks come from the *raw counts*, which is why
    # seurat_v3 (and scikit-misc) is required
    hvg = []
    for frame in (ref, tgt):
        sc.pp.highly_variable_genes(frame, flavor="seurat_v3",
                                    n_top_genes=TUTORIAL["hvg_num"])
        ranked = frame.var[frame.var.highly_variable].sort_values(
            by="highly_variable_rank")
        hvg.append(ranked.index)
    shared = hvg[0].intersection(hvg[1])
    print(f"HVG {len(hvg[0])} / {len(hvg[1])} -> {len(shared)} shared")
    if len(shared) < 100:
        raise SystemExit(f"too_few_hvgs: {len(shared)} shared")

    blocks = []
    for frame in (ref, tgt):
        sc.pp.normalize_total(frame, target_sum=1e4)
        sc.pp.log1p(frame)
        block = frame[:, shared].copy()
        sc.pp.scale(block, max_value=10)
        blocks.append(block)
    total = blocks[0].concatenate(blocks[1], index_unique=None)
    pca = PCA(n_components=TUTORIAL["npcs"], svd_solver="arpack",
              random_state=0)
    total.obsm["X_pca"] = pca.fit_transform(total.X)
    n_a = blocks[0].shape[0]
    emb_a = np.ascontiguousarray(total.obsm["X_pca"][:n_a], np.float32)
    emb_b = np.ascontiguousarray(total.obsm["X_pca"][n_a:], np.float32)
    coords = np.asarray(tgt.obsm["spatial"], dtype=np.float64)[:, :2]
    truth = pd.read_csv(TRUTH, sep="\t", header=None, index_col=0)
    truth.columns = ["layer"]
    layers = truth.loc[tgt.obs_names, "layer"].astype(str).values
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, emb_A=emb_a, emb_B=emb_b,
             coord_B=np.ascontiguousarray(
                 coords / TUTORIAL["sf_coord"], np.float32),
             coords_raw_B=coords,
             celltype_A=ref.obs["celltype"].astype(str).values,
             layers_B=layers)
    print(f"emb_A {emb_a.shape}  emb_B {emb_b.shape}  -> {out_npz}")
    print(f"WM spots {(layers == 'WM').sum()} / {len(layers)}; "
          f"PC variance {pca.explained_variance_ratio_.sum():.3f}")


def _upload(dev, buf, arr):
    dev.queue.write_buffer(buf, 0,
                           np.ascontiguousarray(arr, np.float32).tobytes())


def load_joint_init(js, path):
    """torch's initial E_A/E_B/G_A/G_B/D_A/D_B into the port's buffers."""
    w = np.load(path)
    alias = {"W1": "W_1", "b1": "b_1", "W2": "W_2", "b2": "b_2",
             "W3": "W_3", "b3": "b_3"}
    for net, nm in ((js.EA, "EA"), (js.EB, "EB"), (js.GA, "GA"), (js.GB, "GB")):
        for k in net.init:
            _upload(js.dev, js.b[net.nm(k)], w[f"{nm}_{alias[k]}"])
    for net, nm in ((js.DA, "DA"), (js.DB, "DB")):
        for k in net.init:
            _upload(js.dev, net.b[k], w[f"{nm}_{alias[k]}"])
    js.dev.queue.submit([])
    print(f"joint init from {path}")


def load_site_init(ss, path):
    """torch's initial E_s/D_s: ``fc{i}.weight`` -> ``ES{i}_W``, bn -> gamma/beta."""
    w = np.load(path)
    pairs = (("weight", "W"), ("bias", "b"), ("bn_weight", "gamma"),
             ("bn_bias", "beta"))
    for stack, pre in ((ss.ES, "Es"), (ss.DS, "Ds")):
        for i in range(1, 6):
            tag = f"{stack.name}{i}"
            for tname, pname in pairs:
                key = f"{pre}_fc{i}_{tname}"
                if key in w:
                    _upload(ss.dev, ss.b[f"{tag}_{pname}"], w[key])
    ss.dev.queue.submit([])
    print(f"site init from {path}")


def _draw_site(dev, K, C, rng):
    a = rng.normal(size=(K, C))
    return (a / np.sqrt((a ** 2).sum(axis=1, keepdims=True))).astype(np.float32)


def main(argv):
    if "--prep" in argv:
        prep(f"{ROOT}/MTG_scRNAseq_down_1w.h5ad", f"{ROOT}/DLPFC_151673.h5ad",
             next((a.split("=", 1)[1] for a in argv if a.startswith("--emb=")),
                  EMB))
        return 0

    from statools.kernels.core import Device
    from statools.kernels.stalocator import JointStep, SiteStep

    npz = next((a.split("=", 1)[1] for a in argv if a.startswith("--emb=")),
               EMB)
    init = next((a.split("=", 1)[1] for a in argv
                 if a.startswith("--init=")), None)
    site_init = next((a.split("=", 1)[1] for a in argv
                      if a.startswith("--site-init=")),
                     "/tmp/l2_stalocator/torch_site_init.npz")
    steps = next((int(a) for a in argv[1:] if a.isdigit()), 0)
    # ``--seed`` moves the batch sampler and the sliced-Wasserstein projection
    # stream, and nothing else -- the weights still come from ``--init``. That
    # is the same protocol as re-running upstream under a new sampling seed,
    # which is what the tutorial's boxplot has to be judged against.
    seed = next((int(a.split("=", 1)[1]) for a in argv
                 if a.startswith("--seed=")), TUTORIAL["seed"])
    out_json = next((a.split("=", 1)[1] for a in argv
                     if a.startswith("--json=")), None)

    data = np.load(npz, allow_pickle=True)
    emb_a, emb_b = data["emb_A"], data["emb_B"]
    coord_b = data["coord_B"]
    coords_raw = data["coords_raw_B"]
    celltype = data["celltype_A"]
    layers = data["layers_B"]

    dev = Device()
    n, L, C = TUTORIAL["batch_size"], TUTORIAL["n_latent"], TUTORIAL["npcs"]
    js = JointStep(dev, n, d=C, L=L, seed=seed,
                   ot=TUTORIAL["ot"], lamGAN=TUTORIAL["lambdaGAN"],
                   lamcos=TUTORIAL["lambdacos"], lamAE=TUTORIAL["lambdaAE"],
                   lamLA=TUTORIAL["lambdaLA"], lamSWD=TUTORIAL["lambdaSWD"])
    if init:
        load_joint_init(js, init)

    full = int(TUTORIAL["train_epoch"] * TUTORIAL["cut_steps"])
    steps = min(steps or full, full)
    rng = np.random.RandomState(seed)

    # ---- integration phase -------------------------------------------
    t0 = time.perf_counter()
    for j in range(steps):
        ia = rng.choice(len(emb_a), n)
        ib = rng.choice(len(emb_b), n)
        js.set_inputs(emb_a[ia], emb_b[ib])
        loss = js.step(reg="wu" if j <= 5 else "mg")
        if j % 500 == 0 or j == steps - 1:
            print(f"[integ] {j:5d}  G {loss['G']:8.4f}  D {loss['D']:7.4f}  "
                  f"GAN {loss['GAN']:6.3f}  cos {loss['cos']:6.3f}  "
                  f"AE {loss['AE']:8.4f}  LA {loss['LA']:6.3f}  "
                  f"SWD {loss['SWD']:6.3f}  {time.perf_counter() - t0:6.1f}s")
    integ_s = time.perf_counter() - t0

    # ---- localization phase ------------------------------------------
    ss = SiteStep(dev, n, L=L, n_coord=TUTORIAL["n_coord"],
                  seed=seed, K=500,
                  lambdalat=TUTORIAL["lambdalat"],
                  lambdarec=TUTORIAL["lambdarec"])
    try:
        load_site_init(ss, site_init)
    except FileNotFoundError:
        print(f"site init {site_init} missing; from the port's own draw")
    t1 = time.perf_counter()
    for j in range(steps):
        ib = rng.choice(len(emb_b), n)
        ss.set_inputs(js.encode(emb_b[ib], which="B"), coord_b[ib])
        loss = ss.step()
        if j % 500 == 0 or j == steps - 1:
            print(f"[site ] {j:5d}  S {loss['S']:8.4f}  lat {loss['lat']:7.4f}  "
                  f"rec {loss['rec']:7.4f}  L1 {loss['L1_lat']:6.3f}  "
                  f"SWD {loss['SWD']:6.3f}  MSE {loss['MSE']:7.4f}  "
                  f"{time.perf_counter() - t1:6.1f}s")
    site_s = time.perf_counter() - t1

    # ---- the tutorial's readout --------------------------------------
    z_all = js.encode(emb_a)
    map_a = ss.localize(z_all).astype(np.float64) * TUTORIAL["sf_coord"]
    map_b = ss.localize(js.encode(emb_b, which="B")).astype(np.float64) \
        * TUTORIAL["sf_coord"]
    # where the section's own spots land: a self-consistency number, not a
    # tutorial readout (the boxplot above is)
    dself = []
    for lo in range(0, len(map_b), 2000):
        hi = min(lo + 2000, len(map_b))
        blk = np.sqrt(((map_b[lo:hi, None, :] - coords_raw[None, :, :]) ** 2)
                      .sum(-1))
        dself.append(blk.min(axis=1))
    dself = np.concatenate(dself)
    print(f"map_B to nearest spot: median {np.median(dself):.1f}, "
          f"p90 {np.percentile(dself, 90):.1f} (section spans "
          f"{np.ptp(coords_raw[:, 0]):.0f} x {np.ptp(coords_raw[:, 1]):.0f})")

    # the dense matrix is 10,000 x 3,639; walk it in blocks instead
    keep = np.empty(len(map_a), bool)
    for lo in range(0, len(map_a), 2000):
        hi = min(lo + 2000, len(map_a))
        blk = np.sqrt(((map_a[lo:hi, None, :] - coords_raw[None, :, :]) ** 2)
                      .sum(-1))
        keep[lo:hi] = blk.min(axis=1) <= TUTORIAL["rad_cutoff"]
    print(f"\nkept {keep.sum()} / {len(keep)} reference cells")
    wm = coords_raw[layers == "WM"]
    print(f"WM spots {len(wm)} / {len(layers)}")
    print(f"{'cell type':>16s}  {'n':>5s}  {'median':>9s}  {'p25':>8s} "
          f"{'p75':>8s}")
    stats = {}
    for pop in SELECT_POP:
        sel = keep & (celltype == pop)
        if sel.sum() == 0:
            continue
        dd = np.sqrt(((map_a[sel][:, None, :] - wm[None, :, :]) ** 2)
                     .sum(-1)).min(axis=1)
        stats[pop] = [float(np.median(dd)), float(np.percentile(dd, 25)),
                      float(np.percentile(dd, 75))]
        print(f"{pop:>16s}  {sel.sum():5d}  {stats[pop][0]:9.1f}  "
              f"{stats[pop][1]:8.1f}  {stats[pop][2]:8.1f}")

    print(f"\ninteg {integ_s:.1f} s, site {site_s:.1f} s "
          f"({1000 * (integ_s + site_s) / (2 * steps):.2f} ms/step over both)")
    print(json.dumps(stats))
    if out_json:
        import os
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w") as fh:
            json.dump({"seed": seed, "kept": int(keep.sum()),
                       "map_b_median": float(np.median(dself)),
                       "stats": stats, "integ_s": integ_s, "site_s": site_s},
                      fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
