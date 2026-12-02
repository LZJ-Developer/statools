"""L2 for stadiffuser on tutorial T1 (DLPFC 151676, single slice).

The tutorial prints no number -- it shows a denoised expression map and a
Pearson violin -- so the two bars here are the model's own objective and one
trivial baseline it has to beat:

1. the graph autoencoder (`SpaAE`, `gat_dim=[512,32]`) has to reconstruct the
   3,000 HVGs from its 32-d latent: per-gene Pearson of the reconstruction;
2. the DDPM denoiser has to predict the noise it was given. Its loss is
   `mean((eps_pred - eps)^2)` over unit-variance noise, so predicting zero
   scores **1.000 by construction** -- a denoiser that has learned nothing
   still has to fall away from that, and one with a mis-wired timestep
   embedding does not.

Parameters are the tutorial's (`rad_cutoff=150`, `division=125`,
`num_train_timesteps=1000`, lr 1e-4, wd 1e-6, clip 5). Two deviations, both
forced by the port's shape: the autoencoder is trained for tens of epochs
rather than 500, and the denoiser sees all spots in one batch because
`Simulate` builds its spatial table once, at construction, from one fixed
coordinate array.

    python tools/run_l2_stadiffuser.py [ae_epochs] [denoise_steps]
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data

from statools._graph import require_radius as _require_radius
from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, Train, init_ae_weights, init_weights
from statools.stagate import _prepare
from statools.stagate import _radius_graph as _graph

H5 = (data("tutorial/stadiffuser/adata_raw.h5ad"))
RAD = 150.0
DIV = 125.0


def pearson_cols(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    den[den == 0] = np.nan
    return (a * b).sum(0) / den


def main(argv):
    ae_epochs = int(argv[1]) if len(argv) > 1 else 30
    dn_steps = int(argv[2]) if len(argv) > 2 else 100
    n_spots = int(argv[3]) if len(argv) > 3 else 0
    adata = ad.read_h5ad(H5)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    coords = np.asarray(adata.obsm["spatial"], np.float64)
    rad = RAD
    if n_spots and n_spots < coords.shape[0]:
        keep = np.sort(np.random.RandomState(0).choice(
            coords.shape[0], n_spots, replace=False))
        x, coords = x[keep], coords[keep]
        # The tutorial's 150 is a distance in the full section's spacing; a
        # subsample is sparser, so the same 150 leaves a median degree of 1
        # and the graph builder refuses it. That is an artefact of the
        # smoke's subsample, not of the entry: derive the radius from the
        # subsample's own spacing (2x its median NN distance, the shared rule).
        rad = float(_require_radius(coords, None)[0])
        print(f"subsampled to {n_spots} spots (the tutorial's 3,431 exceed "
              f"the workgroup cap in the conv backward; see the doc); "
              f"radius re-derived for the subsample: {rad:.1f}")
    matrix, _ = _prepare(np.asarray(x, np.float32), 3000, "seurat")
    n, G = matrix.shape
    src, dst, _d, med = _graph(coords, rad)
    print(f"{n} spots x {G} genes, graph radius {rad:.0f}: {src.size} edges "
          f"(tutorial: 19966 at radius {RAD:.0f}), median degree {med}")

    dev = Device()
    rng = np.random.RandomState(1234)

    # ---- 1. the autoencoder -------------------------------------------
    ae_s = 0.0
    if ae_epochs > 0:
        t0 = time.perf_counter()
        w_ae = init_ae_weights(rng, G)
        ae = Autoencoder(dev, n, w_ae, src, dst)
        for e in range(ae_epochs):
            s = ae.train_step(matrix)
            if e in (0, ae_epochs - 1):
                print(f"  ae epoch {e + 1:3d}  stats {np.round(s, 4).tolist()}")
        ae.forward(matrix)
        recon = ae.recon()
        z = np.asarray(ae.latent(), np.float32)
        r = pearson_cols(recon, matrix)
        ae_s = time.perf_counter() - t0
        print(f"AE: {ae_epochs} epochs in {ae_s:.1f} s, latent {z.shape}, "
              f"recon per-gene Pearson median {np.nanmedian(r):.3f}")
        # That number means nothing without a ceiling: PCA to the same width is
        # the best a 32-d linear decoder can do on this matrix, and the authors'
        # own model lands at 0.100 here (run_torch_stadiffuser.py). Read it as a
        # fraction of this, not against 1.
        from sklearn.decomposition import PCA
        width = min(z.shape[1], matrix.shape[0] - 1, matrix.shape[1])
        pca = PCA(n_components=width, random_state=0)
        ceiling = np.nanmedian(pearson_cols(
            pca.inverse_transform(pca.fit_transform(matrix)).astype(np.float32),
            matrix))
        print(f"    ceiling: PCA({width}) on the same matrix is "
              f"{ceiling:.3f} per-gene Pearson, so the recon reaches "
              f"{100 * np.nanmedian(r) / ceiling:.0f}% of it")
    else:
        # the AE's SelfAttention is dense over spots (n x n) and its two
        # unpaced dispatches exceed the workgroup cap at this n; PCA stands in
        # so the denoiser can be measured on its own.
        from sklearn.decomposition import PCA
        z = PCA(n_components=32, random_state=0).fit_transform(matrix)
        z = (z / z.std(0, keepdims=True)).astype(np.float32)
        r = np.array([np.nan])
        print(f"AE skipped: PCA(32) stand-in latent {z.shape} "
              f"(dense attention does not dispatch at n={n})")

    # ---- 2. the denoiser ----------------------------------------------
    q = np.round((coords - coords.min(0)) / DIV).astype(np.int64)
    print(f"quantized coords (division {DIV}): max {q.max(0)} "
          f"(pos_enc has 1000 rows)")
    train = Train(dev, n, init_weights(rng), q, lr=1e-4, wd=1e-6, max_norm=5.0)
    t1 = time.perf_counter()
    hist = []
    for step in range(dn_steps):
        noise = rng.randn(n * 32).astype(np.float32)
        ts = rng.randint(0, 1000, n)
        s = train.train_step(z.reshape(-1), noise, ts)
        hist.append(float(s[0]))
        if step in (0, 9, dn_steps - 1):
            print(f"  denoise step {step + 1:4d}  loss {hist[-1]:.4f}")
    dn_s = time.perf_counter() - t1
    print(f"\n{'tutorial':>22s}  no number (denoised map + Pearson violin)")
    print(f"{'port AE':>22s}  recon per-gene Pearson median "
          f"{np.nanmedian(r):.3f}   ({ae_s:.1f} s)")
    if hist:
        # unit-variance noise, so predicting zero scores mean(noise^2) ~ 1
        base = float(np.mean(noise ** 2))
        print(f"{'port denoiser':>22s}  loss {hist[0]:.4f} -> {hist[-1]:.4f} "
              f"in {dn_steps} steps ({dn_s:.1f} s); predicting zero scores "
              f"~{base:.3f}")
    else:
        print(f"{'port denoiser':>22s}  skipped (0 steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
