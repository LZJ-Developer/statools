"""Second column for stavelo: the authors' own trainer, on the same input.

The port's L2 run reported a fit of cos(ds) 0.017 / cos(du) 0.042 -- the
velocity field it learns is barely correlated with the observed moments, and
1,000 epochs only moved the objective from 1.9785 to 1.9404. Two explanations
fit that, and they are cheap to tell apart: the port's training is wrong, or
this objective on this data does not get further. Running upstream's
``train_STAVelo`` on the port's own prepared matrices decides it.

The fit numbers *are* one quantity across the two sides, not two conventions:
upstream's ``utils._obs_deriv`` is ``W @ X - X`` with a row-normalised
inverse-distance ``W``, which is exactly what ``tools/run_l2_stavelo.py``
builds before training. So both velocities are scored against the same target
and with the same cosine (torch clamps the denominator at 1e-8, every row
counts -- see ``cos_rows`` in the port driver).

    <torch env> STAVELO_SRC=<vendored STAVelo> \
        python tools/run_torch_stavelo.py input.npz [n_epochs]

``input.npz`` comes from ``tools/run_l2_stavelo.py <epochs> 1000 --dump=...``.
"""
import os
import sys

import numpy as np


def cos_rows(a, b):
    na = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
    nb = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
    return (a * b).sum(1) / (na * nb)


def main(argv):
    path = argv[1]
    epochs = int(argv[2]) if len(argv) > 2 else 1000
    src = os.environ.get("STAVELO_SRC")
    if src:
        sys.path.insert(0, src)
    import anndata as ad
    import STAVelo as stv

    d = np.load(path)
    s, u = np.asarray(d["s"], np.float32), np.asarray(d["u"], np.float32)
    ds, du = np.asarray(d["ds"], np.float32), np.asarray(d["du"], np.float32)
    coords, src_e = np.asarray(d["coords"]), np.asarray(d["src"])
    dst_e = np.asarray(d["dst"])
    n, F = s.shape
    a = ad.AnnData(X=s.copy())
    a.obsm["spatial"] = coords
    a.layers["spliced"] = s
    a.layers["unspliced"] = u
    stv.Cal_Spatial_Net(a, rad_cutoff=150)
    print(f"input {n} spots x {F} genes; Spatial_Net "
          f"{a.uns['Spatial_Net'].shape[0]} edges (port graph {src_e.size})")

    a = stv.train_STAVelo(a, loss_type="cosine", w1=1, w2=1, random_seed=1234,
                          n_epochs=epochs, save_loss=True, verbose=True,
                          device="cuda:0")
    idx = np.asarray([int(x) for x in a.obs_names])
    if idx.size != n:
        raise SystemExit(f"{n - idx.size} spots lost their Spatial_Net row; "
                         f"the two sides would be scoring different spots")
    rate = np.asarray(a.obsm["rate"], np.float64)
    alpha, beta, gamma = rate[:, :F], rate[:, F:2 * F], rate[:, 2 * F:]
    v = beta * u - gamma * s            # ds_pred, as `layers['velocity']`
    v_du = alpha - beta * u             # du_pred, never written out upstream
    fit_ds = cos_rows(v, ds).mean()
    fit_du = cos_rows(v_du, du).mean()
    fit = f"cos(ds) {fit_ds:.3f}  cos(du) {fit_du:.3f}"
    acc = np.zeros_like(v)
    np.add.at(acc, src_e, v[dst_e])
    cnt = np.bincount(src_e, minlength=n)
    smooth = cos_rows(v, acc / np.maximum(cnt, 1)[:, None]).mean()

    print(f"\n{'tutorial':>22s}  no number (velocity field + velocity_graph)")
    print(f"{'upstream':>22s}  fit {fit}  smooth {smooth:.3f}")
    print(f"{'  its own loss':>22s}  "
          f"{float(np.asarray(a.uns['STAVelo_loss'])):.4f}"
          f"  (= mean(1-cos ds) + mean(1-cos du))")
    print(f"{'port (same input)':>22s}  cos(ds) 0.017  cos(du) 0.042  "
          f"loss 1.9404")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
