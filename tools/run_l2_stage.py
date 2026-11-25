"""L2 for stage on Tutorial 1's section: recover expression from coordinates.

The tutorial prints no number -- it shows a Pearson boxplot over the 3,000
HVGs -- so the bar is the tutorial's protocol on the tutorial's input, with
the tutorial's parameters (`down_ratio=0.5`, `coord_sf=77`, `batch_size=512`,
`seed=1234`, `w_recon=w_w=w_l1=0.1`). The budget is the one protocol value
this does not take from the tutorial, which trains 10,000 epochs: the driver's
default is 30 and the recorded port/upstream pair ran 200, so the pair measures
agreement at a far smaller budget than the published fit.

* coordinates are the 10x **array grid** (`array_col, array_row`), not the
  pixel `spatial` embedding, divided by 77 -- `utils.recovery_coord` and
  `model.py:191`;
* half the spots are drawn at random and only those are trained on;
* the score is a **per-gene** Pearson across spots, the axis the tutorial's
  boxplot uses (`pearsonr(adata_stage[:, gene], adata[:, gene])`).

One deviation, and it is the port's: `model.py:270` decodes at the held-out
coordinates with `decoder(normed_fill_coor_df)` -- a decoder-only forward.
The kernel now has that entry (`Stage.decode`), so both readouts are printed:
the tutorial's `decoder(coords)` and the encoder round trip. They are not the
same number, and the tutorial's boxplot is the former.

Upstream decodes with `decoder.eval()` on running batch-norm estimates; this
kernel keeps no running estimates, so `decode` uses the batch's statistics.
That is a real deviation, not a rounding difference.

The sliced-Wasserstein projections come from numpy's ambient RNG on both sides,
so the global seed is set to 1234 (the same seed the tutorial passes) before
training: `tools/run_torch_stage.py` seeds the same stream and therefore draws
the same 1000 x 2 projection at every step. With the third argument the input,
the split and both readouts are dumped for that reference run:

    python tools/run_l2_stage.py [n_epochs] [batch] [dump.npz]
    <torch-env>/bin/python tools/run_torch_stage.py --data dump.npz
"""
import sys
import time

import anndata as ad
import numpy as np
from _data import data

from statools.kernels.stage import Stage
from statools.stagate import _prepare

SPOTS = data("dlpfc/DLPFC_151676.h5ad")
COORD_SF = 77.0
DOWN_RATIO = 0.5


def pearson_cols(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    den[den == 0] = np.nan
    return (a * b).sum(0) / den


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 30
    batch = int(argv[2]) if len(argv) > 2 else 512
    adata = ad.read_h5ad(SPOTS)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    matrix, _ = _prepare(np.asarray(x, np.float32), 3000, "seurat")
    coords = np.asarray(adata.obs[["array_col", "array_row"]], np.float32)
    coords = coords / COORD_SF
    full = coords

    rng = np.random.RandomState(1234)
    n = matrix.shape[0]
    train = rng.choice(n, size=round(DOWN_RATIO * n), replace=False)
    print(f"{n} spots, train on {train.size} (down_ratio {DOWN_RATIO}), "
          f"{matrix.shape[1]} genes, coord range "
          f"{full.min(0).round(2)}..{full.max(0).round(2)}")

    np.random.seed(1234)  # the SWD projection stream; see the docstring
    t0 = time.perf_counter()
    model = Stage(batch=batch, genes=matrix.shape[1], xd=2, seed=1234)
    steps = 0
    for epoch in range(epochs):
        perm = rng.permutation(train)
        for start in range(0, train.size - batch + 1, batch):
            idx = perm[start:start + batch]
            model.set_batch(matrix[idx], coords[idx])
            model.step()
            steps += 1
    train_s = time.perf_counter() - t0

    # readout A: the encoder/decoder round trip at every spot. Not the
    # tutorial's path -- it sees the data it is scored on through the encoder.
    pred = np.zeros_like(matrix)
    lat_err = []
    for start in range(0, n, batch):
        idx = np.arange(start, min(start + batch, n))
        model.set_batch(matrix[idx], full[idx])
        model.step(update=False, stop="forward")
        pred[idx] = np.asarray(model.dev.read("rec", (idx.size,
                                                      matrix.shape[1])))
        z = np.asarray(model.dev.read("z", (idx.size, 2)))
        lat_err.append(np.abs(z - full[idx]).max(1))
    lat_err = np.concatenate(lat_err)

    # readout B: model.py:270, `decoder(normed_fill_coor_df)` at every spot,
    # which is what the tutorial's Pearson boxplot is drawn from. No encoder.
    dec = np.zeros_like(matrix)
    for start in range(0, n, batch):
        idx = np.arange(start, min(start + batch, n))
        dec[idx] = model.decode(full[idx])

    r = pearson_cols(pred, matrix)
    rd = pearson_cols(dec, matrix)
    # control: what per-gene Pearson a purely spatial smoother gets for free.
    # kNN rather than a radius: the unit-box coordinates make any fixed radius
    # either empty or all-pairs.
    from sklearn.neighbors import NearestNeighbors
    _d, nn = NearestNeighbors(n_neighbors=8).fit(full).kneighbors(full)
    smooth = matrix[nn[:, 1:]].mean(1)
    rs = pearson_cols(smooth, matrix)
    print(f"\n{steps} steps in {train_s:.1f} s")
    print(f"control, 1-hop spatial mean: per-gene Pearson median "
          f"{np.nanmedian(rs):.3f}")
    print(f"latent |z - coord|: median {np.median(lat_err):.3f}, "
          f"max {lat_err.max():.3f}   (coord span {np.ptp(full, 0).max():.2f})")
    print(f"encoder round trip (all {n} spots): median {np.nanmedian(r):.3f}, "
          f"p10 {np.nanpercentile(r, 10):.3f}, p90 {np.nanpercentile(r, 90):.3f}")
    print(f"decoder(coords)    (all {n} spots): median {np.nanmedian(rd):.3f}, "
          f"p10 {np.nanpercentile(rd, 10):.3f}, p90 {np.nanpercentile(rd, 90):.3f}")
    if len(argv) > 3:
        np.savez(argv[3], matrix=matrix, coords=full, train=train,
                 pred=pred, dec=dec)
        print(f"dumped to {argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
