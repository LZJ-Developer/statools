"""stage's upstream run on the port's input: the L2 middle column.

``run_l2_stage.py`` gives the port's Pearson numbers on Tutorial 1's section,
but the tutorial prints no number to compare them against -- it shows a
boxplot. The comparable reference is **upstream on the same input, the same
split, the same batches, the same projections, the same epochs**: the vendored
``Encoder``/``Decoder`` and ``loss1``/``loss2``/``sliced_wasserstein_distance``
with upstream's optimisers, losses and schedule (``model.py:220-283``).

The input comes from ``run_l2_stage.py``'s dump, so both sides train on the
same matrix and the same ``array_col/array_row / 77`` coordinates. The split
and the batch order are regenerated from ``RandomState(1234)`` in the same
order the driver draws them, and ``np.random.seed(1234)`` makes the SWD
projections the same draws. The initial weights are upstream's own (torch's
default initialisation), which is what the tutorial ran -- not the port's.

Readouts, in the driver's order:

* ``decoder(coords)`` in **eval** mode -- ``model.py:270``, the tutorial's
  path and the axis of its boxplot, on running batch-norm estimates;
* ``decoder(coords)`` with **batch** statistics -- the port's ``decode``, which
  keeps no running estimates; the two differ only by that deviation;
* the encoder round trip, the port's other readout.

If the dump also holds the port's predictions, the per-gene Pearson between
the two recovered profiles is reported: it says whether the two
implementations landed on the same recovery, not just equally good ones.

    STAGE_SRC=/path/to/stage/STAGE <torch-env>/bin/python \\
        tools/run_torch_stage.py --data /tmp/stage_l2.npz [--epochs 200]
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np


def pearson_cols(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    den[den == 0] = np.nan
    return (a * b).sum(0) / den


def describe(tag, r):
    print(f"{tag}: median {np.nanmedian(r):.3f}, "
          f"p10 {np.nanpercentile(r, 10):.3f}, "
          f"p90 {np.nanpercentile(r, 90):.3f}")


def load_upstream(src):
    if not os.path.isdir(os.path.join(src, "STAGE")):
        raise SystemExit(f"{src}/STAGE is not a directory; STAGE_SRC must hold it")
    sys.path.insert(0, src)
    from STAGE.loss import (
        loss1,
        loss2,
        sliced_wasserstein_distance,
    )
    from STAGE.model import Decoder, Encoder
    return Encoder, Decoder, loss1, loss2, sliced_wasserstein_distance


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the driver's dump.npz")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--save", help="write the recovered profiles to this npz")
    args = ap.parse_args(argv)

    import torch
    from torch.autograd import Variable

    src = os.environ.get("STAGE_SRC")
    if not src:
        raise SystemExit("set STAGE_SRC to the directory containing STAGE/")
    Encoder, Decoder, loss1, loss2, swd = load_upstream(src)

    d = np.load(args.data)
    matrix, coords, train = d["matrix"], d["coords"], d["train"]
    n, genes = matrix.shape
    X_DIM = coords.shape[1]
    print(f"{n} spots, train on {train.size}, {genes} genes, "
          f"{args.epochs} epochs x {args.batch}")

    # the driver's own draws, in its own order: split, then one permutation
    # per epoch
    rng = np.random.RandomState(1234)
    same_train = rng.choice(n, size=train.size, replace=False)
    assert np.array_equal(same_train, train), "the split is not RandomState(1234)"
    np.random.seed(1234)  # SWD projections

    encoder, decoder = Encoder(genes, X_DIM), Decoder(genes, X_DIM)
    encoder.train()
    decoder.train()
    enc_optim = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=1e-3)
    enc_sche = torch.optim.lr_scheduler.StepLR(enc_optim, step_size=500, gamma=1)
    dec_sche = torch.optim.lr_scheduler.StepLR(dec_optim, step_size=500, gamma=1)

    steps = 0
    for _epoch in range(args.epochs):
        perm = rng.permutation(train)
        for start in range(0, train.size - args.batch + 1, args.batch):
            idx = perm[start:start + args.batch]
            xdata = Variable(torch.from_numpy(matrix[idx].copy()))
            xlabel = Variable(torch.from_numpy(coords[idx].copy()))
            enc_optim.zero_grad()
            dec_optim.zero_grad()
            latent = encoder(xdata, True)
            latent_loss = (loss1(latent, xlabel)
                           + 0.1 * swd(latent, xlabel, 1000))
            xrecon = decoder(latent, True)
            recon_loss = loss2(xrecon, xdata) + 0.1 * loss1(xrecon, xdata)
            total = 0.1 * latent_loss + 0.1 * 0.1 * recon_loss
            total.backward()
            enc_optim.step()
            dec_optim.step()
            enc_sche.step()
            dec_sche.step()
            steps += 1
    print(f"\n{steps} steps")

    tcoords = torch.from_numpy(coords)
    tmatrix = torch.from_numpy(matrix)

    # readout B first: the port's decode uses batch statistics, which is train
    # mode here -- and train-mode batch norm moves the running estimates the
    # tutorial's readout depends on, so the state is put back afterwards
    was = copy.deepcopy(decoder.state_dict())
    decoder.train()
    with torch.no_grad():
        dec_batch = decoder(tcoords, True).numpy()
    decoder.load_state_dict(was)

    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        dec_eval = decoder(tcoords, True).numpy()
        rec = np.empty_like(matrix)
        for start in range(0, n, args.batch):
            idx = np.arange(start, min(start + args.batch, n))
            rec[idx] = decoder(encoder(tmatrix[idx], True), True).numpy()

    print()
    describe("decoder(coords), eval mode   (tutorial path)", pearson_cols(dec_eval, matrix))
    describe("decoder(coords), batch stats (port decode)", pearson_cols(dec_batch, matrix))
    describe("encoder round trip          (port readout)", pearson_cols(rec, matrix))

    if "dec" in d.files:
        # did the two land on the same recovery, not just equally good ones?
        r = pearson_cols(dec_eval, d["dec"])
        print(f"\nport vs upstream, per-gene Pearson: median "
              f"{np.nanmedian(r):.3f}")

    if args.save:
        np.savez(args.save, dec_eval=dec_eval, dec_batch=dec_batch, rec=rec,
                 steps=steps)
        print(f"saved to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
