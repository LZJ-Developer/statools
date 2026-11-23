"""L2 for stascan on tutorial demo1 (Fawkner bowel).

The tutorial's Module 1 bar is `val_accuracy 0.8772` (0.8852 with Module 2's
pseudo-labelled spots added). The input is not AnnData: a full-resolution H&E,
a `tissue_positions_list.csv`, and two prelabelling tables (Seurat and
Cell2location).

This runs Module 1's own recipe -- 80x80 crops around each spot's pixel
coordinate (2 x `crop_size=40`), PIL NEAREST resize to 224, RGB/255, no mean
subtraction, VGG16 kernels from the Keras checkpoint, one head over the four
classes that survive prior selection:

    python tools/run_l2_stascan.py [epochs] [batch]

**The split is the tutorial's**, not ours: prior spots are the ones where the
two labellings agree (`joint` strategy), which is 288 of the 346 -- the number
the notebook prints -- and the four classes that remain are its `label_list`
(180/76/25/7). Per-class 20% test then gives 57 validation rows, the count the
tutorial's own `val_accuracy` values imply (0.8772 = 50/57, 0.6316 = 36/57).
An earlier version of this driver trained on all 346 labelled spots and
validated on 70, which is a different experiment.

Upstream leaves `np.random.shuffle` unseeded, so its 57 are one draw and this
is another; a difference of a few tenths of a percent between them is the draw.

    python tools/run_l2_stascan.py [epochs] [batch]
"""
import sys
import time
from pathlib import Path

import numpy as np
from _data import data
from PIL import Image

from statools.kernels.stascan_net import StascanNet, keras_conv_weights

ROOT = Path(data("tutorial/stascan"))
CROP = 40
TUTORIAL_ACC = 0.8772


def default_weights():
    for up in Path(__file__).resolve().parents:
        cand = (up / ".statools" / "cache"
                / "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5")
        if cand.is_file():
            return cand
    return None


def _prelabel(path):
    """``(header, barcode -> values)``. The two files order their columns
    differently, so agreement has to be compared by *name*, as upstream does
    (`maxtype_C == maxtype_S`), never by column index."""
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        out = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) == len(header) + 1:
                out[f[0]] = np.asarray([float(v) for v in f[1:]])
    return header, out


def load_spots():
    """Prior spots the way `PriorSpot_generator` picks them, plus their classes.

    The tutorial's default strategy is ``joint``: a spot is a *prior* spot when
    Seurat's and Cell2location's argmax agree (`preparation.py:204-224`), and
    only those are photographed, split and trained on. It prints "The number of
    prior spots : 288" for this slide; our earlier run took all 346 labelled
    spots, which is a different training set *and* a different validation set
    (70 rows instead of the tutorial's 57).

    The four classes that survive are exactly the tutorial's `label_list`
    (Epithelium / Fibroblasts / Muscularis / Neural) -- 180 / 76 / 25 / 7 -- so
    a per-class 20% test split is 36 + 15 + 5 + 1 = 57 rows, the same count the
    tutorial's log implies (0.8772 = 50/57, 0.6316 = 36/57).
    """
    pos = {}
    with open(ROOT / "tissue_positions_list.csv") as fh:
        for line in fh:
            f = line.strip().split(",")
            if len(f) < 6:
                continue
            pos[f[0]] = (float(f[4]), float(f[5]))
    h_seurat, seurat = _prelabel(ROOT / "Seurat_prelabelling.txt")
    h_cell2, cell2 = _prelabel(ROOT / "Cell2location_prelabelling.txt")
    class_at = {name: i for i, name in enumerate(h_seurat)}
    keep, y = [], []
    for barcode, values in seurat.items():
        other = cell2.get(barcode)
        if other is None or barcode not in pos:
            continue
        # names, not columns: the two tables order their columns differently
        mine = h_seurat[int(np.argmax(values))]
        theirs = h_cell2[int(np.argmax(other))]
        if mine != theirs:          # the two labellings disagree: not a prior
            continue
        keep.append(barcode)
        y.append(class_at[mine])
    print(f"prior spots (Seurat argmax == Cell2location argmax): {len(keep)}"
          f"  (tutorial prints 288)")
    return pos, np.asarray(y), keep, list(h_seurat)


def crops(pos, keep):
    img = np.asarray(Image.open(ROOT / "A6.jpg").convert("RGB"))
    out = np.zeros((len(keep), 224, 224, 3), np.float32)
    for i, b in enumerate(keep):
        row, col = pos[b]
        patch = img[int(row) - CROP:int(row) + CROP, int(col) - CROP:int(col) + CROP]
        out[i] = np.asarray(Image.fromarray(patch).resize(
            (224, 224), Image.NEAREST), np.float32) / 255.0
    return out


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 200
    batch = int(argv[2]) if len(argv) > 2 else 32
    path = default_weights()
    if path is None:
        print("missing_vgg16_weights: no .statools/cache checkpoint found")
        return 2
    pos, y, keep, types = load_spots()
    ok = y >= 0
    y, keep = y[ok], [b for b, k in zip(keep, ok) if k]
    present = sorted(set(y.tolist()))
    remap = {c: i for i, c in enumerate(present)}
    y = np.asarray([remap[v] for v in y])
    names = [types[c] for c in present]
    x = crops(pos, keep)
    print(f"{len(keep)} prior spots, {len(names)} classes {names}, "
          f"counts {np.bincount(y).tolist()}, crops {x.shape}")

    # upstream's split (`preparation.py:390-397`): shuffle each class's images,
    # move `int(len * 0.2)` of them to the test folder. Per class, so the test
    # set is stratified; upstream leaves `np.random.shuffle` unseeded, so this
    # draw is one of the ones the tutorial's own runs could have taken.
    rng = np.random.RandomState(0)
    tr, va = [], []
    for c in range(len(names)):
        idx_c = np.flatnonzero(y == c)
        perm = rng.permutation(idx_c)
        n_test = int(idx_c.size * 0.2)
        va.extend(perm[:n_test].tolist())
        tr.extend(perm[n_test:].tolist())
    tr, va = np.asarray(tr, np.int64), np.asarray(va, np.int64)
    print(f"per-class 20%: {tr.size} train / {va.size} test "
          f"(tutorial: 231 / 57)")
    model = StascanNet(len(names), batch=batch, size=224, seed=1234)
    W = keras_conv_weights(str(path))
    rng = np.random.RandomState(1234)
    W["classifier.1.weight"] = rng.normal(
        0, np.sqrt(2.0 / (512 * 49)), (256, 512 * 49)).astype(np.float32)
    W["classifier.1.bias"] = np.zeros(256, np.float32)
    W["classifier.4.weight"] = rng.normal(
        0, np.sqrt(2.0 / 256), (len(names), 256)).astype(np.float32)
    W["classifier.4.bias"] = np.zeros(len(names), np.float32)
    model.load_state_dict(W)

    t0 = time.perf_counter()
    val_batches = [(x[va[s:s + batch]], y[va[s:s + batch]])
                   for s in range(0, va.size, batch)]
    # `shuffle=True`: upstream's training loader reshuffles every epoch
    # (`model.py:235-237`). Handing `fit` one fixed batch list instead -- the
    # earlier version -- repeats the same tail batch (7 spots, one of them from
    # the 7-spot Neural class) 50 times under SGD momentum and the weights go
    # NaN by epoch 26, which reads as a val_accuracy of 0.0877: the model then
    # predicts class 0 for every spot, and class 0 is Muscularis, 5 of 57.
    perm_rng = np.random.RandomState(0)
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for _ in range(epochs):
        order = perm_rng.permutation(tr)
        one = model.fit([(x[order[s:s + batch]], y[order[s:s + batch]])
                         for s in range(0, order.size, batch)],
                        epochs=1, val=val_batches)
        for key, values in one.items():
            hist[key].extend(values)
    seconds = time.perf_counter() - t0
    for e in (0, epochs // 2, epochs - 1):
        print(f"  epoch {e + 1:3d}  loss {hist['loss'][e]:.3f}  "
              f"acc {hist['accuracy'][e]:.3f}  val_acc "
              f"{hist['val_accuracy'][e]:.3f}")
    print(f"\n{epochs} epochs in {seconds:.1f} s "
          f"({tr.size} train / {va.size} val)")
    print(f"{'tutorial (Module 1)':>22s}  val_accuracy {TUTORIAL_ACC:.4f}")
    print(f"{'port (80/20 split)':>22s}  val_accuracy "
          f"{hist['val_accuracy'][-1]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
