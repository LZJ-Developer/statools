"""What the feature normaliser is worth on the transfer task.

Upstream's tutorial normalises with ``normalize_default(target_sum=None)``:
scale each cell to its block's median library size, then log1p. The port did
that by default from 2026-11-29 on; before that it scaled to 1e4. This script
reproduces the **superseded** 1e4 configuration so the ablation stays
computable, and prints both sides of the comparison the acceptance record
quotes (2,000 minibatch steps = 500 epochs, h_dim 512, seed 1234).

    python tools/ablate_stamapper_norm.py [--target=1e4|median]
"""
import sys
import time

import anndata as ad
from _data import data

import statools
from statools import prep
from statools.stamapper import _features


def fixed_target(x, target=1e4):
    return prep.normalise(x, target_sum=target)


target = next((a.split("=", 1)[1] for a in sys.argv[1:]
               if a.startswith("--target=")), "1e4")
if target != "median":
    # The entry point reads `_normalise` from `_features` at call time, so the
    # patch has to land on that module -- `statools.stamapper` is the function,
    # not the package, and patching it silently did nothing.
    _features._normalise = lambda x: fixed_target(x, float(target))

section = ad.read_h5ad(data("tutorial/stamapper/MERFISH_hypothalamic_15.h5ad"))
reference = ad.read_h5ad(data("tutorial/stamapper/hypothalamic_sc.h5ad"))
t0 = time.perf_counter()
statools.stamapper(section, reference=reference, labels_key="celltype",
                   n_epochs=2000, batch_size=8192, patience=100, hidden=512,
                   seed=1234)
s = section.uns["STAMAPPER_summary"]
print(f"features scaled to {target}: accuracy {s['score']['accuracy']:.4f} / "
      f"macro F1 {s['score']['macro_f1']:.4f} in "
      f"{time.perf_counter() - t0:.0f} s; best step "
      f"{s['training']['best_step']}")
