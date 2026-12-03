"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- split
def _split_priors(prior_mask, class_index, n_class, fraction, seed):
    """``(train, val)``: ``int(n * fraction)`` per class, as the tutorial does.

    One ``RandomState(seed)`` walks the classes in order, exactly as
    ``Shuffler.Dataset_divider`` walks its class folders; a class with fewer
    than five prior spots can therefore contribute no validation row.
    """
    rng = np.random.RandomState(int(seed))
    train, val = [], []
    for c in range(int(n_class)):
        idx_c = np.flatnonzero(prior_mask & (class_index == c))
        perm = rng.permutation(idx_c)
        n_test = int(idx_c.size * float(fraction))
        val.extend(perm[:n_test].tolist())
        train.extend(perm[n_test:].tolist())
    return np.asarray(train, np.int64), np.asarray(val, np.int64)


def _split_stats(class_index, prior_mask, train_idx, val_idx, classes):
    """Per-class prior/train/validation counts, for the record's evidence."""
    out = {}
    for c, name in enumerate(classes):
        out[str(name)] = {
            "prior": int(((class_index == c) & prior_mask).sum()),
            "train": int((class_index[train_idx] == c).sum()),
            "validation": int((class_index[val_idx] == c).sum()),
        }
    return out


