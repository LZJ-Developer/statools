"""Host-side helpers for :mod:`statools.stascan` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools._device import device_name
from statools.stascan._weights import _load_weights


# ---------------------------------------------------------------- model
def _train(patches, class_index, train_idx, val_idx, n_class, n_epochs, batch_size,
           lr, seed, split_seed, patch_size, weights_path):
    """``(model, history, device)``: fine-tune on the shuffled prior crops.

    The validation batches are fixed for the run, as upstream's test loader is;
    the training order is a fresh ``permutation`` per epoch, which is what
    upstream's ``shuffle=True`` does. ``fit`` is called one epoch at a time so
    the history is the epoch's own means and the order can change between
    them; handing ``fit`` one fixed list would repeat the tail batch_size under SGD
    momentum (the failure the driver's docstring records).
    """
    from statools.kernels.stascan_net import StascanNet

    model = StascanNet(int(n_class), batch=int(batch_size), size=int(patch_size),
                       seed=int(seed), lr=float(lr))
    kernels = _load_weights(model, weights_path, int(seed))

    val_batches = [
        (patches[val_idx[s:s + int(batch_size)]],
         class_index[val_idx[s:s + int(batch_size)]])
        for s in range(0, int(val_idx.size), int(batch_size))
    ]
    rng = np.random.RandomState(int(split_seed))
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for _ in range(int(n_epochs)):
        order = rng.permutation(train_idx)
        batches = [
            (patches[order[s:s + int(batch_size)]],
             class_index[order[s:s + int(batch_size)]])
            for s in range(0, int(order.size), int(batch_size))
        ]
        one = model.fit(batches, epochs=1,
                        val=val_batches if val_batches else None)
        for key, values in history.items():
            values.extend(one[key])
    return model, history, device_name(model.dev), kernels


def _predict(model, patches, batch_size):
    """Softmax class probabilities for every spot, in eval mode."""
    probs = np.empty((patches.shape[0], model.n_class), np.float32)
    for s in range(0, patches.shape[0], int(batch_size)):
        probs[s:s + int(batch_size)] = model.predict(
            patches[s:s + int(batch_size)])
    return probs



