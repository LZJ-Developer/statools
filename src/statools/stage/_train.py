"""Host-side helpers for :mod:`statools.stage` (moved verbatim)."""
from __future__ import annotations

from statools.stage._input import _batch_starts


# ---------------------------------------------------------------- model
def _train(model, xs, coords, train_index, rng, proj_rng, n_epochs):
    """Run the tutorial's loop; ``(first_loss, last_loss, steps, per_epoch)``.

    One ``RandomState(seed)`` drives the split (already drawn) and the epoch
    permutations; a second of the same seed drives the projections, which is
    the upstream run's second stream. The loss is read at the first and the
    final step only -- enough to see the trajectory without a sync per step.
    """
    starts, bs = _batch_starts(train_index.size, model.B)
    per_epoch = len(starts)
    total = per_epoch * int(n_epochs)
    first = last = None
    step = 0
    for _ in range(int(n_epochs)):
        perm = rng.permutation(train_index)
        for start in starts:
            idx = perm[start:start + bs]
            model.set_batch(xs[idx], coords[idx])
            model.step(proj=model.proj(proj_rng))
            step += 1
            if step == 1:
                first = model.loss()
            if step == total:
                last = model.loss()
    return first, last, step, per_epoch
