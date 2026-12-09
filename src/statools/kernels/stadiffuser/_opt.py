"""The optimiser contract both of STADiffuser's halves run.

``sd_adamw8``/``sd_sq18`` put eight tensors in one dispatch, and this module is
the one place the chunking, the dispatch geometry and the host-side bias
correction are defined. ``Train`` (the denoiser) and ``Autoencoder`` (stage 1,
``train_autoencoder``) build the same table and call the same two loops, so the
two halves cannot disagree about the optimiser.

A chunk's padding slots bind two scratch buffers instead of a live tensor's:
wgpu rejects one dispatch that binds a buffer both read-only and read-write,
and binding the padding W/M/V slots to a real tensor's buffers would make the
kernel read the padding slots as that tensor's gradient.
"""

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stadiffuser._notes import B1, B2, SLOTS


def chunks(dev, b, keys, size):
    """One bind table per ``SLOTS`` tensors, fixed for the run.

    ``b`` is the model's buffer dict; the table's entries are
    ``(keys, len-buffer name, [w, m, v, g] names in slot order, offset name)``.
    """
    b["_padw"] = dev.buf(64)
    b["_pad"] = dev.buf(64)
    table = []
    for ci in range(0, len(keys), SLOTS):
        ks = keys[ci:ci + SLOTS]
        lens = np.zeros(SLOTS, np.uint32)
        for s, k in enumerate(ks):
            lens[s] = size[k]
        len_name = f"len{ci}"
        b[len_name] = dev.up(lens)
        off = np.arange(ci, ci + len(ks), dtype=np.uint32)
        off = np.concatenate([off, np.zeros(SLOTS - len(ks), np.uint32)])
        off_name = f"off{ci}"
        b[off_name] = dev.up(off)
        names = []
        for k in ks:
            names += [f"w:{k}", f"m:{k}", f"v:{k}", f"g:{k}"]
        for _ in range(SLOTS - len(ks)):
            names += ["_padw", "_padw", "_padw", "_pad"]
        table.append((ks, len_name, names, off_name))
    return table


def grad_norm(cp, dev, table, scope):
    """Sum of squares per chunk into ``gpart``, one launch per chunk."""
    for ks, len_name, names, off_name in table:
        slots = [names[4 * s + 3] for s in range(len(ks))]
        slots += ["_pad"] * (SLOTS - len(ks))
        dev.dispatch(cp, "sd_sq18", [len_name, "gpart", off_name] + slots,
                     U(len(ks)), (1, SLOTS), scope=scope)


def adamw(cp, dev, table, size, lr, wd, step_no, scope):
    """One AdamW step over every chunk, with ``step_no``'s bias correction."""
    c1 = 1.0 - B1 ** step_no
    c2 = 1.0 - B2 ** step_no
    for ks, len_name, names, _ in table:
        ln = max(size[k] for k in ks)
        dev.dispatch(cp, "sd_adamw8", [len_name, "stat"] + names,
                     U(0, fbits(lr), fbits(wd), fbits(c1), fbits(c2)),
                     ((ln + 63) // 64, SLOTS), scope=scope)
