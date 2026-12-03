"""Device-pass plumbing shared by the graph and every LightGCN mixin.

Row ranges, grid shapes, a CSR edge list, the grow-only buffer allocator, the
u32 readback, and ``_Rec`` (one command buffer per phase). Moved verbatim.
"""

import numpy as np

__all__ = [
    "_CSR",
    "_Rec",
    "_ensure",
    "_grid",
    "_ranges",
    "_read_u32",
    "_replace",
    "_rows_grid",
]


def _ranges(dst, rows):
    """Destination-sorted order and the [start, end) range of every row."""
    order = np.argsort(dst, kind="stable")
    sorted_dst = dst[order]
    r = np.arange(rows, dtype=np.uint32)
    sd = np.searchsorted(sorted_dst, r, "left").astype(np.uint32)
    ed = np.searchsorted(sorted_dst, r, "right").astype(np.uint32)
    return order.astype(np.uint32), sd, ed


def _rows_grid(rows):
    """(x, y) workgroups for a one-workgroup-per-row pass past the 65,535 cap."""
    rows = int(rows)
    return (min(rows, 65535), (rows + 65534) // 65535)


def _grid(length, per_group=64):
    """(workgroups, stride) for a grid-striding pass."""
    groups = min(65535, (int(length) + per_group - 1) // per_group)
    return groups, groups * per_group


class _CSR:
    """A directed edge list in destination order, with its per-row ranges."""

    def __init__(self, dev, src, dst, rows, tag):
        order, sd, ed = _ranges(np.asarray(dst, np.uint32), rows)
        self.rows, self.edges, self.order = rows, int(np.asarray(src).size), order
        self.src = f"{tag}_src"
        self.sd, self.ed = f"{tag}_sd", f"{tag}_ed"
        dev.register({self.src: dev.up(np.asarray(src, np.uint32)[order]),
                      self.sd: dev.up(sd), self.ed: dev.up(ed)})


def _ensure(dev, sizes, name, count, dtype=np.float32):
    """Allocate ``name`` with room to spare, and never shrink it.

    The allocation is *uninitialised*: every buffer ``_ensure`` hands out is
    fully written before it is read (a pass writes it, or ``_replace`` follows
    at once), and zero-filling a resident batch's ordering buffers cost more
    than the sort it feeds -- 32 allocations of ``create_buffer_with_data``
    filled 120 MB from the host and turned a 3 ms batch build into 150 ms.

    Shards differ by a few edges from each other, so exact-size matching
    re-allocated the four multi-megabyte ordering buffers on every step -- a
    shard per step means a new size pretty much every time.
    """
    need = int(count) * np.dtype(dtype).itemsize
    if name in dev.names and sizes.get(name, 0) >= need:
        return
    cap = int(int(count) * 1.25) + 64
    dev.register({name: dev.buf_empty(cap, dtype)})
    sizes[name] = cap * np.dtype(dtype).itemsize


def _replace(dev, sizes, name, arr):
    """Upload into the existing buffer, allocating once when it does not fit."""
    arr = np.ascontiguousarray(arr)
    _ensure(dev, sizes, name, arr.size, arr.dtype)
    dev.dev.queue.write_buffer(dev.get(name), 0, arr.tobytes())


def _read_u32(dev, name, shape):
    """Read a buffer as u32: ``dev.read`` reinterprets the bytes as f32."""
    raw = dev.dev.queue.read_buffer(dev.get(name), 0, int(np.prod(shape)) * 4)
    return np.frombuffer(raw, np.uint32).reshape(shape).copy()


class _Rec:
    """One command buffer for a whole phase.

    At tutorial scale a submit costs about 0.45 ms and a step issues dozens of
    them, so the dispatch count, not the arithmetic, sets the step time: 100
    dispatches in one submit measured 1.1 ms, the same 100 submitted one by one
    10.7 ms. Two dispatches of the same (pipeline, buffers) pair inside one
    buffer are the one thing this cannot express -- the uniform is written at
    record time, so both would read the later value -- and the chunked passes
    keep their own submits for exactly that reason.
    """

    def __init__(self, dev):
        self.dev = dev
        self.enc = dev.create_command_encoder()
        self.cp = dev.pass_(self.enc)

    def op(self, name, bufs, uni, groups):
        self.dev.dispatch(self.cp, name, bufs, uni, groups)

    def end(self):
        self.cp.end()
        self.dev.submit(self.enc)
