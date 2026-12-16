"""Go/no-go spike: SEAREG's sparse matmul on wgpu, measured against cuSPARSE.

SEAREG's training step is four of these per optimizer step (two layers forward,
two transposed for the backward) over a fixed symmetric normalized adjacency
built from a spot x peak count matrix. The shape here is the real one -- a real
ATAC matrix is 4,816 x 108,377 with 35.9M nonzeros, and the symmetric block
adjacency doubles that.

The kernel is ``core.MSG``'s shape: one workgroup per destination row, 64
threads across the feature axis, serial over the row's edges. Each output
element is computed by exactly one thread in a fixed edge order, so the result
is deterministic without compensated summation -- the reason this primitive can
carry a tool's numerics at all.

Run with the statools venv (no torch):
    .venv/bin/python -m tools.microbench.spmm_bench
"""
import sys
import time

import numpy as np

from statools.kernels.core import Device, U

HDR = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }
"""

# a = features, b = row base of this chunk, c = rows
SPMM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> XP: array<f32>;
@group(0) @binding(3) var<storage, read> SR: array<u32>;
@group(0) @binding(4) var<storage, read> R0: array<u32>;
@group(0) @binding(5) var<storage, read> R1: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let row: u32 = p.b + wg.x;
  if (row >= p.c) { return; }
  var h: u32 = li.x;
  loop {
    if (h >= p.a) { break; }
    var acc: f32 = 0.0;
    var i: u32 = R0[row];
    let stop: u32 = R1[row];
    loop {
      if (i >= stop) { break; }
      acc = acc + AT[i] * XP[SR[i] * p.a + h];
      i = i + 1u;
    }
    O[row * p.a + h] = acc;
    h = h + 64u;
  }
}
"""

SPOTS, PEAKS, FEAT = 4816, 108377, 64
N = SPOTS + PEAKS


def build(nnz_one_way, seed=0):
    """A count matrix's nonzeros as a symmetric block adjacency."""
    rng = np.random.default_rng(seed)
    r = rng.integers(0, SPOTS, nnz_one_way).astype(np.uint32)
    c = rng.integers(0, PEAKS, nnz_one_way).astype(np.uint32)
    w = (rng.random(nnz_one_way) + 0.1).astype(np.float32)
    src = np.r_[r, SPOTS + c]
    dst = np.r_[SPOTS + c, r]
    att = np.r_[w, w]
    return src, dst, att


def row_sorted(dev, src, dst, att):
    """Sort by destination row: the order every per-row pass wants."""
    t0 = time.perf_counter()
    order = np.argsort(dst, kind="stable")
    src_d, att_d = src[order], att[order]
    rows = np.arange(N, dtype=np.uint32)
    sd = np.searchsorted(dst[order], rows, "left").astype(np.uint32)
    ed = np.searchsorted(dst[order], rows, "right").astype(np.uint32)
    host = time.perf_counter() - t0
    names = {"src": dev.up(src_d), "att": dev.up(att_d), "sd": dev.up(sd),
             "ed": dev.up(ed)}
    dev.register(names)
    return host


def device(limit=1 << 30):
    """A Device whose storage bindings may exceed the 128 MiB default.

    A 36M-edge graph is 144 MB per array (values and one index array each), so
    the default ``maxStorageBufferBindingSize`` rejects the binding and the
    dispatch is dropped -- the readback is zeros, not an error. Every existing
    tool stays under 128 MiB; this one does not.
    """
    import wgpu

    dev = Device.__new__(Device)
    dev.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    dev.dev = dev.adapter.request_device_sync(required_limits={
        "max-storage-buffer-binding-size": limit, "max-buffer-size": limit})
    dev.pipe, dev._slot, dev.names = {}, {}, {}
    return dev


def main():
    dev = device()
    mod = dev.dev.create_shader_module(code=SPMM)
    dev.pipe["spmm"] = dev.dev.create_compute_pipeline(
        layout="auto", compute={"module": mod, "entry_point": "main"})

    for nnz_one_way in (18_000_000, 36_000_000):
        src, dst, att = build(nnz_one_way)
        host = row_sorted(dev, src, dst, att)
        xp = np.random.default_rng(1).standard_normal(
            (N, FEAT)).astype(np.float32)
        dev.register({"xp": dev.up(xp), "out": dev.buf((N, FEAT))})
        edges = int(src.size)

        def sweep():
            # One submit per row chunk. The row base lives in the uniform, and a
            # uniform written between two dispatches of the *same* command
            # buffer is applied before both run -- the first chunk then executes
            # with the last chunk's base and every row below it stays zero.
            base = 0
            while base < N:
                rows = min(65535, N - base)
                enc = dev.create_command_encoder()
                cp = dev.pass_(enc)
                dev.dispatch(cp, "spmm", ["att", "xp", "src", "sd", "ed", "out"],
                             U(FEAT, base, N), rows)
                cp.end()
                dev.submit(enc)
                base += rows
            dev.sync("out")

        sweep()
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            sweep()
            times.append(time.perf_counter() - t0)
        best, med = min(times), sorted(times)[3]
        out = dev.read("out", (N, FEAT))

        # the kernel accumulates the edges whose dst is this row, i.e. A[row, :],
        # so the reference matrix carries (att, (dst, src))
        import scipy.sparse as sp
        B = sp.coo_matrix((att, (dst, src)), (N, N)).tocsr()
        probe = np.r_[np.arange(0, 8), np.arange(SPOTS, SPOTS + 8)]
        ref = B[probe] @ xp
        err = float(np.abs(ref - out[probe]).max()) / max(
            1e-9, float(np.abs(ref).max()))
        print(f"nnz={edges/1e6:5.1f}M  rows={N}  feat={FEAT}  "
              f"host sort {host:5.2f} s")
        print(f"  wgpu spmm  best {best*1e3:7.2f} ms  median {med*1e3:7.2f} ms  "
              f"({edges*FEAT*2/med/1e9:.0f} GFLOP/s, "
              f"edge arrays {edges*8/med/1e9:.0f} GB/s)  rel err {err:.2e}")
        print(f"  runs ms: {[round(t*1e3, 2) for t in times]}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
