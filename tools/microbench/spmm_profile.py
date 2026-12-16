"""Where does the spmm spend its time? Four variants over the same graph.

The wall clock alone cannot say whether to attack the formula or the dataflow,
so this isolates three components on one 72M-edge graph (P22 scale):

* ``base``    -- one thread per column, 64 scalar loads per edge (the shipped shape)
* ``vec4``    -- 16 threads per row, one 16-byte vector load per edge per thread
* ``edge``    -- walks the edges and sums the weights, never touches x: the
                 traversal + weight-read cost with the gather removed
* ``d128``    -- base with two columns per thread: if time doubles, the kernel is
                 per-column work; if it stays flat, it is per-edge overhead

``edge`` subtracted from ``base`` is the gather's share. The gap between ``base``
and ``vec4`` is what a dataflow change (not a formula change) buys.

    .venv/bin/python -m tools.microbench.spmm_profile
"""
import time

import numpy as np

from statools.kernels.core import U
from tools.microbench.spmm_bench import FEAT, SPMM, N, build, device, row_sorted

HDR = SPMM.split("@group(0)")[0]          # the same P struct

VEC4 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> XP4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> SR: array<u32>;
@group(0) @binding(4) var<storage, read> R0: array<u32>;
@group(0) @binding(5) var<storage, read> R1: array<u32>;
@group(0) @binding(6) var<storage, read_write> O4: array<vec4<f32>>;
@compute @workgroup_size(16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let row: u32 = p.b + wg.x;
  if (row >= p.c) { return; }
  let lane: u32 = p.a / 4u;                 // vec4 groups per row
  var acc = vec4<f32>(0.0);
  var i: u32 = R0[row];
  let stop: u32 = R1[row];
  loop {
    if (i >= stop) { break; }
    acc = acc + AT[i] * XP4[SR[i] * lane + li.x];
    i = i + 1u;
  }
  O4[row * lane + li.x] = acc;
}
"""

EDGE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> SR: array<u32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(4)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (li.x != 0u) { return; }
  let row: u32 = p.b + wg.x;
  if (row >= p.c) { return; }
  var acc: f32 = 0.0;
  var i: u32 = R0[row];
  let stop: u32 = R1[row];
  loop {
    if (i >= stop) { break; }
    // SR is read so the traversal is the same one, even though x is not
    acc = acc + AT[i] + f32(SR[i] & 1u) * 0.0;
    i = i + 1u;
  }
  O[row] = acc;
}
"""

# base with two columns per thread (d = 128): does time scale with columns?
WIDE = HDR + r"""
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
    if (h >= 64u) { break; }
    var a0: f32 = 0.0;
    var a1: f32 = 0.0;
    var i: u32 = R0[row];
    let stop: u32 = R1[row];
    loop {
      if (i >= stop) { break; }
      let w = AT[i];
      let base = SR[i] * p.a + h;
      a0 = a0 + w * XP[base];
      a1 = a1 + w * XP[base + 64u];
      i = i + 1u;
    }
    O[row * p.a + h] = a0;
    O[row * p.a + 64u + h] = a1;
    h = h + 64u;
  }
}
"""


def main():
    dev = device()
    for name, src in (("spmm", SPMM), ("vec4", VEC4), ("edge", EDGE),
                      ("wide", WIDE)):
        mod = dev.dev.create_shader_module(code=src)
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto", compute={"module": mod, "entry_point": "main"})

    src_e, dst_e, att_e = build(36_000_000)
    row_sorted(dev, src_e, dst_e, att_e)
    edges = int(src_e.size)
    xp = np.random.default_rng(1).standard_normal((N, FEAT)).astype(np.float32)
    dev.register({"xp": dev.up(xp), "out": dev.buf((N, FEAT))})
    # a second feature plane so the 128-column variant has somewhere to write
    dev.register({"out2": dev.buf((N, FEAT * 2)), "xp2": dev.up(
        np.concatenate([xp, xp], axis=1).astype(np.float32))})

    def run(name, bufs, feat, ncols, rows_per_group=1):
        def sweep():
            base = 0
            while base < N:
                rows = min(65535, N - base)
                enc = dev.create_command_encoder()
                cp = dev.pass_(enc)
                dev.dispatch(cp, name, bufs, U(feat, base, N), rows)
                cp.end()
                dev.submit(enc)
                base += rows
            dev.sync(bufs[-1])
        sweep()
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            sweep()
            ts.append(time.perf_counter() - t0)
        return min(ts), sorted(ts)[3]

    out = {}
    out["base"] = run("spmm", ["att", "xp", "src", "sd", "ed", "out"], FEAT, 64)
    out["vec4"] = run("vec4", ["att", "xp", "src", "sd", "ed", "out"], FEAT, 64)
    out["edge"] = run("edge", ["att", "src", "sd", "ed", "out"], FEAT, 1)
    out["wide"] = run("wide", ["att", "xp2", "src", "sd", "ed", "out2"], FEAT * 2, 128)

    print(f"graph: {edges/1e6:.0f}M edges, {N} rows, base d={FEAT}")
    for k, (best, med) in out.items():
        print(f"  {k:5s} best {best*1e3:6.2f} ms  median {med*1e3:6.2f} ms")
    b, v, e, w = (out[k][0] for k in ("base", "vec4", "edge", "wide"))
    print(f"  gather share  (base - edge) = {(b-e)*1e3:6.2f} ms  "
          f"({100*(b-e)/b:.0f}% of base)")
    print(f"  vec4 vs base: {b/v:.2f}x faster")
    print(f"  wide(128 cols) vs base(64): {w/b:.2f}x  "
          f"(2.0 = per-column bound, 1.0 = per-edge overhead bound)")
    print(f"  edge-only DRAM traffic {edges*8/1e9:.2f} GB -> "
          f"{edges*8/e/1e9:.0f} GB/s in the edge pass")


if __name__ == "__main__":
    main()
