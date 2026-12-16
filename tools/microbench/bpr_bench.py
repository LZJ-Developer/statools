"""SEAREG's grouped sampled-BPR scoring, and why its backward is an spmm.

The loss is ``-log sigmoid(<u, p+> - <u, p->) * w`` plus the weighted ego L2,
with the sampler laying triplets out group-major: ``pn_r`` triplets share one
(user, positive) pair. That layout is what the CUDA reference exploits
(``seareg/_cuda_scoring.py``: 32 triplets per tile, one user row per tile).

The forward is a row-dot per triplet, which needs its own kernel. The backward
does not: every term is a weighted sum over rows,

    d/dp-  += -ds_t * u[user_t]        -> sparse matmul, rows = peaks
    d/dp+  += (sum_r ds) * u[user_g]   -> sparse matmul, rows = peaks
    d/du   += (sum_r ds) * p[pos_g]    -> sparse matmul, rows = spots
            -  ds_t     * p[neg_t]     -> sparse matmul, rows = spots

so the four gradients are four ``spmm`` calls with 6M edges each -- the same
kernel measured against cuSPARSE in ``tools/microbench/spmm_bench.py``, which needs no
float atomics because each destination row is owned by exactly one workgroup.
That is the whole point of this file: the backward reuses a primitive we
already know is fast, and only the scoring kernel is new.

    PYTHONPATH=. .venv/bin/python -m tools.microbench.bpr_bench
"""
import sys
import time

import numpy as np

from statools.kernels.core import U
from tools.microbench.spmm_bench import SPMM, device

HDR = SPMM.split("@group(0)")[0]

# one workgroup = 4 groups x 16 lanes; each lane holds 4 columns of the row
SCORE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;          // a = vec4 per row, b = group base, c = G, d = R
@group(0) @binding(1) var<storage, read> U4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> P4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> USR: array<u32>;
@group(0) @binding(4) var<storage, read> POS: array<u32>;
@group(0) @binding(5) var<storage, read> NEG: array<u32>;
@group(0) @binding(6) var<storage, read> W: array<f32>;
@group(0) @binding(7) var<storage, read_write> DS: array<f32>;
@group(0) @binding(8) var<storage, read_write> GSUM: array<f32>;
@group(0) @binding(9) var<storage, read_write> LOSS: array<f32>;
@group(0) @binding(10) var<storage, read_write> NDS: array<f32>;
var<workgroup> part: array<f32, 4 * 16 * 12>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let sub: u32 = li.x / 16u;
  let lane: u32 = li.x % 16u;
  let g0: u32 = p.b + wg.x * 4u + sub;
  // no early return: every 16-lane subset must reach the barrier below
  let live: bool = g0 < p.c;
  let g: u32 = select(0u, g0, live);
  let R: u32 = p.d;
  let u4 = U4[USR[g] * p.a + lane];
  let q4 = P4[POS[g] * p.a + lane];
  let base: u32 = sub * 16u * 12u + lane * 12u;
  part[base] = dot(u4, q4);
  for (var r: u32 = 0u; r < R; r = r + 1u) {
    part[base + 1u + r] = dot(u4, P4[NEG[g * R + r] * p.a + lane]);
  }
  workgroupBarrier();
  if (lane == 0u) {
    var pos_score: f32 = 0.0;
    for (var l: u32 = 0u; l < 16u; l = l + 1u) {
      pos_score = pos_score + part[sub * 16u * 12u + l * 12u];
    }
    var ds_sum: f32 = 0.0;
    var loss: f32 = 0.0;
    for (var r: u32 = 0u; r < R; r = r + 1u) {
      var neg_score: f32 = 0.0;
      for (var l: u32 = 0u; l < 16u; l = l + 1u) {
        neg_score = neg_score + part[sub * 16u * 12u + l * 12u + 1u + r];
      }
      let t: u32 = g * R + r;
      let s: f32 = pos_score - neg_score;
      let sig: f32 = 1.0 / (1.0 + exp(-s));
      let ds: f32 = (sig - 1.0) * W[t];      // d/ds of -log sigmoid(s) * w
      ds_sum = ds_sum + ds;
      loss = loss + (-log(sig)) * W[t];
      if (live) { DS[t] = ds; NDS[t] = -ds; }
    }
    if (live) { GSUM[g] = ds_sum; LOSS[g] = loss; }
  }
}

"""

PERM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;          // a = count
@group(0) @binding(1) var<storage, read> SRC: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<u32>;
@group(0) @binding(3) var<storage, read_write> DST: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gi: vec3<u32>) {
  var i: u32 = gi.x;
  loop {
    if (i >= p.a) { break; }
    DST[i] = SRC[IDX[i]];
    i = i + p.c;
  }
}
"""


def row_ranges(dst, n):
    """Destination-sorted order plus [start, end) per row."""
    order = np.argsort(dst, kind="stable")
    d = dst[order]
    rows = np.arange(n, dtype=np.uint32)
    sd = np.searchsorted(d, rows, "left").astype(np.uint32)
    ed = np.searchsorted(d, rows, "right").astype(np.uint32)
    return order.astype(np.uint32), sd, ed


def reference(spots, peaks, usr, pos, neg, w, R):
    """numpy transcription of loss.py:_edge_sums(group=R)."""
    G = usr.size
    u = spots[usr]
    q = peaks[pos]
    n4 = peaks[neg].reshape(G, R, spots.shape[1])
    s = (u * q).sum(1, keepdims=True) - (u[:, None, :] * n4).sum(2)
    tw = w.reshape(G, R)
    bpr = (np.logaddexp(0.0, -s) * tw).sum()
    ds = ((1.0 / (1.0 + np.exp(-s))) - 1.0) * tw          # d bpr / d s
    du = ds.sum(1)[:, None] * q - (ds[:, :, None] * n4).sum(1)
    dp_opos = (ds.sum(1)[:, None] * u)
    return bpr, ds, du, dp_opos


def main():
    rng = np.random.default_rng(0)
    S, P, D, G, R = 128, 512, 64, 256, 10
    N = G * R
    spots = rng.standard_normal((S, D)).astype(np.float32)
    peaks = rng.standard_normal((P, D)).astype(np.float32)
    usr = (np.arange(G) % S).astype(np.uint32)
    pos = (np.arange(G) * 7 % P).astype(np.uint32)
    neg = rng.integers(0, P, N).astype(np.uint32)
    w = (rng.random(N) + 0.5).astype(np.float32)

    bpr_ref, ds_ref, du_ref, dpos_ref = reference(spots, peaks, usr, pos, neg, w, R)

    dev = device()
    for name, src in (("bpr", SCORE), ("perm", PERM), ("spmm", SPMM)):
        mod = dev.dev.create_shader_module(code=src)
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto", compute={"module": mod, "entry_point": "main"})

    dev.register({
        "u4": dev.up(spots), "p4": dev.up(peaks), "usr": dev.up(usr),
        "pos": dev.up(pos), "neg": dev.up(neg), "w": dev.up(w),
        "ds": dev.buf((N,)), "nds": dev.buf((N,)), "gsum": dev.buf((G,)),
        "loss": dev.buf((G,)),
    })

    def score():
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "bpr",
                     ["u4", "p4", "usr", "pos", "neg", "w", "ds", "gsum",
                      "loss", "nds"],
                     U(D // 4, 0, G, R), max(1, (G + 3) // 4))
        cp.end()
        dev.submit(enc)
        dev.sync("ds")

    score()
    ds = dev.read("ds", (N,))
    gsum = dev.read("gsum", (G,))
    loss = dev.read("loss", (G,))
    print(f"loss  port {loss.sum():.6f}  ref {bpr_ref:.6f}")
    print(f"ds    max |diff| {np.abs(ds - ds_ref.reshape(-1)).max():.3e}")
    print(f"gsum  max |diff| {np.abs(gsum - ds_ref.sum(1)).max():.3e}")

    # ---- the four gradients, each a sparse matmul over 6M-scale edge lists ----
    usr_t = np.repeat(usr, R)                     # the sampler's group-major layout
    passes = {
        "dpneg": {"src": usr_t, "dst": neg, "w": "nds", "rows": P, "n_w": N, "xp": "u4"},
        "dppos": {"src": usr, "dst": pos, "w": "gsum", "rows": P, "n_w": G, "xp": "u4"},
        "dupos": {"src": pos, "dst": usr, "w": "gsum", "rows": S, "n_w": G, "xp": "p4"},
        "duneg": {"src": neg, "dst": usr_t, "w": "nds", "rows": S, "n_w": N, "xp": "p4"},
    }
    grads = {}
    for name, spec in passes.items():
        order, sd, ed = row_ranges(spec["dst"], spec["rows"])
        stride = min(65535, (spec["n_w"] + 63) // 64) * 64
        dev.register({
            f"{name}_src": dev.up(spec["src"][order]),
            f"{name}_sd": dev.up(sd), f"{name}_ed": dev.up(ed),
            f"{name}_att": dev.buf((spec["n_w"],)),
            f"{name}_out": dev.buf((spec["rows"], D)),
            f"{name}_idx": dev.up(order),
        })
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "perm", [spec["w"], f"{name}_idx", f"{name}_att"],
                     U(spec["n_w"], 0, stride), min(65535, (spec["n_w"] + 63) // 64))
        dev.dispatch(cp, "spmm",
                     [f"{name}_att", spec["xp"], f"{name}_src", f"{name}_sd",
                      f"{name}_ed", f"{name}_out"],
                     U(D, 0, spec["rows"]), spec["rows"])
        cp.end()
        dev.submit(enc)
        dev.sync(f"{name}_out")
        grads[name] = dev.read(f"{name}_out", (spec["rows"], D))

    # reference: du and dp are the sum of the two passes on each side
    du_ref_rows = np.zeros((S, D), np.float64)
    np.add.at(du_ref_rows, usr, du_ref)
    dp_ref = np.zeros((P, D), np.float64)
    np.add.at(dp_ref, neg, -(ds_ref.reshape(-1)[:, None] * spots[usr_t]))
    np.add.at(dp_ref, pos, dpos_ref)

    def rel(a, b):
        d = np.abs(a - b).max()
        return d / max(1e-9, np.abs(b).max())

    print(f"du (dupos+duneg)  rel {rel(grads['dupos'] + grads['duneg'], du_ref_rows):.2e}")
    print(f"dp (dppos+dpneg)  rel {rel(grads['dppos'] + grads['dpneg'], dp_ref):.2e}")



if __name__ == "__main__" and "--scale" not in sys.argv:
    main()


def bench(G=600_000, R=10, S=9370, P=120_380, D=64, reps=7):
    """The same kernels at P22 tutorial scale: 6M triplets, 600k groups."""
    rng = np.random.default_rng(1)
    N = G * R
    spots = (rng.standard_normal((S, D)) * 0.1).astype(np.float32)
    peaks = (rng.standard_normal((P, D)) * 0.1).astype(np.float32)
    usr = (np.arange(G, dtype=np.uint32) % S)
    pos = (np.arange(G, dtype=np.int64) * 7 % P).astype(np.uint32)
    neg = rng.integers(0, P, N).astype(np.uint32)
    w = (rng.random(N) + 0.5).astype(np.float32)

    dev = device()
    for name, src in (("bpr", SCORE), ("perm", PERM), ("spmm", SPMM)):
        mod = dev.dev.create_shader_module(code=src)
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto", compute={"module": mod, "entry_point": "main"})
    dev.register({
        "u4": dev.up(spots), "p4": dev.up(peaks), "usr": dev.up(usr),
        "pos": dev.up(pos), "neg": dev.up(neg), "w": dev.up(w),
        "ds": dev.buf((N,)), "nds": dev.buf((N,)), "gsum": dev.buf((G,)),
        "loss": dev.buf((G,)),
    })
    usr_t = np.repeat(usr, R)
    t0 = time.perf_counter()
    passes = {
        "dpneg": {"src": usr_t, "dst": neg, "w": "nds", "rows": P, "n_w": N, "xp": "u4"},
        "dppos": {"src": usr, "dst": pos, "w": "gsum", "rows": P, "n_w": G, "xp": "u4"},
        "dupos": {"src": pos, "dst": usr, "w": "gsum", "rows": S, "n_w": G, "xp": "p4"},
        "duneg": {"src": neg, "dst": usr_t, "w": "nds", "rows": S, "n_w": N, "xp": "p4"},
    }
    for name, spec in passes.items():
        order, sd, ed = row_ranges(spec["dst"], spec["rows"])
        dev.register({
            f"{name}_src": dev.up(spec["src"][order]),
            f"{name}_sd": dev.up(sd), f"{name}_ed": dev.up(ed),
            f"{name}_att": dev.buf((spec["n_w"],)),
            f"{name}_out": dev.buf((spec["rows"], D)),
            f"{name}_idx": dev.up(order),
        })
    host_sort = time.perf_counter() - t0

    def score(sync=True):
        # 4 groups per workgroup, 65,535 workgroups per dispatch
        base = 0
        while base < G:
            take = min(65535 * 4, G - base)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "bpr",
                         ["u4", "p4", "usr", "pos", "neg", "w", "ds", "gsum",
                          "loss", "nds"], U(D // 4, base, G, R), (take + 3) // 4)
            cp.end()
            dev.submit(enc)
            base += take
        if sync:
            dev.sync("ds")

    def grad(name, sync=True):
        spec = passes[name]
        stride = min(65535, (spec["n_w"] + 63) // 64) * 64
        base = 0
        while base < spec["rows"]:
            rows = min(65535, spec["rows"] - base)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            if base == 0:
                dev.dispatch(cp, "perm", [spec["w"], f"{name}_idx", f"{name}_att"],
                             U(spec["n_w"], 0, stride),
                             min(65535, (spec["n_w"] + 63) // 64))
            dev.dispatch(cp, "spmm",
                         [f"{name}_att", spec["xp"], f"{name}_src", f"{name}_sd",
                          f"{name}_ed", f"{name}_out"],
                         U(D, base, spec["rows"]), rows)
            cp.end()
            dev.submit(enc)
            base += rows
        if sync:
            dev.sync(f"{name}_out")

    score()
    for n in passes:
        grad(n)

    def timed(fn, reps):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return min(ts), sorted(ts)[len(ts) // 2]

    parts = {"score": timed(score, reps)}
    for n in passes:
        parts[n] = timed(lambda n=n: grad(n), reps)

    def whole():
        score(sync=False)
        for n in passes:
            grad(n, sync=False)
        dev.sync("duneg_out")
    parts["total"] = timed(whole, reps)

    print(f"scale: G={G} R={R} N={N/1e6:.0f}M triplets, S={S} P={P} d={D}; "
          f"host setup {host_sort:.2f} s")
    for k, (best, med) in parts.items():
        print(f"  {k:6s} best {best*1e3:7.2f} ms  median {med*1e3:7.2f} ms")


if __name__ == "__main__" and "--scale" in sys.argv:
    bench()
