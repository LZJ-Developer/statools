"""The dW-shaped GEMM: C[G,H] = drec.T @ h3, the orientation every port's
backward spends most of its time in.

Upstream (``stagate_epoch.py`` backward, and every sibling) computes parameter
gradients as ``dW = X^T @ dH`` with X (n, G) and dH (n, H), i.e. as ``Device.gemm``
with ``A=(1, G)``, ``B=(H, 1)``, ``M=G``, ``N=H``, ``K=n``. A is read
*transposed* -- the contraction runs over the long axis n -- so the generic
``gemm`` kernel takes it, not ``gemm_nn``. Measured on this card at the real
shape (n=21986, G=500, H=256): 2.946 ms = 1.9 TFLOP/s, against 14.1 TFLOP/s for
the same FLOPs in the forward orientation.

Why that gap is a tile-count problem, not arithmetic. The output is G x H =
500 x 256, so with a 64x64 output tile there are only 8 x 4 = 32 workgroups,
and the card has ~170 SMs: three quarters of the machine is idle for the whole
contraction. The forward orientation at that shape is n x H = (21986, 256),
i.e. 344 tiles, which is why it fills the card. The fix a textbook GEMM makes
for a skinny output is to split the contraction: each of S workgroups owns a
K-chunk, writes a partial product, and a reduction adds them.

So this file is one tiled shared-memory GEMM with a split-K parameter, plus the
reduction. S=1 is the plain textbook kernel -- tile the output, stage A's
transposed tile and B's tile in workgroup shared memory, accumulate over the
contraction in BK-sized blocks. S>1 dispatches the same kernel over chunk index
in ``workgroup_id.z`` and adds the S partials on the way out.

Layout, from the vendored definition::

    dW[m, n] = sum_k drec[k, m] * h3[k, n]        m = G, n = H, k = n_spots

``drec`` is (K, M) row-major, so a tile of A is a *row block of the source* --
contiguous in m, 64 floats per k-row, one vec4 per thread when M % 4 == 0.
``h3`` is (K, N) row-major, contiguous in n, the same shape of load. Neither
operand is strided: the transpose is in the roles of the axes, not the
addressing, which is what makes the coalesced load possible at all.

Preconditions (checked in ``DwGemm.__init__``, since the vec4 loads need them):
M % 4 == 0 and N % 4 == 0. G=500, H=256, and the check's 64/32 all hold.

Result, on this card, core's gemm and this one timed back to back in the same
rounds (absolute times on this box move by 2x with what else is on the card, so
the ratio is the number that reproduces):

    S       1     2     4     8    16    32    64
    fast 1.84x 3.40x 6.03x 8.03x 8.43x 8.95x 9.25x   (core 4.20 ms)
    slow 1.31x 1.56x 3.10x 3.32x 3.37x 3.43x 3.48x   (core 8.25 ms)

S=1 -- the same 64x64x16 tile core's generic kernel has, only loading the
transposed operand coalesced instead of walking it at stride G -- is already
1.8x. The split is what the rest comes from: the knee is S=16..64, where the
grid reaches 512..2048 workgroups. At 0.45 ms a launch reads ~356 MB (A and B
are each re-read once per output tile), i.e. ~790 GB/s of a ~1.8 TB/s card, so
what is left is tile reuse (128x128 would halve the traffic), not occupancy.

    python -m tools.dw_gemm
"""
import math
import sys
import time

import numpy as np

from statools.kernels.core import Device, HDR, U

BM = 64
BN = 64
BK = 16

# p = M, N, K, dst_base, span, apply_acc. Chunk c of the contraction covers
# k in [c*span, min(K, c*span + span)); workgroup_id.z is c and is 1 for the
# unsplit kernel. dst_base lets the same kernel write partial c into
# PART[c*M*N ...] or, when S == 1, straight into C at 0.
DW_GEMM = HDR + r"""
const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;   // (K, M) row-major
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;   // (K, N) row-major
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

// As[k][m] and Bs[k][n]: k-major, so the inner loop's four x-values and four
// y-values are eight consecutive floats each.
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let tx = lid.x;
  let ty = lid.y;
  let lane = ty * 16u + tx;          // 0..255, one vec4 of each tile per thread
  var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0; var a03: f32 = 0.0;
  var a10: f32 = 0.0; var a11: f32 = 0.0; var a12: f32 = 0.0; var a13: f32 = 0.0;
  var a20: f32 = 0.0; var a21: f32 = 0.0; var a22: f32 = 0.0; var a23: f32 = 0.0;
  var a30: f32 = 0.0; var a31: f32 = 0.0; var a32: f32 = 0.0; var a33: f32 = 0.0;

  let a4 = p.a / 4u;                 // vec4 per source row of drec
  let b4 = p.b / 4u;                 // vec4 per source row of h3
  // A tile: 16 source rows (k) x 64 m. Thread (kk, mm4) takes one vec4.
  let amm4 = lane % 16u;
  let akk = lane / 16u;
  let am = wid.y * (BM / 4u) + amm4; // vec4 column in the source row
  // B tile: 16 source rows (k) x 64 n, the same pattern.
  let bnn4 = lane % 16u;
  let bkk = lane / 16u;
  let bn = wid.x * (BN / 4u) + bnn4;

  let k0 = wid.z * p.e;
  let k1 = min(p.c, k0 + p.e);
  var kbase = k0;
  loop {
    if (kbase >= k1) { break; }
    let gk = kbase + akk;
    var av = vec4<f32>(0.0);
    if (gk < k1 && am * 4u < p.a) { av = A[gk * a4 + am]; }
    let ao = akk * BM + amm4 * 4u;
    As[ao] = av.x; As[ao + 1u] = av.y; As[ao + 2u] = av.z; As[ao + 3u] = av.w;

    let bkk_g = kbase + bkk;
    var bv = vec4<f32>(0.0);
    if (bkk_g < k1 && bn * 4u < p.b) { bv = B[bkk_g * b4 + bn]; }
    let bo = bkk * BN + bnn4 * 4u;
    Bs[bo] = bv.x; Bs[bo + 1u] = bv.y; Bs[bo + 2u] = bv.z; Bs[bo + 3u] = bv.w;
    workgroupBarrier();

    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      let r0 = k * BM + ty * 4u;
      let r1 = k * BN + tx * 4u;
      let x0 = As[r0];      let x1 = As[r0 + 1u];
      let x2 = As[r0 + 2u]; let x3 = As[r0 + 3u];
      let y0 = Bs[r1];      let y1 = Bs[r1 + 1u];
      let y2 = Bs[r1 + 2u]; let y3 = Bs[r1 + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
    kbase = kbase + BK;
  }

  // 4x4 register block per thread, spill-free: a dynamically indexed array
  // would land in scratch and cost more than the 16 scalars do.
  // chunk c owns the c-th M*N slab of OUT, so S == 1 writes to p.d directly
  // and S > 1 writes partials that DW_REDUCE adds up.
  let obase = p.d + wid.z * (p.a * p.b);
  let row0 = wid.y * BM + ty * 4u;
  let col0 = wid.x * BN + tx * 4u;
  for (var i: u32 = 0u; i < 4u; i = i + 1u) {
    let r = row0 + i;
    if (r < p.a) {
      for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let cc = col0 + j;
        if (cc < p.b) {
          var v: f32 = 0.0;
          let q = i * 4u + j;
          if (q == 0u) { v = a00; } else if (q == 1u) { v = a01; }
          else if (q == 2u) { v = a02; } else if (q == 3u) { v = a03; }
          else if (q == 4u) { v = a10; } else if (q == 5u) { v = a11; }
          else if (q == 6u) { v = a12; } else if (q == 7u) { v = a13; }
          else if (q == 8u) { v = a20; } else if (q == 9u) { v = a21; }
          else if (q == 10u) { v = a22; } else if (q == 11u) { v = a23; }
          else if (q == 12u) { v = a30; } else if (q == 13u) { v = a31; }
          else if (q == 14u) { v = a32; } else { v = a33; }
          let o = obase + r * p.b + cc;
          OUT[o] = select(v, OUT[o] + v, p.f == 1u);
        }
      }
    }
  }
}
"""

# C[i] = (acc ? C[i] : 0) + sum_s PART[s*len + i]. p = len, S, acc, stride.
DW_REDUCE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < p.b; j = j + 1u) { s = s + PART[j * p.a + i]; }
    C[i] = select(s, C[i] + s, p.c == 1u);
    i = i + p.d;
  }
}
"""

SHADERS = {"dw_gemm": DW_GEMM, "dw_reduce": DW_REDUCE}


def attach(dev):
    """Compile this module's shaders onto an existing device, once.

    Same pattern and same reason as ``stacame.attach``: ``Device`` builds its
    pipelines from ``core.SHADERS`` and this file must not edit core; the bind
    groups are cached per pipeline, so a second attach would not rebuild -- it
    would have to, and should not, hence the guard.
    """
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


class DwGemm:
    """C[G, H] = drec.T @ h3 (accumulating when acc=1), split S ways over K."""

    def __init__(self, dev: Device, M, N, K, S=1):
        if M % 4 or N % 4:
            raise ValueError(f"dw_gemm tiles in vec4 along M and N, so both "
                             f"must be divisible by 4; got M={M} N={N}")
        attach(dev)
        self.dev = dev
        self.M, self.N, self.K, self.S = int(M), int(N), int(K), int(S)
        # a chunk is a whole number of BK blocks, so no block straddles two
        self.span = ceil_div(ceil_div(K, S), BK) * BK
        self.a = dev.buf((K, M))          # drec, (K, M)
        self.b = dev.buf((K, N))          # h3,   (K, N)
        self.c = dev.buf((M, N))
        self.part = dev.buf((S * M * N,)) if S > 1 else self.c
        self.scope = {"a": self.a, "b": self.b, "c": self.c, "p": self.part}

    def set_inputs(self, drec, h3):
        q = self.dev.queue
        q.write_buffer(self.a, 0, np.ascontiguousarray(drec, np.float32).tobytes())
        q.write_buffer(self.b, 0, np.ascontiguousarray(h3, np.float32).tobytes())

    def set_c(self, c):
        self.dev.queue.write_buffer(
            self.c, 0, np.ascontiguousarray(c, np.float32).tobytes())

    def out(self):
        return self.dev.read("c", (self.M, self.N), self.scope)

    def run(self, acc=0, scope=None):
        """Encode and submit one C update. ``scope`` lets a caller drop this
        into an existing pass/encoder instead of opening its own."""
        dev = self.dev
        own = scope is None
        if own:
            enc = dev.dev.create_command_encoder()
            cp = dev.pass_(enc)
        else:
            cp = scope
        M, N, K, S = self.M, self.N, self.K, self.S
        if S == 1:
            dev.dispatch(cp, "dw_gemm", ["a", "b", "c"],
                         U(M, N, K, 0, self.span, acc),
                         ((N + BN - 1) // BN, (M + BM - 1) // BM, 1),
                         scope=self.scope)
        else:
            dev.dispatch(cp, "dw_gemm", ["a", "b", "p"],
                         U(M, N, K, 0, self.span, 0),
                         ((N + BN - 1) // BN, (M + BM - 1) // BM, S),
                         scope=self.scope)
            ln = M * N
            groups, stride = dev.grid(ln)
            dev.dispatch(cp, "dw_reduce", ["p", "c"], U(ln, S, acc, stride),
                         groups, scope=self.scope)
        if own:
            cp.end()
            dev.submit(enc)


# ---------------------------------------------------------------- reference
def ref_dw(drec, h3, acc_into=None):
    """The vendored definition, in float64: dW = drec.T @ h3 (+ acc_into).

    ``stagate_epoch.backward`` line "dw4 in w1's layout: (G,H) = drec.T @ h3".
    """
    r = drec.astype(np.float64).T @ h3.astype(np.float64)
    return r if acc_into is None else r + acc_into.astype(np.float64)


def ceil_div(a, b):
    return (a + b - 1) // b


def ref_loops(drec, h3):
    """The same sum with nothing but loops and math.fsum, for the tiny shape.

    Two references that cannot share a mistake: this one has no BLAS, no
    transpose operator, and sums each entry exactly before rounding once.
    """
    K, M = drec.shape
    N = h3.shape[1]
    out = np.zeros((M, N))
    for m in range(M):
        for n in range(N):
            out[m, n] = math.fsum(float(drec[k, m]) * float(h3[k, n])
                                  for k in range(K))
    return out


def scaled(err, ref):
    """(error / scale, scale) with the scale the reference tensor's own max abs."""
    return float(err), float(np.abs(ref).max())


def compare(name, got, want, bar):
    d = np.abs(got.astype(np.float64) - want)
    err, scale = scaled(d.max(), want)
    n = err / scale / bar
    print("  %-22s max|d| %.3e  scale %.3e  rel %.3e  bar %.1e  = %6.2fx"
          % (name, err, scale, err / scale, bar, n))
    return n


def check():
    """One forward of the new pieces against float64, at a shape both fit."""
    dev = Device()
    worst = 0.0
    rng = np.random.RandomState(7)

    # tiny: catches the index convention (k over rows, m/n over the tile) and
    # exercises the k-block guard, since K < BK
    d, h = rng.randn(13, 8), rng.randn(13, 8)
    g = DwGemm(dev, 8, 8, 13, S=1)
    g.set_inputs(d, h)
    g.run()
    worst = max(worst, compare("tiny n=13 8x8", g.out(), ref_loops(d, h), 2e-6))

    # the split path, same tiny shape, S chosen larger than the K blocks so
    # some chunks are entirely out of range and must contribute zero
    g = DwGemm(dev, 8, 8, 13, S=4)
    g.set_inputs(d, h)
    g.run()
    worst = max(worst, compare("tiny split S=4", g.out(), ref_loops(d, h), 2e-6))

    # the bar shape
    n, G, H = 1000, 64, 32
    d, h = rng.randn(n, G), rng.randn(n, H)
    want = ref_dw(d, h)
    for S in (1, 4, 16):
        g = DwGemm(dev, G, H, n, S=S)
        g.set_inputs(d, h)
        g.run()
        worst = max(worst, compare("n=1000 64x32 S=%d" % S, g.out(), want, 1e-5))

    # accumulate, as every caller in stagate_epoch uses it (acc=1)
    c0 = rng.randn(G, H)
    g = DwGemm(dev, G, H, n, S=1)
    g.set_inputs(d, h)
    g.set_c(c0)
    g.run(acc=1)
    worst = max(worst, compare("n=1000 acc=1", g.out(), ref_dw(d, h, c0), 1e-5))
    g = DwGemm(dev, G, H, n, S=8)
    g.set_inputs(d, h)
    g.set_c(c0)
    g.run(acc=1)
    worst = max(worst, compare("n=1000 acc=1 S=8", g.out(), ref_dw(d, h, c0), 1e-5))

    verdict = "PASS" if worst < 1.0 else "FAIL"
    print("WORST OVERALL %.2fx its bar  %s" % (worst, verdict))
    return verdict == "PASS"


# ------------------------------------------------------------------- bench
def loadavg():
    with open("/proc/loadavg") as f:
        return f.read().split()[0:3]


def bench():
    """dW at the shape stagate_epoch actually runs, both kernels, back to back.

    Interleaved rounds, because this machine is shared: a round times core's
    gemm, then S=1, then each split, one launch each closed by a sync. The
    median of 5 rounds is quoted, and the per-round ratio mine/core is
    reported next to it, which survives the load drifting under the run.
    """
    n, G, H = 21986, 500, 256
    flops = 2.0 * n * G * H
    rng = np.random.RandomState(11)
    print("\ndW bench: n=%d G=%d H=%d  (%.2f GFLOP), load %s"
          % (n, G, H, flops / 1e9, " ".join(loadavg())))

    dev = Device()
    # one pair of operands for every kernel, so the timings and the
    # after-the-fact agreement check are all about the same product
    drec = rng.randn(n, G).astype(np.float32)
    h3 = rng.randn(n, H).astype(np.float32)
    # core's kernel, same buffers, same call stagate_epoch.backward makes
    cd, ch, cc = dev.up(drec), dev.up(h3), dev.buf((G, H))
    scope = {"drec": cd, "h3": ch, "g": cc}

    def core_run(acc=0):
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "drec", "h3", "g", G, H, n, A=(1, G), B=(H, 1),
                 acc=acc, scope=scope)
        cp.end()
        dev.submit(enc)

    mine = {}
    for S in (1, 2, 4, 8, 16, 32, 64):
        g = DwGemm(dev, G, H, n, S=S)
        g.set_inputs(drec, h3)
        mine[S] = g

    def sync():
        dev.dev.queue.read_buffer(cc, 0, 4)

    for fn in [lambda: core_run()] + [lambda g=g: g.run() for g in mine.values()]:
        fn()
    sync()
    xs = {"core": [], **{str(S): [] for S in mine}}
    rounds = 5
    for _ in range(rounds):
        t0 = time.perf_counter(); core_run(); sync()
        xs["core"].append((time.perf_counter() - t0) * 1e3)
        for S, g in mine.items():
            t0 = time.perf_counter(); g.run(); sync()
            xs[str(S)].append((time.perf_counter() - t0) * 1e3)

    base = xs["core"]
    print("  %-8s %10s %10s %10s %12s %10s"
          % ("kernel", "min ms", "median ms", "max ms", "TFLOP/s(med)", "vs core"))
    med = {}
    for k, v in xs.items():
        med[k] = float(np.median(v))
    for k, v in xs.items():
        print("  %-8s %10.3f %10.3f %10.3f %12.2f %9.2fx"
              % (k, min(v), med[k], max(v), flops / med[k] / 1e9,
                 med["core"] / med[k]))
    ratios = {k: float(np.median([a / b for a, b in zip(base, v, strict=False)]))
              for k, v in xs.items() if k != "core"}
    print("  per-round median core/mine (load-drift safe): " + "  ".join(
        "%s=%.2fx" % (k, r) for k, r in sorted(ratios.items(), key=lambda t: -t[1])))
    print("  load after %s" % " ".join(loadavg()))

    # The same product the timings ran on, against float64. Cheap here and it
    # is the strongest single witness: at n=21986 a wrong accumulation order,
    # a dropped chunk or a bad guard would not show up at n=1000 alone.
    ref = drec.astype(np.float64).T @ h3.astype(np.float64)
    got = {"core": dev.read("g", (G, H), scope)}
    for S, g in mine.items():
        got["S=%d" % S] = g.out()
    for k, v in got.items():
        compare("n=21986 %s" % k, v, ref, 1e-5)


if __name__ == "__main__":
    ok = check()
    if ok:
        bench()
    else:
        print("check failed; not benching")
        sys.exit(1)
