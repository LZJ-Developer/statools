"""The shared GPU machinery: device, pipelines, resident buffers, graph ops.

Every tool in this directory is a composition of the same pieces -- a strided
GEMM, a handful of edge-parallel passes, an ELU, a reduction, Adam -- so they
live here once. A tool module supplies the shapes, the order of the passes, and
its own reference implementation for the diff test.

Two rules that came out of measuring the first port, and that every caller
depends on:

* **Buffers are resident.** Nothing is created per step; a step submits
  dispatches over buffers that already exist. Allocating a uniform or a bind
  group per dispatch cost 87 us of host time, which at ~30 dispatches was a
  quarter of an epoch.
* **Bind groups are cached by (pipeline, buffers).** Contents change, bindings
  don't -- a uniform is rewritten in place when its values change.
"""
import numpy as np

HDR = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }

// Neumaier's compensated add. A per-thread reduction runs sequentially, so its
// rounding grows with the row count and numpy's pairwise sum does not: on a
// 440-row batch-norm reduction the difference is larger than the whole bar this
// port is held to, and it is worst exactly where a mean is subtracted from its
// own terms. Four extra flops per element, no extra passes.
fn kadd(sum: ptr<function, f32>, c: ptr<function, f32>, v: f32) {
  let t = *sum + v;
  if (abs(*sum) >= abs(v)) {
    *c = *c + ((*sum - t) + v);
  } else {
    *c = *c + ((v - t) + *sum);
  }
  *sum = t;
}
"""

# ---------------------------------------------------------------- gemm
# p = M, N, K, acc, ars, acs, brs, bcs.  A[m,k] lives at m*ars + k*acs, B[k,n]
# at k*brs + n*bcs, so one kernel covers NN/NT/TN/TT with no branches.
#
# As and Bs are staged k-major as four-packs: As[k][m/4] is one 16-byte word
# holding m, m+1, m+2, m+3 for that k. A thread's register block is 4x4, so its
# four x-values are exactly one word and its four y-values another: the inner
# loop moves the same bytes as before in two 128-bit shared loads instead of
# eight 32-bit ones. That is the difference between 12 shared-memory cycles per
# sixteen FMAs and three, and shared memory, not the FP32 pipes, was what the
# 64x64 tile was waiting on (stascan's convs ran at 15% of peak).
GEMM = HDR + r"""
const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const BM4: u32 = 16u;
const BN4: u32 = 16u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let tx = lid.x;
  let ty = lid.y;
  var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0; var a03: f32 = 0.0;
  var a10: f32 = 0.0; var a11: f32 = 0.0; var a12: f32 = 0.0; var a13: f32 = 0.0;
  var a20: f32 = 0.0; var a21: f32 = 0.0; var a22: f32 = 0.0; var a23: f32 = 0.0;
  var a30: f32 = 0.0; var a31: f32 = 0.0; var a32: f32 = 0.0; var a33: f32 = 0.0;

  // The staging mapping: a thread owns one k and four consecutive m (or n).
  let lane = ty * 16u + tx;
  let ak = lane / 16u;
  let ai4 = lane % 16u;
  let nk = (p.c + BK - 1u) / BK;
  for (var kt: u32 = 0u; kt < nk; kt = kt + 1u) {
    let kbase = kt * BK;
    let gk = kbase + ak;
    let gkb = min(gk, p.c - 1u);
    let kab = gk < p.c;
    let gr0 = wid.y * BM + ai4 * 4u;
    let gc0 = wid.x * BN + ai4 * 4u;
    var av: array<f32, 4>;
    var bv: array<f32, 4>;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let gr = gr0 + i;
      av[i] = select(0.0, A[min(gr, p.a - 1u) * p.e + gkb * p.f],
                     gr < p.a && kab);
      let gc = gc0 + i;
      bv[i] = select(0.0, B[gkb * p.g + min(gc, p.b - 1u) * p.h],
                     kab && gc < p.b);
    }
    As[ak * BM4 + ai4] = vec4<f32>(av[0], av[1], av[2], av[3]);
    Bs[ak * BN4 + ai4] = vec4<f32>(bv[0], bv[1], bv[2], bv[3]);
    workgroupBarrier();
    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      let av4 = As[k * BM4 + ty];
      let bv4 = Bs[k * BN4 + tx];
      a00 = a00 + av4.x * bv4.x; a01 = a01 + av4.x * bv4.y;
      a02 = a02 + av4.x * bv4.z; a03 = a03 + av4.x * bv4.w;
      a10 = a10 + av4.y * bv4.x; a11 = a11 + av4.y * bv4.y;
      a12 = a12 + av4.y * bv4.z; a13 = a13 + av4.y * bv4.w;
      a20 = a20 + av4.z * bv4.x; a21 = a21 + av4.z * bv4.y;
      a22 = a22 + av4.z * bv4.z; a23 = a23 + av4.z * bv4.w;
      a30 = a30 + av4.w * bv4.x; a31 = a31 + av4.w * bv4.y;
      a32 = a32 + av4.w * bv4.z; a33 = a33 + av4.w * bv4.w;
    }
    workgroupBarrier();
  }

  let row0 = wid.y * BM + ty * 4u;
  let col0 = wid.x * BN + tx * 4u;
  for (var i: u32 = 0u; i < 4u; i = i + 1u) {
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
      let r = row0 + i;
      let cc = col0 + j;
      if (r < p.a && cc < p.b) {
        // The 4x4 block is held in scalars: a dynamically indexed array spills
        // to scratch memory and costs more than it saves.
        var v: f32 = 0.0;
        let k = i * 4u + j;
        if (k == 0u) { v = a00; } else if (k == 1u) { v = a01; }
        else if (k == 2u) { v = a02; } else if (k == 3u) { v = a03; }
        else if (k == 4u) { v = a10; } else if (k == 5u) { v = a11; }
        else if (k == 6u) { v = a12; } else if (k == 7u) { v = a13; }
        else if (k == 8u) { v = a20; } else if (k == 9u) { v = a21; }
        else if (k == 10u) { v = a22; } else if (k == 11u) { v = a23; }
        else if (k == 12u) { v = a30; } else if (k == 13u) { v = a31; }
        else if (k == 14u) { v = a32; } else { v = a33; }
        let o = r * p.b + cc;
        C[o] = select(v, C[o] + v, p.d == 1u);
      }
    }
  }
}
"""

# The same tile and the same register block for the fully aligned case, with
# 128-bit loads and stores: A and B are bound as vec4, one per thread, and C
# lands as four vec4 rows.
#
# Preconditions, checked by ``Device.gemm`` before it dispatches here:
#   * A is (M,K) row-major and B is (K,N) row-major (both strides 1)
#   * K % 4 == 0 and N % 4 == 0, so every row starts on a vec4 boundary
# Otherwise the generic kernel takes the call; the layouts that need strides
# (dW = X^T @ dH is TN) keep using it.
GEMM_NN = HDR + r"""
const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const BM4: u32 = 16u;
const BN4: u32 = 16u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;

var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let tx = lid.x;
  let ty = lid.y;
  var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0; var a03: f32 = 0.0;
  var a10: f32 = 0.0; var a11: f32 = 0.0; var a12: f32 = 0.0; var a13: f32 = 0.0;
  var a20: f32 = 0.0; var a21: f32 = 0.0; var a22: f32 = 0.0; var a23: f32 = 0.0;
  var a30: f32 = 0.0; var a31: f32 = 0.0; var a32: f32 = 0.0; var a33: f32 = 0.0;

  // A row is K floats = kv vec4; a B row is N floats = nv vec4.
  let kv = p.c / 4u;
  let nv = p.b / 4u;
  let nk = (p.c + BK - 1u) / BK;
  let lane = ty * 16u + tx;          // 0..255
  let ak = lane / 16u;               // this thread's k
  let ai4 = lane % 16u;              // its four m (and four n)

  for (var kt: u32 = 0u; kt < nk; kt = kt + 1u) {
    let kbase = kt * BK;
    let gk = kbase + ak;
    let kab = gk < p.c;
    let gr0 = wid.y * BM + ai4 * 4u;
    let gn0 = wid.x * BN + ai4 * 4u;
    // A's four elements are K floats apart, so they are one component of four
    // different words; B's are contiguous and stay a single vec4.
    let aw = gk / 4u;
    let ac = gk % 4u;
    var av: array<f32, 4>;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let gr = gr0 + i;
      av[i] = select(0.0, A[min(gr, p.a - 1u) * kv + aw][ac], gr < p.a && kab);
    }
    var bv4 = vec4<f32>(0.0);
    if (kab && gn0 < p.b) { bv4 = B[min(gk, p.c - 1u) * nv + ai4 + wid.x * BN4]; }
    As[ak * BM4 + ai4] = vec4<f32>(av[0], av[1], av[2], av[3]);
    Bs[ak * BN4 + ai4] = bv4;
    workgroupBarrier();

    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      let av4 = As[k * BM4 + ty];
      let bv4r = Bs[k * BN4 + tx];
      a00 = a00 + av4.x * bv4r.x; a01 = a01 + av4.x * bv4r.y;
      a02 = a02 + av4.x * bv4r.z; a03 = a03 + av4.x * bv4r.w;
      a10 = a10 + av4.y * bv4r.x; a11 = a11 + av4.y * bv4r.y;
      a12 = a12 + av4.y * bv4r.z; a13 = a13 + av4.y * bv4r.w;
      a20 = a20 + av4.z * bv4r.x; a21 = a21 + av4.z * bv4r.y;
      a22 = a22 + av4.z * bv4r.z; a23 = a23 + av4.z * bv4r.w;
      a30 = a30 + av4.w * bv4r.x; a31 = a31 + av4.w * bv4r.y;
      a32 = a32 + av4.w * bv4r.z; a33 = a33 + av4.w * bv4r.w;
    }
    workgroupBarrier();
  }

  // The 4x4 block lands as four vec4 rows. C is row-major with row stride N,
  // and N % 4 == 0, so a row of the block is one aligned vec4.
  let row0 = wid.y * BM + ty * 4u;
  let col4 = (wid.x * BN + tx * 4u) / 4u;
  if (wid.x * BN + tx * 4u < p.b) {
    if (row0 + 0u < p.a) {
      let o = (row0 + 0u) * nv + col4;
      let v = vec4<f32>(a00, a01, a02, a03);
      C[o] = select(v, C[o] + v, p.d == 1u);
    }
    if (row0 + 1u < p.a) {
      let o = (row0 + 1u) * nv + col4;
      let v = vec4<f32>(a10, a11, a12, a13);
      C[o] = select(v, C[o] + v, p.d == 1u);
    }
    if (row0 + 2u < p.a) {
      let o = (row0 + 2u) * nv + col4;
      let v = vec4<f32>(a20, a21, a22, a23);
      C[o] = select(v, C[o] + v, p.d == 1u);
    }
    if (row0 + 3u < p.a) {
      let o = (row0 + 3u) * nv + col4;
      let v = vec4<f32>(a30, a31, a32, a33);
      C[o] = select(v, C[o] + v, p.d == 1u);
    }
  }
}
"""

# Small A.T @ B outputs leave very few 64x64 tiles. As in TensorFlow.js
# WebGPU's matmul_reduce_webgpu.ts, reduce K within a workgroup. Here
# eight adjacent rows share a group so A loads stay contiguous, and 32
# lanes per row cooperate without atomics. Tail rows must reach every barrier.
TN_REDUCE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> sums: array<f32, 256>;
@compute @workgroup_size(8, 32)
fn main(@builtin(global_invocation_id) g: vec3<u32>,
        @builtin(local_invocation_index) i: u32) {
  let m = g.x;
  let n = g.z;
  var v = 0.0;
  if (m < p.a) {
    for (var k = g.y; k < p.c; k += 32u) {
      v += A[k * p.a + m] * B[k * p.b + n];
    }
  }
  sums[i] = v;
  for (var s = 128u; s >= 8u; s /= 2u) {
    workgroupBarrier();
    if (i < s) { sums[i] += sums[i + s]; }
  }
  if (i < 8u && m < p.a) {
    let o = m * p.b + n;
    C[o] += sums[i];
  }
}
"""

# Keep the same K order as the tiled GEMM for trajectory-sensitive graph
# encoders. Each thread owns one output, with adjacent M rows reading
# contiguous A values. Unrolling lets the device overlap independent loads.
def _tn_ordered(unroll=64):
    products = "\n".join(
        f"    s += A[(k + {j}u) * p.a + m] * B[(k + {j}u) * p.b + n];"
        for j in range(unroll))
    return HDR + f"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= p.a * p.b) {{ return; }}
  let m = g.x % p.a;
  let n = g.x / p.a;
  var s = 0.0;
  var k = 0u;
  for (; k + {unroll}u <= p.c; k += {unroll}u) {{
{products}
  }}
  for (; k < p.c; k++) {{
    s += A[k * p.a + m] * B[k * p.b + n];
  }}
  C[m * p.b + n] += s;
}}
"""


# The dW-shaped GEMM: C[M,N] = A^T @ B with A stored (K,M) row-major and B
# (K,N) row-major -- i.e. the call `gemm` answers with A=(1, M), B=(N, 1), the
# orientation of every `dW = X^T @ dH` in every port's backward. The generic
# kernel walks that operand at stride M, one scalar per thread; here a tile of
# A is a *row block of the source*, contiguous in m, so 16 threads load one
# vec4 each per source row. That alone is ~1.9x.
#
# The rest is the split. At the real shape the output is 512x512, i.e. 8x8 =
# 64 workgroups against ~170 SMs, so three quarters of the card idles for the
# whole contraction no matter how good the inner loop is. S>1 gives each of S
# workgroups a K-chunk, writes the partial into slab wid.z of PART, and
# ``dw_reduce`` adds the slabs. Measured at M=N=512, K=32,340 (stamapper's
# hidden dW), core and the new kernel timed back to back in the same rounds:
#
#     S        1      8     16     32     64     (chunk  4042/512/2032/1024/512)
#     vs core  1.90x  5.47x  6.21x  6.66x  6.64x
#
# S=1 is the flat kernel and is *bitwise* the generic kernel's answer: the same
# 64x64x16 tile, the same single accumulator per output, so the same products
# in the same order. Every split differs only in summation order and lands
# closer to float64 than the unsplit sum did (4.8e-7 vs 8.6e-6 relative at that
# shape), so the split is not a precision trade.
#
# p = M, N, K, dst_base, span, apply_acc. Chunk c of the contraction covers k
# in [c*span, min(K, c*span + span)); workgroup_id.z is c and is 1 when
# unsplit. dst_base lets a caller aim the same kernel at an offset in OUT; it
# is 0 for every call today, and the slab index is wid.z either way.
DW_GEMM = HDR + r"""
const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const BM4: u32 = 16u;
const BN4: u32 = 16u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;   // (K, M) row-major
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;   // (K, N) row-major
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

// As[k][m/4] and Bs[k][n/4]: four-packed along the tile's long axis, so the
// inner loop's four x-values and four y-values are one 128-bit shared load
// each (see the GEMM comment).
var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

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

  let a4 = p.a / 4u;                 // vec4 per source row of A
  let b4 = p.b / 4u;                 // vec4 per source row of B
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
    As[akk * BM4 + amm4] = av;

    let bkk_g = kbase + bkk;
    var bv = vec4<f32>(0.0);
    if (bkk_g < k1 && bn * 4u < p.b) { bv = B[bkk_g * b4 + bn]; }
    Bs[bkk * BN4 + bnn4] = bv;
    workgroupBarrier();

    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      let av4 = As[k * BM4 + ty];
      let bv4r = Bs[k * BN4 + tx];
      a00 = a00 + av4.x * bv4r.x; a01 = a01 + av4.x * bv4r.y;
      a02 = a02 + av4.x * bv4r.z; a03 = a03 + av4.x * bv4r.w;
      a10 = a10 + av4.y * bv4r.x; a11 = a11 + av4.y * bv4r.y;
      a12 = a12 + av4.y * bv4r.z; a13 = a13 + av4.y * bv4r.w;
      a20 = a20 + av4.z * bv4r.x; a21 = a21 + av4.z * bv4r.y;
      a22 = a22 + av4.z * bv4r.z; a23 = a23 + av4.z * bv4r.w;
      a30 = a30 + av4.w * bv4r.x; a31 = a31 + av4.w * bv4r.y;
      a32 = a32 + av4.w * bv4r.z; a33 = a33 + av4.w * bv4r.w;
    }
    workgroupBarrier();
    kbase = kbase + BK;
  }

  // 4x4 register block per thread: a dynamically indexed array would land in
  // scratch and cost more than the 16 scalars do. Chunk c owns slab c of the
  // output, so S == 1 writes to OUT directly and S > 1 writes partials that
  // DW_REDUCE adds up.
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
# PART must be a different buffer from C: one pass cannot read and write it.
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

# h = elu(v)
ELU = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    O[i] = select(exp(min(v, 0.0)) - 1.0, v, v > 0.0);
    i = i + p.c;
  }
}
"""

# g *= elu'(v), read off the forward result: exp(v) = h + 1 on the negative branch
ELUG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> Hh: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i = g.x;
  loop {
    if (i >= p.a) { break; }
    if (V[i] <= 0.0) { G[i] = G[i] * (Hh[i] + 1.0); }
    i = i + p.c;
  }
}
"""

# s = sigmoid(clip(du_s[src] + du_d[dst], +-80));  the clip keeps exp() finite
SCORE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = edges, b = activation
@group(0) @binding(1) var<storage, read> US: array<f32>;
@group(0) @binding(2) var<storage, read> UD: array<f32>;
@group(0) @binding(3) var<storage, read> SR: array<u32>;
@group(0) @binding(4) var<storage, read> DS: array<u32>;
@group(0) @binding(5) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let u = US[SR[g.x]] + UD[DS[g.x]];
  // stagate and its three siblings put sigmoid on the score; stamarker and the
  // others put leaky_relu(0.2). Both are then followed by exp() and the
  // destination softmax, so only the derivative differs.
  S[g.x] = select(1.0 / (1.0 + exp(-clamp(u, -80.0, 80.0))),
                  select(0.2 * u, u, u > 0.0), p.b == 1u);
}
"""

# per-destination max of an edge array over the destination-sorted ranges
MX = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = nodes
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read_write> MX: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }   // p stays bound: an unread uniform is dropped
  var m: f32 = -1e30;
  var i: u32 = R0[wg.x] + li.x;
  loop {
    if (i >= R1[wg.x]) { break; }
    m = max(m, S[i]);
    i = i + 64u;
  }
  t[li.x] = m;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = max(t[li.x], t[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { MX[wg.x] = t[0]; }
}
"""

EXP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = edges
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> MX: array<f32>;
@group(0) @binding(3) var<storage, read> DS: array<u32>;
@group(0) @binding(4) var<storage, read_write> EX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  EX[g.x] = exp(S[g.x] - MX[DS[g.x]]);
}
"""

# grouped sum of an edge array over node ranges.
# p = nodes, indirect, sign:  values[i] (or values[IDX[i]] when indirect = 1)
GSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> E: array<f32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read> IDX: array<u32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = R0[wg.x] + li.x;
  loop {
    if (i >= R1[wg.x]) { break; }
    var v = E[i];
    if (p.b == 1u) { v = E[IDX[i]]; }
    acc = acc + v;
    i = i + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { OUT[wg.x] = select(t[0], -t[0], p.c == 1u); }
}
"""

# att = ex / den[dst]
ATT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = edges
@group(0) @binding(1) var<storage, read> EX: array<f32>;
@group(0) @binding(2) var<storage, read> DN: array<f32>;
@group(0) @binding(3) var<storage, read> DS: array<u32>;
@group(0) @binding(4) var<storage, read_write> AT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  AT[g.x] = EX[g.x] / max(DN[DS[g.x]], 1e-30);
}
"""

# out[dst, :] = sum over edges into dst of att * xp[src, :]      (p.b = hidden)
MSG = HDR + r"""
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
  var h: u32 = li.x;
  loop {
    if (h >= p.b) { break; }
    var acc: f32 = 0.0;
    var i: u32 = R0[wg.x];
    loop {
      if (i >= R1[wg.x]) { break; }
      acc = acc + AT[i] * XP[SR[i] * p.b + h];
      i = i + 1u;
    }
    O[wg.x * p.b + h] = acc;
    h = h + 64u;
  }
}
"""

# datt[e] += sum_j dout[dst_e, j] * xp[src_e, j]          (p.b = hidden)
DATT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> DO: array<f32>;
@group(0) @binding(2) var<storage, read> XP: array<f32>;
@group(0) @binding(3) var<storage, read> SR: array<u32>;
@group(0) @binding(4) var<storage, read> DS: array<u32>;
@group(0) @binding(5) var<storage, read_write> DA: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var j: u32 = 0u;
  loop {
    if (j >= p.b) { break; }
    acc = acc + DO[DS[g.x] * p.b + j] * XP[SR[g.x] * p.b + j];
    j = j + 1u;
  }
  DA[g.x] = DA[g.x] + acc;
}
"""

# dxp[src, :] = sum over edges out of src of att * dout[dst, :]
# Source-order traversal: IDX[i] is the edge's id in destination order, and
# DST_S[i] its destination, both in the source-sorted permutation.
DXS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> DO: array<f32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read> IDX: array<u32>;
@group(0) @binding(6) var<storage, read> DST_S: array<u32>;
@group(0) @binding(7) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var h: u32 = li.x;
  loop {
    if (h >= p.b) { break; }
    var acc: f32 = 0.0;
    var i: u32 = R0[wg.x];
    loop {
      if (i >= R1[wg.x]) { break; }
      acc = acc + AT[IDX[i]] * DO[DST_S[i] * p.b + h];
      i = i + 1u;
    }
    O[wg.x * p.b + h] = acc;
    h = h + 64u;
  }
}
"""

# per-destination sum of -(datt * att) / den[dst]          (p.a = nodes)
DDEN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> AT: array<f32>;
@group(0) @binding(3) var<storage, read> DN: array<f32>;
@group(0) @binding(4) var<storage, read> DS: array<u32>;
@group(0) @binding(5) var<storage, read> R0: array<u32>;
@group(0) @binding(6) var<storage, read> R1: array<u32>;
@group(0) @binding(7) var<storage, read_write> OUT: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var i: u32 = R0[wg.x] + li.x;
  loop {
    if (i >= R1[wg.x]) { break; }
    acc = acc - DA[i] * AT[i] / max(DN[DS[i]], 1e-30);
    i = i + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { OUT[wg.x] = t[0]; }
}
"""

# du = (datt/den[dst] + dden[dst]) * ex * s * (1 - s)
DUKV = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = edges, b = activation
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> DN: array<f32>;
@group(0) @binding(3) var<storage, read> DD: array<f32>;
@group(0) @binding(4) var<storage, read> EX: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;
@group(0) @binding(6) var<storage, read> DS: array<u32>;
@group(0) @binding(7) var<storage, read_write> DU: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let d = DS[g.x];
  let sg = S[g.x];
  let dex = DA[g.x] / max(DN[d], 1e-30);
  let dact = select(sg * (1.0 - sg), select(0.2, 1.0, sg > 0.0), p.b == 1u);
  DU[g.x] = (dex + DD[d]) * EX[g.x] * dact;
}
"""

# dxp[node, :] += du[node] * a[:]                          (p.b = hidden)
RANK1 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> DU: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var h: u32 = li.x;
  loop {
    if (h >= p.b) { break; }
    O[wg.x * p.b + h] = O[wg.x * p.b + h] + DU[wg.x] * A[h];
    h = h + 64u;
  }
}
"""

# drec = (rec - x) * 2/size, plus the loss partials       (p.b = ff(2/size))
MSE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = len, b = ff(2/len), c = grid stride
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let d = R[i] - X[i];
    D[i] = d * ff(p.b);
    acc = acc + d * d;
    i = i + p.c;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = t[0]; }
}
"""

# squares of a gradient into PART[g]     (p.a = len, p.c = grid stride)
SQ = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    acc = acc + G[i] * G[i];
    i = i + p.c;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = t[0]; }
}
"""

# stat[0] = loss, stat[1] = ||g||, stat[2] = clip scale = min(1, max/(||g||+1e-6))
FINAL = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = loss size, b = ff(max_norm)
@group(0) @binding(1) var<storage, read> PL: array<f32>;
@group(0) @binding(2) var<storage, read> G1: array<f32>;
@group(0) @binding(3) var<storage, read> G2: array<f32>;
@group(0) @binding(4) var<storage, read> G3: array<f32>;
@group(0) @binding(5) var<storage, read> G4: array<f32>;
@group(0) @binding(6) var<storage, read> G5: array<f32>;
@group(0) @binding(7) var<storage, read> G6: array<f32>;
@group(0) @binding(8) var<storage, read_write> S: array<f32>;
var<workgroup> tl: array<f32, 64>;
var<workgroup> ts: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var loss: f32 = 0.0;
  var sq: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.c) { break; }   // p.c is the partial count
    loss = loss + PL[i];
    sq = sq + G1[i] + G2[i] + G3[i] + G4[i] + G5[i] + G6[i];
    i = i + 64u;
  }
  tl[li.x] = loss;
  ts[li.x] = sq;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      tl[li.x] = tl[li.x] + tl[li.x + step];
      ts[li.x] = ts[li.x] + ts[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x != 0u) { return; }
  loss = tl[0];
  sq = ts[0];
  let nrm = sqrt(sq);
  S[0] = loss / f32(p.a);
  S[1] = nrm;
  S[2] = min(1.0, ff(p.b) / (nrm + 1e-6));
}
"""

# adam on a contiguous tensor: p = len, ff(lr), ff(wd), ff(1-b1^t), ff(1-b2^t)
ADAM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;
@group(0) @binding(4) var<storage, read> GR: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;   // S[2] = clip scale
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let o = g.x;
  // torch scales the *gradient* by the clip coefficient and nothing else:
  // the coefficient cancels between Adam's normalised step and its own moment
  // history, so the step length is lr whatever the clip was. Scaling lr as
  // well (the first version of this kernel did) under-steps by the coefficient
  // -- 0.37x on stacame's joint clip, measured against float64.
  let lr = ff(p.b);
  // torch's Adam folds L2 into the gradient, then applies bias correction
  let gr = GR[o] * S[2] + ff(p.c) * W[o];
  let m = 0.9 * M[o] + 0.1 * gr;
  let v = 0.999 * V[o] + 0.001 * gr * gr;
  M[o] = m;
  V[o] = v;
  W[o] = W[o] - lr * (m / ff(p.d)) / (sqrt(v / ff(p.e)) + 1e-8);
}
"""


# torch.optim.SGD with momentum, nesterov=False: buf = mu*buf + g; p -= lr*buf.
# The other optimiser the thirteen tools use, and the only one STASCAN takes
# (its trainer builds SGD(lr, momentum=0.9)). p = length, lr, weight_decay,
# momentum -- all three of the last as float bits, and the decay is folded into
# the gradient the way torch does it, before the momentum buffer. p.e is the
# grid stride: STASCAN's first linear is 25088x256 = 6.4M floats, 100,352
# workgroups against the 65,535 a WebGPU dispatch allows, so the pass sweeps
# the tensor in two rounds; a tensor that fits is swept once, as before.
SGD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<f32>;
@group(0) @binding(3) var<storage, read> GR: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var o: u32 = g.x;
  loop {
    if (o >= p.a) { break; }
    let buf = ff(p.d) * M[o] + GR[o] + ff(p.c) * W[o];
    M[o] = buf;
    W[o] = W[o] - ff(p.b) * buf;
    o = o + p.e;
  }
}
"""

def fbits(x):
    return int(np.float32(x).view(np.uint32))


def U(*vals):
    return np.array([int(v) for v in vals], np.uint32)

# Softmax down the batch axis: for each class column c, P[:, c] = softmax(M[:, c]).
# stamarker's classifier does exactly this (F.softmax(x, dim=0)) before handing
# the result to a cross-entropy that then normalises over classes -- not a
# no-op, and the reason its loss differs from a plain softmax classifier.
SMAXB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = rows, b = cols
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let c = wg.x;
  var m: f32 = -1e30;
  var b: u32 = li.x;
  loop {
    if (b >= p.a) { break; }
    m = max(m, M[b * p.b + c]);
    b = b + 64u;
  }
  t[li.x] = m;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = max(t[li.x], t[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  let mx = t[0];
  workgroupBarrier(); // finish reading the maximum before reducing the sum
  var s: f32 = 0.0;
  b = li.x;
  loop {
    if (b >= p.a) { break; }
    s = s + exp(M[b * p.b + c] - mx);
    b = b + 64u;
  }
  t[li.x] = s;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let den = t[0];
  b = li.x;
  loop {
    if (b >= p.a) { break; }
    O[b * p.b + c] = exp(M[b * p.b + c] - mx) / den;
    b = b + 64u;
  }
}
"""

# Cross-entropy on the class axis, written out: torch's F.cross_entropy treats
# its input as logits, so here it normalises what the batch-axis softmax
# produced. One workgroup per row; the gradient falls out of the same pass.
CELOSS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = cols, c = ff(1/rows)
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<u32>;
@group(0) @binding(3) var<storage, read_write> DS: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let b = wg.x;
  var m: f32 = -1e30;
  var c: u32 = li.x;
  loop {
    if (c >= p.b) { break; }
    m = max(m, S[b * p.b + c]);
    c = c + 64u;
  }
  t[li.x] = m;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = max(t[li.x], t[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  let mx = t[0];
  workgroupBarrier(); // finish reading the maximum before reducing the sum
  var s: f32 = 0.0;
  c = li.x;
  loop {
    if (c >= p.b) { break; }
    s = s + exp(S[b * p.b + c] - mx);
    c = c + 64u;
  }
  t[li.x] = s;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let den = t[0];
  let y = Y[b];
  c = li.x;
  loop {
    if (c >= p.b) { break; }
    let q = exp(S[b * p.b + c] - mx) / den;
    DS[b * p.b + c] = (q - select(0.0, 1.0, c == y)) * ff(p.c);
    c = c + 64u;
  }
  if (li.x == 0u) {
    PART[wg.x] = ((mx + log(den)) - S[b * p.b + y]) * ff(p.c);
  }
}
"""

# VJP of the batch-axis softmax: dM[b,c] = P[b,c] * (dP[b,c] - sum_b P[b,c] dP[b,c])
SMAXBB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = rows, b = cols
@group(0) @binding(1) var<storage, read> Pv: array<f32>;
@group(0) @binding(2) var<storage, read> DP: array<f32>;
@group(0) @binding(3) var<storage, read_write> DM: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let c = wg.x;
  var acc: f32 = 0.0;
  var b: u32 = li.x;
  loop {
    if (b >= p.a) { break; }
    acc = acc + Pv[b * p.b + c] * DP[b * p.b + c];
    b = b + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let dot = t[0];
  b = li.x;
  loop {
    if (b >= p.a) { break; }
    DM[b * p.b + c] = Pv[b * p.b + c] * (DP[b * p.b + c] - dot);
    b = b + 64u;
  }
}
"""


# out[b, :] += bias[:]      (p.b = cols, p.c = grid stride)
BIAS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = O[i] + B[i % p.b];
    i = i + p.c;
  }
}
"""

# NHWC ReLU training can recover the gradient mask from the output.
# Adding the bias in place keeps only one activation per conv layer.
BIAS_RELU = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  for (var i = g.x; i < p.a; i = i + p.c) {
    O[i] = max(O[i] + B[i % p.b], 0.0);
  }
}
"""

# column sums of a (rows, cols) matrix: O[c] = sum_b M[b, c]     (p.a rows, p.b cols)
#
# Kept as the generic path: one workgroup per column, every thread walking that
# column down the rows. That walk is the wrong way round -- consecutive threads
# are p.b floats apart, so each 4-byte read pulls its own 32-byte sector and the
# kernel runs at 42 GB/s of the card's ~1.8 TB/s (stascan measures 9.8 ms for
# 411 MB on VGG16's first layer). Device.colsum uses COLSUM_V for the shapes it
# can, and this one for anything else.
COLSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  var acc: f32 = 0.0;
  var b: u32 = li.x;
  loop {
    if (b >= p.a) { break; }
    acc = acc + M[b * p.b + wg.x];
    b = b + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { O[wg.x] = t[0]; }
}
"""


# The coalesced column sum: O[c] = sum_b M[b, c] for cols % 4 == 0. A thread
# owns four consecutive columns (one vec4) and walks rows; a warp then covers
# 32*16 bytes of one row instead of 32 sectors of different rows. The rows are
# cut into blocks (grid.y), each workgroup writing its own (cols) partial for
# SUMSTACK when there is more than one -- one workgroup per column would be
# 64-wide at Cout=64 and the card would sit half idle.
#
# p = rows, cols, rows per block, cols/4 (nv).
COLSUM_V = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> M: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> O: array<vec4<f32>>;
var<workgroup> sm: array<vec4<f32>, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let nv = p.d;
  let gx = wg.x * 16u + li.x;
  let r0 = wg.y * p.c;
  var rend = r0 + p.c;
  if (rend > p.a) { rend = p.a; }
  var acc = vec4<f32>(0.0);
  if (gx < nv) {
    var r = r0 + li.y;
    loop {
      if (r >= rend) { break; }
      acc = acc + M[r * nv + gx];
      r = r + 16u;
    }
  }
  sm[li.y * 16u + li.x] = acc;
  workgroupBarrier();
  if (li.y == 0u && gx < nv) {
    var s = sm[li.x];
    for (var j: u32 = 1u; j < 16u; j = j + 1u) { s = s + sm[j * 16u + li.x]; }
    O[wg.y * nv + gx] = s;
  }
}
"""


# whole-array sum: O[0] = sum V[i]    (p.a = len)
SUMV = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.a) { break; }
    acc = acc + V[i];
    i = i + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { O[0] = t[0]; }
}
"""


# O[i] += E[i]      -- an objective that lives on the embedding joins here
# Strided: the embedding of a tutorial-scale run is more than 4.19M floats
# (stavelo's head output is 10.4M), and a raw (len + 63) // 64 dispatch would
# need more than the 65,535 workgroups one dispatch is allowed.
VADD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> E: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = O[i] + E[i];
    i = i + p.c;
  }
}
"""


# O = A * B elementwise. Needed by anything that applies a per-element mask --
# dropout's inverted mask, above all (STASCAN's classifier carries Dropout(0.5),
# which is active in train mode and off in eval). SCALE is an axpy and cannot
# express it.
MUL = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = A[i] * B[i];
    i = i + p.b;
  }
}
"""


# Triplet margin loss, per triplet. torch's pairwise_distance adds ``eps`` to the
# difference before taking the norm, which is not the same as adding it after,
# and TripletMarginLoss clamps at zero -- so an inactive triplet contributes no
# gradient at all. One workgroup per triplet, threads over the latent axis.
TRI = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = triplets, b = latent, c/d = ff(margin/eps), e = workgroups
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> IA: array<u32>;
@group(0) @binding(3) var<storage, read> IP: array<u32>;
@group(0) @binding(4) var<storage, read> IN: array<u32>;
@group(0) @binding(5) var<storage, read_write> GA: array<f32>;
@group(0) @binding(6) var<storage, read_write> GP: array<f32>;
@group(0) @binding(7) var<storage, read_write> GN: array<f32>;
@group(0) @binding(8) var<storage, read_write> PART: array<f32>;
var<workgroup> tap: array<f32, 64>;
var<workgroup> tan: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  // One whole workgroup per triplet, so the grid stride counts workgroups, not
  // threads. Twelve sections at k=100 produce ~470k triplets, which is above
  // the 65,535-workgroup cap; without this loop that is a hard dispatch error.
  // Every thread in the group shares `wg.x`, so the barrier count stays uniform.
  var t: u32 = wg.x;
  loop {
    if (t >= p.a) { break; }
    let eps = ff(p.d);
    let a = IA[t] * p.b;
    let q = IP[t] * p.b;
    let r = IN[t] * p.b;
    var sap: f32 = 0.0;
    var san: f32 = 0.0;
    var h: u32 = li.x;
    loop {
      if (h >= p.b) { break; }
      let dap = Z[a + h] - Z[q + h] + eps;
      let dan = Z[a + h] - Z[r + h] + eps;
      sap = sap + dap * dap;
      san = san + dan * dan;
      h = h + 64u;
    }
    tap[li.x] = sap;
    tan[li.x] = san;
    workgroupBarrier();
    var step: u32 = 32u;
    loop {
      if (step == 0u) { break; }
      if (li.x < step) {
        tap[li.x] = tap[li.x] + tap[li.x + step];
        tan[li.x] = tan[li.x] + tan[li.x + step];
      }
      workgroupBarrier();
      step = step / 2u;
    }
    let dap = sqrt(tap[0]);
    let dan = sqrt(tan[0]);
    let act = max(0.0, ff(p.c) + dap - dan);
    if (li.x == 0u) { PART[t] = act / f32(p.a); }
    // mean over triplets, so each active triplet carries 1/T
    let w = select(0.0, 1.0 / f32(p.a), act > 0.0);
    h = li.x;
    loop {
      if (h >= p.b) { break; }
      let ea = Z[a + h] - Z[q + h] + eps;
      let en = Z[a + h] - Z[r + h] + eps;
      // L = margin + ||a-p|| - ||a-n||: the anchor moves away from the positive
      // *and* towards the negative, so both distances contribute. Keeping only
      // the first term (what this kernel did) understates the triplet gradient
      // by the negative-distance part; the float64 references transcribed the
      // same omission, which is why check_staligner and check_stacame_step
      // passed. Caught by tools/torch_diff_staligner.py against torch autograd.
      GA[t * p.b + h] = w * (ea / dap - en / dan);
      GP[t * p.b + h] = -w * ea / dap;
      GN[t * p.b + h] = w * en / dan;
      h = h + 64u;
    }
    workgroupBarrier();
    t = t + p.e;
  }
}
"""

# OUT[node, :] += sum over that node's triplet rows of E[t, :]
# p = nodes, b = latent; ranges R0/R1 index a stable role ordering of anchor-sorted rows
RSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> E: array<f32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@group(0) @binding(5) var<storage, read> ORDER: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var h: u32 = li.x;
  loop {
    if (h >= p.b) { break; }
    var acc: f32 = 0.0;
    var i: u32 = R0[wg.x];
    loop {
      if (i >= R1[wg.x]) { break; }
      acc = acc + E[ORDER[i] * p.b + h];
      i = i + 1u;
    }
    O[wg.x * p.b + h] = O[wg.x * p.b + h] + acc;
    h = h + 64u;
  }
}
"""


# out = softplus(v) + 1e-6   (stavelo's rates must stay positive)
SPLUS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = log(1.0 + exp(V[i])) + 1e-6;
    i = i + p.c;
  }
}
"""

# cosine loss per row and its gradient:
#   l = 1 - <x,y>/(|x||y|);  dl/dx = -(1/|x|)(y/|y| - cos * x/|x|), scaled by p.c
COSG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = cols, c = ff(weight/rows)
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> DX: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> txy: array<f32, 64>;
var<workgroup> txx: array<f32, 64>;
var<workgroup> tyy: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var sxy: f32 = 0.0;
  var sxx: f32 = 0.0;
  var syy: f32 = 0.0;
  var c: u32 = li.x;
  loop {
    if (c >= p.b) { break; }
    let xv = X[wg.x * p.b + c];
    let yv = Y[wg.x * p.b + c];
    sxy = sxy + xv * yv;
    sxx = sxx + xv * xv;
    syy = syy + yv * yv;
    c = c + 64u;
  }
  txy[li.x] = sxy; txx[li.x] = sxx; tyy[li.x] = syy;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      txy[li.x] = txy[li.x] + txy[li.x + step];
      txx[li.x] = txx[li.x] + txx[li.x + step];
      tyy[li.x] = tyy[li.x] + tyy[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  // torch's cosine_similarity clamps the denominator at 1e-8
  let nx = max(sqrt(txx[0]), 1e-8);
  let ny = max(sqrt(tyy[0]), 1e-8);
  let cs = txy[0] / (nx * ny);
  if (li.x == 0u) { PART[wg.x] = (1.0 - cs) * ff(p.c); }
  let k = ff(p.c) / nx;
  c = li.x;
  loop {
    if (c >= p.b) { break; }
    let yv = Y[wg.x * p.b + c];
    let xv = X[wg.x * p.b + c];
    DX[wg.x * p.b + c] = -k * (yv / ny - cs * xv / nx);
    c = c + 64u;
  }
}
"""

# stavelo's head: ds = beta*u - gamma*s, du = alpha - beta*u, then through
# softplus. This kernel walks the three blocks in one pass.
SPLIT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = genes
@group(0) @binding(1) var<storage, read> RAW: array<f32>;   // pre-softplus (rows, 3b)
@group(0) @binding(2) var<storage, read> DDS: array<f32>;   // dL/d ds      (rows, b)
@group(0) @binding(3) var<storage, read> DDU: array<f32>;   // dL/d du      (rows, b)
@group(0) @binding(4) var<storage, read> U: array<f32>;     // spliced u    (rows, b)
@group(0) @binding(5) var<storage, read> S: array<f32>;     // unspliced s  (rows, b)
@group(0) @binding(6) var<storage, read_write> DRAW: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a * p.b) { return; }
  let r = g.x / p.b;
  let j = g.x % p.b;
  let u = U[r * p.b + j];
  let s = S[r * p.b + j];
  let dd_s = DDS[r * p.b + j];
  let dd_u = DDU[r * p.b + j];
  // alpha gets du only, beta gets both, gamma gets ds only
  let da = dd_u;
  let db = dd_s * u - dd_u * u;
  let dg = -dd_s * s;
  let sp = 1.0 / (1.0 + exp(-RAW[r * p.b * 3u + j]));
  let sp2 = 1.0 / (1.0 + exp(-RAW[r * p.b * 3u + p.b + j]));
  let sp3 = 1.0 / (1.0 + exp(-RAW[r * p.b * 3u + 2u * p.b + j]));
  DRAW[r * p.b * 3u + j] = da * sp;
  DRAW[r * p.b * 3u + p.b + j] = db * sp2;
  DRAW[r * p.b * 3u + 2u * p.b + j] = dg * sp3;
}
"""


# stavelo's rates: ds = beta*u - gamma*s , du = alpha - beta*u,
# where the head is three contiguous blocks of F.  (p.a = rows, p.b = F,
# p.c = grid stride: rows x F is 3.5M at the tutorial's shape)
HEAD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> O: array<f32>;      // (rows, 3F) post-softplus
@group(0) @binding(2) var<storage, read> U: array<f32>;      // (rows, F)
@group(0) @binding(3) var<storage, read> S: array<f32>;      // (rows, F)
@group(0) @binding(4) var<storage, read_write> DS: array<f32>;
@group(0) @binding(5) var<storage, read_write> DU: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let r = i / p.b;
    let j = i % p.b;
    let a = O[r * p.b * 3u + j];
    let b = O[r * p.b * 3u + p.b + j];
    let c = O[r * p.b * 3u + 2u * p.b + j];
    let u = U[i];
    let s = S[i];
    DS[i] = b * u - c * s;
    DU[i] = a - b * u;
    i = i + p.c;
  }
}
"""


# one elementwise activation, chosen by p.b: 0 relu, 1 leaky(0.01), 2 sigmoid,
# 3 exp, 4 identity (stage's `relu=False`). p.c is a grid stride: an input matrix has more elements than WebGPU
# allows workgroups (65535 per dimension), so one dispatch sweeps it in passes.
ACT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    var y: f32 = max(v, 0.0);
    if (p.b == 1u) { y = select(0.01 * v, v, v > 0.0); }
    if (p.b == 2u) { y = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0))); }
    if (p.b == 3u) { y = exp(min(v, 80.0)); }
    if (p.b == 4u) { y = v; }
    O[i] = y;
    i = i + p.c;
  }
}
"""

# G *= act'(V); sigmoid and exp read their derivative off the forward result
ACTG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> Hh: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    var d: f32 = select(0.0, 1.0, V[i] > 0.0);
    if (p.b == 1u) { d = select(0.01, 1.0, V[i] > 0.0); }
    if (p.b >= 2u) { d = Hh[i]; }
    if (p.b == 2u) { d = Hh[i] * (1.0 - Hh[i]); }
    if (p.b == 4u) { d = 1.0; }
    G[i] = G[i] * d;
    i = i + p.c;
  }
}
"""

# z = mu + sqrt(var)*eps, the sampling step kept on the device so its eps is
# the same array the backward reads
REPARAM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> MU: array<f32>;
@group(0) @binding(2) var<storage, read> VAR: array<f32>;
@group(0) @binding(3) var<storage, read> EP: array<f32>;
@group(0) @binding(4) var<storage, read_write> Z: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  Z[g.x] = MU[g.x] + sqrt(max(VAR[g.x], 0.0)) * EP[g.x];
}
"""

# O = ff(p.c)*O + ff(p.b)*S: a scaled copy, and an axpy. A mean over heads is
# two of these on the way forward and one per head on the way back; with p.c=0
# the stale contents of O cannot leak into the result. p.d is a grid stride.
SCALE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = ff(p.c) * O[i] + ff(p.b) * S[i];
    i = i + p.d;
  }
}
"""

# batch norm in training mode (batch statistics, biased variance), one
# workgroup per feature: STAT gets [mu, sigma] per feature for the backward
BNSTATS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = rows, b = features
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> GAM: array<f32>;
@group(0) @binding(3) var<storage, read> BET: array<f32>;
@group(0) @binding(4) var<storage, read_write> XH: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@group(0) @binding(6) var<storage, read_write> STAT: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  // Welford, not E[x^2] - mu^2: the batch's own statistics are all there is on
  // the training path, and a feature that is nearly constant across the batch
  // (the usual case at initialisation) makes that subtraction lose digits --
  // stage's latent is collinear at init and a 4e-5 variance cost three of them.
  // Same two passes over the data as before; torch's batch norm is Welford too.
  var mean: f32 = 0.0;
  var m2: f32 = 0.0;
  var n: f32 = 0.0;
  var b: u32 = 0u;
  loop {
    if (b >= p.a) { break; }
    let v = V[b * p.b + wg.x];
    n = n + 1.0;
    let d = v - mean;
    mean = mean + d / n;
    m2 = m2 + d * (v - mean);
    b = b + 1u;
  }
  let mu = mean;
  let sd = sqrt(max(m2 / max(n, 1.0), 0.0) + 1e-5);
  STAT[wg.x * 2u] = mu;
  STAT[wg.x * 2u + 1u] = sd;
  var k: u32 = 0u;
  loop {
    if (k >= p.a) { break; }
    let xh = (V[k * p.b + wg.x] - mu) / sd;
    XH[k * p.b + wg.x] = xh;
    O[k * p.b + wg.x] = xh * GAM[wg.x] + BET[wg.x];
    k = k + 1u;
  }
}
"""

# dx = gamma/sigma * (dy - mean(dy) - xhat * mean(dy*xhat)); dgamma, dbeta
BNBACK = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = rows, b = features
@group(0) @binding(1) var<storage, read_write> G: array<f32>;   // dy in, dx out
@group(0) @binding(2) var<storage, read> XH: array<f32>;
@group(0) @binding(3) var<storage, read> GAM: array<f32>;
@group(0) @binding(4) var<storage, read> STAT: array<f32>;
@group(0) @binding(5) var<storage, read_write> DGA: array<f32>;
@group(0) @binding(6) var<storage, read_write> DBE: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  var c1: f32 = 0.0;
  var c2: f32 = 0.0;
  var k: u32 = 0u;
  loop {
    if (k >= p.a) { break; }
    let dy = G[k * p.b + wg.x];
    kadd(&s1, &c1, dy);
    kadd(&s2, &c2, dy * XH[k * p.b + wg.x]);
    k = k + 1u;
  }
  let inv = 1.0 / f32(p.a);
  s1 = s1 + c1;
  s2 = s2 + c2;
  DGA[wg.x] = s2;
  DBE[wg.x] = s1;
  var j: u32 = 0u;
  loop {
    if (j >= p.a) { break; }
    let dy = G[j * p.b + wg.x];
    let xh = XH[j * p.b + wg.x];
    G[j * p.b + wg.x] = GAM[wg.x] / STAT[wg.x * 2u + 1u]
        * (dy - s1 * inv - xh * s2 * inv);
    j = j + 1u;
  }
}
"""

# The reparameterised posterior, differentiated, with the KL term folded in:
#   z = mu + sd*eps, var = exp(mv), sd = sqrt(var)
#   dmu  = dz + c1*mu                       (c1 = beta/rows)
#   dmv  = dz*eps/(2*sd)*var + c2*(var - 1)     (c2 = beta/(2*rows))
# Both the sampling path and the regulariser land here, once.
#
# The regulariser term is dKL/dmv, not dKL/dvar: the network emits mv with
# var = exp(mv), so dKL/dvar = 0.5*(1 - 1/var) still needs its factor var.
# Writing dKL/dvar there instead gave every parameter upstream of the v heads
# the wrong sign under Adam, and it survived the float64 check because that
# check transcribed the same expression; `tools/torch_diff_stax.py`, which runs
# the vendored model, is what caught it.
PG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;        // a = len, b/c = ff(c1), ff(c2)
@group(0) @binding(1) var<storage, read> DZ: array<f32>;
@group(0) @binding(2) var<storage, read> EP: array<f32>;
@group(0) @binding(3) var<storage, read> VAR: array<f32>;
@group(0) @binding(4) var<storage, read> MU: array<f32>;
@group(0) @binding(5) var<storage, read_write> DM: array<f32>;
@group(0) @binding(6) var<storage, read_write> DV: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let v = max(VAR[g.x], 0.0);
  DM[g.x] = DZ[g.x] + ff(p.b) * MU[g.x];
  DV[g.x] = DZ[g.x] * EP[g.x] / (2.0 * sqrt(max(v, 1e-30))) * v
      + ff(p.c) * (v - 1.0);
}
"""


# drec = sign(rec - x) * ff(p.b), plus the loss partials  (p.a = len, c = stride)
# stage's L1 terms: the latent is matched to the coordinates, and the
# reconstruction is matched with both MSE and L1.
L1 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> R: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let d = R[i] - X[i];
    // At exact equality the subgradient is 0, as torch's L1Loss and np.sign
    // give; taking +b there would be a formula difference, not a tolerance one.
    let b = ff(p.b);
    D[i] = select(select(b, 0.0, d == 0.0), -b, d < 0.0);
    acc = acc + abs(d);
    i = i + p.c;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = t[0]; }
}
"""

# Bitonic sort of every row, carrying the permutation.
# p.a = row width to sort (a power of two), p.b = rows, p.c = valid count: slots
# past the count are substituted with +inf on both sides, so a short last batch
# pads against itself and contributes nothing. p.d = the source row stride --
# the projections arrive contiguous at width ``count`` and are written sorted at
# width ``a``, which is what lets the sort take a non-power-of-two batch.
BSORT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<storage, read_write> IDX: array<u32>;
var<workgroup> sv: array<f32, 1024>;
var<workgroup> si: array<u32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  let base = wg.x * p.a;
  var l: u32 = li.x;
  loop {
    if (l >= p.a) { break; }
    sv[l] = select(V[wg.x * p.d + l], 1e30, l >= p.c);
    si[l] = l;
    l = l + 256u;
  }
  workgroupBarrier();
  var k: u32 = 2u;
  loop {
    if (k > p.a) { break; }
    var j: u32 = k / 2u;
    loop {
      if (j == 0u) { break; }
      var t: u32 = li.x;
      loop {
        if (t >= p.a) { break; }
        let m = t ^ j;
        if (m > t) {
          let up = (t & k) == 0u;
          let a = sv[t];
          let b = sv[m];
          let swp = select(a < b, b < a, up);   // up: swap when a > b, i.e. ascending
          if (swp) {
            sv[t] = b; sv[m] = a;
            let ia = si[t]; si[t] = si[m]; si[m] = ia;
          }
        }
        t = t + 256u;
      }
      workgroupBarrier();
      j = j / 2u;
    }
    k = k * 2u;
  }
  var o: u32 = li.x;
  loop {
    if (o >= p.a) { break; }
    O[base + o] = sv[o];
    IDX[base + o] = si[o];
    o = o + 256u;
  }
}
"""

# d = XS - YS ; PART[row] += d*d          (p.a = rows, p.b = width, p.c = count)
# The sliced-Wasserstein term's difference of the two sorted projection rows;
# slots past the count are the sort's padding and must not be differenced.
SWD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> XS: array<f32>;
@group(0) @binding(2) var<storage, read> YS: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.b) { break; }
    var d: f32 = 0.0;
    if (i < p.c) {
      d = XS[wg.x * p.b + i] - YS[wg.x * p.b + i];
      acc = acc + d * d;
    }
    D[wg.x * p.b + i] = d;
    i = i + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = t[0]; }
}
"""

# dx[row, idx[row, i]] = ds[row, i] * ff(p.c)
# The sort's permutation is what carries the gradient back to the sample it came
# from; it is a permutation per row, so there is no race. p.a = rows,
# p.b = count, p.c = ff(scale), p.d = the sorted rows' stride.
SCAT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> DS: array<f32>;
@group(0) @binding(3) var<storage, read_write> DX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a * p.b) { return; }
  let r = g.x / p.b;
  let i = g.x % p.b;
  DX[r * p.b + IDX[r * p.d + i]] = DS[r * p.d + i] * ff(p.c);
}
"""


# ---------------------------------------------------------------- conv
# A 2-D convolution as a matmul whose A operand is generated, not stored.
# Channels last throughout: X is (N, Hin, Win, Cin), the weights are
# (Cout, Cin, KH, KW) flattened *and transposed* to (K, Cout) row-major -- the
# same (K, N) layout gemm_nn takes -- and Y is the row-major (M, Cout) with
# M = N*outH*outW, which is exactly (N, outH, outW, Cout) flattened. A conv's
# output therefore feeds the next conv with no transpose, and an image arrives
# in this layout to begin with; NCHW would cost one full-tensor transpose per
# layer, which at VGG's sizes is more than the convolutions themselves.
# p = M, Cout, K, acc(reserved), inH|inW<<16, outW|Cin<<16,
# stride|KH<<8|pad<<16|KW<<24, outH*outW. The A tile's im2col address is
# computed inside the loader, so the 64x64 tile and the 4x4 register block are
# gemm_nn's, and no im2col buffer exists. Requires Cout % 4 == 0 and the three
# buffers 16-byte aligned. The 64-wide fallback is `_conv2d_block(4, 4)` --
# the same generator that emits the 8x8 and 8x4 tiles, so the kernel body has
# one source and only the block size and k depth differ.
# The same convolution with no tiling: one thread per output position, looping
# the whole K for every output channel. It is the slow one -- 10x the tiled
# kernel at K=576 and 800x at K=4608, because it reuses nothing -- and exists
# only for the widths the tiled kernel's vec4 stores cannot write. Same packing,
# so Device.conv chooses between them with one branch.
CONV_DIRECT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let inH = p.e & 0xffffu; let inW = p.e >> 16u;
  let outW = p.f & 0xffffu; let inC = p.f >> 16u;
  let stride = p.g & 0xffu; let kh = (p.g >> 8u) & 0xffu;
  let kw = (p.g >> 24u) & 0xffu; let pad = i32((p.g >> 16u) & 0xffu);
  let ksz = kh * kw;
  let m = g.x;
  let b = m / p.h; let pos = m % p.h;
  let oh = pos / outW; let ow = pos % outW;
  for (var oc = 0u; oc < p.b; oc = oc + 1u) {
    var acc: f32 = 0.0;
    for (var k = 0u; k < p.c; k = k + 1u) {
      let ic = k / ksz; let t = k % ksz;
      let ih = i32(oh * stride + t / kw) - pad;
      let iw = i32(ow * stride + t % kw) - pad;
      if (ih >= 0 && ih < i32(inH) && iw >= 0 && iw < i32(inW)) {
        acc = acc + X[((b * inH + u32(ih)) * inW + u32(iw)) * inC + ic]
                    * W[k * p.b + oc];
      }
    }
    Y[m * p.b + oc] = acc;
  }
}
"""


def _conv2d_block(rows, cols, kpt=2):
    """The 64-wide conv tile, generalised to a ``rows`` x ``cols`` block.

    Three things were measured on SCAN's thirteen layers; one of them paid:

    * **Register block.** The 64x64 tile stages a vec4 per thread for A and one
      for B and spends them on 16 FMAs; a 16*rows x 16*cols tile stages
      ``rows/4`` vec4 for A and ``cols/4`` for B on ``rows*cols`` FMAs, so
      shared traffic per FMA falls from 0.5 to 0.25 floats (8x8: 16 floats per
      64 FMAs). On its own: 12.0 -> 12.6 TMAC/s summed over the layers. The
      tile is *not* waiting on shared memory, which is what the GEMM comment
      above predicted.
    * **A deeper k block** (``kpt`` BK=16 rounds staged per barrier pair):
      12.6 -> 14.1 TMAC/s. The gain is per stall rather than per multiply, so
      the kernel *is* paying its staging round -- but see the next point.
    * **Double buffering** (issue the next round's gather before the multiply):
      14.2 TMAC/s -- no better than ``kpt``, so the staging round is not one
      exposed load latency to hide. It is removed rather than switched off.

    What actually caps this kernel is the GEMM under it: the 2048^3 GEMM of the
    same tile measures 12.8 TMAC/s here against ~52 TMAC/s of FP32 FMA on this
    card (25%). A Winograd F(2,3) rewrite would cut the multiplies 2.25x and
    multiply *that* number, which is the next lever -- not this kernel's shape.

    Emitted from Python rather than written out: the inner loop is
    ``rows*cols`` named accumulators with no branch, which at 8x8 is 64
    declarations and 64 FMAs that no one should retype. The packing, the
    launcher's centroid hoisting and the vec4 stores are emitted here; ``(4, 4)``
    reproduces the original 64-wide fallback bit for bit, and
    ``check_conv`` holds every registered variant against the same float64
    reference.
    """
    bm, bn, bk = 16 * rows, 16 * cols, 16 * kpt
    av, bv = rows // 4, cols // 4          # staged vec4 per thread, A and B
    a_sz, b_sz = (bm // 4) * bk, (bn // 4) * bk
    comp = "xyzw"
    decl = "\n".join(f"  var a{i}_{j}: f32 = 0.0;"
                      for i in range(rows) for j in range(cols))
    centre = "\n".join(
        f"  var cen{i}: u32 = 0u; var oh{i}: i32 = 0; var ow{i}: i32 = 0;"
        for i in range(rows))
    resolve = []
    for i in range(rows):
        g = f"gm0 + {i}u" if i else "gm0"
        resolve.append(f"""  let ok{i} = {g} < p.a;
  if (ok{i}) {{
    let b = ({g}) / outCount; let pos = ({g}) % outCount;
    let ohh = pos / outW; let oww = pos % outW;
    oh{i} = i32(ohh * stride); ow{i} = i32(oww * stride);
    cen{i} = (b * inH + ohh * stride) * inW * inC + oww * stride * inC;
  }}""")
    resolve = "\n".join(resolve)
    fetch = "\n".join(
        [f"      let av{q} = As[ca + k * BM4 + ty * {av}u + {q}u];" for q in range(av)]
        + [f"      let bv{q} = Bs[cb + k * BN4 + tx * {bv}u + {q}u];" for q in range(bv)])
    fma = "\n".join(
        f"      a{i}_{j} = a{i}_{j} + av{i // 4}.{comp[i % 4]}"
        f" * bv{j // 4}.{comp[j % 4]};"
        for i in range(rows) for j in range(cols))
    store = f"""  let row0 = wid.y * BM + ty * {rows}u;
  let col4 = (wid.x * BN + tx * {cols}u) / 4u;
""" + "\n".join(
        f"  if (row0 + {i}u < p.a) {{\n" +
        "\n".join(f"    if (col4 + {q}u < nv) {{ C[(row0 + {i}u) * nv + col4 + {q}u]"
                  f" = vec4<f32>({', '.join(f'a{i}_{4 * q + c}' for c in range(4))}); }}"
                  for q in range(bv)) + "\n  }"
        for i in range(rows))

    def block(kbase, aoff, boff):
        """One BK-wide staging round: ``kpt`` taps, gathered then stored."""
        gather = "\n".join(
            f"""      var v{i}: f32 = 0.0;
      let in{i} = ok{i} && okg && u32(oh{i} + hd) < u32(uinH) && u32(ow{i} + wd) < u32(uinW);
      if (in{i}) {{ v{i} = X[cen{i} + tdoff]; }}"""
            for i in range(rows))
        sa = "\n".join(
            f"      As[{aoff} + (ak + kk * 16u) * BM4 + am * {av}u + {q}u]"
            " = vec4<f32>(" + ", ".join(f"v{4 * q + c}" for c in range(4)) + ");"
            for q in range(av))
        sb = "\n".join(
            f"""      let gn{q} = wid.x * BN4 + am * {bv}u + {q}u;
      var b{q} = vec4<f32>(0.0);
      if (gk < p.c && gn{q} < nv) {{ b{q} = B[gk * nv + gn{q}]; }}
      Bs[{boff} + (ak + kk * 16u) * BN4 + am * {bv}u + {q}u] = b{q};"""
            for q in range(bv))
        return f"""    for (var kk: u32 = 0u; kk < {kpt}u; kk = kk + 1u) {{
      let gk = {kbase} + ak + kk * 16u;
      let okg = gk < p.c;
      let ic = gk / ksz;
      let ktap = gk % ksz;
      let hd = i32(ktap / kw3) - pad;
      let wd = i32(ktap % kw3) - pad;
      let tdoff = bitcast<u32>(hd * inWc + wd * i32(inC) + i32(ic));
{gather}
{sa}
{sb}
    }}"""

    body = f"""  for (var kt: u32 = 0u; kt < nk; kt = kt + 1u) {{
    let kbase = kt * BK;
{block("kbase", "0u", "0u")}
    workgroupBarrier();
    let ca = 0u;
    let cb = 0u;
    for (var k: u32 = 0u; k < BK; k = k + 1u) {{
{fetch}
{fma}
    }}
    workgroupBarrier();
  }}"""

    return HDR + f"""
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const BM4: u32 = {bm // 4}u;
const BN4: u32 = {bn // 4}u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;      // NHWC
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>; // (K, N) row-major
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;

var<workgroup> As: array<vec4<f32>, {a_sz}>;
var<workgroup> Bs: array<vec4<f32>, {b_sz}>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
  let tx = lid.x;
  let ty = lid.y;
  let lane = ty * 16u + tx;
  let inH = p.e & 0xffffu;
  let inW = p.e >> 16u;
  let outW = p.f & 0xffffu;
  let inC = p.f >> 16u;
  let stride = p.g & 0xffu;
  let kh3 = (p.g >> 8u) & 0xffu;
  let kw3 = (p.g >> 24u) & 0xffu;
  let ksz = kh3 * kw3;
  let pad = i32((p.g >> 16u) & 0xffu);
  let outCount = p.h;
  let nv = p.b / 4u;
  let nk = (p.c + BK - 1u) / BK;

{decl}

  // A thread stages ``rows`` consecutive output positions for one tap, so the
  // position half of the address is resolved once, out of the k loop.
  let ak = lane / 16u;
  let am = lane % 16u;
  let gm0 = wid.y * BM + am * {rows}u;
  let inWc = i32(inW * inC);
  let uinH = i32(inH);
  let uinW = i32(inW);
{centre}
{resolve}

{body}

{store}
}}
"""


def _conv2d_dx_block(rows, cols, kpt=2):
    """The dX gather, with the register block and k depth of ``_conv2d_block``.

    dX is a gather kernel (see the comment above the dX section): the A operand is dY read
    through the inverse tap map, so widening the block means each thread
    resolves ``rows`` input positions once and reuses them across ``cols``
    channels. Its epilogue stays scalar -- dX's row stride is Cin, which has no
    vec4 guarantee.
    """
    bm, bn, bk = 16 * rows, 16 * cols, 16 * kpt
    av, bv = rows // 4, cols // 4
    a_sz, b_sz = (bm // 4) * bk, (bn // 4) * bk
    comp = "xyzw"
    decl = "\n".join(f"  var a{i}_{j}: f32 = 0.0;"
                      for i in range(rows) for j in range(cols))
    centre = "\n".join(
        f"  var bctr{i}: u32 = 0u; var hp{i}: i32 = 0; var wp{i}: i32 = 0;"
        for i in range(rows))
    resolve = []
    for i in range(rows):
        g = f"gm0 + {i}u" if i else "gm0"
        resolve.append(f"""  let ok{i} = {g} < p.a;
  if (ok{i}) {{
    let pos = ({g}) % plane;
    hp{i} = i32(pos / inW) + pad; wp{i} = i32(pos % inW) + pad;
    bctr{i} = (({g}) / plane) * outH * outW * cout;
  }}""")
    resolve = "\n".join(resolve)
    fetch = "\n".join(
        [f"      let av{q} = As[ca + k * BM4 + ty * {av}u + {q}u];" for q in range(av)]
        + [f"      let bv{q} = Bs[cb + k * BN4 + tx * {bv}u + {q}u];" for q in range(bv)])
    fma = "\n".join(
        f"      a{i}_{j} = a{i}_{j} + av{i // 4}.{comp[i % 4]}"
        f" * bv{j // 4}.{comp[j % 4]};"
        for i in range(rows) for j in range(cols))
    store = f"""  let row0 = wid.y * BM + ty * {rows}u;
  let col0 = wid.x * BN + tx * {cols}u;
""" + "\n".join(
        f"  if (row0 + {i}u < p.a) {{\n" + "\n".join(
            f"    if (col0 + {j}u < p.b) {{ DX[(row0 + {i}u) * p.b + col0 + {j}u] = a{i}_{j}; }}"
            for j in range(cols)) + "\n  }"
        for i in range(rows))

    def block(kbase, aoff, boff):
        gather = "\n".join(
            f"""      let o{i} = select(0xffffffffu, dyoff(bctr{i}, hp{i} - dh, wp{i} - dw, oc), ok{i} && okg);
      var v{i}: f32 = 0.0;
      if (o{i} != 0xffffffffu) {{ v{i} = DY[o{i}]; }}"""
            for i in range(rows))
        sa = "\n".join(
            f"      As[{aoff} + (ak + kk * 16u) * BM4 + am * {av}u + {q}u]"
            " = vec4<f32>(" + ", ".join(f"v{4 * q + c}" for c in range(4)) + ");"
            for q in range(av))
        bvals = "\n".join(
            f"""      let icv{j} = ic0 + {j}u;
      bv[{j}] = select(0.0, W[(min(icv{j}, p.b - 1u) * ksz + tap) * cout + oc],
                       gk < p.c && icv{j} < p.b);"""
            for j in range(cols))
        sb = "\n".join(
            f"      Bs[{boff} + (ak + kk * 16u) * BN4 + am * {bv}u + {q}u]"
            " = vec4<f32>(" + ", ".join(f"bv[{4 * q + c}]" for c in range(4)) + ");"
            for q in range(bv))
        return f"""    for (var kk: u32 = 0u; kk < {kpt}u; kk = kk + 1u) {{
      let gk = {kbase} + ak + kk * 16u;
      let okg = gk < p.c;
      let tap = gk / cout;
      let oc = gk % cout;
      let dh = i32(tap / kw3);
      let dw = i32(tap % kw3);
      let ic0 = wid.x * BN + am * {cols}u;
      var bv: array<f32, {cols}>;
{gather}
{sa}
{bvals}
{sb}
    }}"""

    body = f"""  for (var kt: u32 = 0u; kt < nk; kt = kt + 1u) {{
    let kbase = kt * BK;
{block("kbase", "0u", "0u")}
    workgroupBarrier();
    let ca = 0u;
    let cb = 0u;
    for (var k: u32 = 0u; k < BK; k = k + 1u) {{
{fetch}
{fma}
    }}
    workgroupBarrier();
  }}"""

    return HDR + f"""
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const BM4: u32 = {bm // 4}u;
const BN4: u32 = {bn // 4}u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> DY: array<f32>;       // (M, Cout)
@group(0) @binding(2) var<storage, read> W: array<f32>;        // (K, Cout)
@group(0) @binding(3) var<storage, read_write> DX: array<f32>; // (N, Hin, Win, Cin)

var<workgroup> As: array<vec4<f32>, {a_sz}>;
var<workgroup> Bs: array<vec4<f32>, {b_sz}>;

// The dY offset a shifted input position reads, or 0xffffffff when the shift
// leaves the image or (at stride > 1) does not land on the stride grid.
fn dyoff(bctr: u32, nh: i32, nw: i32, oc: u32) -> u32 {{
  let cout = p.f;
  let ohh = p.d & 0xffffu;
  let oww = p.d >> 16u;
  let sdi = p.g & 0xffu;
  if (nh < 0 || nw < 0) {{ return 0xffffffffu; }}
  if (sdi == 1u) {{
    if (u32(nh) >= ohh || u32(nw) >= oww) {{ return 0xffffffffu; }}
    return bctr + (u32(nh) * oww + u32(nw)) * cout + oc;
  }}
  let sd = i32(sdi);
  if (nh % sd != 0 || nw % sd != 0) {{ return 0xffffffffu; }}
  let oh = u32(nh) / sdi;
  let ow = u32(nw) / sdi;
  if (oh >= ohh || ow >= oww) {{ return 0xffffffffu; }}
  return bctr + (oh * oww + ow) * cout + oc;
}}

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
  let tx = lid.x;
  let ty = lid.y;
  let lane = ty * 16u + tx;
  let inH = p.e & 0xffffu;
  let inW = p.e >> 16u;
  let outH = p.d & 0xffffu;
  let outW = p.d >> 16u;
  let stride = p.g & 0xffu;
  let kh3 = (p.g >> 8u) & 0xffu;
  let kw3 = (p.g >> 24u) & 0xffu;
  let ksz = kh3 * kw3;
  let pad = i32((p.g >> 16u) & 0xffu);
  let cout = p.f;
  let plane = inH * inW;
  let nk = (p.c + BK - 1u) / BK;

{decl}

  let ak = lane / 16u;
  let am = lane % 16u;
  let gm0 = wid.y * BM + am * {rows}u;
{centre}
{resolve}

{body}

{store}
}}
"""


def _conv2d_dw_block(rows, cols, kpt=2):
    """The dW kernel, with the register block and k depth of ``_conv2d_block``.

    Here the register block is over *weight* rows, and the reduction this
    dispatch's chunk walks is the position axis, so ``kpt`` stages two
    positions per round. The carry that turns ``rows`` consecutive weight rows
    into one channel/tap advance runs per staged position.
    """
    bm, bn, bk = 16 * rows, 16 * cols, 16 * kpt
    av, bv = rows // 4, cols // 4
    a_sz, b_sz = (bm // 4) * bk, (bn // 4) * bk
    comp = "xyzw"
    decl = "\n".join(f"  var a{i}_{j}: f32 = 0.0;"
                      for i in range(rows) for j in range(cols))
    fetch = "\n".join(
        [f"      let av{q} = As[ca + k * BM4 + ty * {av}u + {q}u];" for q in range(av)]
        + [f"      let bv{q} = Bs[cb + k * BN4 + tx * {bv}u + {q}u];" for q in range(bv)])
    fma = "\n".join(
        f"      a{i}_{j} = a{i}_{j} + av{i // 4}.{comp[i % 4]}"
        f" * bv{j // 4}.{comp[j % 4]};"
        for i in range(rows) for j in range(cols))
    store = f"""  let row0 = wid.y * BM + ty * {rows}u;
  let col4 = (wid.x * BN + tx * {cols}u) / 4u;
  let pbase = wid.z * (p.a * p.b / 4u);
""" + "\n".join(
        f"  if (row0 + {i}u < p.a) {{\n" + "\n".join(
            f"    if (col4 + {q}u < nv) {{ DW[pbase + (row0 + {i}u) * nv + col4 + {q}u]"
            f" = vec4<f32>({', '.join(f'a{i}_{4 * q + c}' for c in range(4))}); }}"
            for q in range(bv)) + "\n  }"
        for i in range(rows))

    def block(kbase, aoff, boff):
        carry = "\n".join(
            f"""      let gk{i} = gr0 + {i}u;
      var v{i}: f32 = 0.0;
      if (gk{i} < p.a && inb) {{
        let ih = ohs + dhj;
        let iw = ows + dwj;
        if (u32(ih) < inH && u32(iw) < inW) {{
          v{i} = X[bpl + (u32(ih) * inW + u32(iw)) * inC + icj];
        }}
      }}
      dwj = dwj + 1;
      if (dwj == i32(kw3)) {{
        dwj = 0;
        dhj = dhj + 1;
        if (dhj == i32(kh3)) {{ dhj = 0; icj = icj + 1u; }}
      }}"""
            for i in range(rows))
        sa = "\n".join(
            f"      As[{aoff} + (ak + kk * 16u) * BM4 + am * {av}u + {q}u]"
            " = vec4<f32>(" + ", ".join(f"v{4 * q + c}" for c in range(4)) + ");"
            for q in range(av))
        sb = "\n".join(
            f"""      let gn{q} = wid.x * BN4 + am * {bv}u + {q}u;
      var b{q} = vec4<f32>(0.0);
      if (gm < mend && gn{q} < nv) {{ b{q} = DY[gm * nv + gn{q}]; }}
      Bs[{boff} + (ak + kk * 16u) * BN4 + am * {bv}u + {q}u] = b{q};"""
            for q in range(bv))
        return f"""    for (var kk: u32 = 0u; kk < {kpt}u; kk = kk + 1u) {{
      let gm = {kbase} + ak + kk * 16u;
      let inb = gm < mend;
      let b = gm / cnt;
      let pos = gm % cnt;
      let oh = pos / outW;
      let ow = pos % outW;
      let gr0 = wid.y * BM + am * {rows}u;
      var icj = gr0 / ksz;
      var tj = gr0 % ksz;
      var dhj = i32(tj / kw3);
      var dwj = i32(tj % kw3);
      let ohs = i32(oh * stride) - pad;
      let ows = i32(ow * stride) - pad;
      let bpl = b * inH * inW * inC;
{carry}
{sa}
{sb}
    }}"""

    body = f"""  for (var kt: u32 = 0u; kt < nk; kt = kt + 1u) {{
    let kbase = mbase + kt * BK;
{block("kbase", "0u", "0u")}
    workgroupBarrier();
    let ca = 0u;
    let cb = 0u;
    for (var k: u32 = 0u; k < BK; k = k + 1u) {{
{fetch}
{fma}
    }}
    workgroupBarrier();
  }}"""

    return HDR + f"""
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const BM4: u32 = {bm // 4}u;
const BN4: u32 = {bn // 4}u;
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;         // (N, Hin, Win, Cin)
@group(0) @binding(2) var<storage, read> DY: array<vec4<f32>>;  // (M, Cout)
@group(0) @binding(3) var<storage, read_write> DW: array<vec4<f32>>; // (split, K, Cout)

var<workgroup> As: array<vec4<f32>, {a_sz}>;
var<workgroup> Bs: array<vec4<f32>, {b_sz}>;

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
  let tx = lid.x;
  let ty = lid.y;
  let lane = ty * 16u + tx;
  let inH = p.e & 0xffffu;
  let inW = p.e >> 16u;
  let outW = p.f & 0xffffu;
  let inC = p.f >> 16u;
  let stride = p.g & 0xffu;
  let kh3 = (p.g >> 8u) & 0xffu;
  let kw3 = (p.g >> 24u) & 0xffu;
  let ksz = kh3 * kw3;
  let pad = i32((p.g >> 16u) & 0xffu);
  let outH = (inH + 2u * u32(pad) - kh3) / stride + 1u;
  let cnt = outH * outW;
  let nv = p.b / 4u;
  let mbase = wid.z * p.c;
  var len = p.c;
  if (mbase + len > p.h) {{ len = p.h - mbase; }}
  let mend = mbase + len;
  let nk = (len + BK - 1u) / BK;

{decl}

  let ak = lane / 16u;
  let am = lane % 16u;

{body}

{store}
}}
"""


# 2x2 max pool, stride 2, channels last. p = total outputs, inW, Cin, grid
# stride, outW, outH. Both input sides must be even, which is every stage of a
# VGG stack (224 -> 112 -> 56 -> 28 -> 14 -> 7); an odd side would read past
# the window and is rejected on the host side rather than masked here.
#
# The grid stride (p.d) is what a 32-image batch at VGG16's first stage needs:
# 32*112*112*64 = 25.7M outputs is 401,408 workgroups, 6.1x the 65,535
# WebGPU allows per dimension, so the pass sweeps the map in 7 rounds. When
# the map fits, the stride is one round wider than the whole grid and every
# thread loops once -- the same single pass as before the field existed.
MAXPOOL = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var o: u32 = g.x;
  loop {
    if (o >= p.a) { break; }
    let c = o % p.c;
    let q = o / p.c;
    let span = p.e * p.f;
    let n = q / span;
    let pos = q % span;
    let i = pos / p.e;
    let j = pos % p.e;
    // The 2x2 window is one channel stride across and one row (p.b * p.c) down.
    let r0 = ((n * p.f * 2u + i * 2u) * p.b + j * 2u) * p.c + c;
    let r1 = r0 + p.b * p.c;
    Y[o] = max(max(X[r0], X[r0 + p.c]), max(X[r1], X[r1 + p.c]));
    o = o + p.d;
  }
}
"""


MAXPOOL_BACK = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // same packing, same stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> DX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var o: u32 = g.x;
  loop {
    if (o >= p.a) { break; }
    let c = o % p.c;
    let q = o / p.c;
    let span = p.e * p.f;
    let n = q / span;
    let pos = q % span;
    let i = pos / p.e;
    let j = pos % p.e;
    let r0 = ((n * p.f * 2u + i * 2u) * p.b + j * 2u) * p.c + c;
    let r1 = r0 + p.b * p.c;
    // The forward's max is symmetric, so on a tie every tied position carries
    // the same value forward and the gradient belongs to all of them equally.
    // A concrete consumer needs one owner, and the choice here is the first
    // maximum in (top-left, top-right, bottom-left, bottom-right) order -- the
    // order a flattening of the window produces, so numpy's argmax makes the
    // same choice and the reference can state it rather than avoid ties.
    // Strict > keeps the earlier position.
    var best = X[r0];
    var idx = r0;
    if (X[r0 + p.c] > best) { best = X[r0 + p.c]; idx = r0 + p.c; }
    if (X[r1] > best) { best = X[r1]; idx = r1; }
    if (X[r1 + p.c] > best) { best = X[r1 + p.c]; idx = r1 + p.c; }
    // Zero the other three rather than rely on a cleared dX: overlapping
    // windows cannot happen at stride 2, so each position is written by
    // exactly one thread and the pass is idempotent over a reused buffer.
    DX[r0] = 0.0;
    DX[r0 + p.c] = 0.0;
    DX[r1] = 0.0;
    DX[r1 + p.c] = 0.0;
    DX[idx] = G[o];
    o = o + p.d;
  }
}
"""


# ---------------------------------------------------------------- conv backward
# dX (transposed convolution) and dW (A^T @ dY), both from dY in the forward's
# (M, Cout) layout. Two tiles rather than one because the two gradients have
# different free dimensions: dX accumulates over the output channels and sums
# over the positions, dW accumulates over the positions and sums over the
# channels-and-taps.
#
# **dX: a gather kernel tiled over input positions, not a matmul plus col2im.**
# The textbook route is dA = dY @ W^T into an (M, K) buffer followed by a col2im
# scatter. The intermediate is the size of the im2col matrix and is written and
# read once: 50176*576*4 B = 115.6 MB each way at VGG16's 64->64 layer on a
# 224x224 map, against dX's own 3.2M floats = 12.8 MB -- two extra DRAM passes
# over the whole activation, every layer. Tiling the *input* positions makes the
# scatter disappear instead: output row p is input pixel p and output column c
# is channel c, one to one, so the epilogue writes dX where col2im would have
# written. Each A element then costs one index computation, which is what the
# forward's loader already pays for its im2col.
#
# The A operand is dY gathered through the inverse tap map: for input pixel i
# and tap t, the output position is o = (i + pad - t)/stride, which contributes
# only when that division is exact and o lies inside the output grid. j runs
# over (tap, output channel) rather than (channel, tap) so 16 consecutive
# reduction indices are 16 consecutive dY floats.
#
# The columns are Cin, so Cin not a multiple of 4 leaves part of the 64-wide
# tile idle -- VGG16's first layer runs 3 of 64 columns, 1.85G MACs for 87M
# useful ones. At the 3.5 TMAC/s the tiled forward reaches on that same layer
# (86.7M MACs in 0.025 ms) that is ~0.5 ms once per step, for the one layer in
# the network with a 3-channel input; a narrower tile would cut that waste but
# slow every other shape, so the wide tile stays. The epilogue stores scalars
# for the same reason: a vec4 store needs Cin % 4, and Cin is 3 at the front of
# VGG16.
#
# p = M_in (=N*Hin*Win), Cin, Kred (=KH*KW*Cout), outH|outW<<16, inH|inW<<16,
# Cout, stride|KH<<8|pad<<16|KW<<24, unused.
# **dW: a dedicated kernel, because the A operand does not exist.** dW = A^T @
# dY with A the im2col of X, and Device.gemm takes its operands from a buffer
# through a stride pair -- a padded gather cannot be expressed that way. Going
# through gemm therefore means materialising A first: one more kernel and two
# more DRAM passes over M*K (115.6 MB each way at 64->64 on 224x224), against
# 12.8 MB of X re-read through L2 by the fused kernel. The dedicated kernel is
# less code than the im2col kernel gemm would need, which is the whole argument.
#
# Its parallelism is only (K/BM)*(Cout/BN) tiles -- 1 at VGG16's first layer,
# 5 at its second (the 128-row, 64-channel tile) and 144 at its last (the
# 128x128 one) -- so a layer with few tiles leaves most of the card idle while
# a handful of workgroups carry the whole reduction: at 128 FP32 FMA/cycle/SM
# and 1.8 GHz, the second layer's 370M MACs per tile is ~1.6 ms on a busy SM,
# several times the 0.282 ms the whole layer's forward takes (Device.conv's
# table). The reduction over m is therefore cut into chunks, one per grid.z, so
# it stays one dispatch (512 dispatches would be ~5 ms of host time at ~10 us
# each, more than the work), each chunk writing its own (K, Cout) partial for
# SUMSTACK to add. Chunk sizes land the partials at up to ~38 MB over VGG16's
# layers (37.7 MB at 512->512); the split is sized from the dispatched tile's
# own workgroup count, not a 64x64 one.
#
# Rows are K = Cin*KH*KW, columns Cout, so the epilogue's vec4 rows and the
# dY vec4 loads need the forward's same precondition: Cout % 4 == 0 and 16-byte
# alignment. Unlike dX there is no scalar fallback: VGG16 is % 4 at every layer,
# and an odd-Cout model is already on the forward's 800x-slower untiled path.
#
# p = K, Cout, chunk length (m), unused, inH|inW<<16, outW|Cin<<16,
# stride|KH<<8|pad<<16|KW<<24, M (total reduction length).
# O = sum over p.b slices of S[s*p.a + i]. The split-k partials of a conv
# backward are the only caller; the addition runs in slice order so two runs of
# the same step produce the same bits.
SUMSTACK = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = slice length, b = slices, c = grid stride
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    var acc: f32 = 0.0;
    for (var s: u32 = 0u; s < p.b; s = s + 1u) {
      acc = acc + S[s * p.a + i];
    }
    O[i] = acc;
    i = i + p.c;
  }
}
"""


# DST[idx[r], :] += w * SRC[r, :] -- a block of rows landing back on arbitrary
# global rows. One invocation per row, so the write is serial inside a row and
# safe across rows only while each index appears once (MMD blocks and triplet
# scatters both satisfy that; a repeated index here would race).
SROW = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = row length, c = ff(w)
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> SRC: array<f32>;
@group(0) @binding(3) var<storage, read_write> DST: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let r = IDX[g.x] * p.b;
  let o = g.x * p.b;
  let w = ff(p.c);
  for (var j: u32 = 0u; j < p.b; j = j + 1u) {
    DST[r + j] = DST[r + j] + w * SRC[o + j];
  }
}
"""


# ACC += w * SRC, flat: the weights of the several objectives that share one
# embedding are summed here rather than by repeating each one's kernel.
WADD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = len, b = ff(weight)
@group(0) @binding(1) var<storage, read> SRC: array<f32>;
@group(0) @binding(2) var<storage, read_write> ACC: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  ACC[g.x] = ACC[g.x] + ff(p.b) * SRC[g.x];
}
"""


# torch clips the sum of both models' gradients against one norm, so the two
# per-model reductions (FINAL) are joined here instead of in a host scalar.
JSTAT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = ff(max_norm)
@group(0) @binding(1) var<storage, read> A: array<f32>;   // stat: loss, norm, scale
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(1)
fn main() {
  let nrm = sqrt(A[1] * A[1] + B[1] * B[1]);
  S[0] = A[0] + B[0];
  S[1] = nrm;
  S[2] = min(1.0, ff(p.a) / (nrm + 1e-6));
}
"""


SHADERS = {
    "srow": SROW, "wadd": WADD, "jstat": JSTAT,
    "tn_reduce": TN_REDUCE, "tn_ordered": _tn_ordered(),
    "gemm": GEMM, "gemm_nn": GEMM_NN, "dw_gemm": DW_GEMM, "dw_reduce": DW_REDUCE, "elu": ELU, "elug": ELUG,
    "conv2d": _conv2d_block(4, 4), "conv_direct": CONV_DIRECT, "maxpool": MAXPOOL,
    "conv2d_r8c8": _conv2d_block(8, 8), "conv2d_r8c4": _conv2d_block(8, 4),
    "conv2d_dx_r8c8": _conv2d_dx_block(8, 8),
    "conv2d_dx_r8c4": _conv2d_dx_block(8, 4),
    "conv2d_dw_r8c8": _conv2d_dw_block(8, 8),
    "conv2d_dw_r8c4": _conv2d_dw_block(8, 4),
    "conv2d_dx": _conv2d_dx_block(4, 4), "conv2d_dw": _conv2d_dw_block(4, 4),
    "maxpool_back": MAXPOOL_BACK, "sumstack": SUMSTACK,
    "score": SCORE, "mx": MX,
    "act": ACT, "actg": ACTG, "scale": SCALE, "reparam": REPARAM,
    "bnstats": BNSTATS, "bnback": BNBACK, "pg": PG,
    "l1": L1, "bsort": BSORT, "swd": SWD, "scat": SCAT,
    "exp": EXP, "gsum": GSUM, "att": ATT, "msg": MSG, "datt": DATT,
    "dxs": DXS, "dden": DDEN, "dukv": DUKV, "rank1": RANK1, "mse": MSE,
    "sq": SQ, "final": FINAL, "adam": ADAM, "sgd": SGD,
    "smaxb": SMAXB, "celoss": CELOSS, "smaxbb": SMAXBB,
    "bias_relu": BIAS_RELU,
    "bias": BIAS, "colsum": COLSUM, "colsum_v": COLSUM_V, "mul": MUL, "sumv": SUMV, "vadd": VADD, "tri": TRI, "rsum": RSUM, "splus": SPLUS, "cosg": COSG, "split": SPLIT, "head": HEAD,
}

# Kernels that sweep their buffer with the stride in p.c. Derived from
# the source, so a new strided kernel cannot be left out.
STRIDED = {k for k, src in SHADERS.items() if "+ p.c" in src}

# A module's own shader can put its stride in another slot when a-c already
# carry shape (stadiffuser: a = total, b = L, c = C, d = stride), so the
# derivation above cannot see it. Listed here, the zero-stride guard covers
# those too -- an unlisted one hangs the queue instead of failing.
STRIDE_AT = {"sd_tr": 3, "sd_upb": 3, "sd_downb": 3,
             "sd_convdX": 4, "sd_slice": 4, "sd_gelub": 1,
             # dw_reduce's p.c is the accumulate flag and its stride is the
             # fourth slot; a zero there sweeps forever on its own
             "dw_reduce": 3,
             # tri's stride counts workgroups (one group per triplet) and has
             # to live in p.e: a-d carry T, the latent width and the two floats
             "tri": 4,
             # stamo's gather is one row per workgroup: a = rows, b = columns,
             # c = the row stride in workgroups (not grid()'s element stride)
             "gath": 2}


def _wgpu():
    """Import ``wgpu`` at first use, not at module import.

    Importing it costs ~66 ms and loads the Vulkan loader. Everything in this
    module except :class:`Device` -- the shader sources, the stride table, the
    host-side helpers other modules call -- is plain Python, and the kernels'
    host halves (STAMO's collate and guidance graph, the MNN pairing) have to
    import on a machine with no adapter, so that they can be tested there.
    Constructing a ``Device`` is what needs the card.
    """
    import wgpu

    return wgpu


def _metal_gemm():
    """64x64 tiles, 64 threads, four 4x4 quadrants per thread.

    Keep accumulators in registers. Dynamic indexing can spill the 16
    vec4s to thread-local memory. Only expand the independent outputs:
    retain the original 16-wide K loop and its summation order.
    """
    init, update, store = [], [], []
    for i in range(8):
        for j in range(2):
            name = f"acc{i}_{j}"
            init.append(f"var {name} = vec4<f32>(0.0);")
            update.append(f"{name} += x{i // 4}[{i % 4}] * y{j};")
            row = (i // 4) * 32 + i % 4
            store.append(f"save(row + {row}u, col4 + {8 * j}u, {name});")

    return HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;
var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;

fn save(row: u32, col4: u32, value: vec4<f32>) {
  if (row < p.a && col4 < p.b / 4u) {
    let i = row * (p.b / 4u) + col4;
    C[i] = select(value, C[i] + value, p.d == 1u);
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(local_invocation_id) l: vec3<u32>,
        @builtin(workgroup_id) g: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let m = g.y * 64u;
  let n = g.x * 64u;
""" + "\n".join(init) + r"""
  for (var t = 0u; t < p.c; t += 16u) {
    for (var q = lane; q < 256u; q += 64u) {
      let k = t + q / 16u;
      let row = m + (q % 16u) * 4u;
      let col = n + (q % 16u) * 4u;
      var av = vec4<f32>(0.0);
      var bv = vec4<f32>(0.0);
      if (k < p.c && row < p.a) {
        // Last partial row pack: duplicate valid reads, suppress extra stores.
        av = vec4<f32>(A[row * p.e + k * p.f],
                       A[min(row + 1u, p.a - 1u) * p.e + k * p.f],
                       A[min(row + 2u, p.a - 1u) * p.e + k * p.f],
                       A[min(row + 3u, p.a - 1u) * p.e + k * p.f]);
      }
      if (k < p.c && col < p.b) {
        let pos = k * p.g + col * p.h;
        bv = vec4<f32>(B[pos], B[pos+p.h], B[pos+2u*p.h], B[pos+3u*p.h]);
      }
      As[q] = av;
      Bs[q] = bv;
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      let x0 = As[k * 16u + l.y];
      let x1 = As[k * 16u + l.y + 8u];
      let y0 = Bs[k * 16u + l.x];
      let y1 = Bs[k * 16u + l.x + 8u];
""" + "\n".join(update) + r"""
    }
    workgroupBarrier();
  }
  let row = m + l.y * 4u;
  let col4 = n / 4u + l.x;
""" + "\n".join(store) + "\n}"


class Device:
    """Adapter, pipelines, and the dispatch path. One per process."""

    def __init__(self, index=None):
        """The preferred adapter, or discrete card number ``index``.

        On a box with several identical cards the preferred adapter is the
        first, which may be running someone else's job; naming an index keeps
        a timing run on a quiet card.

        The device asks for the adapter's full storage-binding and buffer-size
        limits rather than wgpu's defaults (128 MiB / 256 MiB). An array that
        outgrows the default does not raise: the binding is rejected and the
        dispatch dropped, so the readback is zeros -- the silent failure this
        package exists to avoid. Every tool but STAMO at tutorial scale fits in
        the default anyway, so the higher ceiling costs them nothing.
        """
        wgpu = _wgpu()
        if index is None:
            self.adapter = wgpu.gpu.request_adapter_sync(
                power_preference="high-performance")
        else:
            self.adapter = [a for a in wgpu.gpu.enumerate_adapters_sync()
                            if a.info.get("adapter_type") == "DiscreteGPU"][index]
        info = self.adapter.info
        self._metal_wide = (info.get("backend_type") == "Metal"
                            and info.get("device", "").startswith("Apple M"))
        top = self.adapter.limits
        self.dev = self.adapter.request_device_sync(required_limits={
            "max-storage-buffer-binding-size":
                int(top["max-storage-buffer-binding-size"]),
            "max-buffer-size": int(top["max-buffer-size"]),
        })
        self.pipe = {k: self.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": self.dev.create_shader_module(code=v),
                     "entry_point": "main"})
            for k, v in SHADERS.items()}
        self._slot = {}
        self._used = {}
        self.names = {}

    # ---- raw passthrough ----------------------------------------------
    @property
    def queue(self):
        return self.dev.queue

    def create_command_encoder(self):
        return self.dev.create_command_encoder()

    # ---- buffers ------------------------------------------------------
    def buf(self, shape, dtype=np.float32):
        """A zeroed storage buffer.

        ``create_buffer`` is zero-filled by the driver, which WebGPU requires
        of every new buffer (so the ``create_buffer_with_data`` staging write
        this used to do was a second zero-fill through the upload path).
        STAMO's trainer builds 287 of these per optimizer step at tutorial
        width; that write was 193 ms of a 419 ms step (2026-11-29, ``/tmp``
        phase profile).
        """
        wgpu = _wgpu()
        return self.dev.create_buffer(
            size=int(np.prod(shape)) * np.dtype(dtype).itemsize,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
            | wgpu.BufferUsage.COPY_DST)

    def up(self, arr):
        wgpu = _wgpu()
        return self.dev.create_buffer_with_data(
            data=np.ascontiguousarray(arr).tobytes(),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
            | wgpu.BufferUsage.COPY_DST)

    def buf_empty(self, n, dtype=np.float32):
        """A scratch buffer with no host-side fill.

        ``buf`` zeroes through the staging path, which for a resident batch's
        ordering buffers (hundreds of MB at tutorial scale) costs more than the
        work the buffers exist for. Only for buffers a pass writes in full
        before anything reads them.
        """
        wgpu = _wgpu()
        return self.dev.create_buffer(
            size=int(n) * np.dtype(dtype).itemsize,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
            | wgpu.BufferUsage.COPY_DST)

    def uniform(self, vals):
        wgpu = _wgpu()
        # struct P is 32 bytes; a smaller uniform binding is invalid
        a = np.zeros(8, np.uint32)
        v = np.asarray(vals, np.uint32)
        a[:v.size] = v
        return self.dev.create_buffer_with_data(
            data=a.tobytes(),
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

    def register(self, *dicts):
        """Make buffers resolvable by name, for the tools built on top.

        A name may be rebound to a different buffer: that is how a port swaps
        its input (`stascan_net.set_input` allocates a new ``x`` for a new batch
        shape). A name may also carry two buffers at once -- stagate's w3/w4 are
        transposed views of w2/w1, that is the model, not an alias bug.

        Refusing the rebind was tried on 2026-11-13 and the suite caught it in
        one check (``check_stascan``: "buffer name 'x' rebound"): the guard was
        aimed at the VGG stack's ``t{k+1}`` mix-up, which it would not have
        caught anyway -- that was one buffer used by two roles inside a pass,
        and WebGPU already rejects a pass that reads and writes one buffer
        ("storage binding conflict"), which is how it surfaced.
        """
        for d in dicts:
            self.names.update(d)

    def get(self, name, scope=None):
        """Buffers resolve in an optional per-module scope first, then globally.

        Two modules in one process may both have a ``w1`` -- the encoder's and a
        classifier's first layer -- and a single flat name space silently binds
        the wrong one. ``scope`` is that module's own dict.
        """
        if scope is not None and name in scope:
            return scope[name]
        if name not in self.names:
            raise KeyError(name)
        return self.names[name]

    def read(self, name, shape, scope=None):
        b = self.get(name, scope)
        raw = self.dev.queue.read_buffer(b, 0, int(np.prod(shape)) * 4)
        return np.frombuffer(raw, np.float32).reshape(shape).copy()

    @staticmethod
    def grid(ln):
        """(workgroups, grid stride) for an elementwise kernel over ``ln`` items.

        WebGPU caps a dispatch at 65535 workgroups per dimension. A (nodes,
        features) matrix is 10.9M elements at the real shapes, so the kernel
        sweeps it in several passes with the stride in ``p``.
        """
        groups = min(65535, (int(ln) + 63) // 64)
        return groups, groups * 64

    # ---- dispatch -----------------------------------------------------
    def dispatch(self, cp, name, bufs, uni, groups, scope=None):
        # Keyed by the buffer objects, not their names: re-registering a name
        # with a new buffer must not keep binding the old one.
        #
        # Deliberately *not* keyed by the scope: the buffers the scope resolved
        # already tell the two modules apart (a scope that shadows `w1` shadows
        # it with a different object), and an `id(scope)` in the key is a
        # dangling pointer waiting to happen. A caller that builds a throwaway
        # scope per call -- every tools/ probe does -- frees that dict, and
        # CPython hands its address to the next dict; the id then matches a
        # cached entry whose bind group still points at the *previous* call's
        # buffers, and the dispatch quietly writes a buffer nobody reads. That
        # read as 16 of 24 calls returning zeros in a loop over one shape.
        key = (name, tuple(id(self.get(b, scope)) for b in bufs))
        a = np.zeros(8, np.uint32)
        v = np.asarray(uni, np.uint32)
        grd = STRIDE_AT.get(name, 2)
        if (name in STRIDED or name in STRIDE_AT) and (
                v.size <= grd or not int(v[grd])):
            # a zero grid stride is not a validation error: `i = i + 0` never
            # reaches the bound, the queue stops, and the run reads as slow.
            # It hung a VGG stack here once and STACAME's elu twice.
            raise ValueError(f"{name} dispatched with a zero grid stride")
        n_grp = groups[0] if isinstance(groups, tuple) else groups
        if n_grp > 65535:
            # WebGPU's cap is 65,535 workgroups per dimension. Passing an
            # element count here instead of `grid(ln)` survived every test
            # because the checks run at n <= a few hundred; at tutorial scale
            # it is a raw GPUValidationError with no hint of the call site.
            # stavelo's head output (10.4M floats) and stadiffuser's dense
            # attention (n^2) both hit this. `grid()` sweeps in passes.
            raise ValueError(
                f"{name} dispatched with {n_grp} workgroups (cap 65535); "
                f"use dev.grid(ln) and the stride in the uniform")
        a[:v.size] = v
        bg = self._bind(key, name, bufs, uni, a, scope)
        cp.set_pipeline(self.pipe[name])
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(*groups) if isinstance(groups, tuple) else \
            cp.dispatch_workgroups(groups)

    def _bind(self, key, name, bufs, uni, a, scope):
        """A uniform buffer and bind group holding exactly ``a``, for this pass.

        One *is* not enough. ``queue.write_buffer`` is a queue operation, so
        every uniform written while an encoder is open lands before that
        encoder runs: two dispatches that share a bind group but need
        different values would both see the last write. That is not a corner
        case -- STAMapper's two applications write ``gh_gamC`` with acc=0 then
        acc=1 through the same buffers, and the older version of this method
        silently accumulated that gradient across every training step, while
        a single call still looked correct (0 + s1 + s0 is right; the next
        step's is not). So a key holds a *pool* of slots per pass: reuse the
        one whose values already match, take the next otherwise. A pass that
        dispatches a key once -- nearly every call -- uses one slot and does
        what this method always did.

        Slots are never evicted. A model's buffer set is fixed, so the pool
        reaches its size on the first pass and stays there; a script that
        builds a scope per call (the probes under tools/) trades a little
        memory for ids that cannot be handed back out.
        """
        pool = self._slot.get(key)
        if pool is None:
            pool = self._slot[key] = []
        for i, entry in enumerate(pool):
            if np.array_equal(entry[2], a):
                return entry[1]
        j = self._used.get(key, 0)
        if j < len(pool):
            uniform, bg, _, keep = pool[j]
            self.dev.queue.write_buffer(uniform, 0, a.tobytes())
            pool[j] = (uniform, bg, a, keep)
        else:
            # `keep` pins the Python wrappers the key is made of. A bind group
            # holds the underlying buffer, not the wrapper, so without this the
            # wrapper of a scope that has gone out of style is freed and the
            # next one can be allocated at the same address -- which is the
            # same key, and a bind group for a buffer nobody fills any more.
            keep = tuple(self.get(b, scope) for b in bufs)
            uniform = self.uniform(uni)
            entries = [{"binding": 0, "resource": {"buffer": uniform}}]
            entries += [{"binding": i + 1, "resource": {"buffer": b}}
                        for i, b in enumerate(keep)]
            bg = self.dev.create_bind_group(
                layout=self.pipe[name].get_bind_group_layout(0), entries=entries)
            pool.append((uniform, bg, a, keep))
        self._used[key] = j + 1
        return pool[j][1]

    def gemm(self, cp, a, b, c, M, N, K, A, B, acc=0, scope=None):
        """C[M,N] = A@B. A and B are (row-stride, col-stride) for the operand as
        stored, so a transposed operand is the same call.

        Wide Apple Metal products use an 8x8 register block. Otherwise,
        a row-major operand with K % 4 == 0 and N % 4 == 0 takes ``gemm_nn``,
        which loads the same tiles four floats at a time (1.5x on wide N). Every
        other layout stays on the generic kernel -- TN above all, which is every
        ``dW = X^T @ dH``, and which has its own kernel: :meth:`dw_gemm`.
        """
        # Broad products on Apple Metal benefit from more output reuse per
        # thread. Keep the narrow kernels and non-Apple routing unchanged.
        if (self._metal_wide and min(M, N, K) >= 128 and M * N >= 65536
                and N % 4 == 0 and self.get(c, scope).size % 16 == 0):
            if "gemm_metal" not in self.pipe:
                module = self.dev.create_shader_module(code=_metal_gemm())
                self.pipe["gemm_metal"] = self.dev.create_compute_pipeline(
                    layout="auto", compute={"module": module, "entry_point": "main"})
            self.dispatch(cp, "gemm_metal", [a, b, c], U(M, N, K, acc, *A, *B),
                          ((N + 63) // 64, (M + 63) // 64), scope=scope)
            return
        if (A == (K, 1) and B == (N, 1) and K % 4 == 0 and N % 4 == 0
                and self.get(a, scope).size % 16 == 0
                and self.get(b, scope).size % 16 == 0
                and self.get(c, scope).size % 16 == 0):
            self.dispatch(cp, "gemm_nn", [a, b, c], U(M, N, K, acc, A[0], A[1],
                                                   B[0], B[1]),
                          ((N + 63) // 64, (M + 63) // 64), scope=scope)
            return
        self.dispatch(cp, "gemm", [a, b, c],
                      U(M, N, K, acc, A[0], A[1], B[0], B[1]),
                      ((N + 63) // 64, (M + 63) // 64), scope=scope)

    def tn_grad(self, cp, a, b, c, M, N, K, scope=None, *, ordered=False):
        """Accumulate C += A.T @ B for row-major (K,M) and (K,N) inputs.

        Long, narrow gradients use either a tree reduction or the original
        K order. Other shapes use the generic tiled kernel.
        """
        if K >= 2048 and M * N <= 16384:
            if ordered:
                self.dispatch(cp, "tn_ordered", [a, b, c], U(M, N, K),
                              (M * N + 63) // 64, scope=scope)
                return
            self.dispatch(cp, "tn_reduce", [a, b, c], U(M, N, K),
                          ((M + 7) // 8, 1, N), scope=scope)
        else:
            self.gemm(cp, a, b, c, M, N, K, A=(1, M), B=(N, 1), acc=1,
                      scope=scope)

    # The chunk length ``dw_gemm`` splits the contraction into. Measured, at
    # M=N=512 / K=32,340 against the generic kernel in the same rounds: chunk
    # 4042 (S=8) 5.5x, 2032 (S=16) 6.2x, 1024 (S=32) 6.7x, 512 (S=64) 6.6x.
    # Past ~1000 contraction rows another chunk buys nothing and costs a slab.
    DW_SPAN = 768

    def dw_gemm(self, cp, a, b, c, M, N, K, acc=0, split=None, scope=None):
        """C[M,N] += A^T @ B, the ``dW = X^T @ dH`` orientation, split over K.

        The operands are the ones ``gemm`` is given for a transposed-A product:
        ``a`` is (K, M) row-major, ``b`` is (K, N) row-major, so a tile of
        either is a row block of the source and can be loaded four floats at a
        time. That vec4 load is why ``M`` and ``N`` have to be multiples of 4,
        and why a shape that is not falls back to the generic kernel rather
        than being refused: the toy shapes the checks run at (n_feat=18) are
        legitimate calls and only this kernel's loads care.

        ``split`` defaults to :meth:`dw_split`. One chunk is the generic
        kernel's arithmetic exactly -- same tile, same accumulator order, so
        the same bits -- which is why small K needs no special case: the
        heuristic returns 1 and the call is free. More chunks only change the
        order the products are added in, and land nearer float64 than one long
        sum does.
        """
        # The operand layouts are not optional: the vec4 load's row stride is
        # M/4 by construction, so a buffer that does not hold (K, M) row-major
        # would be read as a different matrix and compute quietly.
        if (self.get(a, scope).size < 4 * K * M
                or self.get(b, scope).size < 4 * K * N):
            raise ValueError(
                f"dw_gemm reads its operands as (K, M) = ({K}, {M}) and "
                f"(K, N) = ({K}, {N}) row-major; a is "
                f"{self.get(a, scope).size // 4} floats, b is "
                f"{self.get(b, scope).size // 4}")
        if M % 4 or N % 4:
            self.gemm(cp, a, b, c, M, N, K, A=(1, M), B=(N, 1), acc=acc,
                      scope=scope)
            return
        S = self.dw_split(M, N, K) if split is None else int(split)
        if S <= 1:
            self.dispatch(cp, "dw_gemm", [a, b, c],
                          U(M, N, K, 0, self.dw_span(K, 1), acc),
                          ((N + 63) // 64, (M + 63) // 64, 1), scope=scope)
            return
        part = self.scratch(S * M * N)
        self.dispatch(cp, "dw_gemm", [a, b, part],
                      U(M, N, K, 0, self.dw_span(K, S), 0),
                      ((N + 63) // 64, (M + 63) // 64, S), scope=scope)
        groups, stride = self.grid(M * N)
        self.dispatch(cp, "dw_reduce", [part, c], U(M * N, S, acc, stride),
                      groups, scope=scope)

    def dw_split(self, M, N, K):
        """How many chunks to cut the contraction into.

        Two bounds. A chunk has to be a whole number of 16-row blocks, so no
        point splitting past ``K / 16``; and past :attr:`DW_SPAN` rows per
        chunk the extra parallelism is worth nothing (measured). The output
        tile count is deliberately *not* in here: the split exists because a
        dW output is a handful of tiles, and the point of it is that the same
        rule covers a 24-tile and a 64-tile output.
        """
        return max(1, min((K + 15) // 16, (K + self.DW_SPAN - 1) // self.DW_SPAN))

    def dw_span(self, K, S):
        """Chunk length for K rows cut S ways, rounded up to whole 16-blocks.

        Rounded up, so ``S * span >= K``: a short last chunk, never a dropped
        row. Rounding down would be a wrong answer rather than a slow one.
        """
        per = (K + S - 1) // S
        return ((per + 15) // 16) * 16

    def conv(self, cp, x, w, y, shape, stride=1, pad=0, scope=None):
        """Y = conv2d(X, W), channels last end to end.

        ``shape`` is (N, Hin, Win, Cin, Cout, KH, KW). X is that NHWC tensor,
        Y comes back as (M, Cout) row-major with M = N*outH*outW -- i.e.
        (N, outH, outW, Cout) flattened, so it can be the next conv's X
        unchanged -- and W is (Cout, Cin, KH, KW) flattened *and transposed* to
        (K, Cout) row-major, the (K, N) operand ``gemm_nn`` already takes, so a
        frozen backbone transposes once at load rather than per call.

        K = Cin*KH*KW does not decide the kernel -- it was measured and does
        not. The tiled path pays its nk barrier rounds before it multiplies,
        so the rule that looked obvious (small K -> the untiled one) is wrong
        at every size VGG16 reaches:

            layer            K     tiled     untiled
            3->64   224x224   27   0.025ms    0.354ms
            64->64  224x224  576   0.282ms   10.055ms
            128->128 112x112 1152  0.340ms   39.413ms
            512->512 14x14   4608  0.756ms  633.410ms

        One output position per thread, looping all K for every channel, does
        M*Cout*K work with no reuse at all; the tile's register block (8x8 for
        the widest outputs, 4x4 in the 64-wide fallback) is what makes the
        arithmetic cheap. The untiled kernel is therefore only the fallback for
        what the tiled one cannot express: its C stores are vec4 rows, so it
        needs Cout % 4 == 0 and a 16-byte-aligned Y.
        """
        n, hin, win, cin, cout, kh, kw = shape
        k = cin * kh * kw
        oh = (hin + 2 * pad - kh) // stride + 1
        ow = (win + 2 * pad - kw) // stride + 1
        m, cnt = n * oh * ow, oh * ow
        uni = U(m, cout, k, 0, hin | win << 16, ow | cin << 16,
                stride | kh << 8 | pad << 16 | kw << 24, cnt)
        if (cout % 4 == 0 and self.get(w, scope).size % 16 == 0
                and self.get(y, scope).size % 16 == 0):
            # The widest register block the output width pays for. Below 64
            # channels the 128-wide tile would compute half a tile for nothing,
            # so those layers keep the 64-wide one.
            if cout % 128 == 0:
                self.dispatch(cp, "conv2d_r8c8", [x, w, y], uni,
                              ((cout + 127) // 128, (m + 127) // 128),
                              scope=scope)
            elif cout % 64 == 0:
                self.dispatch(cp, "conv2d_r8c4", [x, w, y], uni,
                              ((cout + 63) // 64, (m + 127) // 128),
                              scope=scope)
            else:
                self.dispatch(cp, "conv2d", [x, w, y], uni,
                              ((cout + 63) // 64, (m + 63) // 64),
                              scope=scope)
            return
        # One thread per position, no grid stride: covers at most 65535
        # workgroups, and is 10x-800x the tiled path besides.
        self.dispatch(cp, "conv_direct", [x, w, y], uni,
                      (m + 63) // 64, scope=scope)

    def maxpool(self, cp, x, y, shape, scope=None):
        """Y = max pool 2x2 stride 2 over (N, H, W, C) channels last."""
        n, h, w, c = shape
        if h % 2 or w % 2:
            raise ValueError(f"maxpool needs even sides, got {h}x{w}")
        oh, ow = h // 2, w // 2
        total = n * oh * ow * c
        groups, gstride = self.grid(total)
        self.dispatch(cp, "maxpool", [x, y],
                      U(total, w, c, gstride, ow, oh), groups, scope=scope)

    def maxpool_bwd(self, cp, x, dy, dx, shape, scope=None):
        """dX of the 2x2 max pool: each dY entry lands on its window's argmax.

        ``x`` is the forward input, not the forward output: the argmax is read
        off the same four values the forward's max compared. The window's other
        three positions are written as zero, so a reused dx needs no clear.
        Ties go to the first maximum in (top-left, top-right, bottom-left,
        bottom-right) order -- see MAXPOOL_BACK for why that is the only
        convention the forward's symmetric max leaves open.
        """
        n, h, w, c = shape
        if h % 2 or w % 2:
            raise ValueError(f"maxpool needs even sides, got {h}x{w}")
        oh, ow = h // 2, w // 2
        total = n * oh * ow * c
        groups, gstride = self.grid(total)
        self.dispatch(cp, "maxpool_back", [x, dy, dx],
                      U(total, w, c, gstride, ow, oh), groups, scope=scope)

    def conv_bwd(self, cp, x, w, dy, dx, dw, shape, stride=1, pad=0, scope=None):
        """dX and dW for the convolution ``conv`` computed, from dY.

        ``shape`` is the forward's (N, Hin, Win, Cin, Cout, KH, KW). ``x`` is
        the forward input, ``dy`` the forward output gradient in the (M, Cout)
        layout, ``dx`` the NHWC dX (None skips it), ``dw`` (K, Cout) -- the layout the
        forward's ``w`` is already in, so an optimiser reads it untransposed.

        dX is one tile gathering over input positions (why not matmul + col2im:
        the dX comment above), dW is one tile over (channel x tap, channel) with
        the reduction over positions split across the grid's z (why not
        ``gemm``: the dW comment above). Both dispatch from the same call and
        neither needs a host sync between them.

        dW keeps the forward tiled path's precondition, Cout % 4 == 0 with
        16-byte-aligned buffers; dX has no width precondition at all.
        """
        n, hin, win, cin, cout, kh, kw = shape
        k = cin * kh * kw
        oh = (hin + 2 * pad - kh) // stride + 1
        ow = (win + 2 * pad - kw) // stride + 1
        if (cout % 4 or self.get(dy, scope).size % 16
                or self.get(dw, scope).size % 16):
            # Raised before anything is encoded: a half-written backward would
            # be a wrong gradient, not a missing one.
            raise ValueError(f"conv backward needs Cout % 4 == 0 and aligned "
                             f"dy/dw, got Cout={cout}")
        m = n * oh * ow

        # A fixed input (e.g. RGB pixels) has no preceding trainable layer.
        # Its weights still need the full dW reduction below.
        if dx is not None:
            kred = kh * kw * cout
            # Same widening as the forward (see ``_conv2d_block``): the block is
            # (rows x cols) and the widest one the channel count pays for wins.
            if cin % 128 == 0:
                dxk, dxw, dxm = "conv2d_dx_r8c8", 128, 128
            elif cin % 64 == 0:
                dxk, dxw, dxm = "conv2d_dx_r8c4", 64, 128
            else:
                dxk, dxw, dxm = "conv2d_dx", 64, 64
            self.dispatch(cp, dxk, [dy, w, dx],
                          U(n * hin * win, cin, kred, oh | ow << 16,
                            hin | win << 16, cout,
                            stride | kh << 8 | pad << 16 | kw << 24, 0),
                          ((cin + dxw - 1) // dxw, (n * hin * win + dxm - 1) // dxm),
                          scope=scope)

        # Split the reduction so the card is busy: see the dW comment. 512 chunks is
        # ~3 workgroups per SM (170-SM card), which is where the partials cost
        # less than the idle SMs they replace; the 64-row floor keeps each
        # chunk from being all prologue. ``tiles`` is the chosen kernel's own
        # workgroup count, ceil(cout/BN) * ceil(k/BM), so the split divides the
        # reduction of the tile that actually runs -- a 64x64 count here would
        # under-split the 128-wide tiles fourfold. With split = ceil(512/tiles)
        # and k*cout <= BM*BN*tiles, the partial is bounded by
        # BM*BN*(512+tiles) floats: up to ~38 MB over VGG16's layers (the
        # 512->512 layer takes 37.7 MB), 8.4 MB at the 64x64 fallback.
        if cout % 128 == 0:
            dwk, dww, dwm = "conv2d_dw_r8c8", 128, 128
        elif cout % 64 == 0:
            dwk, dww, dwm = "conv2d_dw_r8c4", 64, 128
        else:
            dwk, dww, dwm = "conv2d_dw", 64, 64
        tiles = ((cout + dww - 1) // dww) * ((k + dwm - 1) // dwm)
        split = min(-(-512 // tiles), max(1, m // 64))
        length = -(-m // split)
        split = -(-m // length)
        part = dw if split == 1 else self.scratch(split * k * cout)
        self.dispatch(cp, dwk, [x, dy, part],
                      U(k, cout, length, 0, hin | win << 16, ow | cin << 16,
                        stride | kh << 8 | pad << 16 | kw << 24, m),
                      ((cout + dww - 1) // dww, (k + dwm - 1) // dwm, split),
                      scope=scope)
        if split > 1:
            groups, gstride = self.grid(k * cout)
            self.dispatch(cp, "sumstack", [part, dw], U(k * cout, split, gstride),
                          groups, scope=scope)

    def colsum(self, cp, src, dst, rows, cols, scope=None):
        """``dst[c] = sum_r src[r, c]`` over a (rows, cols) matrix, in place of dst.

        Uses COLSUM_V, which reads along the row and so is bandwidth bound
        rather than latency bound (COLSUM's comment), whenever cols is a
        multiple of 4; otherwise falls back to COLSUM. The rows are cut into
        blocks so a wide-enough grid exists at any Cout, and the block partials
        are added by SUMSTACK when there is more than one.

        The summation order is not COLSUM's. Both are float32 reductions of the
        same elements, and the check compares against float64.
        """
        rows, cols = int(rows), int(cols)
        if cols % 4 or rows < 16:
            self.dispatch(cp, "colsum", [src, dst], U(rows, cols), cols,
                          scope=scope)
            return
        block = 1024
        nb = -(-rows // block)
        nv = cols // 4
        part = dst if nb == 1 else self.scratch(nb * cols)
        self.dispatch(cp, "colsum_v", [src, part], U(rows, cols, block, nv),
                      (-(-nv // 16), nb), scope=scope)
        if nb > 1:
            groups, gstride = self.grid(cols)
            self.dispatch(cp, "sumstack", [part, dst],
                          U(cols, nb, gstride), groups, scope=scope)

    def scratch(self, n):
        """A device buffer keyed by size and reused; returns its registered name.

        A conv backward needs one split-k partial and nothing else, and the
        resident-buffer rule at the top of this file applies to it too: creating
        it per step would cost the allocation and, worse, miss the cached bind
        group, which is keyed by buffer object. Registering it under a derived
        name keeps dispatch's name-based lookups unchanged.
        """
        name = f"_scratch_{int(n)}"
        if name not in self.names:
            self.names[name] = self.buf((int(n),))
        return name

    def forget(self, buffers):
        """Drop the cached bind groups that pin ``buffers``.

        The slot pool (``_bind``) keeps a strong reference to the buffers its
        bind group was built from -- deliberately, see the address-reuse note
        there -- so a caller that builds a fresh buffer set per step pins every
        set it ever made. The pool's docstring assumes "a model's buffer set is
        fixed"; STAMO's trainer rebuilds its ``Step``, and with it both
        modalities' dense ``(M, F)`` representations, on every optimizer step,
        so at the tutorial's widths a few steps exhaust the device. Call it
        once those buffers are finished with; a caller that reuses its buffers
        never needs it.
        """
        ids = {id(b) for b in buffers}
        for k in [k for k, pool in self._slot.items()
                  if any(id(b) in ids for _, _, _, keep in pool for b in keep)]:
            del self._slot[k]
            # The cursor indexes into the pool that just went away. Left
            # behind, it starts the rebuilt pool at slot 3 of an empty list,
            # so every dispatch of that key in the rest of the pass allocates
            # a fresh pair instead of reusing the one the pool exists for.
            self._used.pop(k, None)

    def pass_(self, enc):
        # A new pass starts the uniform pools over; see ``_bind``.
        self._used = {}
        return enc.begin_compute_pass()

    def submit(self, enc):
        self.dev.queue.submit([enc.finish()])
        self._used = {}

    def sync(self, name=None):
        b = self.get(name) if name else self._first()
        self.dev.queue.read_buffer(b, 0, 4)

    def _first(self):
        first = next(iter(self.names.values()), None)
        if first is None:
            raise RuntimeError(
                "sync() with no name has no buffer to wait on: the device "
                "holds no registered buffer; pass the name to wait on")
        return first


class Graph:
    """A directed edge list in the two orders the passes need.

    ``dst``-sorted, so a workgroup per destination walks its incoming edges
    contiguously; ``src``-sorted for the backward, where the message pass runs
    the other way. ``idx`` maps a source-ordered edge to its position in the
    destination-ordered arrays, which is where the per-edge values live.
    """

    def __init__(self, dev, src, dst, n):
        src = np.asarray(src, np.uint32)
        dst = np.asarray(dst, np.uint32)
        self.n, self.e = n, int(src.size)
        pd = np.argsort(dst, kind="stable")
        ps = np.argsort(src, kind="stable")
        self.src_d, self.dst_d = src[pd], dst[pd]
        self.dst_s = dst[ps]
        rng = np.arange(n)
        sd = np.searchsorted(self.dst_d, rng, "left").astype(np.uint32)
        ed = np.searchsorted(self.dst_d, rng, "right").astype(np.uint32)
        ss = np.searchsorted(src[ps], rng, "left").astype(np.uint32)
        es = np.searchsorted(src[ps], rng, "right").astype(np.uint32)
        self.rng = {"sd": sd, "ed": ed, "ss": ss, "es": es}
        self.b = {
            "src": dev.up(self.src_d), "dst": dev.up(self.dst_d),
            "dst_s": dev.up(self.dst_s),
            "idx": dev.up(np.argsort(pd)[ps].astype(np.uint32)),
            "sd": dev.up(sd), "ed": dev.up(ed),
            "ss": dev.up(ss), "es": dev.up(es),
        }
        # pad to the same names so a tool can bind them without branching
        self.b = {k: v for k, v in self.b.items()}
        dev.register(self.b)

    def edges_per_node(self):
        return (self.rng["ed"] - self.rng["sd"]).max()
