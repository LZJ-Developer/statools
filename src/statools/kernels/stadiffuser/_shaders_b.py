"""The training forward and the attention / group-norm backward WGSL."""

from statools.kernels.stadiffuser._notes import HDR1

# ------------------------------------------------------------ training
# O = O + S elementwise is core's vadd; these are the pieces a training step
# needs that neither the sampler nor core has.

# x_t = sqrt(abar[t_b]) x_0 + sqrt(1-abar[t_b]) eps, per *row* t -- the trainer
# draws one timestep per spot (pipeline.py:471), unlike the sampler's one t.
QSAMPLE = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L
@group(0) @binding(1) var<storage, read> X0: array<f32>;
@group(0) @binding(2) var<storage, read> E: array<f32>;
@group(0) @binding(3) var<storage, read> CA: array<f32>;
@group(0) @binding(4) var<storage, read> CB: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  O[g.x] = CA[g.x / p.b] * X0[g.x] + CB[g.x / p.b] * E[g.x];
}
"""

# GaussianFourierProjection for a per-row timestep: (n,8) reduced angles ->
# (n,16) [cos | sin], the same cos/sin the sampler's FOUR kernel evaluates.
FOURROWS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n*8
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let b = g.x / 8u;
  let k = g.x % 8u;
  O[b * 16u + k] = cos(A[g.x]);
  O[b * 16u + 8u + k] = sin(A[g.x]);
}
"""

# emb[b,l,:] = spatial[b,l] + fourier[b,:] -- the sampler's EMB with a per-row
# fourier row instead of one shared 16-vector.
EMBROWS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = grid stride
@group(0) @binding(1) var<storage, read> S: array<f32>;    // (n, L)
@group(0) @binding(2) var<storage, read> F: array<f32>;    // (n, 16)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let b = x / (p.b * 16u);
    let l = (x / 16u) % p.b;
    O[x] = S[b * p.b + l] + F[b * 16u + (x % 16u)];
    x = x + p.c;
  }
}
"""

# dW of the 5-tap Conv1d: dW[co,ci,j] = sum_{b,l} dY[b,l,co] X[b,l+j-2,ci].
# Split the existing four interleaved spot sums across four lanes per
# weight. All lanes reach the barrier, including the last partial tile.
# Keep the original (0 + 2) + (1 + 3) reduction order.
CONVDW = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = Cin, d = Cout
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
var<workgroup> parts: array<f32, 256>;
@compute @workgroup_size(64, 4)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var acc = 0.0;
  if (g.x < p.d * p.c * 5u) {
    let j = g.x % 5u;
    let ci = (g.x / 5u) % p.c;
    let co = g.x / (5u * p.c);
    for (var b: u32 = g.y; b < p.a; b = b + 4u) {
      for (var l: u32 = 0u; l < p.b; l = l + 1u) {
        let m = i32(l) + i32(j) - 2;
        if (m >= 0 && m < i32(p.b)) {
          acc = acc + DY[(b * p.b + l) * p.d + co] * X[(b * p.b + u32(m)) * p.c + ci];
        }
      }
    }
  }
  let i = g.x % 64u;
  parts[i + 64u * g.y] = acc;
  workgroupBarrier();
  if (g.y == 0u && g.x < p.d * p.c * 5u) {
    O[g.x] = (parts[i] + parts[i + 128u]) + (parts[i + 64u] + parts[i + 192u]) + 0.0;
  }
}
"""

# dB[co] = sum over every row of dY.
CONVDB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = Cout, b = rows
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.b; r = r + 1u) {
    acc = acc + DY[r * p.a + g.x];
  }
  O[g.x] = acc;
}
"""

# dX[b,l,ci] = sum_{co,j} dY[b,l-j+2,co] W[co,ci,j]: the same 5 taps run
# backwards, with the position index shifted the other way.
CONVDX = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = Cin, d = Cout, e = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  // a-d are shape, so the stride rides in e. At tutorial scale `total` is
  // 109,792 groups' worth -- twice what one dispatch may hold.
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let ci = rem % p.c;
    var sums = vec4<f32>(0.0);
    for (var co: u32 = 0u; co < p.d; co = co + 1u) {
      for (var j: u32 = 0u; j < 5u; j = j + 1u) {
        let m = i32(l) - i32(j) + 2;
        if (m >= 0 && m < i32(p.b)) {
          sums[co % 4u] = sums[co % 4u] + DY[(row * p.b + u32(m)) * p.d + co] * W[(co * p.c + ci) * 5u + j];
        }
      }
    }
    O[x] = (sums.x + sums.z) + (sums.y + sums.w) + 0.0;
    x = x + p.e;
  }
}
"""

# GroupNorm(1, C) backward: one workgroup per spot. Three reductions over the
# spot's L*C elements (mean, variance, and the two sums the Jacobian needs) and
# the mean/inv_std left in STAT for the dgamma/dbeta kernel.
GNBDX = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> S: array<f32>;      // (n, 2)
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let m = p.b * p.c;
  let base = wg.x * m;
  var acc: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) { acc = acc + X[base + i]; }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let mean = t[0] / f32(m);
  workgroupBarrier(); // all lanes must read the mean before reusing t
  var sq: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let d = X[base + i] - mean;
    sq = sq + d * d;
  }
  t[li.x] = sq;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let inv = 1.0 / sqrt(t[0] / f32(m) + 1e-5);
  workgroupBarrier(); // t is reused for gradient reductions
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let xh = (X[base + i] - mean) * inv;
    let d = DY[base + i] * G[i % p.c];
    s1 = s1 + d;
    s2 = s2 + d * xh;
  }
  t[li.x] = s1;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let S1 = t[0];
  workgroupBarrier();
  t[li.x] = s2;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let S2 = t[0];
  if (li.x == 0u) {
    S[2u * wg.x] = mean;
    S[2u * wg.x + 1u] = inv;
  }
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let c = i % p.c;
    let xh = (X[base + i] - mean) * inv;
    O[base + i] = inv * (G[c] * DY[base + i] - (S1 + xh * S2) / f32(m));
  }
}
"""

# Per-spot partials of dgamma/dbeta, one thread per (spot, channel); the sum
# over n is core's colsum. Splitting the two axes this way keeps every write
# private and needs no cross-thread reduction.
GNBP = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;    // (n, 2)
@group(0) @binding(4) var<storage, read_write> P1: array<f32>;
@group(0) @binding(5) var<storage, read_write> P2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a * p.c) { return; }
  let b = g.x / p.c;
  let ch = g.x % p.c;
  let mean = S[2u * b];
  let inv = S[2u * b + 1u];
  var a1: f32 = 0.0;
  var a2: f32 = 0.0;
  for (var l: u32 = 0u; l < p.b; l = l + 1u) {
    let e = (b * p.b + l) * p.c + ch;
    a1 = a1 + DY[e] * (X[e] - mean) * inv;
    a2 = a2 + DY[e];
  }
  P1[g.x] = a1;
  P2[g.x] = a2;
}
"""

# GELU backward: 0.5(1+erf(x/sqrt2)) + x exp(-x^2/2)/sqrt(2 pi), the exact erf
# form the forward evaluates, through the same erf1 fit.
GELUB = HDR1 + r"""
fn erf1(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.5 * ax);
  var s: f32 = 0.17087277;
  s = -0.82215223 + t * s;
  s = 1.48851587 + t * s;
  s = -1.13520398 + t * s;
  s = 0.27886807 + t * s;
  s = -0.18628806 + t * s;
  s = 0.09678418 + t * s;
  s = 0.37409196 + t * s;
  s = 1.00002368 + t * s;
  s = -1.26551223 + t * s;
  let ec = t * exp(-ax * ax + s);
  return select(-1.0, 1.0, x >= 0.0) * (1.0 - ec);
}
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;     // pre-activation
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    let cdf = 0.5 * (1.0 + erf1(x * 0.7071067811865476));
    O[i] = DY[i] * (cdf + x * exp(-0.5 * x * x) * 0.3989422804014327);
    i = i + p.b;
  }
}
"""

# SelfAttention1d backward for one (spot, head): scores from the saved q/k,
# softmax, dp = dy v^T, ds = p (dp - sum_k dp p), then dq = s^2 ds k,
# dk = s^2 ds^T q, dv = p^T dy. Workgroup of 64; L*L <= 1024 assumed, which
# the constructor asserts.
ATTNB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = L, b = C, c = D, d = heads, e = ff(scale^2)
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> DY: array<f32>;
@group(0) @binding(5) var<storage, read_write> DQ: array<f32>;
@group(0) @binding(6) var<storage, read_write> DK: array<f32>;
@group(0) @binding(7) var<storage, read_write> DV: array<f32>;
var<workgroup> pp: array<f32, 1024>;
var<workgroup> ds: array<f32, 1024>;
var<workgroup> sm: array<f32, 32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let L = p.a;
  let b = wg.x / p.d;
  let hh = wg.x % p.d;
  let co = hh * p.c;
  let sc = ff(p.e);
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    let i = idx / L;
    let kk = idx % L;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.c; t = t + 1u) {
      acc = acc + Q[(b * L + i) * p.b + co + t] * K[(b * L + kk) * p.b + co + t];
    }
    pp[idx] = acc * sc;
  }
  workgroupBarrier();
  if (li.x < L) {
    var mx: f32 = -1e30;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      mx = max(mx, pp[li.x * L + kk]);
    }
    var s: f32 = 0.0;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      let e = exp(pp[li.x * L + kk] - mx);
      pp[li.x * L + kk] = e;
      s = s + e;
    }
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      pp[li.x * L + kk] = pp[li.x * L + kk] / s;
    }
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    let i = idx / L;
    let kk = idx % L;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.c; t = t + 1u) {
      acc = acc + DY[(b * L + i) * p.b + co + t] * V[(b * L + kk) * p.b + co + t];
    }
    ds[idx] = acc;
  }
  workgroupBarrier();
  if (li.x < L) {
    var s: f32 = 0.0;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      s = s + ds[li.x * L + kk] * pp[li.x * L + kk];
    }
    sm[li.x] = s;
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    ds[idx] = pp[idx] * (ds[idx] - sm[idx / L]);
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * p.c; idx = idx + 64u) {
    let i = idx / p.c;
    let t = idx % p.c;
    var gq: f32 = 0.0;
    var gk: f32 = 0.0;
    var gv: f32 = 0.0;
    for (var j: u32 = 0u; j < L; j = j + 1u) {
      gq = gq + ds[i * L + j] * K[(b * L + j) * p.b + co + t];
      gk = gk + ds[j * L + i] * Q[(b * L + j) * p.b + co + t];
      gv = gv + pp[j * L + i] * DY[(b * L + j) * p.b + co + t];
    }
    DQ[(b * L + i) * p.b + co + t] = gq * sc;
    DK[(b * L + i) * p.b + co + t] = gk * sc;
    DV[(b * L + i) * p.b + co + t] = gv;
  }
}
"""
