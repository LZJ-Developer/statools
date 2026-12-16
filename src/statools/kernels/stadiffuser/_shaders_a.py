"""The sampler's WGSL: U-Net forward, DDPM step and residual add."""

from statools.kernels.stadiffuser._notes import HDR1

# One 5-tap Conv1d with its bias, (n, L, Cin) -> (n, L, Cout).
# p = total, L, Cin, Cout, grid stride. W is torch's own (Cout, Cin, 5).
CONV1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let row = i / p.d;                  // b*L + l
    let co = i % p.d;
    let l = row % p.b;
    let base = (row - l) * p.c;         // b*L*Cin
    var sums = vec4<f32>(0.0);
    for (var ci: u32 = 0u; ci < p.c; ci = ci + 1u) {
      let wb = (co * p.c + ci) * 5u;
      let xb = base + ci;
      for (var j: u32 = 0u; j < 5u; j = j + 1u) {
        let q = i32(l + j) - 2;
        if (q >= 0 && q < i32(p.b)) {
          sums[ci % 4u] = sums[ci % 4u] + X[xb + u32(q) * p.c] * W[wb + j];
        }
      }
    }
    O[i] = (sums.x + sums.z) + (sums.y + sums.w) + B[co];
    i = i + p.e;
  }
}
"""

# GELU: erf via the Numerical Recipes erfc fit (|rel err| < 1.2e-7).
GELU = HDR1 + r"""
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
@group(0) @binding(0) var<uniform> p: P;     // a = total, c = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    O[i] = 0.5 * x * (1.0 + erf1(x * 0.7071067811865476));
    i = i + p.c;
  }
}
"""

# GroupNorm(1, C) on a channels-last plane: one workgroup per spot, mean and
# biased variance over all L*C elements, then per-channel gamma/beta. Two passes
# rather than E[x^2]-mu^2 (core's Welford note is the same reason); eps 1e-5 is
# nn.GroupNorm's default; affine=True, so gamma/beta are real parameters.
GN1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;     // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let n = p.b * p.c;
  let base = wg.x * n;
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= n) { break; }
    acc = acc + X[base + i];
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
  let mean = t[0] / f32(n);
  workgroupBarrier(); // all lanes must read the mean before reusing t
  var sq: f32 = 0.0;
  i = li.x;
  loop {
    if (i >= n) { break; }
    let d = X[base + i] - mean;
    sq = sq + d * d;
    i = i + 64u;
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
  let inv = 1.0 / sqrt(t[0] / f32(n) + 1e-5);
  i = li.x;
  loop {
    if (i >= n) { break; }
    let c = i % p.c;
    O[base + i] = (X[base + i] - mean) * inv * G[c] + Bt[c];
    i = i + 64u;
  }
}
"""

# Channel concatenation of two planes: (n, L, Ca) || (n, L, Cb).
CAT2 = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = unused, c = Ca, d = Cb, e = stride
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let co = p.c + p.d;
    let row = i / co;
    let oc = i % co;
    if (oc < p.c) {
      O[i] = A[row * p.c + oc];
    } else {
      O[i] = B[row * p.d + (oc - p.c)];
    }
    i = i + p.e;
  }
}
"""

# SpatialEncoding: channels 0:16 of the (1000, L) table at the x code, 16:32 at
# the y code (modules.py:11-42). p = total, L, stride.
SPAT = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> IDX: array<u32>;   // (n, 2)
@group(0) @binding(2) var<storage, read> PE: array<f32>;    // (1000, L)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let b = i / p.b;
    let c = i % p.b;
    let which = select(1u, 0u, c < 16u);
    O[i] = PE[IDX[b * 2u + which] * p.b + c];
    i = i + p.c;
  }
}
"""

# ``modules.SpatialEncoding3D(concat=False)``: the three axes share the
# output width 10/10/12 (channels//3, channels//3, the rest), and each axis
# reads the table's *first* columns -- ``self.pos_enc[:, idx, :dim]`` -- so the
# source column is the output channel minus that axis's offset. At LAT=32 that
# split is 10/10/12; the host refuses 3-D coordinates at another width.
SPAT3 = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> IDX: array<u32>;   // (n, 3)
@group(0) @binding(2) var<storage, read> PE: array<f32>;    // (1000, L)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let b = i / p.b;
    let c = i % p.b;
    var src: u32;
    var col: u32;
    if (c < 10u) {
      src = IDX[b * 3u];
      col = c;
    } else if (c < 20u) {
      src = IDX[b * 3u + 1u];
      col = c - 10u;
    } else {
      src = IDX[b * 3u + 2u];
      col = c - 20u;
    }
    O[i] = PE[src * p.b + col];
    i = i + p.c;
  }
}
"""

# GaussianFourierProjection's cos/sin of the 8 already-reduced angles;
# flip_sin_to_cos=True, so the cosine half comes first.
FOUR = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = 16
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  if (g.x < 8u) { O[g.x] = cos(A[g.x]); } else { O[g.x] = sin(A[g.x - 8u]); }
}
"""

# emb[b, i, l] = spatial[b, l] + fourier[i]  (the (B,1,L)+(B,16,L) broadcast of
# models.py:274-277), written as an (n, L, 16) plane so it can be concatenated.
EMB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = unused, c = stride
@group(0) @binding(1) var<storage, read> S: array<f32>;    // (n, L)
@group(0) @binding(2) var<storage, read> F: array<f32>;    // (16,)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = S[i / 16u] + F[i % 16u];
    i = i + p.c;
  }
}
"""

# Downsample1d(kernel="cubic"): reflect pad 3 then a depthwise stride-2 conv1d
# with the 8-tap cubic kernel. Zero padding here changes boundary values only,
# which a whole-tensor bar hides, hence the explicit reflect.
DOWN1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = L, c = C, d = stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;    // (8,)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let lo = p.b / 2u;
    let row = i / (lo * p.c);
    let rem = i % (lo * p.c);
    let o = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
      var q = i32(o * 2u + j) - 3;
      if (q < 0) { q = -q; }
      if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
      acc = acc + K[j] * X[(row * p.b + u32(q)) * p.c + c];
    }
    O[i] = acc;
    i = i + p.d;
  }
}
"""

# Upsample1d(kernel="cubic"): reflect pad 2 then a depthwise conv_transpose1d,
# stride 2, padding 7, kernel = 2 * cubic. o = i*2 - 7 + j, so each output
# position lands on four taps and the read index is always inside the padded
# input (0 <= i <= L+3), which is why this needs no bounds branch.
UP1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = L, c = C, d = stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;    // (8,) already *2
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let lout = p.b * 2u;
    let row = i / (lout * p.c);
    let rem = i % (lout * p.c);
    let o = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
      let num = i32(o) + 7 - i32(j);
      if (num % 2 == 0) {
        var q = num / 2 - 2;
        if (q < 0) { q = -q; }
        if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
        acc = acc + K[j] * X[(row * p.b + u32(q)) * p.c + c];
      }
    }
    O[i] = acc;
    i = i + p.d;
  }
}
"""

# SelfAttention1d: GroupNorm, q/k/v, softmax over the key axis, proj, pre-norm
# residual. One workgroup per (spot, head). torch scales q and k each by
# 1/sqrt(sqrt(D)), so a score carries 1/sqrt(D): applied once, here.
# p = L, C, D, heads, ff(scale).
ATT1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> s: array<f32, 64>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let q = wg.x % p.a;
  let hb = wg.x / p.a;                  // b*heads + h
  let b = hb / p.d;
  let h = hb % p.d;
  let co = h * p.c;
  if (li.x < p.a) {
    var acc: f32 = 0.0;
    for (var d: u32 = 0u; d < p.c; d = d + 1u) {
      acc = acc + Q[(b * p.a + q) * p.b + co + d] * K[(b * p.a + li.x) * p.b + co + d];
    }
    s[li.x] = acc * ff(p.e) * ff(p.e);
  }
  t[li.x] = select(-1e30, s[li.x], li.x < p.a);
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = max(t[li.x], t[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  let mx = t[0];
  workgroupBarrier();
  if (li.x < p.a) { s[li.x] = exp(s[li.x] - mx); }
  t[li.x] = select(0.0, s[li.x], li.x < p.a);
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let den = t[0];
  if (li.x < p.a) { s[li.x] = s[li.x] / den; }
  workgroupBarrier();
  for (var d: u32 = li.x; d < p.c; d = d + 64u) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < p.a; k = k + 1u) {
      acc = acc + s[k] * V[(b * p.a + k) * p.b + co + d];
    }
    O[(b * p.a + q) * p.b + co + d] = acc;
  }
}
"""

# One DDPMScheduler.step (clip_sample=True, variance_type="fixed_small",
# prediction_type="epsilon", thresholding=False). The three outputs are the
# predicted x_0 before and after the [-1,1] clip, and x_{t-1}: a port that drops
# the clip diverges from step 1 and would look like nothing in review.
# p = total, stride, has-noise, sqrt(1-a_t), 1/sqrt(a_t), c0, c1, sqrt(var).
DDPM = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> E: array<f32>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read_write> PX0: array<f32>;
@group(0) @binding(5) var<storage, read_write> PXC: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    let px0 = (x - ff(p.d) * E[i]) * ff(p.e);
    let c = clamp(px0, -1.0, 1.0);
    var v = ff(p.f) * c + ff(p.g) * x;
    if (p.c == 1u) { v = v + ff(p.h) * Z[i]; }
    PX0[i] = px0;
    PXC[i] = c;
    OUT[i] = v;
    i = i + p.b;
  }
}
"""

# O = O + S, elementwise (the residual add of every block).
ADD = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = stride
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = O[i] + S[i];
    i = i + p.b;
  }
}
"""
