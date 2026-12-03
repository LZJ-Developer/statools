"""The WGSL programs stacame dispatches, and the single ``SHADERS`` dict."""
from statools.kernels.core import HDR

# --------------------------------------------------------------- MMD shaders
# Every elementwise kernel here sweeps with a grid stride from its uniform; a
# zero stride never advances `i` and the queue stops silently. The check
# asserts each slot below is non-zero on every dispatch (see STRIDE_SLOT).

# norms of the rows of Z                    (p.a = rows, p.b = cols)
NORM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read_write> NR: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var c: u32 = li.x;
  loop {
    if (c >= p.b) { break; }
    let v = Z[wg.x * p.b + c];
    acc = acc + v * v;
    c = c + 64u;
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
  if (li.x == 0u) { NR[wg.x] = t[0]; }
}
"""

# the mm form of squared distance, clamped as torch's cdist clamps it
# p.a = len, p.b = width, p.c = grid stride
D2MM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> NR: array<f32>;
@group(0) @binding(2) var<storage, read> DOT: array<f32>;
@group(0) @binding(3) var<storage, read_write> D2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    D2[i] = max(NR[r] + NR[c] - 2.0 * DOT[i], 0.0);
    i = i + p.c;
  }
}
"""

# the direct form of squared distance: sum over features of the difference
# p.a = len, p.b = width, p.c = cols, p.d = grid stride
D2DIR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read_write> D2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < p.c; k = k + 1u) {
      let e = Z[r * p.c + k] - Z[c * p.c + k];
      s = s + e * e;
    }
    D2[i] = s;
    i = i + p.d;
  }
}
"""

# whole-matrix sum in partials, Neumaier-compensated: the bandwidth divides by
# this, and a plain float32 running sum of 16.7M positive values is 2.5e-4 off.
# p.a = len, p.b = grid stride
BWSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
var<workgroup> tc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var cmp: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    kadd(&acc, &cmp, V[i]);
    i = i + p.b;
  }
  t[li.x] = acc;
  tc[li.x] = cmp;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      t[li.x] = t[li.x] + t[li.x + step];
      tc[li.x] = tc[li.x] + tc[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = t[0] + tc[0]; }
}
"""

# BW[0] = bandwidth; BW[1+k] = 1/(bandwidth * 2**(k-2)), the five kernel scales
# p.b = ff(1/(N^2-N))
INV = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> BW: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x > 5u) { return; }
  let bw = S[0] * ff(p.b);
  if (g.x == 0u) {
    BW[0] = bw;
  } else {
    BW[g.x] = 1.0 / (bw * exp2(f32(g.x - 1u) - 2.0));
  }
}
"""

# The kernel matrix and the gradient's coefficient matrix.
# p.a = len, p.b = width, p.c = n (the X block), p.d = grid stride,
# p.e = ff(1/n^2), p.f = ff(-2/(n*m)), p.g = ff(1/m^2), p.h = ff(4/(n*m))
PAIR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> D2: array<f32>;
@group(0) @binding(2) var<storage, read> BW: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    let d2 = D2[i];
    var k: f32 = 0.0;
    var g: f32 = 0.0;
    for (var j: u32 = 1u; j < 6u; j = j + 1u) {
      let e = exp(-d2 * BW[j]);
      k = k + e;
      g = g + e * BW[j];
    }
    let rx = r < p.c;
    let cx = c < p.c;
    // The value's three means are not symmetric in the two cross halves: the
    // upstream expression counts K[:n, n:] once, so the YX block is not in it.
    // The gradient is symmetric -- each endpoint of a cross pair moves in its
    // own half. Hence two weights per entry.
    var wv: f32 = ff(p.g);                 // YY
    var cg: f32 = -4.0 * ff(p.g);
    if (rx) {
      wv = ff(p.e);                        // XX
      cg = -4.0 * ff(p.e);
      if (!cx) { wv = ff(p.f); cg = ff(p.h); }
    } else if (cx) {
      wv = 0.0;                            // YX: in the gradient, not the value
      cg = ff(p.h);
    }
    acc = acc + wv * k;
    // dx_p = sum_q cg G (z_p - z_q) = S_p z_p - (C @ z)_p, so C holds -cg and
    // the diagonal (set by mmd_diag) holds the row sum, which makes -C @ z the
    // gradient. cg is -4/n^2 for X-X (-4/m^2 for Y-Y) because both endpoints
    // of a same-block pair move, and +4/(n m) for a cross pair because the
    // value's cross term has only one of them as an index.
    C[i] = select(-cg * g, 0.0, r == c || d2 == 0.0);
    i = i + p.d;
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

# C[p,p] = -S[p]: folding the row sum into the diagonal makes -C @ Z the
# gradient, with no second pass for the `S_p z_p` term.  (p.a = rows, p.b = width)
DIAG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  C[g.x * p.b + g.x] = -S[g.x];
}
"""

# Z = vstack([X, Y])                        (p.a = len, p.b = n*d, p.c = stride)
CAT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> Z: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    if (i < p.b) { Z[i] = X[i]; } else { Z[i] = Y[i - p.b]; }
    i = i + p.c;
  }
}
"""

# dX, dY = the two halves of dZ            (p.a = len, p.b = n*d, p.c = stride)
SPLIT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> DX: array<f32>;
@group(0) @binding(3) var<storage, read_write> DY: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    if (i < p.b) { DX[i] = G[i]; } else { DY[i - p.b] = G[i]; }
    i = i + p.c;
  }
}
"""

SHADERS = {
    "mmd_norm": NORM, "mmd_d2": D2MM, "mmd_d2_direct": D2DIR,
    "mmd_bw": BWSUM, "mmd_inv": INV, "mmd_pair": PAIR, "mmd_diag": DIAG,
    "mmd_cat": CAT, "mmd_split": SPLIT,
}

# the uniform slot each strided kernel takes its grid stride from, so a check
# can assert it was non-zero without knowing the kernels by heart
STRIDE_SLOT = {"mmd_cat": 2, "mmd_split": 2, "mmd_d2": 2, "mmd_d2_direct": 3,
               "mmd_bw": 1, "mmd_pair": 3,
               # the core kernels this module drives are strided too
               "act": 2, "actg": 2, "bias": 2}

__all__ = [
    "BWSUM",
    "CAT",
    "D2DIR",
    "D2MM",
    "DIAG",
    "INV",
    "NORM",
    "PAIR",
    "SHADERS",
    "SPLIT",
    "STRIDE_SLOT",
]
