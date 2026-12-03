"""The WGSL kernels stalocator dispatches, and the single SHADERS dict."""
from statools.kernels.core import HDR

# ---------------------------------------------------------------- shaders
# clamp(score, lo, hi) on the forward path. p = len, ff(lo), ff(hi), stride.
STAL_CLAMP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = clamp(V[i], ff(p.b), ff(p.c));
    i = i + p.d;
  }
}
"""

# clamp's backward: d = dZ where V is inside [lo, hi], exactly 0 outside.
# p = len, ff(lo), ff(hi), stride.  V is the *raw* linear score, G the incoming
# gradient.  Zero, not attenuated: that is torch's clamp backward.
STAL_CLAMPG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let keep = V[i] >= ff(p.b) && V[i] <= ff(p.c);
    O[i] = select(0.0, G[i], keep);
    i = i + p.d;
  }
}
"""

# One half of the GAN objective and its score gradient, in the same pass so the
# margin mask cannot be dropped between them.
#   p.a = len, p.b = sign (0 -> log(1+exp(-zc)), 1 -> log(1+exp(+zc))),
#   p.c = grid stride, p.d = margin flag, p.e/p.f = ff(-5)/ff(+5),
#   p.g = ff(1/rows).
# torch's clamp backward passes only where lo <= v <= hi; outside it is 0.
STAL_GAN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read_write> L: array<f32>;
@group(0) @binding(3) var<storage, read_write> DZ: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = Z[i];
    var zc = v;
    if (p.d != 0u) { zc = clamp(v, ff(p.e), ff(p.f)); }
    var y: f32;
    var gd: f32;
    if (p.b == 0u) {
      y = log(1.0 + exp(-zc));
      gd = -1.0 / (1.0 + exp(zc));
    } else {
      y = log(1.0 + exp(zc));
      gd = exp(zc) / (1.0 + exp(zc));
    }
    if (p.d != 0u) {
      if (v < ff(p.e) || v > ff(p.f)) { gd = 0.0; }
    }
    DZ[i] = gd * ff(p.g);
    L[i] = y;
    i = i + p.c;
  }
}
"""

# scipy.spatial.distance.correlation / .cosine, pairwise, in float32.
# p = total (n*m), cols m, L, centered flag, grid stride.  OUT[i, j] =
# clamp(1 - <u,v>/sqrt(<u,u><v,v>), 0, 2), rows mean-centred first for
# correlation.  scipy then clips; the clip is part of the definition.
STAL_CORR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var fi: u32 = g.x;
  loop {
    if (fi >= p.a) { break; }
    let i = fi / p.b;
    let j = fi % p.b;
    var mu: f32 = 0.0;
    var mv: f32 = 0.0;
    if (p.d != 0u) {
      var k: u32 = 0u;
      loop {
        if (k >= p.c) { break; }
        mu = mu + A[i * p.c + k];
        mv = mv + B[j * p.c + k];
        k = k + 1u;
      }
      mu = mu / f32(p.c);
      mv = mv / f32(p.c);
    }
    var uv: f32 = 0.0;
    var uu: f32 = 0.0;
    var vv: f32 = 0.0;
    var t: u32 = 0u;
    loop {
      if (t >= p.c) { break; }
      let au = A[i * p.c + t] - mu;
      let bv = B[j * p.c + t] - mv;
      uv = uv + au * bv;
      uu = uu + au * au;
      vv = vv + bv * bv;
      t = t + 1u;
    }
    // No clamp: scipy's cdist, which train.py:49 goes through for
    // metric='correlation', does not clip -- the [0,2] clamp belongs to the
    // scalar scipy.spatial.distance.correlation (distance.py:694), a different
    // function that this path never calls. The range is [0,2] mathematically,
    // so the clamp only ever moved the last ulp of a rounding overshoot (and
    // turned a constant row's 0/0 into 2.0 instead of scipy's nan).
    O[fi] = 1.0 - uv / sqrt(uu * vv);
    fi = fi + p.e;
  }
}
"""

# P = exp(-cost / reg). p = len, ff(reg), stride.  Divison by reg, not times
# its reciprocal: train.py:55 divides.
STAL_EXP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = exp(-V[i] / ff(p.b));
    i = i + p.c;
  }
}
"""

# O = u / V, the Sinkhorn half-step. p = len, ff(u), stride.
STAL_RECIP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = ff(p.b) / V[i];
    i = i + p.c;
  }
}
"""

# plan[i, j] = p_s[i] * P[i, j] * p_t[j]. p = total (n*m), cols m, grid stride.
STAL_PLAN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> PP: array<f32>;
@group(0) @binding(2) var<storage, read> PS: array<f32>;
@group(0) @binding(3) var<storage, read> PT: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    O[i] = PS[r] * PP[i] * PT[c];
    i = i + p.c;
  }
}
"""

SHADERS = {
    "stal_clamp": STAL_CLAMP, "stal_clampg": STAL_CLAMPG,
    "stal_gan": STAL_GAN, "stal_corr": STAL_CORR,
    "stal_exp": STAL_EXP, "stal_recip": STAL_RECIP,
    "stal_plan": STAL_PLAN,
}
