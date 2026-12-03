"""WGSL sources, part 1: the activations, the NB decoder and the affine pass."""

from statools.kernels.core import HDR

# ----------------------------------------------------------------- shaders
# leaky_relu(0.2): the one activation this model uses that core does not carry
# (core's `act` has leaky 0.01 for stagate/stascan, plus sigmoid/exp/identity;
# STAGATE's GraphAttentionLayers and the discriminator are 0.2).
LKY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    O[i] = select(0.2 * v, v, v > 0.0);
    i = i + p.c;
  }
}
"""

LKYG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    G[i] = G[i] * select(0.2, 1.0, V[i] > 0.0);
    i = i + p.c;
  }
}
"""

# softplus and its VJP: max(v, 0) + log1p(exp(-|v|)).  The naive
# log(1 + exp(v)) loses every digit once exp(v) is a rounding step below 1, and
# this model takes softplus of a graph-attention output that is small at
# initialisation.  WGSL has no log1p, so the small branch is its series.
SP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
fn l1p(t: f32) -> f32 {
  if (t < 0.25) { return t * (1.0 - t * (0.5 - t * (0.3333333333333333 - t * (0.25 - t * (0.2 - t * (0.16666666666666666 - t * (0.14285714285714285 - t * (0.125 - t * (0.1111111111111111 - t * 0.1))))))))); }
  return log(1.0 + t);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = max(V[i], 0.0) + l1p(exp(-abs(V[i]))) + 1e-7;
    i = i + p.c;
  }
}
"""

SPG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    G[i] = G[i] / (1.0 + exp(-clamp(V[i], -60.0, 60.0)));
    i = i + p.c;
  }
}
"""

# O[r, c] = A[r] * V[r, c] + B[r] -- the NB decoder's per-feature scale and
# bias, which `bias` (a column broadcast) cannot express.  p.b = columns.
AFF = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    O[i] = A[r] * V[i] + B[r];
    i = i + p.c;
  }
}
"""

# NBDataDecoder + its log_prob, one workgroup per feature over the batch:
#
#   mu    = softmax_probs * l
#   logit = log(mu + EPS) - log_theta
#   lp    = r*logsigmoid(-logit) + x*logsigmoid(logit)
#           + lgamma(r+x) - lgamma(1+x) - lgamma(r)      (torch's own form)
#   d lp/dlogit = x*(1-p) - r*p
#   d lp/dlog_theta = r*(logsigmoid(-logit) + p + psi(r+x) - psi(r))
#                     - x*(1-p)                         (r = exp(log_theta))
#
# lgamma is Lanczos g=7 (GSL/Boost's coefficient set, ~1e-15 in float64), psi
# is the recurrence to z >= 10 followed by the asymptotic series.  Upstream's
# are libm's, so the check verifies this pair against math.lgamma and against
# psi(1) = -Euler-Mascheroni rather than trusting the transcription.
NB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = features, b = batch, c = ff(1/N)
@group(0) @binding(1) var<storage, read> PR: array<f32>;   // softmax, (F, batch)
@group(0) @binding(2) var<storage, read> LT: array<f32>;   // log_theta, (F,)
@group(0) @binding(3) var<storage, read> X: array<f32>;    // counts, (F, batch)
@group(0) @binding(4) var<storage, read> LV: array<f32>;   // library size, (batch,)
@group(0) @binding(5) var<storage, read_write> DMU: array<f32>;
@group(0) @binding(6) var<storage, read_write> PL: array<f32>;
@group(0) @binding(7) var<storage, read_write> DLT: array<f32>;
var<workgroup> tn: array<f32, 64>;
var<workgroup> td: array<f32, 64>;

fn l1p(t: f32) -> f32 {
  if (t < 0.25) { return t * (1.0 - t * (0.5 - t * (0.3333333333333333 - t * (0.25 - t * (0.2 - t * (0.16666666666666666 - t * (0.14285714285714285 - t * (0.125 - t * (0.1111111111111111 - t * 0.1))))))))); }
  return log(1.0 + t);
}

fn logsig(x: f32) -> f32 {
  return -max(-x, 0.0) - l1p(exp(-abs(x)));
}

fn lgp(z: f32) -> f32 {   // Lanczos, valid for z >= 0.5
  var x: f32 = 0.99999999999980993;
  let y = z - 1.0;
  x = x + 676.5203681218851 / (y + 1.0);
  x = x + -1259.1392167224028 / (y + 2.0);
  x = x + 771.32342877765313 / (y + 3.0);
  x = x + -176.61502916214059 / (y + 4.0);
  x = x + 12.507343278686905 / (y + 5.0);
  x = x + -0.13857109526572012 / (y + 6.0);
  x = x + 9.9843695780195716e-6 / (y + 7.0);
  x = x + 1.5056327351493116e-7 / (y + 8.0);
  let t = y + 7.5;
  return 0.5 * log(6.283185307179586) + (y + 0.5) * log(t) - t + log(x);
}

fn lgf(z: f32) -> f32 {
  if (z >= 0.5) { return lgp(z); }
  return log(3.14159265358979 / abs(sin(3.14159265358979 * z))) - lgp(1.0 - z);
}

fn psig(z0: f32) -> f32 {
  var z = z0;
  var r: f32 = 0.0;
  loop {
    if (z >= 10.0) { break; }
    r = r - 1.0 / z;
    z = z + 1.0;
  }
  let inv = 1.0 / z;
  let iv2 = inv * inv;
  r = r + log(z) - 0.5 * inv;
  r = r - iv2 * (0.083333333333333328 - iv2 * (0.0083333333333333332
        - iv2 * (0.0039682539682539680 - iv2 * (0.0041666666666666666
        - iv2 * 0.0075757575757575758))));
  return r;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  let lt = LT[wg.x];
  let r = exp(lt);
  var acc: f32 = 0.0;
  var accd: f32 = 0.0;
  var j: u32 = li.x;
  loop {
    if (j >= p.b) { break; }
    let o = wg.x * p.b + j;
    let mu = PR[o] * LV[j];
    let x = X[o];
    let lg = log(mu + 1e-7) - lt;
    let pn = 1.0 / (1.0 + exp(-clamp(lg, -60.0, 60.0)));
    let qn = 1.0 - pn;
    let lp = r * logsig(-lg) + x * logsig(lg) + lgf(r + x) - lgf(1.0 + x) - lgf(r);
    acc = acc - lp;
    // mean over all F*batch entries: p.c = 1/N
    let dz = (r * pn - x * qn) * ff(p.c);
    DMU[o] = dz / (mu + 1e-7);
    accd = accd + (-r * (logsig(-lg) + pn + psig(r + x) - psig(r)) + x * qn) * ff(p.c);
    j = j + 64u;
  }
  tn[li.x] = acc;
  td[li.x] = accd;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      tn[li.x] = tn[li.x] + tn[li.x + step];
      td[li.x] = td[li.x] + td[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    PL[wg.x] = tn[0];
    DLT[wg.x] = td[0];
  }
}
"""
