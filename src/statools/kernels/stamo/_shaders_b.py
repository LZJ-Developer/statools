"""WGSL sources, part 2: the VJPs, gathers, the edge and KL passes, reparam, RMSprop."""

from statools.kernels.core import HDR

# After core's `smaxbb` (the softmax VJP over features): multiply by the
# library size to finish the chain rule through mu = softmax * l, keep
# ds = dL/d(gt) -- pre-softmax, times the decoder's softplus scale, which is
# what the embedding sees -- and sum the *unscaled* logit gradient per feature
# for scale_lin and bias (sc.py:622-623).
DSCL = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = features, b = batch
@group(0) @binding(1) var<storage, read> DM0: array<f32>;
@group(0) @binding(2) var<storage, read> LV: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> DS: array<f32>;
@group(0) @binding(5) var<storage, read_write> DSC: array<f32>;
@group(0) @binding(6) var<storage, read_write> DB: array<f32>;
@group(0) @binding(7) var<storage, read> SC: array<f32>;
var<workgroup> ts: array<f32, 64>;
var<workgroup> tb: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var ss: f32 = 0.0;
  var sb: f32 = 0.0;
  var j: u32 = li.x;
  loop {
    if (j >= p.b) { break; }
    let o = wg.x * p.b + j;
    let d = DM0[o] * LV[j];
    DS[o] = d * SC[wg.x];
    ss = ss + d * G[o];
    sb = sb + d;
    j = j + 64u;
  }
  ts[li.x] = ss;
  tb[li.x] = sb;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      ts[li.x] = ts[li.x] + ts[li.x + step];
      tb[li.x] = tb[li.x] + tb[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    DSC[wg.x] = ts[0];
    DB[wg.x] = tb[0];
  }
}
"""

# O[r, :] = S[IDX[r], :]
GATH = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = cols, c = row stride
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var r: u32 = wg.x;
  loop {
    if (r >= p.a) { break; }
    var c: u32 = li.x;
    loop {
      if (c >= p.b) { break; }
      O[r * p.b + c] = S[IDX[r] * p.b + c];
      c = c + 64u;
    }
    r = r + p.c;
  }
}
"""

# O[i] += W[i / cols] * S[i] -- a per-row weight on the flat (rows, cols)
# layout, for the paired mean and its VJP.  p.c = grid stride.
# The paired cosine's VJP with respect to the *paired mean* Y, which is a
# different vector from the one with respect to X unless X == Y: core's `cosg`
# is used by three other models as d/dX only, and its callers there have no
# mean to back-propagate into.
COSY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = rows, b = cols, c = ff(1/rows)
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> DY: array<f32>;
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
  let nx = max(sqrt(txx[0]), 1e-8);
  let ny = max(sqrt(tyy[0]), 1e-8);
  let cs = txy[0] / (nx * ny);
  let k = ff(p.c) / ny;
  c = li.x;
  loop {
    if (c >= p.b) { break; }
    let xv = X[wg.x * p.b + c];
    let yv = Y[wg.x * p.b + c];
    DY[wg.x * p.b + c] = -k * (xv / nx - cs * yv / ny);
    c = c + 64u;
  }
}
"""

RWS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = O[i] + W[i / p.b] * S[i];
    i = i + p.c;
  }
}
"""

# One edge of either graph loss, one workgroup per edge (grid-strided):
#
#   logit = sg * <z_src, z_dst>                  sg = 1 (spatial) or esgn
#   nll   = -log(sigmoid(logit) + EPS)           target y = 1
#           -log(1 - sigmoid(logit) + EPS)       target y = 0
#   dcoef = scale * (1/n_class) * d nll/dlogit * sg
#
# PL is [negative sum, positive sum] per workgroup, raw: `compute_losses`
# divides each class by its own count, so the two sums stay separate.
EDGE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = edges, b = latent, c/d = ff(1/n), e = ff(scale), f = stride
@group(0) @binding(1) var<storage, read> SR: array<u32>;
@group(0) @binding(2) var<storage, read> DS: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read> SG: array<f32>;
@group(0) @binding(5) var<storage, read> Y: array<f32>;
@group(0) @binding(6) var<storage, read_write> DCO: array<f32>;
@group(0) @binding(7) var<storage, read_write> PL: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var s: f32 = 0.0;
  var n: f32 = 0.0;
  var e: u32 = wg.x;
  loop {
    if (e >= p.a) { break; }
    var acc: f32 = 0.0;
    var h: u32 = li.x;
    loop {
      if (h >= p.b) { break; }
      acc = acc + Z[SR[e] * p.b + h] * Z[DS[e] * p.b + h];
      h = h + 64u;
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
    if (li.x == 0u) {
      let y = Y[e];
      let lg = SG[e] * t[0];
      let sg = 1.0 / (1.0 + exp(-clamp(lg, -60.0, 60.0)));
      var v: f32;
      var d: f32;
      if (y > 0.5) {
        v = -log(sg + 1e-7);
        d = -(sg * (1.0 - sg)) / (sg + 1e-7) * ff(p.c);
        n = n + v;
      } else {
        v = -log(1.0 - sg + 1e-7);
        d = (sg * (1.0 - sg)) / (1.0 - sg + 1e-7) * ff(p.d);
        s = s + v;
      }
      DCO[e] = d * ff(p.e) * SG[e];
    }
    workgroupBarrier();
    e = e + p.f;
  }
  if (li.x == 0u) {
    PL[wg.x * 2u] = s;
    PL[wg.x * 2u + 1u] = n;
  }
}
"""

# KL(N(mu, sigma) || N(0, 1)) per element, its gradient, and the raw value:
# DM += w*mu ; DS += w*(sigma - 1/sigma) ; PART = sum KL
KLG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = len, b = ff(weight), c = stride
@group(0) @binding(1) var<storage, read> MU: array<f32>;
@group(0) @binding(2) var<storage, read> SD: array<f32>;
@group(0) @binding(3) var<storage, read_write> DM: array<f32>;
@group(0) @binding(4) var<storage, read_write> DS: array<f32>;
@group(0) @binding(5) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let mu = MU[i];
    let sd = max(SD[i], 1e-30);
    acc = acc + 0.5 * (sd * sd + mu * mu - 1.0 - 2.0 * log(sd));
    DM[i] = DM[i] + ff(p.b) * mu;
    DS[i] = DS[i] + ff(p.b) * (sd - 1.0 / sd);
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

# z = mu + sd*eps.  core's `reparam` is the posterior's own sampler and takes a
# *variance* (its third binding is square-rooted); STAGATE samples a Normal
# from a standard deviation, so this is the same line without the root.
REP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> MU: array<f32>;
@group(0) @binding(2) var<storage, read> SD: array<f32>;
@group(0) @binding(3) var<storage, read> EP: array<f32>;
@group(0) @binding(4) var<storage, read_write> Z: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  Z[g.x] = MU[g.x] + SD[g.x] * EP[g.x];
}
"""

# torch.optim.RMSprop, momentum=0, centered=False, no weight decay:
#   sq = alpha*sq + (1-alpha)*g*g ;  w -= lr*g/(sqrt(sq) + eps)
# which is the optimiser `compile` builds (optim="RMSprop", lr=2e-3, defaults
# for the rest).  p = len, ff(lr), ff(alpha), ff(eps), stride.
RMS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> SQ: array<f32>;
@group(0) @binding(3) var<storage, read> GR: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let sq = ff(p.c) * SQ[i] + (1.0 - ff(p.c)) * GR[i] * GR[i];
    SQ[i] = sq;
    W[i] = W[i] - ff(p.b) * GR[i] / (sqrt(sq) + ff(p.d));
    i = i + p.e;
  }
}
"""
