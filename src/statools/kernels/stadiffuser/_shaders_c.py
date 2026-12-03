"""The remaining backward and optimiser WGSL: resampling, sums, AdamW."""

from statools.kernels.stadiffuser._notes import HDR1

# Downsample1d backward: dX[m] += K[j] dY[o] for every (o, j) whose reflect-
# mapped tap 2o+j-3 lands on m. A gather (not a scatter) because two taps of
# different o can map onto the same m at the border, and f32 adds are not
# atomic.
DOWNB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = C, d = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let c = rem % p.c;
    let lo = p.b / 2u;
    var acc: f32 = 0.0;
    for (var o: u32 = 0u; o < lo; o = o + 1u) {
      for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        var q = i32(o * 2u + j) - 3;
        if (q < 0) { q = -q; }
        if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
        if (u32(q) == l) {
          acc = acc + DY[(row * lo + o) * p.c + c] * K[j];
        }
      }
    }
    O[x] = acc;
    x = x + p.d;
  }
}
"""

# Upsample1d backward, the same gather with the transposed conv's tap the
# other way: dX[m] += 2 K[j] dY[o] over the o, j the forward read for m.
UPB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = C, d = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var o: u32 = 0u; o < 2u * p.b; o = o + 1u) {
      for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let num = i32(o) + 7 - i32(j);
        if (num % 2 == 0) {
          var q = num / 2 - 2;
          if (q < 0) { q = -q; }
          if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
          if (q >= 0 && u32(q) == l) {
            acc = acc + DY[(row * 2u * p.b + o) * p.c + c] * K[j];
          }
        }
      }
    }
    O[x] = acc;
    x = x + p.d;
  }
}
"""

# One side of a channel concatenation: O = X[:, :, base : base+oc].
SLICE1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = out channels, c = in channels, d = base, e = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    O[x] = X[(x / p.b) * p.c + p.d + (x % p.b)];
    x = x + p.e;
  }
}
"""

# Transpose an (M, N) row-major tensor. The gemm operands the forward keeps in
# ``t:`` buffers have to be rebuilt after every optimiser step.
TRANS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = M, c = N, d = stride
@group(0) @binding(1) var<storage, read> I: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let m = i % p.b;
    let n = i / p.b;
    O[i] = I[m * p.c + n];
    i = i + p.d;
  }
}
"""

# Sum of squares of one parameter's gradient into PART[offset]. One workgroup
# per tensor: the largest tensor here is 20k floats, and 64 threads sweep it.
SQ1 = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = len, b = offset
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  for (var i: u32 = li.x; i < p.a; i = i + 64u) { acc = acc + G[i] * G[i]; }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) { PART[p.b] = t[0]; }
}
"""

# Loss mean, gradient norm and clip scale -- core's FINAL takes exactly six
# partial buffers and this model has one per tensor, so the partials live in
# one flat array instead.
FINALN = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = loss partials, b = ff(max_norm), c = tensors, d = loss len
@group(0) @binding(1) var<storage, read> PL: array<f32>;
@group(0) @binding(2) var<storage, read> PT: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
var<workgroup> tl: array<f32, 64>;
var<workgroup> ts: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var loss: f32 = 0.0;
  var sq: f32 = 0.0;
  for (var i: u32 = li.x; i < p.a; i = i + 64u) { loss = loss + PL[i]; }
  for (var i: u32 = li.x; i < p.c; i = i + 64u) { sq = sq + PT[i]; }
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
  let nrm = sqrt(ts[0]);
  S[0] = tl[0] / f32(p.d);
  S[1] = nrm;
  S[2] = min(1.0, ff(p.b) / (nrm + 1e-6));
}
"""

# torch.optim.AdamW, one step: decoupled weight decay applied to the parameter
# before the normalised update (adamw.py's single_tensor order), the clip scale
# from FINALN on the gradient, eps 1e-8, betas 0.9/0.999.
ADAMW = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = len, b = ff(lr), c = ff(wd), d = ff(1-b1^t), e = ff(1-b2^t)
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;
@group(0) @binding(4) var<storage, read> GR: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;    // S[2] = clip scale
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let o = g.x;
  let gr = GR[o] * S[2];
  let m = 0.9 * M[o] + 0.1 * gr;
  let v = 0.999 * V[o] + 0.001 * gr * gr;
  M[o] = m;
  V[o] = v;
  let lr = ff(p.b);
  W[o] = W[o] * (1.0 - lr * ff(p.c))
         - (lr / ff(p.d)) * (m / (sqrt(v / ff(p.e)) + 1e-8));
}
"""
