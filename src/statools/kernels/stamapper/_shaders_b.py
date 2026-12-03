"""stamapper's head backward kernels and the relations' reductions."""
from statools.kernels.stamapper._notes import HDR

# datt[e,h] = (1/heads) * sum_c dO[dst_e,c] * F[src_e, h*C + c]
SM_DATT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=C d=ff(1/heads) e=stride
@group(0) @binding(1) var<storage, read> DO: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read> SRC: array<u32>;
@group(0) @binding(4) var<storage, read> DST: array<u32>;
@group(0) @binding(5) var<storage, read_write> DA: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    var acc: f32 = 0.0;
    var c: u32 = 0u;
    loop {
      if (c >= p.c) { break; }
      acc = acc + DO[DST[e] * p.c + c] * F[SRC[e] * hc + h * p.c + c];
      c = c + 1u;
    }
    DA[i] = ff(p.d) * acc;
    i = i + p.e;
  }
}
"""

# SD[dst,h] = sum over the in-edges of dst of DATT[e,h] * AT[e,h].
# The softmax Jacobian's second term is sum(datt * att), NOT att * sum(datt):
#   att_e = ex_e / den,  d_ex_e = (datt_e - sum_e' datt_e' att_e') / den,
# so the product is inside the destination's reduction.
SM_SUMD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=stride
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> AT: array<f32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read_write> SD: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let n = i / p.b;
    let h = i % p.b;
    var acc: f32 = 0.0;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      let j = e * p.b + h;
      acc = acc + DA[j] * AT[j];
      e = e + 1u;
    }
    SD[i] = acc;
    i = i + p.c;
  }
}
"""

# du[e,h] = (datt - sum(datt*att)[dst]) / den[dst] * ex * leaky'(u, 0.2)
SM_DU = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=stride
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> SD: array<f32>;
@group(0) @binding(3) var<storage, read> DN: array<f32>;
@group(0) @binding(4) var<storage, read> EX: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;
@group(0) @binding(6) var<storage, read> DST: array<u32>;
@group(0) @binding(7) var<storage, read_write> DU: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    let d = DST[e] * p.b + h;
    let den = max(DN[d], 1e-30);
    let dex = (DA[i] - SD[d]) / den;
    var dact: f32 = select(0.2, 1.0, S[i] > 0.0);
    DU[i] = dex * EX[i] * dact;
    i = i + p.c;
  }
}
"""

# dF[node, h*C+c] += DE[node,h] * A[h*C+c];  p.e=1 makes it an assignment
SM_DOTB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=stride e=overwrite
@group(0) @binding(1) var<storage, read> DE: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> DF: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * hc) { break; }
    let n = i / hc;
    let r = i % hc;
    let h = r / p.c;
    let c = r % p.c;
    var prev = DF[i];
    if (p.e == 1u) { prev = 0.0; }
    DF[i] = prev + DE[n * p.b + h] * A[h * p.c + c];
    i = i + p.d;
  }
}
"""

# ---- the three long reductions of the head's backward ---------------------
# dA, DE and dF each reduce over an axis that is 32,340 nodes or up to 12,440
# edges wide. One thread per output leaves that as a serial FADD chain with only
# a few thousand threads in flight: dA ran at 0.8 GFLOP/s and the three
# together were 26 ms of a 63 ms step. Each kernel therefore cuts its reduction
# axis into slices, one thread per (slice, output), and SUMSTACK sums the
# partials. At S=1 the partial *is* the destination, so that path is a plain
# serial sum with no stacking pass.

# dA[h*C+c] with the node axis split:
#   PART[s*HC + o] = sum_{n in [c*s/S, c*(s+1)/S)} DE[n*heads + h] * F[n*HC + o]
# A workgroup's 64 lanes take 64 consecutive outputs, so one node's F reads are
# a single contiguous run.
SM_DABS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=heads b=C c=nodes d=splits
@group(0) @binding(1) var<storage, read> DE: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read_write> DA: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let hc = p.a * p.b;
  let wg = g.x / 64u;
  let s = wg % p.d;
  let o = (wg / p.d) * 64u + (g.x % 64u);
  if (o >= hc) { return; }
  let h = o / p.b;
  let n0 = (p.c * s) / p.d;
  let n1 = (p.c * (s + 1u)) / p.d;
  var acc: f32 = 0.0;
  for (var n: u32 = n0; n < n1; n = n + 1u) {
    acc = acc + DE[n * p.a + h] * F[n * hc + o];
  }
  DA[s * hc + o] = acc;
}
"""

# DE[node,h], edge axis split:
#   PART[s*node*heads + i] = sum over the s-th slice of the node's edge range.
SM_DES = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=splits d=indirect
@group(0) @binding(1) var<storage, read> DU: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<u32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read_write> DE: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let nout = p.a * p.b;
  let wg = g.x / 64u;
  let s = wg % p.c;
  let o = (wg / p.c) * 64u + (g.x % 64u);
  if (o >= nout) { return; }
  let n = o / p.b;
  let h = o % p.b;
  let e0 = R0[n];
  let len = R1[n] - e0;
  let j0 = (len * s) / p.c;
  let j1 = (len * (s + 1u)) / p.c;
  var acc: f32 = 0.0;
  for (var j: u32 = j0; j < j1; j = j + 1u) {
    let e = e0 + j;
    var v = DU[e * p.b + h];
    if (p.d == 1u) { v = DU[IDX[e] * p.b + h]; }
    acc = acc + v;
  }
  DE[s * nout + o] = acc;
}
"""

# dF[node, h*C+c], edge axis split; the head-mean scale rides in p.e.
SM_DXFS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=splits e=ff(1/heads)
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> DO: array<f32>;
@group(0) @binding(3) var<storage, read> IDX: array<u32>;
@group(0) @binding(4) var<storage, read> DSTG: array<u32>;
@group(0) @binding(5) var<storage, read> R0: array<u32>;
@group(0) @binding(6) var<storage, read> R1: array<u32>;
@group(0) @binding(7) var<storage, read_write> DF: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let hc = p.b * p.c;
  let nout = p.a * hc;
  let wg = g.x / 64u;
  let s = wg % p.d;
  let o = (wg / p.d) * 64u + (g.x % 64u);
  if (o >= nout) { return; }
  let n = o / hc;
  let r = o % hc;
  let h = r / p.c;
  let c = r % p.c;
  let e0 = R0[n];
  let len = R1[n] - e0;
  let j0 = (len * s) / p.d;
  let j1 = (len * (s + 1u)) / p.d;
  var acc: f32 = 0.0;
  for (var j: u32 = j0; j < j1; j = j + 1u) {
    let e = e0 + j;
    acc = acc + AT[IDX[e] * p.b + h] * DO[DSTG[e] * p.c + c];
  }
  DF[s * nout + o] = ff(p.e) * acc;
}
"""

# OUT[n,c] = sum_{e in [R0[n],R1[n])} X[IDX[e], c]      (p.d=1: OUT += ...)
#
# One kernel covers all four edge sums around a relation: forward aggregation
# (destination ranges, IDX = source of each dst-sorted edge) and the backward's
# scatter to the source (source ranges, IDX = destination of each src-sorted
# edge).  Both are "sum the rows this node's edges point at", which is why
# they share it.  p.d=1 accumulates across the relations of one node type.
SM_RSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=width c=stride d=acc
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let n = i / p.b;
    let c = i % p.b;
    var acc: f32 = 0.0;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      acc = acc + X[IDX[e] * p.b + c];
      e = e + 1u;
    }
    if (p.d == 1u) { acc = acc + OUT[i]; }
    OUT[i] = acc;
    i = i + p.c;
  }
}
"""

# The vec4 form of SM_RSUM: one thread sums four consecutive columns, so a load
# covers 16 bytes and the four accumulators are independent. Each column is
# still summed in edge order, so this is bitwise the scalar kernel's sum; what
# it buys is 4x fewer load instructions and 4x more bytes in flight per thread,
# which is what the wide-row relations run short of (152 destinations x 512
# columns over 1.9M edges is 3.9 GB of gather that should be L2-resident).
#
# p = nodes, width/4, stride, acc. The caller uses it only when width % 4 == 0.
SM_RSUM_V = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=vec4 width c=stride d=acc
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> OUT: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let nv = p.b;
  loop {
    if (i >= p.a * nv) { break; }
    let n = i / nv;
    let q = i % nv;
    let e1: u32 = R1[n];
    var acc = vec4<f32>(0.0);
    var e: u32 = R0[n];
    // four loads per turn: the adds stay in edge order, the loads do not wait
    loop {
      if (e + 4u > e1) { break; }
      let a0 = X[IDX[e] * nv + q];
      let a1 = X[IDX[e + 1u] * nv + q];
      let a2 = X[IDX[e + 2u] * nv + q];
      let a3 = X[IDX[e + 3u] * nv + q];
      acc = acc + a0;
      acc = acc + a1;
      acc = acc + a2;
      acc = acc + a3;
      e = e + 4u;
    }
    loop {
      if (e >= e1) { break; }
      acc = acc + X[IDX[e] * nv + q];
      e = e + 1u;
    }
    if (p.d == 1u) { acc = acc + OUT[i]; }
    OUT[i] = acc;
    i = i + p.c;
  }
}
"""

# O[i] = (p.d=1 ? O[i] : 0) + A[i] * D[i / p.b]
# The right-degree normalisation of GraphConvLayer, and the same multiply the
# backward writes for d(aggregate) = dY / in-degree.  p.b is the row width.
SM_AXPYR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=width c=stride d=acc
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let row = i / p.b;
    var prev: f32 = 0.0;
    if (p.d == 1u) { prev = O[i]; }
    O[i] = prev + A[i] * D[row];
    i = i + p.c;
  }
}
"""

# column sums with an accumulate flag: O[c] = (p.c=1 ? O[c] : 0) + sum_r M[r,c]
# core's ``colsum`` overwrites, and the hidden block's biases and LayerNorm
# parameters take a gradient from both of its two applications.
SM_CSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols c=acc
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  var acc: f32 = 0.0;
  var r: u32 = li.x;
  loop {
    if (r >= p.a) { break; }
    acc = acc + M[r * p.b + wg.x];
    r = r + 64u;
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
    var prev: f32 = 0.0;
    if (p.c == 1u) { prev = O[wg.x]; }
    O[wg.x] = prev + t[0];
  }
}
"""

# LeakyReLU with the slope as a parameter: the embed and hidden layers use
# 0.05 (PARAMETERS.py:35), where the head's score kernel hard-codes 0.2.
SM_LKY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=ff(slope) c=stride
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    O[i] = select(ff(p.b) * v, v, v > 0.0);
    i = i + p.c;
  }
}
"""

# Dropout mask, upstream's ``F.dropout(x, p, training)`` in eval-free form:
# M[i] = 1/keep where the draw is below ``keep`` and 0 elsewhere, so the mask
# is applied by two multiplies and read back by the backward of the same step.
# The draw is a counter-based hash of (seed, index): the seed is the step, so
# no stream has to be carried between a forward and its backward.
SM_DM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a=count b=seed c=stride d=ff(keep)
@group(0) @binding(1) var<storage, read_write> M: array<f32>;

// PCG's output permutation over a counter: three multiply-xors, no state.
fn sm_pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let u = f32(sm_pcg(p.b ^ (i * 2654435761u))) / 4294967296.0;
    M[i] = select(0.0, 1.0 / ff(p.d), u < ff(p.d));
    i = i + p.c;
  }
}
"""

# d/dx leaky: DX = DY * (pre > 0 ? 1 : slope)
SM_LKYB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=ff(slope) c=stride
@group(0) @binding(1) var<storage, read> PRE: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> DX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    DX[i] = DY[i] * select(ff(p.b), 1.0, PRE[i] > 0.0);
    i = i + p.c;
  }
}
"""
