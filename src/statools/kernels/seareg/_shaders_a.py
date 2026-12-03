"""The first group of SEAREG's WGSL programs (moved verbatim).

Propagation and scatter (``SPMM``, ``COPY``, ``ADD``, ``ZERO``), the fused BPR
scorer, the four-pass device counting sort and its weight permutation, the ego
L2 gradient and Adam. They consume ``HDR`` from ``_notes``; ``_shaders`` holds
the one ``SHADERS`` dict.
"""

from statools.kernels.seareg._notes import HDR

__all__ = [
    "ADAM",
    "ADD",
    "CNT",
    "COPY",
    "EGO",
    "PERM",
    "SCAN1",
    "SCAN2",
    "SCAN3",
    "SCORE",
    "SORT",
    "SPMM",
    "ZERO",
]

# One workgroup per destination row, 64 columns per sweep, row base in p.b so a
# graph past the 65,535-workgroup dispatch cap runs in chunks. ``core.MSG`` has
# no base and would need one row per dispatchable group.
SPMM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = dim, b = row base, c = rows, d = accumulate
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> XP: array<f32>;
@group(0) @binding(3) var<storage, read> SR: array<u32>;
@group(0) @binding(4) var<storage, read> R0: array<u32>;
@group(0) @binding(5) var<storage, read> R1: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let row: u32 = p.b + wg.x + wg.y * 65535u;
  if (row >= p.c) { return; }
  var h: u32 = li.x;
  loop {
    if (h >= p.a) { break; }
    var acc: f32 = 0.0;
    var i: u32 = R0[row];
    let stop: u32 = R1[row];
    loop {
      if (i >= stop) { break; }
      acc = acc + AT[i] * XP[SR[i] * p.a + h];
      i = i + 1u;
    }
    if (p.d == 1u) {
      // a group's slices accumulate into one gradient before the shared step
      O[row * p.a + h] = O[row * p.a + h] + acc;
    } else {
      O[row * p.a + h] = acc;
    }
    h = h + 64u;
  }
}
"""

# DST[p.b + i] = SRC[p.d + i], strided by p.c: moves the spot and peak halves of
# the block output into the two arrays the scoring kernel indexes separately,
# and assembles the two gradient halves back into one block for the backward.
COPY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = dst offset, c = stride, d = src offset
@group(0) @binding(1) var<storage, read> SRC: array<f32>;
@group(0) @binding(2) var<storage, read_write> DST: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    DST[p.b + i] = SRC[p.d + i];
    i = i + p.c;
  }
}
"""

# in-place B += A
ADD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = dst offset, c = stride, d = src offset
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    B[p.b + i] = B[p.b + i] + A[p.d + i];
    i = i + p.c;
  }
}
"""

# W[p.b + i] = 0, strided by p.c
ZERO = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = offset, c = stride
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    W[p.b + i] = 0.0;
    i = i + p.c;
  }
}
"""

# One workgroup = 4 groups x 16 lanes; a lane holds one vec4, so a 64-wide
# embedding row spans 16 lanes. The group's pn_r negatives share the user row,
# which is loaded once; the 11 partial dots are reduced through workgroup
# memory, 11 sums per group rather than 11 full reductions.
SCORE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = vec4 per row, b = group base, c = G, d = R, e = uniform weight flag, f = weight bits
@group(0) @binding(1) var<storage, read> U4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> P4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> USR: array<u32>;
@group(0) @binding(4) var<storage, read> POS: array<u32>;
@group(0) @binding(5) var<storage, read> NEG: array<u32>;
@group(0) @binding(6) var<storage, read> W: array<f32>;
@group(0) @binding(7) var<storage, read_write> DS: array<f32>;
@group(0) @binding(8) var<storage, read_write> NDS: array<f32>;
@group(0) @binding(9) var<storage, read_write> GSUM: array<f32>;
@group(0) @binding(10) var<storage, read_write> LOSS: array<f32>;
var<workgroup> part: array<f32, 4 * 16 * 12>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let sub: u32 = li.x / 16u;
  let lane: u32 = li.x % 16u;
  let g0: u32 = p.b + wg.x * 4u + sub;
  let live: bool = g0 < p.c;
  let g: u32 = select(0u, g0, live);
  let R: u32 = p.d;
  let u4 = U4[USR[g] * p.a + lane];
  let q4 = P4[POS[g] * p.a + lane];
  let base: u32 = sub * 16u * 12u + lane * 12u;
  part[base] = dot(u4, q4);
  for (var r: u32 = 0u; r < R; r = r + 1u) {
    part[base + 1u + r] = dot(u4, P4[NEG[g * R + r] * p.a + lane]);
  }
  workgroupBarrier();
  if (lane == 0u) {
    var pos_score: f32 = 0.0;
    for (var l: u32 = 0u; l < 16u; l = l + 1u) {
      pos_score = pos_score + part[sub * 16u * 12u + l * 12u];
    }
    var ds_sum: f32 = 0.0;
    var loss: f32 = 0.0;
    for (var r: u32 = 0u; r < R; r = r + 1u) {
      var neg_score: f32 = 0.0;
      for (var l: u32 = 0u; l < 16u; l = l + 1u) {
        neg_score = neg_score + part[sub * 16u * 12u + l * 12u + 1u + r];
      }
      let t: u32 = g * R + r;
      let s: f32 = pos_score - neg_score;
      let sig: f32 = 1.0 / (1.0 + exp(-s));
      // the single-section objective weights every triplet alike, so the
      // weight can arrive as a constant and cost no upload
      var wt: f32 = ff(p.f);
      if (p.e == 1u) { wt = W[t]; }
      let ds: f32 = (sig - 1.0) * wt;            // d/ds of -log sigmoid(s) * w
      ds_sum = ds_sum + ds;
      loss = loss + (-log(sig)) * wt;
      if (live) { DS[t] = ds; NDS[t] = -ds; }
    }
    if (live) { GSUM[g] = ds_sum; LOSS[g] = loss; }
  }
}
"""

# Counting sort, pass 1: how many edges land on each destination row. The
# host sort this replaces was 102 ms per T1 batch and 190 ms per P22 batch --
# three times the whole torch step -- because a batch is millions of triplets.
CNT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = edges, b = dst stride, c = grid stride
@group(0) @binding(1) var<storage, read_write> CN: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> DST: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    atomicAdd(&CN[DST[i / p.b]], 1u);
    i = i + p.c;
  }
}
"""

# Counting sort, pass 1b: the exclusive prefix over each 1024-row chunk, and
# the chunk's total. Reading the counts back for the host prefix sum cost a
# queue round trip (2.3 ms) on every list, four times a step.
SCAN1 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = rows
@group(0) @binding(1) var<storage, read> CN: array<u32>;
@group(0) @binding(2) var<storage, read_write> SD: array<u32>;
@group(0) @binding(3) var<storage, read_write> CT: array<u32>;
var<workgroup> buf: array<u32, 1024>;
var<workgroup> lane: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let base: u32 = wg.x * 1024u;
  for (var i: u32 = 0u; i < 16u; i = i + 1u) {
    let k: u32 = base + li.x * 16u + i;
    buf[li.x * 16u + i] = select(0u, CN[k], k < p.a);
  }
  workgroupBarrier();
  var acc: u32 = 0u;
  for (var i: u32 = 0u; i < 16u; i = i + 1u) {
    let v: u32 = buf[li.x * 16u + i];
    buf[li.x * 16u + i] = acc;
    acc = acc + v;
  }
  lane[li.x] = acc;
  workgroupBarrier();
  if (li.x == 0u) {
    var run: u32 = 0u;
    for (var i: u32 = 0u; i < 64u; i = i + 1u) {
      let v: u32 = lane[i];
      lane[i] = run;
      run = run + v;
    }
    CT[wg.x] = run;
  }
  workgroupBarrier();
  let off: u32 = lane[li.x];
  for (var i: u32 = 0u; i < 16u; i = i + 1u) {
    let k: u32 = base + li.x * 16u + i;
    if (k < p.a) { SD[k] = buf[li.x * 16u + i] + off; }
  }
}
"""

# Pass 1c: the chunk offsets. Fewer than 120 chunks for every tutorial graph,
# so one lane walks them.
SCAN2 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = chunk count
@group(0) @binding(1) var<storage, read> CT: array<u32>;
@group(0) @binding(2) var<storage, read_write> CO: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  if (li.x == 0u) {
    var run: u32 = 0u;
    for (var i: u32 = 0u; i < p.a; i = i + 1u) {
      let v: u32 = CT[i];
      CO[i] = run;
      run = run + v;
    }
  }
}
"""

# Pass 1d: add the chunk offset and finish the row ranges.
SCAN3 = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = rows, c = stride
@group(0) @binding(1) var<storage, read_write> SD: array<u32>;
@group(0) @binding(2) var<storage, read> CN: array<u32>;
@group(0) @binding(3) var<storage, read> CO: array<u32>;
@group(0) @binding(4) var<storage, read_write> ED: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var k: u32 = g.x;
  loop {
    if (k >= p.a) { break; }
    let v: u32 = SD[k] + CO[k / 1024u];
    SD[k] = v;
    ED[k] = v + CN[k];
    k = k + p.c;
  }
}
"""

# Counting sort, pass 2: place every edge at its row's cursor. ``ORD`` is the
# forward order -- the edge index that landed at each position -- which is what
# the weight permutation indexes with; the inverse would be a different array
# and only agree with it for involutions. Strides of ``R`` let a group-level
# array stand in for the expanded one.
SORT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = edges, c = stride, d = src stride, e = dst stride
@group(0) @binding(1) var<storage, read_write> CUR: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> DST: array<u32>;
@group(0) @binding(3) var<storage, read> SRC: array<u32>;
@group(0) @binding(4) var<storage, read_write> SRT: array<u32>;
@group(0) @binding(5) var<storage, read_write> ORD: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let slot: u32 = atomicAdd(&CUR[DST[i / p.e]], 1u);
    SRT[slot] = SRC[i / p.d];
    ORD[slot] = i;
    i = i + p.c;
  }
}
"""

# DST[i] = SRC[IDX[i]]: the per-triplet ds is produced group-major, the edge
# lists are destination-sorted, so the weights are permuted on the device.
PERM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = count, b = unused, c = grid stride
@group(0) @binding(1) var<storage, read> SRC: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<u32>;
@group(0) @binding(3) var<storage, read_write> DST: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    DST[i] = SRC[IDX[i]];
    i = i + p.c;
  }
}
"""

# The weighted ego L2 gradient: GR[row] += coef[row] * W[row], rows in chunks.
EGO = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = dim, b = block row base, c = block row end, d = coefficient offset
@group(0) @binding(1) var<storage, read> CO: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> GR: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let row: u32 = p.b + wg.x + wg.y * 65535u;
  if (row >= p.c) { return; }
  let co: f32 = CO[p.d + wg.x + wg.y * 65535u];
  var h: u32 = li.x;
  loop {
    if (h >= p.a) { break; }
    let o: u32 = row * p.a + h;
    GR[o] = GR[o] + co * W[o];
    h = h + 64u;
  }
}
"""

# core.ADAM's arithmetic with a grid stride: 8.3M embedding floats is 130k
# workgroups against the 65,535 cap.
ADAM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = lr, c = wd, d/e = bias, f = stride
@group(0) @binding(1) var<storage, read_write> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;
@group(0) @binding(4) var<storage, read> GR: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var o: u32 = g.x;
  loop {
    if (o >= p.a) { break; }
    let lr = ff(p.b);
    let gr = GR[o] + ff(p.c) * W[o];
    let m = 0.9 * M[o] + 0.1 * gr;
    let v = 0.999 * V[o] + 0.001 * gr * gr;
    M[o] = m;
    V[o] = v;
    W[o] = W[o] - lr * (m / ff(p.d)) / (sqrt(v / ff(p.e)) + 1e-8);
    o = o + p.f;
  }
}
"""
