"""SEAREG's two-layer LightGCN and its sampled, grouped BPR.

Upstream, read from ``seareg/``:

* ``model.py:LightGCN.propagate`` -- two sparse matmuls over the
  symmetric-normalised spot/peak block adjacency, plus two additive terms:
  ``u += r_spatial * S u`` on the spot half and ``p += r_dna * (D [p; k])`` on
  the peak half, where ``S`` is the spatial graph, ``D`` the peak/motif block
  adjacency of the motif matrix and ``k`` the motif table. There are no
  weights, no activations and no norm layers: the parameters are three
  embedding tables, so the backward is the same matmuls in the transposed
  order.
* ``loss.py:_edge_sums`` -- the sampler lays triplets out group-major, ``pn_r``
  triplets sharing one (user, positive) pair; the loss sums
  ``-log sigmoid(<u, p+> - <u, p->) * w`` plus the weighted ego L2 on the
  *initial* tables and a motif-degree-weighted L2 on the motif table.
* ``train.py`` -- Adam on all three tables, global gradient clip 0.5, and
  ``clip_motif_rows`` after the step.
* ``_cuda_scoring.py`` -- the fused Triton kernel the tutorial run uses. It is
  the bar for the scoring kernel here, and it needs
  ``torch.are_deterministic_algorithms_enabled()`` to be false because its peak
  gradients are float atomics.

What is different here, and why. The four BPR gradients are not four scatter
kernels: each is a weighted sum over rows,

    dp-  += -ds_t        * u[user_t]
    dp+  += (sum_r ds_r) * u[user_g]
    du   += (sum_r ds_r) * p[pos_g]  -  sum_r ds_t * p[neg_t]

so they are four sparse matmuls over edge lists of the triplets themselves,
through the same kernel as the forward propagation. That kernel owns each
destination row in exactly one workgroup, so no float atomics are needed and a
run repeats bit for bit -- unlike the Triton path, whose peak gradients are
atomics. The gradient clip is a two-pass sum of squares on the device; nothing
but the final embedding export is read back.

Not covered yet: the multislice model (``multislice/``) and the
streamed/checkpointed loss backends. They are different passes, not different
arithmetic.

Measured at P22 tutorial scale (32.8M positives, 6M triplets per epoch, d=64):
see ``tools/bpr_bench.py`` for the standalone numbers and
``tests/check_seareg.py`` for the diff test against float64 numpy.
"""
from contextlib import contextmanager

import numpy as np

from statools.kernels.core import U, fbits

HDR = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }
"""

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

# Pass 1 of the global gradient norm: one workgroup per slot, tree-reduced sum
# of squares into PART[p.b + wg.x].
SQSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = part offset, c = grid stride
@group(0) @binding(1) var<storage, read> GR: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var o: u32 = wg.x * 64u + li.x;
  var acc: f32 = 0.0;
  loop {
    if (o >= p.a) { break; }
    acc = acc + GR[o] * GR[o];
    o = o + p.c;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) { PART[p.b + wg.x] = red[0]; }
}
"""

# Pass 2: one workgroup folds PART into the clip scale, min(1, c / ||g||).
# Done on the device so a step costs no readback.
CLIP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = partial count, c = clip value bits
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> SC: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.a) { break; }
    acc = acc + PART[i];
    i = i + 64u;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) {
    let c = ff(p.c);
    // c <= 0 disables the clip rather than zeroing the gradient
    SC[0] = select(1.0, min(1.0, c / sqrt(max(red[0], 1e-24))), c > 0.0);
  }
}
"""

# W[i] *= SC[0]
SCALE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, c = grid stride
@group(0) @binding(1) var<storage, read> SC: array<f32>;
@group(0) @binding(2) var<storage, read_write> W: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    W[i] = W[i] * SC[0];
    i = i + p.c;
  }
}
"""

# Plain partial sums (the loss is a sum of per-group losses, not of squares):
# PART[p.b + wg] over a strided window.
PSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = part offset, c = stride
@group(0) @binding(1) var<storage, read> IN: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var o: u32 = wg.x * 64u + li.x;
  var acc: f32 = 0.0;
  loop {
    if (o >= p.a) { break; }
    acc = acc + IN[o];
    o = o + p.c;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) { PART[p.b + wg.x] = red[0]; }
}
"""

FSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = partial count
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.a) { break; }
    acc = acc + PART[i];
    i = i + 64u;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) { OUT[0] = red[0]; }
}
"""

# model.clip_motif_rows, on the device: the limit is a function of the mean row
# norm, so reading the table back cost a sync every step.
RNORM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = dim, b = row base, c = rows
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read_write> RN: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let row: u32 = p.b + wg.x + wg.y * 65535u;
  if (row >= p.c) { return; }
  var acc: f32 = 0.0;
  var h: u32 = li.x;
  loop {
    if (h >= p.a) { break; }
    let v = K[row * p.a + h];
    acc = acc + v * v;
    h = h + 64u;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) { RN[row] = sqrt(red[0]); }
}
"""

CAPLIM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = rows, c = factor bits, d = floor bits
@group(0) @binding(1) var<storage, read> RN: array<f32>;
@group(0) @binding(2) var<storage, read_write> LIM: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.a) { break; }
    acc = acc + RN[i];
    i = i + 64u;
  }
  red[li.x] = acc;
  workgroupBarrier();
  var s: u32 = 32u;
  loop {
    if (s == 0u) { break; }
    if (li.x < s) { red[li.x] = red[li.x] + red[li.x + s]; }
    workgroupBarrier();
    s = s / 2u;
  }
  if (li.x == 0u) { LIM[0] = max(red[0] / f32(p.a) * ff(p.c), ff(p.d)); }
}
"""

KCAP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = dim, c = stride
@group(0) @binding(1) var<storage, read> RN: array<f32>;
@group(0) @binding(2) var<storage, read> LIM: array<f32>;
@group(0) @binding(3) var<storage, read_write> K: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let row: u32 = i / p.b;
    let rn: f32 = RN[row];
    if (rn > LIM[0]) { K[i] = K[i] * (LIM[0] / max(rn, 1e-8)); }
    i = i + p.c;
  }
}
"""

ROWMUL = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = dim, b = len, c = grid stride
@group(0) @binding(1) var<storage, read> SC: array<f32>;
@group(0) @binding(2) var<storage, read> IN: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.b) { break; }
    OUT[i] = SC[i / p.a] * IN[i];
    i = i + p.c;
  }
}
"""

ROWLIN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = dim, b = len, c = grid stride
@group(0) @binding(1) var<storage, read> WA: array<f32>;
@group(0) @binding(2) var<storage, read> WB: array<f32>;
@group(0) @binding(3) var<storage, read> A: array<f32>;
@group(0) @binding(4) var<storage, read> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.b) { break; }
    let row: u32 = i / p.a;
    OUT[i] = WA[row] * A[i] + WB[row] * B[i];
    i = i + p.c;
  }
}
"""

RECIP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = grid stride, e = floor bits
@group(0) @binding(1) var<storage, read> IN: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    OUT[i] = 1.0 / max(IN[i], ff(p.e));
    i = i + p.b;
  }
}
"""

COEFC = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a = len, b = grid stride, c/d = multipliers, e/f = source offsets
@group(0) @binding(1) var<storage, read> C1: array<u32>;
@group(0) @binding(2) var<storage, read> C2: array<u32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    OUT[i] = ff(p.c) * f32(C1[p.e + i]) + ff(p.d) * f32(C2[p.f + i]);
    i = i + p.b;
  }
}
"""

SHADERS = {"sr_spmm": SPMM, "sr_copy": COPY, "sr_add": ADD, "sr_zero": ZERO,
           "sr_cnt": CNT, "sr_sort": SORT,
           "sr_scan1": SCAN1, "sr_scan2": SCAN2, "sr_scan3": SCAN3,
           "sr_score": SCORE, "sr_perm": PERM, "sr_ego": EGO, "sr_adam": ADAM,
           "sr_sq": SQSUM, "sr_clip": CLIP, "sr_scale": SCALE,
           "sr_psum": PSUM, "sr_fsum": FSUM, "sr_rnorm": RNORM,
           "sr_caplim": CAPLIM, "sr_kcap": KCAP, "sr_coefc": COEFC,
           "sr_rowmul": ROWMUL, "sr_rowlin": ROWLIN, "sr_recip": RECIP}


def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


def _ranges(dst, rows):
    """Destination-sorted order and the [start, end) range of every row."""
    order = np.argsort(dst, kind="stable")
    sorted_dst = dst[order]
    r = np.arange(rows, dtype=np.uint32)
    sd = np.searchsorted(sorted_dst, r, "left").astype(np.uint32)
    ed = np.searchsorted(sorted_dst, r, "right").astype(np.uint32)
    return order.astype(np.uint32), sd, ed


def _rows_grid(rows):
    """(x, y) workgroups for a one-workgroup-per-row pass past the 65,535 cap."""
    rows = int(rows)
    return (min(rows, 65535), (rows + 65534) // 65535)


def _grid(length, per_group=64):
    """(workgroups, stride) for a grid-striding pass."""
    groups = min(65535, (int(length) + per_group - 1) // per_group)
    return groups, groups * per_group


class _CSR:
    """A directed edge list in destination order, with its per-row ranges."""

    def __init__(self, dev, src, dst, rows, tag):
        order, sd, ed = _ranges(np.asarray(dst, np.uint32), rows)
        self.rows, self.edges, self.order = rows, int(np.asarray(src).size), order
        self.src = f"{tag}_src"
        self.sd, self.ed = f"{tag}_sd", f"{tag}_ed"
        dev.register({self.src: dev.up(np.asarray(src, np.uint32)[order]),
                      self.sd: dev.up(sd), self.ed: dev.up(ed)})


def _ensure(dev, sizes, name, count, dtype=np.float32):
    """Allocate ``name`` with room to spare, and never shrink it.

    The allocation is *uninitialised*: every buffer ``_ensure`` hands out is
    fully written before it is read (a pass writes it, or ``_replace`` follows
    at once), and zero-filling a resident batch's ordering buffers cost more
    than the sort it feeds -- 32 allocations of ``create_buffer_with_data``
    filled 120 MB from the host and turned a 3 ms batch build into 150 ms.

    Shards differ by a few edges from each other, so exact-size matching
    re-allocated the four multi-megabyte ordering buffers on every step -- a
    shard per step means a new size pretty much every time.
    """
    need = int(count) * np.dtype(dtype).itemsize
    if name in dev.names and sizes.get(name, 0) >= need:
        return
    cap = int(int(count) * 1.25) + 64
    dev.register({name: dev.buf_empty(cap, dtype)})
    sizes[name] = cap * np.dtype(dtype).itemsize


def _replace(dev, sizes, name, arr):
    """Upload into the existing buffer, allocating once when it does not fit."""
    arr = np.ascontiguousarray(arr)
    _ensure(dev, sizes, name, arr.size, arr.dtype)
    dev.dev.queue.write_buffer(dev.get(name), 0, arr.tobytes())


def _read_u32(dev, name, shape):
    """Read a buffer as u32: ``dev.read`` reinterprets the bytes as f32."""
    raw = dev.dev.queue.read_buffer(dev.get(name), 0, int(np.prod(shape)) * 4)
    return np.frombuffer(raw, np.uint32).reshape(shape).copy()


class _Rec:
    """One command buffer for a whole phase.

    At tutorial scale a submit costs about 0.45 ms and a step issues dozens of
    them, so the dispatch count, not the arithmetic, sets the step time: 100
    dispatches in one submit measured 1.1 ms, the same 100 submitted one by one
    10.7 ms. Two dispatches of the same (pipeline, buffers) pair inside one
    buffer are the one thing this cannot express -- the uniform is written at
    record time, so both would read the later value -- and the chunked passes
    keep their own submits for exactly that reason.
    """

    def __init__(self, dev):
        self.dev = dev
        self.enc = dev.create_command_encoder()
        self.cp = dev.pass_(self.enc)

    def op(self, name, bufs, uni, groups):
        self.dev.dispatch(self.cp, name, bufs, uni, groups)

    def end(self):
        self.cp.end()
        self.dev.submit(self.enc)


class _Graph:
    """A normalised block adjacency: its CSR and its per-edge values."""

    def __init__(self, dev, src, dst, att, rows, tag):
        self.csr = _CSR(dev, src, dst, rows, tag)
        self.att = f"{tag}_att"
        dev.register({self.att: dev.up(
            np.asarray(att, np.float32)[self.csr.order])})


class _Sorted:
    """The buffer names of one device-sorted edge list."""

    def __init__(self, src, sd, ed, order):
        self.src, self.sd, self.ed, self.order = src, sd, ed, order


def _batch_bytes(groups, triplets):
    """What one resident batch costs: its three inputs and its four orders.

    ``usr``/``pos`` (groups) and ``neg`` (triplets) at 4 bytes; every order
    keeps its sorted index and its permutation (4 bytes each), over ``triplets``
    for the two negative lists and over ``groups`` for the two positive ones.
    The per-step scratch -- ``ds``/``nds``, the sorted weights, the four
    ``*_out`` gradients -- is shared by the kernel, not owned per batch: only
    one batch is active at a time, and it was half of the per-shard cost.
    """
    return 4 * (2 * groups + triplets) + 8 * 2 * (groups + triplets)


class _Batch:
    """One sampler batch: its arrays, its four orders, and their buffer names.

    Every buffer carries the batch's own number, so bind groups built for one
    shard are never read by another's pass. The scratch batch (number 0) is
    overwritten in place and is the only one ``_ensure``'s high-water rule
    applies to.
    """

    def __init__(self, light, bid):
        self.bid = int(bid)
        self.groups = self.triplets = self.R = 0
        self.weight, self.per_triplet = np.float32(0.0), False
        self.passes = {}
        for name in ("usr", "pos", "neg", "w", "cu_cnt", "cp1_cnt", "cp2_cnt"):
            setattr(self, name, self.prefix(name))

    def prefix(self, name):
        return f"sb{self.bid}_{name}"

    def att(self, tag):
        return f"sr_{tag}_att"          # per-step scratch: one batch is active

    def out(self, tag):
        return f"sr_{tag}_out"

    def bytes(self):
        return _batch_bytes(self.groups, self.triplets)

    def names(self):
        """Every buffer this batch owns, so eviction can free it."""
        base = [getattr(self, n) for n in
                ("usr", "pos", "neg", "w", "cu_cnt", "cp1_cnt", "cp2_cnt")]
        for tag in self.passes:
            base += [self.prefix(f"{tag}_{k}") for k in ("srt", "ord", "sd", "ed")]
        return base


class LightGCN:
    """Two layers over one fixed block adjacency, sampled grouped BPR, Adam.

    ``set_bpr`` takes the sampler's group-major arrays (``usr``/``pos`` per
    group; ``neg``/``w`` per triplet) and builds the four destination-sorted
    edge lists once. Upstream refreshes negatives every ``negative_refresh``
    epochs, so the sort cost belongs there, not on every step.

    ``set_spatial`` and ``set_dna`` add the two optional terms of upstream's
    ``propagate``; ``set_kmer`` is the motif table they read and write, which
    also carries its own degree-weighted L2 and Adam state.
    """

    def __init__(self, dev, n_spot, n_peak, dim=64, seed=0, n_kmer=0,
                 batch_budget_mb=4096):
        self.dev, self.n_spot, self.n_peak, self.dim = dev, n_spot, n_peak, dim
        self.n_kmer = int(n_kmer)
        self.n = n_spot + n_peak
        attach(dev)
        rng = np.random.default_rng(seed)
        bound = np.sqrt(6.0 / (self.n + dim))       # nn.init.xavier_uniform_
        self.emb = rng.uniform(-bound, bound, (self.n, dim)).astype(np.float32)
        bufs = {
            "sr_emb": dev.up(self.emb), "sr_grad": dev.buf((self.n, dim)),
            "sr_m": dev.buf((self.n, dim)), "sr_v": dev.buf((self.n, dim)),
            "sr_x1": dev.buf((self.n, dim)), "sr_x2": dev.buf((self.n, dim)),
            "sr_uout": dev.buf((n_spot, dim)), "sr_pout": dev.buf((n_peak, dim)),
            "sr_demb": dev.buf((self.n, dim)), "sr_t": dev.buf((self.n, dim)),
            "sr_g0": dev.buf((self.n, dim)),
            "sr_sc": dev.buf((1,)),
            "sr_sum": dev.buf((1,)),
            "sr_sumacc": dev.buf((1,)),
            "sr_lim": dev.buf((1,)),
            "sr_part": dev.buf((2 * 65535,)),
        }
        if self.n_kmer:
            kb = np.sqrt(6.0 / (self.n_kmer + dim))
            self.kmer = rng.uniform(-kb, kb, (self.n_kmer, dim)).astype(np.float32)
            bufs.update({
                "sr_kmer": dev.up(self.kmer), "sr_kgrad": dev.buf((self.n_kmer, dim)),
                "sr_km": dev.buf((self.n_kmer, dim)), "sr_kv": dev.buf((self.n_kmer, dim)),
                "sr_pk0": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_pk1": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_d1out": dev.buf((n_peak + self.n_kmer, dim)),
                "sr_rn": dev.buf((self.n_kmer,)),
                # upstream's k1 = (D [p0; k0])_motif and kout = k1 + k2: the
                # two propagation outputs the peak block produces for the
                # motif table. kout is what the motif-activity readout exports.
                "sr_k1": dev.buf((self.n_kmer, dim)),
                "sr_kout": dev.buf((self.n_kmer, dim)),
            })
        dev.register(bufs)
        self.t = 0
        self._r = None
        self._sizes = {}
        self._has_ego = False
        self._ego_decay = None
        self.spatial = None
        self.dna = None
        self.gated = False
        # resident batches, least recently used first; ``budget`` in bytes
        self.budget = int(batch_budget_mb) * 2 ** 20
        self._batches, self._order, self._bytes, self._next_id = {}, [], 0, 1
        self._scratch = _Batch(self, 0)
        self.b = self._scratch

    groups = property(lambda self: self.b.groups)
    triplets = property(lambda self: self.b.triplets)
    R = property(lambda self: self.b.R)

    # ---------------------------------------------------------------- graph
    def set_graph(self, src, dst, att):
        """The symmetric block adjacency, normalised by the caller."""
        self.use_graph(self.prepare_graph(src, dst, att, "sr_g"))

    def prepare_graph(self, src, dst, att, tag):
        """Build one block adjacency's device state; hold it and pass it later.

        The sampler hands every step the graph of its shard, and a shard's graph
        is fixed for a whole ``reshard_every`` window, so preparing it once is
        the difference between an ordering cost per step and one per window.
        """
        return _Graph(self.dev, src, dst, att, self.n, tag)

    def use_graph(self, graph):
        self.graph = graph

    def release_graph(self, graph):
        """Free a prepared graph: its buffers and the bind groups built on them.

        A sampler that reshards every hundred epochs hands over sixty new shard
        graphs per window; keeping the old window's would grow without bound,
        and dropping the objects alone frees nothing -- the bind groups hold the
        buffers alive.
        """
        names = (graph.csr.src, graph.csr.sd, graph.csr.ed, graph.att)
        gone = set()
        for name in names:
            buf = self.dev.names.pop(name, None)
            if buf is not None:
                gone.add(id(buf))
        if gone:
            for key in [k for k in self.dev._slot if gone.intersection(k[1])]:
                self.dev._slot.pop(key)
        if getattr(self, "graph", None) is graph:
            self.graph = None

    def set_spatial(self, src, dst, att, att_unscaled=None):
        """The normalised spot graph, already scaled by ``r_spatial``.

        ``att_unscaled`` is the same graph without ``r_spatial``: the depth
        gate's neighbourhood mean divides by a sum of the graph's own weights,
        so it must not carry the radius. Passing it is what makes ``set_gate``
        usable; without it the gate falls back to the scaled weights.
        """
        self.spatial = _CSR(self.dev, src, dst, self.n_spot, "sr_s")
        a = np.asarray(att, np.float32)[self.spatial.order]
        self.dev.register({
            "sr_s_att": self.dev.up(a),
            "sr_s_att1": self.dev.up(a if att_unscaled is None else
                                     np.asarray(att_unscaled, np.float32)
                                     [self.spatial.order]),
            "sr_sout": self.dev.buf((self.n_spot, self.dim))})

    def set_gate(self, gate, coefficient, eps=1e-8):
        """Install the adaptive depth gate's per-spot coefficients.

        ``gate`` is ``g`` (how much of a spot's own first-layer message is
        untrusted) and ``coefficient`` is the receiver weight the learned
        gate ends up multiplying ``clean - u1`` by: protection, coherence gain
        and the microgain budget all fold into it upstream. The forward then
        replaces ``u1`` with ``u1 + c * (S(u1*(1-g)) / max(S(1-g), eps) - u1)``
        and the backward differentiates that row-wise mean.

        The reciprocal normaliser depends only on ``g`` and the graph, so it is
        built here, once per refresh, rather than read back per step.
        """
        ns, d = self.n_spot, self.dim
        if self.spatial is None:
            raise ValueError("set_spatial must come before set_gate")
        g = np.asarray(gate, np.float32).reshape(-1)
        c = np.asarray(coefficient, np.float32).reshape(-1)
        if g.size != ns or c.size != ns:
            raise ValueError(f"gate needs one coefficient per spot ({ns})")
        w = np.float32(1.0) - g
        self.dev.register({
            "sr_gw": self.dev.up(w), "sr_gcoef": self.dev.up(c),
            "sr_gomc": self.dev.up(np.float32(1.0) - c),
            "sr_gden": self.dev.buf((ns,)), "sr_gcinv": self.dev.buf((ns,)),
            "sr_gcc": self.dev.buf((ns,)),
            "sr_gy": self.dev.buf((ns, d)), "sr_gx": self.dev.buf((ns, d)),
            "sr_gz": self.dev.buf((ns, d)), "sr_gfx": self.dev.buf((ns, d)),
            "sr_gfnum": self.dev.buf((ns, d))})
        self.gated = True
        self._gate_eps = float(eps)
        with self.batched():
            self._spmm("sr_s_att1", self.spatial, "sr_gw", "sr_gden", ns, dim=1)
            groups, stride = _grid(ns)
            self._run("sr_recip", ["sr_gden", "sr_gcinv"],
                      U(ns, stride, 0, 0, fbits(self._gate_eps)), groups)
            # the receiver-side weight of the corrected mean: c / max(den, eps)
            self._run("sr_rowmul", ["sr_gcinv", "sr_gcoef", "sr_gcc"],
                      U(1, ns, stride), groups)

    def clear_gate(self):
        """Back to the plain two-layer propagation."""
        self.gated = False

    def set_dna(self, src, dst, att, rd=1.0):
        """The normalised peak/motif block adjacency, and upstream's ``r_dna``.

        ``att`` is ``D`` unscaled. ``propagate`` applies ``r_dna`` to the
        *peak* half of ``D x`` only -- upstream's ``p1 = p1 + r_dna * p1d``
        next to ``k1 = split(...)[1]`` -- so the motif half, and the motif
        table's gradient, stay unweighted. Folding ``r_dna`` into the
        adjacency (which this did) squares it on the second pass and scales
        the motif gradient by it.
        """
        if not self.n_kmer:
            raise ValueError("the DNA graph needs the motif table (n_kmer > 0)")
        self.rd = float(rd)
        self.dna = _CSR(self.dev, src, dst, self.n_peak + self.n_kmer, "sr_d")
        self.dev.register({
            "sr_d_att": self.dev.up(
                np.asarray(att, np.float32)[self.dna.order]),
            # row weights the propagate/backward passes apply to the peak half
            "sr_rdv": self.dev.up(np.full(
                self.n_peak + self.n_kmer, self.rd, np.float32)),
            "sr_rdp": self.dev.up(np.full(self.n_peak, self.rd, np.float32)),
        })

    # ----------------------------------------------------------- primitives
    @contextmanager
    def batched(self):
        """Record the whole phase into one command buffer, if not already in one."""
        outer = self._r is not None
        if not outer:
            self._r = _Rec(self.dev)
        try:
            yield
        finally:
            if not outer and self._r is not None:
                r, self._r = self._r, None
                r.end()

    def _restart(self):
        """Close the open recorder and start another: a pass that needs two
        uniforms on one buffer cannot share a command buffer with itself."""
        r, self._r = self._r, None
        if r is not None:
            r.end()
        self._r = _Rec(self.dev)

    def _run(self, name, bufs, uni, groups):
        if self._r is not None:
            self._r.op(name, bufs, uni, groups)
            return
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        self.dev.dispatch(cp, name, bufs, uni, groups)
        cp.end()
        self.dev.submit(enc)

    def _spmm(self, att, csr, xp, out, rows, dim=None, add=False):
        """One workgroup per destination row, two grid dimensions past 65,535."""
        self._run("sr_spmm", [att, xp, csr.src, csr.sd, csr.ed, out],
                  U(dim or self.dim, 0, rows, 1 if add else 0), _rows_grid(rows))

    def _copy(self, src, dst, length, dst_off=0, src_off=0):
        groups, stride = _grid(length)
        self._run("sr_copy", [src, dst], U(length, dst_off, stride, src_off), groups)

    def _add(self, src, dst, length, dst_off=0, src_off=0):
        groups, stride = _grid(length)
        self._run("sr_add", [src, dst], U(length, dst_off, stride, src_off), groups)

    def _rowscale(self, sc, src, dst, length, dim=None):
        """``dst[i] = sc[i // dim] * src[i]`` over ``length`` elements."""
        groups, stride = _grid(length)
        self._run("sr_rowmul", [sc, src, dst],
                  U(dim or self.dim, length, stride), groups)

    def _rowlin(self, wa, wb, a, b, dst, length, dim=None):
        """``dst[i] = wa[row]*a[i] + wb[row]*b[i]``."""
        groups, stride = _grid(length)
        self._run("sr_rowlin", [wa, wb, a, b, dst],
                  U(dim or self.dim, length, stride), groups)

    def _zero(self, name, length, off=0):
        groups, stride = _grid(length)
        self._run("sr_zero", [name], U(length, off, stride), groups)

    def propagate(self):
        """``model.py:propagate`` for two layers, with the two optional terms."""
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        self._spmm(self.graph.att, self.graph.csr, "sr_emb", "sr_x1", self.n)
        if self.gated:
            # u1 <- (1-c) u1 + c * clean, clean the gate-trusted part of the
            # spot's neighbourhood, taken before the radius term below
            self._rowscale("sr_gw", "sr_x1", "sr_gfx", ns * d)
            self._spmm("sr_s_att1", self.spatial, "sr_gfx", "sr_gfnum", ns)
            self._rowscale("sr_gcinv", "sr_gfnum", "sr_gfx", ns * d)
            self._rowlin("sr_gomc", "sr_gcoef", "sr_x1", "sr_gfx", "sr_gz", ns * d)
            self._copy("sr_gz", "sr_x1", ns * d)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_emb", "sr_sout", ns)
            self._add("sr_sout", "sr_x1", ns * d, dst_off=0)
        if self.dna is not None:
            self._copy("sr_emb", "sr_pk0", npx * d, src_off=ns * d)
            self._copy("sr_kmer", "sr_pk0", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk0", "sr_d1out", npx + nm)
            # p1 += r_dna * (D [p0; k0])_peak, and the motif rows here are
            # k1 = (D [p0; k0])_motif unscaled: upstream hands them to the
            # second pass and to kout without r_dna.
            self._rowscale("sr_rdp", "sr_d1out", "sr_pk1", npx * d)
            self._add("sr_pk1", "sr_x1", npx * d, dst_off=ns * d)
            self._copy("sr_d1out", "sr_k1", nm * d, src_off=npx * d)
        self._spmm(self.graph.att, self.graph.csr, "sr_x1", "sr_x2", self.n)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_x1", "sr_sout", ns)
            self._add("sr_sout", "sr_x2", ns * d, dst_off=0)
        if self.dna is not None:
            self._copy("sr_x1", "sr_pk1", npx * d, src_off=ns * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._rowscale("sr_rdp", "sr_d1out", "sr_pk1", npx * d)
            self._add("sr_pk1", "sr_x2", npx * d, dst_off=ns * d)
            # kout = k1 + (D [p1; k1])_motif, both unscaled (model.py:47-53)
            self._copy("sr_k1", "sr_kout", nm * d)
            self._add("sr_d1out", "sr_kout", nm * d, src_off=npx * d)
        self._add("sr_x1", "sr_x2", self.n * d)
        self._copy("sr_x2", "sr_uout", ns * d)
        self._copy("sr_x2", "sr_pout", npx * d, src_off=ns * d)

    def peak_embedding(self):
        """The propagated peak table (``pout``), ``(n_peak, dim)``.

        ``forward``/``propagate`` writes it beside ``uout`` and it is export-only
        there; the downstream regional contrast reads it the way the motif table
        is read, from the state the last ``propagate`` left.
        """
        return self.dev.read("sr_pout", (self.n_peak, self.dim)).copy()

    def motif_embedding(self):
        """``kout = k1 + k2``: upstream's propagated motif table.

        ``propagate`` computes it on every call; it is export-only (no loss
        term reads it), so ``backward`` does not treat it as an output. Same
        shape as the motif table: ``(n_motif, dim)``.
        """
        if not self.n_kmer:
            raise ValueError("the motif embedding needs the motif table")
        return self.dev.read("sr_kout", (self.n_kmer, self.dim)).copy()

    # ------------------------------------------------------------------ loss
    def set_bpr(self, usr, pos, neg, w=None, weight=None):
        """Load one sampler batch into the scratch slot and order its edge lists.

        ``usr``/``pos`` are per group and ``neg`` per triplet (``pn_r`` triplets
        share one group). ``weight`` is the single value every triplet carries
        (the objective's ``1/T``); ``w`` is a per-triplet array, which the
        checks use. Both orderings are counting sorts on the device: sorting
        millions of triplets on the host cost more than the whole step.

        A training loop that revisits the same shards should call ``batch``
        instead, which keeps each shard resident and skips the upload.
        """
        self._fill(self._scratch, usr, pos, neg, w, weight)

    def batch(self, slot, usr, pos, neg, weight):
        """Make ``slot``'s batch active, uploading and ordering only on a miss.

        ``slot`` must determine the arrays: upstream hands the same shard back
        for every epoch of a negative-refresh window, and re-uploading three
        multi-megabyte index arrays per step is then the largest single cost in
        the step (26 MB measured 7.5--12 ms through the staging path, against
        ~1 ms per edge list for the sort it feeds). Eviction is
        least-recently-used within ``budget``.
        """
        hit = self._batches.get(slot)
        if (hit is not None and hit.groups == int(np.asarray(usr).size)
                and hit.triplets == int(np.asarray(neg).size)):
            self.b = hit
            self._order.remove(slot)
            self._order.append(slot)
            return hit
        if hit is not None:
            self._batches.pop(slot)
            self._order.remove(slot)
            self._bytes -= hit.bytes()
            self._release(hit)
        need = _batch_bytes(int(np.asarray(usr).size), int(np.asarray(neg).size))
        while self._order and self._bytes + need > self.budget:
            old = self._batches.pop(self._order.pop(0))
            self._bytes -= old.bytes()
            self._release(old)
        fresh = _Batch(self, self._next_id)
        self._next_id += 1
        self._batches[slot] = fresh
        self._fill(fresh, usr, pos, neg, None, weight)
        self._order.append(slot)
        self._bytes += fresh.bytes()
        return fresh

    def _release(self, b):
        """Free an evicted batch: its names, its size records, its bind groups.

        Dropping the ``_Batch`` alone frees nothing -- ``dev.names`` holds the
        buffers and ``dev._slot`` holds a bind group per dispatch built from
        them, and a bind group keeps its buffers alive. Eviction that leaks is
        worse than no cache: it runs the card out of memory instead of the pool.
        """
        gone = set()
        for name in b.names():
            buf = self.dev.names.pop(name, None)
            self._sizes.pop(name, None)
            if buf is not None:
                gone.add(id(buf))
        if gone:
            for key in [k for k in self.dev._slot if gone.intersection(k[1])]:
                self.dev._slot.pop(key)

    def _fill(self, b, usr, pos, neg, w, weight):
        """Upload one batch's arrays and (re)order its four edge lists."""
        dev, sizes = self.dev, self._sizes
        usr = np.asarray(usr, np.uint32)
        pos = np.asarray(pos, np.uint32)
        neg = np.asarray(neg, np.uint32)
        b.groups, b.triplets = int(usr.size), int(neg.size)
        b.R = b.triplets // b.groups
        if b.triplets != b.groups * b.R:
            raise ValueError("triplets must be whole groups of pn_r")
        if weight is None and w is None:
            raise ValueError("set_bpr needs either a uniform weight or a per-triplet array")
        _replace(dev, sizes, b.usr, usr)
        _replace(dev, sizes, b.pos, pos)
        _replace(dev, sizes, b.neg, neg)
        _replace(dev, sizes, b.w, np.zeros(1, np.float32) if w is None
                 else np.asarray(w, np.float32))
        for name, n in (("sr_ds", b.triplets), ("sr_nds", b.triplets),
                        ("sr_gsum", b.groups), ("sr_loss", b.groups)):
            _ensure(dev, sizes, name, n)
        # per batch, not per kernel: shards differ in triplet count, so the
        # objective's 1/T differs too, and a cache hit must not inherit another
        # shard's weight (that was a 1.3e-3 loss offset on every cached epoch)
        b.weight = np.float32(0.0 if weight is None else weight)
        b.per_triplet = w is not None
        self.b = b
        # buffer names, not arrays: the three batch arrays are uploaded once
        spec = {
            # tag:  (dst name, dst stride, src name, src stride, edges, rows, weights)
            "dpneg": (b.neg, 1, b.usr, b.R, b.triplets, self.n_peak, "sr_nds"),
            "dppos": (b.pos, 1, b.usr, 1, b.groups, self.n_peak, "sr_gsum"),
            "dupos": (b.usr, 1, b.pos, 1, b.groups, self.n_spot, "sr_gsum"),
            "duneg": (b.usr, b.R, b.neg, 1, b.triplets, self.n_spot, "sr_nds"),
        }
        # the ego L2 reads one weight per node, which is a count of the edges
        # that node appears in; counting them here keeps the three host
        # bincounts (29 ms a shard at tutorial scale) off the refresh path
        for name, n in ((b.cu_cnt, self.n_spot), (b.cp1_cnt, self.n_peak),
                        (b.cp2_cnt, self.n_peak)):
            _ensure(dev, sizes, name, n, np.uint32)
        gs, stride = _grid(b.groups)
        with self.batched():
            for name, n in ((b.cu_cnt, self.n_spot), (b.cp1_cnt, self.n_peak),
                            (b.cp2_cnt, self.n_peak)):
                self._zero(name, n)
            self._run("sr_cnt", [b.cu_cnt, b.usr], U(b.groups, 1, stride), gs)
            self._run("sr_cnt", [b.cp1_cnt, b.pos], U(b.groups, 1, stride), gs)
            ts, tstride = _grid(b.triplets)
            self._run("sr_cnt", [b.cp2_cnt, b.neg], U(b.triplets, 1, tstride), ts)
        b.passes = {}
        for tag, (dst, ds_, src, ss, n_e, rows, wname) in spec.items():
            sorted_ = self._device_sorted(dst, ds_, src, ss, n_e, rows,
                                          b.prefix(tag))
            _ensure(dev, sizes, b.att(tag), n_e)
            _ensure(dev, sizes, b.out(tag), rows * self.dim)
            b.passes[tag] = (sorted_, wname, rows, n_e)
        return b

    def _device_sorted(self, dst, dst_stride, src, src_stride, n_edges, rows, prefix):
        """Counting-sort one edge list into destination order, all on the device.

        Count, prefix sum, chunk offsets and the scatter go into one command
        buffer: the host-side sort this replaces was 102 ms at the T1 batch size
        and 190 ms at P22's, and reading the counts back for a host prefix sum
        was a queue round trip per list.
        """
        dev = self.dev
        sizes = self._sizes
        # the order and its row ranges belong to the batch; the counters that
        # build it are one sort's scratch and are shared by every batch
        names = {k: f"{prefix}_{k}" for k in ("srt", "ord", "sd", "ed")}
        names.update({k: f"sr_ord_{k}" for k in ("cnt", "cur", "ct", "co")})
        chunks = (rows + 1023) // 1024
        for key, n in (("cnt", rows), ("cur", rows), ("srt", n_edges),
                       ("ord", n_edges), ("sd", rows), ("ed", rows),
                       ("ct", chunks), ("co", chunks)):
            _ensure(dev, sizes, names[key], n, np.uint32)
        groups, stride = _grid(n_edges)
        chunks = (rows + 1023) // 1024
        with self.batched():
            self._zero(names["cnt"], rows)
            self._run("sr_cnt", [names["cnt"], dst],
                      U(n_edges, dst_stride, stride), groups)
            self._run("sr_scan1", [names["cnt"], names["sd"], names["ct"]],
                      U(rows, 0, 0), chunks)
            self._run("sr_scan2", [names["ct"], names["co"]], U(chunks, 0, 0), 1)
            self._run("sr_scan3", [names["sd"], names["cnt"], names["co"], names["ed"]],
                      U(rows, 0, stride), _grid(rows)[0])
            self._copy(names["sd"], names["cur"], rows)
            self._run("sr_sort",
                      [names["cur"], dst, src, names["srt"], names["ord"]],
                      U(n_edges, 0, stride, src_stride, dst_stride), groups)
        return _Sorted(names["srt"], names["sd"], names["ed"], names["ord"])

    def _score(self):
        dev, D, b = self.dev, self.dim, self.b
        R, G = b.R, b.groups
        base = 0
        while base < G:
            take = min(65535 * 4, G - base)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "sr_score",
                         ["sr_uout", "sr_pout", b.usr, b.pos, b.neg,
                          b.w, "sr_ds", "sr_nds", "sr_gsum", "sr_loss"],
                         U(D // 4, base, G, R,
                           1 if b.per_triplet else 0,
                           fbits(float(b.weight))), (take + 3) // 4)
            cp.end()
            dev.submit(enc)
            base += take

    def bpr_forward(self, read=True):
        """Scores and ``ds`` for the current embeddings.

        The per-group losses are summed on the device and added to a running
        total. ``read=False`` leaves the value on the device, which is what a
        training loop wants: upstream reads its loss once per epoch, and a read
        per step is a queue round trip that stalls the next step's uploads.
        """
        self._score()
        groups, stride = _grid(self.b.groups)
        with self.batched():
            self._run("sr_psum", ["sr_loss", "sr_part"],
                      U(self.b.groups, 0, stride), groups)
            self._run("sr_fsum", ["sr_part", "sr_sum"], U(groups, 0, 0), 1)
            self._add("sr_sum", "sr_sumacc", 1)
        return self.read_loss() if read else None

    def read_loss(self, reset=True):
        """The loss accumulated since the last read, and clear the accumulator."""
        value = float(self.dev.read("sr_sumacc", (1,))[0])
        if reset:
            self._zero("sr_sumacc", 1)
        return value

    def bpr_grads(self):
        """The four gradient matmuls; leaves them in ``*_out`` buffers.

        ``dpneg_out`` accumulates dp- and then dp+ (added in ``backward``), and
        ``duneg_out`` accumulates du- and du+ the same way. The per-edge
        weights are permuted into the sorted order the same way the source rows
        already are.
        """
        b = self.b
        for tag, (csr, wname, rows, n_w) in b.passes.items():
            groups, stride = _grid(n_w)
            self._run("sr_perm", [wname, csr.order, b.att(tag)],
                      U(n_w, 0, stride), groups)
            src = "sr_uout" if tag.startswith("dp") else "sr_pout"
            self._spmm(b.att(tag), csr, src, b.out(tag), rows)

    def backward(self, accumulate=False):
        """The gradient through the two propagated layers and the two side terms.

        ``accumulate`` leaves ``sr_grad`` in place and adds this batch's share,
        which is what a group of slices sharing one optimizer step needs.

        With every graph symmetric each matmul is its own transpose, so the
        reverse chain is the same matmuls: ``dE = A dX + [S dX_u ; 0]`` with
        ``dX = G + A G + [S G_u ; D [G_p ; 0]]``, and the motif table collects
        ``D [dX_p ; dk1]``. ``r_dna`` weights the peak half of both ``D``
        applications and neither motif half: the first application's motif
        rows are ``dk1 = r_dna * (D^T [G_p ; 0])_motif``, the second's are the
        table's own gradient.
        """
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        # G, the BPR gradient of the *propagated* embeddings, kept for the two
        # side terms before the accumulation below overwrites the buffer
        b = self.b
        self._copy(b.out("dupos"), "sr_demb", ns * d)
        self._copy(b.out("dppos"), "sr_demb", npx * d, dst_off=ns * d)
        self._add(b.out("duneg"), "sr_demb", ns * d)
        self._add(b.out("dpneg"), "sr_demb", npx * d, dst_off=ns * d)
        self._copy("sr_demb", "sr_g0", self.n * d)
        if self.gated:
            self._gated_backward(accumulate)
            return
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_g0", "sr_sout", ns)
        if self.dna is not None:
            self._zero("sr_pk1", (npx + nm) * d)
            self._copy("sr_g0", "sr_pk1", npx * d, src_off=ns * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            # r_dna rides on both halves here: the peak rows enter dX_p, the
            # motif rows are dk1, which upstream weights the same way
            self._rowscale("sr_rdv", "sr_d1out", "sr_pk0", (npx + nm) * d)
            self._copy("sr_pk0", "sr_k1", nm * d, src_off=npx * d)
        # dX = G + A G
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_t", self.n)
        self._add("sr_t", "sr_demb", self.n * d)
        if self.spatial is not None:
            self._add("sr_sout", "sr_demb", ns * d, dst_off=0)
        if self.dna is not None:
            self._add("sr_pk0", "sr_demb", npx * d, dst_off=ns * d)
        # dE = A dX
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_grad", self.n,
                   add=accumulate)
        if self.spatial is not None:
            self._spmm("sr_s_att", self.spatial, "sr_demb", "sr_sout", ns)
            self._add("sr_sout", "sr_grad", ns * d, dst_off=0)
        if self.dna is not None:
            # [r_dna * dX_p ; dk1] is what the first-layer motif matmul read:
            # r_dna scales the peak *input* rows only, so the motif half of
            # D [..] is the table's own gradient, unweighted
            self._copy("sr_demb", "sr_pk1", npx * d, src_off=ns * d)
            self._rowscale("sr_rdp", "sr_pk1", "sr_pk0", npx * d)
            self._copy("sr_pk0", "sr_pk1", npx * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._add("sr_d1out", "sr_grad", npx * d, dst_off=ns * d)
            # with several batches per step the motif table's gradient is a sum
            # too, so the caller zeroes ``sr_kgrad`` alongside ``sr_grad``
            if accumulate:
                self._add("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)
            else:
                self._copy("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)

    def _gated_backward(self, accumulate=False):
        """The reverse chain when the depth gate rewrote ``u1``.

        The gate is a row-wise affine map of ``u1`` through a normalised
        neighbourhood mean, so the reverse chain splits: the gradient leaving
        ``u1`` is ``(1-c) Y + w * S'((c/den) * Y)``, while the term the radius
        adds straight into the embeddings still needs the pre-correction ``Y``.
        ``Y`` is ``d u1s``: the output's share, the radius term from the second
        layer, and the first-layer message's spot rows.
        """
        d, ns, npx, nm = self.dim, self.n_spot, self.n_peak, self.n_kmer
        self._spmm(self.graph.att, self.graph.csr, "sr_g0", "sr_t", self.n)
        self._copy("sr_g0", "sr_gy", ns * d)
        self._add("sr_t", "sr_gy", ns * d)
        self._spmm("sr_s_att", self.spatial, "sr_g0", "sr_gx", ns)
        self._add("sr_gx", "sr_gy", ns * d)          # Y
        self._spmm("sr_s_att", self.spatial, "sr_gy", "sr_gx", ns)   # r S' Y
        # c/den is a receiver-row weight and rides inside the transposed mean;
        # w is a source-row weight and multiplies the result
        self._rowscale("sr_gcc", "sr_gy", "sr_gz", ns * d)
        self._spmm("sr_s_att1", self.spatial, "sr_gz", "sr_sout", ns)
        self._copy("sr_g0", "sr_demb", npx * d, dst_off=ns * d, src_off=ns * d)
        self._add("sr_t", "sr_demb", npx * d, dst_off=ns * d, src_off=ns * d)
        if self.dna is not None:
            self._zero("sr_pk1", (npx + nm) * d)
            self._copy("sr_g0", "sr_pk1", npx * d, src_off=ns * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._rowscale("sr_rdv", "sr_d1out", "sr_pk0", (npx + nm) * d)
            self._copy("sr_pk0", "sr_k1", nm * d, src_off=npx * d)
            self._add("sr_pk0", "sr_demb", npx * d, dst_off=ns * d)
        self._rowlin("sr_gomc", "sr_gw", "sr_gy", "sr_sout", "sr_demb", ns * d)
        self._spmm(self.graph.att, self.graph.csr, "sr_demb", "sr_grad", self.n,
                   add=accumulate)
        self._add("sr_gx", "sr_grad", ns * d)
        if self.dna is not None:
            self._copy("sr_demb", "sr_pk1", npx * d, src_off=ns * d)
            self._rowscale("sr_rdp", "sr_pk1", "sr_pk0", npx * d)
            self._copy("sr_pk0", "sr_pk1", npx * d)
            self._copy("sr_k1", "sr_pk1", nm * d, dst_off=npx * d)
            self._spmm("sr_d_att", self.dna, "sr_pk1", "sr_d1out", npx + nm)
            self._add("sr_d1out", "sr_grad", npx * d, dst_off=ns * d)
            if accumulate:
                self._add("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)
            else:
                self._copy("sr_d1out", "sr_kgrad", nm * d, src_off=npx * d)

    def set_ego_decay(self, decay):
        """Take the ego weights from the active batch's edge counts instead.

        Upstream's coefficient is ``decay/T`` times an edge count per node, over
        the triplet-length arrays: ``pn_r`` repeats of the group arrays for the
        spot side, the group positives plus the negatives for the peak side.
        Counting those on the device is what keeps the three host ``bincount``
        calls -- 29 ms a shard at tutorial scale, on every refresh -- off the
        path. Call after ``batch``/``set_bpr``; ``set_ego`` overrides it.
        """
        self._ego_decay = float(decay)
        self._has_ego = True

    def _ego_coefficients(self):
        """``sr_cu``/``sr_cp`` from the batch's counts, in one pass each."""
        b, scale = self.b, self._ego_decay / float(self.b.triplets)
        for dst, c1, c2, rows, m1, m2 in (
                ("sr_cu", b.cu_cnt, b.cu_cnt, self.n_spot, scale * b.R, 0.0),
                ("sr_cp", b.cp1_cnt, b.cp2_cnt, self.n_peak, scale * b.R, scale)):
            _ensure(self.dev, self._sizes, dst, rows)
            groups, stride = _grid(rows)
            self._run("sr_coefc", [c1, c2, dst],
                      U(rows, stride, fbits(m1), fbits(m2)), groups)

    def set_ego(self, coef_spot, coef_peak):
        """The weights the ego L2 gives each node (``prepare_ego_l2_coefficients``).

        Written into resident buffers: a fresh pair per step would miss the
        cached bind group every time, and ``_ego`` is part of the step.
        """
        for name, arr in (("sr_cu", coef_spot), ("sr_cp", coef_peak)):
            arr = np.asarray(arr, np.float32)
            _replace(self.dev, self._sizes, name, arr)
        self._ego_decay = None
        self._has_ego = True

    def set_kmer_reg(self, coef):
        """Per-motif L2 weights: ``dna_decay * w / n_motif``."""
        if not self.n_kmer:
            raise ValueError("motif regularization needs the motif table")
        self.dev.register({"sr_ck": self.dev.up(np.asarray(coef, np.float32))})
        self._has_kreg = True

    def _ego(self):
        """grad += coef * table, on the *initial* embeddings as upstream does."""
        d = self.dim
        if self._ego_decay is not None:
            self._ego_coefficients()
        for coef, base, rows in (("sr_cu", 0, self.n_spot),
                                 ("sr_cp", self.n_spot, self.n_peak)):
            self._run("sr_ego", [coef, "sr_emb", "sr_grad"],
                      U(d, base, self.n, 0), _rows_grid(rows))
        if self.n_kmer and getattr(self, "_has_kreg", False):
            rows = self.n_kmer
            self._run("sr_ego", ["sr_ck", "sr_kmer", "sr_kgrad"],
                      U(d, 0, rows, 0), _rows_grid(rows))

    def clip_grads(self, clip):
        """``clip_grad_norm_(params, clip)`` over both tables, on the device."""
        if clip <= 0:
            return
        parts = 0
        for name in ("sr_grad", "sr_kgrad"):
            if name == "sr_kgrad" and not self.n_kmer:
                continue
            length = (self.n if name == "sr_grad" else self.n_kmer) * self.dim
            groups, stride = _grid(length)
            self._run("sr_sq", [name, "sr_part"], U(length, parts, stride), groups)
            parts += groups
        self._run("sr_clip", ["sr_part", "sr_sc"], U(parts, 0, fbits(clip)), 1)
        for name in ("sr_grad", "sr_kgrad"):
            if name == "sr_kgrad" and not self.n_kmer:
                continue
            length = (self.n if name == "sr_grad" else self.n_kmer) * self.dim
            groups, stride = _grid(length)
            self._run("sr_scale", ["sr_sc", name], U(length, 0, stride), groups)

    def adam(self, lr=1e-3, weight_decay=0.0):
        self.t += 1
        b1 = 1.0 - 0.9 ** self.t
        b2 = 1.0 - 0.999 ** self.t
        tables = [("sr_emb", "sr_m", "sr_v", "sr_grad", self.n)]
        if self.n_kmer:
            tables.append(("sr_kmer", "sr_km", "sr_kv", "sr_kgrad", self.n_kmer))
        for w, m, v, g, rows in tables:
            length = rows * self.dim
            groups, stride = _grid(length)
            self._run("sr_adam", [w, m, v, g],
                      U(length, fbits(lr), fbits(weight_decay),
                        fbits(b1), fbits(b2), stride), groups)

    def cap_kmer(self, factor, floor=6.0):
        """``model.clip_motif_rows``: cap every motif row at max(mean*factor, floor).

        Row norms, their mean and the rescale are three passes on the device:
        the table is small but reading it back cost a sync on every step.
        """
        if not self.n_kmer or factor <= 0:
            return
        rows, groups_per_row = self.n_kmer, 1
        self._run("sr_rnorm", ["sr_kmer", "sr_rn"],
                  U(self.dim, 0, rows), _rows_grid(rows))
        self._run("sr_caplim", ["sr_rn", "sr_lim"],
                  U(rows, 0, fbits(factor), fbits(floor)), groups_per_row)
        length = rows * self.dim
        groups, stride = _grid(length)
        self._run("sr_kcap", ["sr_rn", "sr_lim", "sr_kmer"],
                  U(length, self.dim, stride), groups)

    def step(self, lr=1e-3, weight_decay=0.0, ego=True, clip=0.5, kmer_cap=2.0):
        """One optimizer step; returns the BPR loss at the pre-step embeddings.

        Two command buffers: the scorer needs its result before the gradients
        and submits on its own, everything else records into one.
        """
        with self.batched():
            self.propagate()
        self.bpr_forward(read=False)
        with self.batched():
            self.bpr_grads()
            self.backward()
            if ego and self._has_ego:
                self._ego()
            self.clip_grads(clip)
            self.adam(lr, weight_decay)
            self.cap_kmer(kmer_cap)

    def embeddings(self):
        """The current tables as ``(spots, peaks)`` arrays."""
        flat = self.dev.read("sr_emb", (self.n, self.dim))
        self.emb = flat
        return flat[:self.n_spot].copy(), flat[self.n_spot:].copy()
