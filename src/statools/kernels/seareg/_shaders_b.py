"""The second group of SEAREG's WGSL programs (moved verbatim).

Gradient clipping (``SQSUM``/``CLIP``/``SCALE``), loss and motif-readout sums
(``PSUM``/``FSUM``), the motif-row cap, and the row-wise scale/linear/reciprocal
and coefficient kernels. They consume ``HDR`` from ``_notes``; ``_shaders``
holds the one ``SHADERS`` dict.
"""

from statools.kernels.seareg._notes import HDR

__all__ = [
    "CAPLIM",
    "CLIP",
    "COEFC",
    "FSUM",
    "KCAP",
    "PSUM",
    "RECIP",
    "RNORM",
    "ROWLIN",
    "ROWMUL",
    "SCALE",
    "SQSUM",
]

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
