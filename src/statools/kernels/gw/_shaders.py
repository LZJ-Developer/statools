"""The WGSL sources, and the one table ``attach`` compiles them from."""

from statools.kernels.core import HDR

# ------------------------------------------------------------------- shaders
# r = q @ F: the marginal product's row. One workgroup per column j, threads
# over k, compensated. p.a = columns, p.b = k, p.c = F's row stride.
MATVEC = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read_write> R: array<f32>;
var<workgroup> t: array<f32, 64>;
var<workgroup> tc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var cmp: f32 = 0.0;
  var k: u32 = li.x;
  loop {
    if (k >= p.b) { break; }
    kadd(&acc, &cmp, Q[k] * F[k * p.c + wg.x]);
    k = k + 64u;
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
  if (li.x == 0u) { R[wg.x] = t[0] + tc[0]; }
}
"""

# POT's lp_solver's first half: the row minimum of Mi and how many columns
# attain it.  Mi = Mp + alpha*df, with df = 2 c1v_i + 2 r_j - 4 P_ij.
# The 1e-15 margin is POT's; in float32 it rounds away for any |min| above
# 1e-8, so the mask it produces is the exact-equality mask -- see the check's
# near-tie count for what that can miss.  p.a = rows, p.b = cols,
# p.c = ff(alpha).
ROWMIN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> MP: array<f32>;
@group(0) @binding(2) var<storage, read> C1V: array<f32>;
@group(0) @binding(3) var<storage, read> RV: array<f32>;
@group(0) @binding(4) var<storage, read> PG: array<f32>;
@group(0) @binding(5) var<storage, read_write> MN: array<f32>;
@group(0) @binding(6) var<storage, read_write> CT: array<f32>;
var<workgroup> tm: array<f32, 64>;
var<workgroup> tc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  let al = ff(p.c);
  let cc = 2.0 * C1V[wg.x];
  let base = wg.x * p.b;
  var m: f32 = 1e30;
  var j: u32 = li.x;
  loop {
    if (j >= p.b) { break; }
    m = min(m, MP[base + j] + al * (cc + 2.0 * RV[j] - 4.0 * PG[base + j]));
    j = j + 64u;
  }
  tm[li.x] = m;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { tm[li.x] = min(tm[li.x], tm[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  let mn = tm[0];
  var n: f32 = 0.0;
  j = li.x;
  loop {
    if (j >= p.b) { break; }
    if (MP[base + j] + al * (cc + 2.0 * RV[j] - 4.0 * PG[base + j]) <= mn + 1e-15) {
      n = n + 1.0;
    }
    j = j + 64u;
  }
  tc[li.x] = n;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { tc[li.x] = tc[li.x] + tc[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    MN[wg.x] = mn;
    CT[wg.x] = tc[0];
  }
}
"""

# lp_solver's second half and deltaG in the same pass: Mi as above, the mask,
# the uniform split of the row's mass over its minimisers, and deltaG.
# p.a = len, p.b = cols, p.c = grid stride, p.d = ff(alpha).
MASK = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> MP: array<f32>;
@group(0) @binding(2) var<storage, read> C1V: array<f32>;
@group(0) @binding(3) var<storage, read> RV: array<f32>;
@group(0) @binding(4) var<storage, read> PG: array<f32>;
@group(0) @binding(5) var<storage, read> MN: array<f32>;
@group(0) @binding(6) var<storage, read> CT: array<f32>;
@group(0) @binding(7) var<storage, read> PV: array<f32>;
@group(0) @binding(8) var<storage, read> G: array<f32>;
@group(0) @binding(9) var<storage, read_write> GC: array<f32>;
@group(0) @binding(10) var<storage, read_write> DG: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let j = i % p.b;
    let mi = MP[i] + ff(p.d) * (2.0 * C1V[r] + 2.0 * RV[j] - 4.0 * PG[i]);
    let gc = select(0.0, 1.0, mi <= MN[r] + 1e-15) * PV[r] / CT[r];
    GC[i] = gc;
    DG[i] = gc - G[i];
    i = i + p.c;
  }
}
"""

# The line search's four sums, in one sweep:
#   s1 += (rd_j - 2 dP_ij) dG_ij        s2 += Mp_ij dG_ij
#   s3 += (rd_j - 2 dP_ij) G_ij         s4 += (r_j - 2 P_ij) dG_ij
# with dP = (C1 @ dG) @ C2.T already computed.  p.a = len, p.b = cols,
# p.c = grid stride, p.d = workgroup count (the partial layout).
STATS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read> DG: array<f32>;
@group(0) @binding(3) var<storage, read> PG: array<f32>;
@group(0) @binding(4) var<storage, read> PD: array<f32>;
@group(0) @binding(5) var<storage, read> MP: array<f32>;
@group(0) @binding(6) var<storage, read> RV: array<f32>;
@group(0) @binding(7) var<storage, read> RD: array<f32>;
@group(0) @binding(8) var<storage, read_write> PART: array<f32>;
var<workgroup> t1: array<f32, 64>;
var<workgroup> t2: array<f32, 64>;
var<workgroup> t3: array<f32, 64>;
var<workgroup> t4: array<f32, 64>;
var<workgroup> c1: array<f32, 64>;
var<workgroup> c2: array<f32, 64>;
var<workgroup> c3: array<f32, 64>;
var<workgroup> c4: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var s1: f32 = 0.0; var s2: f32 = 0.0;
  var s3: f32 = 0.0; var s4: f32 = 0.0;
  var k1: f32 = 0.0; var k2: f32 = 0.0;
  var k3: f32 = 0.0; var k4: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let j = i % p.b;
    let d = DG[i];
    let l = RD[j] - 2.0 * PD[i];
    kadd(&s1, &k1, l * d);
    kadd(&s2, &k2, MP[i] * d);
    kadd(&s3, &k3, l * G[i]);
    kadd(&s4, &k4, (RV[j] - 2.0 * PG[i]) * d);
    i = i + p.c;
  }
  t1[li.x] = s1; t2[li.x] = s2; t3[li.x] = s3; t4[li.x] = s4;
  c1[li.x] = k1; c2[li.x] = k2; c3[li.x] = k3; c4[li.x] = k4;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      t1[li.x] = t1[li.x] + t1[li.x + step];
      t2[li.x] = t2[li.x] + t2[li.x + step];
      t3[li.x] = t3[li.x] + t3[li.x + step];
      t4[li.x] = t4[li.x] + t4[li.x + step];
      c1[li.x] = c1[li.x] + c1[li.x + step];
      c2[li.x] = c2[li.x] + c2[li.x + step];
      c3[li.x] = c3[li.x] + c3[li.x + step];
      c4[li.x] = c4[li.x] + c4[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    let n = p.d;
    PART[wg.x] = t1[0] + c1[0];
    PART[n + wg.x] = t2[0] + c2[0];
    PART[2u * n + wg.x] = t3[0] + c3[0];
    PART[3u * n + wg.x] = t4[0] + c4[0];
  }
}
"""

# The rest of the line search, one workgroup: the four sums, POT's quadratic
# solve, the cost update and the criterion.  p.a = workgroups,
# p.b = the criterion's slot (3 per iteration), p.c = ff(c1v.p),
# p.d = ff(alpha), p.e = 1 on the initial-cost call (s3/s4 unused there).
COMBINE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> PART: array<f32>;
@group(0) @binding(2) var<storage, read_write> COST: array<f32>;
@group(0) @binding(3) var<storage, read_write> AL: array<f32>;
@group(0) @binding(4) var<storage, read_write> CRIT: array<f32>;
var<workgroup> t1: array<f32, 64>;
var<workgroup> t2: array<f32, 64>;
var<workgroup> t3: array<f32, 64>;
var<workgroup> t4: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var s1: f32 = 0.0; var s2: f32 = 0.0;
  var s3: f32 = 0.0; var s4: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= p.a) { break; }
    s1 = s1 + PART[i];
    s2 = s2 + PART[p.a + i];
    s3 = s3 + PART[2u * p.a + i];
    s4 = s4 + PART[3u * p.a + i];
    i = i + 64u;
  }
  t1[li.x] = s1; t2[li.x] = s2; t3[li.x] = s3; t4[li.x] = s4;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      t1[li.x] = t1[li.x] + t1[li.x + step];
      t2[li.x] = t2[li.x] + t2[li.x + step];
      t3[li.x] = t3[li.x] + t3[li.x + step];
      t4[li.x] = t4[li.x] + t4[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x != 0u) { return; }
  let reg = ff(p.d);
  if (p.e == 1u) {
    // cost(G0) = sum(Mp*G0) + alpha*gwloss(G0); the row sums of every CG
    // iterate are p, so the gwloss tensor's c1v column is the constant c1v.p
    COST[0] = t2[0] + reg * (t1[0] + ff(p.c));
    AL[0] = 0.0;
    return;
  }
  let a = reg * t1[0];
  let b = t2[0] + reg * (t3[0] + t4[0]);
  var al: f32 = 0.0;
  if (a > 0.0) {
    al = min(1.0, max(0.0, -b / (2.0 * a)));
  } else if (a + b < 0.0) {
    al = 1.0;
  }
  let delta = a * al * al + b * al;
  let c_old = COST[0];
  let c_new = c_old + delta;
  COST[0] = c_new;
  AL[0] = al;
  CRIT[p.b] = c_new;
  // POT: rel = |d|/|cost| if cost != 0 else nan; nan < tol is false, so the
  // absolute test decides -- the same fall-through as here.
  CRIT[p.b + 1u] = select(bitcast<f32>(0x7fc00000u), abs(delta) / abs(c_new),
                          c_new != 0.0);
  CRIT[p.b + 2u] = abs(delta);
}
"""

# G += step*dG, P += step*dP.  p.a = len, p.c = grid stride (slot 2, the
# convention Device.dispatch guards).
UPDATE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> G: array<f32>;
@group(0) @binding(2) var<storage, read> DG: array<f32>;
@group(0) @binding(3) var<storage, read_write> PG: array<f32>;
@group(0) @binding(4) var<storage, read> PD: array<f32>;
@group(0) @binding(5) var<storage, read> AL: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let al = AL[0];
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    G[i] = G[i] + al * DG[i];
    PG[i] = PG[i] + al * PD[i];
    i = i + p.c;
  }
}
"""

SHADERS = {
    "gw_matvec": MATVEC, "gw_rowmin": ROWMIN, "gw_mask": MASK,
    "gw_stats": STATS, "gw_combine": COMBINE, "gw_update": UPDATE,
}

# the uniform slot each grid-striding kernel takes its stride from
STRIDE_SLOT = {"gw_mask": 2, "gw_stats": 2, "gw_update": 2}
