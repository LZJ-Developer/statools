"""POT's semi-relaxed fused Gromov-Wasserstein solver on the wgpu path.

Upstream is POT 0.9.7: ``gromov/_semirelaxed.py``
``semirelaxed_fused_gromov_wasserstein``, ``optim.py`` ``semirelaxed_cg`` ->
``generic_conditional_gradient``, ``gromov/_utils.py`` ``tensor_product`` /
``gwggrad`` / ``gwloss`` / ``init_matrix_semirelaxed`` and
``solve_semirelaxed_gromov_linesearch``. It is what STAMO's ``FGWOT_mapping``
calls once per run: 136.3 s of float64 BLAS at n=5000, 63 CG iterations. Here
one iteration is 25.8 ms at that shape (23.2 of it the two n^3 products), a
solve of 121 iterations is 3.36 s, and the float64 transcription of the same
call on the same inputs takes 183.8 s in ``check_gw.py``.

The transcription, with ``square_loss`` and symmetric C1/C2 (POT's own test):

    c1v[i] = sum_k C1[i,k]**2 p[k]            constC = outer(c1v, ones_n2)
    r(G)   = (sum_i G[i,:]) @ fC2t            the marginal product's row
    f(G)   = sum((c1v_i + r_j - 2 P_ij) G_ij)      P = (C1 @ G) @ C2.T
    df(G)  = 2 (c1v_i + r_j - 2 P_ij)
    Mi     = (1-alpha) M + alpha df(G)
    Gc     = row-min mask of Mi, each row holding p_i/|row's minimisers|
    a      = alpha sum((r(dG)_j - 2 (C1 dG C2.T)_ij) dG_ij)
    b      = sum(M dG) + alpha (sum((r(dG)-2 C1 dG C2.T)_ij G_ij)
                                + sum((r(G)-2 P_ij) dG_ij))
    step   = argmin_{x in [0,1]} a x^2 + b x          cost += a step^2 + b step
    G      += step (Gc - G)

Two things this module decides, both forced by the device having no float64:

* **The cost is followed through the increment, not by differences.** POT
  sets ``cost_G = cost_G + a*alpha**2 + b*alpha`` and then reads
  ``abs(cost_G - old_cost_G)``. In float64 that difference *is* the increment;
  in float32 it is a difference of two numbers of size ``|cost|``, whose own
  rounding (6e-8 relative) is 60x ``tol_abs`` and larger than ``tol_rel``. So
  the criterion is evaluated on the increment itself -- the same quantity,
  computed the way POT's arithmetic makes it available -- and the running
  cost is only the relative test's denominator. When the closed form returns
  step 0 (which is how these runs actually stop, in float64 too) the increment
  is exactly 0 and the stop is exact.

* **The plan's product ``P = (C1 @ G) @ C2.T`` is carried by the step, not
  recomputed.** ``G`` and ``P`` share the same convex combination, so
  ``P_new = P + step (C1 (Gc-G) C2.T)`` needs one axpy over an array that was
  just computed for the line search instead of a second pair of n^3 products.
  That is 2 products per iteration rather than 4: measured at n=5000, 23.2 ms
  of the 25.8 ms iteration instead of 45 ms. The price is that ``P`` carries
  the roundings of its own update (121 steps at 6e-8 is 7e-6 relative, below
  the 5000-term f32 dot product's own 1e-5) rather than being re-rounded each
  iteration. ``r`` is *not* carried: it is a 25M-flop vector product, cheap
  enough to recompute from ``G`` exactly every iteration.

A fourth difference is the readback: the stop criterion needs a scalar, and
one sync per iteration would be one pipeline flush per iteration. The criterion
is computed on the device, one slot per iteration, and read every ``k``
iterations (``solve(k=...)``). Iterations are honoured exactly at the chunk
boundary, so the plan can be up to k-1 iterations past the one that met the
criterion. In practice it is not: these runs meet the criterion on a step of
exactly 0 -- the closed form's clamp to the interval -- and a zero step is
absorbing (the next iteration sees the same ``df``, the same ``Gc`` and the
same coefficients), so the extra iterations are exact no-ops. Measured at
n=5000: k = 1, 2, 3, 4, 8 all return the same plan, bit for bit. The *reported*
iteration count is the iteration that met the criterion, so it stays
comparable to POT's.

Everything resident: buffers are allocated once per shape, one encoder per CG
iteration, no host sync inside an iteration.
"""
import numpy as np

from statools.kernels.core import Device, HDR, U, fbits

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


def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


# ----------------------------------------------------------------- reference
def reference(C1, C2, M, p, alpha=0.5, max_iter=10000, tol_rel=1e-9,
              tol_abs=1e-9, dt=np.float64):
    """POT's solver, transcribed: the test oracle.

    Written from the POT source rather than from the device code, and checked
    to reproduce ``ot.gromov.semirelaxed_fused_gromov_wasserstein`` bit for bit
    in float64 at 120x120, 90x120 and 400x400 (``iterations``, the whole
    ``loss`` sequence and the plan, exactly). ``dt`` is how the same reference
    is evaluated in float32 to measure the arithmetic floor the check's bars
    are set from.
    """
    C1, C2, M, p = (np.asarray(a, dt) for a in (C1, C2, M, p))
    n1, n2 = C1.shape[0], C2.shape[0]
    if not (np.allclose(C1, C1.T, atol=1e-10) and np.allclose(C2, C2.T, atol=1e-10)):
        raise ValueError("semirelaxed_fgw: C1 and C2 must be symmetric here; "
                         "POT's asymmetric branch is not ported")
    fC1, fC2 = C1 ** 2, C2 ** 2
    hC1, hC2 = C1, 2 * C2                     # _transform_matrix, square_loss
    fC2t = fC2.T
    c1v = fC1 @ p                             # constC = outer(c1v, ones_n2)
    ones_p = np.ones(n1, dt)
    Mp = (1 - alpha) * M                      # the M handed to semirelaxed_cg
    G = np.outer(p, np.full(n2, 1.0 / n2, dt))

    def df(G):
        qG = G.sum(0)
        const = np.outer(c1v, np.ones(n2, dt)) + np.outer(ones_p, qG @ fC2t)
        return 2 * (const - (hC1 @ G) @ hC2.T)

    def cost(G):
        qG = G.sum(0)
        const = np.outer(c1v, np.ones(n2, dt)) + np.outer(ones_p, qG @ fC2t)
        return np.sum(Mp * G) + alpha * np.sum((const - (hC1 @ G) @ hC2.T) * G)

    def lp(Mi):
        mn = Mi.min(1)[:, None]
        Gc = (Mi <= mn + 1e-15).astype(dt)     # POT's 1e-15 margin
        return Gc * (p / Gc.sum(1))[:, None]

    cost_G = cost(G)
    loss, rels, abss = [cost_G], [], []
    it = 0
    while True:
        it += 1
        old = cost_G
        Gc = lp(Mp + alpha * df(G))
        dG = Gc - G
        qG, qdG = G.sum(0), dG.sum(0)
        dot = (hC1 @ dG) @ hC2.T
        dqG = np.outer(ones_p, qG) @ fC2t
        dqdG = np.outer(ones_p, qdG) @ fC2t
        a = alpha * np.sum((dqdG - dot) * dG)
        b = (np.sum(Mp * dG) + alpha * (np.sum((dqdG - dot) * G)
                                        + np.sum((dqG - (hC1 @ G) @ hC2.T) * dG)))
        if a > 0:
            al = min(1.0, max(0.0, -b / (2 * a)))
        else:
            al = 1.0 if a + b < 0 else 0.0
        cost_G = cost_G + a * al ** 2 + b * al
        G = G + al * dG
        loss.append(cost_G)
        abs_d = abs(cost_G - old)
        rel_d = abs_d / abs(cost_G) if cost_G != 0.0 else float("nan")
        rels.append(rel_d)
        abss.append(abs_d)
        if it >= max_iter or rel_d < tol_rel or abs_d < tol_abs:
            break
    return G, {"iters": it, "loss": np.array(loss, np.float64),
               "rel": np.array(rels), "abs": np.array(abss)}


# -------------------------------------------------------------------- device
class SemirelaxedFGW:
    """``semirelaxed_fused_gromov_wasserstein(M, C1, C2, p, alpha)``, resident.

    ``set_inputs`` uploads the four arrays and the constants derived from them
    once (constC's column, fC2t, (1-alpha)M); ``solve`` runs the CG loop and
    returns the plan; ``plan``/``loss_history`` read the results back.
    """

    def __init__(self, dev: Device, n1, n2, max_iter=10000, tol_rel=1e-9,
                 tol_abs=1e-9):
        attach(dev)
        self.dev = dev
        self.n1, self.n2 = int(n1), int(n2)
        self.max_iter = int(max_iter)
        self.tol_rel, self.tol_abs = float(tol_rel), float(tol_abs)
        for name, n in (("n1", self.n1), ("n2", self.n2)):
            if n > 65535:
                raise ValueError(f"semirelaxed_fgw: {name}={n} exceeds the "
                                 f"65535 workgroups a per-row dispatch may use")
        pairs = self.n1 * self.n2
        ng, stride = dev.grid(pairs)
        self.pairs, self.ngroups, self.stride = pairs, ng, stride
        n1, n2 = self.n1, self.n2
        self.b = {
            "gw_c1": dev.buf((n1, n1)), "gw_c2t": dev.buf((n2, n2)),
            "gw_fc2t": dev.buf((n2, n2)), "gw_mp": dev.buf((n1, n2)),
            "gw_c1v": dev.buf(n1), "gw_p": dev.buf(n1),
            "gw_g": dev.buf((n1, n2)), "gw_dg": dev.buf((n1, n2)),
            "gw_gc": dev.buf((n1, n2)), "gw_tmp": dev.buf((n1, n2)),
            "gw_pg": dev.buf((n1, n2)), "gw_pd": dev.buf((n1, n2)),
            "gw_mn": dev.buf(n1), "gw_ct": dev.buf(n1),
            "gw_qg": dev.buf(n2), "gw_qd": dev.buf(n2),
            "gw_r": dev.buf(n2), "gw_rd": dev.buf(n2),
            "gw_part": dev.buf(4 * ng),
            "gw_cost": dev.buf(1), "gw_al": dev.buf(1),
            "gw_crit": dev.buf(3 * self.max_iter + 3),
        }
        dev.register(self.b)

    # ---- inputs -------------------------------------------------------
    def set_inputs(self, C1, C2, M, p, alpha=0.5):
        """Upload and derive; resets the state to POT's G0 = p q^T."""
        C1 = np.asarray(C1, np.float64)
        C2 = np.asarray(C2, np.float64)
        M = np.asarray(M, np.float64)
        p = np.asarray(p, np.float64)
        n1, n2 = self.n1, self.n2
        if C1.shape != (n1, n1) or C2.shape != (n2, n2) or M.shape != (n1, n2):
            raise ValueError(f"semirelaxed_fgw: shapes {C1.shape} {C2.shape} "
                             f"{M.shape} against n1={n1} n2={n2}")
        if p.shape != (n1,):
            raise ValueError(f"semirelaxed_fgw: p has shape {p.shape}, "
                             f"expected ({n1},)")
        if not (np.allclose(C1, C1.T, atol=1e-10)
                and np.allclose(C2, C2.T, atol=1e-10)):
            raise ValueError("semirelaxed_fgw: C1 and C2 must be symmetric; "
                             "POT's asymmetric branch is not ported")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"semirelaxed_fgw: alpha={alpha} outside (0, 1)")
        self.alpha = float(alpha)
        f32 = np.float32
        c1_32, c2_32, p_32 = C1.astype(f32), C2.astype(f32), p.astype(f32)
        c2t = c2_32.T
        # one-time constants, summed in float64 over the float32 inputs and
        # rounded once: constC's column and the gwloss constant c1v.p
        c1v = (c1_32.astype(np.float64) ** 2) @ p_32.astype(np.float64)
        self.c1v_p = float(c1v @ p_32.astype(np.float64))
        mp = ((1.0 - self.alpha) * M.astype(np.float64)).astype(f32)
        q = np.full(n2, np.float32(1.0 / n2), f32)
        g0 = (p_32.astype(np.float64)[:, None]
              * q.astype(np.float64)[None, :]).astype(f32)
        queue = self.dev.queue
        for name, arr in (("gw_c1", c1_32), ("gw_c2t", c2t),
                          ("gw_fc2t", c2t ** 2), ("gw_mp", mp),
                          ("gw_c1v", c1v.astype(f32)), ("gw_p", p_32),
                          ("gw_g", g0)):
            queue.write_buffer(self.b[name], 0,
                               np.ascontiguousarray(arr, f32).tobytes())
        self._start()

    def _start(self):
        """P = (C1 @ G) @ C2.T, r = qG @ fC2t, and cost(G0) -- one encoder."""
        dev, b, n1, n2 = self.dev, self.b, self.n1, self.n2
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "colsum", ["gw_g", "gw_qg"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qg", "gw_r")
        dev.gemm(cp, "gw_c1", "gw_g", "gw_tmp", n1, n2, n1, A=(n1, 1),
                 B=(n2, 1), scope=b)
        dev.gemm(cp, "gw_tmp", "gw_c2t", "gw_pg", n1, n2, n2, A=(n2, 1),
                 B=(n2, 1), scope=b)
        # cost(G0): dG := G0 and dP := P0 so the one stats sweep evaluates
        # sum((r - 2P) G), sum(Mp G), and the same twice more
        for dst, src in (("gw_dg", "gw_g"), ("gw_pd", "gw_pg")):
            dev.dispatch(cp, "scale", [src, dst],
                         U(self.pairs, fbits(1.0), fbits(0.0), self.stride),
                         self.ngroups, scope=b)
        dev.dispatch(cp, "gw_stats",
                     ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_mp", "gw_r",
                      "gw_r", "gw_part"],
                     U(self.pairs, n2, self.stride, self.ngroups),
                     self.ngroups, scope=b)
        dev.dispatch(cp, "gw_combine", ["gw_part", "gw_cost", "gw_al", "gw_crit"],
                     U(self.ngroups, 0, fbits(self.c1v_p), fbits(self.alpha), 1),
                     1, scope=b)
        cp.end()
        dev.submit(enc)

    def _matvec(self, cp, qname, rname):
        dev, b = self.dev, self.b
        dev.dispatch(cp, "gw_matvec", [qname, "gw_fc2t", rname],
                     U(self.n2, self.n2, self.n2), self.n2, scope=b)

    # ---- the CG iteration --------------------------------------------
    def iterate(self, it):
        """One CG iteration, in one encoder: df -> Gc/dG -> products ->
        line search -> step. ``it`` is 1-based and selects the criterion slot."""
        dev, b, n1, n2 = self.dev, self.b, self.n1, self.n2
        pairs, ng, stride = self.pairs, self.ngroups, self.stride
        slot = 3 * (it - 1)
        if slot + 3 > 3 * self.max_iter + 3:
            raise ValueError(f"semirelaxed_fgw: iteration {it} exceeds "
                             f"max_iter={self.max_iter}")
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        # df's marginal product: r = (sum_i G[i,:]) @ fC2t
        dev.dispatch(cp, "colsum", ["gw_g", "gw_qg"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qg", "gw_r")
        # lp_solver: Mi = (1-alpha)M + alpha*df
        dev.dispatch(cp, "gw_rowmin",
                     ["gw_mp", "gw_c1v", "gw_r", "gw_pg", "gw_mn", "gw_ct"],
                     U(n1, n2, fbits(self.alpha)), n1, scope=b)
        dev.dispatch(cp, "gw_mask",
                     ["gw_mp", "gw_c1v", "gw_r", "gw_pg", "gw_mn", "gw_ct",
                      "gw_p", "gw_g", "gw_gc", "gw_dg"],
                     U(pairs, n2, stride, fbits(self.alpha)), ng, scope=b)
        # dP = (C1 @ dG) @ C2.T -- the two n^3 products of the line search
        dev.gemm(cp, "gw_c1", "gw_dg", "gw_tmp", n1, n2, n1, A=(n1, 1),
                 B=(n2, 1), scope=b)
        dev.gemm(cp, "gw_tmp", "gw_c2t", "gw_pd", n1, n2, n2, A=(n2, 1),
                 B=(n2, 1), scope=b)
        # and the same marginal product, one for dG
        dev.dispatch(cp, "colsum", ["gw_dg", "gw_qd"], U(n1, n2), n2, scope=b)
        self._matvec(cp, "gw_qd", "gw_rd")
        dev.dispatch(cp, "gw_stats",
                     ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_mp", "gw_r",
                      "gw_rd", "gw_part"],
                     U(pairs, n2, stride, ng), ng, scope=b)
        dev.dispatch(cp, "gw_combine", ["gw_part", "gw_cost", "gw_al", "gw_crit"],
                     U(ng, slot, fbits(self.c1v_p), fbits(self.alpha), 0),
                     1, scope=b)
        dev.dispatch(cp, "gw_update", ["gw_g", "gw_dg", "gw_pg", "gw_pd", "gw_al"],
                     U(pairs, 0, stride), ng, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- the loop -----------------------------------------------------
    def solve(self, max_iter=None, k=4, verbose=False):
        """Run the CG loop with POT's stop criterion, read back every ``k``.

        Returns ``(iters, done)``: ``iters`` is the iteration that met the
        criterion (or ``max_iter``), ``done`` whether it met it. ``k`` trades
        one pipeline flush per readback against up to k-1 iterations run past
        the one that met it; those are no-ops when the criterion was met on a
        zero step, which is how these runs stop (see the module docstring).
        """
        dev, b = self.dev, self.b
        cap = self.max_iter if max_iter is None else int(max_iter)
        if cap > self.max_iter:
            raise ValueError(f"semirelaxed_fgw: max_iter={cap} above the "
                             f"allocated {self.max_iter}")
        it = 0
        while it < cap:
            chunk = min(k, cap - it)
            first = it + 1
            for j in range(chunk):
                self.iterate(first + j)
            dev.sync("gw_crit")
            c = dev.read("gw_crit", (3 * self.max_iter + 3,), b)
            for j in range(chunk):
                slot = 3 * (first + j - 1)
                rel, abs_d = float(c[slot + 1]), float(c[slot + 2])
                if rel < self.tol_rel or abs_d < self.tol_abs:
                    it = first + j
                    if verbose:
                        print(f"    stop at iteration {it}: rel {rel:.2e} "
                              f"abs {abs_d:.2e} cost {float(c[slot]):.10e}")
                    return it, True
            it += chunk
            if verbose:
                print(f"    it {it}: cost {float(c[3 * (it - 1)]):.10e} "
                      f"rel {float(c[3 * (it - 1) + 1]):.2e}")
        return it, False

    # ---- readouts -----------------------------------------------------
    def plan(self):
        return self.dev.read("gw_g", (self.n1, self.n2), self.b)

    def cost(self):
        return float(self.dev.read("gw_cost", (1,), self.b)[0])

    def loss_history(self, iters):
        c = self.dev.read("gw_crit", (3 * self.max_iter + 3,), self.b)
        return np.asarray(c[:3 * iters]).reshape(iters, 3)
