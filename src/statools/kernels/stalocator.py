"""stalocator: the adversarial domain-translation core, slice by slice.

Vendored (``STALocator/networks.py``, ``model.py``, ``train.py``). The pieces
ported here are the three the integration branch is built out of:

* ``discriminator`` (networks.py:46-65): x(20) -> 512 relu -> 512 relu -> 1,
  every W and b N(0, 0.1), and ``torch.clamp(score, -50, 50)`` *inside* the
  forward -- so the tensor the loss sees is post-clamp and its backward is
  exactly zero outside ``[-50, 50]``.
* the two GAN regimes of ``model.py:215-225``: warm-up (j <= 5) is
  ``mean(log(1 + exp(-s))) + mean(log(1 + exp(+s)))`` with no margin; after
  that each score is first clamped to ``[-5, 5]`` and the clamp's backward is
  again zero outside the band. This module drives one D on two inputs, which
  is exactly ``loss_D_A`` (``D_A(x_A)`` and ``D_A(x_BtoA)``).
* the ordering ``model.py:227-228`` then ``252-260``: D takes its Adam step,
  and the generator's term re-forwards the *updated* D. The check's witness
  measures how far the post-step score and input gradient move, so a port
  that evaluated the generator's term against the pre-step D cannot pass.

Two more independent slices, forward-only, because their kernels are new
wiring rather than new math:

* ``trans_plan_b`` (train.py:30-73): scipy's correlation/cosine cost in
  float64, cast to float32, ``P = exp(-cost/reg)``, then *exactly* ten
  alternating normalisations in the linear domain, ``p_t`` before ``p_s``.
  Not a converged Sinkhorn and not a log-domain one; both would be a
  different (more correct, wrong) plan.
* ``sliced_wasserstein_distance`` (train.py:75-138): 500 projections from
  numpy's ambient RNG, sort each projection's two point clouds, mean of the
  squared differences over ``K * batch``. The gradient rides back through
  both sorts' permutations.

The generator half is ``MLP`` plus ``JointStep``:

* ``encoder`` and ``generator`` (networks.py:10-44) are one net shape --
  ``relu(x @ W1.T + b1) @ W2.T + b2``, W then b N(0, 0.1), 512 hidden, no
  activation on the output. One ``MLP`` class serves all four (E_A, E_B, G_A,
  G_B) because ``n_latent == npcs``.
* ``JointStep`` is one iteration of ``Model.train``'s integration phase
  (model.py:194-263): the eight generator-side forwards, ``loss_D`` backwards
  and stepped, then ``loss_G = lamGAN*GAN + lamcos*cos + lamAE*AE +
  lamLA*LA + lamSWD*SWD`` backwards through the *updated* discriminators and
  stepped by the second Adam. Every per-element kernel it needs (MSE, cosine,
  colsum, wadd) is core's; the two modules it drives are ``Discriminator`` and
  ``SlicedW``/``OTPlan`` above, unchanged.

The float64 reference lives in ``check_stalocator.py``; nothing here imports
torch, scipy or POT.
"""
import numpy as np

from statools.kernels.core import HDR, Device, U, fbits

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


def attach(dev):
    """Compile this module's shaders onto an existing device, once.

    ``Device`` builds its pipelines from ``core.SHADERS``; a tool that needs a
    kernel of its own adds it the same way rather than editing core. The bind
    groups are cached by pipeline object, so a second attach would invalidate
    the first call's cache -- hence the guard, not a rebuild.
    """
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


# ---------------------------------------------------------------- D_A
class Discriminator:
    """``discriminator`` applied to two inputs, plus both GAN regimes.

    One instance is ``D_A`` in ``loss_D_A``: it scores ``x_A`` and ``x_BtoA``,
    sums the two rows, and its parameter gradients accumulate from both
    inputs. The weights are torch-layout ``(out, in)`` and every GEMM below
    reads them through the strides that layout implies.
    """

    def __init__(self, dev: Device, n, n_in=20, seed=0, H=512, lr=1e-3):
        attach(dev)
        self.dev = dev
        self.n, self.n_in, self.H, self.lr = int(n), int(n_in), int(H), lr
        self.t = 0
        rng = np.random.RandomState(seed)
        # networks.py:52-59: W then b, each N(0, 0.1), shapes (out, in)
        shapes = {"W1": (H, self.n_in), "b1": (H,), "W2": (H, H), "b2": (H,),
                  "W3": (1, H), "b3": (1,)}
        self.init = {}
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            self.init[k] = rng.normal(0.0, 0.1, shapes[k]).astype(np.float32)
        self.shape = shapes

        n, d, H = self.n, self.n_in, self.H
        b = {"xr": dev.buf((n, d)), "xf": dev.buf((n, d)),
             "stat": dev.up(np.array([0.0, 0.0, 1.0], np.float32))}
        for k in shapes:
            b[k] = dev.up(self.init[k])
            b["g" + k] = dev.buf(shapes[k])
            b["m_" + k] = dev.buf(shapes[k])
            b["v_" + k] = dev.buf(shapes[k])
        for p in ("r", "f"):
            for nm, sh in (("pre1", (n, H)), ("h1", (n, H)),
                           ("pre2", (n, H)), ("h2", (n, H)),
                           ("s", (n, 1)), ("z", (n, 1))):
                b[p + nm] = dev.buf(sh)
            b["dh2_" + p] = dev.buf((n, H))
            b["dpre2_" + p] = dev.buf((n, H))
            b["dh1_" + p] = dev.buf((n, H))
            b["dpre1_" + p] = dev.buf((n, H))
            b["dx" + p] = dev.buf((n, d))
        for reg in ("wu", "mg"):
            for p in ("r", "f"):
                b[f"rl_{reg}_{p}"] = dev.buf((n,))
                b[f"dz_{reg}_{p}"] = dev.buf((n, 1))
                b[f"ds_{reg}_{p}"] = dev.buf((n, 1))
                b[f"sum_{reg}_{p}"] = dev.buf(1)
        b.update({"gb3": dev.buf(1), "gb3f": dev.buf(1),
                  "gb2": dev.buf(H), "gb2f": dev.buf(H),
                  "gb1": dev.buf(H), "gb1f": dev.buf(H)})
        # the generator's re-forward after D's step, kept apart from the
        # pre-step tensors so the ordering witness has both
        for nm, sh in (("q_pre1", (n, H)), ("q_h1", (n, H)),
                       ("q_pre2", (n, H)), ("q_h2", (n, H)),
                       ("q_s", (n, 1)), ("q_z", (n, 1)),
                       ("q_dh2", (n, H)), ("q_dpre2", (n, H)),
                       ("q_dh1", (n, H)), ("q_dpre1", (n, H))):
            b[nm] = dev.buf(sh)
        b.update({"q_rl": dev.buf(n), "q_dz": dev.buf((n, 1)),
                  "q_ds": dev.buf((n, 1)), "q_sum": dev.buf(1),
                  "q_dx": dev.buf((n, d))})
        self.b = b

    # ---- one encoder: forward, both regimes, backward -----------------
    def _fwd(self, cp, p, x):
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        gh, sh = dev.grid(n * H)
        gs, ss = dev.grid(n)
        dev.gemm(cp, x, "W1", p + "pre1", n, H, d, A=(d, 1), B=(1, d),
                 scope=b)
        dev.dispatch(cp, "bias", ["b1", p + "pre1"], U(n * H, H, sh), gh,
                     scope=b)
        dev.dispatch(cp, "act", [p + "pre1", p + "h1"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, p + "h1", "W2", p + "pre2", n, H, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "bias", ["b2", p + "pre2"], U(n * H, H, sh), gh,
                     scope=b)
        dev.dispatch(cp, "act", [p + "pre2", p + "h2"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, p + "h2", "W3", p + "s", n, 1, H, A=(H, 1), B=(1, 1),
                 scope=b)
        dev.dispatch(cp, "bias", ["b3", p + "s"], U(n, 1, ss), gs, scope=b)
        # networks.py:65: the clamp is in the forward, so everything downstream
        # (loss, generator term, D_score) sees the clamped tensor
        dev.dispatch(cp, "stal_clamp", [p + "s", p + "z"],
                     U(n, fbits(-50.0), fbits(50.0), ss), gs, scope=b)

    def _gan(self, cp, z, rl, dz, sign, margin, p):
        dev, n = self.dev, self.n
        g, s = dev.grid(n)
        dev.dispatch(cp, "stal_gan", [z, rl, dz],
                     U(n, sign, s, 1 if margin else 0,
                       fbits(-5.0), fbits(5.0), fbits(1.0 / n)), g,
                     scope=self.b)
        dev.dispatch(cp, "sumv", [rl, "sum_" + p], U(n), 1, scope=self.b)

    def losses(self, cp):
        """Both regimes on both inputs, and the +-50 mask into ds_*."""
        dev, n = self.dev, self.n
        b = self.b
        for reg, margin in (("wu", False), ("mg", True)):
            self._gan(cp, "rz", f"rl_{reg}_r", f"dz_{reg}_r", 0, margin,
                      f"{reg}_r")
            self._gan(cp, "fz", f"rl_{reg}_f", f"dz_{reg}_f", 1, margin,
                      f"{reg}_f")
            g, s = dev.grid(n)
            for p in ("r", "f"):
                dev.dispatch(cp, "stal_clampg", [p + "s", f"dz_{reg}_{p}",
                                                 f"ds_{reg}_{p}"],
                             U(n, fbits(-50.0), fbits(50.0), s), g, scope=b)

    def backward(self, cp, reg):
        """d(loss_D_A)/d(params, inputs) for one regime. Weights are shared,
        so each GEMM accumulates both inputs' contributions."""
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        gh, sh = dev.grid(n * H)
        sr, sf = f"ds_{reg}_r", f"ds_{reg}_f"
        # score layer: s = h2 @ W3^T + b3
        dev.gemm(cp, sr, "rh2", "gW3", 1, H, n, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        dev.gemm(cp, sf, "fh2", "gW3", 1, H, n, A=(1, 1), B=(H, 1), acc=1,
                 scope=b)
        dev.dispatch(cp, "colsum", [sr, "gb3"], U(n, 1), 1, scope=b)
        dev.dispatch(cp, "colsum", [sf, "gb3f"], U(n, 1), 1, scope=b)
        dev.dispatch(cp, "vadd", ["gb3", "gb3f"], U(1, 0, 64), 1, scope=b)
        dev.gemm(cp, sr, "W3", "dh2_r", n, H, 1, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        dev.gemm(cp, sf, "W3", "dh2_f", n, H, 1, A=(1, 1), B=(H, 1), acc=0,
                 scope=b)
        for p in ("r", "f"):
            dev.dispatch(cp, "scale", [f"dh2_{p}", f"dpre2_{p}"],
                         U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
            dev.dispatch(cp, "actg", [p + "pre2", p + "h2", f"dpre2_{p}"],
                         U(n * H, 0, sh), gh, scope=b)
        # hidden layer 2: dW2 = dpre2^T @ h1
        dev.gemm(cp, "dpre2_r", "rh1", "gW2", H, H, n, A=(1, H), B=(H, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre2_f", "fh1", "gW2", H, H, n, A=(1, H), B=(H, 1),
                 acc=1, scope=b)
        dev.dispatch(cp, "colsum", ["dpre2_r", "gb2"], U(n, H), H, scope=b)
        dev.dispatch(cp, "colsum", ["dpre2_f", "gb2f"], U(n, H), H, scope=b)
        dev.dispatch(cp, "vadd", ["gb2", "gb2f"],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpre2_r", "W2", "dh1_r", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre2_f", "W2", "dh1_f", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        for p in ("r", "f"):
            dev.dispatch(cp, "scale", [f"dh1_{p}", f"dpre1_{p}"],
                         U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
            dev.dispatch(cp, "actg", [p + "pre1", p + "h1", f"dpre1_{p}"],
                         U(n * H, 0, sh), gh, scope=b)
        # input layer: dW1 = dpre1^T @ x
        dev.gemm(cp, "dpre1_r", "xr", "gW1", H, d, n, A=(1, H), B=(d, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre1_f", "xf", "gW1", H, d, n, A=(1, H), B=(d, 1),
                 acc=1, scope=b)
        dev.dispatch(cp, "colsum", ["dpre1_r", "gb1"], U(n, H), H, scope=b)
        dev.dispatch(cp, "colsum", ["dpre1_f", "gb1f"], U(n, H), H, scope=b)
        dev.dispatch(cp, "vadd", ["gb1", "gb1f"],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpre1_r", "W1", "dxr", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)
        dev.gemm(cp, "dpre1_f", "W1", "dxf", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)

    def run(self, reg="mg"):
        """Forward + both losses + backward. No optimiser step."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self._fwd(cp, "r", "xr")
        self._fwd(cp, "f", "xf")
        self.losses(cp)
        self.backward(cp, reg)
        cp.end()
        dev.submit(enc)

    def step_only(self):
        """One torch.optim.Adam(lr, weight_decay=0) step from the last grads."""
        dev, b = self.dev, self.b
        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for k in self.shape:
            ln = int(np.prod(self.shape[k]))
            dev.dispatch(cp, "adam", [k, "m_" + k, "v_" + k, "g" + k, "stat"],
                         U(ln, fbits(self.lr), 0, fbits(c1), fbits(c2)),
                         (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

    def gen_term(self, reg="mg"):
        """The generator's half of the GAN term, read *after* D's step.

        ``loss_GAN`` for D_A is ``mean(log(1 + exp(-D_A(x_BtoA))))`` with the
        same +-5 margin after warm-up (model.py:252-258), re-forwarding the D
        that ``optimizer_D.step()`` already moved.
        """
        dev, b, n, H, d = self.dev, self.b, self.n, self.H, self.n_in
        margin = reg == "mg"
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self._fwd(cp, "q_", "xf")
        g, s = dev.grid(n)
        dev.dispatch(cp, "stal_gan", ["q_z", "q_rl", "q_dz"],
                     U(n, 0, s, 1 if margin else 0,
                       fbits(-5.0), fbits(5.0), fbits(1.0 / n)), g, scope=b)
        dev.dispatch(cp, "sumv", ["q_rl", "q_sum"], U(n), 1, scope=b)
        dev.dispatch(cp, "stal_clampg", ["q_s", "q_dz", "q_ds"],
                     U(n, fbits(-50.0), fbits(50.0), s), g, scope=b)
        gh, sh = dev.grid(n * H)
        dev.gemm(cp, "q_ds", "W3", "q_dh2", n, H, 1, A=(1, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.dispatch(cp, "scale", ["q_dh2", "q_dpre2"],
                     U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
        dev.dispatch(cp, "actg", ["q_pre2", "q_h2", "q_dpre2"],
                     U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "q_dpre2", "W2", "q_dh1", n, H, H, A=(H, 1), B=(H, 1),
                 acc=0, scope=b)
        dev.dispatch(cp, "scale", ["q_dh1", "q_dpre1"],
                     U(n * H, fbits(1.0), fbits(0.0), sh), gh, scope=b)
        dev.dispatch(cp, "actg", ["q_pre1", "q_h1", "q_dpre1"],
                     U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "q_dpre1", "W1", "q_dx", n, d, H, A=(H, 1), B=(d, 1),
                 acc=0, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- IO and readouts ---------------------------------------------
    def set_inputs(self, x_real, x_fake):
        q = self.dev.queue
        q.write_buffer(self.b["xr"], 0,
                       np.ascontiguousarray(x_real, np.float32).tobytes())
        q.write_buffer(self.b["xf"], 0,
                       np.ascontiguousarray(x_fake, np.float32).tobytes())

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def loss(self, reg):
        """(sum_real + sum_fake) / n for one regime."""
        s = (float(self.read(f"sum_{reg}_r", (1,))[0])
             + float(self.read(f"sum_{reg}_f", (1,))[0]))
        return s / self.n

    def params(self):
        return {k: self.read(k, self.shape[k]) for k in self.shape}

    def grads(self):
        return {k: self.read("g" + k, self.shape[k]) for k in self.shape}


# ---------------------------------------------------------------- OT plan
class OTPlan:
    """``trans_plan_b``: the entropic plan after a fixed 10 linear-domain
    alternating normalisations (not a converged solve)."""

    def __init__(self, dev: Device, n, m, L, reg=0.1, itermax=10,
                 centered=True):
        attach(dev)
        self.dev = dev
        self.n, self.m, self.L = int(n), int(m), int(L)
        self.reg, self.itermax, self.centered = reg, int(itermax), centered
        n, m, L = self.n, self.m, self.L
        self.b = {"za": dev.buf((n, L)), "zb": dev.buf((m, L)),
                  "cost": dev.buf((n, m)), "P": dev.buf((n, m)),
                  "ps": dev.up(np.full((n,), 1.0 / n, np.float32)),
                  "pt": dev.up(np.full((m,), 1.0 / m, np.float32)),
                  "rm": dev.buf((m,)), "rn": dev.buf((n,)),
                  "plan": dev.buf((n, m))}

    def set_inputs(self, za, zb):
        q = self.dev.queue
        q.write_buffer(self.b["za"], 0,
                       np.ascontiguousarray(za, np.float32).tobytes())
        q.write_buffer(self.b["zb"], 0,
                       np.ascontiguousarray(zb, np.float32).tobytes())

    def run(self):
        dev, b, n, m, L = self.dev, self.b, self.n, self.m, self.L
        g, s = dev.grid(n * m)
        gn, sn = dev.grid(n)
        gm, sm = dev.grid(m)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "stal_corr", ["za", "zb", "cost"],
                     U(n * m, m, L, 1 if self.centered else 0, s), g, scope=b)
        dev.dispatch(cp, "stal_exp", ["cost", "P"],
                     U(n * m, fbits(self.reg), s), g, scope=b)
        for _ in range(self.itermax):
            # p_t = u_t / (P^T p_s), then p_s = u_s / (P p_t): exactly
            # train.py:67-69, p_t first
            dev.gemm(cp, "P", "ps", "rm", m, 1, n, A=(1, m), B=(1, 1),
                     scope=b)
            dev.dispatch(cp, "stal_recip", ["rm", "pt"],
                         U(m, fbits(1.0 / m), sm), gm, scope=b)
            dev.gemm(cp, "P", "pt", "rn", n, 1, m, A=(m, 1), B=(1, 1),
                     scope=b)
            dev.dispatch(cp, "stal_recip", ["rn", "ps"],
                         U(n, fbits(1.0 / n), sn), gn, scope=b)
        dev.dispatch(cp, "stal_plan", ["P", "ps", "pt", "plan"],
                     U(n * m, m, s), g, scope=b)
        cp.end()
        dev.submit(enc)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def cost(self):
        return self.read("cost", (self.n, self.m))

    def P(self):
        return self.read("P", (self.n, self.m))

    def ps(self):
        return self.read("ps", (self.n,))

    def pt(self):
        return self.read("pt", (self.m,))

    def plan(self):
        return self.read("plan", (self.n, self.m))


# ---------------------------------------------------------------- SWD
class SlicedW:
    """``sliced_wasserstein_distance`` between two latents, 500 projections,
    with the gradient routed back through both sorts."""

    def __init__(self, dev: Device, n, L, K=500):
        attach(dev)
        self.dev = dev
        self.n, self.L, self.K = int(n), int(L), int(K)
        self.S = 1 << int(np.ceil(np.log2(self.n)))
        if self.S > 1024:
            raise ValueError("bsort carries 1024 slots per row")
        n, L, K, S = self.n, self.L, self.K, self.S
        self.b = {"za": dev.buf((n, L)), "zb": dev.buf((n, L)),
                  "proj": dev.buf((K, L)),
                  "pza": dev.buf((K, n)), "pzb": dev.buf((K, n)),
                  "sza": dev.buf((K, S)), "szb": dev.buf((K, S)),
                  "ixa": dev.buf((K, S), np.uint32),
                  "ixb": dev.buf((K, S), np.uint32),
                  "ds": dev.buf((K, S)),
                  "dpa": dev.buf((K, n)), "dpb": dev.buf((K, n)),
                  "dza": dev.buf((n, L)), "dzb": dev.buf((n, L)),
                  "part": dev.buf(K), "sum": dev.buf(1)}

    def set_inputs(self, za, zb):
        q = self.dev.queue
        q.write_buffer(self.b["za"], 0,
                       np.ascontiguousarray(za, np.float32).tobytes())
        q.write_buffer(self.b["zb"], 0,
                       np.ascontiguousarray(zb, np.float32).tobytes())

    def run(self, proj):
        dev, b, n, L, K, S = self.dev, self.b, self.n, self.L, self.K, self.S
        dev.queue.write_buffer(b["proj"], 0,
                               np.ascontiguousarray(proj, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, "proj", "za", "pza", K, n, L, A=(L, 1), B=(1, L),
                 scope=b)
        dev.gemm(cp, "proj", "zb", "pzb", K, n, L, A=(L, 1), B=(1, L),
                 scope=b)
        dev.dispatch(cp, "bsort", ["pza", "sza", "ixa"], U(S, K, n, n), K,
                     scope=b)
        dev.dispatch(cp, "bsort", ["pzb", "szb", "ixb"], U(S, K, n, n), K,
                     scope=b)
        dev.dispatch(cp, "swd", ["sza", "szb", "ds", "part"], U(K, S, n), K,
                     scope=b)
        dev.dispatch(cp, "sumv", ["part", "sum"], U(K), 1, scope=b)
        sc = fbits(2.0 / (K * n))
        dev.dispatch(cp, "scat", ["ixa", "ds", "dpa"], U(K, n, sc, S),
                     (K * n + 63) // 64, scope=b)
        dev.dispatch(cp, "scat", ["ixb", "ds", "dpb"],
                     U(K, n, fbits(-2.0 / (K * n)), S), (K * n + 63) // 64,
                     scope=b)
        dev.gemm(cp, "dpa", "proj", "dza", n, L, K, A=(1, n), B=(L, 1),
                 scope=b)
        dev.gemm(cp, "dpb", "proj", "dzb", n, L, K, A=(1, n), B=(L, 1),
                 scope=b)
        cp.end()
        dev.submit(enc)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def value(self):
        return float(self.read("sum", (1,))[0]) / (self.K * self.n)

    def grads(self):
        return (self.read("dza", (self.n, self.L)),
                self.read("dzb", (self.n, self.L)))

    def sorted_rows(self):
        return (self.read("sza", (self.K, self.S)),
                self.read("szb", (self.K, self.S)))


# ---------------------------------------------------------------- E and G
class MLP:
    """``encoder`` (networks.py:10-26) and ``generator`` (networks.py:28-44).

    The two classes differ only in which way round their layers are: both are
    ``relu(x @ W1.T + b1) @ W2.T + b2`` with ``W1`` (512, d_in) and ``W2``
    (d_out, 512), every W and b drawn N(0, 0.1) in upstream's order (W then b,
    layer 1 then layer 2), and ReLU on the hidden layer only -- the output
    layer is linear, so the generator's output is a reconstruction with no
    sigmoid and the encoder's is the latent. The encoder is (npcs -> n_latent)
    and the generator is (n_latent -> n_input); with n_latent == npcs == 20
    they are the same shape, which is why one class serves all four.

    The backward accumulates into the parameter gradients (the caller clears
    them once per step) and leaves ``dX`` -- this net's input gradient -- in a
    per-call buffer, because every one of the four is differentiated several
    times per iteration and its input gradient is another net's output
    gradient.
    """

    def __init__(self, dev: Device, n, name, d_in, d_out, scope, tags,
                 seed=0, H=512):
        self.dev = dev
        self.n, self.name = int(n), name
        self.d_in, self.d_out, self.H = int(d_in), int(d_out), int(H)
        self.s = scope
        rng = np.random.RandomState(seed)
        self.init = {
            "W1": rng.normal(0.0, 0.1, (self.H, self.d_in)).astype(np.float32),
            "b1": rng.normal(0.0, 0.1, self.H).astype(np.float32),
            "W2": rng.normal(0.0, 0.1, (self.d_out, self.H)).astype(np.float32),
            "b2": rng.normal(0.0, 0.1, self.d_out).astype(np.float32)}
        self.shape = {k: v.shape for k, v in self.init.items()}
        for k, v in self.init.items():
            scope[self.nm(k)] = dev.up(v)
            for pre in ("g", "m_", "v_"):
                scope[self.nm(pre + k)] = dev.buf(v.shape)
        scope[self.nm("tmpb1")] = dev.buf(self.H)
        scope[self.nm("tmpb2")] = dev.buf(self.d_out)
        self.xin = {}
        for t in tags:
            for suf, shp in (("pre1", (self.n, self.H)),
                             ("h1", (self.n, self.H)),
                             ("dh", (self.n, self.H)),
                             ("dX", (self.n, self.d_in))):
                scope[self.nm(t + suf)] = dev.buf(shp)

    def nm(self, k):
        return f"{self.name}_{k}"

    def forward(self, cp, tag, xname, oname):
        """``oname`` (in the shared scope) = relu(x @ W1.T + b1) @ W2.T + b2."""
        dev, n, H, d_in, d_out = self.dev, self.n, self.H, self.d_in, self.d_out
        gh, sh = dev.grid(n * H)
        go, so = dev.grid(n * d_out)
        pre, h = self.nm(tag + "pre1"), self.nm(tag + "h1")
        self.xin[tag] = xname
        dev.gemm(cp, xname, self.nm("W1"), pre, n, H, d_in, A=(d_in, 1),
                 B=(1, d_in), scope=self.s)
        dev.dispatch(cp, "bias", [self.nm("b1"), pre], U(n * H, H, sh), gh,
                     scope=self.s)
        dev.dispatch(cp, "act", [pre, h], U(n * H, 0, sh), gh, scope=self.s)
        dev.gemm(cp, h, self.nm("W2"), oname, n, d_out, H, A=(H, 1), B=(1, H),
                 scope=self.s)
        dev.dispatch(cp, "bias", [self.nm("b2"), oname],
                     U(n * d_out, d_out, so), go, scope=self.s)

    def backward(self, cp, tag, gname):
        """Accumulate dL/dparam and leave dL/dx in ``<name>_<tag>_dX``."""
        dev, n, H, d_in, d_out = self.dev, self.n, self.H, self.d_in, self.d_out
        gh, sh = dev.grid(n * H)
        pre, h, dh = (self.nm(tag + "pre1"), self.nm(tag + "h1"),
                      self.nm(tag + "dh"))
        xname = self.xin[tag]
        # dW2 += g^T h1, db2 += sum_rows g          (torch: (n, d_out) -> (d_out,))
        # A is g as stored (n, d_out) read transposed: M is d_out, K is n
        dev.gemm(cp, gname, h, self.nm("gW2"), d_out, H, n, A=(1, d_out),
                 B=(H, 1), acc=1, scope=self.s)
        dev.dispatch(cp, "colsum", [gname, self.nm("tmpb2")], U(n, d_out),
                     d_out, scope=self.s)
        dev.dispatch(cp, "vadd", [self.nm("gb2"), self.nm("tmpb2")],
                     U(d_out, 0, ((d_out + 63) // 64) * 64),
                     (d_out + 63) // 64, scope=self.s)
        # dh1 = g @ W2, then the relu mask applied in place
        dev.gemm(cp, gname, self.nm("W2"), dh, n, H, d_out, A=(d_out, 1),
                 B=(H, 1), scope=self.s)
        dev.dispatch(cp, "actg", [pre, h, dh], U(n * H, 0, sh), gh,
                     scope=self.s)
        dev.gemm(cp, dh, xname, self.nm("gW1"), H, d_in, n, A=(1, H),
                 B=(d_in, 1), acc=1, scope=self.s)
        dev.dispatch(cp, "colsum", [dh, self.nm("tmpb1")], U(n, H), H,
                     scope=self.s)
        dev.dispatch(cp, "vadd", [self.nm("gb1"), self.nm("tmpb1")],
                     U(H, 0, ((H + 63) // 64) * 64), (H + 63) // 64,
                     scope=self.s)
        dev.gemm(cp, dh, self.nm("W1"), self.nm(tag + "dX"), n, d_in, H,
                 A=(H, 1), B=(d_in, 1), scope=self.s)

    def adam(self, cp, t, lr):
        """One torch.optim.Adam(lr, weight_decay=0) step, bias-corrected at t."""
        c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
        for k in ("W1", "b1", "W2", "b2"):
            ln = int(np.prod(self.shape[k]))
            self.dev.dispatch(
                cp, "adam", [self.nm(k), self.nm("m_" + k),
                             self.nm("v_" + k), self.nm("g" + k), "stat"],
                U(ln, fbits(lr), 0, fbits(c1), fbits(c2)),
                (ln + 63) // 64, scope=self.s)

    def params(self):
        return {k: self.dev.read(self.nm(k), self.shape[k], self.s)
                for k in self.shape}

    def grads(self):
        return {k: self.dev.read(self.nm("g" + k), self.shape[k], self.s)
                for k in self.shape}


class JointStep:
    """One iteration of ``Model.train``'s integration phase (model.py:194-263).

    Upstream's loop body, in its own order::

        z_A, z_B           = E_A(x_A), E_B(x_B)
        x_AtoB, x_BtoA     = G_B(z_A), G_A(z_B)
        x_Arecon, x_Brecon = G_A(z_A), G_B(z_B)
        z_AtoB, z_BtoA     = E_B(x_AtoB), E_A(x_BtoA)

        loss_D = loss_D_A + loss_D_B                  # two Ds, both regimes
        loss_D.backward(retain_graph=True); optimizer_D.step()

        loss_G = lamGAN*loss_GAN + lamcos*loss_cos + lamAE*loss_AE
                 + lamLA*loss_LA + lamSWD*loss_SWD
        optimizer_G.zero_grad(); loss_G.backward(); optimizer_G.step()

    ``loss_GAN`` reads the *post-step* discriminators (model.py:227-228 before
    252-258), which is ``Discriminator.gen_term``; its input gradient
    ``q_dx`` is the generator's GAN term and nothing else has to re-derive it.

    What the port has to state, because the text does not:

    * ``loss_cos`` is ``(1 - sum(F.normalize(x_out) * F.normalize(x_lin), 1))
      .mean()`` -- cosine *per row*, averaged over rows, not a mean over the
      flattened product. ``loss_AE`` and ``loss_LA`` are ``torch.mean`` over
      every element of an ``(n, d)`` tensor, so their gradients carry
      ``2/(n d)``.
    * The generator's backward passes through both discriminators, so D's
      parameter gradients would be non-zero in torch's graph -- but
      ``params_G`` (model.py:171) lists only E_A, E_B, G_A, G_B, and
      ``optimizer_G.zero_grad()`` runs first, so they are never applied. This
      port never forms them: ``gen_term`` writes only ``q_dx``.
    * ``loss_D`` is one backward over both discriminators and one
      ``optimizer_D.step``. Their parameter sets are disjoint and Adam's
      moment state is per-parameter, so two step calls -- each with its own
      identical step counter -- land the same parameters; the split is folded
      into the two ``Discriminator`` instances rather than a second path.
    * Each of E_A/E_B/G_A/G_B runs twice per iteration, and each run
      contributes to every one of that net's parameters, so the parameter
      gradients are cleared once per step and every backward accumulates.
    * The weights are applied where the gradients are summed (``wadd``), not
      inside the loss kernels, so each loss readout is the unweighted term and
      ``loss_G`` is the only weighted number.
    * ``z_A``/``z_B`` are shared with ``SlicedW`` and ``OTPlan`` by buffer, not
      by copy: ``self.b["zA"]`` is bound into their scopes. The transport plan
      is bookkeeping for ``Model.eval``, not part of any gradient (upstream's
      ``plan`` is detached numpy updated in place), so it can be switched off.

    ``preprocess`` (HVG, PCA, coordinate scaling) is out of scope: the step
    starts from the two embeddings.
    """

    def __init__(self, dev: Device, n, d=20, L=20, seed=0, H=512, lr=1e-3,
                 K=500, ot=True, reg=0.1, lamGAN=1.0, lamcos=20.0,
                 lamAE=10.0, lamLA=10.0, lamSWD=5.0):
        attach(dev)
        self.dev = dev
        self.n, self.d, self.L, self.H = int(n), int(d), int(L), int(H)
        self.lr, self.K, self.ot = lr, int(K), bool(ot)
        self.lam = {"gan": lamGAN, "cos": lamcos, "ae": lamAE,
                    "la": lamLA, "swd": lamSWD}
        n, d, L = self.n, self.d, self.L
        self.g_nd, self.s_nd = dev.grid(n * d)
        self.g_nl, self.s_nl = dev.grid(n * L)
        b = {}
        for nm, shp in (("xA", (n, d)), ("xB", (n, d)),
                        ("zA", (n, L)), ("zB", (n, L)),
                        ("xAtoB", (n, d)), ("xBtoA", (n, d)),
                        ("xArecon", (n, d)), ("xBrecon", (n, d)),
                        ("zAtoB", (n, L)), ("zBtoA", (n, L)),
                        ("dxAtoB", (n, d)), ("dxBtoA", (n, d)),
                        ("dzA", (n, L)), ("dzB", (n, L)),
                        ("gAtoB", (n, L)), ("gBtoA", (n, L)),
                        ("grecA", (n, d)), ("grecB", (n, d)),
                        ("gcosA", (n, d)), ("gcosB", (n, d)),
                        ("mseA", (n, d)), ("mseB", (n, d)),
                        ("mseLA", (n, L)), ("mseLB", (n, L))):
            b[nm] = dev.buf(shp)
        for nm, ln in (("paeA", self.g_nd), ("paeB", self.g_nd),
                       ("plaA", self.g_nl), ("plaB", self.g_nl),
                       ("pcosA", n), ("pcosB", n)):
            b[nm] = dev.buf(ln)
        for nm in ("saeA", "saeB", "slaA", "slaB", "scosA", "scosB"):
            b[nm] = dev.buf(1)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        self.b = b
        self.EA = MLP(dev, n, "EA", d, L, b, ("z", "bt"), seed=seed)
        self.EB = MLP(dev, n, "EB", d, L, b, ("z", "ab"), seed=seed + 1)
        self.GA = MLP(dev, n, "GA", L, d, b, ("bt", "rec"), seed=seed + 2)
        self.GB = MLP(dev, n, "GB", L, d, b, ("ab", "rec"), seed=seed + 3)
        self.mlps = (self.EA, self.EB, self.GA, self.GB)
        self.DA = Discriminator(dev, n, d, seed=seed + 4, H=H, lr=lr)
        self.DB = Discriminator(dev, n, d, seed=seed + 5, H=H, lr=lr)
        # D_A scores (x_A real, x_BtoA fake) and D_B (x_B, x_AtoB): the two
        # fakes are the generators' live outputs, bound rather than copied
        self.DA.b["xr"], self.DA.b["xf"] = b["xA"], b["xBtoA"]
        self.DB.b["xr"], self.DB.b["xf"] = b["xB"], b["xAtoB"]
        self.SW = SlicedW(dev, n, L, K=K)
        self.SW.b["za"], self.SW.b["zb"] = b["zA"], b["zB"]
        self.OT = OTPlan(dev, n, n, L, reg=reg) if self.ot else None
        if self.ot:
            self.OT.b["za"], self.OT.b["zb"] = b["zA"], b["zB"]
        # cross-scope aliases: one wadd/read can then name the source and the
        # accumulator in this module's own scope
        b["dA_qdx"], b["dB_qdx"] = self.DA.b["q_dx"], self.DB.b["q_dx"]
        b["sw_dza"], b["sw_dzb"] = self.SW.b["dza"], self.SW.b["dzb"]
        self.rng = np.random.RandomState(seed + 7)
        self.proj = None
        self.t = 0
        self.losses_ = {}

    # ---- the step ------------------------------------------------------
    def set_inputs(self, x_A, x_B):
        q = self.dev.queue
        q.write_buffer(self.b["xA"], 0,
                       np.ascontiguousarray(x_A, np.float32).tobytes())
        q.write_buffer(self.b["xB"], 0,
                       np.ascontiguousarray(x_B, np.float32).tobytes())

    def _wadd(self, cp, src, w, dst, length):
        """dst += w * src, both in this module's scope."""
        self.dev.dispatch(cp, "wadd", [src, dst], U(length, fbits(w)),
                          (length + 63) // 64, scope=self.b)

    def _mse(self, cp, r, x, d, part, spart, ln, groups, stride):
        """d = 2(R - X)/ln and spart = sum (R - X)^2, the mean's gradients."""
        self.dev.dispatch(cp, "mse", [r, x, d, part],
                          U(ln, fbits(2.0 / ln), stride), groups, scope=self.b)
        self.dev.dispatch(cp, "sumv", [part, spart], U(groups), 1,
                          scope=self.b)

    def step(self, reg="mg", proj=None):
        """Forward, both losses, both backwards, both Adam steps.

        ``reg`` is ``"wu"`` for model.py:213's warm-up (j <= 5, no +-5 margin)
        and ``"mg"`` after it. ``proj`` is the SWD projection matrix; left out,
        it is drawn here the way ``rand_projections`` draws it, and kept in
        ``self.proj`` so the caller can reproduce the term.
        """
        dev, b, n, d, L = self.dev, self.b, self.n, self.d, self.L
        lam = self.lam
        if proj is None:
            w = self.rng.normal(size=(self.K, L))
            proj = w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))
        self.proj = np.ascontiguousarray(proj, np.float32)

        # -- generator-side forward, in model.py:196-209's order ----------
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self.EA.forward(cp, "z", "xA", "zA")
        self.EB.forward(cp, "z", "xB", "zB")
        self.GB.forward(cp, "ab", "zA", "xAtoB")
        self.GA.forward(cp, "bt", "zB", "xBtoA")
        self.GA.forward(cp, "rec", "zA", "xArecon")
        self.GB.forward(cp, "rec", "zB", "xBrecon")
        self.EB.forward(cp, "ab", "xAtoB", "zAtoB")
        self.EA.forward(cp, "bt", "xBtoA", "zBtoA")
        cp.end()
        dev.submit(enc)

        # -- the SWD term and the plan read the pre-step latents ----------
        self.SW.run(self.proj)
        if self.ot:
            self.OT.run()

        # -- the discriminators move first (model.py:212-228) ------------
        for D in (self.DA, self.DB):
            D.run(reg)
            D.step_only()
            D.gen_term(reg)

        # -- loss_G's backward (model.py:230-263) ------------------------
        enc = dev.create_command_encoder()
        for nm in ("dxAtoB", "dxBtoA", "dzA", "dzB", "gAtoB", "gBtoA",
                   "grecA", "grecB"):
            enc.clear_buffer(b[nm], 0, b[nm].size)
        for m in self.mlps:
            for k in ("W1", "b1", "W2", "b2"):
                g = b[m.nm("g" + k)]
                enc.clear_buffer(g, 0, g.size)
        cp = dev.pass_(enc)
        # loss_GAN: d/d(fake) read off the post-step discriminators, and the
        # only contribution those two backward passes leave behind
        self._wadd(cp, "dA_qdx", lam["gan"], "dxBtoA", n * d)
        self._wadd(cp, "dB_qdx", lam["gan"], "dxAtoB", n * d)
        # loss_cos (model.py:234-236): per row, mean over rows
        for tag, xs, ys in (("A", "xAtoB", "xA"), ("B", "xBtoA", "xB")):
            dev.dispatch(cp, "cosg", [xs, ys, "gcos" + tag, "pcos" + tag],
                         U(n, d, fbits(1.0 / n)), n, scope=b)
            dev.dispatch(cp, "sumv", ["pcos" + tag, "scos" + tag], U(n), 1,
                         scope=b)
        self._wadd(cp, "gcosA", lam["cos"], "dxAtoB", n * d)
        self._wadd(cp, "gcosB", lam["cos"], "dxBtoA", n * d)
        # loss_AE (model.py:230-232) and loss_LA (model.py:238-240). LA's
        # identity path moves z_A (resp. z_B) the other way, which is the same
        # MSE buffer with the opposite weight
        self._mse(cp, "xArecon", "xA", "mseA", "paeA", "saeA", n * d,
                  self.g_nd, self.s_nd)
        self._mse(cp, "xBrecon", "xB", "mseB", "paeB", "saeB", n * d,
                  self.g_nd, self.s_nd)
        self._mse(cp, "zAtoB", "zA", "mseLA", "plaA", "slaA", n * L,
                  self.g_nl, self.s_nl)
        self._mse(cp, "zBtoA", "zB", "mseLB", "plaB", "slaB", n * L,
                  self.g_nl, self.s_nl)
        self._wadd(cp, "mseA", lam["ae"], "grecA", n * d)
        self._wadd(cp, "mseB", lam["ae"], "grecB", n * d)
        for src, g, dz in (("mseLA", "gAtoB", "dzA"),
                           ("mseLB", "gBtoA", "dzB")):
            self._wadd(cp, src, lam["la"], g, n * L)
            self._wadd(cp, src, -lam["la"], dz, n * L)
        # loss_SWD (model.py:242), from the buffers SlicedW left behind
        self._wadd(cp, "sw_dza", lam["swd"], "dzA", n * L)
        self._wadd(cp, "sw_dzb", lam["swd"], "dzB", n * L)
        # E_A/E_B on their x_AtoB / x_BtoA call: the latent-alignment gradient
        # enters here, and what leaves is one more term of the fakes' gradient
        self.EB.backward(cp, "ab", "gAtoB")
        self._wadd(cp, "EB_abdX", 1.0, "dxAtoB", n * d)
        self.EA.backward(cp, "bt", "gBtoA")
        self._wadd(cp, "EA_btdX", 1.0, "dxBtoA", n * d)
        # the generators, on the completed fake gradients
        self.GA.backward(cp, "rec", "grecA")
        self._wadd(cp, "GA_recdX", 1.0, "dzA", n * L)
        self.GA.backward(cp, "bt", "dxBtoA")
        self._wadd(cp, "GA_btdX", 1.0, "dzB", n * L)
        self.GB.backward(cp, "ab", "dxAtoB")
        self._wadd(cp, "GB_abdX", 1.0, "dzA", n * L)
        self.GB.backward(cp, "rec", "grecB")
        self._wadd(cp, "GB_recdX", 1.0, "dzB", n * L)
        # and the encoders on the summed latents
        self.EA.backward(cp, "z", "dzA")
        self.EB.backward(cp, "z", "dzB")
        self.t += 1
        for m in self.mlps:
            m.adam(cp, self.t, self.lr)
        cp.end()
        dev.submit(enc)

        # -- readouts ----------------------------------------------------
        def q(nm):
            return float(self.read(nm, (1,))[0])

        self.losses_ = {
            "D_A": self.DA.loss(reg), "D_B": self.DB.loss(reg),
            "GAN": self._gan_sum("DA") / n + self._gan_sum("DB") / n,
            # the MSE kernels leave the *sum* of squares in their partials;
            # torch.mean divides by the element count
            "AE": (q("saeA") + q("saeB")) / (n * d),
            "cos": q("scosA") + q("scosB"),
            "LA": (q("slaA") + q("slaB")) / (n * L),
            "SWD": self.SW.value()}
        self.losses_["D"] = self.losses_["D_A"] + self.losses_["D_B"]
        self.losses_["G"] = (lam["gan"] * self.losses_["GAN"]
                             + lam["cos"] * self.losses_["cos"]
                             + lam["ae"] * self.losses_["AE"]
                             + lam["la"] * self.losses_["LA"]
                             + lam["swd"] * self.losses_["SWD"])
        return dict(self.losses_)

    def _gan_sum(self, which):
        """The generator's half of loss_GAN, summed over rows (``q_sum``)."""
        D = self.DA if which == "DA" else self.DB
        return float(self.dev.read("q_sum", (1,), D.b)[0])

    # ---- readouts ------------------------------------------------------
    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def params(self):
        return {m.name: m.params() for m in self.mlps}

    def grads(self):
        return {m.name: m.grads() for m in self.mlps}

    def init(self):
        return {m.name: {k: v for k, v in m.init.items()} for m in self.mlps}

    def plan(self):
        return self.OT.plan() if self.ot else None

    def encode(self, x, chunk=200, which="A"):
        """``E_A(x)`` or ``E_B(x)`` for any number of rows, chunked.

        Neither encoder has batch norm, so a row's output does not depend on
        which other rows share its batch -- chunking is exact here, unlike
        ``E_s`` (see ``SiteStep.localize``). ``which`` is not cosmetic: the
        localization phase consumes ``z_B = E_B(x_B)``, and feeding it
        ``E_A``'s output trains the site network against the wrong latent.
        """
        dev, x = self.dev, np.ascontiguousarray(x, np.float32)
        net = self.EA if which == "A" else self.EB
        xin, zout = (("xA", "zA") if which == "A" else ("xB", "zB"))
        out = np.empty((x.shape[0], self.L), np.float32)
        step = min(int(chunk), self.n)
        for lo in range(0, x.shape[0], step):
            hi = min(lo + step, x.shape[0])
            dev.queue.write_buffer(self.b[xin], 0, x[lo:hi].tobytes())
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            net.forward(cp, "z", xin, zout)
            cp.end()
            dev.submit(enc)
            out[lo:hi] = dev.read(zout, (hi - lo, self.L), self.b)
        return out


# --------------------------------------------------------- localization phase
def _write(dev, buf, arr):
    dev.queue.write_buffer(buf, 0,
                           np.ascontiguousarray(arr, np.float32).tobytes())


SITE_ENC = (1000, 500, 50, 10)     # networks.py:73-75
SITE_DEC = (10, 50, 500, 1000)     # networks.py:100-103


class BNStack:
    """``encoder_site`` / ``decoder_site`` (networks.py:67-130).

    Four ``Linear -> BatchNorm1d -> ReLU`` layers and then a linear head -- the
    heads are linear in both nets (``return self.fc5(h4)``, ``return
    self.fc10(h9)``): the coordinate is not squashed and the reconstructed
    latent is not clipped. ``fc5`` takes 10 -> n_coord, ``fc10`` 1000 -> L.

    Batch norm keeps **no running estimates**. Upstream's site phase trains
    with the modules in train mode and ``Model.eval`` never calls ``.eval()``
    either (model.py:317-334), so every forward -- training or inference --
    normalises by the batch it is handed. That is why inference over all
    reference cells is one batch here and not chunks: chunking would normalise
    each chunk by its own statistics and quietly change ``map_A``.
    """

    def __init__(self, dev: Device, n, name, widths, d_in, d_out, seed,
                 scope, src, out=None, train=True):
        self.dev, self.n, self.name, self.scope = dev, int(n), name, scope
        self.train = train
        self.layer, self.arch, self.order = {}, {}, []
        rng = np.random.RandomState(seed)
        k, tag_src = int(d_in), src
        for i, w in enumerate(widths):
            tag = f"{name}{i + 1}"
            self._mk(tag, tag_src, k, int(w), "h", rng)
            self.order.append(tag)
            k, tag_src = int(w), tag
        tag = f"{name}{len(widths) + 1}"
        self._mk(tag, tag_src, k, int(d_out), "o", rng)
        self.order.append(tag)
        # the head writes into the caller's buffer when one is named
        self.out = out or f"{tag}_h"

    def _mk(self, tag, xin, k, out, kind, rng):
        """One ``nn.Linear`` plus its ``BatchNorm1d``, in the caller's scope."""
        b, dev = self.scope, self.dev
        r = 1.0 / np.sqrt(k)                       # nn.Linear's default init
        W = rng.uniform(-r, r, (k, out)).astype(np.float32)
        bias = rng.uniform(-r, r, out).astype(np.float32)
        b[f"{tag}_W"], b[f"{tag}_b"] = dev.up(W), dev.up(bias)
        b[f"{tag}_gamma"] = dev.up(np.ones(out, np.float32))
        b[f"{tag}_beta"] = dev.up(np.zeros(out, np.float32))
        for nm, shp in (("xp", (self.n, out)), ("y", (self.n, out)),
                        ("h", (self.n, out)), ("g", (self.n, out)),
                        ("dh", (self.n, out)), ("xh", (self.n, out))):
            b[f"{tag}_{nm}"] = dev.buf(shp)
        b[f"{tag}_bnstat"] = dev.buf(2 * out)
        shapes = {"W": (k, out), "b": (out,), "gamma": (out,),
                  "beta": (out,)}
        if not self.train:
            # inference: no gradients, no Adam moments. At 10,000 rows the
            # 1000-wide layer alone is 40 MB per tensor, so carrying three
            # unused families would triple the footprint of a forward pass.
            self.layer[tag] = {"xin": xin, "k": k, "w": int(out),
                               "kind": kind}
            self.arch[tag] = shapes
            return
        for nm in ("g_W", "g_b", "g_gamma", "g_beta"):
            b[f"{tag}_{nm}"] = dev.buf(shapes[nm[2:]])
        for nm, shp in shapes.items():
            b[f"{tag}_m_{nm}"] = dev.buf(shp)
            b[f"{tag}_v_{nm}"] = dev.buf(shp)
        self.layer[tag] = {"xin": xin, "k": k, "w": int(out), "kind": kind}
        self.arch[tag] = shapes

    def _src(self, tag):
        xin = self.layer[tag]["xin"]
        return f"{xin}_h" if xin in self.layer else xin

    def _fwd(self, cp, tag):
        dev, sc, n = self.dev, self.scope, self.n
        k, w, kind = self.layer[tag]["k"], self.layer[tag]["w"], \
            self.layer[tag]["kind"]
        dev.gemm(cp, self._src(tag), f"{tag}_W", f"{tag}_xp", n, w, k,
                 A=(k, 1), B=(w, 1), scope=sc)
        gb, sb = dev.grid(n * w)
        dev.dispatch(cp, "bias", [f"{tag}_b", f"{tag}_xp"], U(n * w, w, sb),
                     gb, scope=sc)
        if kind == "h":
            dev.dispatch(cp, "bnstats",
                         [f"{tag}_xp", f"{tag}_gamma", f"{tag}_beta",
                          f"{tag}_xh", f"{tag}_y", f"{tag}_bnstat"],
                         U(n, w), w, scope=sc)
            src, act = f"{tag}_y", 0
        else:
            src, act = f"{tag}_xp", 4
        dst = self.out if tag == self.order[-1] else f"{tag}_h"
        dev.dispatch(cp, "act", [src, dst], U(n * w, act, sb), gb, scope=sc)

    def _bwd(self, cp, tag, dh, dxin):
        dev, sc, n = self.dev, self.scope, self.n
        k, w, kind = self.layer[tag]["k"], self.layer[tag]["w"], \
            self.layer[tag]["kind"]
        gb, sb = dev.grid(n * w)
        dev.dispatch(cp, "scale", [dh, f"{tag}_g"],
                     U(n * w, fbits(1.0), fbits(0.0), sb), gb, scope=sc)
        if kind == "h":
            dev.dispatch(cp, "actg", [f"{tag}_y", f"{tag}_h", f"{tag}_g"],
                         U(n * w, 0, sb), gb, scope=sc)
            dev.dispatch(cp, "bnback",
                         [f"{tag}_g", f"{tag}_xh", f"{tag}_gamma",
                          f"{tag}_bnstat", f"{tag}_g_gamma",
                          f"{tag}_g_beta"], U(n, w), w, scope=sc)
        else:
            dev.dispatch(cp, "actg", [f"{tag}_xp", f"{tag}_h", f"{tag}_g"],
                         U(n * w, 4, sb), gb, scope=sc)
        dev.gemm(cp, self._src(tag), f"{tag}_g", f"{tag}_g_W", k, w, n,
                 A=(1, k), B=(w, 1), acc=0, scope=sc)
        dev.dispatch(cp, "colsum", [f"{tag}_g", f"{tag}_g_b"], U(n, w), w,
                     scope=sc)
        dev.gemm(cp, f"{tag}_g", f"{tag}_W", dxin, n, k, w,
                 A=(w, 1), B=(1, w), acc=0, scope=sc)

    def forward(self, cp):
        for tag in self.order:
            self._fwd(cp, tag)

    def backward(self, cp, dout, din):
        for i in reversed(range(len(self.order))):
            tag = self.order[i]
            # layer i+1 wrote its input gradient into *this* layer's dh
            # buffer (see the dxin argument below), so layer i reads its own
            dh = dout if i == len(self.order) - 1 else f"{self.order[i]}_dh"
            dx = din if i == 0 else f"{self.order[i - 1]}_dh"
            self._bwd(cp, tag, dh, dx)

    def params(self):
        out = {}
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                out[f"{tag}_{nm}"] = self.dev.read(f"{tag}_{nm}", shp,
                                                   self.scope)
        return out

    def grads(self):
        out = {}
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                out[f"{tag}_{nm}"] = self.dev.read(f"{tag}_g_{nm}", shp,
                                                   self.scope)
        return out

    def copy_weights_from(self, other):
        """Copy W/b/gamma/beta out of a stack with the same widths."""
        for tag in self.order:
            for nm, shp in self.arch[tag].items():
                arr = other.dev.read(f"{tag}_{nm}", shp, other.scope)
                self.dev.queue.write_buffer(
                    self.scope[f"{tag}_{nm}"], 0,
                    np.ascontiguousarray(arr, np.float32).tobytes())
        self.dev.queue.submit([])


class SiteStep:
    """The localization half of ``Model.train`` (model.py:265-276).

    ::

        z_B      = E_B(x_B)                        # from the integration phase
        m_B      = E_s(z_B)                        # the predicted coordinate
        s_Brecon = D_s(m_B)
        loss_lat = L1(m_B, c_B)       + 0.1 * SWD(m_B, c_B)
        loss_rec = MSE(s_Brecon, z_B) + 0.1 * L1(s_Brecon, z_B)
        loss_S   = lambdalat * loss_lat + lambdarec * loss_rec
        optimizer_S.step()

    ``loss1 = nn.L1Loss()``, ``loss2 = nn.MSELoss()`` (train.py:13-14), both
    means, so every gradient carries ``1/(n*width)``. The two hardcoded ``0.1``
    factors scale their own halves, as in ``stage``: ``w_swd`` the Wasserstein
    term inside ``loss_lat``, ``w_l1`` the L1 term inside ``loss_rec``.

    ``lambdalat``/``lambdarec`` are this phase's weights (the tutorial's 10 and
    0.1). The integration phase never sees them; its reconstruction weight is
    ``lambdaAE``, and feeding one for the other is a 100x error that reads as a
    collapsed discriminator.
    """

    def __init__(self, dev: Device, n, L=20, n_coord=2, seed=0, lr=1e-3,
                 K=500, lambdalat=10.0, lambdarec=0.1, w_swd=0.1,
                 w_l1=0.1):
        attach(dev)
        self.dev = dev
        self.n, self.L, self.C = int(n), int(L), int(n_coord)
        self.lr, self.K = lr, int(K)
        self.lambdalat, self.lambdarec = lambdalat, lambdarec
        self.w_swd, self.w_l1 = w_swd, w_l1
        n, L, C = self.n, self.L, self.C
        b = {}
        for nm, shp in (("z", (n, L)), ("c", (n, C)), ("m", (n, C)),
                        ("rec", (n, L)), ("dm", (n, C)), ("drec", (n, L)),
                        ("drec_mse", (n, L)), ("drec_l1", (n, L)),
                        ("dz", (n, L)), ("dzs", (n, C))):
            b[nm] = dev.buf(shp)
        for nm in ("pl_l1m", "pl_mse", "pl_l1r"):
            b[nm] = dev.buf(1)
        # S[2] is Adam's gradient-clip coefficient; the site phase clips
        # nothing, so it stays 1.0
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0, 0.0], np.float32))
        self.b = b
        self.ES = BNStack(dev, n, "ES", SITE_ENC, L, C, seed, b, "z", out="m")
        self.DS = BNStack(dev, n, "DS", SITE_DEC, C, L, seed + 1, b, "m",
                          out="rec")
        self.SW = SlicedW(dev, n, C, K=self.K)
        # the sliced term reads the very buffers E_s just wrote, and its
        # gradient is one more contribution to dL/dm -- bound, not copied
        self.SW.b["za"], self.SW.b["zb"] = b["m"], b["c"]
        b["sw_dm"] = self.SW.b["dza"]
        self.rng = np.random.RandomState(seed + 7)
        self.t = 0
        self.losses_ = {}

    def set_inputs(self, z, c):
        q = self.dev.queue
        q.write_buffer(self.b["z"], 0,
                       np.ascontiguousarray(z, np.float32).tobytes())
        q.write_buffer(self.b["c"], 0,
                       np.ascontiguousarray(c, np.float32).tobytes())

    def _wadd(self, cp, src, w, dst, length):
        self.dev.dispatch(cp, "wadd", [src, dst], U(length, fbits(w)),
                          (length + 63) // 64, scope=self.b)

    def step(self, proj=None):
        """Forward, both losses, both backwards, one Adam over E_s and D_s."""
        dev, b, n, L, C = self.dev, self.b, self.n, self.L, self.C
        if proj is None:
            w = self.rng.normal(size=(self.K, C))
            proj = w / np.sqrt((w ** 2).sum(axis=1, keepdims=True))
        self.proj = np.ascontiguousarray(proj, np.float32)

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        self.ES.forward(cp)
        self.DS.forward(cp)
        cp.end()
        dev.submit(enc)

        self.SW.run(self.proj)

        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        # loss_lat's L1 half: dL1/dm = lambdalat * sign / (n*C)
        dev.dispatch(cp, "l1", ["m", "c", "dm", "pl_l1m"],
                     U(n * C, fbits(self.lambdalat / (n * C)), 64), 1,
                     scope=b)
        # loss_rec: MSE weighted by lambdarec, plus 0.1 * L1 under the same
        dev.dispatch(cp, "mse", ["rec", "z", "drec_mse", "pl_mse"],
                     U(n * L, fbits(2.0 * self.lambdarec / (n * L)), 64), 1,
                     scope=b)
        dev.dispatch(cp, "l1", ["rec", "z", "drec_l1", "pl_l1r"],
                     U(n * L, fbits(self.w_l1 * self.lambdarec / (n * L)),
                       64), 1, scope=b)
        # ``scale`` sweeps with a grid stride: with the group count in the
        # dispatch, the stride has to be groups*64, or every element is
        # revisited and an acc=1 pass adds it once per pass
        gd, sd = dev.grid(n * L)
        dev.dispatch(cp, "scale", ["drec_mse", "drec"],
                     U(n * L, fbits(1.0), fbits(0.0), sd), gd, scope=b)
        dev.dispatch(cp, "scale", ["drec_l1", "drec"],
                     U(n * L, fbits(1.0), fbits(1.0), sd), gd, scope=b)
        # the sliced-Wasserstein term inside loss_lat (weight lambdalat*0.1)
        self._wadd(cp, "sw_dm", self.lambdalat * self.w_swd, "dm", n * C)
        # D_s's input gradient is not needed -- loss_lat already states dL/dm
        # in closed form -- so it lands in a scratch buffer
        self.DS.backward(cp, "drec", "dzs")
        self.ES.backward(cp, "dm", "dz")
        cp.end()
        dev.submit(enc)

        self.t += 1
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        for stack in (self.ES, self.DS):
            for tag in stack.order:
                for nm, shp in stack.arch[tag].items():
                    ln = int(np.prod(shp))
                    dev.dispatch(cp, "adam",
                                 [f"{tag}_{nm}", f"{tag}_m_{nm}",
                                  f"{tag}_v_{nm}", f"{tag}_g_{nm}", "stat"],
                                 U(ln, fbits(self.lr), 0, fbits(c1), fbits(c2)),
                                 (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

        def q(nm):
            return float(self.read(nm, (1,))[0])

        # the kernels leave *sums* in their partials; nn.L1Loss/nn.MSELoss are
        # means, so every readout divides by its element count
        self.losses_ = {"L1_lat": q("pl_l1m") / (n * C),
                        "SWD": self.SW.value(),
                        "MSE": q("pl_mse") / (n * L),
                        "L1_rec": q("pl_l1r") / (n * L)}
        lat = self.losses_["L1_lat"] + self.w_swd * self.losses_["SWD"]
        rec = self.losses_["MSE"] + self.w_l1 * self.losses_["L1_rec"]
        self.losses_["lat"], self.losses_["rec"] = lat, rec
        self.losses_["S"] = self.lambdalat * lat + self.lambdarec * rec
        return dict(self.losses_)

    def read(self, name, shape):
        return self.dev.read(name, shape, self.b)

    def localize(self, z_all):
        """``E_s`` over every reference cell in *one* batch.

        The batch-norm statistics are the batch's (see ``BNStack``), so this
        cannot be chunked the way ``JointStep.encode`` can.
        """
        n_all = len(z_all)
        dev = self.dev
        # The inference stack is built into the same scope, and its
        # constructor registers fresh buffers under the same names -- so the
        # trained weights have to be read out first and written back after.
        # Copying "from the training stack" afterwards would copy the new
        # stack's own random init onto itself.
        snap = self.ES.params()
        self.b["zin"] = dev.buf((n_all, self.L))
        self.b["mbig"] = dev.buf((n_all, self.C))
        big = BNStack(dev, n_all, "ES", SITE_ENC, self.L, self.C, 0, self.b,
                      "zin", out="mbig", train=False)
        for tag in big.order:
            for nm in big.arch[tag]:
                _write(dev, self.b[f"{tag}_{nm}"], snap[f"{tag}_{nm}"])
        dev.queue.write_buffer(self.b["zin"], 0,
                               np.ascontiguousarray(z_all, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        big.forward(cp)
        cp.end()
        dev.submit(enc)
        return np.asarray(dev.read(big.out, (n_all, self.C), self.b))
