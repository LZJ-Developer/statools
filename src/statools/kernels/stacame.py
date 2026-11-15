"""stacame's two numeric pieces on the wgpu path: the RBF-kernel MMD that
contrasts one species' cells with the cells outside it, and the multi-class
discriminator of the GAN domain-confusion term.

Upstream is ``STACAME/STACAME.py`` ``RBF``, ``MMDLoss`` (lines 13-46) and
``MultiClassDiscriminator`` (lines 305-325), called from ``joint_train`` (lines
620-738). Both are cast to float32 and resident: buffers are allocated once,
one call is one encoder, and nothing is read back inside a call.

MMD.  For X (n x d) and Y (m x d), Z = vstack([X, Y]) and N = n + m::

    d2      = clamp(norms_i + norms_j - 2 z_i.z_j, min=0)      (cdist, mm form)
    bw      = sum(d2) / (N^2 - N)                              (a constant)
    K_ij    = sum_k exp(-d2_ij / (bw * 2**(k-2))),  k = 0..4
    value   = mean(K[:n,:n]) - 2 mean(K[:n,n:]) + mean(K[n:,n:])

and the gradient flows to both X and Y. Three decisions the upstream text does
not spell out, all of them upstream's own:

* **The bandwidth is detached.**  ``RBF.get_bandwidth`` reads
  ``L2_distances.data``, so autograd sees a constant: no derivative runs
  through ``bw``. This port computes ``bw`` on the device and treats it the
  same way. A real MMD bandwidth is a hyperparameter, not a parameter, so this
  is also the mathematically intended reading -- but it *is* a choice, and the
  check's central-difference witness freezes ``bw`` at the base point to
  differentiate the same function autograd does.
* **The clamp is torch's.**  ``cdist`` takes the mm form above ~25 samples, so
  ``d2`` is a difference of two big positive numbers and comes out negative
  (by a rounding step) for points that nearly coincide -- the diagonal is the
  common case. ``clamp(min=0)`` fixes the *forward*, and its backward is zero
  wherever it fired; that is what this port does: the gradient coefficient
  matrix is zeroed wherever the clamped ``d2`` is exactly 0. Two consequences
  are worth stating. A clamped pair contributes ``K = 5`` to the value but no
  gradient, and at the exact boundary ``d2 == 0`` the two conventions (torch's
  ``>= min`` and this ``> 0``) differ only on pairs whose difference vector is
  itself zero, i.e. by roundoff.
* **The gradient's two coefficients, and the value's asymmetry.**  The value
  is not symmetric between the two cross halves: ``MMDLoss.forward`` writes
  ``K[:n, n:]`` and ``mean``s it once, so the ``(n:, :n)`` half is in no term.
  Differentiating then gives, for a row p in X and summing over q,
  ``c = -4/n^2`` for q in X and ``c = +4/(n m)`` for q in Y -- and the same
  ``+4/(n m)`` for p in Y, q in X, because each endpoint of a cross pair moves
  in its own half of one term. So the coefficient matrix is symmetric where
  the value's weight matrix is not, and both blocks of the gradient must be
  filled. The factor 4 on a same-block pair is likewise the *two* endpoints of
  two terms. Since ``dx_p = sum_q c_pq G_pq (z_p - z_q)`` is
  ``S_p z_p - (C @ z)_p`` with ``S_p = sum_q c_pq G_pq``, the diagonal of
  ``C`` is written as ``-S_p`` and ``-C @ z`` *is* ``dx``: one strided GEMM
  instead of a second reduction pass.

Discriminator.  ``h = relu(x @ W1.T + b1)``, ``logits = h @ W3.T + b3`` with
``W1`` (256, n_in) and ``W3`` (n_classes, 256), both drawn ``normal(0, 0.1)``
in upstream's order (W then b, layer 1 then layer 3). The loss is
``F.cross_entropy``'s mean over rows and the optimiser is Adam(lr=1e-3,
weight_decay=1e-3). ``step`` runs all of it in one encoder.

``dz`` is the other half of the trainer's contract: upstream backprops the
discriminator loss through the *live* ``z`` with ``retain_graph=True`` and then
applies that same gradient with the *generator's* optimiser (``joint_train``
lines 721-726 -- the comment there records that detaching was tried and
reverted). So the backward leaves ``dL/dz`` in the ``dz`` buffer, at the
parameter gradients' own scope, for the generator's backward to consume; it is
overwritten on each call and the caller accumulates it where it wants the
gradient to land.
"""
import numpy as np

from statools.kernels.core import Device, HDR, U, fbits

# --------------------------------------------------------------- MMD shaders
# Every elementwise kernel here sweeps with a grid stride from its uniform; a
# zero stride never advances `i` and the queue stops silently. The check
# asserts each slot below is non-zero on every dispatch (see STRIDE_SLOT).

# norms of the rows of Z                    (p.a = rows, p.b = cols)
NORM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read_write> NR: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  var acc: f32 = 0.0;
  var c: u32 = li.x;
  loop {
    if (c >= p.b) { break; }
    let v = Z[wg.x * p.b + c];
    acc = acc + v * v;
    c = c + 64u;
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
  if (li.x == 0u) { NR[wg.x] = t[0]; }
}
"""

# the mm form of squared distance, clamped as torch's cdist clamps it
# p.a = len, p.b = width, p.c = grid stride
D2MM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> NR: array<f32>;
@group(0) @binding(2) var<storage, read> DOT: array<f32>;
@group(0) @binding(3) var<storage, read_write> D2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    D2[i] = max(NR[r] + NR[c] - 2.0 * DOT[i], 0.0);
    i = i + p.c;
  }
}
"""

# the direct form of squared distance: sum over features of the difference
# p.a = len, p.b = width, p.c = cols, p.d = grid stride
D2DIR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read_write> D2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < p.c; k = k + 1u) {
      let e = Z[r * p.c + k] - Z[c * p.c + k];
      s = s + e * e;
    }
    D2[i] = s;
    i = i + p.d;
  }
}
"""

# whole-matrix sum in partials, Neumaier-compensated: the bandwidth divides by
# this, and a plain float32 running sum of 16.7M positive values is 2.5e-4 off.
# p.a = len, p.b = grid stride
BWSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
var<workgroup> tc: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var cmp: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    kadd(&acc, &cmp, V[i]);
    i = i + p.b;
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
  if (li.x == 0u) { PART[wg.x] = t[0] + tc[0]; }
}
"""

# BW[0] = bandwidth; BW[1+k] = 1/(bandwidth * 2**(k-2)), the five kernel scales
# p.b = ff(1/(N^2-N))
INV = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> BW: array<f32>;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x > 5u) { return; }
  let bw = S[0] * ff(p.b);
  if (g.x == 0u) {
    BW[0] = bw;
  } else {
    BW[g.x] = 1.0 / (bw * exp2(f32(g.x - 1u) - 2.0));
  }
}
"""

# The kernel matrix and the gradient's coefficient matrix.
# p.a = len, p.b = width, p.c = n (the X block), p.d = grid stride,
# p.e = ff(1/n^2), p.f = ff(-2/(n*m)), p.g = ff(1/m^2), p.h = ff(4/(n*m))
PAIR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> D2: array<f32>;
@group(0) @binding(2) var<storage, read> BW: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<storage, read_write> PART: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  var acc: f32 = 0.0;
  var i: u32 = wg.x * 64u + li.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    let c = i % p.b;
    let d2 = D2[i];
    var k: f32 = 0.0;
    var g: f32 = 0.0;
    for (var j: u32 = 1u; j < 6u; j = j + 1u) {
      let e = exp(-d2 * BW[j]);
      k = k + e;
      g = g + e * BW[j];
    }
    let rx = r < p.c;
    let cx = c < p.c;
    // The value's three means are not symmetric in the two cross halves: the
    // upstream expression counts K[:n, n:] once, so the YX block is not in it.
    // The gradient is symmetric -- each endpoint of a cross pair moves in its
    // own half. Hence two weights per entry.
    var wv: f32 = ff(p.g);                 // YY
    var cg: f32 = -4.0 * ff(p.g);
    if (rx) {
      wv = ff(p.e);                        // XX
      cg = -4.0 * ff(p.e);
      if (!cx) { wv = ff(p.f); cg = ff(p.h); }
    } else if (cx) {
      wv = 0.0;                            // YX: in the gradient, not the value
      cg = ff(p.h);
    }
    acc = acc + wv * k;
    // dx_p = sum_q cg G (z_p - z_q) = S_p z_p - (C @ z)_p, so C holds -cg and
    // the diagonal (set by mmd_diag) holds the row sum, which makes -C @ z the
    // gradient. cg is -4/n^2 for X-X (-4/m^2 for Y-Y) because both endpoints
    // of a same-block pair move, and +4/(n m) for a cross pair because the
    // value's cross term has only one of them as an index.
    C[i] = select(-cg * g, 0.0, r == c || d2 == 0.0);
    i = i + p.d;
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

# C[p,p] = -S[p]: folding the row sum into the diagonal makes -C @ Z the
# gradient, with no second pass for the `S_p z_p` term.  (p.a = rows, p.b = width)
DIAG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  C[g.x * p.b + g.x] = -S[g.x];
}
"""

# Z = vstack([X, Y])                        (p.a = len, p.b = n*d, p.c = stride)
CAT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> Z: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    if (i < p.b) { Z[i] = X[i]; } else { Z[i] = Y[i - p.b]; }
    i = i + p.c;
  }
}
"""

# dX, dY = the two halves of dZ            (p.a = len, p.b = n*d, p.c = stride)
SPLIT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> DX: array<f32>;
@group(0) @binding(3) var<storage, read_write> DY: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    if (i < p.b) { DX[i] = G[i]; } else { DY[i - p.b] = G[i]; }
    i = i + p.c;
  }
}
"""

SHADERS = {
    "mmd_norm": NORM, "mmd_d2": D2MM, "mmd_d2_direct": D2DIR,
    "mmd_bw": BWSUM, "mmd_inv": INV, "mmd_pair": PAIR, "mmd_diag": DIAG,
    "mmd_cat": CAT, "mmd_split": SPLIT,
}

# the uniform slot each strided kernel takes its grid stride from, so a check
# can assert it was non-zero without knowing the kernels by heart
STRIDE_SLOT = {"mmd_cat": 2, "mmd_split": 2, "mmd_d2": 2, "mmd_d2_direct": 3,
               "mmd_bw": 1, "mmd_pair": 3,
               # the core kernels this module drives are strided too
               "act": 2, "actg": 2, "bias": 2}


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


class MMD:
    """``MMDLoss(RBF())`` for two blocks over the same features."""

    def __init__(self, dev: Device, n, m, d):
        attach(dev)
        self.dev = dev
        self.n, self.m, self.d = int(n), int(m), int(d)
        self.N = self.n + self.m
        N, n, m, d = self.N, self.n, self.m, self.d
        self.b = {
            "x": dev.buf((n, d)), "y": dev.buf((m, d)),
            "z": dev.buf((N, d)), "nr": dev.buf(N),
            "zdot": dev.buf((N, N)), "d2": dev.buf((N, N)),
            "d2d": dev.buf((N, N)),
            "ones": dev.up(np.ones(N, np.float32)),
            "c": dev.buf((N, N)), "s": dev.buf(N),
            "part": dev.buf(65536), "sum": dev.buf(1), "bw": dev.buf(6),
            "vsum": dev.buf(1),
            "dz": dev.buf((N, d)), "dx": dev.buf((n, d)), "dy": dev.buf((m, d)),
        }

    def set_inputs(self, X, Y):
        q = self.dev.queue
        q.write_buffer(self.b["x"], 0,
                       np.ascontiguousarray(X, np.float32).tobytes())
        q.write_buffer(self.b["y"], 0,
                       np.ascontiguousarray(Y, np.float32).tobytes())

    def run(self):
        """One encoder for value, coefficient matrix and dX/dY -- no host sync."""
        dev, b = self.dev, self.b
        N, n, m, d = self.N, self.n, self.m, self.d
        g2, s2 = dev.grid(N * N)
        gl, sl = dev.grid(N * d)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.dispatch(cp, "mmd_cat", ["x", "y", "z"], U(N * d, n * d, sl), gl,
                     scope=b)
        dev.dispatch(cp, "mmd_norm", ["z", "nr"], U(N, d), N, scope=b)
        dev.gemm(cp, "z", "z", "zdot", N, N, d, A=(d, 1), B=(1, d), scope=b)
        dev.dispatch(cp, "mmd_d2", ["nr", "zdot", "d2"], U(N * N, N, s2), g2,
                     scope=b)
        # the bandwidth: sum of the whole matrix / (N^2 - N), a constant
        dev.dispatch(cp, "mmd_bw", ["d2", "part"], U(N * N, s2), g2, scope=b)
        dev.dispatch(cp, "sumv", ["part", "sum"], U(g2), 1, scope=b)
        dev.dispatch(cp, "mmd_inv", ["sum", "bw"],
                     U(0, fbits(1.0 / (N * N - N))), 1, scope=b)
        # value and the gradient's coefficient matrix, in one pass
        dev.dispatch(cp, "mmd_pair", ["d2", "bw", "c", "part"],
                     U(N * N, N, n, s2, fbits(1.0 / n ** 2),
                       fbits(-2.0 / (n * m)), fbits(1.0 / m ** 2),
                       fbits(4.0 / (n * m))), g2, scope=b)
        dev.dispatch(cp, "sumv", ["part", "vsum"], U(g2), 1, scope=b)
        dev.gemm(cp, "c", "ones", "s", N, 1, N, A=(N, 1), B=(1, 1), scope=b)
        dev.dispatch(cp, "mmd_diag", ["s", "c"], U(N, N), (N + 63) // 64,
                     scope=b)
        dev.gemm(cp, "c", "z", "dz", N, d, N, A=(N, 1), B=(d, 1), scope=b)
        dev.dispatch(cp, "mmd_split", ["dz", "dx", "dy"], U(N * d, n * d, sl),
                     gl, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def value(self):
        return float(self.dev.read("vsum", (1,), self.b)[0])

    def bandwidth(self):
        return float(self.dev.read("bw", (6,), self.b)[0])

    def grads(self):
        """d(value)/dX, d(value)/dY -- resident in ``dx`` and ``dy``."""
        return (self.dev.read("dx", (self.n, self.d), self.b),
                self.dev.read("dy", (self.m, self.d), self.b))

    def pairwise(self, direct=False):
        """The d2 matrix ``run`` used, or the direct-difference route on the
        same ``z``. The direct route is for the cross-check only."""
        dev, b, N, d = self.dev, self.b, self.N, self.d
        if direct:
            g, s = dev.grid(N * N)
            enc = dev.create_command_encoder()
            cp = dev.pass_(enc)
            dev.dispatch(cp, "mmd_d2_direct", ["z", "d2d"], U(N * N, N, d, s),
                         g, scope=b)
            cp.end()
            dev.submit(enc)
            return dev.read("d2d", (N, N), b)
        return dev.read("d2", (N, N), b)


class Discriminator:
    """``MultiClassDiscriminator`` plus the cross-entropy that trains it."""

    HIDDEN = 256

    def __init__(self, dev: Device, n, n_in, labels, n_class=None, seed=0,
                 lr=1e-3, wd=1e-3, xin=None):
        self.dev = dev
        self.n, self.n_in = int(n), int(n_in)
        y = np.asarray(labels, np.uint32)
        self.n_class = int(n_class if n_class is not None else y.max() + 1)
        assert y.shape == (self.n,), y.shape
        assert y.max() < self.n_class, (y.max(), self.n_class)
        self.lr, self.wd, self.t = lr, wd, 0
        H, C, d = self.HIDDEN, self.n_class, self.n_in
        self.H = H
        rng = np.random.RandomState(seed)
        # MultiClassDiscriminator.__init__: normal_(0, 0.1) for W_1/b_1 then
        # W_3/b_3, in that order, shapes (out, in) as torch holds them
        self.init = {"W1": rng.normal(0.0, 0.1, (H, d)).astype(np.float32),
                     "b1": rng.normal(0.0, 0.1, H).astype(np.float32),
                     "W3": rng.normal(0.0, 0.1, (C, H)).astype(np.float32),
                     "b3": rng.normal(0.0, 0.1, C).astype(np.float32)}
        b = {"y": dev.up(y),
             "stat": dev.up(np.array([0.0, 0.0, 1.0], np.float32)),
             "pre1": dev.buf((self.n, H)), "h": dev.buf((self.n, H)),
             "logits": dev.buf((self.n, C)), "dlogits": dev.buf((self.n, C)),
             "rowloss": dev.buf(self.n), "loss": dev.buf(1),
             "dh": dev.buf((self.n, H)), "dz": dev.buf((self.n, d))}
        for k, v in self.init.items():
            b[k] = dev.up(v)
            for tag in ("g", "m_", "v_"):
                b[tag + k] = dev.buf(v.shape)
        self.b = b
        if xin is None:
            b["disc_x"] = dev.buf((self.n, d))
            self.xin = "disc_x"
        else:
            # a name the caller registered: the generator's live z, so the
            # discriminator reads the embedding where it already is
            self.xin = xin

    def set_input(self, z):
        self.dev.queue.write_buffer(self.b["disc_x"], 0,
                                    np.ascontiguousarray(z, np.float32).tobytes())

    def step(self, update=True, stop="all"):
        """Forward, backward and (by default) one Adam step, in one encoder."""
        dev, b = self.dev, self.b
        n, H, C, d = self.n, self.H, self.n_class, self.n_in
        gh, sh = dev.grid(n * H)
        gc, sc = dev.grid(n * C)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        dev.gemm(cp, self.xin, "W1", "pre1", n, H, d, A=(d, 1), B=(1, d),
                 scope=b)
        dev.dispatch(cp, "bias", ["b1", "pre1"], U(n * H, H, sh), gh, scope=b)
        dev.dispatch(cp, "act", ["pre1", "h"], U(n * H, 0, sh), gh, scope=b)
        dev.gemm(cp, "h", "W3", "logits", n, C, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "bias", ["b3", "logits"], U(n * C, C, sc), gc,
                     scope=b)
        # F.cross_entropy(mean): the gradient falls out of the same pass as
        # the per-row loss, and `sumv` over the rows is the mean
        dev.dispatch(cp, "celoss", ["logits", "y", "dlogits", "rowloss"],
                     U(n, C, fbits(1.0 / n)), n, scope=b)
        dev.dispatch(cp, "sumv", ["rowloss", "loss"], U(n), 1, scope=b)
        if stop == "forward":
            cp.end()
            dev.submit(enc)
            return
        dev.gemm(cp, "dlogits", "h", "gW3", C, H, n, A=(1, C), B=(H, 1),
                 scope=b)
        dev.dispatch(cp, "colsum", ["dlogits", "gb3"], U(n, C), C, scope=b)
        dev.gemm(cp, "dlogits", "W3", "dh", n, H, C, A=(C, 1), B=(H, 1),
                 scope=b)
        dev.dispatch(cp, "actg", ["pre1", "h", "dh"], U(n * H, 0, sh), gh,
                     scope=b)
        dev.gemm(cp, "dh", self.xin, "gW1", H, d, n, A=(1, H), B=(d, 1),
                 scope=b)
        dev.dispatch(cp, "colsum", ["dh", "gb1"], U(n, H), H, scope=b)
        # dL/dz, left resident for the generator's backward
        dev.gemm(cp, "dh", "W1", "dz", n, d, H, A=(H, 1), B=(d, 1), scope=b)
        if update:
            self.t += 1
            c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
            for k in ("W1", "b1", "W3", "b3"):
                ln = int(np.prod(self.init[k].shape))
                dev.dispatch(cp, "adam", [k, "m_" + k, "v_" + k, "g" + k,
                                          "stat"],
                             U(ln, fbits(self.lr), fbits(self.wd), fbits(c1),
                               fbits(c2)), (ln + 63) // 64, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts -----------------------------------------------------
    def logits(self):
        return self.dev.read("logits", (self.n, self.n_class), self.b)

    def loss(self):
        return float(self.dev.read("loss", (1,), self.b)[0])

    def grads(self):
        """{W1, b1, W3, b3} in the layout of the parameters they belong to."""
        return {k: self.dev.read("g" + k, self.init[k].shape, self.b)
                for k in self.init}

    def params(self):
        """The live weights, as the optimiser left them."""
        return {k: self.dev.read(k, self.init[k].shape, self.b)
                for k in self.init}

    def input_grad(self):
        """dL/dz, the buffer the generator's backward consumes."""
        return self.dev.read("dz", (self.n, self.n_in), self.b)
