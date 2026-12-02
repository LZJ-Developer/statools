"""STAMO's training step on the wgpu path.

Upstream is ``STAMO/models/stamo.py`` ``STAMOTrainer.compute_losses`` (349),
``train_step`` (495) and ``fit`` (948), with the layers in ``models/sc.py`` and
the distributions in ``models/prob.py`` / ``num.py``.  One call is
``STAMOTrainer.train_step``: the modality discriminator takes one step on its
own adversarial loss, and the generator then reads the discriminator it now
faces -- so the discriminator is computed, stepped, and computed again.

The model, float32, for modality ``k`` (``x2u[k] = sc.STAGATE``)::

    xp0  = rep @ W0
    a    = softmax over j of sigmoid(a1h[i] + a2h[j]), masked to adj[i, j] > 0
    out0 = a @ xp0 ;  h = dropout(bn(leaky0.2(out0)))
    loc  = attn_loc(h) ;  pre = attn_std(h) ;  std = softplus(pre) + EPS
    z    = loc + std * eps ;  usamp = z[:batch] ;  l = x.sum(1)

    mu   = softmax(scale * (usamp @ v_sub.T) + bias, dim=1) * l
    nll  = -mean NegativeBinomial(theta, logits=log(mu + EPS) - log theta)
    kl   = KL(N(loc, std) || N(0, 1)).sum(1).mean() / n_features

    vsamp = guidance graph encoder ;  g_nll = Bernoulli on the guidance edges
    cos   = 1 - cosine(usamp_k, the paired mean over modalities)
    gate  = -log sigmoid(<z_s, z_t>) on the spatial edges, and the negatives

    vae = lam_data * sum_k w_k (nll_k + lam_kl kl_k)
        + lam_graph * K * (g_nll + lam_kl g_kl)
        + lam_cos * cos + lam_gate_rec * sum_k gate_k
    gen = vae - lam_align * dsc
    two RMSprop updates: one for the discriminator, one for everything else

Per call, in upstream's order:

* ``forward`` -- every encoder, both NB decoders, the guidance graph encoder,
  the guidance/spatial edge losses, the paired cosine and the discriminator's
  first pass.  Nothing is read back;
* ``dsc_step`` -- the adversarial loss's backward and the discriminator's
  RMSprop update;
* ``backward`` -- the discriminator's second pass on its updated weights (the
  source of the gradient that reaches the encoders), the generator backward,
  and the RMSprop update of every other parameter.

Everything resident: buffers are allocated once, a step is a handful of submits
over them, and there is no gradient norm to reduce -- torch's ``RMSprop`` has no
clip and the trainer passes no ``max_norm``.

What is *not* ported, and why:

* ``u2c`` / ``sup_loss`` / ``lam_sup`` -- a linear cell-type classifier on the
  latents whose target labels are data.  ``u2c is None`` in the tutorial (no
  ``use_cell_type``), so the term is 0 there; it is not ported at all;
* ``normalize_u`` -- an L2 normalisation of the latents before the decoder, off
  by default (``compile`` passes ``False``);
* ``lam_joint_cross`` / ``lam_real_cross`` -- upstream's terms are commented
  out inside ``compute_losses`` and never added to ``vae_loss``;
* BatchNorm's *running* statistics: training reads batch statistics, which is
  what the loss and every gradient use; ``running_mean``/``running_var`` are
  eval-only buffers and are not updated here;
* the random draws.  torch draws dropout masks and the reparameterisation noise
  from its ambient RNG, and redraws them for the discriminator's second pass;
  this port holds one resident set of masks and one noise array, drawn on the
  host and passed in, so a step is reproducible and the backward reads the eps
  its forward used.  ``resample`` replaces them;
* the ``align_burnin`` noise draw.  The burn-in factor itself *is* applied:
  ``anneal`` and ``noise`` reproduce ``compute_losses`` 400-411 when the
  caller supplies the draw.

The host side of the trainer is ported below (numpy, no torch), because it is
the same code for every dataset: ``rna_anchored_guidance_graph`` builds the
guidance graph the graph encoder reads; ``Guidance``/``edge_triplets`` turn it
into the edge triplets ``GraphDataset`` samples from; ``AnnDataset`` and
``GraphDataset`` are the minibatch collate -- the one-hop neighbour expansion,
the graph's negative sampling, the shared view with its paired mask; ``fit`` is
``Trainer.fit`` with STAMO's plugins -- the epoch order, the graph loader's
cycling, the ``anneal_at`` schedule, the learning-rate reductions and the
early-stopping checkpoint/restore; and ``Trainer`` is the per-step half a loop
drives -- the parameters and the two RMSprop moments carried across step
objects, with each step's host draws taken from ``step_noise``, keyed by the
step index.  What stays the caller's is data preparation: HVG selection,
LSI/PCA, the spatial neighbour graph, and (for a caller driving ``Step``
directly) the per-step random draws.

The one split inside a step: upstream encodes the guidance graph over *all*
its edges (``self.eidx``/``self.enorm``, installed by ``fit``) while the graph
loss scores only the minibatch's edges (``format_data``), and its comment at
stamo.py 402-403 says so.  ``Step`` keeps the two apart: ``guidance`` is the
encoder's set, ``loss_edges`` the loss's, each with its own reverse graph.
``Trainer`` is what a loop drives: ``set_graph`` stores the whole graph,
``train_step`` builds a step from a data fetch and a graph fetch, and the
parameters and RMSprop moments it reads back seed the next step.  A one-step
check may hand one set to both (``loss_edges`` defaults to ``guidance``), which
is correct only when the minibatch is the whole graph.

``anchor_pairs`` is the stage-2 piece between pretrain and fine-tune: STAMO's
``utils.FGWOT_mapping`` (1186) builds the semi-relaxed fused
Gromov-Wasserstein problem from the spatial coordinates and the pretrain
embeddings, solves it, and pairs each source spot with the argmax target,
dropping repeated targets.  It is composed from ``gw.SemirelaxedFGW``.

``check_stamo.py`` is the acceptance test for the step: every loss term, every
forward tensor, every parameter gradient and one whole update's parameter
deltas against a float64 reference written from the upstream source.
``check_stamo_loop.py`` is the acceptance test for the host side: the guidance
graph and the collate against upstream's own functions, the schedule and the
epoch loop against a float64 transcription, and one full epoch's parameter
trajectory.
"""
import numpy as np

from statools.kernels.core import HDR, Device, Graph, U, fbits
from statools.kernels.gw import SemirelaxedFGW

EPS = 1e-7          # STAMO/num.py EPS


# ----------------------------------------------------------------- shaders
# leaky_relu(0.2): the one activation this model uses that core does not carry
# (core's `act` has leaky 0.01 for stagate/stascan, plus sigmoid/exp/identity;
# STAGATE's GraphAttentionLayers and the discriminator are 0.2).
LKY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    O[i] = select(0.2 * v, v, v > 0.0);
    i = i + p.c;
  }
}
"""

LKYG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    G[i] = G[i] * select(0.2, 1.0, V[i] > 0.0);
    i = i + p.c;
  }
}
"""

# softplus and its VJP: max(v, 0) + log1p(exp(-|v|)).  The naive
# log(1 + exp(v)) loses every digit once exp(v) is a rounding step below 1, and
# this model takes softplus of a graph-attention output that is small at
# initialisation.  WGSL has no log1p, so the small branch is its series.
SP = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
fn l1p(t: f32) -> f32 {
  if (t < 0.25) { return t * (1.0 - t * (0.5 - t * (0.3333333333333333 - t * (0.25 - t * (0.2 - t * (0.16666666666666666 - t * (0.14285714285714285 - t * (0.125 - t * (0.1111111111111111 - t * 0.1))))))))); }
  return log(1.0 + t);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = max(V[i], 0.0) + l1p(exp(-abs(V[i]))) + 1e-7;
    i = i + p.c;
  }
}
"""

SPG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> G: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    G[i] = G[i] / (1.0 + exp(-clamp(V[i], -60.0, 60.0)));
    i = i + p.c;
  }
}
"""

# O[r, c] = A[r] * V[r, c] + B[r] -- the NB decoder's per-feature scale and
# bias, which `bias` (a column broadcast) cannot express.  p.b = columns.
AFF = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let r = i / p.b;
    O[i] = A[r] * V[i] + B[r];
    i = i + p.c;
  }
}
"""

# NBDataDecoder + its log_prob, one workgroup per feature over the batch:
#
#   mu    = softmax_probs * l
#   logit = log(mu + EPS) - log_theta
#   lp    = r*logsigmoid(-logit) + x*logsigmoid(logit)
#           + lgamma(r+x) - lgamma(1+x) - lgamma(r)      (torch's own form)
#   d lp/dlogit = x*(1-p) - r*p
#   d lp/dlog_theta = r*(logsigmoid(-logit) + p + psi(r+x) - psi(r))
#                     - x*(1-p)                         (r = exp(log_theta))
#
# lgamma is Lanczos g=7 (GSL/Boost's coefficient set, ~1e-15 in float64), psi
# is the recurrence to z >= 10 followed by the asymptotic series.  Upstream's
# are libm's, so the check verifies this pair against math.lgamma and against
# psi(1) = -Euler-Mascheroni rather than trusting the transcription.
NB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = features, b = batch, c = ff(1/N)
@group(0) @binding(1) var<storage, read> PR: array<f32>;   // softmax, (F, batch)
@group(0) @binding(2) var<storage, read> LT: array<f32>;   // log_theta, (F,)
@group(0) @binding(3) var<storage, read> X: array<f32>;    // counts, (F, batch)
@group(0) @binding(4) var<storage, read> LV: array<f32>;   // library size, (batch,)
@group(0) @binding(5) var<storage, read_write> DMU: array<f32>;
@group(0) @binding(6) var<storage, read_write> PL: array<f32>;
@group(0) @binding(7) var<storage, read_write> DLT: array<f32>;
var<workgroup> tn: array<f32, 64>;
var<workgroup> td: array<f32, 64>;

fn l1p(t: f32) -> f32 {
  if (t < 0.25) { return t * (1.0 - t * (0.5 - t * (0.3333333333333333 - t * (0.25 - t * (0.2 - t * (0.16666666666666666 - t * (0.14285714285714285 - t * (0.125 - t * (0.1111111111111111 - t * 0.1))))))))); }
  return log(1.0 + t);
}

fn logsig(x: f32) -> f32 {
  return -max(-x, 0.0) - l1p(exp(-abs(x)));
}

fn lgp(z: f32) -> f32 {   // Lanczos, valid for z >= 0.5
  var x: f32 = 0.99999999999980993;
  let y = z - 1.0;
  x = x + 676.5203681218851 / (y + 1.0);
  x = x + -1259.1392167224028 / (y + 2.0);
  x = x + 771.32342877765313 / (y + 3.0);
  x = x + -176.61502916214059 / (y + 4.0);
  x = x + 12.507343278686905 / (y + 5.0);
  x = x + -0.13857109526572012 / (y + 6.0);
  x = x + 9.9843695780195716e-6 / (y + 7.0);
  x = x + 1.5056327351493116e-7 / (y + 8.0);
  let t = y + 7.5;
  return 0.5 * log(6.283185307179586) + (y + 0.5) * log(t) - t + log(x);
}

fn lgf(z: f32) -> f32 {
  if (z >= 0.5) { return lgp(z); }
  return log(3.14159265358979 / abs(sin(3.14159265358979 * z))) - lgp(1.0 - z);
}

fn psig(z0: f32) -> f32 {
  var z = z0;
  var r: f32 = 0.0;
  loop {
    if (z >= 10.0) { break; }
    r = r - 1.0 / z;
    z = z + 1.0;
  }
  let inv = 1.0 / z;
  let iv2 = inv * inv;
  r = r + log(z) - 0.5 * inv;
  r = r - iv2 * (0.083333333333333328 - iv2 * (0.0083333333333333332
        - iv2 * (0.0039682539682539680 - iv2 * (0.0041666666666666666
        - iv2 * 0.0075757575757575758))));
  return r;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.a) { return; }
  let lt = LT[wg.x];
  let r = exp(lt);
  var acc: f32 = 0.0;
  var accd: f32 = 0.0;
  var j: u32 = li.x;
  loop {
    if (j >= p.b) { break; }
    let o = wg.x * p.b + j;
    let mu = PR[o] * LV[j];
    let x = X[o];
    let lg = log(mu + 1e-7) - lt;
    let pn = 1.0 / (1.0 + exp(-clamp(lg, -60.0, 60.0)));
    let qn = 1.0 - pn;
    let lp = r * logsig(-lg) + x * logsig(lg) + lgf(r + x) - lgf(1.0 + x) - lgf(r);
    acc = acc - lp;
    // mean over all F*batch entries: p.c = 1/N
    let dz = (r * pn - x * qn) * ff(p.c);
    DMU[o] = dz / (mu + 1e-7);
    accd = accd + (-r * (logsig(-lg) + pn + psig(r + x) - psig(r)) + x * qn) * ff(p.c);
    j = j + 64u;
  }
  tn[li.x] = acc;
  td[li.x] = accd;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      tn[li.x] = tn[li.x] + tn[li.x + step];
      td[li.x] = td[li.x] + td[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    PL[wg.x] = tn[0];
    DLT[wg.x] = td[0];
  }
}
"""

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

SHADERS = {"lky": LKY, "lkyg": LKYG, "sp": SP, "spg": SPG, "aff": AFF, "cosy": COSY,
           "nbdec": NB, "dscl": DSCL, "gath": GATH, "rws": RWS, "edge": EDGE,
           "klg": KLG, "rep": REP, "rms": RMS}


def attach(dev):
    """Compile this module's shaders onto an existing device, once."""
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


def _spatial_edges(adj, seed):
    """The spatial edge loss's positive and negative pairs.

    ``sc.STAGATE.forward`` takes the upper triangle of ``nonzero(adj)`` as the
    positives (self-loops included, all of them, only shuffled), then hands
    ``remove_self_loops`` + ``add_self_loops`` to PyG's ``negative_sampling``:
    as many negatives as positives, no self-loop, no existing edge.  That
    sampler is host-side work; this draws it from ``seed`` so a step is
    reproducible, and a caller with its own negatives can pass them in.

    The draws are the ones the one-at-a-time loop made, in the same order:
    ``randint(0, m, (k, 2))`` fills an array element by element, so it is ``k``
    calls of ``randint(0, m, 2)`` with the same values, and the accepted pairs
    are a prefix of the same filtered candidate sequence.  A block that runs
    out before the count is reached keeps its unexamined tail for the next
    round (``queued``): dropping it would start the next block further along
    the stream than the loop got, and on a dense subgraph -- where roughly half
    the draws are rejected -- that happens at once and changes the negatives.
    Only the local generator's final state differs (a block may draw past the
    last pair it needs), and nothing reads it again.

    At tutorial width the loop cost 25 ms of a 32 ms call -- 1,883 accepted
    draws at ~13 us each, almost all of it per-call overhead in ``randint``
    (2026-11-29); the two agree pair for pair in
    ``test_the_spatial_negatives_match_the_one_at_a_time_loop``.
    """
    m = int(adj.shape[0])
    i, j = np.nonzero(adj > 0)
    keep = i <= j
    pos = np.stack([i[keep], j[keep]], 1).astype(np.int64)
    want = int(pos.shape[0])
    if want == 0:
        return pos, np.zeros((0, 2), np.int64)
    # Membership in `known`, without a Python set: the positive pairs, sorted,
    # searched once per block. One direction only -- the loop this replaces
    # wrote `{(b, a) for b, a in known}`, whose variables are already in the
    # tuple's order, so it re-added the same pairs and a reversed pair is a
    # legal negative here. That is the behaviour to keep, not to fix.
    fwd = np.sort(pos[:, 0] * m + pos[:, 1])

    def is_known(flat):
        return fwd[np.clip(np.searchsorted(fwd, flat), 0, fwd.size - 1)] == flat

    rng = np.random.RandomState(seed)
    out, got, queued = [], 0, None
    while got < want:
        block = rng.randint(0, m, (2 * (want - got) + 64, 2))
        if queued is not None and queued.size:
            # candidates a previous block drew but the loop never reached:
            # they come first, or the second block would start further along
            # the stream than the one-at-a-time loop got
            block = np.concatenate([queued, block])
        flat = block[:, 0] * m + block[:, 1]
        acc = np.flatnonzero((block[:, 0] != block[:, 1]) & ~is_known(flat))
        take = min(want - got, int(acc.size))
        if take:
            out.append(block[acc[:take]])
            queued = block[acc[take - 1] + 1:]
            got += take
        else:
            queued = block[:0]
    return pos, np.concatenate(out, 0).astype(np.int64)


class Step:
    """One STAMO training step, resident on the GPU.

    ``x`` (counts, ``(batch, F_k)``), ``rep`` (the encoder's input,
    ``(m_k, R_k)`` with ``m_k >= batch`` -- upstream appends each anchor's
    1-hop neighbours to the minibatch, encodes the whole subgraph and keeps the
    first ``batch`` rows), ``adj`` (the ``(m_k, m_k)`` spatial subgraph),
    ``pmsk`` (``(batch, K)``, the paired mask), ``guidance``
    (``(src, dst, norm, sign, target)`` over ``V`` vertices) and ``idx``
    (each modality's feature -> guidance-vertex map) are the arrays the
    trainer's collate produces upstream.

    ``guidance`` is the graph ``set_graph`` installs upstream --
    ``self.eidx``/``self.enorm``/``self.esgn``, the *whole* graph, which only
    ``g2v`` reads.  ``loss_edges`` (``(src, dst, weight, sign)``) is the
    minibatch the graph loss scores: upstream's ``eidx``/``ewt``/``esgn``,
    where ``weight`` is the Bernoulli target (1 for a drawn edge, 0 for a
    negative).  ``target`` in ``guidance`` is only the fallback target when
    ``loss_edges`` is ``None`` -- a one-step check hands one edge set to both
    halves, which is correct when the minibatch is the whole graph.  A
    training loop hands the whole graph to ``guidance`` and every graph fetch
    to ``loss_edges`` (``compute_losses`` stamo.py 401 and 405).

    Parameters are stored ``(in, out)``.  ``init`` supplies them -- the check
    does, so the reference owns the weights -- otherwise upstream's
    initialisers are used.  ``opt_state`` seeds the RMSprop second moments
    (``{parameter name: sq}``) so a freshly built step continues the previous
    one's optimiser; ``optimizer_state()`` reads them back.

    ``resident`` (``{buffer name: buffer}``, with ``resident_shapes`` giving
    each one's element shape) is the trainer's path: the previous step's
    parameter and ``sq_`` buffers already hold the values this step starts
    from, so they are bound in place -- nothing is read back to the host or
    uploaded again.  A name in ``resident`` wins over both ``init`` and
    ``opt_state``, and its initialiser is never drawn.
    """

    def __init__(self, x, rep, adj, pmsk, guidance, idx, H=256, L=50, hd=256,
                 seed=0, dropout=0.2, lam_data=1.0, lam_kl=1.0,
                 lam_graph=0.02, lam_align=0.05, lam_cos=0.02,
                 lam_gate_rec=0.001, modality_weight=None, lr=2e-3,
                 rms_alpha=0.99, rms_eps=1e-8, anneal=0.0, noise=None,
                 sp_edges=None, init=None, loss_edges=None, opt_state=None,
                 resident=None, resident_shapes=None, dev=None):
        self.dev = Device() if dev is None else dev
        attach(self.dev)
        self.K = len(x)
        self.batch = int(x[0].shape[0])
        self.F = [int(a.shape[1]) for a in x]
        self.R = [int(a.shape[1]) for a in rep]
        self.M = [int(a.shape[0]) for a in rep]
        for k in range(self.K):
            if int(x[k].shape[0]) != self.batch:
                raise ValueError("every modality shares the batch's anchors")
            if self.M[k] < self.batch:
                raise ValueError(f"modality {k}: rep has {self.M[k]} rows for "
                                 f"batch={self.batch}")
            if adj[k].shape != (self.M[k], self.M[k]):
                raise ValueError(f"modality {k}: adj is {adj[k].shape}, "
                                 f"expected ({self.M[k]}, {self.M[k]})")
        g_src, g_dst, g_norm, g_sign = (np.asarray(a) for a in guidance[:4])
        g_y = None if guidance[4] is None else np.asarray(guidance[4])
        self.V = int(max(g_src.max(), g_dst.max())) + 1
        self.E = int(g_src.size)
        self.alpha, self.rms_eps, self.lr = (float(rms_alpha), float(rms_eps),
                                             float(lr))
        self.lam_data, self.lam_kl = float(lam_data), float(lam_kl)
        self.lam_graph, self.lam_align = float(lam_graph), float(lam_align)
        self.lam_cos, self.lam_gate = float(lam_cos), float(lam_gate_rec)
        self.anneal = float(anneal)
        if modality_weight is None:
            modality_weight = [1.0] * self.K
        w = np.asarray(modality_weight, np.float64)
        self.mw = (w / (w.sum() / w.size)).tolist()
        self.pmsk = np.asarray(pmsk, np.float32).reshape(self.batch, self.K)
        self.idx = [np.asarray(a, np.uint32) for a in idx]
        self.seed = int(seed)
        self.named = {}          # buffer name -> buffer, for `dispatch`
        self.p = {}              # parameter tensors
        self.init = {}
        self.shape = {}
        self.g = {}              # gradients ("g_<name>")
        self.sq = {}             # RMSprop square averages ("sq_<name>")
        self.dim = {}
        self.bshape = {}         # buffer name -> element shape
        self.loss_edges = None
        # buffer name -> buffer this step starts from, for the parameters and
        # their RMSprop moments (see `_tensor`), and those buffers' shapes, so
        # a resident parameter is neither drawn nor uploaded
        self.resident = {} if resident is None else dict(resident)
        self.resident_shapes = {} if resident_shapes is None else \
            dict(resident_shapes)
        self.EL, self.lnpos, self.lnneg, self.lng = 0, 0, 0, 1
        self._mk_params(H, L, hd, init)
        self._mk_modalities(x, rep, adj, seed, dropout, sp_edges)
        self._mk_guidance(g_src, g_dst, g_norm, g_sign, g_y, seed + 1)
        if loss_edges is not None:
            self._mk_loss_edges(*loss_edges)
        self._mk_disc(L, hd, seed + 2, dropout)
        self._mk_cos()
        self._mk_noise(noise)
        if opt_state is not None:
            self._seed_opt_state(opt_state)
        self.du_names = ["dW0", "db0", "dW1", "db1", "dW2", "db2"]
        self.vae_names = [n for n in self.p if n not in self.du_names]
        for d in (self.named, self.p, self.g, self.sq):
            self.dev.register(d)

    # ---- construction --------------------------------------------------
    def _tensor(self, name, arr, param=False):
        # a resident parameter's buffer already holds the value this step
        # starts from (the previous step's Adam update), and so does its
        # RMSprop moment: `resident` hands those buffers back instead of
        # reading them to the host and uploading them again. ``arr`` is then
        # the parameter's shape, not its values -- nothing is drawn for it.
        buf = self.resident.get(name) if param else None
        if buf is None:
            a = np.ascontiguousarray(arr, np.float32)
            buf = self.dev.up(a)
            shape = a.shape
        else:
            a = None
            # `get` hands back the shape tuple itself for a resident name
            shape = tuple(int(n) for n in arr)
        self.named[name] = buf
        self.shape[name] = shape
        self.bshape[name] = shape
        if param:
            self.p[name] = buf
            self.init[name] = a
            for pre, d in (("g_", self.g), ("sq_", self.sq)):
                b = self.resident.get(pre + name) if pre == "sq_" else None
                if b is None:
                    b = self.dev.buf(shape)
                d[pre + name] = b
                self.named[pre + name] = b
        return buf

    def _buf(self, name, shape):
        b = self.dev.buf(shape)
        self.named[name] = b
        self.bshape[name] = tuple(int(x) for x in shape)
        return b

    def _up(self, name, arr):
        a = np.ascontiguousarray(arr)
        b = self.dev.up(a)
        self.named[name] = b
        self.bshape[name] = a.shape
        return b

    def _mk_params(self, H, L, hd, init):
        rng = np.random.RandomState(self.seed)
        K, R, F = self.K, self.R, self.F
        d = {} if init is None else dict(init)

        def xav(k, w):
            a = 1.414 * np.sqrt(6.0 / (k + max(w, 1)))
            return ((rng.rand(k, w) if w > 1 else rng.rand(k)) * 2 - 1) * a

        def lin(k, w):
            b = 1.0 / np.sqrt(max(k, 1))
            return (rng.rand(k, w) * 2 - 1) * b, (rng.rand(w) * 2 - 1) * b

        def get(name, make):
            """``d``'s value for ``name``, else the initialiser ``make()``.

            ``make`` is a callable, not a value: a step that is handed every
            parameter by ``init`` (or that finds them resident on the device)
            must not draw the ones it discards -- ``W0`` alone is ``R*H`` =
            4.5M randoms per modality (2026-11-29 profile).
            """
            if name in d:
                return np.asarray(d[name], np.float32)
            if name in self.resident:
                return self.resident_shapes[name]
            return make()

        for k in range(K):
            p = f"k{k}_"
            self._tensor(p + "W0", get(p + "W0", lambda r=R[k]: xav(r, H)), True)
            self._tensor(p + "a10", get(p + "a10", lambda: xav(H, 1)), True)
            self._tensor(p + "a20", get(p + "a20", lambda: xav(H, 1)), True)
            self._tensor(p + "bng", get(p + "bng", lambda: np.ones(H)), True)
            self._tensor(p + "bnb", get(p + "bnb", lambda: np.zeros(H)), True)
            self._tensor(p + "Wl", get(p + "Wl", lambda: xav(H, L)), True)
            self._tensor(p + "a1l", get(p + "a1l", lambda: xav(L, 1)), True)
            self._tensor(p + "a2l", get(p + "a2l", lambda: xav(L, 1)), True)
            self._tensor(p + "Ws", get(p + "Ws", lambda: xav(H, L)), True)
            self._tensor(p + "a1s", get(p + "a1s", lambda: xav(L, 1)), True)
            self._tensor(p + "a2s", get(p + "a2s", lambda: xav(L, 1)), True)
            self._tensor(p + "scale", get(p + "scale",
                                           lambda f=F[k]: np.zeros(f)), True)
            self._tensor(p + "bias", get(p + "bias",
                                         lambda f=F[k]: np.zeros(f)), True)
            self._tensor(p + "lth", get(p + "lth",
                                        lambda f=F[k]: np.zeros(f)), True)
        self._tensor("vrepr", get("vrepr", lambda: np.zeros((self.V, L))), True)
        for name, shp in (("gWl", (L, L)), ("gWs", (L, L))):
            self._tensor(name, get(name, lambda: lin(L, L)[0]), True)
        for name in ("gbl", "gbs"):
            self._tensor(name, get(name, lambda: lin(L, L)[1][:L]), True)
        for name, shp in (("dW0", (L, hd)), ("dW1", (hd, hd)),
                          ("dW2", (hd, K))):
            self._tensor(name, get(name, lambda w=shp: lin(w[0], w[1])[0]), True)
        for name, n in (("db0", hd), ("db1", hd), ("db2", K)):
            self._tensor(name, get(name, lambda m=n: np.zeros(m)), True)

    def _mk_modalities(self, x, rep, adj, seed, dropout, sp_edges=None):
        rng = np.random.RandomState(seed + 11)
        self.enc, self.inp, self.sp = [], [], []
        for k in range(self.K):
            p, m, b, F, R = f"k{k}_", self.M[k], self.batch, self.F[k], self.R[k]
            H, L = self.shape[f"k{k}_W0"][1], self.shape[f"k{k}_Wl"][1]
            xa = np.ascontiguousarray(x[k], np.float32)
            adjk = np.asarray(adj[k], np.float32)
            if sp_edges is None:
                pos, neg = _spatial_edges(adjk, seed + 100 + k)
                ssp, dsp = (np.concatenate([pos[:, 0], neg[:, 0]]),
                            np.concatenate([pos[:, 1], neg[:, 1]]))
                ypair = np.concatenate([np.ones(pos.shape[0]),
                                        np.zeros(neg.shape[0])]).astype(np.float32)
            else:
                ssp, dsp, ypair = (np.asarray(a) for a in sp_edges[k])
                ypair = ypair.astype(np.float32)
            sp = np.stack([ssp, dsp], 1).astype(np.int64)
            ep, en = int((ypair > 0.5).sum()), int((ypair <= 0.5).sum())
            gi, gj = np.nonzero(adjk > 0)
            e = int(gi.size)
            ng = max(1, min(65535, ep + en))
            # an edge j -> i carries the attention row i gives column j
            G = self._graph(gj.astype(np.uint32), gi.astype(np.uint32), m,
                            f"s{k}")
            src2 = np.concatenate([sp[:, 0], sp[:, 1]])
            dst2 = np.concatenate([sp[:, 1], sp[:, 0]])
            pd2 = np.argsort(dst2, kind="stable")
            G2 = self._graph(src2.astype(np.uint32), dst2.astype(np.uint32),
                             m, f"p{k}")
            eps_np = rng.randn(m, L).astype(np.float32)
            dm_np = (rng.rand(m, H) < 1.0 - dropout).astype(np.float32) \
                / (1.0 - dropout)
            self.inp.append({"eps": eps_np, "dm": dm_np})
            self.sp.append((sp[:, 0], sp[:, 1], ypair, ep, en))
            extra = {
                "perm2": (pd2 % sp.shape[0]).astype(np.uint32),
                "eps": eps_np,
                "dm": dm_np,
                "x": xa,
                "xT": np.ascontiguousarray(xa.T),
                "lv": xa.sum(1).astype(np.float32),
                "rep": np.asarray(rep[k], np.float32),
                "sp_src": sp[:, 0].astype(np.uint32),
                "sp_dst": sp[:, 1].astype(np.uint32),
                "sp_y": ypair,
                "sp_sg": np.ones(ep + en, np.float32),
                "idx": self.idx[k],
                "pm": self.pmsk[:, k].copy(),
            }
            for nm, arr in extra.items():
                self._up(p + nm, arr)
            # activations, forward caches, backward temps
            shapes = {"usamp": (b, L), "out0": (m, H), "lk0": (m, H),
                      "xh0": (m, H), "bn0": (m, H), "h": (m, H),
                      "loc": (m, L), "pre": (m, L), "std": (m, L), "z": (m, L),
                      "dz": (m, L), "dloc": (m, L), "dstd": (m, L),
                      "dpre": (m, L), "dh": (m, H), "dbn": (m, H),
                      "bnstat": (2 * H,),
                      "klp": (0,), "sp_dco": (ep + en,),
                      "sp_att": (2 * (ep + en),), "sp_part": (2 * ng,),
                      "egrad": (m, L),
                      "vsub": (F, L), "gT": (F, b), "scl": (F,), "lgT": (F, b),
                      "pT": (F, b), "dmu": (F, b), "ds0": (F, b), "ds": (F, b),
                      "dsc": (F,), "db": (F,), "dlth": (F,), "nllp": (F,),
                      "dusamp": (b, L), "dvsub": (F, L)}
            for tag, nx in (("0", H), ("l", L), ("s", L)):
                shapes.update({
                    f"xp{tag}": (m, nx), f"a1h{tag}": (m,), f"a2h{tag}": (m,),
                    f"s{tag}": (e,), f"mx{tag}": (m,), f"ex{tag}": (e,),
                    f"den{tag}": (m,), f"att{tag}": (e,),
                    f"datt{tag}": (e,), f"dxp{tag}": (m, nx),
                    f"dden{tag}": (m,), f"duu{tag}": (e,),
                    f"dus{tag}": (m,), f"dud{tag}": (m,)})
            for nm, shp in shapes.items():
                if nm == "klp":
                    shp = (self.dev.grid(m * L)[0],)
                self._buf(p + nm, shp)
            self.dim[k] = {"m": m, "b": b, "F": F, "R": R, "H": H, "L": L,
                           "e": e, "npairs": ep + en, "ng": ng, "ep": ep,
                           "en": en, "G": G, "G2": G2}

    def _mk_guidance(self, src, dst, norm, sign, y, seed):
        p = "gd_"
        L = self.shape["vrepr"][1]
        self.gsrc = src, dst, norm, sign, y
        att = np.asarray(sign, np.float64) * np.asarray(norm, np.float64)
        self.gatt = att.astype(np.float32)
        self.npos = int((np.asarray(y) > 0.5).sum()) if y is not None else 0
        self.nneg = int(src.size - self.npos) if y is not None else 0
        self.gng = max(1, min(65535, src.size))
        pd = np.argsort(dst, kind="stable")
        pdr = np.argsort(src, kind="stable")
        s2 = np.concatenate([src, dst])
        t2 = np.concatenate([dst, src])
        pd2 = np.argsort(t2, kind="stable")
        self.Ggf = self._graph(np.asarray(src, np.uint32),
                               np.asarray(dst, np.uint32), self.V, "gf")
        self.Ggr = self._graph(np.asarray(dst, np.uint32),
                               np.asarray(src, np.uint32), self.V, "gr")
        self.Gg2 = self._graph(np.asarray(s2, np.uint32),
                               np.asarray(t2, np.uint32), self.V, "g2")
        self.ginp = {"eps": np.random.RandomState(seed).randn(self.V, L)
                     .astype(np.float32)}
        extra = {
            "src": np.asarray(src, np.uint32),
            "dst": np.asarray(dst, np.uint32),
            "sg": np.asarray(sign, np.float32),
            # only the fallback loss target; the edge set the loss reads is
            # `loss_edges` when one was given
            "y": (np.asarray(y, np.float32) if y is not None
                  else np.zeros(src.size, np.float32)),
            "att": att.astype(np.float32)[pd],
            "att_rev": np.ascontiguousarray(att.astype(np.float32)[pdr]),
            "perm2": (pd2 % src.size).astype(np.uint32),
            "eps": self.ginp["eps"],
        }
        for nm, arr in extra.items():
            self._up(p + nm, arr)
        for nm, shp in (("ptr", (self.V, L)), ("loc", (self.V, L)),
                        ("std", (self.V, L)), ("pre", (self.V, L)),
                        ("v", (self.V, L)), ("dv", (self.V, L)),
                        ("dloc", (self.V, L)), ("dstd", (self.V, L)),
                        ("dpre", (self.V, L)), ("dptr", (self.V, L)),
                        ("dco", (src.size,)), ("att2", (2 * src.size,)),
                        ("part", (2 * self.gng,)), ("grad", (self.V, L)),
                        ("dvrepr", (self.V, L)),
                        ("klp", (self.dev.grid(self.V * L)[0],))):
            self._buf(p + nm, shp)

    def _mk_loss_edges(self, src, dst, weight, sign):
        """The minibatch graph the ``v2g`` Bernoulli loss reads.

        Upstream's ``eidx``/``ewt``/``esgn`` (stamo.py 405): ``weight`` is the
        target ``log_prob`` reads, 1 for a drawn edge and 0 for a negative, and
        ``sign`` is the edge's sign.  The reverse graph and the destination
        permutation are the loss side's own: the gradient it produces flows
        into the same ``gd_v`` the encoder's sample lives in, so nothing is
        shared with the encoder's edge arrays but the vertices.
        """
        p = "gl_"
        L = self.shape["vrepr"][1]
        lsrc, ldst, lwt, lsg = (np.asarray(a) for a in (src, dst, weight, sign))
        hi = int(max(lsrc.max(), ldst.max())) if lsrc.size else -1
        if hi >= self.V:
            raise ValueError(f"loss edge vertex {hi} is outside guidance "
                             f"graph V={self.V}")
        self.EL = int(lsrc.size)
        self.lnpos = int((lwt > 0.5).sum())
        self.lnneg = self.EL - self.lnpos
        self.lng = max(1, min(65535, self.EL))
        s2 = np.concatenate([lsrc, ldst])
        t2 = np.concatenate([ldst, lsrc])
        pd2 = np.argsort(t2, kind="stable")
        self.Gg2l = self._graph(np.asarray(s2, np.uint32),
                                np.asarray(t2, np.uint32), self.V, "gl2")
        extra = {
            "src": lsrc.astype(np.uint32),
            "dst": ldst.astype(np.uint32),
            "sg": lsg.astype(np.float32),
            "y": lwt.astype(np.float32),
            "perm2": (pd2 % max(self.EL, 1)).astype(np.uint32),
        }
        for nm, arr in extra.items():
            self._up(p + nm, arr)
        for nm, shp in (("dco", (self.EL,)), ("att2", (2 * self.EL,)),
                        ("part", (2 * self.lng,)), ("grad", (self.V, L))):
            self._buf(p + nm, shp)
        self.loss_edges = (lsrc, ldst, lwt, lsg)

    def _seed_opt_state(self, state):
        for name, arr in state.items():
            if name not in self.p:
                raise KeyError(f"opt_state has {name!r}, which is not a "
                               f"parameter of this step")
            a = np.ascontiguousarray(np.asarray(arr, np.float32))
            if a.shape != self.shape[name]:
                raise ValueError(f"opt_state[{name!r}] is {a.shape}, the "
                                 f"parameter is {self.shape[name]}")
            self.dev.queue.write_buffer(self.sq["sq_" + name], 0,
                                        a.tobytes())

    def _mk_disc(self, L, hd, seed, dropout):
        p = "du_"
        self.Hd = hd
        rng = np.random.RandomState(seed)
        n = self.K * self.batch
        self.du_n = n
        self.du_mask = [
            (rng.rand(n, hd) < 1.0 - dropout).astype(np.float32)
            / (1.0 - dropout) for _ in range(2)]
        self._up(p + "dm0", self.du_mask[0])
        self._up(p + "dm1", self.du_mask[1])
        self._up(p + "y", np.concatenate(
            [np.full(self.batch, k) for k in range(self.K)]).astype(np.uint32))
        self.du_blk = {}
        for k in range(self.K):
            ar = np.arange(k * self.batch, (k + 1) * self.batch).astype(np.uint32)
            self.du_blk[k] = self._up(p + f"blk{k}", ar)
        # the first `batch` rows of a modality's latent, for `srow`: the
        # discriminator reads `loc[:batch]`, so its gradient lands there only
        self._up(p + "row", np.arange(self.batch).astype(np.uint32))
        for nm, shp in (("ucat", (n, L)), ("pre0", (n, hd)), ("h0", (n, hd)),
                        ("d0", (n, hd)), ("pre1", (n, hd)), ("h1", (n, hd)),
                        ("d1", (n, hd)), ("logits", (n, self.K)),
                        ("dlog", (n, self.K)), ("dl2", (n, self.K)),
                        ("pl", (n,)),
                        ("dd0", (n, hd)), ("dd1", (n, hd)), ("dh0", (n, hd)),
                        ("dh1", (n, hd)), ("dloc", (n, L)),
                        ("ducat", (self.batch, L))):
            self._buf(p + nm, shp)

    def _mk_cos(self):
        p, b = "cs_", self.batch
        L = self.shape["vrepr"][1]
        self._buf(p + "mean", (b, L))
        self._buf(p + "dmean", (b, L))
        den = self.pmsk.sum(1).astype(np.float32)
        self.den = den
        self.sel = []
        for k in range(self.K):
            sel = np.flatnonzero(self.pmsk[:, k] > 0).astype(np.uint32)
            self.sel.append(sel)
            s = max(1, sel.size)
            self._up(p + f"sel{k}", sel if sel.size else np.zeros(1, np.uint32))
            for nm, shp in ((f"xg{k}", (s, L)), (f"yg{k}", (s, L)),
                            (f"dxg{k}", (s, L)), (f"dyg{k}", (s, L)),
                            (f"part{k}", (s,))):
                self._buf(p + nm, shp)
            # pmsk[:, k] / (number of modalities this row is in): the paired
            # mean's weight, and the same weight back-propagates to modality k
            wj = self.pmsk[:, k] / np.maximum(den, 1.0)
            self._up(p + f"w{k}", wj.astype(np.float32))

    def _mk_noise(self, noise):
        self.noise = None
        if noise is not None:
            a = np.ascontiguousarray(noise, np.float32)
            self._up("du_noise", a)
            self.noise = a

    def _graph(self, src, dst, n, prefix):
        g = Graph(self.dev, src, dst, n)
        names = {}
        reg = {}
        for key, buf in g.b.items():
            names[key] = f"{prefix}_{key}"
            reg[names[key]] = buf
        self.dev.register(reg)
        self.named.update(reg)
        return names

    # ---- pass helpers ---------------------------------------------------
    def _scale(self, cp, src, dst, ln, b=1.0, c=1.0):
        g, s = self.dev.grid(ln)
        self.dev.dispatch(cp, "scale", [src, dst],
                          U(ln, fbits(b), fbits(c), s), g)

    def _mul(self, cp, a, b, o, ln):
        self.dev.dispatch(cp, "mul", [a, b, o], U(ln, self.dev.grid(ln)[1]),
                          self.dev.grid(ln)[0])

    # ---- the graph attention layer --------------------------------------
    def _layer(self, k, tag):
        p, m = f"k{k}_", self.dim[k]["m"]
        nx = {"0": self.dim[k]["H"], "l": self.dim[k]["L"],
              "s": self.dim[k]["L"]}[tag]
        nk = self.dim[k]["R"] if tag == "0" else self.dim[k]["H"]
        xin = p + ("rep" if tag == "0" else "h")
        w = {"0": "W0", "l": "Wl", "s": "Ws"}[tag]
        return {"p": p, "tag": tag, "m": m, "nx": nx, "nk": nk,
                "xin": xin, "W": p + w, "gW": "g_" + p + w,
                "a1": p + {"0": "a10", "l": "a1l", "s": "a1s"}[tag],
                "a2": p + {"0": "a20", "l": "a2l", "s": "a2s"}[tag],
                "G": self.dim[k]["G"]}

    def _attn_fwd(self, cp, L, out):
        """xp = xin @ W; a masked softmax over sigmoid(a1[dest] + a2[src]);
        out = attention @ xp.  STAGATE's layer has no bias."""
        dev, G, p, t, m, nx, nk = (self.dev, L["G"], L["p"], L["tag"],
                                   L["m"], L["nx"], L["nk"])
        e = self.dim[int(p[1])]["e"]
        dev.gemm(cp, L["xin"], L["W"], f"{p}xp{t}", m, nx, nk,
                 A=(nk, 1), B=(nx, 1))
        dev.gemm(cp, f"{p}xp{t}", L["a1"], f"{p}a1h{t}", m, 1, nx,
                 A=(nx, 1), B=(1, 1))
        dev.gemm(cp, f"{p}xp{t}", L["a2"], f"{p}a2h{t}", m, 1, nx,
                 A=(nx, 1), B=(1, 1))
        # core's `score` is US[src] + UD[dest]: a2 rides the source, a1 the
        # destination -- STAGATE's alpha[i, j] = Wh1[i] + Wh2[j].
        dev.dispatch(cp, "score", [f"{p}a2h{t}", f"{p}a1h{t}", G["src"],
                                   G["dst"], f"{p}s{t}"], U(e, 0),
                     (e + 63) // 64)
        dev.dispatch(cp, "mx", [f"{p}s{t}", G["sd"], G["ed"], f"{p}mx{t}"],
                     U(m), m)
        dev.dispatch(cp, "exp", [f"{p}s{t}", f"{p}mx{t}", G["dst"],
                                 f"{p}ex{t}"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{p}ex{t}", G["sd"], G["ed"], G["idx"],
                                  f"{p}den{t}"], U(m, 0, 0), m)
        dev.dispatch(cp, "att", [f"{p}ex{t}", f"{p}den{t}", G["dst"],
                                 f"{p}att{t}"], U(e), (e + 63) // 64)
        dev.dispatch(cp, "msg", [f"{p}att{t}", f"{p}xp{t}", G["src"], G["sd"],
                                 G["ed"], out], U(m, nx), m)

    def _attn_bwd(self, cp, L, dout, dxin=None):
        dev, G, p, t, m, nx, nk = (self.dev, L["G"], L["p"], L["tag"],
                                   L["m"], L["nx"], L["nk"])
        e = self.dim[int(p[1])]["e"]
        dev.dispatch(cp, "datt", [dout, f"{p}xp{t}", G["src"], G["dst"],
                                  f"{p}datt{t}"], U(e, nx), (e + 63) // 64)
        dev.dispatch(cp, "dxs", [f"{p}att{t}", dout, G["ss"], G["es"],
                                 G["idx"], G["dst_s"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.dispatch(cp, "dden", [f"{p}datt{t}", f"{p}att{t}", f"{p}den{t}",
                                  G["dst"], G["sd"], G["ed"], f"{p}dden{t}"],
                     U(m), m)
        dev.dispatch(cp, "dukv", [f"{p}datt{t}", f"{p}den{t}", f"{p}dden{t}",
                                  f"{p}ex{t}", f"{p}s{t}", G["dst"],
                                  f"{p}duu{t}"], U(e, 0), (e + 63) // 64)
        dev.dispatch(cp, "gsum", [f"{p}duu{t}", G["sd"], G["ed"], G["idx"],
                                  f"{p}dud{t}"], U(m, 0, 0), m)
        dev.dispatch(cp, "gsum", [f"{p}duu{t}", G["ss"], G["es"], G["idx"],
                                  f"{p}dus{t}"], U(m, 1, 0), m)
        # the source side differentiates a2, the destination side a1
        dev.gemm(cp, f"{p}xp{t}", f"{p}dus{t}", "g_" + L["a2"], nx, 1, m,
                 A=(1, nx), B=(1, 1), acc=1)
        dev.gemm(cp, f"{p}xp{t}", f"{p}dud{t}", "g_" + L["a1"], nx, 1, m,
                 A=(1, nx), B=(1, 1), acc=1)
        dev.dispatch(cp, "rank1", [f"{p}dus{t}", L["a2"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.dispatch(cp, "rank1", [f"{p}dud{t}", L["a1"], f"{p}dxp{t}"],
                     U(m, nx), m)
        dev.gemm(cp, L["xin"], f"{p}dxp{t}", L["gW"], nk, nx, m,
                 A=(1, nk), B=(nx, 1), acc=1)
        if dxin is not None:
            dev.gemm(cp, f"{p}dxp{t}", L["W"], dxin, m, nk, nx,
                     A=(nx, 1), B=(1, nx), acc=1)

    # ---- forward --------------------------------------------------------
    def forward(self):
        """Every encoder, both decoders, the guidance graph, the edge losses,
        the paired cosine and the first discriminator pass.  No readback."""
        dev = self.dev
        enc = dev.create_command_encoder()
        enc.clear_buffer(self.named["cs_mean"], 0,
                         self.batch * self.shape["vrepr"][1] * 4)
        cp = dev.pass_(enc)
        self._guide_fwd(cp)
        for k in range(self.K):
            self._enc_fwd(cp, k)
            self._dec_fwd(cp, k)
        self._cos_fwd(cp)
        self._du_fwd(cp)
        cp.end()
        dev.submit(enc)

    def _enc_fwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        m, H, L = d["m"], d["H"], d["L"]
        self._attn_fwd(cp, self._layer(k, "0"), p + "out0")
        g, s = dev.grid(m * H)
        dev.dispatch(cp, "lky", [p + "out0", p + "lk0"], U(m * H, 0, s), g)
        dev.dispatch(cp, "bnstats", [p + "lk0", p + "bng", p + "bnb", p + "xh0",
                                     p + "bn0", p + "bnstat"], U(m, H), H)
        self._mul(cp, p + "bn0", p + "dm", p + "h", m * H)
        self._attn_fwd(cp, self._layer(k, "l"), p + "loc")
        self._attn_fwd(cp, self._layer(k, "s"), p + "pre")
        g, s = dev.grid(m * L)
        dev.dispatch(cp, "sp", [p + "pre", p + "std"], U(m * L, 0, s), g)
        dev.dispatch(cp, "rep", [p + "loc", p + "std", p + "eps", p + "z"],
                     U(m * L), (m * L + 63) // 64)
        # the KL term's value, with a zero gradient weight: the backward's own
        # call adds the gradient, but the loss is read before it runs
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(m * L, fbits(0.0), s),
                     (m * L + 63) // 64)
        self._scale(cp, p + "z", p + "usamp", self.batch * L, 1.0, 0.0)
        # the spatial edge loss, straight from z
        npairs, ep, en = d["npairs"], d["ep"], d["en"]
        dev.dispatch(cp, "edge", [p + "sp_src", p + "sp_dst", p + "z",
                                  p + "sp_sg", p + "sp_y", p + "sp_dco",
                                  p + "sp_part"],
                     U(npairs, L, fbits(1.0 / max(ep, 1)),
                       fbits(1.0 / max(en, 1)), fbits(self.lam_gate), d["ng"]),
                     d["ng"])
        g, _ = dev.grid(2 * npairs)
        dev.dispatch(cp, "gath", [p + "perm2", p + "sp_dco", p + "sp_att"],
                     U(2 * npairs, 1, g), g)
        G2 = d["G2"]
        dev.dispatch(cp, "msg", [p + "sp_att", p + "z", G2["src"], G2["sd"],
                                 G2["ed"], p + "egrad"], U(m, L), m)
        self._scale(cp, p + "egrad", p + "dz", m * L, 1.0, 0.0)

    def _dec_fwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        F, nb, L = d["F"], self.batch, d["L"]
        g, _ = dev.grid(F)
        # one row per workgroup: the row stride is the workgroup count, not
        # grid()'s element stride (which would skip every row past the first)
        dev.dispatch(cp, "gath", [p + "idx", "gd_v", p + "vsub"], U(F, L, g), g)
        dev.gemm(cp, p + "vsub", p + "usamp", p + "gT", F, nb, L,
                 A=(L, 1), B=(1, L))
        g, s = dev.grid(F)
        dev.dispatch(cp, "sp", [p + "scale", p + "scl"], U(F, 0, s), g)
        g, s = dev.grid(F * nb)
        dev.dispatch(cp, "aff", [p + "scl", p + "bias", p + "gT", p + "lgT"],
                     U(F * nb, nb, s), g)
        dev.dispatch(cp, "smaxb", [p + "lgT", p + "pT"], U(F, nb), nb)
        dev.dispatch(cp, "nbdec", [p + "pT", p + "lth", p + "xT", p + "lv",
                                   p + "dmu", p + "nllp", p + "dlth"],
                     U(F, nb, fbits(self.lam_data * self.mw[k] / (F * nb))), F)

    def _guide_fwd(self, cp):
        dev, p, V, L = self.dev, "gd_", self.V, self.shape["vrepr"][1]
        dev.dispatch(cp, "msg", [p + "att", "vrepr", self.Ggf["src"],
                                 self.Ggf["sd"], self.Ggf["ed"], p + "ptr"],
                     U(V, L), V)
        g, s = dev.grid(V * L)
        dev.gemm(cp, p + "ptr", "gWl", p + "loc", V, L, L,
                 A=(L, 1), B=(L, 1))
        dev.dispatch(cp, "bias", ["gbl", p + "loc"], U(V * L, L, s), g)
        dev.gemm(cp, p + "ptr", "gWs", p + "pre", V, L, L,
                 A=(L, 1), B=(L, 1))
        dev.dispatch(cp, "bias", ["gbs", p + "pre"], U(V * L, L, s), g)
        dev.dispatch(cp, "sp", [p + "pre", p + "std"], U(V * L, 0, s), g)
        dev.dispatch(cp, "rep", [p + "loc", p + "std", p + "eps", p + "v"],
                     U(V * L), (V * L + 63) // 64)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(V * L, fbits(0.0), s),
                     (V * L + 63) // 64)
        # The graph loss reads the minibatch's edges when the caller supplied
        # them, and its own reverse graph carries the gradient back to `gd_v`;
        # without them the whole graph is both halves, as a one-step check
        # hands it in.
        if self.loss_edges is not None:
            self._edge_fwd(cp, "gl_", self.EL, self.lnpos, self.lnneg,
                           self.lng, self.Gg2l)
        else:
            self._edge_fwd(cp, "gd_", self.E, self.npos, self.nneg,
                           self.gng, self.Gg2)

    def _edge_fwd(self, cp, p, ne, npos, nneg, ng, G):
        """``GraphDecoder`` on ``p``'s edges and its VJP into ``gd_v``.

        ``edge`` scores ``sign * <v[src], v[dst]>`` against the target and
        writes the derivative of the scaled loss; ``gath`` puts it in the
        destination-sorted order of the 2``ne``-edge reverse graph, and ``msg``
        collects it per vertex.  The scale is ``lam_graph * K / avgc`` in both
        halves, with ``avgc`` from the edge set the loss reads.
        """
        dev, V, L = self.dev, self.V, self.shape["vrepr"][1]
        avgc = (npos > 0) + (nneg > 0)
        dev.dispatch(cp, "edge", [p + "src", p + "dst", "gd_v", p + "sg",
                                  p + "y", p + "dco", p + "part"],
                     U(ne, L, fbits(1.0 / max(npos, 1)),
                       fbits(1.0 / max(nneg, 1)),
                       fbits(self.lam_graph * self.K / max(avgc, 1)), ng), ng)
        g, _ = dev.grid(2 * ne)
        dev.dispatch(cp, "gath", [p + "perm2", p + "dco", p + "att2"],
                     U(2 * ne, 1, g), g)
        dev.dispatch(cp, "msg", [p + "att2", "gd_v", G["src"], G["sd"],
                                 G["ed"], p + "grad"], U(V, L), V)
        self._scale(cp, p + "grad", "gd_dv", V * L, 1.0, 0.0)

    def _cos_fwd(self, cp):
        dev, p = self.dev, "cs_"
        L = self.shape["vrepr"][1]
        # `cs_mean` is cleared by the caller before the pass opens: an
        # accumulate kernel cannot also be the zeroing write (WebGPU rejects
        # one buffer as both read and read_write in a dispatch)
        for k in range(self.K):
            self._rws(cp, p + f"w{k}", f"k{k}_z", p + "mean", L)
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if not nsel:
                continue
            g, _ = dev.grid(nsel)
            dev.dispatch(cp, "gath", [p + f"sel{k}", f"k{k}_z", p + f"xg{k}"],
                         U(nsel, L, g), g)
            dev.dispatch(cp, "gath", [p + f"sel{k}", p + "mean", p + f"yg{k}"],
                         U(nsel, L, g), g)
            dev.dispatch(cp, "cosg", [p + f"xg{k}", p + f"yg{k}",
                                      p + f"dxg{k}", p + f"part{k}"],
                         U(nsel, L, fbits(1.0 / nsel)), nsel)
            dev.dispatch(cp, "cosy", [p + f"xg{k}", p + f"yg{k}",
                                      p + f"dyg{k}"],
                         U(nsel, L, fbits(1.0 / nsel)), nsel)

    def _rws(self, cp, w, src, dst, cols):
        ln = self.batch * cols
        g, s = self.dev.grid(ln)
        self.dev.dispatch(cp, "rws", [w, src, dst], U(ln, cols, s), g)

    def _du_fwd(self, cp):
        dev, p, n, Hd = self.dev, "du_", self.du_n, self.Hd
        L, K = self.shape["vrepr"][1], self.K
        b = self.batch
        for k in range(self.K):
            dev.dispatch(cp, "srow", [p + f"blk{k}", f"k{k}_loc", p + "ucat"],
                         U(b, L, fbits(1.0)), b)
        if self.anneal and self.noise is not None:
            self._scale(cp, "du_noise", p + "ucat", n * L,
                        self.anneal * 1.5, 1.0)
        g, s = dev.grid(n * Hd)
        dev.gemm(cp, p + "ucat", "dW0", p + "pre0", n, Hd, L,
                 A=(L, 1), B=(Hd, 1))
        dev.dispatch(cp, "bias", ["db0", p + "pre0"], U(n * Hd, Hd, s), g)
        dev.dispatch(cp, "lky", [p + "pre0", p + "h0"], U(n * Hd, 0, s), g)
        self._mul(cp, p + "h0", p + "dm0", p + "d0", n * Hd)
        dev.gemm(cp, p + "d0", "dW1", p + "pre1", n, Hd, Hd,
                 A=(Hd, 1), B=(Hd, 1))
        dev.dispatch(cp, "bias", ["db1", p + "pre1"], U(n * Hd, Hd, s), g)
        dev.dispatch(cp, "lky", [p + "pre1", p + "h1"], U(n * Hd, 0, s), g)
        self._mul(cp, p + "h1", p + "dm1", p + "d1", n * Hd)
        dev.gemm(cp, p + "d1", "dW2", p + "logits", n, K, Hd,
                 A=(Hd, 1), B=(K, 1))
        dev.dispatch(cp, "bias", ["db2", p + "logits"], U(n * K, K, s), g)
        dev.dispatch(cp, "celoss", [p + "logits", p + "y", p + "dlog",
                                    p + "pl"], U(n, K, fbits(1.0 / n)), n)

    # ---- the discriminator's own step ------------------------------------
    def dsc_step(self):
        """``train_step``'s first half: the adversarial loss's backward and the
        discriminator's RMSprop update."""
        dev = self.dev
        enc = dev.create_command_encoder()
        for nm in self.du_names:
            enc.clear_buffer(self.g["g_" + nm], 0,
                             int(np.prod(self.shape[nm])) * 4)
        cp = dev.pass_(enc)
        # ``compute_losses(dsc_only=True)`` returns ``lam_align * dsc_loss``
        # (stamo.py:375-376), and ``train_step`` backwards *that* (:506-508)
        self._du_bwd(cp, self.lam_align)
        self._rms(cp, self.du_names)
        cp.end()
        dev.submit(enc)

    def _du_bwd(self, cp, w):
        """The discriminator backward, scaled by ``w``.

        ``w`` is ``+lam_align`` for the discriminator's own step and
        ``-lam_align`` for the generator's: ``gen_loss = vae_loss -
        lam_align * dsc_loss`` (stamo.py:476), so the same pass yields the
        generator's discriminator gradient with the opposite sign.
        """
        dev, p, n, Hd = self.dev, "du_", self.du_n, self.Hd
        L, K = self.shape["vrepr"][1], self.K
        g, s = dev.grid(n * Hd)
        self._scale(cp, p + "dlog", p + "dl2", n * K, w, 0.0)
        dev.gemm(cp, p + "d1", p + "dl2", "g_dW2", Hd, K, n,
                 A=(1, Hd), B=(K, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dl2", "g_db2"], U(n, K), K)
        dev.gemm(cp, p + "dl2", "dW2", p + "dd1", n, Hd, K,
                 A=(K, 1), B=(1, K))
        self._mul(cp, p + "dd1", p + "dm1", p + "dh1", n * Hd)
        dev.dispatch(cp, "lkyg", [p + "pre1", p + "dh1"], U(n * Hd, 0, s), g)
        dev.gemm(cp, p + "d0", p + "dh1", "g_dW1", Hd, Hd, n,
                 A=(1, Hd), B=(Hd, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dh1", "g_db1"], U(n, Hd), Hd)
        dev.gemm(cp, p + "dh1", "dW1", p + "dd0", n, Hd, Hd,
                 A=(Hd, 1), B=(1, Hd))
        self._mul(cp, p + "dd0", p + "dm0", p + "dh0", n * Hd)
        dev.dispatch(cp, "lkyg", [p + "pre0", p + "dh0"], U(n * Hd, 0, s), g)
        dev.gemm(cp, p + "ucat", p + "dh0", "g_dW0", L, Hd, n,
                 A=(1, L), B=(Hd, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dh0", "g_db0"], U(n, Hd), Hd)
        dev.gemm(cp, p + "dh0", "dW0", p + "dloc", n, L, Hd,
                 A=(Hd, 1), B=(1, Hd))

    def _rms(self, cp, names):
        # ``self.lr`` is read here, at dispatch: ``fit`` lowers ``trainer.lr``
        # between epochs and the next step must pick it up
        for nm in names:
            ln = int(np.prod(self.shape[nm]))
            g, s = self.dev.grid(ln)
            self.dev.dispatch(cp, "rms", [nm, "sq_" + nm, "g_" + nm],
                              U(ln, fbits(self.lr), fbits(self.alpha),
                                fbits(self.rms_eps), s), g)

    # ---- the generator's backward ----------------------------------------
    def backward(self):
        """The second discriminator pass on its updated weights, the whole
        generator backward, and every other parameter's RMSprop update."""
        dev = self.dev
        enc = dev.create_command_encoder()
        for nm in self.p:
            enc.clear_buffer(self.g["g_" + nm], 0,
                             int(np.prod(self.shape[nm])) * 4)
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            for nm in ("dloc", "dstd", "dh", "dvsub", "dusamp"):
                enc.clear_buffer(self.named[p + nm], 0,
                                 int(np.prod(self.bshape[p + nm])) * 4)
            for tag in ("0", "l", "s"):
                enc.clear_buffer(self.named[p + f"datt{tag}"], 0,
                                 d["e"] * 4)
        # `dv` is not cleared: the guidance graph's loss has already put its
        # gradient there during the forward, and the decoders add to it
        for nm in ("dloc", "dstd", "dpre", "dptr", "dvrepr"):
            enc.clear_buffer(self.named["gd_" + nm], 0,
                             self.V * self.shape["vrepr"][1] * 4)
        enc.clear_buffer(self.named["cs_dmean"], 0,
                         self.batch * self.shape["vrepr"][1] * 4)
        # `_du_fwd` scatters each modality's block into `ucat`; the backward's
        # second pass re-runs it, and without this the input doubles
        enc.clear_buffer(self.named["du_ucat"], 0,
                         self.du_n * self.shape["vrepr"][1] * 4)
        cp = dev.pass_(enc)
        # the discriminator as it now stands: its loss and its input gradient.
        # ``gen_loss`` subtracts ``lam_align * dsc_loss``, so this pass is the
        # negative of the one the discriminator took above.
        self._du_fwd(cp)
        self._du_bwd(cp, -self.lam_align)
        self._cos_bwd(cp)
        for k in range(self.K):
            self._dec_bwd(cp, k)
            self._du_grad(cp, k)
            self._enc_bwd(cp, k)
        self._guide_bwd(cp)
        self._rms(cp, self.vae_names)
        cp.end()
        dev.submit(enc)

    def _du_grad(self, cp, k):
        """Extract modality k's block of ``∂gen/∂u_cat`` into ``du_ducat``.

        ``compute_losses`` feeds the discriminator ``u[k].mean`` (stamo.py:364),
        i.e. the posterior's ``loc`` -- not the sample ``z`` -- so this term
        belongs on ``dloc`` for the first ``batch`` rows only and never on
        ``dstd``.  ``_enc_bwd`` adds the block after it copies ``dz`` into
        ``dloc``, before the loc attention's backward reads it.
        """
        dev, L, b = self.dev, self.shape["vrepr"][1], self.batch
        g, _ = dev.grid(b)
        dev.dispatch(cp, "gath", ["du_" + f"blk{k}", "du_dloc", "du_ducat"],
                     U(b, L, g), g)

    def _cos_bwd(self, cp):
        dev, p, L = self.dev, "cs_", self.shape["vrepr"][1]
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if not nsel:
                continue
            dev.dispatch(cp, "srow", [p + f"sel{k}", p + f"dxg{k}",
                                      f"k{k}_dz"],
                         U(nsel, L, fbits(self.lam_cos)), nsel)
            dev.dispatch(cp, "srow", [p + f"sel{k}", p + f"dyg{k}",
                                      p + "dmean"],
                         U(nsel, L, fbits(self.lam_cos)), nsel)
        for k in range(self.K):
            self._rws(cp, p + f"w{k}", p + "dmean", f"k{k}_dz", L)

    def _dec_bwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        F, nb, L = d["F"], self.batch, d["L"]
        dev.dispatch(cp, "smaxbb", [p + "pT", p + "dmu", p + "ds0"],
                     U(F, nb), nb)
        dev.dispatch(cp, "dscl", [p + "ds0", p + "lv", p + "gT", p + "ds",
                                  p + "dsc", p + "db", p + "scl"],
                     U(F, nb), F)
        # gt = usamp @ vsub.t(): the embedding's gradient goes through vsub,
        # the latent's through usamp
        # ds is stored (features, batch), so its batch stride is 1 and its
        # feature stride nb: A[m, k] = ds[k * nb + m]
        dev.gemm(cp, p + "ds", p + "vsub", p + "dusamp", nb, L, F,
                 A=(1, nb), B=(L, 1))
        dev.gemm(cp, p + "ds", p + "usamp", p + "dvsub", F, L, nb,
                 A=(nb, 1), B=(L, 1))
        dev.dispatch(cp, "srow", [p + "idx", p + "dvsub", "gd_dv"],
                     U(F, L, fbits(1.0)), F)
        # the parameter gradients: one value per feature.  scale_lin goes
        # through softplus at forward time (sc.py:622), so its gradient does
        # too.
        g, s = dev.grid(F)
        dev.dispatch(cp, "spg", [p + "scale", p + "dsc"], U(F, 0, s), g)
        self._scale(cp, p + "dsc", "g_" + p + "scale", F, 1.0, 0.0)
        self._scale(cp, p + "db", "g_" + p + "bias", F, 1.0, 0.0)
        self._scale(cp, p + "dlth", "g_" + p + "lth", F, 1.0, 0.0)
        self._scale(cp, p + "dusamp", p + "dz", nb * L, 1.0, 1.0)

    def _enc_bwd(self, cp, k):
        dev, d, p = self.dev, self.dim[k], f"k{k}_"
        m, F, H, L = d["m"], d["F"], d["H"], d["L"]
        self._scale(cp, p + "dz", p + "dloc", m * L, 1.0, 0.0)
        # the discriminator reads `loc` (stamo.py:364), not the sample z, so
        # its gradient joins dloc here -- after the sample-dependent terms are
        # copied across, and deliberately not through `eps` into dstd
        dev.dispatch(cp, "srow", ["du_row", "du_ducat", p + "dloc"],
                     U(self.batch, L, fbits(1.0)), self.batch)
        g, s = self.dev.grid(m * L)
        dev.dispatch(cp, "mul", [p + "dz", p + "eps", p + "dstd"], U(m * L, s), g)
        wkl = self.lam_data * self.mw[k] * self.lam_kl / (m * F)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(m * L, fbits(wkl), s),
                     (m * L + 63) // 64)
        # std layer: the gradient enters through softplus' (the std layer has
        # no other input), so `dstd` is what the attention sees.
        dev.dispatch(cp, "spg", [p + "pre", p + "dstd"], U(m * L, 0, s), g)
        self._attn_bwd(cp, self._layer(k, "s"), p + "dstd", p + "dh")
        self._attn_bwd(cp, self._layer(k, "l"), p + "dloc", p + "dh")
        # dropout, batch norm, leaky
        self._mul(cp, p + "dh", p + "dm", p + "dbn", m * H)
        g, s = self.dev.grid(m * H)
        dev.dispatch(cp, "bnback", [p + "dbn", p + "xh0", p + "bng",
                                    p + "bnstat", "g_" + p + "bng",
                                    "g_" + p + "bnb"], U(m, H), H)
        dev.dispatch(cp, "lkyg", [p + "lk0", p + "dbn"], U(m * H, 0, s), g)
        self._attn_bwd(cp, self._layer(k, "0"), p + "dbn")

    def _guide_bwd(self, cp):
        dev, p, V, L = self.dev, "gd_", self.V, self.shape["vrepr"][1]
        self._scale(cp, p + "dv", p + "dloc", V * L, 1.0, 1.0)
        g, s = dev.grid(V * L)
        wkl = self.lam_graph * self.K * self.lam_kl / (V * V)
        dev.dispatch(cp, "klg", [p + "loc", p + "std", p + "dloc", p + "dstd",
                                 p + "klp"], U(V * L, fbits(wkl), s),
                     (V * L + 63) // 64)
        # dpre = (dv + dKL/dstd) * softplus'(pre)
        dev.dispatch(cp, "mul", [p + "dv", p + "eps", p + "dpre"],
                     U(V * L, s), g)
        dev.dispatch(cp, "vadd", [p + "dpre", p + "dstd"],
                     U(V * L, 0, ((V * L + 63) // 64) * 64),
                     (V * L + 63) // 64)
        dev.dispatch(cp, "spg", [p + "pre", p + "dpre"], U(V * L, 0, s), g)
        dev.gemm(cp, p + "ptr", p + "dloc", "g_gWl", L, L, V,
                 A=(1, L), B=(L, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dloc", "g_gbl"], U(V, L), L)
        dev.gemm(cp, p + "dloc", "gWl", p + "dptr", V, L, L,
                 A=(L, 1), B=(1, L))
        dev.gemm(cp, p + "ptr", p + "dpre", "g_gWs", L, L, V,
                 A=(1, L), B=(L, 1), acc=1)
        dev.dispatch(cp, "colsum", [p + "dpre", "g_gbs"], U(V, L), L)
        dev.gemm(cp, p + "dpre", "gWs", p + "dptr", V, L, L,
                 A=(L, 1), B=(1, L), acc=1)
        # dvrepr[src] += att[e] * dptr[dst]
        dev.dispatch(cp, "msg", [p + "att_rev", p + "dptr", self.Ggr["src"],
                                 self.Ggr["sd"], self.Ggr["ed"],
                                 p + "dvrepr"], U(V, L), V)
        self._scale(cp, p + "dvrepr", "g_vrepr", V * L, 1.0, 1.0)

    # ---- the whole thing --------------------------------------------------
    def step(self):
        self.forward()
        self.dsc_step()
        self.backward()

    # ---- readouts ---------------------------------------------------------
    def terms(self):
        """Every loss term ``compute_losses`` returns, plus the totals."""
        dev = self.dev
        out, xel = {}, 0.0
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            F, nb, m = d["F"], self.batch, d["m"]
            nll = float(dev.read(p + "nllp", (F,)).sum()) / (F * nb)
            kl = float(dev.read(p + "klp", self.bshape[p + "klp"]).ravel().sum()) \
                / (m * F)
            out[f"x{k}_nll"], out[f"x{k}_kl"] = nll, kl
            out[f"x{k}_elbo"] = nll + self.lam_kl * kl
            xel += self.mw[k] * out[f"x{k}_elbo"]
            part = dev.read(p + "sp_part", (2 * d["ng"],))
            out[f"gate_rec{k}"] = (float(part[1::2].sum()) / max(d["ep"], 1)
                                   + float(part[0::2].sum()) / max(d["en"], 1))
        # the graph loss's own edge set: the minibatch when one was given,
        # otherwise the same set the encoder read
        if self.loss_edges is None:
            pg, ng, npos, nneg = "gd_", self.gng, self.npos, self.nneg
        else:
            pg, ng, npos, nneg = "gl_", self.lng, self.lnpos, self.lnneg
        part = dev.read(pg + "part", (2 * ng,))
        avgc = max((npos > 0) + (nneg > 0), 1)
        gnll = (float(part[1::2].sum()) / max(npos, 1)
                + float(part[0::2].sum()) / max(nneg, 1)) / avgc
        gkl = float(dev.read("gd_klp", self.bshape["gd_klp"]).ravel().sum()) \
            / (self.V * self.V)
        out["g_nll"], out["g_kl"] = gnll, gkl
        out["g_elbo"] = gnll + self.lam_kl * gkl
        cos = 0.0
        for k in range(self.K):
            nsel = int(self.sel[k].size)
            if nsel:
                cos += float(dev.read(f"cs_part{k}", (nsel,)).sum())
        out["cos_loss"] = cos
        out["vae_recon"] = self.lam_data * xel
        out["gate_rec_loss"] = sum(out[f"gate_rec{k}"] for k in range(self.K))
        out["dsc_loss"] = float(dev.read("du_pl", (self.du_n,)).sum())
        out["vae_loss"] = (out["vae_recon"]
                           + self.lam_graph * self.K * out["g_elbo"]
                           + self.lam_cos * cos
                           + self.lam_gate * out["gate_rec_loss"])
        out["gen_loss"] = out["vae_loss"] - self.lam_align * out["dsc_loss"]
        return out

    def forward_tensors(self):
        """The forward buffers a diff test reads (they survive ``step``)."""
        out = {}
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            H, L, m, F, nb = d["H"], d["L"], d["m"], d["F"], self.batch
            out[f"h{k}"] = self.dev.read(p + "h", (m, H))
            out[f"loc{k}"] = self.dev.read(p + "loc", (m, L))
            out[f"std{k}"] = self.dev.read(p + "std", (m, L))
            out[f"z{k}"] = self.dev.read(p + "z", (m, L))
            out[f"usamp{k}"] = self.dev.read(p + "usamp", (nb, L))
            out[f"mu{k}"] = self.dev.read(p + "pT", (F, nb))
            out[f"att{k}"] = self.dev.read(p + "attl", (d["e"],))
        L = self.shape["vrepr"][1]
        out["v_loc"] = self.dev.read("gd_loc", (self.V, L))
        out["v_std"] = self.dev.read("gd_std", (self.V, L))
        out["v"] = self.dev.read("gd_v", (self.V, L))
        out["cos_mean"] = self.dev.read("cs_mean", (self.batch, L))
        out["du_logits"] = self.dev.read("du_logits", (self.du_n, self.K))
        return out

    def params(self):
        return {k: self.dev.read(k, self.shape[k]) for k in self.p}

    def grads(self):
        return {k: self.dev.read("g_" + k, self.shape[k]) for k in self.p}

    def optimizer_state(self):
        """The RMSprop second moments, ``{parameter name: sq}``.

        torch.optim.RMSprop keeps one ``square_avg`` per parameter; seeding a
        fresh step with these arrays (``opt_state``) is what carries the
        optimiser across the per-minibatch step objects.
        """
        return {k: self.dev.read("sq_" + k, self.shape[k]) for k in self.p}

    def latent(self, k):
        return self.dev.read(f"k{k}_z", (self.M[k], self.shape["vrepr"][1]))

    def resample(self, seed):
        """Replace the resident noise and dropout masks with fresh draws."""
        rng = np.random.RandomState(seed)
        L = self.shape["vrepr"][1]
        for k in range(self.K):
            p, d = f"k{k}_", self.dim[k]
            eps = rng.randn(d["m"], L).astype(np.float32)
            dm = (rng.rand(d["m"], d["H"]) < 0.8).astype(np.float32) / 0.8
            for nm, arr in ((p + "eps", eps), (p + "dm", dm)):
                self.dev.queue.write_buffer(self.named[nm], 0,
                                            np.ascontiguousarray(arr).tobytes())
        self.dev.queue.write_buffer(
            self.named["gd_eps"], 0,
            np.ascontiguousarray(rng.randn(self.V, L).astype(np.float32)).tobytes())


def anchor_pairs(spatial_src, spatial_dst, embed_src, embed_dst, alpha=0.5,
                 dev=None, max_iter=10000):
    """STAMO's stage-2 anchor pairing, with ``gw.SemirelaxedFGW`` as the solver.

    ``utils.FGWOT_mapping`` (1186-1248) builds the problem from the coordinates
    and the pretrain embeddings::

        D1 = ||x_i - x_j|| ;  D2 = ||y_i - y_j|| ;  M = ||u_i - v_j||
        D1 *= M.max() / max(D1[D1 > 0]) ;  the same for D2
        p = q = uniform ;  alpha = 0.5 ;  square_loss

    then pairs each source spot with ``argmax(plan, axis=1)`` and drops every
    pair whose target repeats (``pd.Series(max).duplicated()`` keeps the
    first).  Returns ``(src_index, dst_index, plan)``.
    """
    a = np.asarray(spatial_src, np.float64)
    b = np.asarray(spatial_dst, np.float64)
    u = np.asarray(embed_src, np.float64)
    v = np.asarray(embed_dst, np.float64)

    def dist(x, y):
        return np.sqrt(np.maximum(
            (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * x @ y.T,
            0.0))

    d1, d2, m = dist(a, a), dist(b, b), dist(u, v)
    d1 = d1 / d1[d1 > 0].max() * m.max()
    d2 = d2 / d2[d2 > 0].max() * m.max()
    p = np.full(a.shape[0], 1.0 / a.shape[0])
    dev = Device() if dev is None else dev
    solver = SemirelaxedFGW(dev, a.shape[0], b.shape[0], max_iter=max_iter)
    solver.set_inputs(d1, d2, m, p, alpha=alpha)
    solver.solve()
    plan = solver.plan()
    best = np.argmax(plan, axis=1)
    seen, src, dst = {}, [], []
    for i, j in enumerate(best):
        if int(j) not in seen:
            seen[int(j)] = i
            src.append(i)
            dst.append(int(j))
    return np.asarray(src, np.int64), np.asarray(dst, np.int64), plan


def tutorial_step(dev=None, seed=0):
    """The step at ``Tutorial1_RNA_H3K27ac``'s shape, for timing.

    Two modalities of 5000 features, ``rep`` 50 (``X_feat`` and ``X_lsi``),
    latent 50, hidden 256, discriminator hidden 256, batch 128, and -- the two
    numbers that are host-side and therefore stated here -- 512 one-hop
    neighbours appended to the minibatch and a guidance-edge minibatch of 6000.
    ``fit`` draws the latter as ``ceil(graph.size / GRAPH_BATCHES)`` from a
    guidance graph of roughly 10 edges per vertex; the arrays are synthetic
    because the tutorial's data and guidance graph are the caller's input.
    """
    rng = np.random.RandomState(seed)
    K, batch, m, F, R, L, H, hd = 2, 128, 128 + 512, 5000, 50, 50, 256, 256
    x = [rng.poisson(0.8, (batch, F)).astype(np.float32) for _ in range(K)]
    rep = [rng.randn(m, R).astype(np.float32) for _ in range(K)]
    adj = []
    for _ in range(K):
        a = np.zeros((m, m), np.float32)
        np.fill_diagonal(a, 1.0)
        for i in range(m):
            j = rng.randint(0, m, 6)
            a[i, j] = 1.0
            a[j, i] = 1.0
        adj.append(a)
    V, E = 20000, 6000
    src = rng.randint(0, V, E)
    dst = rng.randint(0, V, E)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    deg = np.maximum(np.bincount(dst, minlength=V)[dst], 1)
    norm = (1.0 / np.sqrt(deg)).astype(np.float32)
    sign = rng.choice([-1.0, 1.0], src.size).astype(np.float32)
    y = (rng.rand(src.size) < 0.5).astype(np.float32)
    idx = [rng.permutation(V)[:F].astype(np.uint32) for _ in range(K)]
    pmsk = np.ones((batch, K), np.float32)
    return Step(x, rep, adj, pmsk, (src, dst, norm, sign, y), idx,
                H=H, L=L, hd=hd, seed=seed, dev=dev)


# =====================================================================
# host-side: the guidance graph, the minibatch collate and the epoch loop
#
# Upstream builds the guidance graph before training (``genomics.py``
# ``rna_anchored_guidance_graph`` 473, its ``window_graph`` 372,
# ``graph.py`` ``compose_multigraph`` 19 / ``reachable_vertices`` 97, and
# ``Bed.expand`` 185 / ``interval_dist`` 352 / ``dist_power_decay`` 445);
# then ``STAMOModel.fit`` (stamo.py 948) turns it into a ``GraphDataset``
# (data.py 800) and a ``AnnDataset`` (data.py 380) whose ``__getitem__``
# (524) appends each anchor's one-hop neighbours, and ``Trainer.fit``
# (base.py 116) runs the epochs with the ``LRScheduler`` and
# ``EarlyStopping`` plugins (plugins.py 176, 64).
#
# These pieces are host-side: numpy arrays in, numpy arrays out.  The
# arithmetic is the index selection, the edge sweep and the schedule; no
# model forward.
# =====================================================================

# The STAMOModel class attributes that turn a protocol into epochs
# (stamo.py 777-780).  They are "effective optimization progress", so the
# AUTO formulas divide them by the learning rate and the epoch's batch count.
GRAPH_BATCHES = 32
ALIGN_BURNIN_PRG = 8.0
MAX_EPOCHS_PRG = 48.0
PATIENCE_PRG = 4.0
REDUCE_LR_PATIENCE_PRG = 2.0


# ------------------------------------------------------- the guidance graph
def dist_power_decay(d):
    r"""``genomics.dist_power_decay`` (445): ``((d + 1000) / 1000) ** -0.75``."""
    return ((abs(d) + 1000.0) / 1000.0) ** -0.75


def _interval_dist(chrom_a, a_start, a_stop, chrom_b, b_start, b_stop):
    """``genomics.interval_dist`` (352), on half-open intervals.

    Cross-chromosome intervals are infinitely far apart, signed by the
    chromosome names; touching intervals (``a_stop == b_start``) are one bp
    apart, not zero, because the overlap test is strict (``start < stop``).
    """
    if chrom_a != chrom_b:
        return float("inf") * (-1 if chrom_a < chrom_b else 1)
    if a_start < b_stop and b_start < a_stop:
        return 0
    if a_stop <= b_start:
        return a_stop - b_start - 1
    return a_start - b_stop + 1


def _sort_intervals(chrom, start, stop):
    """The order ``bedtools sort`` produces: chromosome name, then start.

    pybedtools calls ``bedtools sort``, which orders by chromosome
    (lexicographic) then start; ties are left to the implementation, so the
    inputs here should have distinct starts per chromosome.  The index array
    returned keeps the original positions so names stay attached.
    """
    order = np.lexsort((stop, start, np.asarray(chrom, dtype=object)))
    return order


def window_edges(left, right, window_size):
    """``genomics.window_graph`` (372)'s sweep, without pybedtools.

    ``left`` and ``right`` are dictionaries of parallel arrays
    (``chrom``, ``start``, ``stop``, ``name``).  Both are sorted by
    chromosome then start, and a left feature is connected to every right
    feature whose signed distance falls in ``[-window_size, window_size]``.
    The sweep keeps a window of right features already seen; a feature that
    has fallen further than ``window_size`` behind is dropped, and the scan
    of unseen right features breaks as soon as one lies beyond
    ``window_size`` ahead.

    Returns ``(left_pos, right_pos, dist)`` as arrays of original row
    positions, in edge-insertion order.
    """
    li = _sort_intervals(left["chrom"], left["start"], left["stop"])
    ri = _sort_intervals(right["chrom"], right["start"], right["stop"])
    lc = [left["chrom"][i] for i in li]
    ls = [int(left["start"][i]) for i in li]
    le = [int(left["stop"][i]) for i in li]
    rc = [right["chrom"][i] for i in ri]
    rs = [int(right["start"][i]) for i in ri]
    re_ = [int(right["stop"][i]) for i in ri]
    window = []          # positions into the sorted right arrays, in insertion order
    pos = 0              # next unseen right feature
    out_l, out_r, out_d = [], [], []
    for a in range(len(li)):
        keep = True
        for b in list(window):
            d = _interval_dist(lc[a], ls[a], le[a], rc[b], rs[b], re_[b])
            if -window_size <= d <= window_size:
                out_l.append(li[a])
                out_r.append(ri[b])
                out_d.append(d)
            elif d > window_size:
                window.remove(b)
            else:
                keep = False
                break
        if not keep:
            continue
        while pos < len(rc):
            d = _interval_dist(lc[a], ls[a], le[a], rc[pos], rs[pos], re_[pos])
            if -window_size <= d <= window_size:
                out_l.append(li[a])
                out_r.append(ri[pos])
                out_d.append(d)
            elif d > window_size:
                pos += 1
                continue
            window.append(pos)
            pos += 1
            if d < -window_size:
                break
    return (np.asarray(out_l, np.int64), np.asarray(out_r, np.int64),
            np.asarray(out_d, np.int64))


class Guidance:
    """A directed multigraph with the iteration order networkx gives.

    ``networkx`` iterates a ``MultiDiGraph``'s edges grouped by source node,
    in node-insertion order and, within a node, in adjacency-insertion
    order.  ``GraphDataset.graph2triplet`` (data.py 866) walks that order and
    the edge order then decides which edge each random draw lands on, so it
    has to be reproduced, not just the edge set.

    ``names`` is the vertex insertion order and ``edge_names()`` yields
    ``(src, dst, weight, sign, kind)`` in iteration order -- names, not
    indices, so a graph survives a reload.
    """

    def __init__(self):
        self.names = []
        self._idx = {}
        self._out = {}       # name -> list of (dst_name, weight, sign, kind)

    @classmethod
    def from_edges(cls, names, edges):
        """Build from an explicit vertex order and an explicit edge order.

        The order is networkx's: vertices in insertion order, edges grouped by
        source and, within a source, in insertion order.  Read a graphml with
        ``for (u, v, key), d in nx_graph.edges.items()`` to get that order.
        """
        g = cls()
        for n in names:
            if n not in g._idx:
                g._idx[n] = len(g.names)
                g.names.append(n)
                g._out[n] = []
        for u, v, w, s, kind in edges:
            g._out[u].append((v, w, s, kind))
        return g

    def add_edge(self, u, v, weight, sign, kind):
        for n in (u, v):
            if n not in self._idx:
                self._idx[n] = len(self.names)
                self.names.append(n)
                self._out[n] = []
        self._out[u].append((v, weight, sign, kind))

    def edge_names(self):
        """Edges as ``(u, v, weight, sign, kind)``, in upstream's order."""
        for u in self.names:
            for v, w, s, kind in self._out[u]:
                yield u, v, w, s, kind

    def subgraph(self, keep):
        """``nx.Graph.subgraph``: both endpoints kept, order preserved."""
        keep = set(keep)
        g = Guidance()
        for n in self.names:
            if n in keep:
                g._idx[n] = len(g.names)
                g.names.append(n)
                g._out[n] = []
        for u, v, w, s, kind in self.edge_names():
            if u in keep and v in keep:
                g._out[u].append((v, w, s, kind))
        return g

    def reverse(self, kind=None):
        """``networkx.reverse``: re-added in *this* graph's iteration order.

        ``kind`` relabels the reversed edges; upstream sets them to ``"rev"``
        before composing (genomics.py 573-575).
        """
        g = Guidance()
        for u, v, w, s, k in self.edge_names():
            g.add_edge(v, u, w, s, kind if kind is not None else k)
        return g

    def compose(self, other):
        """``graph.compose_multigraph`` (19): this graph's edges then other's."""
        g = Guidance()
        for u, v, w, s, kind in self.edge_names():
            g.add_edge(u, v, w, s, kind)
        for u, v, w, s, kind in other.edge_names():
            g.add_edge(u, v, w, s, kind)
        return g

    def reachable(self, source):
        """``graph.reachable_vertices`` (97): forward descendants plus source."""
        seen = set()
        stack = [n for n in source if n in self._idx]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for v, _, _, _ in self._out[n]:
                if v not in seen:
                    stack.append(v)
        return seen


def rna_anchored_guidance_graph(rna, others, gene_region="combined",
                                promoter_len=2000, extend_range=0,
                                extend_fn=dist_power_decay, signs=None,
                                propagate_highly_variable=True):
    """``genomics.rna_anchored_guidance_graph`` (473), on numpy arrays.

    ``rna`` and each of ``others`` are dictionaries of ``name``, ``chrom``,
    ``start``, ``stop``; ``rna`` also carries ``strand`` (+/-/.), used by
    ``gene_region="combined"`` which expands every gene ``promoter_len`` bp
    upstream of its transcription start site only (``Bed.expand`` 185 with
    asymmetric arguments is strand-aware).  ``highly_variable`` is a boolean
    array on both sides when ``propagate_highly_variable`` is set.

    Each ``others`` dataset is one window graph over the same RNA bed,
    signed by ``signs`` (default +1); the graphs are composed, made
    symmetric by composing with the reversed graph, and every feature gets a
    self-loop of weight 1.  Returns ``(guidance, propagated)``, where
    ``propagated`` has one boolean mask per ``others`` dataset (the HVG flags
    upstream writes back into ``other.var``).
    """
    signs = [1] * len(others) if signs is None else list(signs)
    if len(others) != len(signs):
        raise ValueError("Length of `others` and `signs` must match!")
    if set(signs).difference({-1, 1}):
        raise ValueError("`signs` can only contain {-1, 1}!")

    left = {"chrom": list(rna["chrom"]),
            "start": np.asarray(rna["start"], np.int64),
            "stop": np.asarray(rna["stop"], np.int64),
            "name": list(rna["name"])}
    if gene_region in ("combined", "promoter"):
        strand = rna.get("strand")
        if strand is None:
            raise ValueError(f"`gene_region='{gene_region}'` reads strand")
        pos = np.asarray([s == "+" for s in strand])
        neg = np.asarray([s == "-" for s in strand])
        if pos.sum() + neg.sum() != pos.size:
            raise ValueError("Not all features are strand specific!")
        if gene_region == "promoter":
            # strand_specific_start_site (147): a one-bp TSS interval
            left["stop"] = np.where(pos, left["start"] + 1, left["stop"])
            left["start"] = np.where(neg, left["stop"] - 1, left["start"])
        # Bed.expand(promoter_len, 0) (185), asymmetric => strand-aware
        left["start"] = np.where(pos, left["start"] - promoter_len,
                                 left["start"])
        left["stop"] = np.where(neg, left["stop"] + promoter_len, left["stop"])
        left["start"] = np.maximum(left["start"], 0)
    elif gene_region != "gene_body":
        raise ValueError("Unrecognized `gene_region`!")

    graph = Guidance()
    for other, sign in zip(others, signs):
        right = {"chrom": list(other["chrom"]),
                 "start": np.asarray(other["start"], np.int64),
                 "stop": np.asarray(other["stop"], np.int64),
                 "name": list(other["name"])}
        lp, rp, dist = window_edges(left, right, extend_range)
        for a, b, d in zip(lp, rp, dist):
            graph.add_edge(left["name"][int(a)], right["name"][int(b)],
                           float(extend_fn(abs(int(d)))), int(sign), "fwd")

    if propagate_highly_variable:
        hvg = [n for n, h in zip(rna["name"], rna["highly_variable"]) if h]
        reach = graph.reachable(hvg)
        propagated = [[n in reach for n in other["name"]] for other in others]
    else:
        propagated = [list(other["highly_variable"]) for other in others]

    graph = graph.compose(graph.reverse(kind="rev"))

    # every feature in every dataset gets a self-loop (genomics.py 585-589);
    # upstream iterates a set here, so the insertion order of *isolated*
    # features is hash-dependent there and first-seen here
    done = set()
    for ds in (rna,) + tuple(others):
        for n in ds["name"]:
            if n not in done:
                done.add(n)
                graph.add_edge(n, n, 1.0, 1, "loop")
    return graph, propagated


def vertex_degrees(eidx, ewt, vnum=None, direction="both"):
    """``num.vertex_degrees`` (315): weighted degree, scipy's coo sum.

    scipy sums in the matrix's dtype, so the result keeps the weights' dtype;
    the graph's probabilities are computed in it and drive ``numpy``'s
    sampler, which means the dtype is part of the sampling, not cosmetic.
    The sums themselves are accumulated in float64 and cast, so a graph with
    non-unit weights can differ from scipy's float32 accumulation in the last
    bit.
    """
    eidx = np.asarray(eidx, np.int64)
    ewt = np.asarray(ewt)
    dtype = ewt.dtype
    vnum = int(eidx.max()) + 1 if vnum is None else int(vnum)
    if direction == "in":
        return np.bincount(eidx[1], weights=ewt, minlength=vnum).astype(dtype)
    if direction == "out":
        return np.bincount(eidx[0], weights=ewt, minlength=vnum).astype(dtype)
    if direction == "both":
        deg = (np.bincount(eidx[0], weights=ewt, minlength=vnum)
               + np.bincount(eidx[1], weights=ewt, minlength=vnum)).astype(dtype)
        loop = np.bincount(eidx[1][eidx[0] == eidx[1]],
                           weights=ewt[eidx[0] == eidx[1]],
                           minlength=vnum).astype(dtype)
        return deg - loop
    raise ValueError("Unrecognized direction!")


def normalize_edges(eidx, ewt, method="keepvar"):
    """``num.normalize_edges`` (349), the "keepvar" default the trainer uses.

    ``keepvar`` divides each edge by the square root of its target's
    in-degree; vertices with no in-edges normalise to zero (the
    ``~isfinite`` branch) rather than to infinity.
    """
    if method not in ("in", "out", "sym", "keepvar"):
        raise ValueError("Unrecognized method!")
    eidx = np.asarray(eidx, np.int64)
    ewt = np.asarray(ewt)
    enorm = np.array(ewt, copy=True)
    if method in ("in", "keepvar", "sym"):
        deg = vertex_degrees(eidx, ewt, direction="in")
        with np.errstate(divide="ignore"):
            norm = np.power(deg[eidx[1]], -1 if method == "in" else -0.5)
        norm[~np.isfinite(norm)] = 0.0
        enorm = enorm * norm
    if method in ("out", "sym"):
        deg = vertex_degrees(eidx, ewt, direction="out")
        with np.errstate(divide="ignore"):
            norm = np.power(deg[eidx[0]], -1 if method == "out" else -0.5)
        norm[~np.isfinite(norm)] = 0.0
        enorm = enorm * norm
    return enorm


def edge_triplets(guidance, vertices):
    """``GraphDataset.graph2triplet`` (866): edges as index/weight/sign arrays.

    The graph is iterated in its own order (see :class:`Guidance`), and each
    endpoint is looked up in ``vertices``.  Upstream's directed conversion is
    the identity for a guidance graph, which is already directed.
    """
    vertices = list(vertices)
    pos = {n: i for i, n in enumerate(vertices)}
    i, j, w, s = [], [], [], []
    for u, v, weight, sign, _kind in guidance.edge_names():
        if u not in pos or v not in pos:
            raise ValueError("Missing vertices!")
        i.append(pos[u])
        j.append(pos[v])
        w.append(weight)
        s.append(sign)
    # ``get_default_numpy_dtype()`` casts the weights and signs to float32
    # (data.py 863-866); the sampling probabilities are computed in it
    return (np.stack([np.asarray(i, np.int64), np.asarray(j, np.int64)])
            if i else np.zeros((2, 0), np.int64),
            np.asarray(w, np.float32), np.asarray(s, np.float32))


# ------------------------------------------------------- the minibatch collate
def _get_indexer(haystack, needles):
    """``pandas.Index.get_indexer`` on a list of names: -1 where absent."""
    pos = {n: i for i, n in enumerate(haystack)}
    return np.asarray([pos.get(n, -1) for n in needles], np.int64)


class AnnDataset:
    """``models.data.AnnDataset`` (380), train mode.

    ``xuids`` is one array of cell names per modality, ``arrays`` the five
    extracted blocks ``(x, xrep, xbch, xlbl, xdwt)``, each a list of dense
    arrays over the modality's own rows, and ``adjs`` each modality's
    ``(n, n)`` spatial adjacency (dense; upstream keeps CSR until the
    submatrix is densified, which is the only form the model sees).

    The shared view is the concatenation of the modalities' names with
    duplicates dropped (an ``obs_name`` shared by two modalities becomes one
    row that is present in both); ``pmsk`` marks, per row, which modalities
    the row really occurs in, and a row absent from a modality borrows a
    real row of it -- cyclically at construction, at random on each shuffle
    (``_get_idx_pmsk`` 453).

    ``__getitem__`` (524) returns upstream's flat list: the five blocks for
    every modality, then each modality's spatial submatrix, then each
    modality's identity (the "raw" adjacency), then the paired mask.
    """

    def __init__(self, xuids, arrays, adjs, mode="train", getitem_size=1):
        if mode not in ("train", "eval"):
            raise ValueError("Invalid `mode`!")
        self.mode = mode
        self.xuids = [list(x) for x in xuids]
        self.arrays = {k: [np.asarray(a) for a in v] for k, v in arrays.items()}
        self.adjs = [np.asarray(a) for a in adjs]
        self.getitem_size = getitem_size
        self.data_idx = [_get_indexer(x, self._view_names())
                         for x in self.xuids]
        self.view_idx = self._view_names()
        self.size = len(self.view_idx)
        self.shuffle_idx, self.shuffle_pmsk = self._get_idx_pmsk(self.view_idx)
        self.shuffle_seed = None

    def _view_names(self):
        seen, out = set(), []
        for x in self.xuids:
            for n in x:
                if n not in seen:
                    seen.add(n)
                    out.append(n)
        return out

    def _get_idx_pmsk(self, view_idx, random_fill=False, rs=None):
        out_idx, out_msk = [], []
        for xuid in self.xuids:
            idx = _get_indexer(xuid, view_idx)
            pmsk = idx >= 0
            n_true = int(pmsk.sum())
            n_false = int(pmsk.size - n_true)
            if n_false:
                if random_fill:
                    idx[~pmsk] = rs.choice(idx[pmsk], n_false, replace=True)
                else:
                    idx[~pmsk] = idx[pmsk][np.mod(np.arange(n_false), n_true)]
            out_idx.append(idx)
            out_msk.append(pmsk)
        return np.stack(out_idx, axis=1), np.stack(out_msk, axis=1)

    def prepare_shuffle(self, random_seed=0):
        self.shuffle_seed = int(random_seed)

    def propose_shuffle(self, seed):
        """``AnnDataset.propose_shuffle`` (753): permutation, then refill."""
        rs = np.random.RandomState(seed)
        view_idx = [self.view_idx[i] for i in rs.permutation(self.size)]
        return self._get_idx_pmsk(view_idx, random_fill=True, rs=rs)

    def accept_shuffle(self, shuffled):
        self.shuffle_idx, self.shuffle_pmsk = shuffled

    def shuffle(self):
        """``Dataset.shuffle`` (182) with no workers: one seed per call."""
        self.accept_shuffle(self.propose_shuffle(self.shuffle_seed))
        self.shuffle_seed += 1

    def __len__(self):
        if self.mode == "train":
            return int(self.size / self.getitem_size)
        return int(np.ceil(self.size / self.getitem_size))

    def _index_array(self, arr, idx):
        return arr[idx]

    def __getitem__(self, index):
        s = slice(index * self.getitem_size,
                  min((index + 1) * self.getitem_size, self.size))
        shuffle_idx = self.shuffle_idx[s].T          # (K, n)
        shuffle_pmsk = self.shuffle_pmsk[s]
        new_idx_list, items = [], []
        keys = list(self.arrays)
        for block in keys:
            for ii in range(len(self.xuids)):
                data = self.arrays[block][ii]
                if len(new_idx_list) == len(self.xuids):
                    items.append(self._index_array(data, new_idx_list[ii]))
                    continue
                idx = shuffle_idx[ii]
                new_idx = self._k_hop_subgraph(idx, self.adjs[ii])
                neighbour = list(set(new_idx) - set(idx))
                if neighbour:
                    new_idx = np.concatenate([idx, neighbour])
                else:
                    new_idx = idx
                items.append(self._index_array(data, new_idx))
                new_idx_list.append(new_idx)
        for ii, adj in enumerate(self.adjs):
            idx = new_idx_list[ii]
            items.append(adj[np.ix_(idx, idx)])
        for ii in range(len(self.xuids)):
            items.append(np.eye(shuffle_idx[ii].size))
        items.append(shuffle_pmsk)
        return items

    @staticmethod
    def _k_hop_subgraph(idx, adj):
        """``data.k_hop_subgraph`` (38) at one hop, ``source_to_target``.

        The adjacency's ``(row, col)`` entries are edges row -> col, and the
        function follows them backwards: the neighbours of ``idx`` are the
        rows whose edge points at one of the anchors.  The subset is the
        anchors plus those predecessors, unique and sorted.
        """
        reach = adj[:, idx] != 0 if adj.size else np.zeros((adj.shape[0], 0), bool)
        rows = np.flatnonzero(reach.any(axis=1)) if idx.size else np.zeros(0, np.int64)
        return np.unique(np.concatenate([np.asarray(idx, np.int64), rows.astype(np.int64)]))


class GraphDataset:
    """``models.data.GraphDataset`` (800): the guidance graph as edge samples.

    Each epoch's shuffle draws ``effective_enum`` real edges with
    replacement, weighted by ``eprob``, then ``neg_samples`` negative
    endpoints per drawn edge, weighted by ``vprob`` (the degree
    distribution with self-loops de-emphasised), rejecting any negative that
    already exists with the same sign.  Weights are 1 for a drawn edge and 0
    for a negative; signs are carried over from the drawn edge
    (``propose_shuffle`` 925).
    """

    def __init__(self, eidx, ewt, esgn, neg_samples=1, weighted_sampling=True,
                 deemphasize_loops=True, getitem_size=1):
        self.eidx = np.asarray(eidx, np.int64)
        self.ewt = np.asarray(ewt)          # dtype drives the sampler
        self.esgn = np.asarray(esgn)
        self.eset = {(int(i), int(j), int(s)) for (i, j), s in
                     zip(self.eidx.T, self.esgn)}
        self.vnum = int(self.eidx.max()) + 1
        if weighted_sampling:
            if deemphasize_loops:
                non_loop = self.eidx[0] != self.eidx[1]
                eidx_, ewt_ = self.eidx[:, non_loop], self.ewt[non_loop]
            else:
                eidx_, ewt_ = self.eidx, self.ewt
            degree = vertex_degrees(eidx_, ewt_, vnum=self.vnum,
                                    direction="both")
        else:
            degree = np.ones(self.vnum, dtype=self.ewt.dtype)
        degree_sum = degree.sum()
        self.vprob = degree / degree_sum if degree_sum else \
            np.ones(self.vnum, dtype=self.ewt.dtype) / self.vnum
        effective = self.ewt.sum()
        self.eprob = self.ewt / effective
        self.effective_enum = round(float(effective))
        self.neg_samples = neg_samples
        self.size = self.effective_enum * (1 + neg_samples)
        self.getitem_size = getitem_size
        self.shuffle_seed = None
        self.samp_eidx = None
        self.samp_ewt = None
        self.samp_esgn = None

    def prepare_shuffle(self, random_seed=0):
        self.shuffle_seed = int(random_seed)

    def propose_shuffle(self, seed):
        rs = np.random.RandomState(seed)
        pi, pj, pw, ps = self.eidx[0], self.eidx[1], self.ewt, self.esgn
        psamp = rs.choice(self.ewt.size, self.effective_enum, replace=True,
                          p=self.eprob)
        pi_, pj_, pw_, ps_ = pi[psamp], pj[psamp], pw[psamp], ps[psamp]
        pw_ = np.ones_like(pw_)
        ni_ = np.tile(pi_, self.neg_samples)
        nw_ = np.zeros(pw_.size * self.neg_samples, dtype=pw_.dtype)
        ns_ = np.tile(ps_, self.neg_samples)
        nj_ = rs.choice(self.vnum, pj_.size * self.neg_samples, replace=True,
                        p=self.vprob)
        remain = np.asarray([k for k, item in enumerate(zip(ni_, nj_, ns_))
                             if item in self.eset], np.int64)
        while remain.size:                    # upstream's infinite loop on dense graphs
            newnj = rs.choice(self.vnum, remain.size, replace=True, p=self.vprob)
            nj_[remain] = newnj
            remain = remain[np.asarray(
                [item in self.eset for item in zip(ni_[remain], newnj,
                                                   ns_[remain])], bool)]
        idx = np.stack([np.concatenate([pi_, ni_]), np.concatenate([pj_, nj_])])
        w = np.concatenate([pw_, nw_])
        s = np.concatenate([ps_, ns_])
        perm = rs.permutation(idx.shape[1])
        return idx[:, perm], w[perm], s[perm]

    def accept_shuffle(self, shuffled):
        self.samp_eidx, self.samp_ewt, self.samp_esgn = shuffled

    def shuffle(self):
        self.accept_shuffle(self.propose_shuffle(self.shuffle_seed))
        self.shuffle_seed += 1

    def __len__(self):
        return int(np.ceil(self.size / self.getitem_size))

    def __getitem__(self, index):
        s = slice(index * self.getitem_size,
                  min((index + 1) * self.getitem_size, self.size))
        return [self.samp_eidx[:, s], self.samp_ewt[s], self.samp_esgn[s]]


# ---------------------------------------------------------------- the schedule
def anneal_at(epoch, align_burnin):
    """The burn-in factor on the adversarial loss (``compute_losses`` 368-369).

    ``anneal = max(1 - (epoch - 1) / align_burnin, 0) if align_burnin else 0``

    Three cases matter and the third is easy to miss:

    * ``align_burnin`` a positive count: the noise decays linearly from 1 at
      epoch 1 to 0 at ``align_burnin + 1``;
    * ``align_burnin = None`` (or 0): falsy, so there is *no* noise at all --
      this is the state ``get_losses`` runs in, because only ``fit`` sets the
      attribute (stamo.py 652) and resets it to ``None`` afterwards (679);
    * ``align_burnin = inf``, which ``models.train`` uses for the pretrain
      stage (models/__init__.py 190): ``(epoch-1)/inf`` is 0 for every finite
      epoch, so the factor stays at 1 for the whole stage.

    The discriminator's input is nudged by ``anneal * BURNIN_NOISE_EXAG``
    (1.5) times a noise draw whose standard deviation is the latents' own
    per-dimension standard deviation -- the draw itself is an input here.
    """
    return max(1.0 - (epoch - 1) / align_burnin, 0.0) if align_burnin else 0.0


def resolve_hyperparams(data_size, data_batch_size, lr, val_split=0.1,
                        graph_size=None, graph_batches=GRAPH_BATCHES):
    """``STAMOModel.fit``'s AUTO block (stamo.py 1000-1032).

    ``batch_per_epoch = data.size * (1 - val_split) / data_batch_size`` and
    each protocol number becomes ``max(ceil(prg / lr / batch_per_epoch),
    ceil(prg))``: the larger of "the epochs that give this much effective
    progress at this learning rate and batch count" and the raw number of
    epochs.  ``graph_batch_size`` splits the graph's sampled-edge count into
    ``GRAPH_BATCHES`` (32) batches.
    """
    batch_per_epoch = data_size * (1 - val_split) / data_batch_size

    def auto(prg):
        return max(int(np.ceil(prg / lr / batch_per_epoch)),
                   int(np.ceil(prg)))

    out = {"align_burnin": auto(ALIGN_BURNIN_PRG),
           "max_epochs": auto(MAX_EPOCHS_PRG),
           "patience": auto(PATIENCE_PRG),
           "reduce_lr_patience": auto(REDUCE_LR_PATIENCE_PRG)}
    if graph_size is not None:
        out["graph_batch_size"] = int(np.ceil(graph_size / graph_batches))
    return out


def _epoch_order(n, seed):
    """The order one epoch visits its fetches in.

    Upstream's ``DataLoader`` gets a ``torch.Generator`` seeded with
    ``random_seed`` and keeps drawing ``randperm`` from it, so the order is
    torch's sampler.  This port substitutes a numpy permutation seeded the
    same way (``random_seed + pass index``); the *set* visited is every fetch
    exactly once either way, and that is what the loop's arithmetic is about.
    """
    return np.random.RandomState(seed).permutation(n)


class History:
    """What ``fit`` leaves behind: the schedule it ran and what each epoch did."""

    def __init__(self, schedule):
        self.schedule = dict(schedule)
        # one dict per epoch: metrics, anneal, lr, n_lrs, and the fetch order
        self.epochs = []
        self.stop = None          # 'max_epochs' | 'early_stop' | 'nan'
        self.best_epoch = None    # the checkpoint's epoch, if any
        self.restored = False     # whether the best checkpoint was reloaded

    def __repr__(self):
        return (f"History(epochs={len(self.epochs)}, stop={self.stop!r}, "
                f"best_epoch={self.best_epoch}, restored={self.restored})")


def fit(trainer, data, graph, *, val_split=0.1, data_batch_size=128,
        graph_batch_size=None, align_burnin=None, safe_burnin=True,
        max_epochs=None, patience=None, reduce_lr_patience=None,
        wait_n_lrs=1, random_seed=0, fetches_per_batch=1, sampler=None,
        monitor="vae_loss", lr_factor=0.1, lr_threshold=1e-4, lr_eps=1e-8):
    """``Trainer.fit`` (base.py 116) with STAMO's plugins (stamo.py 540).

    ``trainer`` owns the parameters and both optimizers; the loop owns the
    batching, the schedule and the plugins.  Upstream's contract, which this
    keeps:

    * ``trainer.set_graph(eidx, enorm, esgn)`` before the first epoch, with
      ``enorm = normalize_edges(graph.eidx, graph.ewt)`` over the *whole*
      guidance graph (stamo.py 625-629) -- the graph encoder reads these,
      while the loss reads each minibatch's own edges -- and
      ``trainer.clear_graph()`` afterwards (stamo.py 680-682);
    * ``trainer.train_step(batch, gbatch, epoch, anneal)`` once per data
      fetch; the graph loader is cycled when it runs out (``ParallelDataLoader`` 953),
      and every restart of either loader reshuffles its dataset
      (``DataLoader.__iter__`` 935);
    * at the end of an epoch: the averages, then the learning-rate scheduler
      (only past the burn-in), then the checkpoint and early stopping (only
      past the burn-in and, when ``wait_n_lrs`` is set, only after that many
      learning-rate reductions have happened) -- plugin order, base.py
      190-198;
    * ``TerminateOnNan`` (base.py 154) stops after the iteration that
      produced a non-finite loss;
    * at the end the best-scoring checkpoint is restored, unless it was
      saved on the very epoch that ended in NaNs (plugins.py 145-160).

    ``trainer`` must provide ``lr`` (a settable float), ``train_step``,
    ``set_graph``, ``clear_graph``, ``snapshot`` and ``restore``.  Parameters
    and the optimizers' running state are the trainer's and carry across
    steps; the loop carries the datasets' shuffle seeds, the epoch counter,
    the two scheduler states and the checkpoint.

    The iteration counts are the datasets' own lengths (``AnnDataset`` in
    train mode floors, ``GraphDataset`` ceilings), which is what upstream
    yields at the default fetch size: its ``DataLoader`` batches one dataset
    item at a time, so ``drop_last`` never drops anything.

    Validation: upstream has none.  ``val_split`` is required but never used
    -- the split and the validator are commented out (stamo.py 613-616 and
    640-650), ``val_loader`` is ``None``, and early stopping therefore
    monitors the *training* average.  The argument is kept because
    ``resolve_hyperparams`` scales ``batch_per_epoch`` by ``1 - val_split``.

    Returns a :class:`History`.
    """
    required = {"graph_batch_size": graph_batch_size,
                "align_burnin": align_burnin, "max_epochs": max_epochs,
                "random_seed": random_seed}
    for name, value in required.items():
        if value is None:
            raise ValueError(f"`{name}` must be specified!")
    sampler = _epoch_order if sampler is None else sampler

    data.getitem_size = max(1, round(data_batch_size / fetches_per_batch))
    graph.getitem_size = max(1, round(graph_batch_size / fetches_per_batch))
    data.prepare_shuffle(random_seed=random_seed)
    graph.prepare_shuffle(random_seed=random_seed)

    eidx, ewt, esgn = graph.eidx, graph.ewt, graph.esgn
    trainer.set_graph(eidx, normalize_edges(eidx, ewt), esgn)

    burnin = align_burnin if safe_burnin else 0
    hist = History({"val_split": val_split,
                    "data_batch_size": data_batch_size,
                    "graph_batch_size": graph_batch_size,
                    "align_burnin": align_burnin, "safe_burnin": safe_burnin,
                    "max_epochs": max_epochs, "patience": patience,
                    "reduce_lr_patience": reduce_lr_patience,
                    "wait_n_lrs": wait_n_lrs, "random_seed": random_seed,
                    "monitor": monitor})
    lr_best, lr_bad, lr_lrs = None, 0, 0
    es_best, es_bad = None, 0
    ck_epoch, ck_score, ck_snapshot = None, None, None
    nan = False
    last_output = None
    graph_passes = 0
    try:
        for epoch in range(1, int(max_epochs) + 1):
            anneal = anneal_at(epoch, align_burnin)
            order = sampler(len(data), random_seed + epoch - 1)
            data.shuffle()
            graph.shuffle()
            graph_passes += 1
            gorder = sampler(len(graph), random_seed + graph_passes - 1)
            sums, counts = {}, 0
            nan = False
            gpos = 0
            graph_used = []
            for i in order:
                batch = data[int(i)]
                if gpos >= len(gorder):          # cycled graph loader
                    graph.shuffle()
                    graph_passes += 1
                    gorder = sampler(len(graph), random_seed + graph_passes - 1)
                    gpos = 0
                gbatch = graph[int(gorder[gpos])]
                graph_used.append(int(gorder[gpos]))
                gpos += 1
                last_output = trainer.train_step(batch, gbatch, epoch, anneal)
                counts += 1
                for k, v in last_output.items():
                    sums.setdefault(k, []).append(float(v))
                if any(not np.isfinite(float(v)) for v in last_output.values()):
                    nan = True
                    break
            metrics = {k: float(np.mean(v)) for k, v in sums.items()}
            record = {"epoch": epoch, "anneal": float(anneal),
                      "steps": counts, "metrics": metrics, "nan": nan,
                      "lr": float(trainer.lr), "n_lrs": lr_lrs,
                      "order": [int(i) for i in order],
                      "graph_order": graph_used, "graph_passes": graph_passes}
            hist.epochs.append(record)
            metric = metrics[monitor]
            if reduce_lr_patience is not None and epoch > burnin:
                if lr_best is None or metric < lr_best * (1.0 - lr_threshold):
                    lr_best, lr_bad = metric, 0
                else:
                    lr_bad += 1
                if lr_bad > reduce_lr_patience:
                    new_lr = max(float(trainer.lr) * lr_factor, 0.0)
                    if float(trainer.lr) - new_lr > lr_eps:
                        trainer.lr = new_lr
                        lr_lrs += 1
                    lr_bad = 0
                record["lr"] = float(trainer.lr)
                record["n_lrs"] = lr_lrs
            if patience is not None and epoch > burnin and lr_lrs >= wait_n_lrs:
                score = -metric
                if ck_score is None or score > ck_score:
                    ck_epoch, ck_score = epoch, score
                    ck_snapshot = trainer.snapshot()
                if es_best is None:
                    es_best = score
                elif score > es_best:
                    es_best, es_bad = score, 0
                else:
                    es_bad += 1
                if es_bad >= patience:
                    hist.stop = "nan" if nan else "early_stop"
                    break
            if nan:
                hist.stop = "nan"
                break
        if hist.stop is None:
            hist.stop = "max_epochs"
        # plugins.py 145-160: the newest checkpoint is dropped when the run
        # ended on NaNs, then the best one is restored
        if ck_snapshot is not None:
            last_epoch = hist.epochs[-1]["epoch"]
            if not (nan and ck_epoch == last_epoch):
                trainer.restore(ck_snapshot)
                hist.best_epoch = ck_epoch
                hist.restored = True
    finally:
        trainer.clear_graph()
    return hist


# ------------------------------------------------------------ the trainer
def step_noise(seed, step, *, M, H, L, hd, V, n, dropout=0.2, anneal=0.0,
               adj=None):
    """One step's host draws, keyed by ``(seed, step)``.

    ``Step`` takes its reparameterisation noise and dropout masks as *input*
    (the module docstring's resident-draw contract), and a trainer that builds
    a fresh step per minibatch must hand each one its own draws.  Upstream
    redraws from torch's ambient RNG every call; this keys a numpy stream by
    the step index so a run is reproducible and a reference can be handed the
    same arrays.  Draw order: per modality ``eps`` then ``dm``, then the
    guidance sample's ``eps``, the two discriminator masks and -- when the
    burn-in is active -- the discriminator's input noise; the spatial edge
    pairs come last, each modality's negative sampler from one derived seed
    (``_spatial_edges``, PyG's rule).

    ``adj`` is the minibatch's spatial submatrices when the caller wants the
    edge-loss pairs drawn here too; without it ``Step`` draws them itself.
    """
    rs = np.random.RandomState([int(seed), int(step)])
    keep = 1.0 - dropout
    out = {"eps": [], "dm": []}
    for m in M:
        out["eps"].append(rs.randn(m, L).astype(np.float32))
        out["dm"].append(((rs.rand(m, H) < keep) / keep).astype(np.float32))
    out["geps"] = rs.randn(V, L).astype(np.float32)
    out["dum"] = [((rs.rand(n, hd) < keep) / keep).astype(np.float32)
                  for _ in range(2)]
    out["noise"] = rs.randn(n, L).astype(np.float32) if anneal else None
    out["sp"] = None
    if adj is not None:
        sp = []
        for a in adj:
            pos, neg = _spatial_edges(a, int(rs.randint(0, 2 ** 31 - 1)))
            sp.append((
                np.concatenate([pos[:, 0], neg[:, 0]]),
                np.concatenate([pos[:, 1], neg[:, 1]]),
                np.concatenate([np.ones(pos.shape[0]), np.zeros(neg.shape[0])]
                               ).astype(np.float32)))
        out["sp"] = sp
    return out


class Trainer:
    """``STAMOTrainer``'s per-step half, for :func:`fit`.

    What the trainer owns, and what ``fit`` owns, with upstream's lines:

    * the trainer owns the parameters and both optimisers' state.
      ``STAMOTrainer.compile`` constructs two ``torch.optim.RMSprop`` objects
      (stamo.py 224-254) and ``train_step`` (495-516) runs one step of the
      discriminator on ``lam_align * dsc_loss`` (:506-509) and one step of
      everything else on ``vae_loss - lam_align * dsc_loss`` (:509-515).
      Here that is one :class:`Step`, with the parameters and the RMSprop
      second moments read back after it and seeded into the next one
      (``opt_state``);
    * the trainer owns the graph ``set_graph`` installs -- upstream's
      ``self.eidx``/``self.enorm``/``self.esgn`` (stamo.py 598-604), the
      *whole* guidance graph that ``g2v`` reads (:401) while the graph loss
      scores only the minibatch's edges (:405).  ``clear_graph`` drops it, as
      the ``finally`` does (:678-684);
    * the loop owns the batching, the epoch order, the ``anneal`` schedule,
      the learning-rate reductions and the early-stopping checkpoint/restore
      (``Trainer.fit`` base.py 117, plugins.py 145-160).  It calls
      ``trainer.lr`` and may lower it between steps; ``Step`` reads ``lr``
      when it dispatches the RMSprop kernel, so a lowered rate applies to the
      next step without rebuilding anything.

    ``snapshot``/``restore`` carry the parameters *and* the optimiser state:
    upstream's checkpoint saves ``{"net": ..., "trainer": ...}`` and
    ``STAMOTrainer.state_dict`` holds both optimisers' state dicts
    (stamo.py 733-743), and ``load_state_dict`` restores them (:740-743).

    Each ``train_step`` builds a fresh :class:`Step` -- its buffers are sized
    by the minibatch's neighbour expansion, which changes per fetch -- seeds
    it with this trainer's parameters and moments, writes that step's keyed
    draws, and reads the parameters and moments back.  Those two readbacks are
    host synchronisations: they are the price of carrying state across step
    objects, and the loss readout ``terms()`` the loop reports adds its own.

    ``idx`` is each modality's feature -> guidance-vertex map.  ``params``
    supplies initial weights (``Step``'s initialisers are used when it is
    ``None``).  ``draws`` replaces :func:`step_noise`; it is called as
    ``draws(step=, M=, n=, adj=, anneal=)`` and must return that function's
    dict.
    """

    def __init__(self, idx, *, seed=0, H=256, L=50, hd=256, dropout=0.2,
                 lam_data=1.0, lam_kl=1.0, lam_graph=0.02, lam_align=0.05,
                 lam_cos=0.02, lam_gate_rec=0.001, modality_weight=None,
                 lr=2e-3, rms_alpha=0.99, rms_eps=1e-8, params=None, draws=None,
                 dev=None):
        self.idx = [np.asarray(a, np.uint32) for a in idx]
        self.K = len(self.idx)
        self.seed = int(seed)
        self.H, self.L, self.hd = int(H), int(L), int(hd)
        self.dropout = float(dropout)
        self.lam_data, self.lam_kl = float(lam_data), float(lam_kl)
        self.lam_graph, self.lam_align = float(lam_graph), float(lam_align)
        self.lam_cos, self.lam_gate = float(lam_cos), float(lam_gate_rec)
        self.modality_weight = modality_weight
        self.lr = float(lr)
        self.rms_alpha, self.rms_eps = float(rms_alpha), float(rms_eps)
        self.resident = None       # {name: device buffer} of the last step
        self.resident_params = []  # the names in it that are parameters
        self._pshape = {}          # name -> element shape, for the reads
        self.params = (None if params is None else
                       {k: np.array(v) for k, v in params.items()})
        self.optimizer = None      # {name: sq}, read on demand (see `params`)
        self.dev = Device() if dev is None else dev
        attach(self.dev)
        self.draws = draws
        self.steps = 0
        self.V = None
        self.full = None
        self.full_seen = None

    def set_graph(self, eidx, enorm, esgn):
        """The whole guidance graph, as upstream's ``fit`` installs it."""
        eidx = np.asarray(eidx, np.int64)
        enorm = np.asarray(enorm)
        esgn = np.asarray(esgn)
        V = int(eidx.max()) + 1
        top = max(int(a.max()) for a in self.idx) + 1
        if top > V:
            raise ValueError(
                f"a modality's feature maps to vertex {top - 1}, but the "
                f"guidance graph has {V} vertices (its highest edge index is "
                f"{V - 1}); an isolated vertex has no encoder row")
        self.V = V
        self.full = (eidx[0], eidx[1], enorm, esgn, None)
        self.full_seen = (eidx.copy(), enorm.copy(), esgn.copy())

    def clear_graph(self):
        self.full = None

    def _draws(self, step, M, n, adj, anneal):
        return step_noise(self.seed, step, M=M, H=self.H, L=self.L,
                          hd=self.hd, V=self.V, n=n, dropout=self.dropout,
                          anneal=anneal, adj=adj)

    def train_step(self, batch, gbatch, epoch, anneal):
        if self.full is None:
            raise RuntimeError("set_graph() must be called before a step")
        items = list(batch)
        K = self.K
        pmsk = np.asarray(items[7 * K])
        B = int(pmsk.shape[0])
        x = [np.asarray(a)[:B] for a in items[0:K]]
        rep = [np.asarray(a) for a in items[K:2 * K]]
        adj = [np.asarray(a) for a in items[5 * K:6 * K]]
        M = [int(a.shape[0]) for a in rep]
        g = [np.asarray(a) for a in gbatch]
        d = (self.draws or self._draws)(step=self.steps, M=M, n=K * B,
                                        adj=adj, anneal=anneal)
        st = Step(x, rep, adj, pmsk, self.full,
                  loss_edges=(g[0][0], g[0][1], g[1], g[2]), idx=self.idx,
                  H=self.H, L=self.L, hd=self.hd,
                  seed=self.seed * 1000003 + self.steps, dropout=self.dropout,
                  lam_data=self.lam_data, lam_kl=self.lam_kl,
                  lam_graph=self.lam_graph, lam_align=self.lam_align,
                  lam_cos=self.lam_cos, lam_gate_rec=self.lam_gate,
                  modality_weight=self.modality_weight, lr=self.lr,
                  rms_alpha=self.rms_alpha, rms_eps=self.rms_eps,
                  anneal=anneal, noise=d["noise"], sp_edges=d["sp"],
                  init=None if self.resident else self.params,
                  opt_state=None if self.resident else self.optimizer,
                  resident=self.resident, resident_shapes=self._pshape,
                  dev=self.dev)
        # the step's resident draws are inputs: replace what the constructor
        # drew with this step's keyed ones
        writes = [("du_dm0", d["dum"][0]), ("du_dm1", d["dum"][1]),
                  ("gd_eps", d["geps"])]
        for k in range(K):
            writes += [(f"k{k}_eps", d["eps"][k]), (f"k{k}_dm", d["dm"][k])]
        for nm, arr in writes:
            st.dev.queue.write_buffer(st.named[nm], 0,
                                      np.ascontiguousarray(arr).tobytes())
        st.inp[:] = [{"eps": d["eps"][k], "dm": d["dm"][k]} for k in range(K)]
        st.du_mask = d["dum"]
        st.ginp = {"eps": d["geps"]}
        st.step()
        terms = st.terms()
        # The parameters and both RMSprop moments stay on the device: the next
        # step is built on the same buffers (`resident`) instead of reading
        # them back and uploading them again -- 96 ms of a 266 ms step at
        # tutorial width, 2026-11-29. `params`/`optimizer` read them when a
        # caller asks (snapshot, the readout step).
        self.resident = dict(st.p)
        self.resident.update({"sq_" + k: st.sq["sq_" + k] for k in st.p})
        self.resident_params = list(st.p)
        self._params = self._optimizer = None
        self._pshape = dict(st.shape)
        # Everything else the step allocated is finished with: two dense (M, F)
        # representations are the largest thing on the device, and leaving them
        # in the dispatch pool would pin a fresh set every step (Device.forget).
        keep = {id(b) for b in self.resident.values()}
        self.dev.forget([b for b in st.named.values() if id(b) not in keep])
        self.steps += 1
        return terms

    @property
    def params(self):
        """The parameters, read off the device the first time they are asked
        for after a step (the step itself no longer reads them)."""
        if self._params is None:
            self._params = {k: self.dev.read(k, self._pshape[k])
                            for k in self.resident_params}
        return self._params

    @params.setter
    def params(self, value):
        self._params = (None if value is None
                        else {k: np.array(v) for k, v in value.items()})
        self.resident = None      # host values: the next step uploads them

    @property
    def optimizer(self):
        """The RMSprop second moments, read off the device on first use."""
        if self._optimizer is None:
            self._optimizer = {
                k: self.dev.read("sq_" + k, self._pshape[k])
                for k in self.resident_params}
        return self._optimizer

    @optimizer.setter
    def optimizer(self, value):
        self._optimizer = (None if value is None
                           else {k: np.array(v) for k, v in value.items()})
        self.resident = None

    def snapshot(self):
        """The parameters and both optimisers' state, as the checkpoint has."""
        return {"params": {k: v.copy() for k, v in self.params.items()},
                "optimizer": {k: v.copy() for k, v in self.optimizer.items()}}

    def restore(self, snap):
        self.params = {k: v.copy() for k, v in snap["params"].items()}
        self.optimizer = {k: v.copy() for k, v in snap["optimizer"].items()}
