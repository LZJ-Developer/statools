"""stadiffuser's sampler and training step on the wgpu path.

Sampling
--------
Upstream is ``STADiffuser/stadiffuser/pipeline.py`` ``simulate`` (lines 556-586),
``diffusers.DDPMScheduler`` 0.17.1 and ``models.SpaUNet1DModel.forward``. What
``Simulate`` holds is exactly the loop ``simulate`` runs under ``no_grad`` and the
forward it runs inside it.

Training
--------
``train_denoiser`` (``pipeline.py:409-497``) is the objective this module's
``Train`` ports. One batch of it,
``pipeline.py:466-482``, is

    clean = batch.x.unsqueeze(1)
    noise = torch.randn_like(clean)
    timesteps = torch.randint(0, 1000, (clean.shape[0],))
    noisy = noise_scheduler.add_noise(clean, noise, timesteps)     # 472
    noise_pred = model(noisy, timesteps, batch.spatial).sample     # 474
    loss = F.mse_loss(noise_pred, noise)                           # 477
    loss.backward()                                                # 478
    clip_grad_norm_(model.parameters(), 5)                         # 481
    optimizer.step()                                               # 482

with ``optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-6)``
(``pipeline.py:458``) and a per-epoch ``CosineAnnealingLR`` (459-460);
``scheduling_ddpm.py`` ``add_noise`` is the q-sample. ``Train.train_step`` is
that one batch: the timesteps and the noise are drawn by the caller (torch's
global RNG is not reproducible across implementations) and handed in as arrays,
the q-sample, the U-Net forward, the loss, the backward and one AdamW step all
run on the device. ``Simulate`` is untouched and ``Train`` inherits its forward
so the two cannot drift.

The autoencoder half (``vae.SpaAE``, ``pipeline.train_autoencoder`` and
``get_recon``) is ``Autoencoder`` further down, on the same device and from the
same kind of weight dict.

Not here, and why: the data pipeline (``prepare_dataset``, ``NeighborLoader``'s
mini-batch sampler), the class-conditional branch (``num_class_embeds`` is None
in the product path) and the LR schedule, which is a per-epoch host decision
rather than part of a step. ``time_proj.weight`` is
``nn.Parameter(..., requires_grad=False)`` in diffusers 0.17.1's
``GaussianFourierProjection``, so it is frozen here too and gets no gradient.

The shape the product path builds
---------------------------------
``service/tools/runners/stadiffuser.py:264-267`` constructs
``SpaUNet1DModel(in_channels=17, out_channels=1)``, so ``DownBlock1DNoSkip``
*concatenates* a 16-channel timestep embedding onto the single latent channel
(``unet_1d_blocks.py`` ``DownBlock1DNoSkip.forward``). That is the U-Net's one
structural surprise: ``temb`` is a channel of the input and no later block reads
it again -- adding it, or using it as FiLM, is the standard UNet convention and
therefore the most likely silently wrong network.
``block_out_channels=(32, 32, 64)``, ``layers_per_block=1`` (which every
``*Block1D`` ignores: each is three resnets), ``out_block=None``, and
``sample_size=32`` hard-wires both the latent width and the spatial encoding's
width to 32. The seven blocks, in ``models.py:286-311``'s order, are

    down 0  DownBlock1DNoSkip  (17 -> 32)  at L=32   res x3
    down 1  DownBlock1D        (32 -> 32)  cubic /2  res x3
    down 2  AttnDownBlock1D    (32 -> 64)  cubic /2  (res, attn) x3
    mid     UNetMidBlock1D     (64 -> 64)  cubic /2, (res, attn) x6, cubic *2
    up 0    AttnUpBlock1D      (128 -> 32) cat skip, (res, attn) x3, cubic *2
    up 1    UpBlock1D          (64 -> 32)  cat skip, res x3, cubic *2
    up 2    UpBlock1DNoSkip    (64 -> 1)   cat skip, res x3 (last: no GN/GELU)

Not here
--------
The host data pipeline (``prepare_dataset``), the noise draw, and two branches
the 2-D product card does not take: ``spatial_encoding=
"sinusoidal3d"`` (the 3-D card splits the same 32-wide table into 10/10/12 for
x/y/z -- a different gather, not a new encoding) and the optional class
embedding (``num_class_embeds=None`` in the product path).

Layout
------
Every plane is (n, L, C) row-major, channels last -- the layout ``Device.conv``
produces and the next layer consumes, and the one ``gemm``'s (M, K) operand
wants for a linear layer over all spots at once. The 5-tap ``Conv1d``s are this
module's own kernel rather than ``Device.conv``: that one applies a single
``pad`` to both spatial axes, and a 1-D convolution laid out as (n, 1, L, C)
needs pad 0 on H and 2 on W, which it cannot express.

Attention is one workgroup per (spot, head): the score matrix is per-spot, so a
single GEMM over (n*L, C) would mix spots, and n dispatches per head per block
would be 960 dispatches a forward. The softmax therefore lives in the same
kernel as the scores, which is why ``sd_att1d`` is not a composition of core's
pieces.

Precision, and the one place this port beats torch
--------------------------------------------------
Everything is float32 and the diff test's bar is 32x the float32 floor measured
by recomputing its reference in float32, so the port's job is to lose no more
than float32 has to. One place where the obvious float32 arithmetic loses far
more is the Fourier time embedding: ``GaussianFourierProjection`` takes
``x_proj = t * weight * 2 * pi`` on the *raw* timestep (``log=False``), so at
t=999 the argument is ~3000 radians, and rounding that argument to float32 costs
~1e-4 in the cosine -- 2000x the network's own noise, on a channel of the input.
Measured here and printed by ``check_stadiffuser``: float32 ``cos`` of a 2993.14
radian argument, on this adapter, is 1.05e-4 from the correctly rounded value.

So the range reduction happens on the host in float64 -- one scalar ``t`` per
sampler step, 8 angles reduced to [-pi, pi] -- and the kernel evaluates cos/sin
of a small argument (~1e-7). The function evaluated is the same one; the ideal
value is what a float64 reference computes, and the port only declines to throw
four digits away. The check prints the torch-style float32 argument's own
deviation beside it as a fact about the two implementations, not as a bar this
port is held to.

The DDPM coefficients (``alphas_cumprod`` and the step's four constants) are
likewise computed on the host in float64 and handed over as float32 uniforms.
Nothing about the schedule is per-element, so it is one scalar per step either
way; torch computes it in float32, which puts its own coefficients ~1e-7 from
the ideal. The float32 *parameters* matter for the same reason and one more
order of magnitude: a weight rounded to float32 is 1e-8 from its float64 value,
and the Fourier argument multiplies that by t*2*pi -- so the check draws the
weights once as float32 (a checkpoint's values) and reads the same bytes in
float64 on the reference side.

GELU
----
``nn.GELU()`` is the exact erf form, not the tanh approximation (which differs
by ~1e-3 near |x|~2 and would pass a loose bar). WGSL has no ``erf``, so
``erf1`` below is Numerical Recipes' ``erfc`` rational fit
(``|rel err| < 1.2e-7``); measured in float32 it is 3.4e-7 absolute over [0, 8],
comparable to float32 rounding itself, which is the most any float32 evaluation
of erf can claim.
"""
import math

import numpy as np

from statools.kernels.core import Graph, U, fbits

LAT = 32          # SpaUNet1DModel.sample_size; also the spatial-encoding width.
CUBIC = (-0.01171875, -0.03515625, 0.11328125, 0.43359375,
         0.43359375, 0.11328125, -0.03515625, -0.01171875)


# --------------------------------------------------------------- shaders
HDR1 = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }
"""

# One 5-tap Conv1d with its bias, (n, L, Cin) -> (n, L, Cout).
# p = total, L, Cin, Cout, grid stride. W is torch's own (Cout, Cin, 5).
CONV1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let row = i / p.d;                  // b*L + l
    let co = i % p.d;
    let l = row % p.b;
    let base = (row - l) * p.c;         // b*L*Cin
    var acc: f32 = B[co];
    for (var ci: u32 = 0u; ci < p.c; ci = ci + 1u) {
      let wb = (co * p.c + ci) * 5u;
      let xb = base + ci;
      for (var j: u32 = 0u; j < 5u; j = j + 1u) {
        let q = i32(l + j) - 2;
        if (q >= 0 && q < i32(p.b)) {
          acc = acc + X[xb + u32(q) * p.c] * W[wb + j];
        }
      }
    }
    O[i] = acc;
    i = i + p.e;
  }
}
"""

# GELU: erf via the Numerical Recipes erfc fit (|rel err| < 1.2e-7).
GELU = HDR1 + r"""
fn erf1(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.5 * ax);
  var s: f32 = 0.17087277;
  s = -0.82215223 + t * s;
  s = 1.48851587 + t * s;
  s = -1.13520398 + t * s;
  s = 0.27886807 + t * s;
  s = -0.18628806 + t * s;
  s = 0.09678418 + t * s;
  s = 0.37409196 + t * s;
  s = 1.00002368 + t * s;
  s = -1.26551223 + t * s;
  let ec = t * exp(-ax * ax + s);
  return select(-1.0, 1.0, x >= 0.0) * (1.0 - ec);
}
@group(0) @binding(0) var<uniform> p: P;     // a = total, c = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    O[i] = 0.5 * x * (1.0 + erf1(x * 0.7071067811865476));
    i = i + p.c;
  }
}
"""

# GroupNorm(1, C) on a channels-last plane: one workgroup per spot, mean and
# biased variance over all L*C elements, then per-channel gamma/beta. Two passes
# rather than E[x^2]-mu^2 (core's Welford note is the same reason); eps 1e-5 is
# nn.GroupNorm's default; affine=True, so gamma/beta are real parameters.
GN1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;     // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read> Bt: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let n = p.b * p.c;
  let base = wg.x * n;
  var acc: f32 = 0.0;
  var i: u32 = li.x;
  loop {
    if (i >= n) { break; }
    acc = acc + X[base + i];
    i = i + 64u;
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
  let mean = t[0] / f32(n);
  var sq: f32 = 0.0;
  i = li.x;
  loop {
    if (i >= n) { break; }
    let d = X[base + i] - mean;
    sq = sq + d * d;
    i = i + 64u;
  }
  t[li.x] = sq;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let inv = 1.0 / sqrt(t[0] / f32(n) + 1e-5);
  i = li.x;
  loop {
    if (i >= n) { break; }
    let c = i % p.c;
    O[base + i] = (X[base + i] - mean) * inv * G[c] + Bt[c];
    i = i + 64u;
  }
}
"""

# Channel concatenation of two planes: (n, L, Ca) || (n, L, Cb).
CAT2 = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = unused, c = Ca, d = Cb, e = stride
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let co = p.c + p.d;
    let row = i / co;
    let oc = i % co;
    if (oc < p.c) {
      O[i] = A[row * p.c + oc];
    } else {
      O[i] = B[row * p.d + (oc - p.c)];
    }
    i = i + p.e;
  }
}
"""

# SpatialEncoding: channels 0:16 of the (1000, L) table at the x code, 16:32 at
# the y code (modules.py:11-42). p = total, L, stride.
SPAT = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> IDX: array<u32>;   // (n, 2)
@group(0) @binding(2) var<storage, read> PE: array<f32>;    // (1000, L)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let b = i / p.b;
    let c = i % p.b;
    let which = select(1u, 0u, c < 16u);
    O[i] = PE[IDX[b * 2u + which] * p.b + c];
    i = i + p.c;
  }
}
"""

# ``modules.SpatialEncoding3D(concat=False)``: the three axes share the
# output width 10/10/12 (channels//3, channels//3, the rest), and each axis
# reads the table's *first* columns -- ``self.pos_enc[:, idx, :dim]`` -- so the
# source column is the output channel minus that axis's offset. At LAT=32 that
# split is 10/10/12; the host refuses 3-D coordinates at another width.
SPAT3 = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> IDX: array<u32>;   // (n, 3)
@group(0) @binding(2) var<storage, read> PE: array<f32>;    // (1000, L)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let b = i / p.b;
    let c = i % p.b;
    var src: u32;
    var col: u32;
    if (c < 10u) {
      src = IDX[b * 3u];
      col = c;
    } else if (c < 20u) {
      src = IDX[b * 3u + 1u];
      col = c - 10u;
    } else {
      src = IDX[b * 3u + 2u];
      col = c - 20u;
    }
    O[i] = PE[src * p.b + col];
    i = i + p.c;
  }
}
"""

# GaussianFourierProjection's cos/sin of the 8 already-reduced angles;
# flip_sin_to_cos=True, so the cosine half comes first.
FOUR = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = 16
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  if (g.x < 8u) { O[g.x] = cos(A[g.x]); } else { O[g.x] = sin(A[g.x - 8u]); }
}
"""

# emb[b, i, l] = spatial[b, l] + fourier[i]  (the (B,1,L)+(B,16,L) broadcast of
# models.py:274-277), written as an (n, L, 16) plane so it can be concatenated.
EMB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = unused, c = stride
@group(0) @binding(1) var<storage, read> S: array<f32>;    // (n, L)
@group(0) @binding(2) var<storage, read> F: array<f32>;    // (16,)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = S[i / 16u] + F[i % 16u];
    i = i + p.c;
  }
}
"""

# Downsample1d(kernel="cubic"): reflect pad 3 then a depthwise stride-2 conv1d
# with the 8-tap cubic kernel. Zero padding here changes boundary values only,
# which a whole-tensor bar hides, hence the explicit reflect.
DOWN1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = L, c = C, d = stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;    // (8,)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let lo = p.b / 2u;
    let row = i / (lo * p.c);
    let rem = i % (lo * p.c);
    let o = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
      var q = i32(o * 2u + j) - 3;
      if (q < 0) { q = -q; }
      if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
      acc = acc + K[j] * X[(row * p.b + u32(q)) * p.c + c];
    }
    O[i] = acc;
    i = i + p.d;
  }
}
"""

# Upsample1d(kernel="cubic"): reflect pad 2 then a depthwise conv_transpose1d,
# stride 2, padding 7, kernel = 2 * cubic. o = i*2 - 7 + j, so each output
# position lands on four taps and the read index is always inside the padded
# input (0 <= i <= L+3), which is why this needs no bounds branch.
UP1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = L, c = C, d = stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;    // (8,) already *2
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let lout = p.b * 2u;
    let row = i / (lout * p.c);
    let rem = i % (lout * p.c);
    let o = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
      let num = i32(o) + 7 - i32(j);
      if (num % 2 == 0) {
        var q = num / 2 - 2;
        if (q < 0) { q = -q; }
        if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
        acc = acc + K[j] * X[(row * p.b + u32(q)) * p.c + c];
      }
    }
    O[i] = acc;
    i = i + p.d;
  }
}
"""

# SelfAttention1d: GroupNorm, q/k/v, softmax over the key axis, proj, pre-norm
# residual. One workgroup per (spot, head). torch scales q and k each by
# 1/sqrt(sqrt(D)), so a score carries 1/sqrt(D): applied once, here.
# p = L, C, D, heads, ff(scale).
ATT1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> s: array<f32, 64>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let q = wg.x % p.a;
  let hb = wg.x / p.a;                  // b*heads + h
  let b = hb / p.d;
  let h = hb % p.d;
  let co = h * p.c;
  if (li.x < p.a) {
    var acc: f32 = 0.0;
    for (var d: u32 = 0u; d < p.c; d = d + 1u) {
      acc = acc + Q[(b * p.a + q) * p.b + co + d] * K[(b * p.a + li.x) * p.b + co + d];
    }
    s[li.x] = acc * ff(p.e) * ff(p.e);
  }
  t[li.x] = select(-1e30, s[li.x], li.x < p.a);
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = max(t[li.x], t[li.x + step]); }
    workgroupBarrier();
    step = step / 2u;
  }
  let mx = t[0];
  if (li.x < p.a) { s[li.x] = exp(s[li.x] - mx); }
  t[li.x] = select(0.0, s[li.x], li.x < p.a);
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let den = t[0];
  if (li.x < p.a) { s[li.x] = s[li.x] / den; }
  workgroupBarrier();
  for (var d: u32 = li.x; d < p.c; d = d + 64u) {
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < p.a; k = k + 1u) {
      acc = acc + s[k] * V[(b * p.a + k) * p.b + co + d];
    }
    O[(b * p.a + q) * p.b + co + d] = acc;
  }
}
"""

# One DDPMScheduler.step (clip_sample=True, variance_type="fixed_small",
# prediction_type="epsilon", thresholding=False). The three outputs are the
# predicted x_0 before and after the [-1,1] clip, and x_{t-1}: a port that drops
# the clip diverges from step 1 and would look like nothing in review.
# p = total, stride, has-noise, sqrt(1-a_t), 1/sqrt(a_t), c0, c1, sqrt(var).
DDPM = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> E: array<f32>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read_write> PX0: array<f32>;
@group(0) @binding(5) var<storage, read_write> PXC: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    let px0 = (x - ff(p.d) * E[i]) * ff(p.e);
    let c = clamp(px0, -1.0, 1.0);
    var v = ff(p.f) * c + ff(p.g) * x;
    if (p.c == 1u) { v = v + ff(p.h) * Z[i]; }
    PX0[i] = px0;
    PXC[i] = c;
    OUT[i] = v;
    i = i + p.b;
  }
}
"""

# O = O + S, elementwise (the residual add of every block).
ADD = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;    // a = total, b = stride
@group(0) @binding(1) var<storage, read_write> O: array<f32>;
@group(0) @binding(2) var<storage, read> S: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    O[i] = O[i] + S[i];
    i = i + p.b;
  }
}
"""

# ------------------------------------------------------------ training
# O = O + S elementwise is core's vadd; these are the pieces a training step
# needs that neither the sampler nor core has.

# x_t = sqrt(abar[t_b]) x_0 + sqrt(1-abar[t_b]) eps, per *row* t -- the trainer
# draws one timestep per spot (pipeline.py:471), unlike the sampler's one t.
QSAMPLE = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L
@group(0) @binding(1) var<storage, read> X0: array<f32>;
@group(0) @binding(2) var<storage, read> E: array<f32>;
@group(0) @binding(3) var<storage, read> CA: array<f32>;
@group(0) @binding(4) var<storage, read> CB: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  O[g.x] = CA[g.x / p.b] * X0[g.x] + CB[g.x / p.b] * E[g.x];
}
"""

# GaussianFourierProjection for a per-row timestep: (n,8) reduced angles ->
# (n,16) [cos | sin], the same cos/sin the sampler's FOUR kernel evaluates.
FOURROWS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n*8
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  let b = g.x / 8u;
  let k = g.x % 8u;
  O[b * 16u + k] = cos(A[g.x]);
  O[b * 16u + 8u + k] = sin(A[g.x]);
}
"""

# emb[b,l,:] = spatial[b,l] + fourier[b,:] -- the sampler's EMB with a per-row
# fourier row instead of one shared 16-vector.
EMBROWS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = grid stride
@group(0) @binding(1) var<storage, read> S: array<f32>;    // (n, L)
@group(0) @binding(2) var<storage, read> F: array<f32>;    // (n, 16)
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let b = x / (p.b * 16u);
    let l = (x / 16u) % p.b;
    O[x] = S[b * p.b + l] + F[b * 16u + (x % 16u)];
    x = x + p.c;
  }
}
"""

# dW of the 5-tap Conv1d: dW[co,ci,j] = sum_{b,l} dY[b,l,co] X[b,l+j-2,ci].
# One thread per weight; the sum over spots and positions is inside it.
CONVDW = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = Cin, d = Cout
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.d * p.c * 5u) { return; }
  let j = g.x % 5u;
  let ci = (g.x / 5u) % p.c;
  let co = g.x / (5u * p.c);
  var acc: f32 = 0.0;
  for (var b: u32 = 0u; b < p.a; b = b + 1u) {
    for (var l: u32 = 0u; l < p.b; l = l + 1u) {
      let m = i32(l) + i32(j) - 2;
      if (m >= 0 && m < i32(p.b)) {
        acc = acc + DY[(b * p.b + l) * p.d + co] * X[(b * p.b + u32(m)) * p.c + ci];
      }
    }
  }
  O[g.x] = acc;
}
"""

# dB[co] = sum over every row of dY.
CONVDB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = Cout, b = rows
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a) { return; }
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < p.b; r = r + 1u) {
    acc = acc + DY[r * p.a + g.x];
  }
  O[g.x] = acc;
}
"""

# dX[b,l,ci] = sum_{co,j} dY[b,l-j+2,co] W[co,ci,j]: the same 5 taps run
# backwards, with the position index shifted the other way.
CONVDX = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = Cin, d = Cout, e = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  // a-d are shape, so the stride rides in e. At tutorial scale `total` is
  // 109,792 groups' worth -- twice what one dispatch may hold.
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let ci = rem % p.c;
    var acc: f32 = 0.0;
    for (var co: u32 = 0u; co < p.d; co = co + 1u) {
      for (var j: u32 = 0u; j < 5u; j = j + 1u) {
        let m = i32(l) - i32(j) + 2;
        if (m >= 0 && m < i32(p.b)) {
          acc = acc + DY[(row * p.b + u32(m)) * p.d + co] * W[(co * p.c + ci) * 5u + j];
        }
      }
    }
    O[x] = acc;
    x = x + p.e;
  }
}
"""

# GroupNorm(1, C) backward: one workgroup per spot. Three reductions over the
# spot's L*C elements (mean, variance, and the two sums the Jacobian needs) and
# the mean/inv_std left in STAT for the dgamma/dbeta kernel.
GNBDX = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read_write> S: array<f32>;      // (n, 2)
@group(0) @binding(5) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let m = p.b * p.c;
  let base = wg.x * m;
  var acc: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) { acc = acc + X[base + i]; }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let mean = t[0] / f32(m);
  var sq: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let d = X[base + i] - mean;
    sq = sq + d * d;
  }
  t[li.x] = sq;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let inv = 1.0 / sqrt(t[0] / f32(m) + 1e-5);
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let xh = (X[base + i] - mean) * inv;
    let d = DY[base + i] * G[i % p.c];
    s1 = s1 + d;
    s2 = s2 + d * xh;
  }
  t[li.x] = s1;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let S1 = t[0];
  workgroupBarrier();
  t[li.x] = s2;
  workgroupBarrier();
  step = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  let S2 = t[0];
  if (li.x == 0u) {
    S[2u * wg.x] = mean;
    S[2u * wg.x + 1u] = inv;
  }
  for (var i: u32 = li.x; i < m; i = i + 64u) {
    let c = i % p.c;
    let xh = (X[base + i] - mean) * inv;
    O[base + i] = inv * (G[c] * DY[base + i] - (S1 + xh * S2) / f32(m));
  }
}
"""

# Per-spot partials of dgamma/dbeta, one thread per (spot, channel); the sum
# over n is core's colsum. Splitting the two axes this way keeps every write
# private and needs no cross-thread reduction.
GNBP = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = n, b = L, c = C
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;    // (n, 2)
@group(0) @binding(4) var<storage, read_write> P1: array<f32>;
@group(0) @binding(5) var<storage, read_write> P2: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.a * p.c) { return; }
  let b = g.x / p.c;
  let ch = g.x % p.c;
  let mean = S[2u * b];
  let inv = S[2u * b + 1u];
  var a1: f32 = 0.0;
  var a2: f32 = 0.0;
  for (var l: u32 = 0u; l < p.b; l = l + 1u) {
    let e = (b * p.b + l) * p.c + ch;
    a1 = a1 + DY[e] * (X[e] - mean) * inv;
    a2 = a2 + DY[e];
  }
  P1[g.x] = a1;
  P2[g.x] = a2;
}
"""

# GELU backward: 0.5(1+erf(x/sqrt2)) + x exp(-x^2/2)/sqrt(2 pi), the exact erf
# form the forward evaluates, through the same erf1 fit.
GELUB = HDR1 + r"""
fn erf1(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.5 * ax);
  var s: f32 = 0.17087277;
  s = -0.82215223 + t * s;
  s = 1.48851587 + t * s;
  s = -1.13520398 + t * s;
  s = 0.27886807 + t * s;
  s = -0.18628806 + t * s;
  s = 0.09678418 + t * s;
  s = 0.37409196 + t * s;
  s = 1.00002368 + t * s;
  s = -1.26551223 + t * s;
  let ec = t * exp(-ax * ax + s);
  return select(-1.0, 1.0, x >= 0.0) * (1.0 - ec);
}
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;     // pre-activation
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let x = X[i];
    let cdf = 0.5 * (1.0 + erf1(x * 0.7071067811865476));
    O[i] = DY[i] * (cdf + x * exp(-0.5 * x * x) * 0.3989422804014327);
    i = i + p.b;
  }
}
"""

# SelfAttention1d backward for one (spot, head): scores from the saved q/k,
# softmax, dp = dy v^T, ds = p (dp - sum_k dp p), then dq = s^2 ds k,
# dk = s^2 ds^T q, dv = p^T dy. Workgroup of 64; L*L <= 1024 assumed, which
# the constructor asserts.
ATTNB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = L, b = C, c = D, d = heads, e = ff(scale^2)
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> DY: array<f32>;
@group(0) @binding(5) var<storage, read_write> DQ: array<f32>;
@group(0) @binding(6) var<storage, read_write> DK: array<f32>;
@group(0) @binding(7) var<storage, read_write> DV: array<f32>;
var<workgroup> pp: array<f32, 1024>;
var<workgroup> ds: array<f32, 1024>;
var<workgroup> sm: array<f32, 32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  let L = p.a;
  let b = wg.x / p.d;
  let hh = wg.x % p.d;
  let co = hh * p.c;
  let sc = ff(p.e);
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    let i = idx / L;
    let kk = idx % L;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.c; t = t + 1u) {
      acc = acc + Q[(b * L + i) * p.b + co + t] * K[(b * L + kk) * p.b + co + t];
    }
    pp[idx] = acc * sc;
  }
  workgroupBarrier();
  if (li.x < L) {
    var mx: f32 = -1e30;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      mx = max(mx, pp[li.x * L + kk]);
    }
    var s: f32 = 0.0;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      let e = exp(pp[li.x * L + kk] - mx);
      pp[li.x * L + kk] = e;
      s = s + e;
    }
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      pp[li.x * L + kk] = pp[li.x * L + kk] / s;
    }
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    let i = idx / L;
    let kk = idx % L;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.c; t = t + 1u) {
      acc = acc + DY[(b * L + i) * p.b + co + t] * V[(b * L + kk) * p.b + co + t];
    }
    ds[idx] = acc;
  }
  workgroupBarrier();
  if (li.x < L) {
    var s: f32 = 0.0;
    for (var kk: u32 = 0u; kk < L; kk = kk + 1u) {
      s = s + ds[li.x * L + kk] * pp[li.x * L + kk];
    }
    sm[li.x] = s;
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * L; idx = idx + 64u) {
    ds[idx] = pp[idx] * (ds[idx] - sm[idx / L]);
  }
  workgroupBarrier();
  for (var idx: u32 = li.x; idx < L * p.c; idx = idx + 64u) {
    let i = idx / p.c;
    let t = idx % p.c;
    var gq: f32 = 0.0;
    var gk: f32 = 0.0;
    var gv: f32 = 0.0;
    for (var j: u32 = 0u; j < L; j = j + 1u) {
      gq = gq + ds[i * L + j] * K[(b * L + j) * p.b + co + t];
      gk = gk + ds[j * L + i] * Q[(b * L + j) * p.b + co + t];
      gv = gv + pp[j * L + i] * DY[(b * L + j) * p.b + co + t];
    }
    DQ[(b * L + i) * p.b + co + t] = gq * sc;
    DK[(b * L + i) * p.b + co + t] = gk * sc;
    DV[(b * L + i) * p.b + co + t] = gv;
  }
}
"""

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

SHADERS = {
    "sd_conv1d": CONV1D, "sd_gelu": GELU, "sd_gn1d": GN1D, "sd_cat2": CAT2,
    "sd_spat": SPAT, "sd_spat3": SPAT3, "sd_four": FOUR, "sd_emb": EMB,
    "sd_down1d": DOWN1D,
    "sd_up1d": UP1D, "sd_att1d": ATT1D, "sd_ddpm": DDPM, "sd_add": ADD,
    "sd_qsamp": QSAMPLE, "sd_fourrows": FOURROWS, "sd_embrows": EMBROWS,
    "sd_convdw": CONVDW, "sd_convdb": CONVDB, "sd_convdX": CONVDX,
    "sd_gnbdx": GNBDX, "sd_gnbp": GNBP, "sd_gelub": GELUB, "sd_attnb": ATTNB,
    "sd_downb": DOWNB, "sd_upb": UPB, "sd_slice": SLICE1D,
    "sd_tr": TRANS, "sd_sq1": SQ1, "sd_final": FINALN, "sd_adamw": ADAMW,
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


# -------------------------------------------------------------- parameters
def init_weights(rng, dtype=np.float32):
    """Every parameter, in torch's ``state_dict`` layout and names.

    Drawn from ``rng`` because no checkpoint ships with the repo. The names are
    ``SpaUNet1DModel.state_dict()``'s, so a real ``.pth`` loads with two
    differences, both measured by ``tools/torch_diff_stadiffuser.py``: the
    spatial table is ``spa_encoder.pos_enc`` of shape (1, 1000, 32) upstream and
    ``pos_enc`` of (1000, 32) here, and upstream also registers six cubic
    resampling kernels as buffers (``*.down.kernel`` / ``*.up.kernel``) that
    this module hard-codes as ``CUBIC`` and ``2*CUBIC`` -- checked equal.
    Everything else maps 1:1 by name and shape. Scales are 1/sqrt(fan_in) so a
    60-layer stack stays in a sane range. GroupNorm's affine weights are drawn
    off 1/0 rather than initialised to it, so a port that forgets gamma/beta
    fails the diff test.
    """
    W = {}

    def u(shape, scale):
        return (rng.uniform(-1, 1, shape) * scale).astype(dtype)

    def res(prefix, cin, cmid, cout, last=False):
        W[prefix + ".conv_1.weight"] = u((cmid, cin, 5), 1 / math.sqrt(cin * 5))
        W[prefix + ".conv_1.bias"] = u((cmid,), 0.1 / math.sqrt(cin * 5))
        W[prefix + ".group_norm_1.weight"] = u((cmid,), 0.2) + 1
        W[prefix + ".group_norm_1.bias"] = u((cmid,), 0.2)
        W[prefix + ".conv_2.weight"] = u((cout, cmid, 5), 1 / math.sqrt(cmid * 5))
        W[prefix + ".conv_2.bias"] = u((cout,), 0.1 / math.sqrt(cmid * 5))
        if cin != cout:
            W[prefix + ".conv_skip.weight"] = u((cout, cin, 1), 1 / math.sqrt(cin))
        if not last:
            W[prefix + ".group_norm_2.weight"] = u((cout,), 0.2) + 1
            W[prefix + ".group_norm_2.bias"] = u((cout,), 0.2)

    def at(prefix, c):
        W[prefix + ".group_norm.weight"] = u((c,), 0.2) + 1
        W[prefix + ".group_norm.bias"] = u((c,), 0.2)
        for nm in ("query", "key", "value", "proj_attn"):
            W[prefix + f".{nm}.weight"] = u((c, c), 1 / math.sqrt(c))
            W[prefix + f".{nm}.bias"] = u((c,), 0.1 / math.sqrt(c))

    W["time_proj.weight"] = rng.uniform(-1, 1, 8).astype(dtype)
    pe = np.zeros((1000, LAT))
    X = np.arange(1000, dtype=np.float64).reshape(-1, 1) / np.power(
        10000.0, np.arange(0, LAT, 2, dtype=np.float64) / LAT)
    pe[:, 0::2] = np.sin(X)
    pe[:, 1::2] = np.cos(X)
    W["pos_enc"] = pe.astype(dtype)
    for i, (cin, cmid, cout) in enumerate([(17, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"down_blocks.0.resnets.{i}", cin, cmid, cout)
    for i in range(3):
        res(f"down_blocks.1.resnets.{i}", 32, 32, 32)
    for i, (cin, cmid, cout) in enumerate([(32, 64, 64), (64, 64, 64), (64, 64, 64)]):
        res(f"down_blocks.2.resnets.{i}", cin, cmid, cout)
        at(f"down_blocks.2.attentions.{i}", cout)
    for i in range(6):
        res(f"mid_block.resnets.{i}", 64, 64, 64)
        at(f"mid_block.attentions.{i}", 64)
    for i, (cin, cmid, cout) in enumerate([(128, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"up_blocks.0.resnets.{i}", cin, cmid, cout)
        at(f"up_blocks.0.attentions.{i}", 32)
    for i, (cin, cmid, cout) in enumerate([(64, 32, 32), (32, 32, 32), (32, 32, 32)]):
        res(f"up_blocks.1.resnets.{i}", cin, cmid, cout)
    for i, (cin, cmid, cout) in enumerate([(64, 32, 32), (32, 32, 32), (32, 32, 1)]):
        res(f"up_blocks.2.resnets.{i}", cin, cmid, cout, last=(i == 2))
    return W


# ---------------------------------------------------------------- schedule
def schedule(n_train=1000, beta_start=1e-4, beta_end=2e-2):
    """``alphas_cumprod`` of DDPMScheduler(beta_schedule="linear"), float64.

    ``scheduling_ddpm.py:141-145`` builds betas with torch.linspace *in
    float32* and cumprods them; the float64 value here is the ideal those
    approximate, and the check holds this side to the ideal. Measured against
    the real scheduler (diffusers 0.17.1, torch 2.8), that choice is **not**
    a 1e-7 scalar: the table differs by 2.5e-7 relative, and ``step``'s
    ``current_beta_t = 1 - a/ap`` cancels two nearly equal numbers, so at
    small nonzero t the coefficients move by far more than the table --
    c0 is 2.3e-4 relative off at t=5 (1.1e-4 at t=1), and prev_sample 2.7e-5
    at t=1. That is torch's float32 rounding amplified, not an error in this
    side: reproducing a recorded run bit for bit would need torch's per-scalar
    float32 arithmetic, which no checked row claims. Rows at t = 1, 5, 10 are
    in check_stadiffuser.py so the small-t branch is measured rather than
    assumed.
    """
    betas = np.linspace(beta_start, beta_end, n_train)
    return np.cumprod(1.0 - betas)


def set_timesteps(n, n_train=1000):
    """``DDPMScheduler.set_timesteps(n)``: step_ratio = 1000//n, descending.

    Note this starts at ``1000 - step_ratio`` (n=4 -> [750, 500, 250, 0]), not
    at 999: a shortened run is a different trajectory, not the first n steps of
    the 1000-step one.
    """
    ratio = n_train // n
    return [ratio * i for i in range(n - 1, -1, -1)]


def prev_timestep(t, n=None, n_train=1000):
    """``DDPMScheduler.previous_timestep``: t - 1000//num_inference_steps."""
    return t - n_train // (n or n_train)


def step_coeffs(ac, t, prev):
    """The four constants one ``DDPMScheduler.step`` uses, in float64."""
    a = float(ac[t])
    ap = float(ac[prev]) if prev >= 0 else 1.0
    bp = 1.0 - a
    bpp = 1.0 - ap
    ca = a / ap
    cb = 1.0 - ca
    var = max((1.0 - ap) / (1.0 - a) * cb, 1e-20)
    return {
        "s1": math.sqrt(bp),
        "inv": 1.0 / math.sqrt(a),
        "c0": math.sqrt(ap) * cb / bp,
        "c1": math.sqrt(ca) * bpp / bp,
        "s2": math.sqrt(var) if t > 0 else 0.0,
        "noise": t > 0,
    }


# ---------------------------------------------------------------- the model
class Simulate:
    """``pipeline.simulate``: one latent plane per spot, sampled once.

    ``step`` is one ``DDPMScheduler.step``; ``run`` is the loop over the
    scheduler's timesteps, calling the denoiser once per step exactly as
    ``simulate`` does -- one command encoder and one compute pass per step, so
    the latent never leaves the device between steps. ``z`` is the step's noise,
    handed in rather than drawn here: torch's global RNG is not reproducible
    across implementations, so an injected draw is the only reproducibility a
    diff test can state.
    """

    def __init__(self, dev, n, w, coords, shared=None):
        attach(dev)
        self.dev = dev
        self.n = int(n)
        self.L = LAT
        self.ac = schedule()
        self.time_w = np.asarray(w["time_proj.weight"], np.float64)
        self.shared = shared
        if shared is None:
            self.b = {"w:" + k: dev.up(np.ascontiguousarray(v, np.float32))
                      for k, v in w.items()}
        else:
            # The weights do not depend on the spot count or on which batch is
            # in flight; a mini-batch loop carries them from one model to the
            # next instead of uploading them every step (ADR 0010's resident
            # parameters, the same fix the autoencoder path takes).
            self.b = {"w:" + k: shared["w"][k] for k in w}
        # gemm operands: Linear weights (Cout, Cin) and the 1x1 conv_skip
        # (Cout, Cin, 1) both become the (K, N) = (Cin, Cout) operand.
        for k, v in w.items():
            if not k.endswith(".weight"):
                continue
            if v.ndim not in (2, 3) or (v.ndim == 3 and v.shape[2] != 1):
                continue
            if shared is not None:
                self.b["t:" + k] = shared["t"][k]
                continue
            if v.ndim == 2:
                self.b["t:" + k] = dev.up(np.ascontiguousarray(v.T, np.float32))
            elif v.ndim == 3 and v.shape[2] == 1:
                self.b["t:" + k] = dev.up(
                    np.ascontiguousarray(v[:, :, 0].T, np.float32))
        self.b["kern"] = dev.up(np.array(CUBIC, np.float32))
        self.b["kern2"] = dev.up(np.array(2 * np.array(CUBIC), np.float32))
        coords = np.asarray(coords, np.int64)
        if coords.ndim != 2 or coords.shape[1] not in (2, 3):
            raise ValueError(f"coords must be (n, 2) or (n, 3), got {coords.shape}")
        if coords.shape[0] != self.n:
            raise ValueError(
                f"coords has {coords.shape[0]} rows for {self.n} spots")
        if coords.shape[1] == 3 and LAT != 32:
            # SPAT3 hard-codes the 10/10/12 split of ``SpatialEncoding3D`` at
            # channels=32 (upstream's fixed width); another width has another
            # split, and silently reusing this one would misplace the axes.
            raise ValueError(
                "3-D coordinates need LAT=32 (the upstream 10/10/12 split)")
        self.b["idx"] = dev.up(np.ascontiguousarray(coords).astype(np.uint32))
        self.b["spat"] = dev.buf(self.n * LAT)
        self.b["emb"] = dev.buf(self.n * LAT * 16)
        self.b["fb"] = dev.buf(16)
        self.b["arg"] = dev.buf(8)
        self.b["x"] = dev.buf(self.n * LAT)
        self.b["z"] = dev.buf(self.n * LAT)
        self.b["eps"] = dev.buf(self.n * LAT)
        self.b["px0"] = dev.buf(self.n * LAT)
        self.b["px0c"] = dev.buf(self.n * LAT)
        self.b["prev"] = dev.buf(self.n * LAT)
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        tot = self.n * LAT
        g, s = dev.grid(tot)
        dev.dispatch(cp, "sd_spat3" if coords.shape[1] == 3 else "sd_spat",
                     ["idx", "w:pos_enc", "spat"],
                     U(tot, LAT, s), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    # -- buffers ---------------------------------------------------------
    def _buf(self, tag, l, c):
        key = f"f{tag}"
        if key not in self.b:
            self.b[key] = self.dev.buf(self.n * l * c)
        return key

    def read(self, name, shape):
        return self.dev.read(name, shape, scope=self.b)

    def set_x(self, x):
        self.dev.queue.write_buffer(
            self.b["x"], 0, np.ascontiguousarray(x, np.float32).tobytes())

    def set_emb(self, emb):
        self.dev.queue.write_buffer(
            self.b["emb"], 0, np.ascontiguousarray(emb, np.float32).tobytes())

    # -- the pieces ------------------------------------------------------
    def _conv(self, cp, x, wpre, out, l, ci, co):
        tot = self.n * l * co
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_conv1d",
                          [x, f"w:{wpre}.weight", f"w:{wpre}.bias", out],
                          U(tot, l, ci, co, s), g, scope=self.b)

    def _gn(self, cp, x, wpre, out, l, c):
        self.dev.dispatch(cp, "sd_gn1d",
                          [x, f"w:{wpre}.weight", f"w:{wpre}.bias", out],
                          U(self.n, l, c), self.n, scope=self.b)

    def _gelu(self, cp, x, out, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_gelu", [x, out], U(tot, 0, s), g, scope=self.b)

    def _add(self, cp, dst, src, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_add", [dst, src], U(tot, s), g, scope=self.b)

    def _gemm_bias(self, cp, x, wpre, out, m, c):
        self.dev.gemm(cp, x, f"t:{wpre}.weight", out, m, c, c,
                      A=(c, 1), B=(c, 1), scope=self.b)
        g, s = self.dev.grid(m * c)
        self.dev.dispatch(cp, "bias", [f"w:{wpre}.bias", out],
                          U(m * c, c, s), g, scope=self.b)

    def _down(self, cp, x, out, l, c):
        tot = self.n * (l // 2) * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_down1d", [x, "kern", out], U(tot, l, c, s), g,
                          scope=self.b)
        return out

    def _up(self, cp, x, out, l, c):
        tot = self.n * 2 * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_up1d", [x, "kern2", out], U(tot, l, c, s), g,
                          scope=self.b)
        return out

    def _cat(self, cp, a, b, out, l, ca, cb):
        tot = self.n * l * (ca + cb)
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_cat2", [a, b, out], U(tot, 0, ca, cb, s), g,
                          scope=self.b)
        return out

    def _res(self, cp, x, pre, l, cin, cmid, cout, last=False):
        """ResConvBlock: conv-gn-gelu-conv[-gn-gelu] + residual. Returns out."""
        t1 = self._buf(pre + ".1", l, cmid)
        t2 = self._buf(pre + ".2", l, cmid)
        t3 = self._buf(pre + ".3", l, cmid)
        t4 = self._buf(pre + ".4", l, cout)
        self._conv(cp, x, pre + ".conv_1", t1, l, cin, cmid)
        self._gn(cp, t1, pre + ".group_norm_1", t2, l, cmid)
        self._gelu(cp, t2, t3, l, cmid)
        self._conv(cp, t3, pre + ".conv_2", t4, l, cmid, cout)
        if last:
            h = t4
        else:
            t5 = self._buf(pre + ".5", l, cout)
            h = self._buf(pre + ".6", l, cout)
            self._gn(cp, t4, pre + ".group_norm_2", t5, l, cout)
            self._gelu(cp, t5, h, l, cout)
        if f"w:{pre}.conv_skip.weight" in self.b:
            sk = self._buf(pre + ".s", l, cout)
            self.dev.gemm(cp, x, f"t:{pre}.conv_skip.weight", sk,
                          self.n * l, cout, cin, A=(cin, 1), B=(cout, 1),
                          scope=self.b)
            self._add(cp, h, sk, l, cout)
        else:
            self._add(cp, h, x, l, cout)
        return h

    def _attn(self, cp, x, pre, l, c, heads):
        """SelfAttention1d + its pre-norm residual. Returns out."""
        d = c // heads
        m = self.n * l
        a1 = self._buf(pre + ".g", l, c)
        self._gn(cp, x, pre + ".group_norm", a1, l, c)
        for nm, tag in (("query", ".q"), ("key", ".k"), ("value", ".v")):
            self._gemm_bias(cp, a1, f"{pre}.{nm}", self._buf(pre + tag, l, c),
                            m, c)
        y = self._buf(pre + ".y", l, c)
        out = self._buf(pre + ".o", l, c)
        scale = 1.0 / math.sqrt(math.sqrt(d))
        tot = self.n * heads * l
        self.dev.dispatch(cp, "sd_att1d",
                          [self._buf(pre + ".q", l, c), self._buf(pre + ".k", l, c),
                           self._buf(pre + ".v", l, c), y],
                          U(l, c, d, heads, fbits(scale)), tot, scope=self.b)
        self._gemm_bias(cp, y, pre + ".proj_attn", out, m, c)
        self._add(cp, out, x, l, c)
        return out

    # -- the two halves --------------------------------------------------
    def emb_layers(self, cp, t):
        """GaussianFourierProjection + SpatialEncoding -> (n, L, 16) plane."""
        arg = np.mod(np.asarray(self.time_w) * float(t) * 2 * math.pi, 2 * math.pi)
        arg = np.where(arg > math.pi, arg - 2 * math.pi, arg)
        self.dev.queue.write_buffer(self.b["arg"], 0,
                                    arg.astype(np.float32).tobytes())
        self.dev.dispatch(cp, "sd_four", ["arg", "fb"], U(16), 1, scope=self.b)
        tot = self.n * LAT * 16
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_emb", ["spat", "fb", "emb"], U(tot, 0, s), g,
                          scope=self.b)

    def denoise_layers(self, cp, eps_out="eps"):
        """SpaUNet1DModel.forward at (17 in, 1 out, sample_size 32)."""
        cat = self._buf("c0", LAT, 17)
        self._cat(cp, "x", "emb", cat, LAT, 1, 16)
        # down 0: no downsample, the timestep embedding is a channel
        h, cin = cat, 17
        for i in range(3):
            h = self._res(cp, h, f"down_blocks.0.resnets.{i}", LAT, cin, 32, 32)
            cin = 32
        d0 = h
        # down 1
        h = self._down(cp, d0, self._buf("d1", LAT // 2, 32), LAT, 32)
        for i in range(3):
            h = self._res(cp, h, f"down_blocks.1.resnets.{i}", LAT // 2, 32, 32, 32)
        d1 = h
        # down 2 (attention, 2 heads at C=64)
        h = self._down(cp, d1, self._buf("d2", LAT // 4, 32), LAT // 2, 32)
        for i, (cin, _) in enumerate([(32, 64), (64, 64), (64, 64)]):
            h = self._res(cp, h, f"down_blocks.2.resnets.{i}", LAT // 4, cin, 64, 64)
            h = self._attn(cp, h, f"down_blocks.2.attentions.{i}", LAT // 4, 64, 2)
        d2 = h
        # mid: one more downsample level, six (res, attn), one upsample
        h = self._down(cp, d2, self._buf("m0", LAT // 8, 64), LAT // 4, 64)
        for i in range(6):
            h = self._res(cp, h, f"mid_block.resnets.{i}", LAT // 8, 64, 64, 64)
            h = self._attn(cp, h, f"mid_block.attentions.{i}", LAT // 8, 64, 2)
        h = self._up(cp, h, self._buf("m1", LAT // 4, 64), LAT // 8, 64)
        # up 0: cat with d2 (64), the first resnet drops 128 -> 32
        h = self._cat(cp, h, d2, self._buf("u0", LAT // 4, 128), LAT // 4, 64, 64)
        for i, (cin, _) in enumerate([(128, 32), (32, 32), (32, 32)]):
            h = self._res(cp, h, f"up_blocks.0.resnets.{i}", LAT // 4, cin, 32, 32)
            h = self._attn(cp, h, f"up_blocks.0.attentions.{i}", LAT // 4, 32, 1)
        h = self._up(cp, h, self._buf("u1", LAT // 2, 32), LAT // 4, 32)
        # up 1
        h = self._cat(cp, h, d1, self._buf("u1c", LAT // 2, 64), LAT // 2, 32, 32)
        for i, (cin, _) in enumerate([(64, 32), (32, 32), (32, 32)]):
            h = self._res(cp, h, f"up_blocks.1.resnets.{i}", LAT // 2, cin, 32, 32)
        h = self._up(cp, h, self._buf("u2", LAT, 32), LAT // 2, 32)
        # up 2: the last resnet is is_last=True, so no trailing GroupNorm/GELU
        h = self._cat(cp, h, d0, self._buf("u2c", LAT, 64), LAT, 32, 32)
        for i, (cin, cout) in enumerate([(64, 32), (32, 32), (32, 1)]):
            h = self._res(cp, h, f"up_blocks.2.resnets.{i}", LAT, cin, 32, cout,
                          last=(i == 2))
        self.b[eps_out] = self.b[h]
        return eps_out

    def step_layers(self, cp, t, prev):
        co = step_coeffs(self.ac, t, prev)
        tot = self.n * LAT
        g, s = self.dev.grid(tot)
        self.dev.dispatch(
            cp, "sd_ddpm", ["x", "eps", "z", "px0", "px0c", "prev"],
            U(tot, s, 1 if co["noise"] else 0, fbits(co["s1"]), fbits(co["inv"]),
              fbits(co["c0"]), fbits(co["c1"]), fbits(co["s2"])), g,
            scope=self.b)

    # -- the entry points ------------------------------------------------
    def emb(self, t):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.emb_layers(cp, t)
        cp.end()
        dev.submit(enc)

    def denoise(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.denoise_layers(cp)
        cp.end()
        dev.submit(enc)

    def step(self, t, prev, z):
        """One scheduler step; ``z`` is the (n, L) noise draw for t > 0."""
        dev = self.dev
        if z is not None:
            dev.queue.write_buffer(self.b["z"], 0,
                                   np.ascontiguousarray(z, np.float32).tobytes())
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.step_layers(cp, t, prev)
        cp.end()
        dev.submit(enc)

    def run(self, ts, prevs, zs, record=True):
        """``simulate``'s loop: one pass per step, everything on the device.

        x_{t-1} becomes x_t by swapping the two buffer objects between steps, so
        no copy dispatch exists and the latent never leaves the device. Returns
        per-step readbacks (emb, eps and the three step outputs) when
        ``record``, which is what the check compares; the loop itself reads
        nothing back.
        """
        dev = self.dev
        rec = []
        for t, prev, z in zip(ts, prevs, zs, strict=True):
            if z is not None:
                dev.queue.write_buffer(self.b["z"], 0,
                                       np.ascontiguousarray(z, np.float32).tobytes())
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            self.emb_layers(cp, t)
            self.denoise_layers(cp)
            self.step_layers(cp, t, prev)
            cp.end()
            dev.submit(enc)
            if record:
                sh = (self.n, LAT, 1)
                row = {
                    "t": t, "prev_t": prev,
                    "emb": self.read("emb", (self.n, LAT, 16)),
                    "eps": self.read("eps", sh),
                    "px0": self.read("px0", sh),
                    "px0c": self.read("px0c", sh),
                }
            self.b["x"], self.b["prev"] = self.b["prev"], self.b["x"]
            if record:
                row["prev"] = self.read("x", sh)   # the swap made x the output
                rec.append(row)
        return rec


# --------------------------------------------------------------- the trainer
class Train(Simulate):
    """``pipeline.train_denoiser``'s batch loop, one step at a time.

    The forward is ``Simulate``'s -- inherited, not copied, so the sampled
    network and the trained one cannot drift. What is added is the q-sample in
    front of it (``add_noise`` with one timestep per spot), the mean-squared
    noise-prediction loss behind it, the backward pass through every block, and
    one AdamW step with the gradient clipped against the norm of all the
    parameters, in the order ``pipeline.py:477-482`` writes it.

    The timesteps and the noise are arguments: torch's global RNG is not
    reproducible across implementations, so the only contract a diff test can
    state is that the caller made the draw. The parameters stay in the ``w:``
    buffers the forward already reads; ``t:`` (their transposed gemm operands)
    is rebuilt after every update.

    Gradients live one buffer per tensor (``g:<name>``), in the parameter's
    own layout, so a caller reads them back one at a time and so does the
    check. The optimiser's per-tensor moments are ``m:``/``v:``.
    """

    FROZEN = ("pos_enc", "time_proj.weight")   # buffers / requires_grad=False
    PLOSS = 512                                # loss reduction partials

    def __init__(self, dev, n, w, coords, lr=1e-4, wd=1e-6, max_norm=5.0,
                 shared=None):
        self.lr, self.wd, self.max_norm = float(lr), float(wd), float(max_norm)
        self.params = {k: np.asarray(v, np.float32) for k, v in w.items()
                       if k not in self.FROZEN}
        super().__init__(dev, n, w, coords, shared=shared)
        if LAT > 32:
            raise ValueError("sd_attnb holds an L*L score matrix in 1024 floats")
        self.shape = {k: v.shape for k, v in self.params.items()}
        self.size = {k: int(v.size) for k, v in self.params.items()}
        self.keys = sorted(self.params)
        # the parameters whose gemm operand is a transposed copy
        self.tpose = [k for k, v in self.params.items()
                      if (v.ndim == 2 and k.endswith(".weight"))
                      or (v.ndim == 3 and v.shape[2] == 1)]
        b, nl = self.b, self.n * LAT
        for k in self.keys:
            b["g:" + k] = dev.buf(self.size[k])
            if shared is None:
                b["m:" + k] = dev.buf(self.size[k])
                b["v:" + k] = dev.buf(self.size[k])
            else:
                b["m:" + k] = shared["m"][k]
                b["v:" + k] = shared["v"][k]
        b["gpart"] = dev.buf(len(self.keys))
        b["ploss"] = dev.buf(self.PLOSS)
        b["stat"] = dev.buf(3)
        b["x0"] = dev.buf(nl)
        b["nt"] = dev.buf(nl)          # the caller's noise draw
        b["dn"] = dev.buf(nl)          # d loss / d eps_pred
        b["ca"] = dev.buf(self.n)
        b["cb"] = dev.buf(self.n)
        b["ang"] = dev.buf((self.n, 8))
        b["fbrows"] = dev.buf((self.n, 16))
        b["gnstat"] = dev.buf((self.n, 2))
        b["gnp1"] = dev.buf((self.n, 128))
        b["gnp2"] = dev.buf((self.n, 128))
        self.step_no = 0 if shared is None else int(shared["step"])

    # -- buffers ---------------------------------------------------------
    def _bb(self, tag, l, c):
        key = "b" + tag
        if key not in self.b:
            self.b[key] = self.dev.buf(self.n * l * c)
        return key

    def shared_buffers(self):
        """The weight and moment buffers a per-batch rebuild may carry."""
        return {"w": {k[2:]: v for k, v in self.b.items() if k.startswith("w:")},
                "t": {k[2:]: v for k, v in self.b.items() if k.startswith("t:")},
                "m": {k: self.b["m:" + k] for k in self.keys},
                "v": {k: self.b["v:" + k] for k in self.keys},
                "step": int(self.step_no)}

    def release(self, keep_buffers=None):
        """Destroy this model's buffers; ``keep_buffers`` survives.

        Same contract as the autoencoder's: the callers that rebuild a model
        per batch hand their weight and moment buffers forward and must not
        have them destroyed with the rest.
        """
        keep = set()
        for tag in ("w", "m", "v", "t"):
            keep |= {id(x) for x in (keep_buffers or {}).get(tag, {}).values()}
        if self.shared is not None:
            keep |= {id(x) for tag in ("w", "m", "v", "t")
                     for x in self.shared[tag].values()}
        for b in self.b.values():
            if id(b) not in keep:
                b.destroy()
        self.b.clear()

    def grads(self):
        return {k: self.read("g:" + k, self.shape[k]) for k in self.keys}

    def params_now(self):
        return {k: self.read("w:" + k, self.shape[k]) for k in self.keys}

    def optimizer_state(self):
        """AdamW's moments and the global step, for a per-batch rebuild.

        A mini-batch model is constructed over its own nodes, so its
        ``m:``/``v:`` buffers start at zero. Reading them back and writing
        them into the next batch's model is what makes the sequence of steps
        one optimiser's state -- bias correction depends on the step count,
        not on the number of models built.
        """
        return {"m": {k: self.read("m:" + k, self.shape[k])
                      for k in self.keys},
                "v": {k: self.read("v:" + k, self.shape[k])
                      for k in self.keys},
                "step": int(self.step_no)}

    def set_optimizer(self, state):
        for k in self.keys:
            for tag in ("m", "v"):
                self.dev.queue.write_buffer(
                    self.b[f"{tag}:{k}"], 0,
                    np.ascontiguousarray(state[tag][k], np.float32).tobytes())
        self.step_no = int(state["step"])

    def stats(self):
        return self.read("stat", (3,))

    # -- host-side draw ------------------------------------------------
    def set_batch(self, x0, noise, ts):
        """The caller's draw: clean latent, noise, one timestep per spot."""
        ts = np.asarray(ts, np.int64)
        ac = self.ac[ts]
        self.dev.queue.write_buffer(
            self.b["x0"], 0, np.ascontiguousarray(x0, np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["nt"], 0, np.ascontiguousarray(noise, np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["ca"], 0, np.sqrt(ac).astype(np.float32).tobytes())
        self.dev.queue.write_buffer(
            self.b["cb"], 0, np.sqrt(1.0 - ac).astype(np.float32).tobytes())
        arg = np.mod(np.asarray(self.time_w)[None, :] * ts[:, None] * 2 * math.pi,
                     2 * math.pi)
        arg = np.where(arg > math.pi, arg - 2 * math.pi, arg)
        self.dev.queue.write_buffer(
            self.b["ang"], 0, arg.astype(np.float32).tobytes())

    # -- forward ---------------------------------------------------------
    def forward_step(self, x0, noise, ts):
        """add_noise -> SpaUNet1DModel.forward -> F.mse_loss, one submit."""
        self.set_batch(x0, noise, ts)
        dev, nl = self.dev, self.n * LAT
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        g, _ = dev.grid(nl)
        dev.dispatch(cp, "sd_qsamp", ["x0", "nt", "ca", "cb", "x"],
                     U(nl, LAT), g, scope=self.b)
        dev.dispatch(cp, "sd_fourrows", ["ang", "fbrows"], U(self.n * 8),
                     (self.n * 8 + 63) // 64, scope=self.b)
        tot = self.n * LAT * 16
        g2, s2 = dev.grid(tot)
        dev.dispatch(cp, "sd_embrows", ["spat", "fbrows", "emb"], U(tot, LAT, s2),
                     g2, scope=self.b)
        self.denoise_layers(cp)
        dev.dispatch(cp, "mse", ["eps", "nt", "dn", "ploss"],
                     U(nl, fbits(2.0 / nl), self.PLOSS * 64), self.PLOSS,
                     scope=self.b)
        cp.end()
        dev.submit(enc)

    # -- backward --------------------------------------------------------
    def _gelub(self, cp, x, dy, out, l, c):
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_gelub", [x, dy, out], U(tot, s), g,
                          scope=self.b)

    def _gnb(self, cp, x, dy, pre, out, l, c):
        """GroupNorm backward: dx, dgamma (colsum over spots), dbeta."""
        dev = self.dev
        dev.dispatch(cp, "sd_gnbdx",
                     [x, dy, f"w:{pre}.weight", "gnstat", out], U(self.n, l, c),
                     self.n, scope=self.b)
        dev.dispatch(cp, "sd_gnbp", [x, dy, "gnstat", "gnp1", "gnp2"],
                     U(self.n, l, c), (self.n * c + 63) // 64, scope=self.b)
        dev.dispatch(cp, "colsum", ["gnp1", f"g:{pre}.weight"], U(self.n, c), c,
                     scope=self.b)
        dev.dispatch(cp, "colsum", ["gnp2", f"g:{pre}.bias"], U(self.n, c), c,
                     scope=self.b)

    def _conv_dw(self, cp, x, dy, gout, l, cin, cout):
        self.dev.dispatch(cp, "sd_convdw", [x, dy, gout], U(self.n, l, cin, cout),
                          (cout * cin * 5 + 63) // 64, scope=self.b)

    def _conv_db(self, cp, dy, gout, l, cout):
        self.dev.dispatch(cp, "sd_convdb", [dy, gout], U(cout, self.n * l),
                          (cout + 63) // 64, scope=self.b)

    def _conv_dx(self, cp, dy, w, out, l, cin, cout):
        tot = self.n * l * cin
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_convdX", [dy, w, out],
                          U(tot, l, cin, cout, s), g, scope=self.b)

    def _slice(self, cp, src, tag, l, oc, ic, base):
        key = self._bb(tag, l, oc)
        tot = self.n * l * oc
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_slice", [src, key], U(tot, oc, ic, base, s),
                          g, scope=self.b)
        return key

    def _up_dx(self, cp, dy, tag, l, c):
        """Backward of ``_up``: dy is at 2l, the result at l."""
        key = self._bb(tag, l, c)
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_upb", [dy, "kern2", key], U(tot, l, c, s), g,
                          scope=self.b)
        return key

    def _down_dx(self, cp, dy, tag, l, c):
        """Backward of ``_down``: dy is at l/2, the result at l."""
        key = self._bb(tag, l, c)
        tot = self.n * l * c
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "sd_downb", [dy, "kern", key], U(tot, l, c, s), g,
                          scope=self.b)
        return key

    def _vadd(self, cp, dst, src, tot):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "vadd", [dst, src], U(tot, 0, s), g,
                          scope=self.b)

    def _b_res(self, cp, dout, pre, l, cin, cmid, cout, x, last=False,
               need_dx=True):
        """ResConvBlock backward. Returns the block's dX (None if not needed)."""
        if not last:
            d5 = self._bb(pre + ".d5", l, cout)
            self._gelub(cp, f"f{pre}.5", dout, d5, l, cout)
            d4 = self._bb(pre + ".d4", l, cout)
            self._gnb(cp, f"f{pre}.4", d5, pre + ".group_norm_2", d4, l, cout)
        else:
            d4 = dout
        d3 = self._bb(pre + ".d3", l, cmid)
        self._conv_dx(cp, d4, f"w:{pre}.conv_2.weight", d3, l, cmid, cout)
        self._conv_dw(cp, f"f{pre}.3", d4, f"g:{pre}.conv_2.weight", l, cmid, cout)
        self._conv_db(cp, d4, f"g:{pre}.conv_2.bias", l, cout)
        d2 = self._bb(pre + ".d2b", l, cmid)
        self._gelub(cp, f"f{pre}.2", d3, d2, l, cmid)
        d1 = self._bb(pre + ".d1b", l, cmid)
        self._gnb(cp, f"f{pre}.1", d2, pre + ".group_norm_1", d1, l, cmid)
        if need_dx:
            dx = self._bb(pre + ".dx", l, cin)
            self._conv_dx(cp, d1, f"w:{pre}.conv_1.weight", dx, l, cin, cmid)
        self._conv_dw(cp, x, d1, f"g:{pre}.conv_1.weight", l, cin, cmid)
        self._conv_db(cp, d1, f"g:{pre}.conv_1.bias", l, cmid)
        if not need_dx:
            if f"w:{pre}.conv_skip.weight" in self.b:
                # the skip's weight still needs its gradient even when the
                # block's dX has no consumer
                self.dev.gemm(cp, dout, x, f"g:{pre}.conv_skip.weight", cout, cin,
                              self.n * l, A=(1, cout), B=(cin, 1), scope=self.b)
            return None
        if f"w:{pre}.conv_skip.weight" in self.b:
            dev = self.dev
            dev.gemm(cp, dout, x, f"g:{pre}.conv_skip.weight", cout, cin,
                     self.n * l, A=(1, cout), B=(cin, 1), scope=self.b)
            sk = self._bb(pre + ".sk", l, cin)
            dev.gemm(cp, dout, f"w:{pre}.conv_skip.weight", sk, self.n * l, cin,
                     cout, A=(cout, 1), B=(cin, 1), scope=self.b)
            self._vadd(cp, dx, sk, self.n * l * cin)
        else:
            self._vadd(cp, dx, dout, self.n * l * cin)
        return dx

    def _b_attn(self, cp, dout, pre, l, c, heads, x):
        """SelfAttention1d backward: proj, q/k/v, then the pre-norm residual."""
        dev, m = self.dev, self.n * l
        d = c // heads
        y, h1 = f"f{pre}.y", f"f{pre}.g"
        dev.gemm(cp, dout, y, f"g:{pre}.proj_attn.weight", c, c, m,
                 A=(1, c), B=(c, 1), scope=self.b)
        dev.dispatch(cp, "colsum", [dout, f"g:{pre}.proj_attn.bias"], U(m, c), c,
                     scope=self.b)
        dy = self._bb(pre + ".ady", l, c)
        dev.gemm(cp, dout, f"w:{pre}.proj_attn.weight", dy, m, c, c,
                 A=(c, 1), B=(c, 1), scope=self.b)
        dq = self._bb(pre + ".dq", l, c)
        dk = self._bb(pre + ".dk", l, c)
        dv = self._bb(pre + ".dv", l, c)
        scale = 1.0 / math.sqrt(math.sqrt(d))
        dev.dispatch(cp, "sd_attnb",
                     [f"f{pre}.q", f"f{pre}.k", f"f{pre}.v", dy, dq, dk, dv],
                     U(l, c, d, heads, fbits(scale * scale)), self.n * heads,
                     scope=self.b)
        dh = self._bb(pre + ".adh", l, c)
        for i, (nm, src) in enumerate((("query", dq), ("key", dk), ("value", dv))):
            dev.gemm(cp, src, h1, f"g:{pre}.{nm}.weight", c, c, m,
                     A=(1, c), B=(c, 1), scope=self.b)
            dev.dispatch(cp, "colsum", [src, f"g:{pre}.{nm}.bias"], U(m, c), c,
                         scope=self.b)
            dev.gemm(cp, src, f"w:{pre}.{nm}.weight", dh, m, c, c,
                     A=(c, 1), B=(c, 1), acc=(0 if i == 0 else 1), scope=self.b)
        dx = self._bb(pre + ".adx", l, c)
        self._gnb(cp, x, dh, pre + ".group_norm", dx, l, c)
        self._vadd(cp, dx, dout, self.n * l * c)
        return dx

    def backward(self):
        """Every parameter gradient, in one compute pass, from ``dn``."""
        L = LAT
        enc = self.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        d = "dn"
        # up_blocks.2 (the last resnet is is_last: no trailing GN/GELU)
        d = self._b_res(cp, d, "up_blocks.2.resnets.2", L, 32, 32, 1,
                        "fup_blocks.2.resnets.1.6", last=True)
        d = self._b_res(cp, d, "up_blocks.2.resnets.1", L, 32, 32, 32,
                        "fup_blocks.2.resnets.0.6")
        d = self._b_res(cp, d, "up_blocks.2.resnets.0", L, 64, 32, 32, "fu2c")
        du2 = self._slice(cp, d, "u2s", L, 32, 64, 0)
        dd0 = self._slice(cp, d, "d0s", L, 32, 64, 32)
        # up 1
        d = self._up_dx(cp, du2, "u2b", L // 2, 32)
        d = self._b_res(cp, d, "up_blocks.1.resnets.2", L // 2, 32, 32, 32,
                        "fup_blocks.1.resnets.1.6")
        d = self._b_res(cp, d, "up_blocks.1.resnets.1", L // 2, 32, 32, 32,
                        "fup_blocks.1.resnets.0.6")
        d = self._b_res(cp, d, "up_blocks.1.resnets.0", L // 2, 64, 32, 32,
                        "fu1c")
        du1 = self._slice(cp, d, "u1s", L // 2, 32, 64, 0)
        dd1 = self._slice(cp, d, "d1s", L // 2, 32, 64, 32)
        # up_blocks.0: resnet then attention, so attention is differentiated first
        d = self._up_dx(cp, du1, "u1b", L // 4, 32)
        for i in (2, 1, 0):
            d = self._b_attn(cp, d, f"up_blocks.0.attentions.{i}", L // 4, 32, 1,
                             f"fup_blocks.0.resnets.{i}.6")
            x = "fu0" if i == 0 else f"fup_blocks.0.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"up_blocks.0.resnets.{i}", L // 4,
                            128 if i == 0 else 32, 32, 32, x)
        dmid = self._slice(cp, d, "mids", L // 4, 64, 128, 0)
        dd2 = self._slice(cp, d, "d2s", L // 4, 64, 128, 64)
        # mid block
        d = self._up_dx(cp, dmid, "m1b", L // 8, 64)
        for i in (5, 4, 3, 2, 1, 0):
            d = self._b_attn(cp, d, f"mid_block.attentions.{i}", L // 8, 64, 2,
                             f"fmid_block.resnets.{i}.6")
            x = "fm0" if i == 0 else f"fmid_block.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"mid_block.resnets.{i}", L // 8, 64, 64, 64, x)
        dm = self._down_dx(cp, d, "m0b", L // 4, 64)
        self._vadd(cp, dd2, dm, self.n * (L // 4) * 64)
        # down 2
        d = dd2
        for i in (2, 1, 0):
            d = self._b_attn(cp, d, f"down_blocks.2.attentions.{i}", L // 4, 64,
                             2, f"fdown_blocks.2.resnets.{i}.6")
            x = "fd2" if i == 0 else f"fdown_blocks.2.attentions.{i - 1}.o"
            d = self._b_res(cp, d, f"down_blocks.2.resnets.{i}", L // 4,
                            32 if i == 0 else 64, 64, 64, x)
        dd = self._down_dx(cp, d, "d2b", L // 2, 32)
        self._vadd(cp, dd1, dd, self.n * (L // 2) * 32)
        # down 1
        d = dd1
        for i in (2, 1, 0):
            x = "fd1" if i == 0 else f"fdown_blocks.1.resnets.{i - 1}.6"
            d = self._b_res(cp, d, f"down_blocks.1.resnets.{i}", L // 2, 32, 32,
                            32, x)
        dd = self._down_dx(cp, d, "d1b", L, 32)
        self._vadd(cp, dd0, dd, self.n * L * 32)
        # down 0: the first block's dX has no consumer (x and emb are inputs)
        d = dd0
        for i in (2, 1, 0):
            x = "fc0" if i == 0 else f"fdown_blocks.0.resnets.{i - 1}.6"
            d = self._b_res(cp, d, f"down_blocks.0.resnets.{i}", L,
                            17 if i == 0 else 32, 32, 32, x, need_dx=(i != 0))
        cp.end()
        self.dev.submit(enc)

    # -- optimiser -------------------------------------------------------
    def reduce(self):
        """Loss mean, gradient norm and clip scale into ``stat``."""
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for i, k in enumerate(self.keys):
            dev.dispatch(cp, "sd_sq1", [f"g:{k}", "gpart"], U(self.size[k], i), 1,
                         scope=self.b)
        dev.dispatch(cp, "sd_final", ["ploss", "gpart", "stat"],
                     U(self.PLOSS, fbits(self.max_norm), len(self.keys),
                       self.n * LAT), 1, scope=self.b)
        cp.end()
        dev.submit(enc)

    def apply(self):
        """One AdamW step over every trainable tensor, then rebuild ``t:``."""
        dev = self.dev
        self.step_no += 1
        c1 = 1.0 - 0.9 ** self.step_no
        c2 = 1.0 - 0.999 ** self.step_no
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for k in self.keys:
            ln = self.size[k]
            dev.dispatch(cp, "sd_adamw",
                         [f"w:{k}", f"m:{k}", f"v:{k}", f"g:{k}", "stat"],
                         U(ln, fbits(self.lr), fbits(self.wd), fbits(c1), fbits(c2)),
                         (ln + 63) // 64, scope=self.b)
        for k in self.tpose:
            s = self.shape[k]
            g, st = dev.grid(s[0] * s[1])
            dev.dispatch(cp, "sd_tr", [f"w:{k}", f"t:{k}"],
                         U(s[0] * s[1], s[0], s[1], st), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    def train_step(self, x0, noise, ts):
        """One batch: forward, backward, clip, AdamW. Returns (loss, norm, clip)."""
        self.forward_step(x0, noise, ts)
        self.backward()
        self.reduce()
        out = self.stats()
        self.apply()
        return out


# ---------------------------------------------------------- the autoencoder
# vae.SpaAE (vae.py:12-74), the graph autoencoder between the counts and the
# latent `sim_embed` is denoised on, plus the two pipeline functions that drive
# it: `train_autoencoder` (pipeline.py:198-272, one batch is 258-263) and
# `get_recon` (pipeline.py:105-196, the eval forward is 161-165).
#
# The network, in the product configuration
# (service/tools/runners/stadiffuser.py:225-230) --
#
#     SpaAE(input_dim=n_vars, block_list=["AttnBlock"],
#           gat_dim=[512, 32], block_out_dims=[32, 32])
#
# is one chain, and every arrow is a place a port can go wrong quietly:
#
#     x                      (n, n_vars)
#     GATConv(n_vars, 512)   graph attention, dropout 0.1 on the edge weights
#     GATConv(512, 32)       graph attention
#     hidden_state           (n, 32)   <- what `get_recon` writes to obsm
#     EncoderAttnBlock(32)   linear, dense self-attention, LN, FF, LN
#     DecoderAttnBlock(32)   dense self-attention, LN, FF, LN, linear
#     GATConv(32, 512)       graph attention
#     GATConv(512, n_vars)   graph attention, dropout 0.1
#     recon                  (n, n_vars)
#
# Three details upstream that a reading of the source alone would not settle:
#
# * **`modules.py`'s `SelfAttention` is over the spots, not over the feature
#   axis.** `x` is (n, 32), so `query @ key.transpose(-2, -1)` is (n, n) and the
#   softmax is one row per spot over every other spot -- a dense graph with no
#   edge list. The port is a GEMM pair with a row softmax (core's `smaxb`/
#   `smaxbb`), and it costs n^2 whatever the spatial graph looks like. That
#   softmax is one workgroup per spot, so one call is bounded by WebGPU's
#   65,535-workgroup dispatch: past that many spots the non-batch `get_recon`
#   path has to chunk, which is what upstream's `batch_mode` does anyway.
# * **the GAT layers are `stagate`'s attention with a leaky ReLU.**
#   `GATConv(heads=1, concat=False, add_self_loops=False, bias=False)` is
#   `softmax_dst(leaky_relu(0.2)(a_src . Wx_src + a_dst . Wx_dst))` and then a
#   sum of `alpha * Wx_src`; no self-loops, no bias, and the mean over one head
#   is the identity. That is core's `score`/`mx`/`exp`/`gsum`/`att`/`msg`
#   forward with the activation switch at 1 (`stagate_epoch.Epoch` already
#   carries the leaky variant for stamarker), and its `datt`/`dxs`/`dden`/
#   `dukv` backward. Reused rather than rewritten.
# * **dropout is on the edge weights and is live in `train_autoencoder`.**
#   `train_autoencoder` calls `model.train()`, so the p=0.1 layers are
#   stochastic. Like the denoiser's noise draw, the mask is a host draw handed
#   in: `set_masks` takes one 0/1 array per dropout layer and writes the
#   inverted mask, and an all-ones mask is what `get_recon`'s `eval()` means.
#
# The MSE is `F.mse_loss(recon, x)` over every spot and gene; the backward is
# the chain above; `clip_grad_norm_(model.parameters(), 5)` and
# `AdamW(lr=1e-4, weight_decay=1e-6)` are the same `sd_final`/`sd_adamw`
# kernels `Train` uses, so the two halves cannot disagree about the optimiser.
#
# Not ported, and why
# -------------------
# * `SpaVAE` (vae.py:76-113) -- the product path constructs `SpaAE`; `SpaVAE`'s
#   forward does not run as written (`self.in_gat(...)` on a `ModuleList`).
# * `train_autoencoder_multi` (pipeline.py:309) and the triplet/MNN machinery --
#   a different objective, off in the product path.
# * the `NeighborLoader` mini-batch sampler, `prepare_dataset`'s
#   normalization and `get_recon`'s AnnData bookkeeping -- host data pipeline.
#
# Layout: every plane is (rows, channels) row-major; the graph attention keeps
# core's edge-array convention (dst-sorted edges `src`/`dst`, with `idx` from
# the src order). The dense attention is laid out transposed for the softmax
# (`smaxb` normalises down a column), which is why every score buffer appears
# twice: `sc` is (query, key), `st` its transpose.

def init_ae_weights(rng, G, H=512, L=32, F=128, dtype=np.float32):
    """Every ``SpaAE`` parameter, in torch's ``state_dict`` layout and names.

    44 tensors in the product configuration: four `GATConv` (a ``lin.weight``
    and two attention vectors each -- no bias), and two attention blocks (three
    projections, two LayerNorms, a ``lin_proj`` and a two-layer feed-forward).
    Drawn from ``rng`` because no checkpoint ships with the repo; the diff test
    copies these exact bytes into torch, so the scale is only about keeping the
    stack in range.
    """
    W = {}

    def u(shape, scale):
        return (rng.uniform(-1, 1, shape) * scale).astype(dtype)

    def gat(pre, cin, cout):
        W[pre + ".lin.weight"] = u((cout, cin), math.sqrt(6.0 / (cin + cout)))
        for nm in ("att_src", "att_dst"):
            W[pre + "." + nm] = u((1, 1, cout), math.sqrt(6.0 / (2 * cout)))

    def lin(pre, cin, cout):
        W[pre + ".weight"] = u((cout, cin), 1 / math.sqrt(cin))
        W[pre + ".bias"] = u((cout,), 0.1 / math.sqrt(cin))

    gat("in_gat.0", G, H)
    gat("in_gat.1", H, L)
    for blk in ("encoder.0", "decoder.0"):
        for nm in ("query_projection", "key_projection", "value_projection"):
            lin(blk + ".attention." + nm, L, L)
        for nm in ("norm1", "norm2"):
            W[blk + "." + nm + ".weight"] = u((L,), 0.1) + 1
            W[blk + "." + nm + ".bias"] = u((L,), 0.1)
        lin(blk + ".lin_proj", L, L)
        lin(blk + ".feed_forward.0", L, F)
        lin(blk + ".feed_forward.2", F, L)
    gat("out_gat.0", L, H)
    gat("out_gat.1", H, G)
    return W


class Autoencoder:
    """``vae.SpaAE`` forward, one ``train_autoencoder`` step, and ``get_recon``.

    ``w`` is a dict keyed by torch's ``state_dict`` names (``init_ae_weights``);
    ``src``/``dst`` are the spatial graph's directed edges, no self-loops. The
    forward keeps every activation the backward needs, so one step is forward,
    backward, reduce, apply -- the order ``pipeline.py:258-263`` writes.

    Dropout.  ``set_masks`` writes one inverted mask per dropout layer (the
    first in-GAT and the last out-GAT, as ``vae.py:29-33`` builds them); a
    ``None`` mask is all ones, which is what ``get_recon``'s ``eval()`` is. The
    mask is applied to the softmaxed edge weights, where `GATConv.edge_update`
    applies ``F.dropout``, and to their gradient on the way back, so the
    forward and the backward use one mask and the optimiser sees the gradient
    of the network it actually ran.

    ``shared`` is the dict :meth:`shared_buffers` returns: when given, the
    weight, transpose and Adam-moment buffers are bound instead of allocated,
    and ``step_no`` continues from it. A mini-batch model is per sampled
    subgraph; these buffers are not.
    """

    PLOSS = 512        # loss reduction partials

    def __init__(self, dev, n, w, src, dst, H=512, L=32, F=128, drop=0.1,
                 lr=1e-4, wd=1e-6, max_norm=5.0, shared=None):
        attach(dev)
        self.dev = dev
        self.n = int(n)
        self.H, self.L, self.F = int(H), int(L), int(F)
        self.drop = float(drop)
        self.lr, self.wd, self.max_norm = float(lr), float(wd), float(max_norm)
        # product config: gat_dim [H, L], blocks [L, L]
        self.G = int(np.shape(w["in_gat.0.lin.weight"])[1])
        self.graph = Graph(dev, src, dst, self.n)
        self.e = self.graph.e
        # the graph's own edge order (`Graph.__init__`'s stable argsort): the
        # attention kernels read the dst-sorted arrays, so a per-edge draw the
        # caller made in the edge_index order has to be permuted into it.
        self.pd = np.argsort(np.asarray(dst, np.uint32), kind="stable")
        # vae.py:29-33 -- only the first in-GAT and the last out-GAT carry the
        # dropout; the rest are constructed with p=0.
        self.gats = [("in_gat.0", self.G, self.H, self.drop),
                     ("in_gat.1", self.H, self.L, 0.0),
                     ("out_gat.0", self.L, self.H, 0.0),
                     ("out_gat.1", self.H, self.G, self.drop)]
        self.shape = {k: tuple(np.shape(v)) for k, v in w.items()}
        self.size = {k: int(np.prod(self.shape[k])) for k in self.shape}
        self.keys = sorted(self.shape)
        self.tpose = [k for k, v in w.items()
                      if np.asarray(v).ndim == 2]
        self.shared = shared          # params + Adam moments, if carried in
        self.step_no = 0 if shared is None else int(shared["step"])
        self.gat_in = [None] * 4
        self.block_in = {}

        n, e, L, F, G = self.n, self.e, self.L, self.F, self.G
        b = dict(self.graph.b)
        self.b = b
        b["x"] = dev.buf((n, G))
        b["drec"] = dev.buf((n, G))
        b["ploss"] = dev.buf(self.PLOSS)
        b["gpart"] = dev.buf(len(self.keys))
        b["stat"] = dev.buf(3)
        b["lnstat"] = dev.buf((n, 2))
        cmax = max(L, F)
        b["lnp1"] = dev.buf((n, cmax))
        b["lnp2"] = dev.buf((n, cmax))
        for k in self.keys:
            # A mini-batch model is built per sampled subgraph; the weights and
            # both Adam moments do not depend on the subgraph, so a carried
            # ``shared`` dict rebinds them instead of uploading and zero-filling
            # them again (ADR 0010's resident-parameters fix, same reason).
            if shared is None:
                b["w:" + k] = dev.up(np.ascontiguousarray(w[k], np.float32))
                b["m:" + k] = dev.buf(self.size[k])
                b["v:" + k] = dev.buf(self.size[k])
            else:
                b["w:" + k] = shared["w"][k]
                b["m:" + k] = shared["m"][k]
                b["v:" + k] = shared["v"][k]
            b["g:" + k] = dev.buf(self.size[k])
        for k in self.tpose:
            if shared is None:
                v = np.asarray(w[k], np.float32)
                b["t:" + k] = dev.up(np.ascontiguousarray(v.T))
            else:
                b["t:" + k] = shared["t"][k]
        for i, (key, cin, cout) in enumerate(
                [(k, c, o) for k, c, o, _ in self.gats]):
            b[f"xp{i}"] = dev.buf((n, cout))
            b[f"out{i}"] = dev.buf((n, cout))
            b[f"dxp{i}"] = dev.buf((n, cout))
            b[f"dx{i}"] = dev.buf((n, cin))
            for nm in ("us", "ud", "mx", "den", "dus", "dud", "dden"):
                b[f"{nm}{i}"] = dev.buf(n)
            for nm in ("s", "ex", "att", "mu", "batt", "du", "datt",
                       "dattm"):
                b[f"{nm}{i}"] = dev.buf(e)
        for t in ("E", "D"):
            for nm in ("q", "k", "v", "att", "n1", "ff", "n2", "dn2", "dn1",
                       "dn1b", "dr1", "dq", "dk", "dv", "dxa"):
                b[nm + t] = dev.buf((n, L))
            for nm in ("ffp", "ffh", "dpre"):
                b[nm + t] = dev.buf((n, F))
            for nm in ("sc", "st", "s2", "ot"):
                b[nm + t] = dev.buf((n, n))
        b["lpE"] = dev.buf((n, L))
        b["dhinE"] = dev.buf((n, L))
        b["outD"] = dev.buf((n, L))
        b["z"] = dev.buf((n, L))          # decode's input, the sampled latent
        self.set_masks(None)

    # -- inputs ----------------------------------------------------------
    def set_input(self, x):
        self.dev.queue.write_buffer(
            self.b["x"], 0, np.ascontiguousarray(x, np.float32).tobytes())

    def set_masks(self, masks):
        """Write each dropout layer's inverted mask; ``None`` means eval.

        ``masks`` is keyed by the GAT layer's state_dict prefix; a value is a
        0/1 array of length ``e``. The kernel multiplies the softmaxed weights
        by ``mask / (1 - p)``, which is what ``F.dropout`` returns.
        """
        for i, (key, _, _, p) in enumerate(self.gats):
            if p == 0.0 or masks is None:
                mu = np.ones(self.e, np.float32)      # eval: no dropout at all
            else:
                mu = (np.asarray(masks[key], np.float64)[self.pd]
                      * (1.0 / (1.0 - p))).astype(np.float32)
            self.dev.queue.write_buffer(self.b[f"mu{i}"], 0, mu.tobytes())

    # -- reads -----------------------------------------------------------
    def read(self, name, shape):
        return self.dev.read(name, shape, scope=self.b)

    def latent(self):
        """``hidden_state`` -- vae.py:63: it is the *encoder block's* output,
        not the in-GAT's, and it is what ``get_recon`` stores in ``obsm``."""
        return self.read("n2E", (self.n, self.L))

    def recon(self):
        return self.read("out3", (self.n, self.G))

    def grads(self):
        return {k: self.read("g:" + k, self.shape[k]) for k in self.keys}

    def params_now(self):
        return {k: self.read("w:" + k, self.shape[k]) for k in self.keys}

    def optimizer_state(self):
        """AdamW's moments and the global step, for a per-batch rebuild.

        A mini-batch model is constructed over its own nodes, so its
        ``m:``/``v:`` buffers start at zero. Reading them back and writing
        them into the next batch's model is what makes the sequence of steps
        one optimiser's state -- bias correction depends on the step count,
        not on the number of models built.
        """
        return {"m": {k: self.read("m:" + k, self.shape[k])
                      for k in self.keys},
                "v": {k: self.read("v:" + k, self.shape[k])
                      for k in self.keys},
                "step": int(self.step_no)}

    def set_optimizer(self, state):
        for k in self.keys:
            for tag in ("m", "v"):
                self.dev.queue.write_buffer(
                    self.b[f"{tag}:{k}"], 0,
                    np.ascontiguousarray(state[tag][k], np.float32).tobytes())
        self.step_no = int(state["step"])

    def shared_buffers(self):
        """The weight and Adam-moment buffers a per-batch rebuild may carry.

        Shapes depend on the feature width, not on the sampled subgraph, so
        the next batch's model binds these instead of uploading weights and
        zero-filling the moments. ``step`` travels with them because the
        AdamW bias correction is a function of the global step, not of the
        number of models built.
        """
        return {"w": {k: self.b["w:" + k] for k in self.keys},
                "m": {k: self.b["m:" + k] for k in self.keys},
                "v": {k: self.b["v:" + k] for k in self.keys},
                "t": {k: self.b["t:" + k] for k in self.tpose},
                "step": int(self.step_no)}

    def release(self, keep_buffers=None):
        """Destroy this model's buffers, graph included.

        The graph's buffers are registered under their names on the device;
        they are removed from that table first, and only when the table still
        points at this graph's buffer (a later graph rebinds the name).
        wgpu-native keeps a buffer alive through the pipeline's bind-group
        cache until the buffer itself is destroyed -- measured 2026-12-03:
        122 MiB per 600-node model, 24 GB after 200 build-and-drop cycles.

        ``keep_buffers`` is the dict this model's owner carried out with
        :meth:`shared_buffers`; those weight and moment buffers belong to the
        chain, not to this model, and are left alone.
        """
        keep = set()
        for tag in ("w", "m", "v", "t"):
            keep |= {id(x) for x in (keep_buffers or {}).get(tag, {}).values()}
        if self.shared is not None:
            keep |= {id(x) for tag in ("w", "m", "v", "t")
                     for x in self.shared[tag].values()}
        for name, b in self.graph.b.items():
            if self.dev.names.get(name) is b:
                del self.dev.names[name]
        for b in self.b.values():
            if id(b) not in keep:
                b.destroy()
        self.b.clear()

    def stats(self):
        return self.read("stat", (3,))

    # -- small passes ----------------------------------------------------
    def _lin(self, cp, x, pre, out, m, cin, cout):
        dev = self.dev
        dev.gemm(cp, x, f"t:{pre}.weight", out, m, cout, cin, A=(cin, 1),
                 B=(cout, 1), scope=self.b)
        tot = m * cout
        g, s = dev.grid(tot)
        dev.dispatch(cp, "bias", [f"w:{pre}.bias", out], U(tot, cout, s), g,
                     scope=self.b)

    def _linb(self, cp, x, dy, pre, dx, m, cin, cout, acc=0):
        """dW, db, and (optionally) dX += for ``y = x W^T + b``."""
        dev = self.dev
        dev.gemm(cp, dy, x, f"g:{pre}.weight", cout, cin, m, A=(1, cout),
                 B=(cin, 1), scope=self.b)
        dev.dispatch(cp, "colsum", [dy, f"g:{pre}.bias"], U(m, cout), cout,
                     scope=self.b)
        if dx is not None:
            dev.gemm(cp, dy, f"w:{pre}.weight", dx, m, cin, cout,
                     A=(cout, 1), B=(cin, 1), acc=acc, scope=self.b)

    def _gn(self, cp, x, pre, out, c):
        """LayerNorm as GroupNorm(1, C): one group over the whole row."""
        self.dev.dispatch(cp, "sd_gn1d", [x, f"w:{pre}.weight",
                                          f"w:{pre}.bias", out],
                          U(self.n, 1, c), self.n, scope=self.b)

    def _gnb(self, cp, x, dy, pre, out, c):
        dev = self.dev
        dev.dispatch(cp, "sd_gnbdx", [x, dy, f"w:{pre}.weight", "lnstat", out],
                     U(self.n, 1, c), self.n, scope=self.b)
        dev.dispatch(cp, "sd_gnbp", [x, dy, "lnstat", "lnp1", "lnp2"],
                     U(self.n, 1, c), (self.n * c + 63) // 64, scope=self.b)
        dev.dispatch(cp, "colsum", ["lnp1", f"g:{pre}.weight"],
                     U(self.n, c), c, scope=self.b)
        dev.dispatch(cp, "colsum", ["lnp2", f"g:{pre}.bias"],
                     U(self.n, c), c, scope=self.b)

    def _act(self, cp, x, out, tot, code=0):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "act", [x, out], U(tot, code, s), g,
                          scope=self.b)

    def _actb(self, cp, pre, gbuf, tot, code=0):
        """G *= act'(pre) in place; ``pre`` doubles as the forward output."""
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "actg", [pre, pre, gbuf], U(tot, code, s), g,
                          scope=self.b)

    def _flat(self, cp, dst, src, tot):
        g, s = self.dev.grid(tot)
        self.dev.dispatch(cp, "vadd", [dst, src], U(tot, 0, s), g,
                          scope=self.b)

    # -- GAT layer -------------------------------------------------------
    def _gat_fwd(self, cp, x, i):
        key, cin, cout, _ = self.gats[i]
        dev, n, e = self.dev, self.n, self.e
        dev.gemm(cp, x, f"t:{key}.lin.weight", f"xp{i}", n, cout, cin,
                 A=(cin, 1), B=(cout, 1), scope=self.b)
        for nm in ("att_src", "att_dst"):
            dev.gemm(cp, f"xp{i}", f"w:{key}.{nm}",
                     f"us{i}" if nm == "att_src" else f"ud{i}", n, 1, cout,
                     A=(cout, 1), B=(1, 1), scope=self.b)
        gr = (e + 63) // 64
        dev.dispatch(cp, "score", [f"us{i}", f"ud{i}", "src", "dst", f"s{i}"],
                     U(e, 1), gr, scope=self.b)          # 1 = leaky_relu(0.2)
        dev.dispatch(cp, "mx", [f"s{i}", "sd", "ed", f"mx{i}"], U(n), n,
                     scope=self.b)
        dev.dispatch(cp, "exp", [f"s{i}", f"mx{i}", "dst", f"ex{i}"], U(e), gr,
                     scope=self.b)
        dev.dispatch(cp, "gsum", [f"ex{i}", "sd", "ed", "idx", f"den{i}"],
                     U(n, 0, 0), n, scope=self.b)
        dev.dispatch(cp, "att", [f"ex{i}", f"den{i}", "dst", f"att{i}"], U(e),
                     gr, scope=self.b)
        g, s = dev.grid(e)
        dev.dispatch(cp, "mul", [f"att{i}", f"mu{i}", f"batt{i}"],
                     U(e, s), g, scope=self.b)           # dropout's mask
        dev.dispatch(cp, "msg", [f"batt{i}", f"xp{i}", "src", "sd", "ed",
                                 f"out{i}"], U(n, cout), n, scope=self.b)
        return f"out{i}"

    def _gat_bwd(self, cp, dout, i, need_dx=True):
        """``vae.py`` GATConv backward; ``datt`` is cleared before the pass."""
        key, cin, cout, _ = self.gats[i]
        dev, n, e = self.dev, self.n, self.e
        gr = (e + 63) // 64
        dev.dispatch(cp, "datt", [dout, f"xp{i}", "src", "dst", f"datt{i}"],
                     U(e, cout), gr, scope=self.b)
        g, s = dev.grid(e)
        dev.dispatch(cp, "mul", [f"datt{i}", f"mu{i}", f"dattm{i}"],
                     U(e, s), g, scope=self.b)
        # dXP[src] += beta dOut[dst]; beta is the masked weight the forward used
        dev.dispatch(cp, "dxs", [f"batt{i}", dout, "ss", "es", "idx",
                                 "dst_s", f"dxp{i}"], U(n, cout), n,
                     scope=self.b)
        dev.dispatch(cp, "dden", [f"dattm{i}", f"att{i}", f"den{i}", "dst",
                                  "sd", "ed", f"dden{i}"], U(n), n,
                     scope=self.b)
        dev.dispatch(cp, "dukv", [f"dattm{i}", f"den{i}", f"dden{i}",
                                  f"ex{i}", f"s{i}", "dst", f"du{i}"],
                     U(e, 1), gr, scope=self.b)
        dev.dispatch(cp, "gsum", [f"du{i}", "sd", "ed", "idx", f"dud{i}"],
                     U(n, 0, 0), n, scope=self.b)
        dev.dispatch(cp, "gsum", [f"du{i}", "ss", "es", "idx", f"dus{i}"],
                     U(n, 1, 0), n, scope=self.b)
        for nm, d in (("att_src", f"dus{i}"), ("att_dst", f"dud{i}")):
            dev.gemm(cp, f"xp{i}", d, f"g:{key}.{nm}", cout, 1, n,
                     A=(1, cout), B=(1, 1), scope=self.b)
            dev.dispatch(cp, "rank1", [d, f"w:{key}.{nm}", f"dxp{i}"],
                         U(n, cout), n, scope=self.b)
        # dW = dXP^T @ X: the layer input is the *second* operand
        dev.gemm(cp, f"dxp{i}", self.gat_in[i], f"g:{key}.lin.weight", cout,
                 cin, n, A=(1, cout), B=(cin, 1), scope=self.b)
        if not need_dx:
            return None
        dev.gemm(cp, f"dxp{i}", f"w:{key}.lin.weight", f"dx{i}", n, cin,
                 cout, A=(cout, 1), B=(cin, 1), scope=self.b)
        return f"dx{i}"

    # -- the two attention blocks ---------------------------------------
    def _dense_fwd(self, cp, t, x):
        """`modules.SelfAttention` over the spots plus its three projections."""
        dev, n, L = self.dev, self.n, self.L
        pre = "encoder.0" if t == "E" else "decoder.0"
        for nm, buf in (("query_projection", "q"), ("key_projection", "k"),
                        ("value_projection", "v")):
            self._lin(cp, x, f"{pre}.attention.{nm}", buf + t, n, L, L)
        # scores[i,j] = q_i . k_j / sqrt(L); smaxb normalises down a column, so
        # the softmax input is the transpose.
        dev.gemm(cp, "q" + t, "k" + t, "sc" + t, n, n, L, A=(L, 1), B=(1, L),
                 scope=self.b)
        tot = n * n
        gr, gs = dev.grid(tot)
        dev.dispatch(cp, "sd_tr", ["sc" + t, "st" + t], U(tot, n, n, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "scale", ["st" + t, "s2" + t],
                     U(tot, fbits(1.0 / math.sqrt(L)), 0, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "smaxb", ["s2" + t, "ot" + t], U(n, n), n,
                     scope=self.b)
        dev.gemm(cp, "ot" + t, "v" + t, "att" + t, n, L, n, A=(1, n),
                 B=(L, 1), scope=self.b)

    def _dense_bwd(self, cp, t, dy, xin):
        """Backward of ``_dense_fwd``; returns dX, accumultating the weights."""
        dev, n, L = self.dev, self.n, self.L
        pre = "encoder.0" if t == "E" else "decoder.0"
        tot = n * n
        gr, gs = dev.grid(tot)
        dev.gemm(cp, "ot" + t, dy, "dv" + t, n, L, n, A=(n, 1), B=(L, 1),
                 scope=self.b)
        dev.gemm(cp, "v" + t, dy, "st" + t, n, n, L, A=(L, 1), B=(1, L),
                 scope=self.b)
        dev.dispatch(cp, "smaxbb", ["ot" + t, "st" + t, "sc" + t], U(n, n), n,
                     scope=self.b)
        dev.dispatch(cp, "sd_tr", ["sc" + t, "st" + t], U(tot, n, n, gs), gr,
                     scope=self.b)
        dev.dispatch(cp, "scale", ["st" + t, "s2" + t],
                     U(tot, fbits(1.0 / math.sqrt(L)), 0, gs), gr,
                     scope=self.b)
        dev.gemm(cp, "s2" + t, "k" + t, "dq" + t, n, L, n, A=(n, 1),
                 B=(L, 1), scope=self.b)
        dev.gemm(cp, "s2" + t, "q" + t, "dk" + t, n, L, n, A=(1, n),
                 B=(L, 1), scope=self.b)
        self._linb(cp, xin, "dq" + t, pre + ".attention.query_projection",
                   "dxa" + t, n, L, L, acc=0)
        self._linb(cp, xin, "dk" + t, pre + ".attention.key_projection",
                   "dxa" + t, n, L, L, acc=1)
        self._linb(cp, xin, "dv" + t, pre + ".attention.value_projection",
                   "dxa" + t, n, L, L, acc=1)
        return "dxa" + t

    def _enc_fwd(self, cp, x):
        """`EncoderAttnBlock` (modules.py:123-147)."""
        n, L, F = self.n, self.L, self.F
        pre = "encoder.0"
        self._lin(cp, x, pre + ".lin_proj", "lpE", n, L, L)
        self._dense_fwd(cp, "E", "lpE")
        tot = n * L
        self._flat(cp, "attE", "lpE", tot)              # r1 = x + attended
        self._gn(cp, "attE", pre + ".norm1", "n1E", L)
        self._lin(cp, "n1E", pre + ".feed_forward.0", "ffpE", n, L, F)
        self._act(cp, "ffpE", "ffhE", n * F)
        self._lin(cp, "ffhE", pre + ".feed_forward.2", "ffE", n, F, L)
        self._flat(cp, "ffE", "n1E", tot)               # r2 = n1 + ff
        self._gn(cp, "ffE", pre + ".norm2", "n2E", L)
        return "n2E"

    def _enc_bwd(self, cp, dout):
        n, L, F = self.n, self.L, self.F
        pre = "encoder.0"
        tot = n * L
        self._gnb(cp, "ffE", dout, pre + ".norm2", "dn2E", L)
        self._linb(cp, "ffhE", "dn2E", pre + ".feed_forward.2", "dpreE",
                   n, F, L)
        self._actb(cp, "ffpE", "dpreE", n * F)
        self._linb(cp, "n1E", "dpreE", pre + ".feed_forward.0", "dn1E",
                   n, L, F)
        self._flat(cp, "dn1E", "dn2E", tot)             # dn1 = dr2 + FF path
        self._gnb(cp, "attE", "dn1E", pre + ".norm1", "dr1E", L)
        self._dense_bwd(cp, "E", "dr1E", "lpE")
        # r1 = lin_proj(x) + attention(lin_proj(x)): the gradient on the
        # projection's output is the residual's plus the three projections'
        self._flat(cp, "dxaE", "dr1E", tot)
        self._linb(cp, self.block_in["E"], "dxaE", pre + ".lin_proj",
                   "dhinE", n, L, L)
        return "dhinE"

    def _dec_fwd(self, cp, x):
        """`DecoderAttnBlock` (modules.py:150-181) -- attention acts on the
        block input, and the projection is the last thing in the block."""
        n, L, F = self.n, self.L, self.F
        pre = "decoder.0"
        self._dense_fwd(cp, "D", x)
        tot = n * L
        self._flat(cp, "attD", x, tot)
        self._gn(cp, "attD", pre + ".norm1", "n1D", L)
        self._lin(cp, "n1D", pre + ".feed_forward.0", "ffpD", n, L, F)
        self._act(cp, "ffpD", "ffhD", n * F)
        self._lin(cp, "ffhD", pre + ".feed_forward.2", "ffD", n, F, L)
        self._flat(cp, "ffD", "n1D", tot)
        self._gn(cp, "ffD", pre + ".norm2", "n2D", L)
        self._lin(cp, "n2D", pre + ".lin_proj", "outD", n, L, L)
        return "outD"

    def _dec_bwd(self, cp, dout):
        n, L, F = self.n, self.L, self.F
        pre = "decoder.0"
        tot = n * L
        self._linb(cp, "n2D", dout, pre + ".lin_proj", "dn2D", n, L, L)
        self._gnb(cp, "ffD", "dn2D", pre + ".norm2", "dn1D", L)
        self._linb(cp, "ffhD", "dn1D", pre + ".feed_forward.2", "dpreD",
                   n, F, L)
        self._actb(cp, "ffpD", "dpreD", n * F)
        self._linb(cp, "n1D", "dpreD", pre + ".feed_forward.0", "dn1bD",
                   n, L, F)
        self._flat(cp, "dn1bD", "dn1D", tot)
        self._gnb(cp, "attD", "dn1bD", pre + ".norm1", "dr1D", L)
        self._dense_bwd(cp, "D", "dr1D", self.block_in["D"])
        self._flat(cp, "dxaD", "dr1D", tot)             # residual
        return "dxaD"

    # -- the step --------------------------------------------------------
    def forward_layers(self, cp):
        h = "x"
        self.gat_in[0] = h
        h = self._gat_fwd(cp, h, 0)
        self.gat_in[1] = h
        h = self._gat_fwd(cp, h, 1)                     # hidden_state
        self.block_in["E"] = h
        h = self._enc_fwd(cp, h)
        self.block_in["D"] = h
        h = self._dec_fwd(cp, h)
        self.gat_in[2] = h
        h = self._gat_fwd(cp, h, 2)
        self.gat_in[3] = h
        h = self._gat_fwd(cp, h, 3)                     # recon
        nl = self.n * self.G
        self.dev.dispatch(cp, "mse", [h, "x", "drec", "ploss"],
                          U(nl, fbits(2.0 / nl), self.PLOSS * 64), self.PLOSS,
                          scope=self.b)

    def backward(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        for i in range(4):
            enc.clear_buffer(self.b[f"datt{i}"], 0, self.e * 4)
        cp = enc.begin_compute_pass()
        d = self._gat_bwd(cp, "drec", 3)
        d = self._gat_bwd(cp, d, 2)
        d = self._dec_bwd(cp, d)
        d = self._enc_bwd(cp, d)
        d = self._gat_bwd(cp, d, 1)
        self._gat_bwd(cp, d, 0, need_dx=False)
        cp.end()
        dev.submit(enc)

    def reduce(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for i, k in enumerate(self.keys):
            dev.dispatch(cp, "sd_sq1", [f"g:{k}", "gpart"],
                         U(self.size[k], i), 1, scope=self.b)
        dev.dispatch(cp, "sd_final", ["ploss", "gpart", "stat"],
                     U(self.PLOSS, fbits(self.max_norm), len(self.keys),
                       self.n * self.G), 1, scope=self.b)
        cp.end()
        dev.submit(enc)

    def apply(self):
        dev = self.dev
        self.step_no += 1
        c1 = 1.0 - 0.9 ** self.step_no
        c2 = 1.0 - 0.999 ** self.step_no
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for k in self.keys:
            ln = self.size[k]
            dev.dispatch(cp, "sd_adamw",
                         [f"w:{k}", f"m:{k}", f"v:{k}", f"g:{k}", "stat"],
                         U(ln, fbits(self.lr), fbits(self.wd), fbits(c1),
                           fbits(c2)), (ln + 63) // 64, scope=self.b)
        for k in self.tpose:
            s = self.shape[k]
            n = s[0] * s[1]
            g, st = dev.grid(n)
            dev.dispatch(cp, "sd_tr", [f"w:{k}", f"t:{k}"],
                         U(n, s[0], s[1], st), g, scope=self.b)
        cp.end()
        dev.submit(enc)

    def forward(self, x, masks=None):
        """One forward submit; leaves the activations for ``backward``."""
        self.set_input(x)
        self.set_masks(masks)
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.forward_layers(cp)
        cp.end()
        dev.submit(enc)

    def run(self, x, masks=None):
        """``get_recon``'s model call: forward, then latent and reconstruction."""
        self.forward(x, masks)
        return self.latent(), self.recon()

    def decode_layers(self, cp):
        """The decoder-only half of ``forward``, from the latent."""
        h = self._dec_fwd(cp, "z")
        self.block_in["D"] = "z"
        self.gat_in[2] = h
        h = self._gat_fwd(cp, h, 2)
        self.gat_in[3] = h
        return self._gat_fwd(cp, h, 3)

    def decode(self, z):
        """``SpaAE.decode`` (vae.py:53-62): a latent back to counts.

        ``pipeline.simulate`` ends with this call (``pipeline.py:603``), so it
        is the last arrow of the product path. Upstream's ``no_grad=True``
        default also calls ``self.eval()``, so dropout is off here whatever the
        last training step left behind -- which is why the masks go back to
        ones.
        """
        self.set_masks(None)
        self.dev.queue.write_buffer(
            self.b["z"], 0, np.ascontiguousarray(z, np.float32).tobytes())
        dev = self.dev
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        self.decode_layers(cp)
        cp.end()
        dev.submit(enc)
        return self.recon()

    def train_step(self, x, masks=None):
        """One batch of ``train_autoencoder``: forward, backward, clip, AdamW."""
        self.forward(x, masks)
        self.backward()
        self.reduce()
        out = self.stats()
        self.apply()
        return out
