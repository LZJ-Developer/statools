"""stadiffuser's acceptance test: the sampler and the denoiser it calls, against
a float64 numpy reference written from the vendored source.

What is compared, and why in these groups
-----------------------------------------
The pipeline under test is ``pipeline.simulate`` (lines 556-586): x ~ N(0,1) at
(n, 32), and for each timestep ``eps = denoiser(x, t, coord)`` then
``x = scheduler.step(eps, t, x)``. A diff test of the composition alone would
have a bar set by whatever loses most precision anywhere in it, so the pieces
are measured both separately and together:

* **emb** -- ``GaussianFourierProjection`` on the raw timestep, added to
  ``SpatialEncoding``'s gather and broadcast to (n, 16, 32). Compared at t=999
  (a ~3000 radian argument) and at t=0 (argument 0). The bar is 32x the value
  this reference's own float32 evaluation loses, and the line also prints the
  torch-style float32 *argument*'s own deviation (8.1e-5 at t=999): this port
  reduces the angle in float64 on the host and hands the kernel a small one,
  which is why its error is 1e-7 and not 1e-4. That is a precision choice, not
  a different function, and the number is printed so a reader can disagree.
* **the denoiser** -- ``SpaUNet1DModel.forward``, with ``emb`` injected from the
  host so the row is not dominated by the embedding's cosine. This is the tight
  bar of the check (5.0e-7 for a float32 evaluation of this network), and it is
  what catches the network's
  own traps: the 16 timestep channels *concatenated* (not added) to the single
  latent channel, ``is_last`` on the final ResConvBlock (no trailing GN/GELU),
  GroupNorm with one group and affine gamma/beta, the pre-norm attention
  residual with 1/sqrt(sqrt(d_head)) on both q and k, reflect padding in the
  cubic down/upsample, and the bias-free 1x1 conv_skip.
* **the sampler step** -- ``DDPMScheduler.step`` with x, eps and z all injected,
  at nine (t, prev_t) pairs covering both a bare scheduler (prev_t = t-1) and
  ``set_timesteps(4)`` (prev_t = t-250, timesteps [750, 500, 250, 0]), and at
  t=0 where ``alpha_prod_t_prev`` is scheduler.one and no noise is added. The
  three outputs are the predicted x_0 before and after the [-1,1] clip and
  x_{t-1}: ``clip_sample=True`` is the single most likely silent omission.
* **the chain** -- the same loop as ``simulate``, 5 steps for the bare scheduler
  and 4 for ``set_timesteps(4)``, each step's emb, denoiser, step run in one
  command encoder so x stays resident, against a reference that runs the whole
  chain in one dtype. These rows are the only witness that x_{t-1} actually
  becomes x_t: a loop that recomputes from the initial x matches at step 1 and
  drifts to 5e-2 by step 2 (measured, when this port had exactly that bug).

* **the training step** -- ``pipeline.train_denoiser``'s batch
  (``pipeline.py:466-482``): a per-spot timestep, ``add_noise``, the same
  denoiser, ``F.mse_loss`` against the injected noise, the backward and
  ``AdamW`` steps. The reference recomputes all of that in float64 from the
  upstream formulae (its own q-sample, its own analytic backward for every
  block, its own ``AdamW`` carrying its own moments), and compares the noised
  latent, the prediction, the loss, all 316 parameter gradients and two
  updates' parameter deltas -- the second is the first that uses the
  optimiser's moments, since the first from zero moments is only
  ``-lr sign(g)``. A gradient tensor whose true value is zero (the key bias is
  exactly that, softmax being shift invariant) is compared against an absolute
  scale of 1e-6 of the largest gradient instead of its own 1e-20 maximum, which
  would measure the reference's roundoff. The timesteps and the noise are drawn
  once here and handed to both sides, for the same reason as z above; the last
  row is not a diff at all -- a fresh model runs 30 batches and the loss has to
  fall, because a step can match the reference and still not train.

Every bar is 32x the floor measured by recomputing the reference in float32,
never below 2e-6, and the reference shares no code with the port: it is written
from ``models.py``/``unet_1d_blocks.py``/``scheduling_ddpm.py``/``modules.py``
as the formulae read there, including its own ``alphas_cumprod``, timestep list,
step coefficients, cubic taps and spatial-encoding table. Six rows at the top
compare the port's copies of those against this file's, because a shared table
is invisible to a diff test -- that row is how the port's cubic taps were found
written without their signs, which every other row had happily agreed with. The noise z is drawn once in numpy and handed to
both sides -- torch's generator is not reproducible across implementations, so
an injected draw is the only contract a port can state.

No wall clock is measured anywhere (the machine is shared); a raised exception
or an empty output is a FAIL, and the last line is the verdict.
"""
import math
from types import SimpleNamespace

import numpy as np

from statools.kernels.core import Device
from statools.kernels.stadiffuser import CUBIC, LAT, Simulate, Train, init_weights
from statools.kernels.stadiffuser import prev_timestep as port_prev
from statools.kernels.stadiffuser import schedule as port_schedule
from statools.kernels.stadiffuser import set_timesteps as port_timesteps
from statools.kernels.stadiffuser import step_coeffs as port_coeffs

N = 40            # spots; the tracer's size

# The cubic resampling taps, from unet_1d_blocks.py:259-274's _kernels, written
# out here rather than imported: a check that reads the port's own constant
# cannot see a wrong constant.
CUBIC_SRC = (-0.01171875, -0.03515625, 0.11328125, 0.43359375,
             0.43359375, 0.11328125, -0.03515625, -0.01171875)


# ------------------------------------------------------------- the schedule
# scheduling_ddpm.py, written out: a check that calls the port's own schedule and
# coefficient helpers cannot see a wrong formula in them.
def ref_schedule(n_train=1000, beta_start=1e-4, beta_end=2e-2):
    return np.cumprod(1.0 - np.linspace(beta_start, beta_end, n_train))


def ref_timesteps(n, n_train=1000):
    """set_timesteps(n): step_ratio = 1000//n, descending."""
    ratio = n_train // n
    return [ratio * i for i in range(n - 1, -1, -1)]


def ref_prev(t, n=None, n_train=1000):
    return t - n_train // (n or n_train)


def ref_coeffs(ac, t, prev):
    """One step's constants: _get_variance + step, fixed_small, epsilon."""
    a = float(ac[t])
    ap = float(ac[prev]) if prev >= 0 else 1.0
    bp, bpp = 1.0 - a, 1.0 - ap
    ca, cb = a / ap, 1.0 - a / ap
    var = max((1.0 - ap) / (1.0 - a) * cb, 1e-20)
    return {"s1": math.sqrt(bp), "inv": 1.0 / math.sqrt(a),
            "c0": math.sqrt(ap) * cb / bp, "c1": math.sqrt(ca) * bpp / bp,
            "s2": math.sqrt(var) if t > 0 else 0.0, "noise": t > 0}


def pos_enc_table():
    """SpatialEncoding's (1000, 32) buffer, modules.py:11-42, in float64."""
    pe = np.zeros((1000, LAT))
    X = np.arange(1000, dtype=np.float64).reshape(-1, 1) / np.power(
        10000.0, np.arange(0, LAT, 2, dtype=np.float64) / LAT)
    pe[:, 0::2] = np.sin(X)
    pe[:, 1::2] = np.cos(X)
    return pe


PE = pos_enc_table()


# ---------------------------------------------------------------- reference
def _erf(x):
    """erf of a float-dtype array: exact in float64, correctly rounded in f32."""
    flat = [math.erf(v) for v in x.ravel().astype(np.float64).tolist()]
    return np.array(flat, np.float64).reshape(x.shape).astype(x.dtype)


def r_gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def r_conv(x, w, b):
    """5-tap Conv1d, zero pad 2, on (n, L, Cin); w is torch's (Cout, Cin, 5)."""
    n, ln, _ = x.shape
    xp = np.pad(x, ((0, 0), (2, 2), (0, 0)))
    out = np.zeros((n, ln, w.shape[0]), x.dtype)
    for j in range(5):
        out += np.einsum("nlc,oc->nlo", xp[:, j:j + ln, :], w[:, :, j])
    return out + b


def r_conv1x1(x, w):
    """nn.Conv1d(k=1, bias=False) as the einsum torch's Linear uses, no bias."""
    return np.einsum("nlc,oc->nlo", x, w[:, :, 0])


def r_linear(x, w, b):
    return np.einsum("nlc,oc->nlo", x, w) + b


def r_gn(x, g, b):
    """GroupNorm(1, C), affine, eps 1e-5, biased variance over C*L."""
    mean = x.mean(axis=(1, 2), keepdims=True)
    var = ((x - mean) ** 2).mean(axis=(1, 2), keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * g + b


def r_res(x, W, p, last=False):
    r = r_conv1x1(x, W[p + ".conv_skip.weight"]) if p + ".conv_skip.weight" in W else x
    h = r_conv(x, W[p + ".conv_1.weight"], W[p + ".conv_1.bias"])
    h = r_gn(h, W[p + ".group_norm_1.weight"], W[p + ".group_norm_1.bias"])
    h = r_gelu(h)
    h = r_conv(h, W[p + ".conv_2.weight"], W[p + ".conv_2.bias"])
    if not last:
        h = r_gelu(r_gn(h, W[p + ".group_norm_2.weight"],
                        W[p + ".group_norm_2.bias"]))
    return h + r


def r_attn(x, W, p, nhead):
    n, ln, c = x.shape
    d = c // nhead
    h = r_gn(x, W[p + ".group_norm.weight"], W[p + ".group_norm.bias"])
    q = r_linear(h, W[p + ".query.weight"], W[p + ".query.bias"])
    k = r_linear(h, W[p + ".key.weight"], W[p + ".key.bias"])
    v = r_linear(h, W[p + ".value.weight"], W[p + ".value.bias"])
    q = q.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    k = k.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    v = v.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    sc = 1.0 / math.sqrt(math.sqrt(d))
    s = (q * sc) @ np.swapaxes(k * sc, -1, -2)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    pr = e / e.sum(axis=-1, keepdims=True)
    y = (pr @ v).transpose(0, 2, 1, 3).reshape(n, ln, c)
    return r_linear(y, W[p + ".proj_attn.weight"], W[p + ".proj_attn.bias"]) + x


def r_down(x):
    """Downsample1d("cubic"): reflect pad 3, depthwise stride-2 conv, k=8."""
    n, ln, c = x.shape
    p = np.pad(x, ((0, 0), (3, 3), (0, 0)), mode="reflect")
    out = np.zeros((n, ln // 2, c), x.dtype)
    for j in range(8):
        out += p[:, j:j + 2 * (ln // 2):2, :] * np.asarray(CUBIC_SRC[j], x.dtype)
    return out


def r_up(x):
    """Upsample1d("cubic"): reflect pad 2, conv_transpose1d stride 2 pad 7."""
    n, ln, c = x.shape
    p = np.pad(x, ((0, 0), (2, 2), (0, 0)), mode="reflect")
    out = np.zeros((n, 2 * ln, c), x.dtype)
    for o in range(2 * ln):
        for j in range(8):
            t = o + 7 - j
            if t % 2 == 0 and 0 <= t // 2 < ln + 4:
                out[:, o, :] += p[:, t // 2, :] * np.asarray(
                    2 * CUBIC_SRC[j], x.dtype)
    return out


def r_forward(x, emb, W):
    """models.py:286-311's order. x is (n, L, 1), emb (n, L, 16) -> (n, L, 1)."""
    h = np.concatenate([x, emb], axis=2)
    d = []
    for i in range(3):
        h = r_res(h, W, f"down_blocks.0.resnets.{i}")
    d.append(h)
    h = r_down(h)
    for i in range(3):
        h = r_res(h, W, f"down_blocks.1.resnets.{i}")
    d.append(h)
    h = r_down(h)
    for i in range(3):
        h = r_res(h, W, f"down_blocks.2.resnets.{i}")
        h = r_attn(h, W, f"down_blocks.2.attentions.{i}", 64 // 32)
    d.append(h)
    h = r_down(h)
    for i in range(6):
        h = r_res(h, W, f"mid_block.resnets.{i}")
        h = r_attn(h, W, f"mid_block.attentions.{i}", 2)
    h = r_up(h)
    h = np.concatenate([h, d.pop()], axis=2)
    for i in range(3):
        h = r_res(h, W, f"up_blocks.0.resnets.{i}")
        h = r_attn(h, W, f"up_blocks.0.attentions.{i}", 1)
    h = r_up(h)
    h = np.concatenate([h, d.pop()], axis=2)
    for i in range(3):
        h = r_res(h, W, f"up_blocks.1.resnets.{i}")
    h = r_up(h)
    h = np.concatenate([h, d.pop()], axis=2)
    for i in range(3):
        h = r_res(h, W, f"up_blocks.2.resnets.{i}", last=(i == 2))
    return h


def r_spatial(coords, dt):
    pe = PE.astype(dt)
    n = coords.shape[0]
    out = np.zeros((n, LAT), dt)
    out[:, :16] = pe[coords[:, 0], :16]
    out[:, 16:] = pe[coords[:, 1], 16:]
    return out


def r_spatial3(coords, dt):
    """``modules.SpatialEncoding3D(concat=False)``: 10/10/12 from column 0.

    Each axis reads the table's *first* columns (``pos_enc[:, idx, :dim]``)
    and the three blocks are concatenated along the channel axis.
    """
    pe = PE.astype(dt)
    n = coords.shape[0]
    r, c = LAT // 3, LAT // 3
    z = LAT - 2 * r
    out = np.zeros((n, LAT), dt)
    out[:, :r] = pe[coords[:, 0], :r]
    out[:, r:r + c] = pe[coords[:, 1], :c]
    out[:, r + c:] = pe[coords[:, 2], :z]
    return out


def r_arg(t, w):
    """The exact argument of GaussianFourierProjection, reduced to [-pi, pi]."""
    a = np.mod(np.asarray(w, np.float64) * float(t) * 2 * math.pi, 2 * math.pi)
    return np.where(a > math.pi, a - 2 * math.pi, a)


def r_emb(t, W, coords, dt):
    """(n, L, 16): SpatialEncoding (n, 1, L) broadcast + fourier (n, 16) broadcast."""
    a = r_arg(t, W["time_proj.weight"]).astype(dt)
    f = np.concatenate([np.cos(a), np.sin(a)])
    return r_spatial(coords, dt)[:, :, None] + f[None, None, :]


def r_emb_torch_arg(t, W, coords, dt):
    """The same embedding with torch's own float32 argument (no reduction)."""
    a = (np.asarray(W["time_proj.weight"], np.float64) * float(t)
         * 2 * math.pi).astype(dt)
    f = np.concatenate([np.cos(a), np.sin(a)])
    return r_spatial(coords, dt)[:, :, None] + f[None, None, :]


def r_step(x, eps, z, co, dt):
    """DDPMScheduler.step: predicted x_0 (raw, clipped), then x_{t-1}."""
    s1, inv = dt(co["s1"]), dt(co["inv"])
    c0, c1, s2 = dt(co["c0"]), dt(co["c1"]), dt(co["s2"])
    px0 = (x - s1 * eps) * inv
    pxc = np.clip(px0, dt(-1.0), dt(1.0))
    out = c0 * pxc + c1 * x
    if co["noise"]:
        out = out + s2 * z
    return px0, pxc, out


# ------------------------------------------------------- training reference
# pipeline.train_denoiser (pipeline.py:466-482), written out: one timestep per
# spot, DDPMScheduler.add_noise, the same network, F.mse_loss(noise_pred,
# noise), backward, clip_grad_norm_(5), AdamW(lr, weight_decay).
AC = ref_schedule()


def r_arg_rows(ts, w):
    """GaussianFourierProjection's argument per spot, reduced to [-pi, pi]."""
    a = np.mod(np.asarray(w, np.float64)[None, :]
               * np.asarray(ts, np.float64)[:, None] * 2 * math.pi, 2 * math.pi)
    return np.where(a > math.pi, a - 2 * math.pi, a)


def r_emb_rows(ts, W, coords, dt):
    """(n, L, 16): spatial encoding + a per-spot [cos | sin] time embedding."""
    a = r_arg_rows(ts, W["time_proj.weight"]).astype(dt)
    f = np.concatenate([np.cos(a), np.sin(a)], axis=1)
    return r_spatial(coords, dt)[:, :, None] + f[:, None, :]


def r_qsample(x0, eps, ts, dt):
    """DDPMScheduler.add_noise with one timestep per row."""
    a = AC[np.asarray(ts)].astype(dt)
    return (np.sqrt(a)[:, None, None] * x0
            + np.sqrt(dt(1.0) - a)[:, None, None] * eps)


def r_res_t(x, W, p, T, last=False):
    """ResConvBlock forward, keeping what its backward needs."""
    r = (r_conv1x1(x, W[p + ".conv_skip.weight"])
         if p + ".conv_skip.weight" in W else x)
    a1 = r_conv(x, W[p + ".conv_1.weight"], W[p + ".conv_1.bias"])
    a2 = r_gn(a1, W[p + ".group_norm_1.weight"], W[p + ".group_norm_1.bias"])
    a3 = r_gelu(a2)
    a4 = r_conv(a3, W[p + ".conv_2.weight"], W[p + ".conv_2.bias"])
    if last:
        h, a5 = a4, None
    else:
        a5 = r_gn(a4, W[p + ".group_norm_2.weight"], W[p + ".group_norm_2.bias"])
        h = r_gelu(a5)
    T[p] = (x, a1, a2, a3, a4, a5)
    return h + r


def r_attn_t(x, W, p, T, nhead):
    """SelfAttention1d forward, keeping what its backward needs."""
    n, ln, c = x.shape
    d = c // nhead
    h = r_gn(x, W[p + ".group_norm.weight"], W[p + ".group_norm.bias"])
    q = r_linear(h, W[p + ".query.weight"], W[p + ".query.bias"])
    k = r_linear(h, W[p + ".key.weight"], W[p + ".key.bias"])
    v = r_linear(h, W[p + ".value.weight"], W[p + ".value.bias"])
    qq = q.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    kk = k.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    vv = v.reshape(n, ln, nhead, d).transpose(0, 2, 1, 3)
    sc = 1.0 / math.sqrt(math.sqrt(d))
    s = (qq * sc) @ np.swapaxes(kk * sc, -1, -2)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    pr = e / e.sum(axis=-1, keepdims=True)
    y = (pr @ vv).transpose(0, 2, 1, 3).reshape(n, ln, c)
    out = r_linear(y, W[p + ".proj_attn.weight"], W[p + ".proj_attn.bias"])
    T[p] = (x, h, y)
    return out + x


# -- backward, block by block ------------------------------------------------
def b_conv(dy, x, w):
    """5-tap Conv1d, zero pad 2: dX, dW, dB."""
    ln = x.shape[1]
    xp = np.pad(x, ((0, 0), (2, 2), (0, 0)))
    dw = np.zeros_like(w)
    for j in range(5):
        dw[:, :, j] = np.einsum("nlo,nlc->oc", dy, xp[:, j:j + ln, :])
    db = dy.sum(axis=(0, 1))
    dyp = np.pad(dy, ((0, 0), (2, 2), (0, 0)))
    dx = np.zeros_like(x)
    for j in range(5):
        dx += np.einsum("nlo,oc->nlc", dyp[:, 4 - j:4 - j + ln, :], w[:, :, j])
    return dx, dw, db


def b_conv1x1(dy, x, w):
    """The bias-free 1x1 conv_skip: dX, dW."""
    dw = np.einsum("nlo,nlc->oc", dy, x)[:, :, None]
    return np.einsum("nlo,oc->nlc", dy, w[:, :, 0]), dw


def b_gn(dy, x, g):
    """GroupNorm(1, C) backward."""
    mean = x.mean(axis=(1, 2), keepdims=True)
    var = ((x - mean) ** 2).mean(axis=(1, 2), keepdims=True)
    inv = 1.0 / np.sqrt(var + 1e-5)
    xh = (x - mean) * inv
    dg = (dy * xh).sum(axis=(0, 1))
    db = dy.sum(axis=(0, 1))
    gd = g * dy
    dx = inv * (gd - gd.mean(axis=(1, 2), keepdims=True)
                - xh * (gd * xh).mean(axis=(1, 2), keepdims=True))
    return dx, dg, db


def b_gelu(dy, x):
    """nn.GELU's derivative, the exact erf form."""
    return dy * (0.5 * (1.0 + _erf(x / math.sqrt(2.0)))
                 + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi))


def b_lin(dy, x, w):
    """Linear: dX, dW, dB."""
    return (np.einsum("nlo,oc->nlc", dy, w),
            np.einsum("nlo,nlc->oc", dy, x), dy.sum(axis=(0, 1)))


def b_res(dout, T, W, p, G, last=False):
    x, a1, a2, a3, a4, a5 = T[p]
    if last:
        d = dout
    else:
        d = b_gelu(dout, a5)
        d, G[p + ".group_norm_2.weight"], G[p + ".group_norm_2.bias"] = b_gn(
            d, a4, W[p + ".group_norm_2.weight"])
    d, G[p + ".conv_2.weight"], G[p + ".conv_2.bias"] = b_conv(
        d, a3, W[p + ".conv_2.weight"])
    d = b_gelu(d, a2)
    d, G[p + ".group_norm_1.weight"], G[p + ".group_norm_1.bias"] = b_gn(
        d, a1, W[p + ".group_norm_1.weight"])
    d, G[p + ".conv_1.weight"], G[p + ".conv_1.bias"] = b_conv(
        d, x, W[p + ".conv_1.weight"])
    if p + ".conv_skip.weight" in W:
        ds, G[p + ".conv_skip.weight"] = b_conv1x1(
            dout, x, W[p + ".conv_skip.weight"])
        return d + ds
    return d + dout


def b_attn(dout, T, W, p, G, nhead):
    """SelfAttention1d backward: proj, q/k/v, the pre-norm residual."""
    x, h, y = T[p]
    c = x.shape[2]
    d = c // nhead
    sc = 1.0 / math.sqrt(math.sqrt(d))
    dyq, G[p + ".proj_attn.weight"], G[p + ".proj_attn.bias"] = b_lin(
        dout, y, W[p + ".proj_attn.weight"])
    dq = np.zeros_like(x)
    dk = np.zeros_like(x)
    dv = np.zeros_like(x)
    q = r_linear(h, W[p + ".query.weight"], W[p + ".query.bias"])
    k = r_linear(h, W[p + ".key.weight"], W[p + ".key.bias"])
    v = r_linear(h, W[p + ".value.weight"], W[p + ".value.bias"])
    for hh in range(nhead):
        sl = slice(hh * d, (hh + 1) * d)
        qh = q[:, :, sl]
        kh = k[:, :, sl]
        vh = v[:, :, sl]
        dyh = dyq[:, :, sl]
        s = (qh * sc) @ np.swapaxes(kh * sc, -1, -2)
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s)
        pr = e / e.sum(axis=-1, keepdims=True)
        dp = dyh @ np.swapaxes(vh, -1, -2)
        dsm = pr * (dp - (dp * pr).sum(axis=-1, keepdims=True))
        dq[:, :, sl] = sc * sc * (dsm @ kh)
        dk[:, :, sl] = sc * sc * (np.swapaxes(dsm, -1, -2) @ qh)
        dv[:, :, sl] = np.swapaxes(pr, -1, -2) @ dyh
    dh = 0.0
    for nm, gg in (("query", dq), ("key", dk), ("value", dv)):
        dx, G[p + f".{nm}.weight"], G[p + f".{nm}.bias"] = b_lin(
            gg, h, W[p + f".{nm}.weight"])
        dh = dx if nm == "query" else dh + dx
    dx, G[p + ".group_norm.weight"], G[p + ".group_norm.bias"] = b_gn(
        dh, x, W[p + ".group_norm.weight"])
    return dx + dout


def b_down(dy):
    """Downsample1d backward: gather every tap that reflect-maps onto m."""
    n, lo, c = dy.shape
    ln = 2 * lo
    dx = np.zeros((n, ln, c), dy.dtype)
    for o in range(lo):
        for j in range(8):
            q = 2 * o + j - 3
            if q < 0:
                q = -q
            if q >= ln:
                q = 2 * ln - 2 - q
            dx[:, q, :] += dy[:, o, :] * np.asarray(CUBIC_SRC[j], dy.dtype)
    return dx


def b_up(dy, ln):
    """Upsample1d backward, over the same reflect-padded taps the forward read."""
    n, lout, c = dy.shape
    dx = np.zeros((n, ln, c), dy.dtype)
    for o in range(lout):
        for j in range(8):
            t = o + 7 - j
            if t % 2 == 0 and 0 <= t // 2 < ln + 4:
                q = t // 2 - 2
                if q < 0:
                    q = -q
                if q >= ln:
                    q = 2 * ln - 2 - q
                dx[:, q, :] += dy[:, o, :] * np.asarray(2 * CUBIC_SRC[j], dy.dtype)
    return dx


def r_train(x0, eps, ts, W, coords, dt):
    """One training batch in float64: q-sample, forward, loss, every gradient."""
    xt = r_qsample(x0, eps, ts, dt)
    emb = r_emb_rows(ts, W, coords, dt)
    T = {}
    h = np.concatenate([xt, emb], axis=2)
    ds = []
    for i in range(3):
        h = r_res_t(h, W, f"down_blocks.0.resnets.{i}", T)
    ds.append(h)
    h = r_down(h)
    for i in range(3):
        h = r_res_t(h, W, f"down_blocks.1.resnets.{i}", T)
    ds.append(h)
    h = r_down(h)
    for i in range(3):
        h = r_res_t(h, W, f"down_blocks.2.resnets.{i}", T)
        h = r_attn_t(h, W, f"down_blocks.2.attentions.{i}", T, 2)
    ds.append(h)
    h = r_down(h)
    for i in range(6):
        h = r_res_t(h, W, f"mid_block.resnets.{i}", T)
        h = r_attn_t(h, W, f"mid_block.attentions.{i}", T, 2)
    h = r_up(h)
    h = np.concatenate([h, ds.pop()], axis=2)
    for i in range(3):
        h = r_res_t(h, W, f"up_blocks.0.resnets.{i}", T)
        h = r_attn_t(h, W, f"up_blocks.0.attentions.{i}", T, 1)
    h = r_up(h)
    h = np.concatenate([h, ds.pop()], axis=2)
    for i in range(3):
        h = r_res_t(h, W, f"up_blocks.1.resnets.{i}", T)
    h = r_up(h)
    h = np.concatenate([h, ds.pop()], axis=2)
    for i in range(3):
        h = r_res_t(h, W, f"up_blocks.2.resnets.{i}", T, last=(i == 2))
    pred = h
    loss = ((pred - eps) ** 2).mean()
    G = {}
    d = 2 * (pred - eps) / pred.size
    for i in (2, 1, 0):
        d = b_res(d, T, W, f"up_blocks.2.resnets.{i}", G, last=(i == 2))
    du2, dd0 = d[:, :, :32], d[:, :, 32:]
    d = b_up(du2, LAT // 2)
    for i in (2, 1, 0):
        d = b_res(d, T, W, f"up_blocks.1.resnets.{i}", G)
    du1, dd1 = d[:, :, :32], d[:, :, 32:]
    d = b_up(du1, LAT // 4)
    for i in (2, 1, 0):
        d = b_attn(d, T, W, f"up_blocks.0.attentions.{i}", G, 1)
        d = b_res(d, T, W, f"up_blocks.0.resnets.{i}", G)
    dmid, dd2 = d[:, :, :64], d[:, :, 64:]
    d = b_up(dmid, LAT // 8)
    for i in (5, 4, 3, 2, 1, 0):
        d = b_attn(d, T, W, f"mid_block.attentions.{i}", G, 2)
        d = b_res(d, T, W, f"mid_block.resnets.{i}", G)
    dd2 = dd2 + b_down(d)
    d = dd2
    for i in (2, 1, 0):
        d = b_attn(d, T, W, f"down_blocks.2.attentions.{i}", G, 2)
        d = b_res(d, T, W, f"down_blocks.2.resnets.{i}", G)
    dd1 = dd1 + b_down(d)
    d = dd1
    for i in (2, 1, 0):
        d = b_res(d, T, W, f"down_blocks.1.resnets.{i}", G)
    dd0 = dd0 + b_down(d)
    d = dd0
    for i in (2, 1, 0):
        d = b_res(d, T, W, f"down_blocks.0.resnets.{i}", G)
    return xt, pred, loss, G


def r_adamw(W, G, lr, wd, step, max_norm, dt=np.float64, state=None):
    """torch.optim.AdamW + clip_grad_norm_(max_norm), one step of a chain.

    ``state`` carries the first and second moments between steps (torch keeps
    them in the optimiser, so a step's update is not a function of the current
    gradient alone). ``dt`` is the dtype the arithmetic is done in; float32 is
    how the floor of the delta rows is measured, since an update of 1e-4 on a
    weight of 1e-1 loses most of its digits to the subtraction either way.
    """
    state = {} if state is None else state
    nrm = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                        for g in G.values()))
    clip = min(1.0, max_norm / (nrm + 1e-6))
    c1, c2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
    out, new = {}, {}
    for k, w in W.items():
        if k not in G:
            out[k] = w
            continue
        g = G[k].astype(dt) * dt(clip)
        m0, v0 = state.get(k, (0.0, 0.0))
        m = dt(0.9) * m0 + dt(0.1) * g
        v = dt(0.999) * v0 + dt(0.001) * g * g
        new[k] = (m, v)
        out[k] = (w.astype(dt) * (dt(1.0) - dt(lr * wd))
                  - (dt(lr) / dt(c1)) * (m / (np.sqrt(v / dt(c2)) + dt(1e-8))))
    return out, nrm, clip, new


# ------------------------------------------------------------------- rows
def relerr(got, want):
    s = float(np.abs(want).max())
    return 0.0 if s == 0.0 else float(np.abs(got - want).max()) / s


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0
        self.n = 0

    def add(self, label, got, want, floor_ref, note=""):
        d = relerr(got, want)
        floor = relerr(floor_ref, want)
        bar = bar_for(floor)
        self.worst = max(self.worst, d / bar)
        self.n += 1
        print(f"  {label:<34} {d:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if d < bar else 'FAIL'}{note}", flush=True)
        return d

    def claim(self, label, ok, note=""):
        self.worst = max(self.worst, 0.0 if ok else 1e9)
        self.n += 1
        print(f"  {label:<34} {'ok' if ok else 'FAIL'}{note}", flush=True)

    def group(self, label, got, want, floor, names, scale=0.0, note=""):
        """One row over several tensors: the worst one against its own bar.

        ``scale`` is an absolute floor under the relative denominator, in the
        units of the quantity: a tensor whose true gradient is zero -- the key
        bias is exactly that, softmax being shift invariant -- carries nothing
        but rounding noise, and dividing that noise by the tensor's own 1e-20
        maximum measures the reference's roundoff, not the port's. Tensors
        below ``scale`` are therefore compared against it instead.
        """
        def err(a, b):
            den = max(float(np.abs(b).max()), scale)
            return 0.0 if den == 0.0 else float(np.abs(a - b).max()) / den

        worst = (0.0, None, 0.0, 0.0)
        for k in names:
            d = err(got[k], want[k])
            b = bar_for(err(floor[k], want[k]))
            if d / b > worst[0]:
                worst = (d / b, k, d, b)
        ratio, k, d, b = worst
        self.worst = max(self.worst, ratio)
        self.n += 1
        print(f"  {label:<34} {d:9.2e}  bar {b:8.1e}  "
              f"{'ok' if ratio < 1.0 else 'FAIL'}  {len(names)} tensors"
              f"{note}  worst {k}", flush=True)


def check_conv_reductions(dev):
    """Odd spot counts, partial weight tiles, and both bias routes."""
    rng = np.random.RandomState(891)
    for n, length in [(17, 15), (16, 16), (243, 32)]:
        x = rng.randn(n, length, 3).astype(np.float32)
        dy = rng.randn(n, length, 5).astype(np.float32)
        w = np.zeros((5, 3, 5), np.float64)
        _, dw, db = b_conv(dy.astype(np.float64), x.astype(np.float64), w)
        scope = {"x": dev.up(x), "dy": dev.up(dy),
                 "dw": dev.buf(w.shape), "db": dev.buf(db.shape)}
        model = SimpleNamespace(dev=dev, b=scope, n=n)
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        Train._conv_dw(model, cp, "x", "dy", "dw", length, 3, 5)
        Train._conv_db(model, cp, "dy", "db", length, 5)
        cp.end()
        dev.submit(enc)
        for name, want in (("dw", dw), ("db", db)):
            got = dev.read(name, want.shape, scope)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-5 * np.max(np.abs(want)))


def main():
    dev = Device()
    print("adapter:", dev.adapter.info.get("device"))
    rng = np.random.RandomState(11)
    # One draw of the parameters, as float32 -- a checkpoint's values -- and the
    # reference reads the same bytes in float64. Drawing float64 parameters
    # independently would put the two sides 1e-8 apart in every weight, and the
    # Fourier argument (t * w * 2*pi) turns a 1e-8 weight difference into a
    # 1e-4 cosine difference at t=999.
    W32 = init_weights(rng, np.float32)
    W64 = {k: np.asarray(v, np.float64) for k, v in W32.items()}
    coords = rng.randint(0, LAT, (N, 2))
    ac = ref_schedule()
    R = Rows()

    print("-- the port's own constants and timestep rule, against this file")
    R.claim("pos_enc table == modules.py:11-42", np.array_equal(
        np.asarray(W32["pos_enc"], np.float32), PE.astype(np.float32)))
    R.claim("cubic taps == unet_1d_blocks:259-274", np.array_equal(
        np.asarray(CUBIC, np.float32), np.asarray(CUBIC_SRC, np.float32)))
    R.claim("port set_timesteps(4)", port_timesteps(4) == ref_timesteps(4),
            f"  {port_timesteps(4)}")
    R.claim("port previous_timestep",
            [port_prev(t) for t in (999, 0)] == [ref_prev(999), ref_prev(0)]
            and [port_prev(t, 4) for t in (750, 0)] == [ref_prev(750, 4),
                                                       ref_prev(0, 4)],
            f"  bare {ref_prev(999)}, set_timesteps(4) {ref_prev(750, 4)}")
    R.claim("port schedule == float64 ideal",
            float(np.abs(port_schedule() - ac).max() / ac.max()) < 1e-15)
    pairs = [(t, p) for t, p in zip([999, 0, 750], [-1, -1, 500], strict=True)]
    worst_co = 0.0
    for t, p in pairs:
        a, bb = port_coeffs(ac, t, p), ref_coeffs(ac, t, p)
        for k in ("s1", "inv", "c0", "c1", "s2"):
            worst_co = max(worst_co, abs(a[k] - bb[k]) / max(1e-30, abs(bb[k])))
    R.claim("port step coefficients", worst_co < 1e-15,
            f"  worst relative {worst_co:.1e} over 3 (t, prev_t)")

    sim = Simulate(dev, N, W32, coords)
    print(f"\n-- sampler (n={N}, L={LAT}, 1000-step DDPMScheduler, "
          f"in_channels=17/out_channels=1)\n")

    # 1a. the 3-D card: the same table, split 10/10/12 across x/y/z ---------
    coords3 = np.stack([coords[:, 0], coords[:, 1],
                        (coords[:, 0] // 7 + coords[:, 1] // 11) % 1000],
                       axis=1).astype(np.int64)
    sim3 = Simulate(dev, N, W32, coords3)
    R.add("spatial 3-D 10/10/12", sim3.read("spat", (N, LAT)),
          r_spatial3(coords3, np.float64), r_spatial3(coords3, np.float32))

    # 1. the embedding, at both ends of the timestep range -----------------
    for t in (999, 0):
        sim.emb(t)
        got = sim.read("emb", (N, LAT, 16))
        want = r_emb(t, W64, coords, np.float64)
        floor = r_emb(t, W64, coords, np.float32)
        torch_arg = r_emb_torch_arg(t, W32, coords, np.float32)
        d = R.add(f"emb t={t}", got, want, floor)
        print(f"  {'':<34} port {d:9.2e}   torch-style float32 argument "
              f"{relerr(torch_arg, want):9.2e}  (the reason the host reduces)",
              flush=True)

    # 2. the denoiser, emb injected so this row is the network's own noise --
    x0 = rng.standard_normal((N, LAT, 1)).astype(np.float32)
    emb0 = rng.uniform(-1, 1, (N, LAT, 16)).astype(np.float32)
    sim.set_x(x0)
    sim.set_emb(emb0)
    sim.denoise()
    eps_got = sim.read("eps", (N, LAT, 1))
    eps64 = r_forward(x0.astype(np.float64), emb0.astype(np.float64), W64)
    eps32 = r_forward(x0, emb0, W32)
    R.add("denoiser (40,1,32) eps", eps_got, eps64, eps32)

    # the embedding must reach the output: flip its sign and the eps must move
    sim.set_emb(-emb0)
    sim.denoise()
    eps_neg = sim.read("eps", (N, LAT, 1))
    R.claim("emb reaches eps", relerr(eps_neg, eps_got) > 1e-3,
            f"  |eps(emb) - eps(-emb)| = {relerr(eps_neg, eps_got):.2e} of eps")
    sim.set_emb(emb0)

    # 3. one scheduler step at each (t, prev_t) of both schedules ----------
    # small nonzero t included on purpose: step's current_beta_t = 1 - a/ap
    # cancels two nearly equal numbers there, so that is where the port's
    # float64 schedule is furthest from torch's float32 one (see schedule())
    ts_a = [999, 998, 997, 996, 10, 5, 1, 0]
    prevs_a = [ref_prev(t) for t in ts_a]
    ts_b = ref_timesteps(4)
    prevs_b = [ref_prev(t, 4) for t in ts_b]
    print(f"  bare schedule t={ts_a} prev={prevs_a}")
    print(f"  set_timesteps(4) t={ts_b} prev={prevs_b}")
    for t, prev in (list(zip(ts_a, prevs_a, strict=True))
                    + list(zip(ts_b, prevs_b, strict=True))):
        row_prev = None
        co = ref_coeffs(ac, t, prev)
        xs = rng.standard_normal((N, LAT, 1)).astype(np.float32)
        es = rng.standard_normal((N, LAT, 1)).astype(np.float32)
        zs = rng.standard_normal((N, LAT, 1)).astype(np.float32)
        sim.set_x(xs)
        dev.queue.write_buffer(sim.b["eps"], 0, es.tobytes())
        sim.step(t, prev, zs if co["noise"] else None)
        p0, p1, p2 = r_step(xs.astype(np.float64), es.astype(np.float64),
                            zs.astype(np.float64), co, np.float64)
        f0, f1, f2 = r_step(xs, es, zs, co, np.float32)
        for nm, want, fl in (("px0", p0, f0), ("px0c", p1, f1), ("prev", p2, f2)):
            got = sim.read(nm, (N, LAT, 1))
            row_prev = got if nm == "prev" else row_prev
            R.add(f"{nm:<5} t={t:<4} prev={prev:<4}", got, want, fl)
        if t == 0:
            # The last step must not read z at all: the same step with a
            # violent noise draw must leave every bit of x_{t-1} alone.
            sim.set_x(xs)
            sim.step(0, prev, 1e3 * zs)
            loud = sim.read("prev", (N, LAT, 1))
            R.claim("t=0 adds no noise", np.array_equal(loud, row_prev),
                    "  prev identical with z scaled 1e3")

    # 4. the chain: as many steps as simulate runs, in one pass each --------
    for name, ts, prevs in (("bare 5 steps", ts_a, prevs_a),
                            ("set_timesteps(4)", ts_b, prevs_b)):
        xs = rng.standard_normal((N, LAT, 1)).astype(np.float32)
        zs = [rng.standard_normal((N, LAT, 1)).astype(np.float32) for _ in ts]
        sim.set_x(xs)
        rec = sim.run(ts, prevs, zs)
        x64 = xs.astype(np.float64)
        x32 = xs.copy()
        for si, row in enumerate(rec):
            t, prev = row["t"], row["prev_t"]
            co = ref_coeffs(ac, t, prev)
            e64 = r_forward(x64, r_emb(t, W64, coords, np.float64), W64)
            e32 = r_forward(x32, r_emb(t, W32, coords, np.float32), W32)
            R.add(f"chain emb t={t}", row["emb"], r_emb(t, W64, coords, np.float64),
                  r_emb(t, W32, coords, np.float32))
            R.add(f"chain eps t={t}", row["eps"], e64, e32)
            p0, p1, p2 = r_step(x64, e64, zs[si].astype(np.float64), co, np.float64)
            f0, f1, f2 = r_step(x32, e32, zs[si], co, np.float32)
            R.add(f"chain px0 t={t}", row["px0"], p0, f0)
            R.add(f"chain prev t={t}", row["prev"], p2, f2)
            x64, x32 = p2, f2
        print(f"  {name:<34} {len(rec)} steps, x resident between them",
              flush=True)

    # 5. one training batch: q-sample, loss, every gradient, one AdamW step --
    print("\n-- training step (pipeline.py:466-482: per-spot timesteps, "
          "add_noise, mse, backward, AdamW)\n")
    rng_t = np.random.RandomState(29)
    x0 = rng_t.standard_normal((N, LAT, 1)).astype(np.float32)
    noise = rng_t.standard_normal((N, LAT, 1)).astype(np.float32)
    ts_all = rng_t.randint(0, 1000, N)
    # a spread rather than luck: the ends of the schedule, and a repeated t
    ts_all[:4] = (0, 999, 1, 500)
    tr = Train(dev, N, W32, coords)
    check_conv_reductions(dev)
    tr.forward_step(x0, noise, ts_all)
    tr.reduce()                       # stat[0] is the loss; the grads are zero

    xt64 = r_qsample(x0.astype(np.float64), noise.astype(np.float64), ts_all,
                     np.float64)
    xt32 = r_qsample(x0, noise, ts_all, np.float32)
    R.add("noised latent x_t", tr.read("x", (N, LAT, 1)), xt64, xt32)

    _, pred64, loss64, G64 = r_train(x0.astype(np.float64),
                                     noise.astype(np.float64), ts_all, W64,
                                     coords, np.float64)
    _, pred32, loss32, G32 = r_train(x0, noise, ts_all, W32, coords, np.float32)
    R.add("denoiser eps (trained path)", tr.read("eps", (N, LAT, 1)), pred64,
          pred32)
    R.add("F.mse_loss(pred, noise)", tr.read("stat", (3,))[:1],
          np.array([loss64]), np.array([loss32]))

    tr.backward()
    gdev = tr.grads()
    keys = tr.keys
    print(f"  {len(keys)} parameter tensors, {sum(tr.size.values())} "
          f"parameters\n")
    gscale = 1e-6 * max(float(np.abs(v).max()) for v in G64.values())

    def pgroup(k):
        for tag in ("conv_skip.weight", "conv_1.weight", "conv_2.weight",
                    "conv_1.bias", "conv_2.bias",
                    "group_norm_1.weight", "group_norm_1.bias",
                    "group_norm_2.weight", "group_norm_2.bias",
                    "query.weight", "key.weight", "value.weight",
                    "proj_attn.weight", "query.bias", "key.bias",
                    "value.bias", "proj_attn.bias",
                    "group_norm.weight", "group_norm.bias"):
            if k.endswith(tag):
                return tag
        return k

    groups = {}
    for k in keys:
        groups.setdefault(pgroup(k), []).append(k)
    for tag in sorted(groups):
        R.group(f"grad {tag}", gdev, G64, G32, groups[tag], scale=gscale)

    tr.reduce()
    nrm64 = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                          for g in G64.values()))
    nrm32 = math.sqrt(math.fsum(float((g.astype(np.float64) ** 2).sum())
                                for g in G32.values()))
    st = tr.stats()
    R.add("grad norm ||g||", st[1:2], np.array([nrm64]), np.array([nrm32]))
    clip64 = min(1.0, tr.max_norm / (nrm64 + 1e-6))
    clip32 = min(1.0, tr.max_norm / (nrm32 + 1e-6))
    R.add("clip scale (max_norm 5)", st[2:3], np.array([clip64]),
          np.array([clip32]))

    # one update, compared as parameter deltas: computing w_new - w_old in
    # float32 is the floor here, because the deltas are ~1e-4 of the weights.
    w_before = tr.params_now()
    R.claim("parameters unmodified by the backward",
            all(np.array_equal(w_before[k], W32[k]) for k in keys))
    w64_1, _, _, st64 = r_adamw(W64, G64, tr.lr, tr.wd, 1, tr.max_norm)
    w32_1, _, _, st32 = r_adamw(W32, G32, tr.lr, tr.wd, 1, tr.max_norm,
                                np.float32)
    tr.apply()
    w_after = tr.params_now()
    ddev = {k: w_after[k].astype(np.float64) - w_before[k].astype(np.float64)
            for k in keys}
    d64 = {k: w64_1[k] - W64[k] for k in keys}
    d32 = {k: w32_1[k].astype(np.float64) - W32[k].astype(np.float64)
           for k in keys}
    dscale = 1e-6 * tr.lr
    for tag in sorted(groups):
        R.group(f"AdamW delta t=1 {tag}", ddev, d64, d32, groups[tag],
                scale=dscale)

    # a second step, which is the first one that uses the moments at all
    w64_2, _, _, st64 = r_adamw(w64_1, G64, tr.lr, tr.wd, 2, tr.max_norm,
                                state=st64)
    w32_2, _, _, st32 = r_adamw(w32_1, G32, tr.lr, tr.wd, 2, tr.max_norm,
                                np.float32, st32)
    tr.apply()
    w_fin = tr.params_now()
    ddev = {k: w_fin[k].astype(np.float64) - w_after[k].astype(np.float64)
            for k in keys}
    d64 = {k: w64_2[k] - w64_1[k] for k in keys}
    d32 = {k: w32_2[k].astype(np.float64) - w32_1[k].astype(np.float64)
           for k in keys}
    for tag in sorted(groups):
        R.group(f"AdamW delta t=2 {tag}", ddev, d64, d32, groups[tag],
                scale=dscale)

    # The forward's gemm operands are transposed copies; an optimiser that
    # updates w: and leaves them stale trains a different function than the
    # one it differentiates, with gradients that still look plausible.
    stale = []
    for k in tr.tpose:
        s = tr.shape[k]
        want = w_fin[k].T if len(s) == 2 else w_fin[k][:, :, 0].T
        if not np.array_equal(tr.read("t:" + k, (s[1], s[0])),
                              np.ascontiguousarray(want)):
            stale.append(k)
    R.claim("t: gemm operands follow the update", not stale,
            f"  {len(tr.tpose)} transposed operands, {len(stale)} stale")

    # The gradients above are all of the objective; this is the objective
    # itself being descended. A step that matched the reference but could not
    # train would pass every row so far, so a fresh model runs 30 batches at
    # the upstream lr and the loss has to fall.
    cl = Train(dev, N, W32, coords)
    traj = [float(cl.train_step(x0, noise, ts_all)[0]) for _ in range(30)]
    R.claim("30 steps at lr=1e-4 lower the loss",
            float(np.mean(traj[-5:])) < 0.6 * traj[0],
            f"  {traj[0]:.3f} -> {traj[-1]:.3f}  (last 5 mean "
            f"{np.mean(traj[-5:]):.3f})")
    R.claim("time_proj.weight and pos_enc stay frozen",
            np.array_equal(cl.read("w:time_proj.weight", (8,)),
                           np.asarray(W32["time_proj.weight"], np.float32))
            and np.array_equal(cl.read("w:pos_enc", (1000, LAT)),
                               np.asarray(W32["pos_enc"], np.float32)),
            "  requires_grad=False upstream")

    print(f"\n{R.n} rows\n")
    print(f"WORST OVERALL {R.worst:.2f}x its bar  "
          f"{'PASS' if R.worst < 1.0 else 'FAIL'}")
    return R.worst


if __name__ == "__main__":
    raise SystemExit(0 if main() < 1.0 else 1)
