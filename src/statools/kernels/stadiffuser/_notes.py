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

LAT = 32          # SpaUNet1DModel.sample_size; also the spatial-encoding width.
CUBIC = (-0.01171875, -0.03515625, 0.11328125, 0.43359375,
         0.43359375, 0.11328125, -0.03515625, -0.01171875)
# torch.optim.AdamW's betas, and how many tensors one optimiser dispatch
# carries. ``_shaders_c``'s generated update and ``_opt``'s host-side bias
# correction both read the betas from here, so they cannot drift apart.
B1, B2 = 0.9, 0.999
# Metal needs room for two common buffers, a uniform and a size table
# alongside four buffers per tensor (31 total). Seven slots need 32.
SLOTS = 6


# --------------------------------------------------------------- shaders
HDR1 = r"""
struct P { a: u32, b: u32, c: u32, d: u32,
           e: u32, f: u32, g: u32, h: u32 };
fn ff(v: u32) -> f32 { return bitcast<f32>(v); }
"""
