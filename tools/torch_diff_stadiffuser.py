"""STADiffuser: torch's own models against the wgpu port, from identical
weights -- the denoiser's training step, and the autoencoder's forward, one
`train_autoencoder` step and `get_recon`.

`tests/check_stadiffuser.py` compares the port to a float64 transcription of the
upstream formulae. This compares it to the upstream code itself --
`stadiffuser/models.py`'s `SpaUNet1DModel`, `diffusers 0.17.1`'s
`DDPMScheduler` and `torch.optim.AdamW` -- carrying the same numbers, on the
same batch, in the order `pipeline.py:466-482` writes them:

    noisy = noise_scheduler.add_noise(clean, noise, timesteps)   # 472
    pred  = model(noisy, timesteps, batch.spatial).sample        # 474
    loss  = F.mse_loss(pred, noise)                              # 477
    loss.backward()                                              # 478
    clip_grad_norm_(model.parameters(), 5)                       # 481
    optimizer.step()        AdamW(lr=1e-4, weight_decay=1e-6)    # 458, 482

What is compared: the noised latent, the denoiser's output, the loss, the
gradient norm and clip scale, all 316 parameter gradients, and every parameter
after the optimizer step. The bar is torch's own float32-versus-float64 gap for
the same quantity (the same code run with `.double()`), times 32 and never
below 2e-6, so the tolerance is the backend's rounding rather than a number
chosen to pass.

Where the numbers come from
---------------------------
* Parameters: `statools.kernels.stadiffuser.init_weights(RandomState(11),
  float32)` on the port side -- scaled uniform draws in torch's `state_dict`
  layout and names. The torch side builds `SpaUNet1DModel(in_channels=17,
  out_channels=1)` and copies those arrays into its own `state_dict` by name,
  so both sides start from the same float32 bytes (a checkpoint's values).
* Batch: `RandomState(29)` -- (40, 32, 1) clean latent and noise, one timestep
  per spot with the ends of the schedule forced in (0, 999, 1, 500). The draw
  is handed to both sides because torch's global RNG is not reproducible across
  implementations; the port's `Train` takes it as an argument for the same
  reason.

The state_dict layout is itself a result, and the tool prints it
--------------------------------------------------------------
The port documents `init_weights` as "torch's `state_dict` layout and names, so
a real `.pth` could be loaded onto them unchanged". Checked against diffusers
0.17.1, upstream's `state_dict()` has 324 entries = 317 parameters + 7 buffers,
and the port's 318 = those same 317 parameters + `pos_enc`. The differences
are exactly two, and both are printed by `--side compare`:

* the spatial table is `spa_encoder.pos_enc` upstream, shape (1, 1000, 32), and
  `pos_enc` in the port, shape (1000, 32) -- one rename and one reshape;
* upstream also registers the six cubic resampling kernels as buffers
  (`down_blocks.1.down.kernel` ... `mid_block.up.kernel`), which the port
  carries as the constant `CUBIC` in its shader instead.

So a real `.pth` does not load onto the port unchanged; it loads after renaming
that one key and dropping six constant buffers. That is the finding, and two
rows below hold it to exactly that.

Not covered, and why
--------------------
* The sampler (`Simulate`, `pipeline.simulate`) -- `tests/check_stadiffuser.py`
  covers it against the formulae, and the denoiser it calls is the network this
  file compares.
* The second optimiser step, which is the first one that uses AdamW's moments
  at all (from zero moments the first step is `-lr*sign(g)` per element). One
  step is what `train_denoiser`'s batch is; a second would need the loss at the
  updated parameters on both sides and can be added the same way.
* `SpaVAE`, `train_autoencoder_multi` and the triplet/MNN objectives -- not the
  product path, and `SpaVAE.forward` does not run as written.
* The host data pipeline (`prepare_dataset`, `NeighborLoader`, `get_recon`'s
  AnnData bookkeeping), the per-epoch `CosineAnnealingLR`,
  `spatial_encoding="sinusoidal3d"` and the class conditioning branch.

The autoencoder half
--------------------
`vae.SpaAE` in the product configuration -- `input_dim=n_vars`,
`gat_dim=[512, 32]`, `block_out_dims=[32, 32]`, `block_list=["AttnBlock"]`
(`service/tools/runners/stadiffuser.py:225-230`) -- is three comparisons:

* the forward under `eval()`: `hidden_state` and the reconstruction, which is
  the model call `get_recon` makes (`pipeline.py:161-165`) but with a fixed
  batch instead of AnnData;
* one `train_autoencoder` batch (`pipeline.py:258-263`): the same forward in
  `train()` mode, `F.mse_loss(recon, x)`, the backward, the all-parameter
  `clip_grad_norm_(5)` and one `AdamW(lr=1e-4, weight_decay=1e-6)` step,
  compared as the loss, the two clip quantities, all 44 gradients and all 44
  parameter deltas.

`train_autoencoder` calls `model.train()`, and `vae.py:29-33` puts dropout 0.1
on the first in-GAT and the last out-GAT, so the training forward is
stochastic. The masks are drawn here (one 0/1 array per dropout layer) and
handed to both sides: the port's `Autoencoder.set_masks` takes them, and the
torch side's `F.dropout` is wrapped for the duration of the run to use exactly
those masks. That is the same contract as the denoiser's noise: an injected
draw, because torch's generator is not reproducible across implementations.
The mask is `bernoulli(1 - p)` and `F.dropout`'s formula -- only the draw's
origin differs, and the draw is the whole of the stochasticity.

`SpaAE.decode` is the third: `pipeline.simulate` ends with it
(`pipeline.py:603`), turning the sampled latent into counts under `eval()` and
`no_grad`, so the port is compared on the same fixed latent the eval forward
produced.

The graph is a symmetric 8-nearest-neighbour graph over a fixed layout of 40
spots (`RandomState(37)`), built here and written to the `.npz`, because both
sides must attend over the same edges and no edge list ships with the repo.

One honest gap in what those rows exercise: this autoencoder step's gradient
norm is 0.20, well under the 5.0 threshold, so `clip_grad_norm_` is measured
(0.20 against torch's own) but its *scaling* is never applied -- the clip
factor is exactly 1 on both sides. The denoiser's rows do exercise the scaling
(clip 0.23), and both halves go through the same `sd_final`/`sd_adamw` pair,
so the code path is covered; only this pair of rows is not a witness to it.

Two interpreters, because no environment holds both stacks: the port needs
`wgpu` (python >= 3.11), upstream needs torch + diffusers 0.17.1. They exchange
parameters and results as raw float32 in `.npz`, so neither side sees the
other's arithmetic, and no module of one is imported by the other.

    python -m tools.torch_diff_stadiffuser --side port --out /tmp/sd_port.npz
    STADIFFUSER_SRC=/path/to/STADiffuser torch-env/bin/python \\
        tools/torch_diff_stadiffuser.py --side torch --out /tmp/sd_torch.npz \\
        --in /tmp/sd_port.npz
    python -m tools.torch_diff_stadiffuser --side compare --out /tmp/sd_port.npz \\
        --b /tmp/sd_torch.npz

`STADIFFUSER_SRC` is the directory containing the `stadiffuser/` package; it
defaults to the vendored checkout this repo's sibling trees carry.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

N = 40                      # spots in the batch; the tracer's own size
SEED_W = 11                 # the parameter draw
SEED_BATCH = 29             # the (x0, noise, timesteps) draw

# the autoencoder: the product path's input width (`input_dim=work.n_vars`,
# 3000 genes in the upstream default), its own draws
G_AE = 3000
SEED_AE_W = 17
SEED_AE_X = 31
SEED_AE_EDGES = 37
SEED_AE_MASK = 41
AE_K = 8                    # neighbours per spot in the test graph
AE_L = (32, 512, 32, 128)   # latent, GAT width, block width, feed-forward
AE_DROP = 0.1
# the two layers `vae.py:29-33` gives a nonzero dropout, in call order
AE_DROP_LAYERS = ("in_gat.0", "out_gat.1")

# The patched upstream copy sits in `spatia`'s `algorithms/packages`, beside
# this checkout; $STADIFFUSER_SRC points elsewhere.
DEFAULT_SRC = os.path.abspath(os.path.join(
    ROOT, os.pardir, "spatia", "algorithms", "packages", "stadiffuser", "STADiffuser"))

# upstream's state_dict name for the port's `pos_enc`
RENAME = {"pos_enc": "spa_encoder.pos_enc"}

# The constant buffers upstream registers and the port hard-codes as CUBIC /
# 2 * CUBIC in its down/up samplers (`unet_1d_blocks.py:259-274`).
KERNELS = ("down_blocks.1.down.kernel", "down_blocks.2.down.kernel",
           "mid_block.down.kernel", "mid_block.up.kernel",
           "up_blocks.0.up.kernel", "up_blocks.1.up.kernel")

# Parameter groups, by the tail of the state_dict name; a group is one row.
TAGS = ("conv_skip.weight", "conv_1.weight", "conv_2.weight",
        "conv_1.bias", "conv_2.bias",
        "group_norm_1.weight", "group_norm_1.bias",
        "group_norm_2.weight", "group_norm_2.bias",
        "query.weight", "key.weight", "value.weight", "proj_attn.weight",
        "query.bias", "key.bias", "value.bias", "proj_attn.bias",
        "group_norm.weight", "group_norm.bias")


def tag_of(key):
    for t in TAGS:
        if key.endswith(t):
            return t
    return key


def batch():
    """The one draw, from its own seed so both sides and every run agree."""
    rng = np.random.RandomState(SEED_BATCH)
    x0 = rng.standard_normal((N, 32, 1)).astype(np.float32)
    noise = rng.standard_normal((N, 32, 1)).astype(np.float32)
    ts = rng.randint(0, 1000, N)
    ts[:4] = (0, 999, 1, 500)   # the ends of the schedule, not luck
    return x0, noise, ts


def ae_batch():
    """The autoencoder's (x, edges, masks), from fixed seeds.

    The graph is a symmetric k-NN graph over a uniform layout: `prepare_dataset`
    builds `spatial_net` from coordinates, the GAT layers read it directed, and
    every spot must have at least one incoming edge or PyG's per-destination
    softmax never visits it and its row is zero on both sides for a reason that
    is not the port's.
    """
    rng = np.random.RandomState(SEED_AE_X)
    x = rng.standard_normal((N, G_AE)).astype(np.float32)
    c = np.random.RandomState(SEED_AE_EDGES).uniform(0, 100, (N, 2))
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :AE_K]
    src = np.concatenate([np.repeat(np.arange(N), AE_K), nn.ravel()])
    dst = np.concatenate([nn.ravel(), np.repeat(np.arange(N), AE_K)])
    keep = src != dst
    src, dst = src[keep].astype(np.uint32), dst[keep].astype(np.uint32)
    rng = np.random.RandomState(SEED_AE_MASK)
    masks = {k: (rng.rand(src.size) < 1.0 - AE_DROP).astype(np.float32)
             for k in AE_DROP_LAYERS}
    return x, src, dst, masks


def ae_tag(key):
    """Parameter group: the tail after the layer index, e.g. `norm1.weight`."""
    parts = key.split(".")
    return ".".join(parts[2:]) if len(parts) > 2 else key


# ------------------------------------------------------------------- port
def side_port(out_path):
    from statools.kernels.core import Device
    from statools.kernels.stadiffuser import CUBIC, LAT, Train, init_weights

    rng = np.random.RandomState(SEED_W)
    W = init_weights(rng, np.float32)
    coords = rng.randint(0, LAT, (N, 2))
    x0, noise, ts = batch()

    dev = Device()
    print(f"port: {dev.adapter.info.get('device')}")
    tr = Train(dev, N, W, coords)
    loss, norm, clip = tr.train_step(x0, noise, ts)
    grads = tr.grads()
    after = tr.params_now()
    payload = {f"p0_{k}": v for k, v in W.items()}
    payload.update({f"g_{k}": v for k, v in grads.items()})
    payload.update({f"p1_{k}": v for k, v in after.items()})
    payload.update({
        "x": tr.read("x", (N, LAT, 1)),      # add_noise's output
        "eps": tr.read("eps", (N, LAT, 1)),  # the denoiser's prediction
        "loss": np.array([loss], np.float32),
        "norm": np.array([norm], np.float32),
        "clip": np.array([clip], np.float32),
        "x0": x0, "noise": noise, "ts": ts, "coords": coords,
        "cubic": np.asarray(CUBIC, np.float32),
    })
    # -- the autoencoder half -------------------------------------------
    from statools.kernels.stadiffuser import Autoencoder, init_ae_weights

    lat_dim, gat_dim, _, ff_dim = AE_L
    wa = init_ae_weights(np.random.RandomState(SEED_AE_W), G_AE, H=gat_dim,
                         L=lat_dim, F=ff_dim)
    xa, src, dst, masks = ae_batch()
    ae = Autoencoder(dev, N, wa, src, dst, H=gat_dim, L=lat_dim, F=ff_dim,
                     drop=AE_DROP)
    lat_eval, rec_eval = ae.run(xa)                    # get_recon: eval()
    dec_eval = ae.decode(lat_eval)                     # simulate's last arrow
    ae_loss, ae_norm, ae_clip = ae.train_step(xa, masks)
    lat_train, rec_train = ae.latent(), ae.recon()     # train() forward
    payload.update({f"aew_{k}": v for k, v in wa.items()})
    payload.update({f"aeg_{k}": v for k, v in ae.grads().items()})
    payload.update({f"aep1_{k}": v for k, v in ae.params_now().items()})
    payload.update({
        "ae_x": xa, "ae_src": src, "ae_dst": dst,
        "ae_lat_eval": lat_eval, "ae_rec_eval": rec_eval,
        "ae_dec_eval": dec_eval,
        "ae_lat_train": lat_train, "ae_rec_train": rec_train,
        "ae_loss": np.array([ae_loss], np.float32),
        "ae_norm": np.array([ae_norm], np.float32),
        "ae_clip": np.array([ae_clip], np.float32),
    })
    payload.update({f"ae_mask_{k}": v for k, v in masks.items()})
    np.savez(out_path, **payload)
    print(f"port: {len(after)} trainable tensors, loss {loss:.6f}, "
          f"|grad| {norm:.4f} -> clip {clip:.4f}; wrote {out_path}")
    print(f"port: autoencoder {len(wa)} tensors, loss {ae_loss:.6f}, "
          f"|grad| {ae_norm:.4f} -> clip {ae_clip:.4f}")


# ------------------------------------------------------------------ torch
def upstream_dir():
    src = os.environ.get("STADIFFUSER_SRC") or DEFAULT_SRC
    if not os.path.isdir(os.path.join(src, "stadiffuser")):
        raise SystemExit(f"set STADIFFUSER_SRC to the directory containing "
                         f"stadiffuser/ (looked in {src})")
    return src


def side_torch(out_path, in_path):
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler

    sys.path.insert(0, upstream_dir())
    from stadiffuser.models import SpaUNet1DModel

    z = np.load(in_path)
    port = {k[3:]: z[k] for k in z.files if k.startswith("p0_")}

    model = SpaUNet1DModel(in_channels=17, out_channels=1)
    sd = model.state_dict()
    mapped = {RENAME.get(k, k): k for k in port}
    missing = sorted(set(mapped) - set(sd))
    extra = sorted(set(sd) - set(mapped))
    if missing:
        raise SystemExit(f"the port carries tensors upstream has no slot for: "
                         f"{missing}")
    for k, pk in mapped.items():
        # the one shape difference (pos_enc) is reshaped and printed by
        # --side compare; anything else is a layout the port would not load
        if tuple(sd[k].shape) != port[pk].shape and k != "spa_encoder.pos_enc":
            raise SystemExit(f"{k}: upstream {tuple(sd[k].shape)} vs port "
                             f"{port[pk].shape}")
        sd[k].copy_(torch.as_tensor(port[pk]).reshape(sd[k].shape))
    model.load_state_dict(sd)
    print(f"torch: upstream state_dict {len(sd)} keys = 317 parameters + 7 "
          f"buffers; port {len(port)}; not carried by the port: {extra}")

    sched = DDPMScheduler(num_train_timesteps=1000)
    x0, noise, ts, coords = (z["x0"], z["noise"], z["ts"], z["coords"])
    clean = torch.as_tensor(x0).permute(0, 2, 1)      # upstream is (n, C, L)
    eps = torch.as_tensor(noise).permute(0, 2, 1)
    tst = torch.as_tensor(ts).long()
    coord = torch.as_tensor(coords)

    def run(dtype):
        m = SpaUNet1DModel(in_channels=17, out_channels=1).to(dtype)
        m.load_state_dict({k: v.to(dtype) for k, v in model.state_dict().items()})
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-6)
        opt.zero_grad()
        noisy = sched.add_noise(clean.to(dtype), eps.to(dtype), tst)
        pred = m(noisy, tst, coord).sample
        loss = F.mse_loss(pred, eps.to(dtype))
        loss.backward()
        # read the gradients before clipping: the port keeps them unscaled and
        # applies the clip inside its AdamW kernel, and clip_grad_norm_ scales
        # torch's in place.
        grads = {n: p.grad.detach().cpu().numpy().copy()
                 for n, p in m.named_parameters() if p.grad is not None}
        nrm = torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        out = {
            "x": noisy.detach().cpu().numpy().transpose(0, 2, 1).copy(),
            "eps": pred.detach().cpu().numpy().transpose(0, 2, 1).copy(),
            "loss": np.array([float(loss.detach())], np.float32),
            "norm": np.array([float(nrm)], np.float32),
            "clip": np.array([float(min(1.0, 5.0 / (float(nrm) + 1e-6)))],
                             np.float32),
        }
        out.update({f"g_{k}": v for k, v in grads.items()})
        out.update({f"p1_{n}": p.detach().cpu().numpy().copy()
                    for n, p in m.named_parameters()})
        return out

    o32 = run(torch.float32)
    o64 = run(torch.float64)

    # -- the autoencoder half -------------------------------------------
    from stadiffuser.vae import SpaAE

    aew = {k[4:]: z[k] for k in z.files if k.startswith("aew_")}
    aem = SpaAE(input_dim=G_AE, block_list=["AttnBlock"],
                gat_dim=[512, AE_L[0]], block_out_dims=[AE_L[0], AE_L[0]])
    asd = aem.state_dict()
    amiss = sorted(set(aew) - set(asd))
    aextra = sorted(set(asd) - set(aew))
    aabsent = sorted(k for k in asd if k not in aew)
    if amiss or aabsent:
        raise SystemExit(f"autoencoder state_dict mismatch: port-only {amiss} "
                         f"upstream-only {aabsent}")
    ax = z["ae_x"]
    ae_src = torch.as_tensor(z["ae_src"]).long()
    ae_dst = torch.as_tensor(z["ae_dst"]).long()
    ae_edges = torch.stack([ae_src, ae_dst])
    ae_masks = [z[f"ae_mask_{k}"] for k in AE_DROP_LAYERS]
    print(f"torch: SpaAE state_dict {len(asd)} keys (44 parameters), port "
          f"{len(aew)}, upstream-only {aextra}")

    real_dropout = F.dropout

    def dropout_patch(queue):
        """`F.dropout` with the mask handed in instead of drawn.

        GATConv's `edge_update` is the only caller; `queue` holds the 0/1
        arrays in call order, and the formula is torch's own:
        `input * mask / (1 - p)` (the inverted mask, exactly, for a 0/1 mask).
        """
        def patched(inp, p=0.5, training=True, inplace=False):
            if not training or p == 0.0:
                return real_dropout(inp, p, training, inplace)
            if not queue:
                raise SystemExit("a dropout layer had no injected mask")
            keep = queue.pop(0).to(inp.dtype)
            # alpha is (edges, heads); the mask is per edge, so it has to be
            # reshaped to that trailing dimension -- an (E, 1) tensor times an
            # (E,) one broadcasts to (E, E).
            if keep.numel() != inp.shape[0]:
                raise SystemExit(f"mask {tuple(keep.shape)} vs alpha "
                                 f"{tuple(inp.shape)}")
            return inp * keep.reshape(inp.shape) * (1.0 / (1.0 - p))
        return patched

    def run_ae(dtype, train):
        m = SpaAE(input_dim=G_AE, block_list=["AttnBlock"],
                  gat_dim=[512, AE_L[0]], block_out_dims=[AE_L[0], AE_L[0]])
        m.load_state_dict({k: torch.as_tensor(v).to(dtype)
                           for k, v in aew.items()})
        m = m.to(dtype)
        xd = torch.as_tensor(ax).to(dtype)
        queue = [torch.as_tensor(a).to(dtype) for a in ae_masks]
        F.dropout = dropout_patch(queue)
        try:
            if not train:
                m.eval()
                with torch.no_grad():
                    lat, rec = m(xd, ae_edges)
                out = {
                    "ae_lat": lat.detach().cpu().numpy().copy(),
                    "ae_rec": rec.detach().cpu().numpy().copy(),
                }
            else:
                m.train()
                lat, rec = m(xd, ae_edges)
                loss = F.mse_loss(rec, xd)
                loss.backward()
                grads = {n: p.grad.detach().cpu().numpy().copy()
                         for n, p in m.named_parameters()}
                nrm = torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-4,
                                        weight_decay=1e-6)
                opt.step()
                out = {
                    "ae_lat": lat.detach().cpu().numpy().copy(),
                    "ae_rec": rec.detach().cpu().numpy().copy(),
                    "ae_loss": np.array([float(loss.detach())], np.float32),
                    "ae_norm": np.array([float(nrm)], np.float32),
                    "ae_clip": np.array(
                        [float(min(1.0, 5.0 / (float(nrm) + 1e-6)))],
                        np.float32),
                }
                out.update({f"aeg_{k}": v for k, v in grads.items()})
                out.update({f"aep1_{n}": p.detach().cpu().numpy().copy()
                            for n, p in m.named_parameters()})
        finally:
            F.dropout = real_dropout
        if train and queue:
            raise SystemExit(f"{len(queue)} injected dropout masks unused")
        return out

    def run_ae_decode(dtype):
        """`SpaAE.decode` on the port's own latent, so both sides see the same
        bytes going in. `decode` calls `self.eval()` and runs under `no_grad`."""
        m = SpaAE(input_dim=G_AE, block_list=["AttnBlock"],
                  gat_dim=[512, AE_L[0]], block_out_dims=[AE_L[0], AE_L[0]])
        m.load_state_dict({k: torch.as_tensor(v).to(dtype)
                           for k, v in aew.items()})
        m = m.to(dtype)
        zl = torch.as_tensor(z["ae_lat_eval"]).to(dtype)
        return {"ae_dec": m.decode(zl, ae_edges).cpu().numpy().copy()}

    a32_eval = run_ae(torch.float32, False)
    a64_eval = run_ae(torch.float64, False)
    a32_dec = run_ae_decode(torch.float32)
    a64_dec = run_ae_decode(torch.float64)
    a32 = run_ae(torch.float32, True)
    a64 = run_ae(torch.float64, True)

    payload = dict(o32)
    payload.update({f"f64_{k}": v for k, v in o64.items()})
    payload["sd_extra"] = np.array("\n".join(extra))
    payload["sd_missing"] = np.array("\n".join(missing))
    payload["sd_renamed"] = np.array("pos_enc -> spa_encoder.pos_enc "
                                     "(1000, 32) -> (1, 1000, 32)")
    for k in KERNELS:
        payload["kern_" + k] = sd[k].detach().cpu().numpy().copy()
    # the eval forward is `get_recon`; the training forward is the same network
    # in train() mode, so the two are separate quantities
    payload.update({"ae_lat_eval": a32_eval["ae_lat"],
                    "ae_rec_eval": a32_eval["ae_rec"],
                    "ae_dec_eval": a32_dec["ae_dec"],
                    "ae_lat_train": a32["ae_lat"],
                    "ae_rec_train": a32["ae_rec"]})
    payload.update({"f64_ae_lat_eval": a64_eval["ae_lat"],
                    "f64_ae_rec_eval": a64_eval["ae_rec"],
                    "f64_ae_dec_eval": a64_dec["ae_dec"],
                    "f64_ae_lat_train": a64["ae_lat"],
                    "f64_ae_rec_train": a64["ae_rec"]})
    for k in a32:
        if k.startswith(("ae_lat", "ae_rec")):
            continue
        payload[k] = a32[k]
        payload["f64_" + k] = a64[k]
    np.savez(out_path, **payload)
    print(f"torch: loss {float(o32['loss'][0]):.6f} "
          f"(f64 {float(o64['loss'][0]):.6f}); {len(o32)} quantities, "
          f"wrote {out_path}")
    print(f"torch: autoencoder loss {float(a32['ae_loss'][0]):.6f} "
          f"(f64 {float(a64['ae_loss'][0]):.6f}), "
          f"|grad| {float(a32['ae_norm'][0]):.4f}")


# ---------------------------------------------------------------- compare
def relerr(got, want, scale=0.0):
    """max |got - want| / max(|want| max, scale).

    ``scale`` is an absolute floor under the denominator: a tensor whose true
    value is zero -- the key bias's gradient is exactly that, softmax being
    shift invariant -- carries nothing but rounding noise, and dividing that
    noise by the tensor's own 1e-20 maximum measures the reference's roundoff
    rather than the port's. It is 1e-6 of the largest gradient entry.
    """
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    den = max(float(np.abs(want).max()) if want.size else 0.0, float(scale))
    if den == 0.0:
        return 0.0
    return float(np.abs(got - want).max()) / den


def bar_for(floor):
    """32x the measured float32 floor, never below 2e-6."""
    return max(32.0 * floor, 2e-6)


class Rows:
    def __init__(self):
        self.worst = 0.0
        self.bad = 0
        self.n = 0

    def claim(self, label, ok, note=""):
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, 0.0 if ok else 1e9)
        print(f"  {label:<40} {'ok' if ok else 'FAIL'}{note}", flush=True)

    def add(self, label, got, want, floor_ref, scale=0.0, note=""):
        err = relerr(got, want, scale)
        floor = relerr(floor_ref, want, scale)
        bar = bar_for(floor)
        ok = err <= bar
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, err / bar)
        print(f"  {label:<40} {err:9.2e}  floor {floor:8.1e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}{note}", flush=True)

    def group(self, label, got, want, floor, names, scale=0.0):
        """One row over several tensors: the worst one against its own bar."""
        worst = (-1.0, "", 0.0, 0.0)
        for k in names:
            err = relerr(got[k], want[k], scale)
            bar = bar_for(relerr(floor[k], want[k], scale))
            if err / bar > worst[0]:
                worst = (err / bar, k, err, bar)
        ratio, k, err, bar = worst
        ok = ratio <= 1.0
        self.n += 1
        self.bad += not ok
        self.worst = max(self.worst, ratio)
        print(f"  {label:<40} {err:9.2e}  bar {bar:8.1e}  "
              f"{'ok' if ok else 'FAIL'}  {ratio:5.2f}x  {len(names)} tensors"
              f", worst {k}", flush=True)


def side_compare(port_path, torch_path):
    p = np.load(port_path)
    t = np.load(torch_path)
    R = Rows()

    print("-- upstream's state_dict against the port's key layout")
    extra = [k for k in str(t["sd_extra"]).split("\n") if k]
    missing = [k for k in str(t["sd_missing"]).split("\n") if k]
    print(f"  renamed: {t['sd_renamed']!s}")
    print(f"  upstream-only ({len(extra)}): {', '.join(extra)}")
    R.claim("every port tensor has an upstream slot", not missing,
            f"  ({len(missing)} unmatched)")
    R.claim("upstream-only = the six constant kernels", sorted(extra) ==
            sorted(KERNELS), f"  {len(extra)} constant buffers")
    kern_ok = all(
        np.array_equal(np.asarray(t["kern_" + k], np.float64),
                       np.asarray(p["cubic"], np.float64)
                       * (2.0 if ".up." in k else 1.0))
        for k in KERNELS)
    R.claim("those buffers = CUBIC / 2*CUBIC", kern_ok,
            "  down = CUBIC, up = 2*CUBIC, exactly")

    print("\n-- forward: one training batch (pipeline.py:466-482)")
    R.add("noised latent x_t", p["x"], t["x"], t["f64_x"])
    R.add("denoiser eps", p["eps"], t["eps"], t["f64_eps"])
    R.add("F.mse_loss(pred, noise)", p["loss"], t["loss"], t["f64_loss"])
    R.add("clip_grad_norm_ ||g||", p["norm"], t["norm"], t["f64_norm"])
    R.add("clip scale (max_norm 5)", p["clip"], t["clip"], t["f64_clip"])

    keys = sorted(k[3:] for k in p.files if k.startswith("p1_"))
    groups = {}
    for k in keys:
        groups.setdefault(tag_of(k), []).append(k)
    # an absolute floor under every gradient denominator, as
    # check_stadiffuser does: 1e-6 of the largest gradient entry
    gscale = 1e-6 * float(max(np.abs(t["f64_g_" + k]).max() for k in keys))
    print(f"\n-- gradients: {len(keys)} parameter tensors, "
          f"denominator floor {gscale:.2e}\n")
    for tag in sorted(groups):
        R.group(f"grad {tag}", {k: p["g_" + k] for k in groups[tag]},
                {k: t["g_" + k] for k in groups[tag]},
                {k: t["f64_g_" + k] for k in groups[tag]}, groups[tag],
                scale=gscale)

    print("\n-- parameters after one AdamW(lr=1e-4, wd=1e-6) step\n")
    for tag in sorted(groups):
        R.group(f"param {tag}", {k: p["p1_" + k] for k in groups[tag]},
                {k: t["p1_" + k] for k in groups[tag]},
                {k: t["f64_p1_" + k] for k in groups[tag]}, groups[tag])

    # -- the autoencoder half -------------------------------------------
    akeys = sorted(k[5:] for k in p.files if k.startswith("aep1_"))
    agroups = {}
    for k in akeys:
        agroups.setdefault(ae_tag(k), []).append(k)
    agscale = 1e-6 * float(max(np.abs(t["f64_aeg_" + k]).max() for k in akeys))
    R.claim("autoencoder: all 44 parameters carried by name",
            len(akeys) == 44, f"  {len(akeys)} tensors")

    print("\n-- get_recon: the model call under eval() (pipeline.py:161-165)\n")
    R.add("latent (hidden_state)", p["ae_lat_eval"], t["ae_lat_eval"],
          t["f64_ae_lat_eval"])
    R.add("reconstruction", p["ae_rec_eval"], t["ae_rec_eval"],
          t["f64_ae_rec_eval"])

    print("\n-- decode: a fixed latent back to counts (vae.py:53-62)\n")
    R.add("SpaAE.decode counts", p["ae_dec_eval"], t["ae_dec_eval"],
          t["f64_ae_dec_eval"])

    print("\n-- forward in train(): dropout masks injected\n")
    R.add("latent (hidden_state)", p["ae_lat_train"], t["ae_lat_train"],
          t["f64_ae_lat_train"])
    R.add("reconstruction", p["ae_rec_train"], t["ae_rec_train"],
          t["f64_ae_rec_train"])

    print("\n-- one train_autoencoder batch (pipeline.py:258-263)\n")
    R.add("F.mse_loss(recon, x)", p["ae_loss"], t["ae_loss"],
          t["f64_ae_loss"])
    R.add("clip_grad_norm_ ||g||", p["ae_norm"], t["ae_norm"],
          t["f64_ae_norm"])
    R.add("clip scale (max_norm 5)", p["ae_clip"], t["ae_clip"],
          t["f64_ae_clip"])

    print(f"\n-- autoencoder gradients: {len(akeys)} tensors, denominator "
          f"floor {agscale:.2e}\n")
    for tag in sorted(agroups):
        R.group(f"grad {tag}", {k: p["aeg_" + k] for k in agroups[tag]},
                {k: t["aeg_" + k] for k in agroups[tag]},
                {k: t["f64_aeg_" + k] for k in agroups[tag]}, agroups[tag],
                scale=agscale)

    print("\n-- autoencoder parameters after one AdamW step\n")
    for tag in sorted(agroups):
        R.group(f"param {tag}", {k: p["aep1_" + k] for k in agroups[tag]},
                {k: t["aep1_" + k] for k in agroups[tag]},
                {k: t["f64_aep1_" + k] for k in agroups[tag]}, agroups[tag])

    print(f"\n{R.n} rows, {R.bad} failed\n")
    print(f"WORST OVERALL {R.worst:.3g}x its bar  "
          f"{'PASS' if not R.bad else 'FAIL'}")
    return 0 if not R.bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=("port", "torch", "compare"),
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--b", help="the torch side's npz, for --side compare")
    args = ap.parse_args()
    if args.side == "port":
        side_port(args.out)
        return 0
    if args.side == "torch":
        if not args.inp:
            raise SystemExit("--in is the port side's npz")
        side_torch(args.out, args.inp)
        return 0
    if not args.b:
        raise SystemExit("--b is the torch side's npz")
    return side_compare(args.out, args.b)


if __name__ == "__main__":
    raise SystemExit(main())
