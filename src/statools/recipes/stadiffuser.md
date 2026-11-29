# stadiffuser: the tutorial's path

The call sequence of the authors' single-slice tutorial (`cli.py` on DLPFC 151676), in the order it runs it. `tools/run_l2_stadiffuser.py` reproduces it on the tutorial's section; its numbers, against the authors' own `SpaAE` on one shared input file, are in `docs/acceptance.md`.

1. `pipeline.prepare_dataset(adata, use_rep=None, use_net='spatial_net')` -- *Preparation*
   turn the h5ad's radius-150 `spatial_net` into the PyG dataset the autoencoder trains on.
2. `build_autoencoder(input_dim=3000, gat_dim=[512, 32], block_out_dims=[32, 32])` -- *The autoencoder*
   build `SpaAE`, whose latent is 32 wide.
3. `pipeline.train_autoencoder(train_loader, autoencoder, n_epochs=500, lr=1e-4, weight_decay=1e-6, gradient_clip=5)` -- *The autoencoder*
   one step per `NeighborLoader` mini-batch.
4. `pipeline.get_recon(adata, autoencoder, apply_normalize=False)` -- *The autoencoder*
   write the latent and the reconstruction; `MinMaxNormalize` then scales the latent to [-1, 1].
5. `pipeline.train_denoiser(train_loader, denoiser, DDPMScheduler(num_train_timesteps=1000), lr=1e-4, weight_decay=1e-6, gradient_clip=5, n_epochs=1000)` -- *The denoiser*
   `SpaUNet1DModel` learns the noise on the latent the second `prepare_dataset(use_rep='normalized_latent')` wraps around `division=125` codes.
6. `pipeline.simulate(denoiser, autoencoder, spatial_coord=..., noise_scheduler=...)` -- *Sampling*
   start from N(0, 1) at every spot, run the schedule, decode a fresh slice.

The port trains on a normalised, 3,000-HVG matrix where the authors' `cli.py` feeds raw counts, for tens of epochs rather than 500, hands the denoiser the unnormalised latent in one whole-slice batch instead of min-max-scaled `NeighborLoader` mini-batches, and the L2 driver stops after the denoiser, so no sampled slice is drawn or scored.
