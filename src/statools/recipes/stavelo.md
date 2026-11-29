# stavelo: the tutorial's path

The call sequence of the authors' tutorial (`stavelo/T1_Human_DLPFC_Visium_151676.md`), in the order it
runs it. The source repository's `tools/run_l2_stavelo.py` reproduces this path on the tutorial's
DLPFC slice; its record is in that repository's `docs/acceptance.md`.

1. `adata_raw = adata_raw[adata_raw.obs_names.isin(adata.obs_names)]` -- *Read data*
   keep the annotated Visium spots that are also in the loom.
2. `stv.filter_and_normalize(adata, min_shared_counts=2, n_top_genes=1000)` -- *Run model*
   filter on shared counts, scale each layer by its median, select genes by dispersion.
3. `stv.Cal_Spatial_Net(adata, rad_cutoff=150)` -- *Run model*
   build the radius graph over the spot coordinates.
4. `adata = stv.train_STAVelo(adata, loss_type='cosine', w1=1, w2=1, random_seed=1234, device='cuda:0')` -- *Run model*
   fit the rate head on the two cosine losses and write `layers['velocity']` and `obsm['rate']`.

The port re-implements `filter_and_normalize` and the observed `W @ X - X` moments instead of importing scvelo, and stops at the gene-space velocity: `velocity_graph`, `velocity_embedding_stream`, `latent_time` and PAGA are not ported.
