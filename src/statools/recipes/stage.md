# stage: the tutorial's path

The call sequence of the authors' tutorial (`stage/Tutorials/T1_DLPFC_recovery.ipynb`), in the order it runs it. `tools/run_l2_stage.py` reproduces it on the tutorial's 151676 section; the paired numbers, 0.133 for the port's `decoder(coords)` against upstream's 0.168, are in `docs/acceptance.md`.

1. `recovery_coord(adata, down_ratio=0.5)` -- *Preparing the run*
   draw the half of the spots the tutorial trains on (`utils.py:136`).
2. `get_data(adata, experiment='recovery', sample_index=..., path1=...)` -- *Preparing the run*
   take the highly variable column and the normalised matrix; the driver selects 3,000 genes with `_prepare(..., 'seurat')`.
3. `normed_coor_df = coor_df / coord_sf` -- *Preparing the run*
   scale the 10x array grid (`array_col, array_row`) by 77 into the latent's range (`model.py:189-194`).
4. `latent = encoder(xdata, relu); xrecon = decoder(latent, relu)` -- *Training*
   one Adam step on `0.1 * latent_loss + 0.1 * w_recon * recon_loss`, with `w_recon=w_w=w_l1=0.1` and `batch_size=512`.
5. `generate_profile = decoder(normed_fill_coor_df, relu)` -- *Recovery*
   decode every spot from its coordinate alone, no encoder (`model.py:270`).
6. `pearsonr(adata_stage[:, gene], adata[:, gene])` -- *Score*
   the per-gene Pearson across spots that the tutorial's boxplot is drawn from.

The port's kernel keeps no running batch-norm estimates, so its `decoder(coords)` readout decodes with the batch's statistics where upstream decodes in eval mode, and it prints the encoder round trip beside it, which is not the tutorial's path.
