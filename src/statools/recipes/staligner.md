# staligner: the tutorial's path

The call sequence of the authors' tutorial on four adjacent DLPFC sections (`train_STAligner.py:170-232`,
features at `Tutorial_DLPFC.md:70`), in the order it runs it. This repository's `tools/run_l2_staligner.py`
reproduces it on 151673-151676 (`--data=t2` runs the twelve); numbers are in `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=5000)` per section, before `ad.concat` -- *Features*
   rank raw counts per section and keep the columns every section selected (1,125 here).
2. `sc.pp.normalize_total(adata, target_sum=1e4)` then `sc.pp.log1p(adata)` -- *Features*
   normalise and log the shared block after subsetting, so its size factor is that block's total.
3. `ST_utils.Cal_Spatial_Net(adata, rad_cutoff=150)` per section, joined block-diagonally -- *Spatial network*
   one radius-150 graph per section, edge indices offset so no edge crosses sections.
4. `loss = mse(rec, x)` for `pretrain_epochs=500`, then `loss + TripletMarginLoss(margin=1.0, p=2)` -- *Training*
   reconstruction only first, then the triplet term, its set rebuilt every 100 epochs from the model's own latent (`mnn_utils.create_dictionary_mnn`).
5. `ST_utils.mclust_R(adata, num_cluster=7)` -- *Clustering*
   the tutorials' engine, so one label means the same region in every section.

The driver appends self-loops that upstream's `Cal_Spatial_Net` leaves commented out, and takes the tutorial's per-section `seurat_v3` feature block by default (`--prep=port` swaps in the tool's own normalised-variance ranking).
