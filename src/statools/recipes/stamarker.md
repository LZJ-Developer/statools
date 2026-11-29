# stamarker: the tutorial's path

The call sequence of the authors' tutorial on Human DLPFC 151507 (`pipeline.py`'s procedure on
its Human-DLPFC-10x-Visum case), in the order it runs it. This repository's
`tools/run_l2_stamarker.py` reproduces the domain half; numbers are in `docs/acceptance.md`.

1. `compute_spatial_net(ann_data, rad_cutoff=150)` -- *Spatial network*
   store the radius graph in `uns['Spatial_Net']`, the graph every member trains on.
2. `STAMarker(n=5, save_dir, config)` then `train_auto_encoders(data_module)` -- *Ensemble*
   train five leaky-attention graph autoencoders, one seed per member; the paper's n is 20.
3. `clustering(data_module, "mclust", cluster_params)` -- *Clustering*
   mclust EEE on each member's 30-d embedding at 7 domains.
4. `consensus_clustering(n_clusters=7)` -- *Consensus*
   co-association across members, cut by average linkage into 7 domains.
5. `train_classifiers(data_module, n_class)`, `compute_smaps(...)`, `select_svgs(..., alpha=1.5)` -- *Markers*
   classifier on the consensus labels, saliency backpropagated to expression, genes cut at mean + alpha*std.

The domain driver stops at the consensus partition (the marker stage is `tools/run_l2_stamarker_markers.py`); it ranks 3,000 HVGs with `seurat` on the normalised matrix and derives the radius, where the tutorial uses `seurat_v3` and `rad_cutoff=150`.
