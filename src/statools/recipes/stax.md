# stax: the tutorial's path

The call sequence of the authors' tutorial (`Github_Tutorials/1_STAX_single_slice.ipynb` at
zhanglabtools/STAX, cells 38-39), in the order it runs it. This repository's
`tools/run_l2_stax.py` reproduces it on the twelve DLPFC sections; numbers are in `docs/acceptance.md`.

1. `sta.pp.process_adata(data_list, n_top_features=5000, norm=True, scale='log', target_sum=1e4)` -- *Preparation*
   seurat_v3 HVG on the raw counts, then normalise the whole matrix and subset it.
2. `sta.pp.process_graph(adata, data_list, cutoff_list=[150])` -- *Preparation*
   radius-150 graph on the coordinates, stored with its self-loops.
3. `sta.model.STAX(adata, n_epoch=300, batch_size=len(adata), random_seed=0)` -- *Training*
   train the dual-head variational graph autoencoder and read the 16-d latent mean.
4. `sta.tl.mclust_R(adata_STAX, used_embedding='X_STAX', n_clusters=7)` -- *Clustering*
   mclust domains (5 for 151669-151672, 7 elsewhere), then radius-50 majority smoothing.
5. `ari_score(Region, mclust)` -- *Evaluation*
   score the partition against the layer annotation; the tutorial reports the smoothed one.

The driver clusters the latent mean with the port's mclust EEE engine rather than R's `mclust_R`, reimplements the radius-50 smoothing, and prints the raw ARI beside the smoothed one.
