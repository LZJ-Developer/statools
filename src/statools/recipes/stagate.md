# stagate: the tutorial's path

The call sequence of the authors' tutorial (`stagate/T1_DLPFC.md`), in the order it
runs it. the source repository's `tools/run_l2_stagate.py` reproduces this path on a tutorial
section; the numbers it produces are in that repository's `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(adata, flavor='seurat_v3', n_top_genes=3000)` -- *Preparation*
   rank genes on raw counts.
2. `sc.pp.normalize_total(adata, target_sum=1e4)` -- *Preparation*
   library-size normalise the selected genes.
3. `sc.pp.log1p(adata)` -- *Preparation*
   log transform.
4. `STAGATE.Cal_Spatial_Net(adata, rad_cutoff=150)` -- *Constructing the spatial network*
   build the spatial graph.
5. `STAGATE.train_STAGATE(adata, alpha=0)` -- *Running STAGATE*
   train the graph autoencoder (alpha=0: no reconstruction term).
6. `STAGATE.mclust_R(adata, used_obsm='STAGATE', num_cluster=7)` -- *Running STAGATE*
   cluster the embedding into domains.
