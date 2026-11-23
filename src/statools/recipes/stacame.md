# stacame: the tutorial's path

The call sequence of the authors' tutorial (`stacame/Tutorial1_DLPFC.md`), in the order it
runs it. the source repository's `tools/run_l2_stacame.py` reproduces this path on a tutorial
section; the numbers it produces are in that repository's `docs/acceptance.md`.

1. `STACAME_processer = STACAME.STACAME_processer(root_data_path=root_data_path,` -- *Process of datasets*
   Configures the processer: per-section radius spatial graph, ortholog column, normalisation and HVG counts..
2. `adata_dict, triplet_ind_species_dict, edge_ndarray_species, adata_whole = STACAME_processer.load_process_adata()` -- *Process of datasets*
   Builds each section's neighbour graph and returns the per-section data, cross-species triplets and concatenated matrix..
3. `sc.pp.highly_variable_genes(adata_whole, flavor='seurat_v3', n_top_genes=3000)` -- *Process of datasets*
   Selects 3000 seurat_v3 HVGs on the concatenated matrix for the auxiliary branch..
4. `sc.tl.pca(adata_whole, svd_solver='arpack', n_comps=50)` -- *Process of datasets*
   Computes the 50-component PCA the trainer uses as its auxiliary reference..
5. `adata_whole = adata_whole[:, adata_whole.var.highly_variable].copy()` -- *Process of datasets*
   Restricts the auxiliary matrix to those HVGs so it matches the PCA..
6. `adata_whole.X = scipy.sparse.csr_matrix(adata_whole.X)` -- *Process of datasets*
   Stores the HVG matrix as CSR for batched indexing during training..
7. `trainer = STACAME_trainer(adata_dict, ` -- *Running STACAME*
   Configures STAGATE pretraining plus joint training with the triplet, MMD, GAN and structure terms..
8. `adata_species_dict = trainer.run()` -- *Running STACAME*
   Runs the pretrain and joint epochs and returns each section carrying obsm['STACAME']..
9. `adata_embedding = merge_embedding(adata_dict, key_umap = 'STACAME')` -- *Save embeddings*
   Merges the sections into one AnnData whose obsm['STACAME'] is the joint embedding..
10. `STACAME.mclust_R(adata_embedding, num_cluster=num_clusters, used_obsm='STACAME')` -- *Visualization of shared mclust clusters and ARI*
   Clusters the joint embedding with mclust at a fixed cluster count to give the domains..
