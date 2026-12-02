# stamo: the tutorial's path

The call sequence of the authors' tutorial (`stamo/Tutorials/Tutorial1_RNA_H3K27ac.ipynb`), in the order it runs it. `tools/run_l2_stamo.py` reproduces it on the tutorial's P22 pair; what that run produced, and what it is not, are in `docs/acceptance.md`.

1. `sc.pp.highly_variable_genes(strna, n_top_genes=5000)` -- *RNA modality*
   keep 5,000 RNA genes as the anchor modality.
2. `Epigenome_preprocess([strcut], n_peak=100000)` -- *CUT&Tag modality*
   100,000 peaks through the LSI block (`utils.py:1165`).
3. `Cal_Spatial_Net(adata, rad_cutoff=1.3)` -- *Spatial graph*
   one radius graph per modality, in P22 array units.
4. `genomics.rna_anchored_guidance_graph(rna, cuttag)` -- *Genomic guidance*
   gene-to-feature edges from the GTF via bedtools (`genomics.py:473`).
5. `models.train(adatas, graph, init_kws={'latent_dim': 50}, fit_kws={'max_epochs': 300, 'align_burnin': 50, 'data_batch_size': 128})` -- *Training*
   pretrain, pair the anchors with FGW, then fine-tune.
6. `sc.tl.leiden(joint_latent, resolution=1.3)` -- *Domains*
   partition the joint latent the notebook's way.

Two runs sit behind those numbers. `tools/run_l2_stamo.py` executes the upstream package through the workbench runner and scores domains with the workbench's tied-GMM engine at 7 instead of the notebook's leiden. `tools/run_l2_stamo_port.py` is this port on the same two files, with three deviations of its own: one fit stage instead of pretrain -> FGW -> fine-tune, log1p counts instead of the LSI block at step 2, and mclust EEE at 7 instead of leiden. Both runs and both ARIs are in `docs/acceptance.md`; because of the deviations the ARI pair is a size, not a ranking.
