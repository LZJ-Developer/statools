# stalocator: the tutorial's path

The call sequence of the authors' tutorial (`stalocator/T2_human_MTG_DLPFC.md`), in the order it
runs it. the source repository's `tools/run_l2_stalocator.py` reproduces this path on a tutorial
section; the numbers it produces are in that repository's `docs/acceptance.md`.

1. `adata_sc=sc.read_h5ad(os.path.join(sc_data_path,"Reference_MTG_RNAseq_all-nuclei.2022-06-07.h5ad"))` -- *Read data*
   Load the scRNA-seq reference as an AnnData carrying obs['celltype']; the runner reads the card's `reference` h5ad the same way (stalocator.py:232)..
2. `experiment_path="T2_MTG"` -- *Run model*
   Set up the experiment's output location; the runner creates model/, data/ and raw/ under the run directory before constructing the model (stalocator.py:298-302)..
3. `model = STALocator.model.Model(resolution="low", batch_size=200, train_epoch=10000, cut_steps=0.5,` -- *Run model*
   Build the low-resolution model: cut_steps=0.5, sf_coord=6000, location='spatial', and the T2 loss weights lambdacos=2, lambdaSWD=5, lambdalat=10, lambdarec=0.1 (stalocator.py:304-328)..
4. `model.preprocess(adata_sc, adata_ST)` -- *Run model*
   Preprocess the reference and the section together and fix the HVG feature set; the runner passes the same two frames plus hvg_num (stalocator.py:331)..
5. `model.train()` -- *Run model*
   Train the adversarial integration branch (first half of the epochs) and then the location-supervised branch (stalocator.py:336-339)..
6. `model.eval()` -- *Run model*
   Evaluate: predict a section coordinate for every reference cell (map_A) and a location for every spot (map_B); the runner calls eval with retain_prop (stalocator.py:348)..
