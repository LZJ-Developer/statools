# stamapper: the tutorial's path

The call sequence of the authors' tutorial (`stamapper/Tutorials/Tutorial1_cell-type_annotation_on_scST_data_(with_pre-annotated_info).ipynb`), in the order it runs it. `tools/run_l2_stamapper_xfer.py` is the driver for this transfer task (`run_l2_stamapper.py` is the transductive fit, a different experiment) and reproduces the path on the tutorial's scST section; its numbers against the authors' own pipeline are in `docs/acceptance.md`.

1. `pipeline.training([adata_sc, adata_sp], dsnames, key_classes, batch_size=8192)` -- *Entry*
   run the annotation loop, once per `num` model.
2. `preprocess_aligned(adatas, key_class=key_class1, use_scnets=True, node_source='deg,hvg')` -- *Preparing the pair*
   join the reference and the section on shared genes and build the cell features.
3. `pp.filter_celltype_KNN(adata_sc, STAMapper_inputs, adata1, key_class1=key_class1)` -- *Preparing the pair*
   keep only same-label reference neighbours, the pairs `similar_to` is restricted to.
4. `main_for_aligned(..., do_normalize=True, batch_size=8192)` -- *Graph and training*
   normalise each block to its median library size, build the five-relation cell-gene graph (`make_whole_net`) and train the 12-head model on the reference's cells.
5. `gather_came_results(dpair, trainer, classes=classes, keys=keys, checkpoint='best')` -- *Readout*
   predict every section spot's class from the reference's label vocabulary.

The port's single `stamapper(section, reference=..., labels_key="celltype", n_epochs=500, batch_size=8192)` entry runs those four stages as one wgpu step. It keeps upstream's train-mode dropout on by default (`dropout_hidden=0.2` on each layer's activated output, embed layer included, and `dropout_attn=0.6` on the head's coefficients; 0 is the eval path the float64 reference is written against). It has no `num>1` ensemble. Given `cluster_key=`, a section clustering column, it picks the best epoch by AMI from epoch 100 on, which is `train_minibatch`'s rule without the `train_acc > 0.9` gate; without the column it falls back to the section's accuracy, and the provenance names which rule ran.
