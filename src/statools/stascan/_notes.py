"""STASCAN as a public entry point: cell types from H&E patches, a prior teaches it.

The authors' Module 1 is one supervised classifier over image patches
(``STASCAN/run_STASCAN.py``, ``Module.UnseenSpot``):

1. crop a ``2 x crop_size`` square at every on-tissue spot's pixel coordinate
   (``preparation.Generator.SpotImage_generator``);
2. resample it to 224 with PIL's NEAREST filter, RGB scaled to [0, 1] and no
   mean subtraction (``model._SpotDataset``);
3. keep the "prior" spots -- the tutorial's ``joint`` strategy keeps a spot
   when Seurat's and Cell2location's dominant labels agree
   (``preparation.py:204-224``);
4. divide every prior class 80/20 (``Shuffler.Dataset_divider``) and fine-tune
   the torchvision VGG16 conv stack carrying the exact Keras no-top kernels on
   the 231 training crops, with SGD(lr=1e-3, momentum=0.9) against
   cross-entropy (``BuildModel.base_model``/``_fit``);
5. predict every spot (``BuildPrediction.prediction``).

The kernels are ``kernels/stascan_net/``: thirteen VGG16 convolutions, five
max pools, the classifier head, the backward and one SGD step. They are
imported inside the training call, never at module level, so
``import statools.stascan`` loads neither wgpu nor h5py. The conv weights are
read from the authors' ``vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5``
with h5py (no Keras, no torch); the classifier head is initialised here,
because that file carries no head.

The vendored ``model.py`` is already this repository's torch transcription of
the Keras trainer, so "the authors' configuration" below means the recipe that
transcription reproduces; every number quoted here is the port's.

Measured facts (``docs/acceptance.md``, ``tools/run_l2_stascan.py``)
--------------------------------------------------------------------
On the Fawkner bowel slide (demo1: 346 on-tissue spots from
``tissue_positions_list.csv``, ``A6.jpg`` 9781 x 9960) the split is the
tutorial's exactly: 288 prior spots, four classes (25/76/7/180), 231 train / 57
validation. At 200 epochs (273 s) the port's ``val_accuracy`` is **0.8596 =
49/57** against the tutorial's **0.8772 = 50/57** -- one validation spot. The
earlier 0.7193 was the driver's 50-epoch default; 231 crops reach training
accuracy 1.000 by epoch 200 either way, and 50 epochs never predicts the
7-spot Neural class.

The 224^2 forward is where the torch comparison becomes undecidable, and the
instrument says so instead of passing: ``tools/torch_diff_stascan.py`` reports
11 pooling windows at risk (2 argmax differences) and 4 pre-ReLU activations
at risk (2 masks differing), up to 20.4x their bar, printed as a witness. At
32^2 the same authors' function is decidable and all eight counted rows pass,
worst 0.47x its bar (conv kernels 0.15x). The port's own conv backward is
2.6-5.6e-7 against a float64 recombination of its own float32 activations.

What the tutorial does not print, and this entry does not claim
--------------------------------------------------------------
The tutorial prints the training log and ``val_accuracy``; it prints no
per-class recall, no ARI, and no score on the non-prior spots -- there are no
labels for them. The 57 validation rows are prior spots held out from the same
prior the model trains on: a draw of one annotation, not an independent
benchmark and not a biological replicate. Upstream leaves the split unseeded,
so the 57 are one draw. This entry reports the final held-out accuracy, the
loss/accuracy trace, and a probability per prior class for every input spot.
It does not claim a whole-section cell-type accuracy, the tutorial's Module 2
pseudo-labelling, or the hex-lattice gap ("imputed") predictions.

Deviations from the authors' configuration, all recorded
--------------------------------------------------------
* the epoch budget is 200, the L2 driver's measured value, where demo1's
  notebook sets 50 (``demo1.md:20``); at 50 the driver read 0.7193 = 36/57 and
  never predicted the 7-spot Neural class, so the budget is the difference
  between those two numbers, not a cosmetic default;
* no random affine/horizontal-flip augmentation: upstream's ``_SpotDataset``
  augments the training crops, the L2 driver (whose 0.8596 this entry reports)
  did not, and this entry follows the driver -- so 0.8596 is a
  no-augmentation number;
* the classifier head is the L2 driver's He-normal draw from
  ``RandomState(seed)``, not Keras' default initialiser; the head is fresh in
  every reproduction of this model, so this changes which head, not whether
  one is used, and its effect was not measured;
* prior classes are ordered by ``np.unique`` (sorted); upstream enumerates
  them in the prelabelling header's order, so the per-class validation draw
  differs from the driver's even at the same split seed (the 57-row count is
  unchanged because the per-class counts are);
* the prior is an input here: building it from ``Cell2location_prelabelling.txt``
  and ``Seurat_prelabelling.txt`` under the ``joint`` strategy is the caller's
  preparation, as is loading the H&E image. Taking all 346 labelled spots
  instead of the 288 joint priors is a different experiment (70 validation
  rows, not 57);
* ``patch_size`` below 224 runs the same kernels at a reduced resolution for
  cheap checks; it is not the tutorial's resize target;
* the image arrives as an array; opening ``A6.jpg`` and converting it to RGB is
  the caller's step, because PIL is not a dependency of this package.

Two input forms, one result, as in every other entry point: an AnnData-like
object (``obs``/``obsm``/``layers``, duck-typed) is written in place; a dict of
arrays returns a :class:`StascanResult`. There is no ``n_domains``: this tool
does not cluster, so no domain count or ARI is part of its contract.
"""


# The tutorial's Module 1 recipe: demo1.md:36 `crop_size = 40` (a pixel
# radius), the `_SpotDataset` resize to 224, `BuildModel.base_model`'s
# SGD(lr=1e-3, momentum=0.9) at batch 32, `Dataset_divider`'s per-class 20%
# test split, and the tutorial's seed 1234. The L2 driver (the only measured
# protocol) uses 200 epochs and RandomState(0) for the split and the per-epoch
# shuffle.
CROP = 40
PATCH_SIZE = 224
PATCH_SIZES = (32, 64, 96, 128, 160, 192, 224)
N_EPOCHS = 200
BATCH = 32
LR = 1e-3
MOMENTUM = 0.9
VALIDATION_FRACTION = 0.2
SEED = 1234
SPLIT_SEED = 0
IMAGE_SCALE = 1.0

# STASCANNet's classifier: Linear(512*7*7, 256) -> ReLU -> Dropout(0.5) ->
# Linear(256, n_class). The conv stack's shapes live in the kernel.
HIDDEN = 256
DROP = 0.5

# The tutorial's own bar, and the two counts its 0.8772 implies (50/57).
TUTORIAL_ACC = 0.8772
TUTORIAL_CORRECT = 50
TUTORIAL_VAL = 57

# The commit the vendored, patched source is pinned to (upstream/MANIFEST.json).
UPSTREAM_COMMIT = "c74f6997d3eb343e2ca6e717d65e0fda2518650a"

# The Keras no-top checkpoint `keras_conv_weights` reads, and the filename the
# L2 driver's `default_weights` searches for.
WEIGHTS_FILE = "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5"

# A prior label that names no class: the same set `stamarker._truth_mask`
# treats as blank, so a missing label cannot become the class "nan".
BLANK = ("", "nan", "NaN", "None", "NA")

