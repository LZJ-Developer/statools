# stascan

## Use when
- The user has a prior cell-type labelling for some spots of an
  H&E-stained Visium section and asks for a class for every spot from
  morphology alone.
- The user wants the model's held-out accuracy on that prior alongside
  the map, so the annotation can be read as a classifier with a
  measured error rate rather than as an oracle.
- The prior is the tutorial's `joint` set (spots where two
  prelabellings agree), built by the caller before this call.

## Not for
- De-novo domains with no prior labels: use stagate or stamarker; this
  tool is supervised and refuses to run without a prior.
- A section with no H&E image in the coordinates' pixel frame: this
  tool cannot run at all, and the refusal names the frame correction.
- Gene-level or expression-based questions: use stavag or stamarker.
  The entry never reads the expression matrix, only the image, the
  coordinates and the prior labels.
- The tutorial's hex-lattice gap ("imputed") predictions or Module 2
  pseudo-labelling: not ported and not claimed.

## Writes
- `data.obs['stascan_label']`: the predicted class name per spot, for
  every spot in the input (read off the prior class set).
- `data.obs['stascan_class']`: the 0-based index into `classes`.
- `data.obsm['STASCAN_probabilities']`: the `(n_spots, n_classes)`
  softmax the label was read from.
- `data.uns['STASCAN_summary']`: the same summary the array form
  returns -- the class counts, the train/validation split, the
  epoch trace and the held-out accuracy -- so the object form does not
  lose it.
- `data.uns['statools']`: the provenance and the run record.
  The array form returns the same arrays in a `StascanResult`.

Measured facts, and what is not claimed
  On the Fawkner bowel slide the L2 driver reproduces the tutorial's
  split exactly (288 prior spots, four classes 25/76/7/180, 231 train /
  57 validation) and reaches **val_accuracy 0.8596 = 49/57** at 200
  epochs against the tutorial's **0.8772 = 50/57**. The validation rows
  are prior spots held out from the same prior, not a second annotation
  or a biological replicate, and upstream leaves the split unseeded, so
  the 57 are one draw. This entry does not claim a whole-section
  cell-type accuracy, a per-class recall the tutorial never prints, or
  the hex-gap predictions. At the default 224 the torch comparison is
  undecidable (11 pooling windows at risk); the decidable 32^2 case is
  what `tools/torch_diff_stascan.py` passes.

The tutorial's training crops are augmented with a random affine and a
horizontal flip; the L2 driver -- whose 0.8596 this entry reports --
trains on the fixed crops, and this entry follows the driver. The
classifier head is a fresh He-normal draw, not a Keras initialisation.

```python
>>> import numpy as np
>>> gx, gy = np.meshgrid(np.arange(10) * 40.0 + 100,
...                      np.arange(10) * 40.0 + 100)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
>>> image = np.random.RandomState(1).randint(0, 256, (600, 600, 3), np.uint8)
>>> prior = np.array(["A", "B"] * 50)
>>> res = stascan({"coords": coords, "prior_labels": prior}, image=image,
...               crop_size=20, patch_size=32, n_epochs=1, batch_size=8)
>>> res.labels.shape, res.probabilities.shape, res.classes.tolist()
((100,), (100, 2), ['A', 'B'])
>>> res.provenance["tool"], res.provenance["seed"]
('stascan', 1234)
```

## Before you run this

**The input must carry**

- an image directory and a prior labelling (refused as `missing_prior`)
- coordinates for the spots the image covers (refused as `missing_spatial`)

**A wrong answer looks like**

- a readout taken at 50 epochs: 0.7193 against 0.8596 at 200
- accuracy on the spots the patch model trained on

**Cost.** GPU; 249 ms/step at 224^2 x 32 (RTX 5090, shared card); the tutorial's 200 epochs take 273 s. Convolution-bound

**Parity with upstream.** `close` -- validation 49/57 = 0.8596 against the tutorial's 50/57 = 0.8772 (docs/acceptance.md, STASCAN row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object with obs/obsm/layers (coordinates in obsm[spatial_key], one prior label per spot in obs[prior_key]), or a dict with 'coords' (n x 2 image pixel positions) and 'prior_labels' (n,). |
| `image` | Any | required |  | H&E pixels, (height, width, 3), in the same pixel space as the coordinates: a uint8 array scaled by 1/255, or a float array already in [0, 1]. Load it before calling (for example np.asarray(Image.open(path).convert('RGB'))); PIL is not a dependency of this package, and a grayscale array is refused rather than silently broadcast. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the image's pixel frame: x is the column, y the row. |
| `prior_key` | str | None | None |  | obs column holding one prior label per spot, blank for a spot that is not a prior. Required for the object form; the dict form reads 'prior_labels' when it is omitted. This entry trains on the labels it is given, so building the tutorial's 'joint' prior from two prelabelling files is the caller's preparation. |
| `crop_size` | int | `40` | 4 .. 200 | Pixel radius of the patch cropped at every spot; the patch is 2 x crop_size square. The patch must fit inside the image, or the call is refused with a frame correction. |
| `patch_size` | int | `224` | 32, 64, 96, 128, 160, 192, 224 | Side the patch is resampled to. 224 is the tutorial's target and the only value the Keras VGG16 conv stack is normally run at; the smaller values run the same kernels at a reduced resolution for cheap checks and are not the tutorial's network. The head's fan-in follows from this side, as at the kernel's own 512*7*7 for 224. |
| `n_epochs` | int | `200` | 1 .. 500 | Training epochs, each one pass over the shuffled prior crops followed by a validation pass. The default is the L2 driver's measured 200, where val_accuracy is 49/57; at the driver's earlier 50-epoch default it was 0.7193 and the 7-spot Neural class was never predicted. |
| `batch_size` | int | `32` | 1 .. 256 | Patches per SGD step; the kernel's buffers are sized for this many, so a smaller value lowers the device memory. |
| `lr` | float | `0.001` | 1e-05 .. 0.1 | SGD learning rate; the tutorial's optimizer is SGD with momentum 0.9 and no weight decay. |
| `validation_fraction` | float | `0.2` | 0.05 .. 0.5 | Share of each prior class held out for validation (Shuffler.Dataset_divider moves int(n * fraction) per class). A class with fewer than 5 prior spots can yield no validation row; the summary then reports the accuracy as absent rather than as zero. |
| `seed` | int | `1234` |  | Seed for the classifier head's initialisation and the kernel's dropout draws; same-seed runs repeat on this device path. |
| `split_seed` | int | `0` |  | Seed for the per-class validation split and the per-epoch shuffle. It is separate from 'seed' because the L2 driver used RandomState(0) for both while the model's head and dropout used 1234; the tutorial leaves its own split unseeded, so the 57 validation rows are one draw. |
| `image_scale` | float | `1.0` | 0.0001 .. 100.0 | Multiplier from the coordinate unit to image pixels; it scales the coordinates only, the image is never resampled. 1.0 means the coordinates already are image pixels. Space Ranger stores full-resolution pixels while many sections ship a hires image, so the two frames differ by a factor this entry cannot recover; an out-of-frame call is refused with the factor that would fit this slice when one exists. |
| `weights` | str | None | None |  | Path to the authors' Keras VGG16 no-top HDF5 file. None searches the .statools/cache directory beside the checkout, as the L2 driver does. The file is read with h5py (pip install statools[keras]); Keras and torch are never imported, and torchvision's IMAGENET1K_V1 is a different checkpoint, so it is never substituted. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `crop_size` -- no computable basis; name the evidence: STASCAN demo1.md:36: crop_size = 40 (the Vignettes' own Module 1 value); tools/run_l2_stascan.py crops the same 80x80 window before resizing it to 224.
- `n_epochs` -- no computable basis; name the evidence: tools/run_l2_stascan.py: 200 epochs, 231 train / 57 validation, val_accuracy 0.8596 = 49/57; the same driver at 50 epochs: 0.7193 (36/57), which reads as a budget, not a defect.
- `batch_size` -- no computable basis; name the evidence: model.BuildModel sets batch_size = 32, and the L2 driver runs batch_size 32; kernels/stascan_net.StascanNet sizes its activations and gradients for the batch_size.
- `lr` -- no computable basis; name the evidence: model.BuildModel.base_model: SGD(lr=1e-3, momentum=0.9), the value the L2 driver runs; tools/run_l2_stascan.py passes the same 1e-3.
- `validation_fraction` -- no computable basis; name the evidence: preparation.Shuffler.Dataset_divider: int(len(images) * shuffle_scale) per class, shuffle_scale=0.2 by default; the tutorial's 25/76/7/180 prior classes give 5+15+1+36 = 57 validation rows.
- `seed` -- no computable basis; name the evidence: tools/run_l2_stascan.py constructs RandomState(1234) for the head; StascanNet(seed=1234) draws the dropout masks from the same seed.
- `split_seed` -- no computable basis; name the evidence: tools/run_l2_stascan.py: rng = RandomState(0) for the per-class split and perm_rng = RandomState(0) for the epoch order; upstream's np.random.shuffle is unseeded (preparation.py:403).
- `image_scale` -- no computable basis; name the evidence: the product card documents image_scale as the factor that puts full-resolution Space Ranger coordinates on a hires image; tools/run_l2_stascan.py reads the full-resolution positions file, so its own scale is 1.0.

## What you get
**Array/dict form** returns `StascanResult`: `labels` (ndarray), `class_index` (ndarray), `probabilities` (ndarray), `classes` (ndarray), `history` (dict), `summary` (dict), `provenance` (dict).
**AnnData form** writes:

- `data.obs['stascan_label']` -- the predicted class name per spot, for every spot in the input (read off the prior class set)
- `data.obs['stascan_class']` -- the 0-based index into `classes`
- `data.obsm['STASCAN_probabilities']` -- the `(n_spots, n_classes)` softmax the label was read from
- `data.uns['STASCAN_summary']` -- the same summary the array form returns -- the class counts, the train/validation split, the epoch trace and the held-out accuracy -- so the object form does not lose it
- `data.uns['statools']` -- the provenance and the run record

## The tutorial's path

The call sequence of the authors' tutorial (`stascan/demo1.md`), in the order it
runs it. The source repository's `tools/run_l2_stascan.py` reproduces this path
on a tutorial slide; its record is in that repository's `docs/acceptance.md`.

1. `step1 = preparation.Generator(result_dir, position, image, crop_size=40)` -- *Preparation*
   collect the raw, prior and imputed spot patches.
2. `prior_spot = step1.PriorSpot_generator(prelabel_path, strategies='joint')` -- *Preparation*
   crop a 2 x `crop_size` patch at each spot whose two prelabellings agree, and keep its class.
3. `step2.Dataset_divider(prior_spot, shuffle_scale=0.2)` -- *Preparation*
   move 20% of each prior class to the test set.
4. `step3.base_model(traindata_path, testdata_path, result_dir, n_class, lr=1e-3, epochs=50)` -- *Training*
   fine-tune the VGG16 conv stack with SGD and cross-entropy.
5. `step4.prediction(prior_spot, result_dir + "/ImputedSpot", ...)` -- *Prediction*
   label the imputed and raw spots from the trained model.

The port trains for 200 epochs without upstream's random affine/flip augmentation, and stops at held-out validation rather than the imputed- and raw-spot predictions.

## Where it lives

`statools.stascan` -- the schema above is emitted from this signature, so
`python -m statools schema stascan` is the authoritative copy at call time.
