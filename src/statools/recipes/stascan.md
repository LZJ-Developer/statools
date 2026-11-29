# stascan: the tutorial's path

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
