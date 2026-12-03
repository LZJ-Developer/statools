"""The multislice adaptive depth gate, in numpy, away from torch.

A transcription of ``seareg/multislice/{gate,geometry,protection,coherence,
microgain}.py``. Everything here is *detached* evidence: it is recomputed on
the host at the first epoch and then every 50, and the training step only ever
reads the per-spot coefficients it leaves behind (a receiver coefficient, a
protected boundary, a coherence gain, and the 3% microgain budget).

The pieces, in the order the model calls them:

* ``initialize_gate`` -- a within-slice degree null: how roundabout is each
  spot's spot-peak degree compared with its neighbours, against
  ``n_permutations`` permutations of that same degree vector. The tail-excess
  estimator turns the two score distributions into a probability.
* ``refresh_gate`` -- the same test on the message the first layer actually
  sends (``P1``) instead of the degree, every 50 epochs.
* ``selective_geometry`` -- sector means around each spot: a boundary score,
  and the subset of spots whose eight cardinal sectors are all populated.
* ``protection`` -- cross-boundary risk: how much of each spot's correction
  points across its own boundary, from the sign of the cosine against the
  dominant normal.
* ``coherence`` -- how much of the clean neighbour message each spot can take
  in before the receiver runs out of room.
* ``microgain`` -- the fixed 3% displacement budget, quality-weighted.

Transcribed rather than imported: the package is read-only reference, and the
port has to run without torch. Each function keeps the upstream name and the
upstream argument order so the two can be compared line by line.
"""
EPS = 1e-8

GEOMETRY_NAMES = ("boundary", "valid_coverage", "edge_keys", "edge_sectors",
                  "edge_active")
GAIN_NAMES = ("local_delta", "capacity", "displacement_norm", "eligible",
              "consensus", "effective_delta")
MICRO_NAMES = ("quality", "outlier", "alignment", "valid", "center_distance",
               "background_residual", "capacity", "extra", "local_budget",
               "allocated_budget")
