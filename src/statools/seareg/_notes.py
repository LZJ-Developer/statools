"""SEAREG design notes and constants as a public entry point: propagation, sampled BPR, domains.

The engine is ``kernels/seareg/`` (two-layer LightGCN over the spot/peak block
adjacency, grouped sampled BPR, Adam, optional spatial and motif terms). This
module is the host side the tutorials' drivers did by hand for one fixed case:

* read a spot x peak count matrix and its coordinates;
* filter peaks the way the upstream preprocessing does (genomic intervals whose
  binary cell frequency stays inside ``[max(1, n*r), n*(1-r)]``);
* build the three graphs -- the block adjacency, the radius graph on the
  coordinates, and (when motifs are supplied) the peak/motif block;
* run the same schedule the tutorials use (one optimizer step per shard,
  negatives refreshed on a schedule, resharding every 100 epochs);
* cluster the propagated spot embedding into domains;
* when motifs are supplied, propagate them through the peak/motif block the
  way upstream does -- ``kout = k1 + k2`` -- and report each motif's cosine
  contrast to every domain (``analysis.py``'s motif branch);
* always, report the propagated peak table and each peak's cosine contrast to
  every domain -- the table the downstream regulatory analysis ranks peaks on
  (``seareg_regulatory`` does the selection and the interval gate).

``r_dna`` weights the peak half of each ``D`` application only; the motif
half of the propagation and the motif table's gradient are unweighted, as in
``model.py``'s ``p1 = p1 + r_dna * p1d`` / ``k1 = split(...)[1]`` pair. Domains
and embeddings are model-inferred; the peak counts this tool reads are
measured; nothing is imputed, and the motif contrast is a model readout, not a
measured binding.

Two input forms, one result, same as every other public tool: an AnnData-like
object is written in place and returned, a dict of arrays returns a Result.
"""

from __future__ import annotations

UPSTREAM_COMMIT = "ebb3a689f601fb31987421994bea6de6c53358a3"

# Upstream's model and optimiser settings (seareg/train.py, model.py): 64-d
# tables, Adam at 1e-3, ego L2 1e-3, motif-decay 1e-5 with alpha 0.5, global
# gradient clip 0.5 and the motif-row cap at 2x the floor.
DIM = 64
LR = 1e-3
DECAY = 1e-3
DNA_DECAY = 1e-5
DNA_ALPHA = 0.5
CLIP = 0.5
KMER_CAP = 2.0
# `graph.py`'s weight on the motif term.
DNA_WEIGHT = 0.1

# The authors' peak filter (`preprocessing.py`): these are the two ratios, not
# a tunable knob. A peak seen in too few spots cannot be a positive, and one
# seen in nearly every spot cannot tell any two regions apart.
PEAK_RATIO_SMALL = 0.01
PEAK_RATIO_LARGE = 0.005
SMALL_SLICE = 2500


