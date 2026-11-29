# seareg: the tutorial's path

The call sequence of the authors' tutorials (`seareg/train.py` and `model.py` for T1-T5,
`seareg/multislice/balanced.py` for T6), in the order the driver runs it. This repository's
`tools/run_l2_seareg.py` reproduces each case's data, schedule and seed; numbers are in `docs/acceptance.md`.

1. `python tools/seareg_graphs.py ME13_joint_2187` -- *Building the graphs* (prerequisite)
   keep peaks by binary cell frequency; build the block adjacency, radius spot graph, `rs`/`rd`.
2. `g = C.load(case)` then `model = LightGCN(dev, ns, npx, dim=64, seed=1234)` -- *Single slice (T1-T5)*
   read the compiled counts and graphs; initialise the spot/peak tables from numpy's RNG.
3. `model.step(lr=1e-3, weight_decay=0.0, ego=True, clip=0.5, kmer_cap=2.0)` -- *Single slice (T1-T5)*
   one clipped Adam step per shard: grouped sampled BPR plus `decay` times the weighted ego L2.
4. `gate.refresh(h, g["spatial"])` after `first_layer_message(model, full, ns, dim)` -- *Multislice (T6)*
   20 balanced updates per epoch over four slices; the depth gate refreshes every 50 epochs.
5. `model.propagate()` then `np.savez_compressed(export, ...)` -- *Export*
   the spot and peak tables, and with motifs `kout = k1 + k2` plus the motif table.

The driver stops at the epoch table; the domain readout is `tools/seareg_domains.py`, and the analyses beyond the motif contrast are not ported.
