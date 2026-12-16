# seareg

## Use when
- The input is a spot x peak count matrix with coordinates (spatial
  ATAC-seq or CUT&Tag) and the user wants a partition of the section.
- The user wants the two-layer spot/peak embedding SEAREG propagates,
  which later questions about a region's open peaks can be read against:
  the propagated peak table and each peak's contrast to every domain
  are written on every run.
- The user supplies a peak x motif annotation and wants the motif term
  included in training, and each motif's contrast to the domains.

## Not for
- A measured binding or activity score: the propagated motif table and
  its per-domain cosine contrast are model readouts, not a measurement.
- Differential accessibility between two regions: that is a comparison
  on the measured counts, not a model fit; use the region comparison.
- Imputed accessibility at unobserved peaks: no imputation is produced.
- A per-section independent model: pass slice_key and every section
  shares one training run through the adaptive depth gate.

## Writes
- `data.obs['seareg_domain']`: 0-based domain id per spot.
- `data.obsm['SEAREG']`: the (n, latent_dim) propagated spot embedding.
- `data.uns['seareg']`: the run's own numbers -- the peak filter,
  the graph statistics, the BPR history and the domain sizes.
- `data.uns['seareg_peaks']`: the propagated peak table (one row per
  kept peak) and each peak's cosine contrast to every domain
  (`domain`/`mean_in`/`mean_out`/`delta`). Ranking a domain's
  peaks on `delta` is the distal / regulatory readout's first step;
  :mod:`statools.seareg_regulatory` does the selection and the
  interval gate over the annotation's own flags.
- `data.uns['seareg_motif']` (only when motifs are supplied): the
  propagated motif table `kout`, the trained motif table, and the
  per-domain cosine contrast (`domain`/`mean_in`/`mean_out`/
  `delta`), each motif a row.
- `data.uns['statools']`: provenance.
  The array form returns the same in a `Result` (the peak block
  as `Result.peak_activity`; the motif block as
  `Result.motif_activity`).

The clustering engine is part of the result. `cluster` names it
(`"mclust_eee"`, the tutorials' engine, is the default) and
`provenance['params']['cluster']` carries the resolved name; quote that
name whenever you quote a domain count or an ARI, because another engine
partitions the same embedding differently. A callable is a test hook and
must be named with `cluster_name`.

```python
>>> import numpy as np
>>> rng = np.random.default_rng(0)
>>> gx, gy = np.meshgrid(np.arange(18) * 20.0, np.arange(10) * 20.0)
>>> coords = np.stack([gx.ravel(), gy.ravel()], axis=1)  # 180 spots, 20 apart
>>> blob = np.where(coords[:, 0] < 120, 0, np.where(coords[:, 1] < 100, 1, 2))
>>> x = (rng.random((180, 400)) < 0.1).astype(np.float32)
>>> x[:, :60] += (blob[:, None] == 0) * 3.0
>>> x[:, 60:120] += (blob[:, None] == 1) * 3.0
>>> res = seareg({"x": x, "coords": coords}, n_domains=3, n_epochs=10,
...               shards=4, cluster=lambda z, k: blob,
...               cluster_name="test_blob")
>>> res.embedding.shape[0], res.labels.shape
(180, (180,))
>>> res.provenance["tool"], res.provenance["seed"]
('seareg', 1234)
```

## Before you run this

**The input must carry**

- a spot x peak matrix: binned fragments are not peaks (refused as `invalid_data_type`)
- coordinates for the spatial graph (refused as `missing_spatial`)

**A wrong answer looks like**

- peaks dropped by the frequency window without anyone noticing -- the record's peak counts are where this shows
- a domain ARI quoted as a point: any two runs of the same data span 0.55-0.60, so the envelope is the result

**Cost.** GPU; 3.9-4.1x faster per step than the torch transcription on the same card (T1-T5)

**Parity with upstream.** `partial` -- T6 bpr 0.15536 vs recorded 0.15345; domain ARI spans 0.55-0.60 between runs; the motif->TF half is not ported (docs/acceptance.md, SEAREG row).

## Parameters

| name | type | default | range | what it is |
| --- | --- | --- | --- | --- |
| `data` | Any | required |  | AnnData-like object whose X is a spot x peak count matrix, or a dict with 'x' and 'coords'. |
| `spatial_key` | str | `spatial` |  | obsm key holding the spot coordinates, in the slice's own coordinate units. |
| `n_domains` | int | None | `7` | 2 .. 20 | Number of domains to partition the section into. The default is the count the authors' tutorial uses. None asks the engine's BIC sweep over G in 4..12 to choose instead -- on DLPFC that sweep does not recover the annotation's own count, so treat it as a reading. |
| `n_epochs` | int | `500` | 10 .. 2000 | Training epochs; each epoch is one optimizer step per shard. A pilot run cuts it to the floor. |
| `latent_dim` | int | `64` | 8 .. 256 | Width of the spot/peak tables (upstream: `dim`, 64). |
| `seed` | int | `1234` |  | Seed for the tables and sampler. GPU reductions can vary slightly between runs. |
| `lr` | float | `0.001` | 1e-05 .. 0.1 | Adam learning rate. |
| `decay` | float | `0.001` | 0.0 .. 1.0 | Weighted ego L2 coefficient on the initial tables. |
| `spatial_weight` | float | `0.5` | 0.0 .. 5.0 | Scale on the spatial propagation term (upstream's T1-T5 values are 0.2-0.5). |
| `spatial_neighbors` | int | `3` | 1 .. 20 | Spatial radius graph: the radius is this multiple of the slice's smallest nearest-neighbour distance (upstream: 3-4). |
| `radius` | float | None | None | 1e-09 .. 1000000000.0 | Radius of the spot graph in coordinate units; None derives it from the slice (spatial_neighbors x the smallest nearest-neighbour distance). |
| `slice_key` | str | None | None |  | obs column naming the section each spot belongs to. Two or more levels run SEAREG's multislice model (one sampler per section, balanced updates, adaptive depth gate); None runs the single-section model. |
| `updates_per_epoch` | int | `20` | 1 .. 200 | Multislice only: balanced updates per epoch, each visiting every section once (upstream T6: 20). |
| `gate_permutations` | int | `1000` | 10 .. 5000 | Multislice only: permutations behind the gate's degree null (upstream T6: 1000). |
| `slice_shards` | list[int] | None | None |  | Multislice only: one shard count per section, in the order the slice levels first appear (upstream T6: [10, 10, 20, 20]). None divides `shards` evenly. |
| `shards` | int | `10` | 1 .. 200 | One optimizer step per shard. The tutorials use 10 (E13) and 50 (P22); more shards means smaller steps. |
| `negative_refresh` | int | None | None | >= 0 | Epochs between negative draws. None uses 10 for a single section and 5 for multislice. Set 5 for the upstream single-section preset at up to 2,500 spots. Zero redraws only on resharding (every 100 epochs). |
| `pn_r` | int | `10` | 1 .. 50 | Triplets per sampled (spot, positive peak) group. |
| `motifs` | typing.Any | None | None |  | Optional binary peak x motif matrix, rows in the input's own peak order (dense or sparse). Supplies the DNA term; None runs without it and says so. |
| `motif_names` | list[str] | None | None |  | Optional motif ids, one per column of `motifs`; recorded in the summary, never used for arithmetic. |
| `cluster` | str | `mclust_eee` | mclust_eee | Clustering engine that turns the embedding into domains. 'mclust_eee' is the engine the tutorials use; it is the default. The engine is part of the result: quote it with every domain number, because another engine partitions the same embedding differently. A callable is accepted for tests and doctests only and must be named with cluster_name. |
| `cluster_name` | str | None | None |  | Name recorded for a custom cluster callable. Required when cluster is callable and refused when cluster names a built-in engine; the name travels in the provenance next to the domains it produced. |

## Choosing the defaults

The defaults below are choices, not facts of the method. Leaving one means saying what made it the value for this slice.

- `n_domains` -- no computable basis; name the evidence: an obs column whose levels you would accept as the answer; the tutorial's count, so an ARI is comparable to a published one; a stated biological prior.
- `spatial_weight` -- by `assay`: P22 ATAC -> 0.5, E13 ATAC -> 0.5, Tonsil ATAC -> 0.2, multislice embryo -> 0.3.
- `spatial_neighbors` -- 2--20 x the measured `nn_min`; aim 3--4.

## What you get
**Array/dict form** returns `SearegResult`: `embedding` (ndarray), `labels` (ndarray), `summary` (dict), `provenance` (dict), `motif_activity` (any), `peak_activity` (any).
**AnnData form** writes:

- `obsm['SEAREG']` -- the (n, latent_dim) propagated spot embedding.
- `obs['seareg_domain']` -- 0-based domain id per spot.
- `uns['seareg']` -- the run's own numbers: peak filter, graphs, BPR, sizes.
- `uns['seareg_peaks']` -- the propagated peak table and each peak's cosine contrast to every domain.
- `uns['seareg_motif']` -- the propagated motif table and each motif's per-domain cosine contrast.
- `uns['statools']` -- the provenance and the run record

## The tutorial's path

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

## Where it lives

`statools.seareg` -- the schema above is emitted from this signature, so
`python -m statools schema seareg` is the authoritative copy at call time.
