"""L2 for stacame on tutorial T4 (MERFISH human1 + mouse1, cross-species).

The tutorial's number for this pair is **ARI 0.644 (mouse) / 0.423 (human)**
after `mclust` at 9 classes on the joint latent, read off cell 12 of
`Tutorials/Tutorial4_Cortex_MERFISH.ipynb`: that loop iterates `adata_dict` in
`species_section_ids` order (Mouse, then Human), prints 0.644 then 0.423, and
the UMAP titles it draws name Mouse first. What this runs is the ported
joint step, wired the way `prepare_joint_training` wires it: model A is a
`STACAME_Decoder` over the pretrain latent (30 -> merge_X), model B an
autoencoder over the 32-d joint PCA, and both read one edge list.

**Every number below is T4's own** -- read out of
`Tutorials/Tutorial4_Cortex_MERFISH.ipynb`, cells 9 and 11, not from the
`STACAME_trainer` class defaults. Six of them are overrides, and an earlier
version of this driver used the class defaults for all six: `tri_beta` 1 (ours
had 5), `gan_beta` 10 (5), `gan_epoch` 5 (3), `knn_neigh` 20 (10), and
`n_top_genes` 150 / `homo_n_top_genes` 200 (ours had 500 / 5000), plus
per-species `total_normalize` (mouse 1e3, human 1e4 -- ours used 1e4 for both)
and `rad_cutoff` (mouse 10, human 30 -- ours derived it). The tutorial also
leaves `random_seed` at 666 and runs 500 stagate + 1,500 species epochs; ours
used 42 and 300.

Data preparation follows `STACAME_processer` at T4's settings: `min_cells=10`,
150 HVGs per species by `seurat_v3` on counts, minus the ones already in the
shared homolog block (`process.py:798-826`), and the homolog block mapped
through the authors' `Mouse_Human.tsv`. The pretrain reads each species'
own `[homolog | specific]` block -- the same width for both by construction,
which is what lets one network continue across species.

Deviations that remain, each of which can still move the number:

* **the homolog block is 127 genes, not 200**: upstream's log prints 266
  columns (200 homolog + 66 specific) but only 127 homologs exist in both of
  these files (the mouse section has 234 genes). The block cannot be widened
  from here;
* **the cross-species triplet is not refreshed**: upstream recomputes the MNN
  pairs every 100 epochs from `obsm['auxiliary']` (the live B latent,
  `STACAME_trainer.py:649-688`) at `knn_neigh=20`; here the pairs are the
  processer's pair set and stay fixed;
* the cross-species triplet through `cross=` is inactive (`cross=None`; T4's own
  log prints `Cross-species Tri: 0.0000`, so the term is inert there too);
* clustering is reported twice, and which one is the tutorial's matters: the
  notebook's ARI is **mclust at a fixed 9** (`Tutorial4` cell 16, output
  `'Mclust' model object: (EEE,9)`), while `metrics.py`'s resolution scan
  computes **NMI**, not ARI. The port prints mclust(9) and leiden-best side by
  side; they can differ by 0.5 on the same latent (0.596 vs 0.095), so only the
  mclust column is comparable to the tutorial.

    python tools/run_l2_stacame.py [epochs] [n_hvg] [n_homo] [ablate] [mnn]
"""
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from _data import data
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from statools._clustering import mclust_labels as _mclust_labels
from statools._graph import radius_edges as _radius_edges
from statools.kernels.stacame_step import JointStep

ROOT = data("tutorial/stacame")
FILES = {
    "human": f"{ROOT}/Human/MERFISH_Fang2022Conservation_human1_modified.h5ad",
    "mouse": f"{ROOT}/Mouse/MERFISH_Fang2022Conservation_mouse1_modified.h5ad",
}
TUTORIAL = {"mouse": 0.644, "human": 0.423}
N_DOMAINS = 7
# the tutorial clusters with `mclust` at the annotation count, 9: cell 12's
# output reads "'Mclust' model object: (EEE,9)" for both species
TUTORIAL_N_DOMAINS = 9

# Tutorial4_Cortex_MERFISH.ipynb, cell 9 (`STACAME_processer`) and cell 11
# (`STACAME_trainer`). Anything not listed stays at the class default, which is
# what the notebook leaves it at.
T4 = {
    "total_normalize": {"mouse": 1e3, "human": 1e4},
    "log_normalize": {"mouse": True, "human": True},
    "min_cells": 10,
    "n_top_genes": 150,
    "homo_n_top_genes": 200,
    "cross_species_neibors_K_mnn": 1,
    "rad_cutoff": {"mouse": 10.0, "human": 30.0},
    "knn_neigh": 20,
    "tri_beta": 1.0,
    "mmd_beta": 5.0,
    "gan_beta": 10.0,
    "gan_epoch": 5,
    "mmd_batch": 986,          # T4 passes the human section's spot count
    "seed": 666,               # not passed by the notebook -> class default
    "stagate_epoch": 500,
    "n_epochs_species": 1500,
    "concate_pca_dim": 200,    # class default; merge_X is scaled then PCA'd
    "aux_pca_dim": 32,         # cell 9: adata_whole HVG -> sc.tl.pca(n_comps=32)
}

# The tutorial notebook's own printed graph, cell 9: "The graph contains 540
# edges, 3354 cells" (mouse) and "108 edges, 986 cells" (human).
T4_EDGES = {"mouse": 540, "human": 108}


def load(species, target_sum):
    """Counts -> ``normalize_total(target_sum)`` -> ``log1p``, ``min_cells`` filtered.

    Upstream does exactly this before it builds any block (`process.py:250-254`),
    and T4 normalises the two species to *different* totals -- mouse 1e3,
    human 1e4 -- which a shared 1e4 gets wrong on the mouse side. Skipping
    normalisation altogether makes the joint PCA depth-dominated: the human
    section's per-spot totals vary widely over 3,907 genes, and on raw counts
    its own layers stop being recoverable at all (leiden-best ARI 0.06 against
    0.79 normalized).
    """
    a = ad.read_h5ad(FILES[species])
    x = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    x = np.asarray(x, np.float64)
    keep = (x > 0).sum(0) >= T4["min_cells"]
    counts = x[:, keep]
    genes = np.asarray(a.var_names, str)[keep]
    tot = counts.sum(1, keepdims=True)
    x = np.log1p(counts * (target_sum / np.maximum(tot, 1e-9)))
    coords = np.column_stack([a.obs["global.x"].to_numpy(float),
                              a.obs["global.y"].to_numpy(float)])
    return (x.astype(np.float32), coords, genes,
            a.obs["annotation"].astype(str).to_numpy(),
            counts.astype(np.float32))


def ari_leiden(embedding, truth):
    """Upstream's score (`metrics.py:74-92`): leiden over 20 resolutions, best ARI.

    The annotation has nine classes; clustering at a fixed seven and calling it
    ARI is a different quantity, capped below the tutorial's number for reasons
    that have nothing to do with the model.
    """
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=np.ascontiguousarray(embedding, np.float32))
    sc.pp.neighbors(a, n_pcs=0, use_rep="X")
    best, at = -1.0, (0.0, 0)
    for res in (np.arange(20) + 1) / 10:
        sc.tl.leiden(a, resolution=float(res), key_added="lei",
                     flavor="igraph", n_iterations=2, directed=False)
        score = adjusted_rand_score(truth, np.asarray(a.obs["lei"]))
        if score > best:
            best, at = float(score), (float(res), int(a.obs["lei"].nunique()))
    return best, at


def _pretrain(x, src, dst, epochs, seed, L=30, H=256, state=None):
    """The species' own STAGATE autoencoder, ``stagate_epoch`` epochs.

    Upstream builds ``STACAME.STACAME(hidden_dims=[n_genes, 256, 30])`` on the
    species' expression and its radius graph, trains it for 500 epochs with an
    MSE reconstruction loss, and keeps the 30-d latent in ``z_dict`` -- the
    input to the joint phase's second encoder. ``hidden_dims`` is
    ``[in, 256, 30]``, so ``H=256`` and ``L=30``.
    """
    from statools.kernels.stagate_epoch import Epoch

    ep = Epoch(np.ascontiguousarray(x, np.float32), src, dst, H=H, L=L,
               seed=seed, wd=1e-4, lr=1e-3, max_norm=5.0,
               activation="sigmoid")
    # upstream builds this network once, for the first species, and re-uses it
    # (optimiser and all) for the next -- `if species_order == 0`,
    # `STACAME_trainer.py:292-301`
    if state is not None:
        ep.load_state(state)
    for _ in range(epochs):
        ep.epoch()
    z = ep.dev.read("z", (x.shape[0], L), ep.b).astype(np.float32)
    return np.ascontiguousarray(z), ep


def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else T4["n_epochs_species"]
    n_hvg = int(argv[2]) if len(argv) > 2 else T4["n_top_genes"]
    n_homo = int(argv[3]) if len(argv) > 3 else T4["homo_n_top_genes"]
    mnn_mode = argv[5] if len(argv) > 5 else "homolog"
    # The tutorial leaves random_seed at 666; `--seed N` measures the spread
    # without editing the constant (the acceptance row quotes both).
    if "--seed" in argv:
        T4["seed"] = int(argv[argv.index("--seed") + 1])
    # 0 = pair on the raw homolog block (pre-2026-12-03); 50 = upstream's
    # `pca_dim_before_mnn`.
    mnn_pca = int(argv[argv.index("--mnn-pca") + 1]) if "--mnn-pca" in argv \
        else 50

    homo = pd.read_csv(f"{ROOT}/Mouse_Human.tsv", sep="\t")
    pairs = [(m, h) for m, h in zip(homo["Gene name"].astype(str),
                                    homo["Human gene name"].astype(str))]
    data = {s: load(s, T4["total_normalize"][s]) for s in ("human", "mouse")}
    for s, (x, _c, _g, truth, _n) in data.items():
        print(f"{s}: {x.shape[0]} spots x {x.shape[1]} genes, "
              f"{len(np.unique(truth))} annotations")

    if "--api" in argv:
        # The packaged entry point rather than this file's own wiring: same
        # inputs and parameters, so the number has to survive being moved.
        import statools

        table = pd.DataFrame({"human": homo["Human gene name"].astype(str),
                              "mouse": homo["Gene name"].astype(str)})
        sections = {s: {"x": d[4], "coords": d[1], "genes": d[2]}
                    for s, d in data.items()}
        res = statools.stacame(
            sections, homolog_map=table, n_domains=TUTORIAL_N_DOMAINS,
            n_epochs=epochs, pretrain_epochs=T4["stagate_epoch"],
            n_hvg=n_hvg, n_homo=n_homo, target_sum=T4["total_normalize"],
            radius=T4["rad_cutoff"], hvg_flavor="seurat_v3",
            concate_pca_dim=T4["concate_pca_dim"],
            aux_pca_dim=T4["aux_pca_dim"],
            mnn_k=T4["cross_species_neibors_K_mnn"],
            mnn_pca_dim=mnn_pca, seed=T4["seed"])
        for s in ("human", "mouse"):
            truth = data[s][3]
            print(f"  {s:>6s}  tutorial {TUTORIAL[s]:.3f}   "
                  f"port mclust({TUTORIAL_N_DOMAINS}) "
                  f"{adjusted_rand_score(truth, res.labels[s]):.4f}")
        print(f"  homolog used: {res.provenance['homolog']}")
        return 0

    human_at = {g: i for i, g in enumerate(data["human"][2])}
    mouse_at = {g: i for i, g in enumerate(data["mouse"][2])}
    shared = [(m, h) for m, h in pairs if m in mouse_at and h in human_at][:n_homo]
    print(f"shared homolog genes present in both: {len(shared)}")
    if len(shared) < 20:
        print("BLOCKED: too few shared homolog genes for a joint block")
        return 1

    # merge_X as `STACAME_trainer.py:429-445` lays it out: a shared homolog
    # block, then one block of species-specific genes per species, padded to
    # the widest -- so both species' rows have the same width and the same model
    # reads them. `concate_pca_dim` then takes it to 200 columns.
    #
    # The species-specific block is `hvg - orthologs` (`process.py:798-826`):
    # 150 HVGs picked over the whole species (seurat_v3, **on counts**), minus
    # the ones already in the homolog block. The tutorial's log prints 266
    # genes = 200 homolog + 66 specific; picking 150 that are not homologs
    # instead (by raw variance on the log matrix) leaves ~142 and turns the
    # reconstruction target into a species separator rather than a cell-type
    # one.
    hvg = {}
    for s in data:
        counts = data[s][4]
        h = ad.AnnData(np.ascontiguousarray(counts, np.float32))
        sc.pp.highly_variable_genes(h, flavor="seurat_v3", n_top_genes=n_hvg)
        hvg[s] = set(np.asarray(data[s][2], str)[h.var["highly_variable"].to_numpy()])
    spec = {}
    for s in data:
        xn = data[s][0]
        at = human_at if s == "human" else mouse_at
        homo_cols = {at[p[0] if s == "mouse" else p[1]] for p in shared}
        idx = np.sort(np.asarray(
            [i for i, g in enumerate(data[s][2])
             if g in hvg[s] and i not in homo_cols], np.int64))
        spec[s] = np.ascontiguousarray(xn[:, idx])
        print(f"{s}: {n_hvg} seurat_v3 HVGs, {len(idx)} not in the homolog block")
    max_spec = max(v.shape[1] for v in spec.values())
    total = len(shared) + max_spec * 2
    # Everything per species is collected under its own key and the joint
    # tensors are stacked in `order` below. The pretrain loop has to run
    # mouse first (the network is built for the first species), but the joint
    # tensors must all be stacked the same way -- stacking some in loop order
    # and some by hand puts A's rows on B's graph, which is the difference
    # between a latent at ARI 0.9 and one at 0.02.
    blocks, auxs, graph, homo_of = {}, {}, {}, {}
    truths = {}
    pre_state = None
    # upstream's species order is its dict's: Mouse first, then Human
    # (Tutorial4 cell 9's `species_section_ids`). It matters -- the pretrain
    # network is built for the *first* species and continued on the next, so
    # mouse is the fresh one and human starts from mouse's weights.
    code_of = {"human": 0, "mouse": 1}
    for si, s in enumerate(("mouse", "human")):
        x, coords, _genes, truth, _counts = data[s]
        at = human_at if s == "human" else mouse_at
        homo = x[:, [at[p[0] if s == "mouse" else p[1]] for p in shared]]
        merged = np.zeros((x.shape[0], total), np.float32)
        merged[:, :len(shared)] = homo
        start = len(shared) + code_of[s] * max_spec
        merged[:, start:start + spec[s].shape[1]] = spec[s]
        blocks[s] = merged
        rad = T4["rad_cutoff"][s]
        # `radius_edges`, not the tool's graph builder: the tutorial's own radii
        # give a graph of 0.16 neighbours per cell (mouse) and 0.11 (human) --
        # it prints "540 edges, 3354 cells" and "108 edges, 986 cells" -- and
        # the builder refuses a median degree outside [2, 30]. The guard is
        # right for a tool call and wrong for reproducing a tutorial that ships
        # a sparse graph.
        src, dst, _t = _radius_edges(coords, rad)
        # The tutorial's printed count is the graph *before* self-loops:
        # `Cal_Spatial_Net` prints `Spatial_Net.shape[0]`, then builds
        # `adj = G + sp.eye(n)` and stores `adj.nonzero()` as the edge list the
        # trainer reads (`ST_utils.py:139-145`, `process.py:307-314`). So the
        # model's graph is radius edges **+ n self-loops**. Dropping them is not
        # cosmetic: every layer is `add_self_loops=False`, so a node with zero
        # in-degree gets `h1 = elu(0) = 0`, its latent is exactly zero forever
        # and no gradient reaches it. At 0.11-0.16 neighbours per cell that is
        # almost every node, and the joint latent collapses to a point mass --
        # leiden then reports thousands of singletons.
        loop = np.arange(x.shape[0], dtype=np.uint32)
        src_l = np.concatenate([src, loop])
        dst_l = np.concatenate([dst, loop])
        graph[s] = (src_l.astype(np.uint32), dst_l.astype(np.uint32))
        # z_dict: the *pretrained* stagate latent, 500 epochs on this species'
        # own graph (`STACAME_trainer.py:289-365`) over merge_X **together with
        # the self-loops**, since the pretrain reads the same `edgeList`.
        # upstream pretrains on `adata[:, uns['highly_variable']]`, the species'
        # own [homolog | specific] block -- 266 columns for *both* species in
        # its log, which is what lets one network train on both. That is not
        # merge_X: the other species' specific block is absent, so the width
        # does not have to be padded up to `total`. Pad only to the wider
        # species' specific block, so the two widths agree and `w1` is shared.
        pre_in = np.zeros((x.shape[0], len(shared) + max_spec), np.float32)
        pre_in[:, :len(shared)] = homo
        pre_in[:, len(shared):len(shared) + spec[s].shape[1]] = spec[s]
        z_pre, pre = _pretrain(pre_in, src_l, dst_l, T4["stagate_epoch"],
                               seed=T4["seed"], state=pre_state)
        pre_state = pre
        # the pretrain latent is model A's *input*, so its own separability is
        # the ceiling the joint phase starts from
        pre_best, pre_at = ari_leiden(z_pre, truth)
        print(f"{s}: pretrain latent leiden-best "
              f"{pre_best:.4f} (res {pre_at[0]:.1f}, {pre_at[1]} clusters)")
        # The pretrain latent is model A's input and it comes out with a large
        # per-column offset (human |mean| up to 10.8 against a column std of
        # ~2, absmax 16.9). conv1 is `elu(x @ w1)` and every node averages its
        # own row with its cross-species MNN partner's, so an uncentred latent
        # makes that average offset-dominated: on the raw latent the joint
        # model's z is already at leiden ARI 0.02 after one epoch, while the
        # same decoder applied to a centred PCA latent keeps 0.84 (mouse) /
        # 0.55 (human). Standardised per species before it is concatenated.
        mu, sd = z_pre.mean(0), z_pre.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        # mclust(9) is the tutorial's own metric, so the pretrain latent has to
        # be scored with it too -- that is the number the joint phase starts
        # from, and leiden-best and mclust disagree about direction here.
        pre_mcl = _mclust_labels(z_pre, TUTORIAL_N_DOMAINS)[0]
        print(f"{s}: pretrain latent mclust({TUTORIAL_N_DOMAINS}) "
              f"{adjusted_rand_score(truth, pre_mcl):.4f}")
        z_pre = np.ascontiguousarray((z_pre - mu) / sd, np.float32)
        homo_of[s] = homo
        auxs[s] = z_pre
        truths[s] = truth
        print(f"{s}: merge_X {merged.shape}, pretrain {pre_in.shape}, "
              f"z {auxs[s].shape} "
              f"(mse {pre.loss():.4f}), "
              f"graph {src.size} radius edges + {loop.size} self-loops "
              f"at radius {rad} (tutorial prints {T4_EDGES[s]})"
              f"{'  ok' if src.size == T4_EDGES[s] else '  DIFFERS'}")

    # ---- stack every joint tensor in ONE order
    # (`merge` used to be human-first and the graph mouse-first; a graph and an
    # input matrix stacked in different orders silently joins species at
    # random, and the metric then reads the wrong block as well.)
    order = ("human", "mouse")
    offs, acc = {}, 0
    for s in order:
        offs[s] = acc
        acc += blocks[s].shape[0]
    n = acc
    src_all = np.concatenate([graph[s][0] + offs[s] for s in order])
    dst_all = np.concatenate([graph[s][1] + offs[s] for s in order])
    labels = np.concatenate([np.full(blocks[s].shape[0], code_of[s], np.uint32)
                             for s in order])

    # ---- the two views, wired the way `prepare_joint_training` wires them
    # (`STACAME_trainer.py:429-469`, `:490-502`)
    #
    # * model A is `STACAME_Decoder([merge_X width, 256, 30])`: it takes the
    #   **pretrain latent** in (`self.data.x = z`) and its reconstruction is
    #   merge_X, which `concate_pca_dim=200` first takes to 200 columns after
    #   `sc.pp.scale`. So A is a decoder whose input width is the latent width.
    # * model B is `STACAME([X_pca width, 64, 30])` over
    #   `adata_whole.obsm['X_pca']` -- cell 9's `sc.tl.pca(n_comps=32)`.
    merge = np.concatenate([blocks[s] for s in order])
    M = ad.AnnData(np.ascontiguousarray(merge, np.float32))
    sc.pp.scale(M)
    sc.tl.pca(M, n_comps=T4["concate_pca_dim"], svd_solver="arpack")
    tgt = np.ascontiguousarray(M.obsm["X_pca"], np.float32)
    homo_x = np.concatenate([homo_of[s] for s in order])
    A = ad.AnnData(np.ascontiguousarray(homo_x, np.float32))
    sc.tl.pca(A, n_comps=T4["aux_pca_dim"], svd_solver="arpack")
    aux_x = np.ascontiguousarray(A.obsm["X_pca"], np.float32)
    latent = np.concatenate([auxs[s] for s in order])
    print(f"joint: {n} spots, {src_all.size} edges; "
          f"A in {latent.shape} -> out {tgt.shape}, B in/out {aux_x.shape}")

    # `process.py:537`: the cross-species pairs are searched on
    # `adata_whole.obsm['homologs']`, which with T4's settings is the raw
    # homolog block -- no HVG, no ComBat, no PCA -- and `mnn()` keeps only
    # *mutual* neighbours (`mnn_utils.py:254-267`). T4 sets
    # `cross_species_neibors_K_mnn=1`, so this is mutual 1-NN. Searching a PCA
    # of the 411-column merge instead looks in a space two thirds of which is
    # species-specific: the two species are far apart there no matter what the
    # homolog block says, so the pairs are not the processer's pairs.
    k_mnn = T4["cross_species_neibors_K_mnn"]
    rng = np.random.RandomState(T4["seed"])
    h_idx = np.flatnonzero(labels == 0)
    m_idx = np.flatnonzero(labels == 1)
    if mnn_mode == "mergepca":
        # the previous pair search, kept so the ordering fix can be measured
        # on its own: directed 1-NN, in a 30-d PCA of the 411-column merge
        pc = PCA(n_components=30, random_state=0).fit_transform(merge)
        near = NearestNeighbors(n_neighbors=k_mnn).fit(
            pc[m_idx]).kneighbors(pc[h_idx], return_distance=False)
        mnn = (h_idx.astype(np.uint32), m_idx[near[:, 0]].astype(np.uint32),
               rng.choice(m_idx, h_idx.size).astype(np.uint32))
        print(f"cross-species MNN (merge-PCA, directed): {len(mnn[0])} pairs")
    else:
        # `process.py:537`: the cross-species pairs are searched on
        # `adata_whole.obsm['homologs']`, which with T4's settings is the raw
        # homolog block -- no HVG, no ComBat, no PCA -- and `mnn()` keeps only
        # *mutual* neighbours (`mnn_utils.py:254-267`). T4 sets
        # `cross_species_neibors_K_mnn=1`, so this is mutual 1-NN. Searching a
        # PCA of the 411-column merge looks in a space two thirds of which is
        # species-specific: the two species are far apart there no matter what
        # the homolog block says, so the pairs are not the processer's pairs.
        h2m = NearestNeighbors(n_neighbors=k_mnn).fit(homo_x[m_idx]).kneighbors(
            homo_x[h_idx], return_distance=False)
        m2h = NearestNeighbors(n_neighbors=k_mnn).fit(homo_x[h_idx]).kneighbors(
            homo_x[m_idx], return_distance=False)
        fwd = {(int(h_idx[i]), int(m_idx[j]))
               for i, row in enumerate(h2m) for j in row}
        bwd = {(int(h_idx[i]), int(m_idx[j]))
               for j, row in enumerate(m2h) for i in row}
        pairs = np.array(sorted(fwd & bwd), np.int64).reshape(-1, 2)
        anchors = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.uint32)
        positives = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.uint32)
        # negative: a random cell from the *anchor's own* species
        # (`STACAME_trainer.py:668-674`), not from the partner's
        neg = np.where(labels[anchors] == 0,
                       rng.choice(h_idx, anchors.size),
                       rng.choice(m_idx, anchors.size)).astype(np.uint32)
        mnn = (anchors, positives, neg)
        print(f"cross-species MNN (mutual {k_mnn}-NN on the homolog block): "
              f"{len(fwd)} human->mouse, {len(bwd)} mouse->human, "
              f"{pairs.shape[0]} mutual")

    # `if_knn_mnn_graph=True` (T4's cell 11): the cross-species MNN pairs are
    # *added* to the spatial graph (`STACAME_trainer.py:399-400`), so the joint
    # model's first encoder attends across species. Without them the graph is
    # two disconnected 0.1-neighbour islands and the joint latent has nothing
    # to align.
    src_mnn = np.concatenate([mnn[0], mnn[1]]).astype(np.uint32)
    dst_mnn = np.concatenate([mnn[1], mnn[0]]).astype(np.uint32)
    src_all = np.concatenate([src_all, src_mnn])
    dst_all = np.concatenate([dst_all, dst_mnn])
    print(f"knn_mnn_graph: +{src_mnn.size} cross-species edges "
          f"-> {src_all.size} total")

    # `--ablate=tri|mmd|gan` drops one joint term. It exists because model A's
    # input is the pretrain latent, whose own separability is printed above:
    # when the joint latent comes out worse than its input, the question is
    # which term did it, and that is one run per term, not a guess.
    ablate = argv[4] if len(argv) > 4 else ""
    betas = {"tri_beta": T4["tri_beta"], "mmd_beta": T4["mmd_beta"],
             "gan_beta": T4["gan_beta"]}
    for name in ("tri", "mmd", "gan"):
        if ablate == name:
            betas[name + "_beta"] = 0.0
    t0 = time.perf_counter()
    step = JointStep(latent, aux_x, src_all, dst_all, labels, mnn,
                     tri_beta=betas["tri_beta"],
                     species_beta=betas["tri_beta"] * 0.1,
                     mmd_beta=betas["mmd_beta"], gan_beta=betas["gan_beta"],
                     gan_epoch=T4["gan_epoch"], mmd_batch=T4["mmd_batch"],
                     seed=T4["seed"], tgt_x=tgt)
    for e in range(epochs):
        report = e in (0, 9, epochs - 1)
        step.step(update=True, report=report)
        if report:
            terms = {k: round(float(v), 3) for k, v in step.terms.items()}
            print(f"  epoch {e + 1:4d}  {terms}")
    z = np.asarray(step.latent("A"), np.float64)
    seconds = time.perf_counter() - t0

    print(f"\n{epochs} epochs in {seconds:.1f} s  "
          f"(mclust(9) is the tutorial's metric; leiden-best shown for contrast)")

    for s, code in (("human", 0), ("mouse", 1)):
        latent_s = z[labels == code]
        best, at = ari_leiden(latent_s, truths[s])
        mcl, _info = _mclust_labels(latent_s, TUTORIAL_N_DOMAINS)
        mcl_ari = adjusted_rand_score(truths[s], mcl)
        print(f"  {s:>6s}  tutorial {TUTORIAL[s]:.3f}   "
              f"port mclust({TUTORIAL_N_DOMAINS}) {mcl_ari:.4f}   "
              f"leiden-best {best:.4f} (res {at[0]:.1f}, {at[1]} clusters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
