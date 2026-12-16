"""The minibatch collate: the two datasets and one step's host draws."""

import numpy as np

# ``_spatial_edges`` is reached through the module so the profiler's patch of
# ``_graph_host._spatial_edges`` sees this call site too (see ``_step_build``).
from statools.kernels.stamo import _graph_host
from statools.kernels.stamo._graph_host import _get_indexer, vertex_degrees


# ------------------------------------------------------- the minibatch collate
class AnnDataset:
    """``models.data.AnnDataset`` (380), train mode.

    ``xuids`` is one array of cell names per modality, ``arrays`` the five
    extracted blocks ``(x, xrep, xbch, xlbl, xdwt)``, each a list of dense
    arrays over the modality's own rows, and ``adjs`` each modality's
    ``(n, n)`` spatial adjacency (dense; upstream keeps CSR until the
    submatrix is densified, which is the only form the model sees).

    The shared view is the concatenation of the modalities' names with
    duplicates dropped (an ``obs_name`` shared by two modalities becomes one
    row that is present in both); ``pmsk`` marks, per row, which modalities
    the row really occurs in, and a row absent from a modality borrows a
    real row of it -- cyclically at construction, at random on each shuffle
    (``_get_idx_pmsk`` 453).

    ``__getitem__`` (524) returns upstream's flat list: the five blocks for
    every modality, then each modality's spatial submatrix, then each
    modality's identity (the "raw" adjacency), then the paired mask.
    """

    def __init__(self, xuids, arrays, adjs, mode="train", getitem_size=1,
                 *, anchor_counts_only=False):
        if mode not in ("train", "eval"):
            raise ValueError("Invalid `mode`!")
        # Trainer consumes only x[:B] for reconstruction. xrep and adjacency
        # still include every neighbour for the graph attention encoder.
        self.anchor_counts_only = anchor_counts_only
        self.mode = mode
        self.xuids = [list(x) for x in xuids]
        self.arrays = {k: [np.asarray(a) for a in v] for k, v in arrays.items()}
        self.adjs = [np.asarray(a) for a in adjs]
        self.getitem_size = getitem_size
        self.data_idx = [_get_indexer(x, self._view_names())
                         for x in self.xuids]
        self.view_idx = self._view_names()
        self.size = len(self.view_idx)
        self.shuffle_idx, self.shuffle_pmsk = self._get_idx_pmsk(self.view_idx)
        self.shuffle_seed = None

    def _view_names(self):
        seen, out = set(), []
        for x in self.xuids:
            for n in x:
                if n not in seen:
                    seen.add(n)
                    out.append(n)
        return out

    def _get_idx_pmsk(self, view_idx, random_fill=False, rs=None):
        out_idx, out_msk = [], []
        for xuid in self.xuids:
            idx = _get_indexer(xuid, view_idx)
            pmsk = idx >= 0
            n_true = int(pmsk.sum())
            n_false = int(pmsk.size - n_true)
            if n_false:
                if random_fill:
                    idx[~pmsk] = rs.choice(idx[pmsk], n_false, replace=True)
                else:
                    idx[~pmsk] = idx[pmsk][np.mod(np.arange(n_false), n_true)]
            out_idx.append(idx)
            out_msk.append(pmsk)
        return np.stack(out_idx, axis=1), np.stack(out_msk, axis=1)

    def prepare_shuffle(self, random_seed=0):
        self.shuffle_seed = int(random_seed)

    def propose_shuffle(self, seed):
        """``AnnDataset.propose_shuffle`` (753): permutation, then refill."""
        rs = np.random.RandomState(seed)
        view_idx = [self.view_idx[i] for i in rs.permutation(self.size)]
        return self._get_idx_pmsk(view_idx, random_fill=True, rs=rs)

    def accept_shuffle(self, shuffled):
        self.shuffle_idx, self.shuffle_pmsk = shuffled

    def shuffle(self):
        """``Dataset.shuffle`` (182) with no workers: one seed per call."""
        self.accept_shuffle(self.propose_shuffle(self.shuffle_seed))
        self.shuffle_seed += 1

    def __len__(self):
        if self.mode == "train":
            return int(self.size / self.getitem_size)
        return int(np.ceil(self.size / self.getitem_size))

    def _index_array(self, arr, idx):
        return arr[idx]

    def __getitem__(self, index):
        s = slice(index * self.getitem_size,
                  min((index + 1) * self.getitem_size, self.size))
        shuffle_idx = self.shuffle_idx[s].T          # (K, n)
        shuffle_pmsk = self.shuffle_pmsk[s]
        new_idx_list, items = [], []
        keys = list(self.arrays)
        for block in keys:
            for ii in range(len(self.xuids)):
                data = self.arrays[block][ii]
                if len(new_idx_list) == len(self.xuids):
                    items.append(self._index_array(data, new_idx_list[ii]))
                    continue
                idx = shuffle_idx[ii]
                new_idx = self._k_hop_subgraph(idx, self.adjs[ii])
                neighbour = list(set(new_idx) - set(idx))
                if neighbour:
                    new_idx = np.concatenate([idx, neighbour])
                else:
                    new_idx = idx
                rows = idx if self.anchor_counts_only and block == "x" else new_idx
                items.append(self._index_array(data, rows))
                new_idx_list.append(new_idx)
        for ii, adj in enumerate(self.adjs):
            idx = new_idx_list[ii]
            items.append(adj[np.ix_(idx, idx)])
        for ii in range(len(self.xuids)):
            items.append(np.eye(shuffle_idx[ii].size))
        items.append(shuffle_pmsk)
        return items

    @staticmethod
    def _k_hop_subgraph(idx, adj):
        """``data.k_hop_subgraph`` (38) at one hop, ``source_to_target``.

        The adjacency's ``(row, col)`` entries are edges row -> col, and the
        function follows them backwards: the neighbours of ``idx`` are the
        rows whose edge points at one of the anchors.  The subset is the
        anchors plus those predecessors, unique and sorted.
        """
        reach = adj[:, idx] != 0 if adj.size else np.zeros((adj.shape[0], 0), bool)
        rows = np.flatnonzero(reach.any(axis=1)) if idx.size else np.zeros(0, np.int64)
        return np.unique(np.concatenate([np.asarray(idx, np.int64), rows.astype(np.int64)]))


class GraphDataset:
    """``models.data.GraphDataset`` (800): the guidance graph as edge samples.

    Each epoch's shuffle draws ``effective_enum`` real edges with
    replacement, weighted by ``eprob``, then ``neg_samples`` negative
    endpoints per drawn edge, weighted by ``vprob`` (the degree
    distribution with self-loops de-emphasised), rejecting any negative that
    already exists with the same sign.  Weights are 1 for a drawn edge and 0
    for a negative; signs are carried over from the drawn edge
    (``propose_shuffle`` 925).
    """

    def __init__(self, eidx, ewt, esgn, neg_samples=1, weighted_sampling=True,
                 deemphasize_loops=True, getitem_size=1):
        self.eidx = np.asarray(eidx, np.int64)
        self.ewt = np.asarray(ewt)          # dtype drives the sampler
        self.esgn = np.asarray(esgn)
        self.eset = {(int(i), int(j), int(s)) for (i, j), s in
                     zip(self.eidx.T, self.esgn)}
        self.vnum = int(self.eidx.max()) + 1
        if weighted_sampling:
            if deemphasize_loops:
                non_loop = self.eidx[0] != self.eidx[1]
                eidx_, ewt_ = self.eidx[:, non_loop], self.ewt[non_loop]
            else:
                eidx_, ewt_ = self.eidx, self.ewt
            degree = vertex_degrees(eidx_, ewt_, vnum=self.vnum,
                                    direction="both")
        else:
            degree = np.ones(self.vnum, dtype=self.ewt.dtype)
        degree_sum = degree.sum()
        self.vprob = degree / degree_sum if degree_sum else \
            np.ones(self.vnum, dtype=self.ewt.dtype) / self.vnum
        effective = self.ewt.sum()
        self.eprob = self.ewt / effective
        self.effective_enum = round(float(effective))
        self.neg_samples = neg_samples
        self.size = self.effective_enum * (1 + neg_samples)
        self.getitem_size = getitem_size
        self.shuffle_seed = None
        self.samp_eidx = None
        self.samp_ewt = None
        self.samp_esgn = None

    def prepare_shuffle(self, random_seed=0):
        self.shuffle_seed = int(random_seed)

    def propose_shuffle(self, seed):
        rs = np.random.RandomState(seed)
        pi, pj, pw, ps = self.eidx[0], self.eidx[1], self.ewt, self.esgn
        psamp = rs.choice(self.ewt.size, self.effective_enum, replace=True,
                          p=self.eprob)
        pi_, pj_, pw_, ps_ = pi[psamp], pj[psamp], pw[psamp], ps[psamp]
        pw_ = np.ones_like(pw_)
        ni_ = np.tile(pi_, self.neg_samples)
        nw_ = np.zeros(pw_.size * self.neg_samples, dtype=pw_.dtype)
        ns_ = np.tile(ps_, self.neg_samples)
        nj_ = rs.choice(self.vnum, pj_.size * self.neg_samples, replace=True,
                        p=self.vprob)
        remain = np.asarray([k for k, item in enumerate(zip(ni_, nj_, ns_))
                             if item in self.eset], np.int64)
        while remain.size:                    # upstream's infinite loop on dense graphs
            newnj = rs.choice(self.vnum, remain.size, replace=True, p=self.vprob)
            nj_[remain] = newnj
            remain = remain[np.asarray(
                [item in self.eset for item in zip(ni_[remain], newnj,
                                                   ns_[remain])], bool)]
        idx = np.stack([np.concatenate([pi_, ni_]), np.concatenate([pj_, nj_])])
        w = np.concatenate([pw_, nw_])
        s = np.concatenate([ps_, ns_])
        perm = rs.permutation(idx.shape[1])
        return idx[:, perm], w[perm], s[perm]

    def accept_shuffle(self, shuffled):
        self.samp_eidx, self.samp_ewt, self.samp_esgn = shuffled

    def shuffle(self):
        self.accept_shuffle(self.propose_shuffle(self.shuffle_seed))
        self.shuffle_seed += 1

    def __len__(self):
        return int(np.ceil(self.size / self.getitem_size))

    def __getitem__(self, index):
        s = slice(index * self.getitem_size,
                  min((index + 1) * self.getitem_size, self.size))
        return [self.samp_eidx[:, s], self.samp_ewt[s], self.samp_esgn[s]]


def step_noise(seed, step, *, M, H, L, hd, V, n, dropout=0.2, anneal=0.0,
               adj=None):
    """One step's host draws, keyed by ``(seed, step)``.

    ``Step`` takes its reparameterisation noise and dropout masks as *input*
    (the module docstring's resident-draw contract), and a trainer that builds
    a fresh step per minibatch must hand each one its own draws.  Upstream
    redraws from torch's ambient RNG every call; this keys a numpy stream by
    the step index so a run is reproducible and a reference can be handed the
    same arrays.  Draw order: per modality ``eps`` then ``dm``, then the
    guidance sample's ``eps``, the two discriminator masks and -- when the
    burn-in is active -- the discriminator's input noise; the spatial edge
    pairs come last, each modality's negative sampler from one derived seed
    (``_spatial_edges``, undirected non-neighbours).

    ``adj`` is the minibatch's spatial submatrices when the caller wants the
    edge-loss pairs drawn here too; without it ``Step`` draws them itself.
    """
    rs = np.random.RandomState([int(seed), int(step)])
    keep = 1.0 - dropout
    out = {"eps": [], "dm": []}
    for m in M:
        out["eps"].append(rs.randn(m, L).astype(np.float32))
        out["dm"].append(((rs.rand(m, H) < keep) / keep).astype(np.float32))
    out["geps"] = rs.randn(V, L).astype(np.float32)
    out["dum"] = [((rs.rand(n, hd) < keep) / keep).astype(np.float32)
                  for _ in range(2)]
    out["noise"] = rs.randn(n, L).astype(np.float32) if anneal else None
    out["sp"] = None
    if adj is not None:
        sp = []
        for a in adj:
            pos, neg = _graph_host._spatial_edges(a, int(rs.randint(0, 2 ** 31 - 1)))
            sp.append((
                np.concatenate([pos[:, 0], neg[:, 0]]),
                np.concatenate([pos[:, 1], neg[:, 1]]),
                np.concatenate([np.ones(pos.shape[0]), np.zeros(neg.shape[0])]
                               ).astype(np.float32)))
        out["sp"] = sp
    return out
