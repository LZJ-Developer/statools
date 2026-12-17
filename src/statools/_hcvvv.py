"""Exact, faster VVV agglomerative initialisation (Fraley 1998).

Verified against ``mclust_py``'s own linkage on both real embeddings the
tools cluster. ``tests/check_hcvvv.py`` is that comparison inside this
repository, run against the library's *two* paths (the O(n^2) one the library
takes above ``_HCVVV_FAST_THRESHOLD`` and the O(n^3) one it keeps below): merge
pairs identical, heights within 4e-15.

Why it is here at all: ``Mclust`` starts from a hierarchical agglomeration, and
that start -- not the EM -- is the cost. The library materialises n^2 p-by-p
scatters for the singleton pairs, whose cost has a closed form. Measured here:

* n = 3,611, p = 30 (a real DLPFC embedding): the unfixed path does not merely
  run long, it dies -- 3,611^2 * 30 * 30 float64 is ~100 GB -- while this module
  fits the same model in about 27 s;
* n = 900, p = 12, six clusters: this module and the library's own linkage give
  an *identical* partition (0 of 900 rows differ), so nothing is traded for the
  speed.

That is the difference between a usable public entry point and one that appears
to hang and then gets OOM-killed.

The float64 cost table uses n x n slots. Merging two clusters frees
two slots and reuses one, while logical indices still increase to 2n-2.
For n = 28,566 (STACAME) the table alone takes 6.53 GB instead of 26.1 GB.
Ties must be resolved in logical cluster order, including on a rescan.

The comparison is patched in-process rather than passed as ``initialization=``
because callers that reach ``Mclust`` through a wrapper cannot pass it.
"""
from __future__ import annotations

import importlib

import numpy as np

__all__ = ["install", "linkage_vvv"]

# Working-set budget for the chunked initial pass. One row block of the
# distance matrix is (chunk, n) doubles, and the block below holds two of them
# plus the BLAS product, so the chunk is sized to keep all three under ~128 MiB
# combined -- the same ceiling the pre-GEMM version kept for its (chunk, n, p)
# difference.
_INIT_BUDGET_BYTES = 64 << 20


def _hcvvv_alpha(X: np.ndarray) -> float:
    """R ``hcVVV`` default alpha: trace of the scatter at unit variance."""
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    alpha = float(np.sum(Xc * Xc)) / (n * p)
    return max(alpha, np.finfo(np.float64).eps)


def _blend_into(detlog: np.ndarray, rhs: np.ndarray, nf: np.ndarray,
                out: np.ndarray) -> None:
    """The three-branch ``vvvtij`` cost, in the reference's operand order."""
    bad = ~np.isfinite(detlog) | (detlog == -np.inf)
    low = (detlog <= 0.0) & ~bad
    high = detlog > 0.0
    out[bad] = nf[bad] * np.log(rhs[bad])
    if low.any():
        out[low] = nf[low] * np.log(np.exp(detlog[low]) + rhs[low])
    if high.any():
        out[high] = nf[high] * (
            np.log1p(np.exp(-detlog[high]) * rhs[high]) + detlog[high]
        )


def _init_delta(X: np.ndarray, delta: np.ndarray, n: int, p: int,
                alpha: float, beta: float, log_ab: float) -> None:
    """Fill ``delta[:n, :n]`` with the singleton-pair deltas.

    For two singletons ``n_a = n_b = 1``, ``n_c = 2``, ``W_c = (1/2) d d^T``,
    and ``n_c = 2 <= p`` for every ``p >= 2`` -- so the whole initial matrix
    is the trace-only branch of ``vvvtij``:

        cost_c = 2 log(beta (tr W_c + alpha) / 2),  delta = cost_c - 2 log_ab

    ``tr W_c`` is ``(1/2) sum_k (x_i - x_j)_k^2``; the library materialises n^2
    ``p x p`` scatters and takes their traces to read it. Expanding the sum as
    ``(1/2) (|x_i|^2 + |x_j|^2 - 2 x_i . x_j)`` makes the whole block one BLAS
    product per row block: 2.4 s -> 0.12 s at 3,639 spots, 9.1 s -> 0.39 s at
    7,312 (p=30), at the price of adding p terms in a different order.

    What that order changes: the deltas differ by up to ~1e-13, so a merge can
    land on a different pair exactly where two deltas were tied already. On the
    two embeddings the tools actually cluster -- 3,639 spots (STAMarker on
    DLPFC 151673) and 7,312 (STAligner's two slices) -- the merge pairs and
    every partition at k = 3..12 came out identical.

    On inputs with exact duplicates it is not one behaviour, and the cut is not
    reliably preserved: 300 points doubled in 2-D give 584 of 599 merges and the
    same cut at k = 3..12, while the same points in 3-D give 503 of 599 and a
    *different* cut at every k (both measured in ``tests/check_hcvvv.py``). Ties
    make the criterion flat, so both cuts are admissible -- but they are not the
    same cut, and a caller whose matrix contains duplicated profiles should not
    expect the patch to be invisible. Real embeddings have no exact ties, which
    is why the two above came out identical.

    ``p == 1`` keeps the exact chunked form below. It is not a VVV model
    (``Mclust`` routes d == 1 to model "V"), but there ``n_c = 2 > p`` and the
    1x1 determinant is kept right.
    """
    if p == 1:
        chunk = max(1, _INIT_BUDGET_BYTES // max(1, n * p * 8))
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            diff = X[s:e, None, :] - X[None, :n, :]
            w = diff[..., 0] * 0.5
            w *= diff[..., 0]
            with np.errstate(divide="ignore"):
                detlog = np.log(np.abs(w * 0.5))
            rhs = beta * ((diff * diff).sum(axis=2) * 0.5 + alpha) / 2.0
            cost = np.empty_like(detlog)
            _blend_into(detlog, rhs, np.full(detlog.shape, 2.0), cost)
            delta[s:e, :n] = cost - log_ab - log_ab
        return

    sq = np.einsum("ij,ij->i", X, X)
    chunk = max(1, _INIT_BUDGET_BYTES // max(1, 32 * n))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = X[s:e] @ X.T          # (rows, n): every dot product the p sums replace
        block *= -2.0
        block += sq[s:e, None]
        block += sq[None, :n]
        block *= 0.5                  # tr W_c
        np.maximum(block, 0.0, out=block)   # identical rows round below zero
        block += alpha
        block *= beta / 2.0
        np.log(block, out=block)
        block *= 2.0
        block -= log_ab
        block -= log_ab
        delta[s:e, :n] = block


def linkage_vvv(X: np.ndarray, alpha: float | None = None,
                beta: float = 1.0) -> np.ndarray:
    """VVV agglomerative linkage, O(n^2) in the same sense as the library.

    Same merge rule and recurrence as ``_hcvvv_linkage``; the seed block is a
    Gram matrix rather than a materialised difference (see ``_init_delta``).

    Parameters
    ----------
    X : (n, p) float array, already whitened by the caller.
    alpha : float, optional; defaults to ``_hcvvv_alpha(X)``.
    beta : float, default 1.0.

    Returns
    -------
    Z : (n-1, 4) float array, scipy linkage format (monotone heights).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional")
    n, p = X.shape
    if p == 0:
        raise ValueError("X must have at least one column")
    if n < 2:
        return np.empty((0, 4), dtype=np.float64)

    if alpha is None:
        alpha = _hcvvv_alpha(X)
    log_ab = np.log(beta * alpha)

    # Logical IDs never change. Only the quadratic table recycles storage.
    N = 2 * n - 1
    mus = np.zeros((N, p), dtype=np.float64)
    Ws = np.zeros((N, p, p), dtype=np.float64)
    Wdiag = np.zeros((N, p), dtype=np.float64)
    ns = np.zeros(N, dtype=np.int64)
    costs = np.zeros(N, dtype=np.float64)
    cids = np.arange(N, dtype=np.int64)
    mus[:n] = X
    ns[:n] = 1
    costs[:n] = log_ab

    slot = np.arange(N, dtype=np.intp)
    delta = np.empty((n, n), dtype=np.float64)
    _init_delta(X, delta, n, p, alpha, beta, log_ab)
    np.fill_diagonal(delta, np.inf)

    row_min = np.full(N, np.inf, dtype=np.float64)
    row_argmin = np.full(N, -1, dtype=np.int64)
    block = delta[:n, :n]
    row_min[:n] = block.min(axis=1)
    row_argmin[:n] = block.argmin(axis=1)
    del block

    # Ascending list of live slots (the reference's np.where(live)[0]).
    live = np.arange(n, dtype=np.int64)
    m = n

    # Preallocated scratch. The p x p buffers are only touched for the
    # n_c > p rows, which are a rounding error of the pair count.
    Wk = np.empty((n, p, p), dtype=np.float64)
    outer = np.empty((n, p, p), dtype=np.float64)
    diff = np.empty((n, p), dtype=np.float64)
    dscaled = np.empty((n, p), dtype=np.float64)
    dtruth = np.empty((n, p), dtype=np.float64)
    trdiag = np.empty((n, p), dtype=np.float64)
    cost_row = np.empty(n, dtype=np.float64)

    Z_rows = np.empty((n - 1, 4), dtype=np.float64)

    for step in range(n - 1):
        i = int(row_min.argmin())
        j = int(row_argmin[i])
        if i > j:
            i, j = j, i
        best_delta = float(delta[slot[i], slot[j]])

        n_a = int(ns[i])
        n_b = int(ns[j])
        n_c = n_a + n_b
        diff_ab = mus[i] - mus[j]
        W_c = Ws[i] + Ws[j] + (n_a * n_b / n_c) * np.outer(diff_ab, diff_ab)
        Wc_diag = np.diagonal(W_c)
        mu_c = (n_a * mus[i] + n_b * mus[j]) / n_c

        # Scalar cost of the merged cluster, same branches as _vvvtij_batch.
        trac_c = float(np.trace(W_c))
        if n_c <= p:
            cost_c = n_c * np.log(beta * (trac_c + alpha) / n_c)
        else:
            if p == 2:
                # The library's p == 2 shortcut: a naive cofactor expansion,
                # cancellation noise included. Reproduce it, not slogdet.
                Wo = W_c / n_c
                det_c = Wo[0, 0] * Wo[1, 1] - Wo[0, 1] * Wo[1, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    detlog_c = (np.log(max(det_c, 1e-300))
                                if det_c > 0.0 else -np.inf)
            else:
                _sign, detlog_c = np.linalg.slogdet(W_c / n_c)
            rhs_c = beta * (trac_c + alpha) / n_c
            if not np.isfinite(detlog_c) or detlog_c == -np.inf:
                cost_c = n_c * np.log(rhs_c)
            elif detlog_c <= 0.0:
                cost_c = n_c * np.log(np.exp(detlog_c) + rhs_c)
            else:
                cost_c = n_c * (np.log1p(np.exp(-detlog_c) * rhs_c) + detlog_c)

        new = n + step
        Z_rows[step, 0] = cids[i]
        Z_rows[step, 1] = cids[j]
        Z_rows[step, 2] = best_delta
        Z_rows[step, 3] = n_c

        mus[new] = mu_c
        Ws[new] = W_c
        Wdiag[new] = Wc_diag
        ns[new] = n_c
        costs[new] = cost_c
        cids[new] = new

        slot[new] = slot[i]
        # Dead slots are never read. The new row and column are overwritten
        # for every surviving peer before any row-min cache is refreshed.
        row_min[i] = np.inf
        row_min[j] = np.inf
        row_argmin[i] = -1
        row_argmin[j] = -1

        # Order-preserving delete of i and j from the live list (i < j).
        pj = int(np.searchsorted(live[:m], j))
        pi = int(np.searchsorted(live[:m], i))
        live[pi:m - 1] = live[pi + 1:m]
        live[pj - 1:m - 2] = live[pj:m - 1]
        m -= 2
        if m == 0:
            break
        lidx = live[:m]

        # Row of the new cluster against every live cluster.
        d = diff[:m]
        np.take(mus, lidx, axis=0, out=d)
        np.subtract(mu_c, d, out=d)           # d = mu_c - mu_k
        nsk = ns[lidx]
        nci = n_c + nsk
        nf = nci.astype(np.float64)
        fac = (n_c * nsk).astype(np.float64) / nf

        ds = dscaled[:m]
        np.multiply(d, fac[:, None], out=ds)  # (n_c n_k / n_ck) d_i

        # diag(W_kc) = (diag W_c + diag W_k) + ((fac d_i) d_i), summed in the
        # same order np.trace uses on the assembled matrix.
        td = trdiag[:m]
        np.take(Wdiag, lidx, axis=0, out=td)
        td += Wc_diag
        dp = dtruth[:m]
        np.multiply(ds, d, out=dp)
        td += dp
        trac = td.sum(axis=1)
        del td, dp

        rhs = beta * (trac + alpha) / nf
        cc = cost_row[:m]
        np.multiply(nf, np.log(rhs), out=cc)  # n_c <= p branch for every row

        over = nci > p
        if over.any():
            k = np.flatnonzero(over)
            w = Wk[:k.size]
            np.take(Ws, lidx[k], axis=0, out=w)
            w += W_c
            o = outer[:k.size]
            np.multiply(ds[k][:, :, None], d[k][:, None, :], out=o)
            w += o
            del o
            w /= nf[k][:, None, None]
            if p == 2:
                det = w[:, 0, 0] * w[:, 1, 1] - w[:, 0, 1] * w[:, 1, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    detlog = np.where(det > 0.0,
                                      np.log(np.maximum(det, 1e-300)), -np.inf)
            else:
                detlog = np.linalg.slogdet(w)[1]
            sub = cc[k]
            _blend_into(detlog, rhs[k], nf[k], sub)
            cc[k] = sub
            del k, w, sub
        del ds, d

        new_row = cc - cost_c - costs[lidx]

        peers = slot[lidx]
        dest = slot[new]
        delta[dest, peers] = new_row
        delta[peers, dest] = new_row
        delta[dest, dest] = np.inf

        amin = int(new_row.argmin())
        row_min[new] = float(new_row[amin])
        row_argmin[new] = int(lidx[amin])

        prev = row_argmin[lidx]
        rescan_mask = (prev == i) | (prev == j)
        rescan = lidx[rescan_mask]
        no_rescan = lidx[~rescan_mask]
        if rescan.size:
            # Scan in ascending logical order, newest last. A physical
            # argmin would prefer a recycled low slot on exact ties.
            live[m] = new
            ids = live[:m + 1]
            cols = slot[ids]
            # Bound the temporary even if many rows shared the same peer.
            chunk = max(1, _INIT_BUDGET_BYTES // (cols.size * delta.itemsize))
            for start in range(0, rescan.size, chunk):
                rows = rescan[start:start + chunk]
                blk = delta[np.ix_(slot[rows], cols)]
                row_min[rows] = blk.min(axis=1)
                row_argmin[rows] = ids[blk.argmin(axis=1)]
                del blk
        if no_rescan.size:
            cand = new_row[~rescan_mask]
            improve = cand < row_min[no_rescan]
            if improve.any():
                better = no_rescan[improve]
                row_min[better] = cand[improve]
                row_argmin[better] = new
        del new_row

        # The new cluster joins the live list last (ascending slot order).
        live[m] = new
        m += 1

    Z = Z_rows
    Z[:, 2] = np.maximum.accumulate(Z[:, 2])
    if Z[:, 2].min() < 0:
        Z[:, 2] = Z[:, 2] - Z[:, 2].min()
    return Z


def _cached_exact(x, alpha, beta):
    """Cache the reference small-tree costs without changing their arithmetic.

    The reference scans surviving nodes in creation order, appending the
    new node last. A heap keyed by (delta, left id, right id) therefore
    preserves even exact ties. Each pair is scored once, plus a recomputation
    for the winner so we need not store a scatter matrix per candidate.
    Keep scalar reductions and subtraction order identical to pymclustR
    0.2.1's hc._hcvvv_linkage_exact, including for singleton pairs.
    """
    from heapq import heappop, heappush

    n, p = x.shape
    zero = np.zeros((p, p), dtype=np.float64)
    initial = np.log(beta * alpha)
    active = {i: (row, zero, 1, initial) for i, row in enumerate(x)}
    heap = []

    def score(i, j):
        a, wa, na, ca = active[i]
        b, wb, nb, cb = active[j]
        size = na + nb
        diff = a - b
        scatter = wa + wb + (na * nb / size) * np.outer(diff, diff)
        rhs = beta * (float(np.trace(scatter)) + alpha) / size
        det = np.linalg.slogdet(scatter / size)[1] if size > p else -np.inf
        if not np.isfinite(det):
            cost = size * np.log(rhs)
        elif det <= 0:
            cost = size * np.log(np.exp(det) + rhs)
        else:
            cost = size * (np.log(1.0 + np.exp(-det) * rhs) + det)
        return cost - ca - cb, scatter, size, cost

    def enqueue(i, j):
        delta = score(i, j)[0]
        if delta < np.inf:  # same strict comparison as the reference scan
            heappush(heap, (delta, i, j))

    for j in range(n):
        for i in range(j):
            enqueue(i, j)
    tree = np.empty((n - 1, 4), dtype=np.float64)
    for step in range(n - 1):
        while heap:
            delta, i, j = heappop(heap)
            if i in active and j in active:
                break
        else:
            raise ValueError("no finite merge candidate")
        _, scatter, size, cost = score(i, j)
        a, _, na, _ = active.pop(i)
        b, _, nb, _ = active.pop(j)
        tree[step] = i, j, delta, size
        node = n + step
        active[node] = ((na * a + nb * b) / size, scatter, size, cost)
        for other in active:
            if other != node:
                enqueue(other, node)
    heights = tree[:, 2]
    np.maximum.accumulate(heights, out=heights)
    if heights[0] < 0:
        heights -= heights[0]
    return tree


def install() -> bool:
    """Route mclust's VVV initialisation through this module, in-process.

    Callers that reach ``Mclust`` indirectly (STAMarker's own clustering
    wrapper, for instance) cannot pass ``initialization=``; replacing the
    library's linkage function is the one place that covers them all.

    Small trees use the library's scalar scoring order with cached pair
    costs. Large trees retain the vectorised implementation.

    Returns True when this call installed the patch, False when it was
    already in place.
    """
    # Most tools never cluster: STAGATE, STAGE and STAVAG must not need
    # mclust installed just because this file is imported. A missing library
    # means "nothing to patch", not a failed run.
    try:
        hc = importlib.import_module("mclust_py.hc")
    except ImportError:
        return False
    if getattr(hc, "_STATOOLS_FAST_HCVVV", False):
        return False
    original = hc._hcvvv_linkage
    threshold = int(getattr(hc, "_HCVVV_FAST_THRESHOLD", 200))

    def patched(X, alpha=None, beta=1.0):
        if np.asarray(X).shape[0] <= threshold:
            x = np.asarray(X, dtype=np.float64)
            if x.ndim != 2 or min(x.shape) == 0 or len(x) < 2 or len(x) > 200:
                return original(X, alpha=alpha, beta=beta)
            return _cached_exact(x, _hcvvv_alpha(x) if alpha is None else alpha, beta)
        return linkage_vvv(X, alpha=alpha, beta=beta)

    hc._hcvvv_linkage = patched
    hc._STATOOLS_FAST_HCVVV = True
    return True
