"""Build SEAREG's model graphs from a tutorial's counts and motifs, in our code.

Written from the specification in the upstream source (``seareg/preprocessing.py``,
``seareg/graph.py``, ``seareg/sampling.py``), not by importing it:

* peak filter  -- keep ``chr*`` peaks whose binary cell frequency lies in
  ``[max(1, int(n*r)), int(n*(1-r))]`` with r = 0.01 for n <= 2500 else 0.005;
* motif matrix -- binary, rows realigned onto the filtered peak axis by canonical
  ``chrom:start-end`` keys, columns with identical (indices, data) signatures
  deduplicated onto the first occurrence;
* every graph -- symmetrised by *summing* an edge with its transpose, then
  normalised ``D^-1/2 (A + A^T) D^-1/2`` with the degree clamped at 1e-8;
* the spot graph -- per slice, a radius graph with radius = K x the smallest
  nearest-neighbour distance and constant weights;
* the scale factors ``rs``/``rd`` -- mean sqrt(spatial_raw_degree / spot_degree)
  and mean sqrt(dna_peak_degree / peak_degree), times the configured weights.

The output keeps each spot's coordinates as well: the multislice gate reads
geometry, so a driver that only has the graph would otherwise need the shipped
result bundle just for two columns of numbers.

    python tools/seareg_graphs.py ME13_joint_2187 Embryo_multislice

Writes ``<graph dir>/<case>.npz`` and ``<case>.json`` (stats); the directory is
``STATOOLS_SEAREG_GRAPHS`` or ``<data root>/seareg_graphs``, or ``--out``.
"""
import argparse
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import seareg_case
from _data import root
from sklearn.neighbors import NearestNeighbors

CASES = {
    "ME13_joint_2187": {"spatial_neighbors": 4, "spatial_weight": 0.5, "motif": True},
    "ME13_ATAC_2275": {"spatial_neighbors": 4, "spatial_weight": 0.5, "motif": True},
    "P22_ATAC": {"spatial_neighbors": 3, "spatial_weight": 0.5, "motif": True},
    "P22_H3K27ac": {"spatial_neighbors": 3, "spatial_weight": 0.5, "motif": True},
    "Tonsil": {"spatial_neighbors": 4, "spatial_weight": 0.2, "motif": True},
    "Embryo_multislice": {"spatial_neighbors": 4, "spatial_weight": 0.3, "motif": False},
}
DNA_WEIGHT = 0.1


def peak_keys(values):
    out = []
    for v in values:
        m = re.fullmatch(r"(chr.+?)[:_-](\d+)[_-](\d+)", str(v))
        if m is None:
            raise ValueError(f"invalid genomic peak interval: {v}")
        chrom, s, e = m.groups()
        out.append(f"{chrom}:{int(s)}-{int(e)}")
    return out


def binary_csr(x):
    x = sp.csr_matrix(x, dtype=np.float32)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    x.data[:] = 1
    return x


def normalised(edges, n, weights=None, offset=0):
    """D^-1/2 (A + A^T) D^-1/2 with the degree clamped, plus the raw row degree.

    ``offset`` right-shifts the column axis onto the row axis, which is how a
    bipartite (spot, peak) edge list becomes a square block adjacency.
    """
    e = np.asarray(edges, dtype=np.int64).copy()
    e[1] += offset
    both = np.concatenate([e, e[::-1]], axis=1)
    vals = (np.ones(e.shape[1], np.float32) if weights is None
            else np.asarray(weights, np.float32))
    a = sp.coo_matrix((np.concatenate([vals, vals]), (both[0], both[1])),
                      shape=(n, n)).tocsr()
    a.sum_duplicates()
    deg = np.maximum(np.asarray(a.sum(axis=1)).ravel(), 1e-8)
    inv = (1.0 / np.sqrt(deg)).astype(np.float32)
    return sp.diags(inv) @ a @ sp.diags(inv), deg


def case_dir(case):
    return root() / "tutorial" / "seareg" / case


def load_counts(case):
    a = ad.read_h5ad(case_dir(case) / "counts.h5ad")
    spots = [str(v) for v in a.obs_names]
    peaks = [str(v) for v in a.var_names]
    x = binary_csr(a.X)
    n = x.shape[0]
    ratio = 0.01 if n <= 2500 else 0.005
    low, high = max(1, int(n * ratio)), int(n * (1 - ratio))
    freq = np.asarray(x.getnnz(axis=0)).ravel()
    keep = np.array([p.startswith("chr") for p in peaks]) & (freq >= low) & (freq <= high)
    sl = [k for k in ("slice_id", "sample_id") if k in a.obs]
    labels = (np.asarray(a.obs[sl[0]].astype(str)) if sl
              else np.array(["sample"] * n))
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
    return {"x": x[:, keep].tocsr(), "spots": spots,
                "peaks": [p for p, k in zip(peaks, keep) if k],
                "coords": coords, "labels": labels, "n_raw": n,
                "filter": {"low": low, "high": high, "kept": int(keep.sum()),
                            "total": len(peaks)}}


def spatial_graph(coords, labels, k):
    parts, weights, degree = [], [], np.zeros(len(labels), np.float32)
    report = []
    for label in dict.fromkeys(labels.tolist()):
        idx = np.flatnonzero(labels == label)
        c = coords[idx]
        if len(idx) == 1:
            report.append({"slice": str(label), "spots": 1, "edges": 0})
            continue
        nearest = NearestNeighbors(n_neighbors=2).fit(c).kneighbors(c)[0][:, 1]
        radius = float(nearest.min() * k)
        g = (NearestNeighbors(radius=radius).fit(c)
             .radius_neighbors_graph(c, mode="distance").tocoo())
        m = g.row != g.col
        rows, cols = g.row[m], g.col[m]
        w = np.ones(len(rows), np.float32)
        parts.append(np.array([idx[rows], idx[cols]]))
        weights.append(w)
        np.add.at(degree, idx[rows], w)
        report.append({"slice": str(label), "spots": len(idx),
                           "edges": len(rows), "radius": radius})
    edges = np.concatenate(parts, axis=1)
    adj, deg = normalised(edges, len(labels), np.concatenate(weights))
    return adj, degree, deg, report


def load_motifs(case, peak_ids, dedupe=True):
    import h5py
    path = case_dir(case) / "motifs.h5"
    if not path.is_file():
        return None, None
    with h5py.File(path) as h:
        node = h["mat"]
        rows = [v.decode() if isinstance(v, bytes) else str(v) for v in h["row_names"][:]]
        cols = [v.decode() if isinstance(v, bytes) else str(v) for v in h["col_names"][:]]
        if isinstance(node, h5py.Dataset):
            # rhdf5 wrote the matrix dense; read it in strips so the 110k-row
            # cases do not need the whole float64 block at once.
            blocks = []
            for start in range(0, node.shape[0], 4096):
                block = node[start:start + 4096]
                r, c = np.nonzero(block)
                blocks.append((r + start, c))
            x = sp.csr_matrix(
                (np.ones(sum(len(b[0]) for b in blocks), np.float32),
                 (np.concatenate([b[0] for b in blocks]),
                  np.concatenate([b[1] for b in blocks]))),
                shape=tuple(int(v) for v in node.shape))
        else:
            x = sp.csr_matrix((node["data"][:], node["indices"][:], node["indptr"][:]),
                              shape=tuple(int(v) for v in node.attrs["shape"]))
    x = binary_csr(x)
    src_keys = peak_keys(rows)
    lookup = {k: i for i, k in enumerate(src_keys)}
    tgt = peak_keys(peak_ids)
    missing = [p for p in tgt if p not in lookup]
    if missing:
        raise ValueError(f"motif peaks missing {len(missing)}: {missing[:5]}")
    row_map = np.array([lookup[p] for p in tgt])
    coo = x.tocoo()
    dest = np.full(len(src_keys), -1, np.int64)
    dest[row_map] = np.arange(len(row_map))
    outrows = dest[coo.row]
    aligned = sp.csr_matrix((coo.data, (outrows, coo.col)),
                            shape=(len(tgt), x.shape[1])).tocsr()
    if dedupe:
        csc = aligned.tocsc()
        seen, kept = {}, []
        for j in range(csc.shape[1]):
            b, e = csc.indptr[j], csc.indptr[j + 1]
            sig = (csc.indices[b:e].tobytes(), csc.data[b:e].tobytes())
            if sig in seen:
                continue
            seen[sig] = j
            kept.append(j)
        aligned = csc[:, kept].tocsr()
        cols = [cols[j] for j in kept]
    return aligned, cols


def build(case, out_dir):
    cfg = CASES[case]
    d = load_counts(case)
    x = d["x"]
    n_spot, n_peak = x.shape
    # tr = 1.0 for every tutorial: all observed positives are training positives.
    rows, cols = x.nonzero()
    train_edges = np.stack([rows, cols]).astype(np.int64)
    adj, _ = normalised(train_edges, n_spot + n_peak, offset=n_spot)
    sp_adj, sp_raw, _, sp_report = spatial_graph(
        d["coords"], d["labels"], cfg["spatial_neighbors"])
    spot_degree = x.getnnz(axis=1).astype(np.float32)
    peak_degree = x.getnnz(axis=0).astype(np.float32)
    rs = float(np.mean(np.sqrt(np.maximum(sp_raw, 1e-8) /
                               np.maximum(spot_degree, 1e-8)))) * cfg["spatial_weight"]
    dna_adj = dna_peak = None
    if cfg["motif"]:
        motifs, motif_ids = load_motifs(case, d["peaks"])
        coo = motifs.tocoo()
        dna_adj, _ = normalised(
            np.array([coo.row, coo.col]), n_peak + motifs.shape[1], coo.data,
            offset=n_peak)
        dna_peak = np.asarray(motifs.sum(axis=1)).ravel().astype(np.float32)
    rd = (float(np.mean(np.sqrt(np.maximum(dna_peak, 1e-8) /
                                np.maximum(peak_degree, 1e-8)))) * DNA_WEIGHT
          if dna_peak is not None else 0.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "x_indptr": x.indptr.astype(np.int64), "x_indices": x.indices.astype(np.int64),
        "train_edges": train_edges,
        "adj_indptr": adj.indptr.astype(np.int64), "adj_indices": adj.indices.astype(np.int64),
        "adj_data": adj.data.astype(np.float32),
        "sp_indptr": sp_adj.indptr.astype(np.int64), "sp_indices": sp_adj.indices.astype(np.int64),
        "sp_data": sp_adj.data.astype(np.float32), "sp_raw": sp_raw.astype(np.float32),
        "spot_degree": spot_degree, "peak_degree": peak_degree,
        "coords": d["coords"].astype(np.float64),
        "rs": np.float64(rs), "rd": np.float64(rd),
        "n_spot": np.int64(n_spot), "n_peak": np.int64(n_peak),
        "spots": np.array(d["spots"], dtype=object), "peaks": np.array(d["peaks"], dtype=object),
        "labels": np.array(d["labels"], dtype=object),
    }
    if dna_adj is not None:
        payload.update({
            "dna_indptr": dna_adj.indptr.astype(np.int64),
            "dna_indices": dna_adj.indices.astype(np.int64),
            "dna_data": dna_adj.data.astype(np.float32),
            "dna_rowcol": np.array([motifs.tocoo().row, motifs.tocoo().col]),
            "motif_ids": np.array(motif_ids, dtype=object),
        })
    np.savez_compressed(out_dir / f"{case}.npz", **payload)
    stats = {"case": case, "raw_peaks": d["n_raw"], "filter": d["filter"],
                 "n_spot": n_spot, "n_peak": n_peak, "positives": int(x.nnz),
                 "adj_nnz": int(adj.nnz), "spatial_nnz": int(sp_adj.nnz),
                 "spatial_slices": sp_report, "rs": rs, "rd": rd,
                 "n_motif": 0 if dna_adj is None else int(dna_adj.shape[0] - n_peak),
                 "dna_nnz": 0 if dna_adj is None else int(dna_adj.nnz),
                 "spot_degree_mean": float(spot_degree.mean()),
                 "peak_degree_mean": float(peak_degree.mean())}
    (out_dir / f"{case}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="+", choices=sorted(CASES))
    ap.add_argument("--out", help="output directory (default: the graph dir)")
    a = ap.parse_args(argv)
    out = seareg_case.graph_dir() if a.out is None else Path(a.out).expanduser().resolve()
    for c in a.case:
        build(c, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
