"""L2 for stamarker's marker half: do the marker lists name each layer's genes?

The domain half has its own driver (``tools/run_l2_stamarker.py``), compared to
the tutorial's ARI. This one asks the marker question the tutorial's table
cannot answer from its printed numbers, and it asks it the same way for the two
classifier losses:

* **truth markers.** For each manual layer (Layer_1..6, WM) the top 20 genes by
  Welch's t against the other labelled spots, computed on the same 3,000-gene
  log-normalised matrix the marker stage's classifier sees. The truth column is
  never an input to the model.
* **domain matching.** Consensus domains and layers are paired one-to-one by
  the largest overlap on the labelled spots (the maximum-weight assignment, not
  an independent argmax per domain), so a layer is not used twice.
* **the score.** For a domain, each gene's score is the L2 norm of its saliency
  over the domain's spots -- the same score ``_select_markers`` ranks, before
  the alpha cut. So the ranking metrics are threshold-free; the table metrics
  use the tool's own table at ``marker_alpha=1.5``.
* **AUC.** Mann-Whitney AUC of that score separating the matched layer's truth
  markers from the other 2,980 genes. 0.5 is no ranking.
* **recall@20 / precision / lift.** ``recall@20`` is the share of the layer's
  truth top-20 that the domain's marker table contains; ``precision`` is the
  share of the domain's table that is in that top-20; ``lift`` is precision
  divided by the chance prevalence ``20/3000``. A table that lists everything
  scores precision ~0.007 and lift ~1.
* **own-vs-other specificity.** For each gene in the domain's table, the share
  of its RMS saliency (norm/sqrt(spots), so domain size does not decide it)
  that comes from its own domain, averaged over the table. A table that lists
  the same genes for every domain scores the chance 1/7 = 0.14; the
  ``own_best`` fraction next to it counts genes for which this domain has the
  highest score of the seven.
* **collapse check.** The trained classifier's argmax class for every spot, per
  member, from the tool's summary. The batch-axis loss collapses the
  classifier -- nearly every spot in one class, ``max_share`` near 1 -- and
  then every domain's gradient is the gradient of that one class.

Both losses run on the same input, graph, seeds and epochs, and the domains
should be identical between them (the fork is the marker stage only); the
driver asserts that and prints the ARI between the two partitions. The port's
training uses all spots, while upstream holds out 10%, so the marker lists are
not expected to match upstream's table gene for gene -- they are scored against
truth, which is the comparison this driver exists to make.

    python tools/run_l2_stamarker_markers.py [--section 151507] [--members 5] [--epochs 400]
                                           [--marker-epochs 300] [--out m.json]
"""
from __future__ import annotations

import argparse
import json
import time

import anndata as ad
import numpy as np
from _data import data
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from statools import prep
from statools import stamarker as run_stamarker

N_DOMAINS = 7
N_HVG = 3000
TOP = 20
ALPHA = 1.5


def truth_labels(path, obs_names):
    """One layer name per spot; barcodes the annotation omits are ''."""
    raw = {}
    with open(path) as fh:
        for line in fh:
            barcode, layer = line.rstrip("\n").split("\t")
            if layer:
                raw[barcode] = layer
    return np.array([raw.get(b, "") for b in obs_names])


def layer_markers(matrix, truth, top=TOP):
    """``{layer: positions}``: the top ``top`` genes by Welch's t vs the rest.

    Computed on the labelled spots of the same matrix the marker stage's
    classifier sees. Welch's t rather than the mean difference: a gene that is
    high in a layer with a large variance is not a marker of that layer on its
    mean alone.
    """
    layers = np.unique(truth)
    out = {}
    for layer in layers:
        inside = truth == layer
        a, b = matrix[inside], matrix[~inside]
        mean_a, mean_b = a.mean(0), b.mean(0)
        va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
        t = (mean_a - mean_b) / np.sqrt(va / inside.sum() + vb / (~inside).sum()
                                         + 1e-12)
        out[str(layer)] = np.argsort(-t)[:top]
    return out


def match_domains(domains, truth, layers):
    """``{domain: layer}`` by the maximum-overlap one-to-one assignment."""
    ids = np.unique(domains)
    overlap = np.array([[(truth[domains == d] == layer).sum()
                         for layer in layers] for d in ids])
    rows, cols = linear_sum_assignment(-overlap)
    return {str(int(ids[i])): str(layers[j]) for i, j in zip(rows, cols)}


def rank_auc(score, positives):
    """Mann-Whitney AUC of ``score`` separating ``positives`` from the rest.

    Midranks for ties: a saliency of exactly 0 on several genes is common
    enough that awarding the tied block its average rank is the honest
    reading.
    """
    _, inverse, counts = np.unique(score, return_inverse=True,
                                   return_counts=True)
    midranks = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = midranks[inverse]
    n1 = len(positives)
    n0 = score.size - n1
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate(res, matrix, truth_all, labelled, names, top=TOP):
    """Per-domain marker metrics for one tool result, plus its means."""
    layers = np.unique(truth_all[labelled])
    truth = truth_all[labelled]
    markers = layer_markers(matrix[labelled], truth, top)
    mapping = match_domains(res.labels[labelled], truth, layers)
    domains = np.unique(res.labels)
    keys = [str(int(d)) for d in domains]
    # RMS saliency per domain and gene: comparable across domain sizes.
    rms = np.stack([
        np.linalg.norm(np.asarray(res.saliency)[res.labels == d].astype(np.float64),
                       axis=0) / np.sqrt(max(int((res.labels == d).sum()), 1))
        for d in domains]).astype(np.float64)
    position = {int(g): i for i, g in enumerate(np.asarray(res.gene_index))}
    rows_out = []
    for j, key in enumerate(keys):
        layer = mapping[key]
        positives = markers[layer]
        score = rms[j]
        auc = rank_auc(score, positives)
        table = [position[int(g)] for g in res.markers.get(key, [])
                 if int(g) in position]
        table_set = set(table)
        hit = table_set & set(positives.tolist())
        precision = len(hit) / len(table) if table else float("nan")
        recall = len(hit) / top
        lift = precision / (top / score.size) if table else float("nan")
        if table:
            own = rms[j, table]
            total = rms[:, table].sum(axis=0)
            share = float(np.mean(own / (total + 1e-12)))
            others = np.delete(rms[:, table], j, axis=0)
            own_best = float(np.mean(own > others.max(axis=0)))
            pairs = [(position[int(g)], int(g)) for g in
                     res.markers.get(key, []) if int(g) in position]
            ranked = sorted(((score[i], g) for i, g in pairs), reverse=True)[:5]
            top_genes = [str(names[g]) for _, g in ranked]
        else:
            share = own_best = float("nan")
            top_genes = []
        rows_out.append({
            "domain": int(domains[j]), "layer": layer, "table": len(table),
            "auc": auc, "recall20": recall, "precision": precision,
            "lift": lift, "specificity": share, "own_best": own_best,
            "top_genes": top_genes,
        })
    means = {k: float(np.nanmean([r[k] for r in rows_out]))
             for k in ("auc", "recall20", "precision", "lift", "specificity",
                       "own_best")}
    argmax = res.summary["markers"]["classifier_argmax"]
    shares = [max(row) / max(sum(row), 1) for row in argmax["per_member"]]
    return {
        "domains": rows_out, "means": means, "mapping": mapping,
        "argmax": argmax, "max_share": float(np.mean(shares)),
        "chance_specificity": 1.0 / len(domains),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", type=int, default=151507, help="DLPFC section ID")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--marker-epochs", type=int, default=300)
    ap.add_argument("--out", default=None, help="write the metrics as JSON")
    args = ap.parse_args(argv)

    adata = ad.read_h5ad(data(f"dlpfc/DLPFC_{args.section}.h5ad"))
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    x = np.asarray(x, np.float32)
    coords = np.asarray(adata.obsm["spatial"])
    names = np.asarray(adata.var_names, str)
    truth_file = data(f"tutorial/stagate/Data/DLPFC_annotations/{args.section}_truth.txt")
    truth = truth_labels(truth_file, list(adata.obs_names))
    labelled = truth != ""
    if len(np.unique(truth[labelled])) != N_DOMAINS:
        raise ValueError("This comparison requires seven labelled layers including WM")
    print(f"{args.section}: {x.shape[0]} spots x {x.shape[1]} genes, {labelled.sum()} labelled, "
          f"{len(np.unique(truth[labelled]))} layers, "
          f"{args.members} members, {args.epochs} autoencoder + "
          f"{args.marker_epochs} marker epochs")

    results, metrics = {}, {}
    for loss in ("batch", "class"):
        t0 = time.perf_counter()
        res = run_stamarker(
            {"x": x, "coords": coords, "truth": truth},
            n_domains=N_DOMAINS, n_members=args.members, n_epochs=args.epochs,
            n_hvg=N_HVG, n_marker_epochs=args.marker_epochs,
            marker_alpha=ALPHA, marker_loss=loss)
        results[loss] = res
        matrix = prep.normalise(x)[:, res.gene_index]
        metrics[loss] = evaluate(res, matrix, truth, labelled, names)
        ari = res.summary["ari"].get("consensus")
        print(f"\n== loss={loss}: {time.perf_counter() - t0:.1f} s, "
              f"consensus ARI {ari:.4f}, "
              f"marker table {res.summary['markers']['n']} rows, "
              f"classifier max class share "
              f"{metrics[loss]['max_share']:.3f}")
        print(f"{'domain':>6}  {'layer':<8} {'table':>5} {'AUC':>6} "
              f"{'rec@20':>6} {'prec':>6} {'lift':>6} {'spec':>6} {'ownbest':>7}")
        for row in metrics[loss]["domains"]:
            print(f"{row['domain']:>6}  {row['layer']:<8} {row['table']:>5} "
                  f"{row['auc']:>6.3f} {row['recall20']:>6.2f} "
                  f"{row['precision']:>6.3f} {row['lift']:>6.1f} "
                  f"{row['specificity']:>6.3f} {row['own_best']:>7.2f}")
        m = metrics[loss]["means"]
        print(f"{'mean':>6}  {'':<8} {'':>5} {m['auc']:>6.3f} "
              f"{m['recall20']:>6.2f} {m['precision']:>6.3f} "
              f"{m['lift']:>6.1f} {m['specificity']:>6.3f} "
              f"{m['own_best']:>7.2f}   (chance spec "
              f"{metrics[loss]['chance_specificity']:.3f})")
        print("  argmax class counts per member: "
              + " | ".join(str(row) for row in metrics[loss]["argmax"]["per_member"]))

    ari = adjusted_rand_score(results["batch"].labels, results["class"].labels)
    if ari != 1.0:
        raise RuntimeError(f"domain partition changed between losses (ARI {ari})")
    nb, nc = metrics["batch"]["means"], metrics["class"]["means"]
    print(f"\nbatched domains across the two losses: ARI {ari:.4f}")
    print(f"{'loss':<6} {'AUC':>6} {'rec@20':>6} {'prec':>6} {'lift':>6} "
          f"{'spec':>6} {'ownbest':>7} {'maxclass':>8}")
    for loss, m in (("batch", nb), ("class", nc)):
        print(f"{loss:<6} {m['auc']:>6.3f} {m['recall20']:>6.2f} "
              f"{m['precision']:>6.3f} {m['lift']:>6.1f} "
              f"{m['specificity']:>6.3f} {m['own_best']:>7.2f} "
              f"{metrics[loss]['max_share']:>8.3f}")
    print(f"class - batch: AUC {nc['auc'] - nb['auc']:+.3f}, "
          f"recall@20 {nc['recall20'] - nb['recall20']:+.2f}, "
          f"lift {nc['lift'] - nb['lift']:+.1f}, "
          f"specificity {nc['specificity'] - nb['specificity']:+.3f}")

    if args.out:
        payload = {
            "about": (f"stamarker marker half on DLPFC {args.section}: per-domain AUC, "
                      "recall@20, precision, lift and own-vs-other specificity "
                      "against truth-derived top-20 layer markers, for "
                      "marker_loss batch and class"),
            "command": ("python tools/run_l2_stamarker_markers.py "
                        f"--section {args.section} --members {args.members} --epochs {args.epochs} "
                        f"--marker-epochs {args.marker_epochs}"),
            "protocol": {
                "section": args.section,
                "spots": int(x.shape[0]), "labelled": int(labelled.sum()),
                "n_domains": N_DOMAINS, "members": args.members,
                "epochs": args.epochs, "marker_epochs": args.marker_epochs,
                "n_hvg": N_HVG, "alpha": ALPHA, "top": TOP,
                "seed": 42, "cluster": "mclust_eee",
            },
            "losses": metrics,
            "ari_between_losses": float(ari),
        }
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
