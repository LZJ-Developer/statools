"""stax's upstream run on the port's input: the L2 middle column.

``run_l2_stax.py`` gives the port's ARI on one slice. The tutorial's 0.5763 is
a twelve-slice mean, so the two are not comparable: the port has to be judged
against **upstream on the same slice, the same matrix, the same graph, the
same epochs**. That is what this does -- the vendored ``Model.fit`` in
full-batch mode with its own optimiser and schedule, then the latent mean
clustered at seven.

Runs in a torch environment; the data comes from ``diag_stax_trace.py data``,
because the torch environment has no anndata::

    STAX_SRC=/path/to/STAX torch-env/bin/python tools/run_torch_stax.py \\
        --data /tmp/stax_d.npz --epochs 400 --mu /tmp/stax_mu42.npz
    .venv/bin/python tools/run_torch_stax.py --ari /tmp/stax_mu42.npz

The second command is the one whose number is comparable: both sides must be
clustered by the same engine (mclust EEE, the tutorial's), and only the
statools environment has mclust_py. The k-means ARI the torch side prints is
there to show the size of that difference, not to be compared against the port.

``--device cuda`` is for sweeps: 400 full-batch epochs per slice is minutes on
a CPU. The reference is float32 either way, but the two devices do not agree
to the digit (151507, k-means: 0.4266 CPU, 0.4101 GPU), so a slice's reference
value belongs to one device -- name it when the number is quoted.
"""
import os
import sys
import types

import numpy as np


def _shim(src_dir):
    root = os.path.join(src_dir, "STA", "model")
    if not os.path.isdir(root):
        raise SystemExit(f"{root} is not a directory; STAX_SRC must hold STA/")
    pkg = types.ModuleType("STA_model")
    pkg.__path__ = [root]
    sys.modules["STA_model"] = pkg
    from STA_model.graph import Graph
    from STA_model.model import Model
    return Graph, Model


def main(argv):
    src_dir = os.environ.get("STAX_SRC")
    if not src_dir:
        raise SystemExit("set STAX_SRC to the directory containing STA/")
    Graph, Model = _shim(src_dir)
    import torch
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    data = argv[argv.index("--data") + 1]
    epochs = int(argv[argv.index("--epochs") + 1]) if "--epochs" in argv else 400
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 42
    z = np.load(data)
    x = torch.as_tensor(z["x"])
    n, feat = x.shape
    truth = np.asarray(z["truth"]).astype(str)
    keep = truth != ""

    # every twelve-slice sweep is 400 full-batch epochs per slice, which is
    # hours on a CPU and seconds on a GPU; the port is float32 either way, so
    # --device changes the wall clock, not the comparison
    dev = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    # the port's graph tensors are uint32; torch indices must be int64
    graph = Graph(torch.as_tensor(z["src"].astype(np.int64)),
                  torch.as_tensor(z["dst"].astype(np.int64)), n,
                  {"feature": x, "batch": torch.zeros(n, dtype=torch.long),
                   "spot_quality": torch.ones(n, dtype=torch.bool),
                   "index": torch.arange(n, dtype=torch.long)})
    model = Model(feat, 16, multiple=8, num_heads=2, n_domain=1)
    # Model.fit, full-batch: four Adam groups with norm1 at 10x, clip 10,
    # get_linear_schedule_with_warmup over epochs -- all inside fit
    model.fit(None, None, n_epoch=epochs, lr=1e-3, mode="full_batch",
              dgl_graph=graph, device=dev, verbose=False, random_seed=seed)

    with torch.no_grad():
        mu = model.encoder(x.to(dev), graph.to(dev))[1].cpu().numpy()
    mu = mu.astype(np.float64)
    # The clustering has to be the *same* engine on both sides or the two ARIs
    # are not comparable: the tutorial (and the port's `_cluster`) use mclust's
    # EEE model, not k-means. The torch environment has no mclust_py, so the
    # latent goes to a file and the statools side clusters it:
    #
    #     python tools/run_torch_stax.py --ari /tmp/stax_mu_42.npz
    n_domains = int(argv[argv.index("--n-domains") + 1]) \
        if "--n-domains" in argv else 7
    out = argv[argv.index("--mu") + 1] if "--mu" in argv else None
    if out is None:
        base, ext = os.path.splitext(data)
        out = f"{base}_mu{seed}{ext}"
    # coords travel with the latent so the `--ari` side can apply the
    # tutorial's radius-50 label smoothing, which is part of its protocol
    extra = {"coords": z["coords"]} if "coords" in z.files else {}
    np.savez(out, mu=mu, truth=z["truth"], n_domains=n_domains, **extra)
    print(f"\nupstream latent mean and labels -> {out}")
    labels = KMeans(n_domains, n_init=10, random_state=0).fit_predict(mu)
    ari = adjusted_rand_score(truth[keep], labels[keep])
    print(f"{'upstream, k-means (not the tutorial engine)':>44s}  "
          f"ARI {ari:.4f}   seed {seed}")
    return 0


def ari(argv):
    """The statools side: cluster an upstream latent with the port's engine."""
    from sklearn.metrics import adjusted_rand_score

    from statools._clustering import DEFAULT_ENGINE
    from statools._clustering import cluster as _cluster

    z = np.load(argv[argv.index("--ari") + 1])
    mu = z["mu"].astype(np.float64)
    truth = np.asarray(z["truth"]).astype(str)
    keep = truth != ""
    n_domains = int(z["n_domains"]) if "n_domains" in z.files else 7
    labels, info = _cluster(mu, n_domains, DEFAULT_ENGINE)
    labels = np.asarray(labels)
    ari = adjusted_rand_score(truth[keep], labels[keep])
    print(f"upstream latent, {info['method']}  ARI {ari:.4f} raw")
    if "coords" in z.files:
        from tools.run_l2_stax import smooth

        ari_s = adjusted_rand_score(truth[keep],
                                    smooth(labels, z["coords"])[keep])
        print(f"upstream latent, {info['method']}  ARI {ari_s:.4f} smoothed")
    return 0


if __name__ == "__main__":
    if "--ari" in sys.argv:
        raise SystemExit(ari(sys.argv))
    raise SystemExit(main(sys.argv))
