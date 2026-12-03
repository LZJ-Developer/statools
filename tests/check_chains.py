"""Two tools in one session: the hand-off contract, not just one call.

Every tool's own check proves it runs. This one proves the thing the package
claims and the other checks cannot see: a second tool can consume what the
first left on the object, and the run record links the two by content rather
than by proximity. ``_state.publish`` builds ``upstream_runs`` from an input
digest that an earlier run lists as an output, so the chain is a fact of the
numbers, not of call order.

Chain A: cross-species alignment -> marker table for the aligned domains.
Chain B: single-section domains -> marker table scored against them.

    python -m tests.check_chains
"""
import time

import numpy as np

from statools import _runrecord
from statools.stacame import stacame
from statools.stagate import stagate
from statools.stamarker import stamarker


class Fake:
    """Only the attributes the contract names; no anndata import."""

    def __init__(self, x, coords, genes):
        self.X = x
        self.obs = {}
        self.obsm = {"spatial": coords}
        self.layers = {}
        self.uns = {}
        self.n_vars = x.shape[1]
        self.var_names = np.asarray(genes)


class Verdict:
    def __init__(self):
        self.n = self.failed = 0

    def claim(self, name, ok, detail=""):
        self.n += 1
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}"
              f"{'' if ok else '  ' + str(detail)}")


def sections(seed=0):
    """Two sections over the same 60 genes, with two blobs each."""
    rng = np.random.RandomState(seed)
    genes = [f"g{i}" for i in range(60)]
    out = {}
    for name, n_spots, shift in (("mouse", 120, 0.0), ("human", 110, 0.5)):
        blob = np.repeat([0, 1], n_spots // 2)
        coords = np.where(blob[:, None] == 0, [0.0, 0.0], [300.0, 0.0])
        coords = coords + rng.normal(scale=30.0, size=(n_spots, 2))
        x = rng.poisson(2.0, size=(n_spots, 60)).astype(np.float32)
        x[:, :20] += blob[:, None] * 4.0
        x[:, 20:40] += shift
        out[name] = Fake(x, coords, genes)
    return out, {"mouse": genes, "human": genes}


def _chain_of(obj, tool):
    runs = obj.uns["statools"].get("runs", {})
    return runs.get(tool, {}).get("upstream_runs", {})


def chain_alignment_to_markers(V):
    """stacame's cross-species labels are what stamarker scores against."""
    objs, table = sections()
    zeros = lambda z, k: np.zeros(len(z), int)
    t0 = time.perf_counter()
    stacame(objs, homolog_map=table, n_domains=2, n_epochs=10,
            pretrain_epochs=0, n_hvg=50, n_homo=20,
            cluster=zeros, cluster_name="test_zeros")
    stamarker(objs["mouse"], n_domains=2, n_members=1, n_epochs=10,
              n_hvg=50, hvg_flavor="seurat", n_marker_epochs=2,
              marker_alpha=0.0, marker_loss="class",
              cluster=zeros, cluster_name="test_zeros",
              truth_key="stacame_domain")
    secs = time.perf_counter() - t0

    runs = objs["mouse"].uns["statools"]["runs"]
    V.claim("both tools' records live on the object, keyed by tool",
            set(runs) >= {"stacame", "stamarker"}, sorted(runs))
    upstream = _chain_of(objs["mouse"], "stamarker")
    V.claim("stamarker's record points at stacame's record fingerprint",
            upstream.get("stacame") == _runrecord.fingerprint(runs["stacame"]),
            upstream)
    V.claim("the marker table is written for the aligned domains",
            bool(objs["mouse"].uns["STAMarker_markers"]),
            objs["mouse"].uns.get("STAMarker_markers"))
    V.claim("the chain's record names the truth column it consumed",
            runs["stamarker"]["params"]["truth_key"]["value"]
            == "stacame_domain",
            runs["stamarker"]["params"].get("truth_key"))
    print(f"  chain A: 150 spots, two tools in {secs:.2f} s")


def chain_domains_to_markers(V):
    """stagate's partition is what stamarker's marker table is scored on."""
    objs, _table = sections()
    zeros = lambda z, k: np.zeros(len(z), int)
    stagate(objs["mouse"], n_domains=2, n_epochs=10, n_hvg=50,
            hvg_flavor="seurat", cluster=zeros, cluster_name="test_zeros")
    stamarker(objs["mouse"], n_domains=2, n_members=1, n_epochs=10,
              n_hvg=50, hvg_flavor="seurat", n_marker_epochs=2,
              marker_alpha=0.0, marker_loss="class",
              cluster=zeros, cluster_name="test_zeros",
              truth_key="domain")
    runs = objs["mouse"].uns["statools"]["runs"]
    upstream = _chain_of(objs["mouse"], "stamarker")
    V.claim("stagate -> stamarker chains by content, not call order",
            upstream.get("stagate") == _runrecord.fingerprint(
                runs["stagate"]), upstream)
    V.claim("the second run keeps both records without erasing the first",
            set(runs) >= {"stagate", "stamarker"}, sorted(runs))


def main():
    print("statools: two-tool hand-offs\n")
    V = Verdict()
    print("chain A: cross-species alignment -> markers")
    chain_alignment_to_markers(V)
    print("chain B: domains -> markers")
    chain_domains_to_markers(V)
    passed = V.n - V.failed
    print(f"\n{'PASS' if not V.failed else 'FAIL'} {passed}/{V.n} claims")
    return 0 if not V.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
