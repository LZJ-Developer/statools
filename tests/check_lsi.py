"""LSI against upstream's own `STA.pp.lsi`, in one interpreter.

The port's `prep.reduce_lsi` and upstream's `lsi` are run on the same counts
matrix and compared element by element. Upstream's module is loaded by path,
not through ``STA/__init__`` (which pulls in the torch model), and the two
torch imports it makes at module level are stood in for -- the function itself
never touches torch.

The input carries the edges the recipe can slip on: a gene that appears in no
spot (upstream's idf divides by zero) and a spot with no counts (its TF row is
empty, so its L1 norm is zero).

    python tests/check_lsi.py
"""
import importlib.util
import os
import sys
import types

import numpy as np
import scipy.sparse as sp

from statools.prep import reduce_lsi
from tests import SKIP

BAR = 1e-8


def _stub_torch():
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch.utils")
    data = types.ModuleType("torch.utils.data")

    class _Unused:
        pass

    data.Dataset = _Unused
    data.DataLoader = _Unused
    utils.data = data
    torch.utils = utils
    # scipy's array-api helpers probe `torch.Tensor` on whatever module is
    # named "torch" in sys.modules, so the stand-in has to answer that
    torch.Tensor = _Unused
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.utils", utils)
    sys.modules.setdefault("torch.utils.data", data)


def load_upstream(path):
    if not os.path.isfile(path):
        print(f"skipped: no upstream data.py at {path}; set STAX_SRC")
        raise SystemExit(SKIP)
    _stub_torch()
    spec = importlib.util.spec_from_file_location("upstream_stax_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def counts(seed=5, n=240, genes=180):
    rng = np.random.RandomState(seed)
    x = sp.random(n, genes, density=0.2, random_state=rng, format="csr")
    x.data = rng.poisson(3.0, size=x.nnz).astype(np.float64)
    x.eliminate_zeros()
    dead_gene = 3
    cols = np.ones(genes, bool)
    cols[dead_gene] = False
    x = x[:, cols]
    empty_spot = 7
    x = x.tolil()
    x[empty_spot, :] = 0
    return x.tocsr()


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.environ.get(
        "STAX_SRC", os.path.join(here, "upstream", "stax", "STAX"))
    up = load_upstream(os.path.join(src, "STA", "preprocess", "data.py"))

    import anndata as ad

    x = counts()
    print(f"{x.shape[0]} spots x {x.shape[1]} genes, {x.nnz} nonzeros, "
          "one dead gene and one empty spot")

    n_components = 50
    want_adata = ad.AnnData(x.copy())
    up.lsi(adata=want_adata, n_components=n_components, random_state=42)
    want = np.asarray(want_adata.obsm["X_lsi"], np.float64)
    got = reduce_lsi(x, n_components, 42).astype(np.float64)
    print(f"upstream {want.shape}, port {got.shape}")

    ok = True
    if want.shape != got.shape:
        print("FAIL  the two embeddings have different shapes")
        return 1
    scale = max(np.abs(want).max(), 1e-12)
    d = np.abs(got - want).max() / scale
    rows = np.abs(got - want).max(1)
    print(f"\n  embedding    {d:9.2e}   {'ok' if d < BAR else 'FAIL'}")
    print(f"  worst row    {int(rows.argmax())} at {rows.max():.2e}")
    ok &= d < BAR

    # rows are z-scored over all `n_components` before the first is dropped,
    # so the kept columns are not zero-mean; what they are is unit-ish scale
    sd = got.std(1, ddof=1)
    spread = np.nanmax(sd) - np.nanmin(sd)
    dropped_one = got.shape[1] == n_components - 1
    print(f"  dropped one column: {got.shape[1]} = n_components - 1   "
          f"{'ok' if dropped_one else 'FAIL'}")
    ok &= dropped_one
    tight = spread < 0.05
    print(f"  row std spread over the kept columns {spread:.3f}   "
          f"{'ok' if tight else 'FAIL'}")
    ok &= tight

    again = reduce_lsi(x, n_components, 42).astype(np.float64)
    same = np.array_equal(again, got)
    print(f"  deterministic  {'ok' if same else 'FAIL'}")
    ok &= same

    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
