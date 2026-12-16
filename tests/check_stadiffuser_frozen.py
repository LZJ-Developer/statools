"""GPU contract and integrity checks. Run python -m tests.check_stadiffuser_frozen."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from statools import stadiffuser
from statools._stadiffuser_input import encode
from statools.errors import ToolError
from statools.kernels.stadiffuser import init_ae_weights
from statools.kernels.stadiffuser._counts import init_count
from statools.kernels.stadiffuser._mlp import init_mlp


def check(root, stage):
    rng = np.random.RandomState(42)
    folder = root / "2024" / (stage + "-scaled-41-500")
    folder.mkdir(parents=True)
    init = init_count if stage == "e5" else init_ae_weights
    np.savez(folder.parent / (stage + ".npz"), **init(rng, 2000))
    np.savez(folder / "dn.npz", **init_mlp(rng), center=np.zeros(32, "f"), half=np.ones(32, "f"))
    q = np.array([[x, y, 1.0] for x in range(3) for y in range(3)])
    _, frame = encode(np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]), 1, 1, "continuous")
    (folder / "frame.json").write_text(json.dumps(frame))
    source = "d" * 64
    files = {
        "exp/" + str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "freeze.json").write_text(json.dumps({"sha256": dict(files, **{"fly.h5ad": source})}))
    ids = np.arange(9)[::-1]
    options = {
        "frozen_bundle": str(folder),
        "query_ids": ids,
        "sample_coords": q,
        "source_sha256": source,
        "conditioning": "continuous",
        "denoiser": "mlp256",
        "sampler": "ddim",
        "n_sampling_steps": 10,
    }

    def reject(**changes):
        try:
            stadiffuser({}, **{**options, **changes})
        except ToolError as exc:
            assert exc.code and exc.fix
            return exc
        raise AssertionError(changes)

    reject(source_sha256="a" * 64)
    reject(query_ids=[0] * 9)
    reject(sample_coords=q[:, :2])
    reject(n_epochs=77)
    reject(frozen_bundle=None)
    reject(sample_coords=q * np.nan)
    one = {"query_ids": ["first"], "sample_coords": q[:1]}
    if stage == "e5":
        options.update(one)
    else:
        sparse = q.copy()
        sparse[:, :2] *= 20
        err = reject(sample_coords=sparse)
        assert err.code == "empty_graph" and not err.retry_with and "bundle" in err.fix
        reject(**one)
        reject(sample_coords=q + np.eye(9, 3))
        isolated = q.copy()
        isolated[0, 0] += 50
        reject(sample_coords=isolated)
    result = stadiffuser({}, **options)
    assert result.recon is result.latent is result.sampled is result.sampled_latent is None
    assert np.array_equal(result.query["ids"], options["query_ids"])
    assert result.query["sampled"].shape == (len(options["query_ids"]), 2000)
    assert result.query["model"] == ("E5" if stage == "e5" else "E0")
    obj = SimpleNamespace(
        uns={}, obs={}, obsm={"STADIFFUSER": None}, layers={"STADIFFUSER_recon": 0, "keep": 1}
    )
    assert stadiffuser(obj, **options) is obj
    assert obj.layers == {"keep": 1} and not obj.obsm
    np.testing.assert_allclose(
        obj.uns["STADIFFUSER_query"]["sampled"], result.query["sampled"], atol=1e-5
    )
    with (folder / "dn.npz").open("ab") as f:
        f.write(b"tampered")
    reject()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("e5", "w1_300"):
            check(Path(tmp) / name, name)
    assert "torch" not in sys.modules
    print("PASS frozen E0 and E5")
