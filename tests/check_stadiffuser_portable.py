"""Exercise section fit, save and query with a non-T4 panel, XY and interleaved XYZ."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from statools import stadiffuser
from statools.errors import ToolError


def refuses(data, options, **changes):
    try:
        stadiffuser(data, **{**options, **changes})
    except ToolError as exc:
        assert exc.code and exc.fix
        return exc
    raise AssertionError("expected ToolError")


def check(folder, method, stack):
    p = np.indices((10, 10)).reshape(2, -1).T.astype(float)
    if stack:
        p = np.column_stack((np.repeat(p, 2, axis=0), np.tile([1.0, 0.0], 100)))
    x = np.random.default_rng(1).poisson(2.0, (len(p), 53)).astype("f")
    panel = np.array([f"gene_{k}" for k in range(53)], dtype="U64")
    data = {"x": x, "coords": p, "genes": panel}
    shared = {"denoiser": "mlp256", "conditioning": "continuous"}
    opts = {
        **shared,
        "method": method,
        "n_epochs": 10,
        "alignment_epochs": int(stack),
        "radius": 1.4,
        "diffusion_epochs": 2,
        "save_bundle": str(folder),
        "diffusion_seed": 41,
    }
    err = refuses({**data, "coords": p * 0.1}, opts, radius=0.01)
    assert err.code == "empty_graph" and not err.retry_with
    refuses(data, opts, diffusion_epochs=0)
    refuses({**data, "x": x + 0.5}, opts)
    obj = SimpleNamespace(
        X=x,
        var_names=panel,
        obs={},
        uns={"STADIFFUSER_query": {}},
        obsm={"spatial": p},
        layers={"STADIFFUSER_sampled": x},
    )
    if stack:
        assert stadiffuser(obj, **opts) is obj
        assert "STADIFFUSER_query" not in obj.uns and "STADIFFUSER_sampled" not in obj.layers
        z = obj.obsm["STADIFFUSER_latent"]
        recon = obj.layers["STADIFFUSER_recon"]
        summary = obj.uns["STADIFFUSER_summary"]
    else:
        res = stadiffuser(data, **opts)
        z, recon, summary = res.latent, res.recon, res.summary
        assert res.sampled is None and res.query is None
    assert z.shape == (len(x), 32) and recon.shape == x.shape and np.isfinite(recon).all()
    m = json.loads((folder / "manifest.json").read_text())
    assert len(m["frame"]["origin"]) == p.shape[1]
    assert m["training"]["updates"] == 2
    refuses(data, opts)
    rows = np.arange(0, len(p), 2 if stack else 1)
    if method == "e5":
        rows = rows[:1]
    query = {
        **shared,
        "sample_coords": p[rows],
        "query_ids": rows,
        "frozen_bundle": str(folder),
        "source_sha256": summary["source_sha256"],
        "sampler": "ddim",
        "n_sampling_steps": 10,
    }
    refuses({}, query, sample_coords=np.zeros((len(rows), 5 - p.shape[1])))
    first = stadiffuser({}, **query).query
    assert first["sampled"].shape == (len(rows), x.shape[1])
    assert np.array_equal(first["genes"], panel)
    np.testing.assert_array_equal(first["ids"], rows)
    assert first["model"] == method.upper()
    assert stadiffuser(obj, **query) is obj
    np.testing.assert_allclose(obj.uns["STADIFFUSER_query"]["sampled"], first["sampled"], atol=1e-5)
    assert "STADIFFUSER_latent" not in obj.obsm and "STADIFFUSER_recon" not in obj.layers
    assert obj.X is x
    with (folder / "ae.npz").open("ab") as stream:
        stream.write(b"changed")
    refuses({}, query)
    print("PASS", method, p.shape, flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        for method in ("e5", "e0"):
            for stack in (False, True):
                check(Path(tmp) / (method + str(stack)), method, stack)
    assert "torch" not in sys.modules
