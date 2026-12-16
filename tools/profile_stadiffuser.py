"""One process per setting. A=DLPFC or F=T4 file, then fly batch steps repeats [options JSON].

Counters are nested. Queue reads include waiting. Allocation bytes are cumulative,
not peak VRAM. macOS reports process high-water RSS in bytes and Linux in KiB.
"""

import hashlib
import importlib
import json
import os
import resource
import sys
import time
from collections import Counter

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from wgpu.backends.wgpu_native import GPUDevice, GPUQueue

from statools.kernels.core import Device
from statools.kernels.stadiffuser import Autoencoder, Train

sd = importlib.import_module("statools.stadiffuser")
pipe = sys.modules.get("statools.kernels.stadiffuser._pipeline", sd)


def meter(cls, key, mode):
    fn = getattr(cls, key)

    def run(*a, **k):
        t = time.perf_counter()
        v = fn(*a, **k)
        if mode == "stage" and devs:
            devs[-1].queue.on_submitted_work_done_sync()
        if cls is Device and key == "__init__":
            devs.append(a[0])
        name = getattr(cls, "__name__", "") + "." + key
        if key in ("_sample", "decode"):
            stat[key + str(stat[name + "_n"])] += time.perf_counter() - t
        stat[name] += time.perf_counter() - t
        stat[name + "_n"] += 1
        if key == "create_buffer":
            stat["allocated"] += v.size
        if key == "create_buffer_with_data":
            stat["initialized"] += v.size
        if key == "write_buffer":
            stat["written"] += memoryview(a[3]).nbytes
        if key == "read_buffer":
            stat["read"] += len(v)
        return v

    setattr(cls, key, run)


def install():
    for cls, items in [
        (pipe, "_neighbor_subgraph"),
        (
            sd,
            "_prepare _build_graph _train_autoencoder _train_denoiser _sample _write _merge_trained",
        ),
        (Device, "__init__"),
        (GPUDevice, "create_buffer create_buffer_with_data"),
        (GPUQueue, "submit read_buffer write_buffer"),
        (Train, "__init__ train_step"),
        (Autoencoder, "__init__ train_step run decode"),
    ]:
        for key in items.split():
            if hasattr(cls, key):
                meter(
                    cls,
                    key,
                    "stage"
                    if key in ("_train_autoencoder", "_train_denoiser", "_sample", "decode")
                    else "",
                )


def read(f, ids, key):
    g = f[key]
    p = g["indptr"][:]
    ii = g["indices"][:]
    data = g["data"]
    return np.stack(
        [
            np.bincount(
                ii[p[i] : p[i + 1]], weights=data[p[i] : p[i + 1]], minlength=g.attrs["shape"][1]
            )
            for i in ids
        ]
    ).astype("f")


def fixture(fly):
    with h5py.File(os.environ["F" if fly else "A"]) as f:
        c = f["obsm/spatial"][:]
        if not fly:
            g = f["X"]
            x = csr_matrix(
                tuple(g[k][:] for k in ("data", "indices", "indptr")), shape=g.attrs["shape"]
            ).toarray()
            return {"x": x, "coords": c}, {}
        s = f["obs/slice_id"][:]
        c = c * 100
        box = np.max(abs(c[:, :2]), axis=1) < 400
        ids = np.where(box & np.isin(s, [6, 8]))[0]
        q = np.where(box & (s == 7))[0]
        return {"x": read(f, ids, "layers/counts"), "coords": c[ids]}, {
            "sample_coords": c[q], "radius": 155, "division": 100, "z_division": 10, "n_hvg": 500
        }


if __name__ == "__main__":
    install()
    fly, batch, steps, reps = map(int, sys.argv[1:5])
    data, kw = fixture(fly)
    if len(sys.argv) > 5:
        kw.update(json.loads(sys.argv[5]))
    for i in range(reps):
        stat = Counter()
        devs = []
        t = time.perf_counter()
        r = sd.stadiffuser(
            data,
            n_epochs=10,
            n_denoise_steps=2,
            n_sampling_steps=steps,
            batch_size=batch or None,
            **kw,
        )
        stat.update({"sec": time.perf_counter() - t, "rss": resource.getrusage(0).ru_maxrss})
        if fly:
            assert np.array_equal(r.query["coords"], kw["sample_coords"])
            stat["query_rows"] = len(r.query["coords"])
        print(
            json.dumps(
                dict(
                    i=i,
                    method=r.summary["sampling"],
                    shape=data["x"].shape,
                    batch=batch,
                    steps=steps,
                    digest=hashlib.sha256(
                        b"".join(
                            x.tobytes()
                            for x in [r.sampled_latent, r.sampled, r.latent, r.recon]
                            + ([r.query["latent"], r.query["sampled"]] if fly else [])
                        )
                    ).hexdigest(),
                    **stat,
                )
            ),
            flush=True,
        )
        del r, devs
