"""Host contract for fitting reusable, full-panel E0 and E5 models."""

import hashlib
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from statools import _runrecord as record
from statools import _state, prep
from statools._device import device_name
from statools._numeric import require_finite
from statools._stadiffuser_input import _build_graph, _read_input, encode
from statools._version import __version__
from statools.errors import ToolError


def invalid(message):
    return ToolError(
        "invalid_experiment",
        message,
        fix="check section budgets, raw counts, output path and source digest",
    )


def _save(path, metadata, ae, dn):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)
        hashes = {}
        for name, weights in (("ae.npz", ae), ("dn.npz", dn)):
            for key, value in weights.items():
                require_finite(value, key)
            file = stage / name
            np.savez(file, **weights)
            hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
        seal = json.dumps({**metadata, "sha256": hashes}, allow_nan=False, sort_keys=True).encode()
        (stage / "manifest.json").write_bytes(seal)
        # An exclusive mkdir also protects an empty destination created mid-fit.
        path.mkdir()
        for name in (*hashes, "manifest.json"):
            (stage / name).rename(path / name)
        return hashlib.sha256(seal).hexdigest()


def fit(
    data,
    method,
    destination,
    source,
    spatial_key,
    radius,
    epochs,
    alignment,
    diffusion_epochs,
    seed,
    diffusion_seed,
    result_cls,
):
    from statools.kernels.core import Device
    from statools.kernels.stadiffuser._sections import autoencode, diffuse

    start = time.perf_counter()
    for value, low, high in (
        (epochs, 10, 5000),
        (alignment, 0, 5000),
        (diffusion_epochs, 1, 5000),
        (seed, 0, 2**32 - 1),
        (diffusion_seed, 0, 2**32 - 1),
    ):
        if not isinstance(value, (int, np.integer)) or not low <= value <= high:
            raise invalid("invalid E0/E5 training budget or seed")
    if not isinstance(destination, (str, Path)) or not str(destination):
        raise invalid("save_bundle must be a new directory")
    path = Path(destination)
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise invalid("save_bundle must be a new directory under an existing parent")
    if source is not None and (
        not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source)
    ):
        raise invalid("source_sha256 must be a SHA-256 hex digest")
    if (
        not isinstance(radius, (float, int, np.floating, np.integer))
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise invalid("expected positive section radius")
    x, p, target, width, names = _read_input(data, spatial_key)
    if width != x.shape[1] or not 2 <= width <= 8192:
        raise invalid("use a full panel of 2 to 8192 genes")
    if names is not None and (names.shape != (width,) or len(set(names)) != width or "" in names):
        raise invalid("supply unique gene identifiers in column order")
    if names is not None:
        names = np.asarray(names.tolist(), str)
    if not np.equal(x, np.floor(x)).all() or x.max() >= 2**24 or (x.sum(1) == 0).any():
        raise invalid("expected integer counts with positive row sums")
    if target is not None and not hasattr(target, "uns"):
        raise invalid("missing AnnData uns")
    groups = (
        [np.arange(len(p))]
        if p.shape[1] == 2
        else [np.flatnonzero(p[:, 2] == z) for z in np.unique(p[:, 2])]
    )
    if alignment and len(groups) < 2:
        raise invalid("alignment requires multiple Z planes")
    if any(len(g) < (15 if alignment else 3) or len(g) > 3431 for g in groups):
        raise invalid("expected discrete sections of 3 to 3431 spots (15 minimum for alignment)")
    counts = method == "e5"
    sections = []
    for rows in groups:
        try:
            src, dst, degree, _ = _build_graph(p[rows, :2], float(radius))
        except ToolError as exc:
            if exc.code != "empty_graph":
                raise
            # A one-slice integer retry cannot stand in for a shared or frozen radius.
            raise ToolError("empty_graph", exc.message,
                            fix="check XY units and choose a radius supported by every training section") from exc
        if degree.min() == 0:
            raise ToolError("empty_graph", "isolated training rows", fix="check the section radius")
        sections.append((x[rows] if counts else prep.normalise(x[rows]), src, dst))
    order = np.concatenate(groups)
    pos, frame = encode(p[order], 1.0, 1.0, "continuous")
    inputs = {"counts": record.digest(x), "coordinates": record.digest(p)}
    if names is not None:
        inputs["genes"] = record.digest(names)
    if source is None:
        source = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        kind = "training arrays"
    else:
        kind = "caller file"
    inputs["source"] = {"sha256": source, "kind": kind}
    dev = Device()
    try:
        ae, z, recon, weight = autoencode(
            dev, sections, counts, int(seed), int(epochs), int(alignment)
        )
        require_finite(z, "training latent")
        require_finite(recon, "training reconstruction")
        dn, updates = diffuse(dev, z, pos, int(diffusion_seed), int(diffusion_epochs))
        config = {
            "model": method.upper(),
            "ae_seed": int(seed),
            "denoiser_seed": int(diffusion_seed),
            "denoiser_epochs": int(diffusion_epochs),
            "updates": updates,
            "ae_epochs": int(epochs),
            "alignment_epochs": int(alignment),
            "triplet_weight": weight,
            "radius": float(radius),
            "sections": len(groups),
            "spatial_key": spatial_key,
            "denoiser": "mlp256",
            "conditioning": "continuous",
            "latent_scale": "training minmax",
        }
        metadata = {
            "schema": "statools.stadiffuser/1",
            "training": config,
            "frame": frame,
            "inputs": inputs,
            "width": width,
            "genes": None if names is None else names.tolist(),
        }
        checksum = _save(path, metadata, ae, dn)
    except (OSError, ValueError) as exc:
        raise invalid(str(exc)) from exc
    inverse = np.argsort(order)
    z, recon = z[inverse], recon[inverse]
    params = {k: record.param(v, "full-panel section training") for k, v in config.items()}
    params["coordinate_frame"] = record.param(frame, "training ranges")
    device = device_name(dev)
    summary = {
        "model": method.upper(),
        "bundle": str(path),
        "source_sha256": source,
        "manifest_sha256": checksum,
        "runtime_s": time.perf_counter() - start,
        "evidence": "model-inferred reconstruction on training rows",
    }
    manifest = record.build(
        tool="stadiffuser",
        params=params,
        inputs=inputs,
        device=device,
        outputs={
            "latent": record.digest(z),
            "recon": record.digest(recon),
            "bundle": {"sha256": checksum},
        },
        model_inferred=("latent", "recon"),
        determinism={"class": "seed_sensitive"},
    )
    provenance = {
        "tool": "stadiffuser",
        "version": __version__,
        "seed": int(seed),
        "device": device,
        "params": record.flat(params),
        "record": manifest,
        **summary,
    }
    if target is None:
        return result_cls(z, None, recon, None, np.arange(width), summary, provenance)
    target.obsm["STADIFFUSER_latent"] = z
    target.layers["STADIFFUSER_recon"] = recon
    target.uns["STADIFFUSER_summary"] = summary
    return _state.publish(
        target,
        "stadiffuser",
        provenance,
        writes={
            "obsm": ["STADIFFUSER_latent"],
            "layers": ["STADIFFUSER_recon"],
            "uns": ["STADIFFUSER_summary"],
        },
    )
