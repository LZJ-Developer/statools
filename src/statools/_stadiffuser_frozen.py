"""Query an explicitly supplied frozen AE4 bundle. No implicit fit or model switch."""

import hashlib
import io
import json
import re
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from statools import _runrecord as record
from statools import _state
from statools._device import device_name
from statools._numeric import require_finite
from statools._stadiffuser_input import _build_graph, encode
from statools._version import __version__
from statools.errors import ToolError
from statools.kernels.stadiffuser._pipeline import _sample


def invalid(message):
    return ToolError(
        "invalid_experiment",
        message,
        fix="use a trusted, sealed E0 or E5 scaled continuous bundle and its source",
    )


@lru_cache(maxsize=3)
def shapes(kind):
    from statools.kernels.stadiffuser import init_ae_weights
    from statools.kernels.stadiffuser._counts import init_count
    from statools.kernels.stadiffuser._mlp import init_mlp

    rng = np.random.RandomState(1)
    if kind == "dn":
        w = init_mlp(rng)
        w.update(center=np.zeros(32), half=np.ones(32))
    else:
        w = (init_count if kind == "e5" else init_ae_weights)(rng, 2000)
    return {k: v.shape for k, v in w.items()}


def load_bundle(folder, source):
    try:
        path = Path(folder)
        root = path.parent.parent
        if (
            not re.fullmatch(r"(e5|w1_300)-scaled-\d+-500", path.name)
            or not path.parent.name.isdigit()
        ):
            raise invalid("unsupported bundle name")
        stage = path.name.split("-")[0]
        seal = (root / "freeze.json").read_bytes()
        manifest = json.loads(seal)
        hashes = manifest["sha256"]
        if (
            not isinstance(source, str)
            or not re.fullmatch("[0-9a-f]{64}", source)
            or source != hashes["fly.h5ad"]
        ):
            raise invalid("source SHA-256 differs from the registered training dataset")
        inputs = {
            "source": {"sha256": source},
            "freeze": {"sha256": hashlib.sha256(seal).hexdigest()},
        }

        def checked(file, name):
            raw = file.read_bytes()
            key = str(Path("exp") / file.relative_to(root))
            sha = hashlib.sha256(raw).hexdigest()
            if hashes[key] != sha:
                raise invalid(f"checksum mismatch for {key}")
            inputs[name] = {"sha256": sha, "file": key}
            return raw

        def params(file, kind):
            with np.load(io.BytesIO(checked(file, kind)), allow_pickle=False) as d:
                result = {}
                for k, shape in shapes(kind).items():
                    v = d[k]
                    if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
                        raise invalid(f"bad tensor {k}")
                    result[k] = v
                return result

        frame = json.loads(checked(path / "frame.json", "frame"))
        if (
            frame["encoding"] != "training-range-repeat64-v1"
            or frame != manifest.get("frame", frame)
            or np.shape(frame["origin"]) != (3,)
            or np.shape(frame["scales"]) != (3,)
            or not np.isfinite([frame["origin"], frame["scales"]]).all()
            or min(frame["scales"]) <= 0
        ):
            raise invalid("invalid frozen XYZ frame")
        ae = params(path.parent / (stage + ".npz"), stage)
        dn = params(path / "dn.npz", "dn")
        if dn["half"].min() <= 0:
            raise invalid("nonpositive latent range")
        return stage, frame, ae, dn, inputs
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        EOFError,
        zipfile.BadZipFile,
    ) as exc:
        if isinstance(exc, ToolError):
            raise
        raise invalid("missing or malformed frozen bundle") from exc


def run(data, bundle, source, ids, coords, seed, steps, sampler, result_cls, writes):
    from statools.kernels.core import Device
    from statools.kernels.stadiffuser import Autoencoder
    from statools.kernels.stadiffuser._counts import PointDecoder
    from statools.kernels.stadiffuser._mlp import MLPSample

    start = time.perf_counter()
    if not isinstance(data, dict) and not all(
        hasattr(data, k) for k in ("uns", "obs", "obsm", "layers")
    ):
        raise ToolError(
            "invalid_data_type", "missing result container", fix="pass a dict or AnnData"
        )
    try:
        q = np.asarray(coords, dtype=np.float64)
        names = np.asarray(ids)
    except (ValueError, TypeError, OverflowError) as exc:
        raise invalid("invalid query coordinates or IDs") from exc
    if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0 or not np.isfinite(q).all():
        raise ToolError(
            "missing_spatial",
            "expected finite registered XYZ coordinates",
            fix="pass sample_coords with one XYZ row per query",
        )
    n = len(q)
    if (
        names.shape != (n,)
        or names.dtype.kind not in "iuU"
        or len(np.unique(names)) != n
        or np.any(names.astype(str) == "")
    ):
        raise invalid("supply one unique integer or string ID per query row")
    if not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**32:
        raise invalid("invalid sample seed")
    stage, frame, ae, dn, inputs = load_bundle(bundle, source)
    point = stage == "e5"
    # Bound the expression buffer to 128 MiB and the eight dense
    # attention buffers of the E0 autoencoder to 384 MiB in aggregate.
    if n * 2000 * 4 > 128 * 2**20 or (not point and 8 * n * n * 4 > 384 * 2**20):
        raise invalid("query exceeds the supported batch size for this decoder")
    codes, _ = encode(q, 1.0, 0.1, "continuous", frame)
    graph = {"kind": "pointwise", "edges": 0}
    if not point:
        if n < 3 or np.ptp(q[:, 2]) > 1e-8:
            raise ToolError(
                "empty_graph",
                "E0 requires a single supported XY section",
                fix="query one dense plane or explicitly choose an E5 checkpoint",
            )
        src, dst, degree, med = _build_graph(q[:, :2], 1.4)
        if degree.min() == 0:
            raise ToolError(
                "empty_graph", "isolated E0 query rows", fix="supply the complete section"
            )
        graph = {"kind": "XY", "radius": 1.4, "edges": len(src), "median_degree": float(med)}
    center, half = dn.pop("center"), dn.pop("half")
    dev = Device()
    net = MLPSample(dev, n, dn, codes)
    try:
        z = _sample(net, n, int(seed), int(steps), sampler) * half + center
        require_finite(z, "query latent")
    finally:
        net.release()
    decoder = PointDecoder(dev, n, ae) if point else Autoencoder(dev, n, ae, src, dst)
    try:
        sampled = decoder.decode(z)
        require_finite(sampled, "query expression")
    finally:
        decoder.release()
    model = "E5" if point else "E0"
    evidence = "model-inferred expression generated at registered coordinates"
    query = {
        "ids": names.copy(),
        "coords": q.copy(),
        "codes": codes,
        "spatial": frame,
        "latent": z,
        "sampled": sampled,
        "graph": graph,
        "evidence": evidence,
        "model": model,
    }
    inputs.update(query_ids=record.digest(names), sample_coords=record.digest(q))
    outputs = {"query_" + k: record.digest(query[k]) for k in ("codes", "latent", "sampled")}
    summary = {
        "model": model,
        "n_query": n,
        "graph": graph,
        "evidence": evidence,
        "scale": "log1p(10000*rho)" if point else "log-normalized SpaAE output",
        "gene_order": "source panel columns",
        "runtime_s": time.perf_counter() - start,
    }
    params = {
        k: record.param(v, "verified frozen training protocol")
        for k, v in {
            "model": model,
            "ae_seed": int(Path(bundle).parent.name),
            "denoiser_seed": int(Path(bundle).name.split("-")[2]),
            "denoiser_epochs": 500,
            "coordinate_frame": frame,
            "decoder": graph,
            "latent_scale": "training minmax",
            "denoiser": "mlp256",
            "conditioning": "continuous",
        }.items()
    }
    for k, v in (("seed", int(seed)), ("sampler", sampler), ("n_sampling_steps", int(steps))):
        params[k] = record.param(v, "query sampling configuration")
    device = device_name(dev)
    manifest = record.build(
        tool="stadiffuser",
        params=params,
        inputs=inputs,
        outputs=outputs,
        device=device,
        model_inferred=("query_latent", "query_sampled"),
        determinism={"class": "seed_sensitive", "note": "Noise follows row order and batch shape."},
        note=evidence,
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
    genes = np.arange(sampled.shape[1], dtype=np.int64)
    if isinstance(data, dict):
        return result_cls(None, None, None, None, genes, summary, provenance, query)
    data.uns["STADIFFUSER_query"] = {**query, "gene_index": genes, "n_hvg": len(genes)}
    data.uns["STADIFFUSER_summary"] = summary
    _state.publish(data, "stadiffuser", provenance, writes={"uns": writes["uns"]})
    return data
