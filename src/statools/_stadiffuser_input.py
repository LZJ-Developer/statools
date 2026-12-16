"""STADiffuser input, graph and coordinate contract."""
import numpy as np

from statools import _graph
from statools import prep as _prep
from statools.errors import ToolError
from statools.kernels.stadiffuser._pipeline import POS_ENC_ROWS


# ---------------------------------------------------------------- input
def _read_input(data, spatial_key):
    """``(x, coords, object_or_None, n_vars, gene_names)`` for either form.

    Duck typing rather than an anndata import, as in stagate: the contract is
    the three attributes. There is no truth argument -- this tool does not
    score against labels -- and no ``uns['spatial_net']`` is read: the port
    builds the tutorial's graph from the coordinates, and the L2 run proved the
    two edge lists identical on the tutorial slice.
    """
    if all(hasattr(data, a) for a in ("obs", "obsm", "layers")):
        if spatial_key not in data.obsm:
            available = sorted(k for k in data.obsm
                               if np.asarray(data.obsm[k]).ndim == 2)
            raise ToolError(
                "missing_spatial",
                f"obsm has no {spatial_key!r} entry; found {available or 'none'}",
                fix="store the spot coordinates in obsm['spatial'], or pass "
                    "spatial_key with the key that holds them. The tutorial's "
                    "h5ad also carries uns['spatial_net']; this entry builds "
                    "the same graph from coordinates and cannot use a "
                    "precomputed net without them",
                retry_with={"spatial_key": available[0]} if available else None,
            )
        coords = np.asarray(data.obsm[spatial_key])
        x = _prep.dense(data.X)
        n_vars = int(getattr(data, "n_vars", 0))  # 0: take the matrix's width
        var_names = getattr(data, "var_names", None)
        gene_names = None if var_names is None else np.asarray(var_names, str)
        target = data
    else:
        if not isinstance(data, dict):
            raise ToolError(
                "invalid_data_type",
                f"expected an AnnData-like object or a dict, got "
                f"{type(data).__name__}",
                fix="pass {'x': counts, 'coords': coordinates}, or an object "
                    "with obs/obsm/layers",
            )
        x = data.get("x")
        coords = data.get("coords", data.get(spatial_key))
        if x is None:
            raise ToolError(
                "invalid_data_type",
                "the array form needs data['x'] (n x G counts)",
                fix="pass the expression matrix under 'x'",
            )
        if coords is None:
            raise ToolError(
                "missing_spatial",
                "the array form needs data['coords'] (n x 2 or n x 3 coordinates)",
                fix="pass the spot coordinates under 'coords'",
            )
        x = _prep.dense(x)
        coords = np.asarray(coords)
        n_vars = 0
        names = data.get("genes")
        gene_names = None if names is None else np.asarray(names, str)
        target = None

    x = np.asarray(x, np.float32)
    coords = np.asarray(coords, np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ToolError(
            "too_few_spots", f"expression matrix has shape {x.shape}",
            fix="pass an (n_spots, n_genes) matrix with at least 100 spots",
        )
    if coords.ndim != 2 or coords.shape[0] != x.shape[0] or coords.shape[1] < 2:
        raise ToolError(
            "missing_spatial",
            f"coordinates have shape {coords.shape} for {x.shape[0]} spots; "
            "expected (n_spots, 2) or (n_spots, 3)",
            fix="pass one x/y (or x/y/z) row per spot",
        )
    if coords.shape[1] > 3:
        raise ToolError(
            "invalid_data_type",
            f"coordinates have {coords.shape[1]} columns; the denoiser's "
            "positional table is built for x/y or x/y/z",
            fix="pass two columns for a section, or three for a stack "
                "(the third is the section's z); extra columns are refused "
                "because upstream has no positional encoding for them",
        )
    if not np.isfinite(coords).all():
        raise ToolError(
            "missing_spatial", "coordinates contain NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    if x.shape[0] < 100:
        raise ToolError(
            "too_few_spots",
            f"{x.shape[0]} spots; the tool's precondition is 100",
            fix="pass a section with at least 100 spots (a pilot budget is "
                "fewer epochs, not fewer spots)",
        )
    if x.shape[1] < 1:
        raise ToolError(
            "too_few_hvgs", "the expression matrix has no genes",
            fix="pass a matrix with at least two genes",
        )
    if not np.isfinite(x).all():
        raise ToolError(
            "invalid_data_type", "the expression matrix contains NaN or inf",
            fix="drop or impute non-finite counts before calling",
        )
    if x.min() < 0:
        raise ToolError(
            "invalid_data_type", "the expression matrix has negative values",
            fix="pass raw or log-normalised non-negative values",
        )
    if gene_names is not None and gene_names.size != x.shape[1]:
        raise ToolError(
            "invalid_data_type",
            f"gene names has {gene_names.size} entries for {x.shape[1]} columns",
            fix="pass one gene name per column, or leave the names out",
        )
    return x, coords, target, n_vars or int(x.shape[1]), gene_names


# ---------------------------------------------------------------- prep
def _prepare(x, n_hvg, flavor):
    """``(matrix, gene_index)``: the model's input columns, in gene order.

    The order is stagate's measured one: ``seurat`` ranks variance on the
    normalised full matrix and the model sees a slice of it, while
    ``seurat_v3`` ranks raw counts and normalises the subset (upstream's
    ``dataset.py`` order). The L2 row was measured with ``seurat``.
    """
    x = np.asarray(x, np.float32)
    # upstream's ``dataset.py`` order: rank on the raw counts, subset, then
    # normalise the subset, so ``whole=False``. select_hvg raises when fewer
    # than two genes survive.
    return _prep.hvg_matrix(x, int(n_hvg), flavor, whole=False)


# ---------------------------------------------------------------- graph
def _build_graph(coords, radius):
    """Build and validate the radius graph, or raise ``empty_graph``.

    The retry radius is measured on this slice by building candidate graphs,
    not copied from a constant. Self-loops are appended, as upstream's
    ``prepare_dataset`` adds ``G + I`` to ``spatial_net`` -- the L2 run's
    23,397-edge count is the tutorial net plus one loop per spot.
    """
    n = coords.shape[0]
    src, dst, total = _graph.radius_edges(coords, radius)
    if src is None:
        return _graph.refuse_graph(coords, radius, float(total) / n, True,
                                   total)

    degree = np.bincount(src, minlength=n)
    median_degree = float(np.median(degree))
    if total == 0 or not (2 <= median_degree <= 30):
        return _graph.refuse_graph(coords, radius, median_degree, False, total)

    loops = np.arange(n, dtype=np.uint32)
    src = np.concatenate([src, loops])
    dst = np.concatenate([dst, loops])
    return src, dst, degree, median_degree


# ---------------------------------------------------------------- spatial
def _quantise(coords, division, z_division=None, *, frame=None):
    """``(codes, stats)``: upstream's ``quantize_coordination``, validated.

    Each axis is shifted by its training minimum and divided by its divisor -- x/y
    by ``division``, z by ``z_division`` when given (upstream's
    ``--new-spatial-z-division``) and by ``division`` otherwise. The code
    indexes the denoiser's 1000-row positional table, so a code past row 999
    is an out-of-unit input, not a kernel edge case. The retry divisor is the
    smallest one that keeps the whole input inside the table.
    """
    coords = np.asarray(coords, np.float64)
    origin = coords.min(0) if frame is None else np.asarray(frame["origin"])
    extent = coords.max(axis=0) - origin
    span = float(np.max(extent))
    if not np.isfinite(span) or (frame is None and span <= 0):
        raise ToolError(
            "coordinate_frame_mismatch",
            "all spots sit on one coordinate, so every positional code is 0",
            fix="check the coordinate unit and that the slice has extent",
        )
    divs = np.full(coords.shape[1], float(division))
    if coords.shape[1] == 3:
        divs[2] = float(division if z_division is None else z_division)
    if frame is not None:
        divs = np.asarray(frame["scales"])
    if not np.isfinite(divs).all() or np.any(divs <= 0):
        raise ToolError("coordinate_frame_mismatch", "invalid scale",
                        fix="use finite positive divisors for every axis")
    with np.errstate(over="ignore"):
        rounded = np.rint((coords - origin) / divs)
    if not np.isfinite(rounded).all() or rounded.min() < 0:
        raise ToolError("coordinate_frame_mismatch", "invalid or negative positional code",
                        fix="check the training origin, coordinate units and query bounds")
    top = int(rounded.max())

    if top > POS_ENC_ROWS - 1:
        retry = max(float(division), float(np.ceil(
            float(np.max(extent[:2])) / (POS_ENC_ROWS - 1))))
        retry_with = {"division": retry}
        detail = f"division={float(division):g}"
        if coords.shape[1] == 3:
            # A constant z (one section) needs no divisor change; a zero
            # retry would be refused as a division by the caller.
            zretry = max(divs[2], float(np.ceil(
                float(extent[2]) / (POS_ENC_ROWS - 1))))
            retry_with["z_division"] = zretry
            detail += f", z_division={divs[2]:g}"
        raise ToolError(
            "coordinate_frame_mismatch",
            f"{detail} makes the largest positional code {top}, but the "
            f"denoiser's table has {POS_ENC_ROWS} rows and the input spans "
            f"{span:g} coordinate units",
            fix="pass the tutorial's 125 only on Visium pixels; on another "
                "unit use a divisor >= the axis span/(rows-1), given in "
                "retry_with",
            retry_with=retry_with,
        )
    stats = {"division": float(division), "max_code": top,
             "pos_enc_rows": POS_ENC_ROWS, "span": round(span, 6)}
    if coords.shape[1] == 3:
        stats["z_division"] = divs[2]
    stats.update(origin=origin.tolist(), scales=divs.tolist(), units="input coordinate units",
                 encoding="training-origin-v2", rounding="nearest-even")
    return rounded.astype(np.int64), stats




def encode(coords, division, z_division, conditioning, frame=None):
    if conditioning == "quantized":
        return _quantise(coords, division, z_division, frame=frame)
    if frame is None:
        frame = {"origin": coords.min(0).tolist(), "scales": np.ptp(coords, 0).tolist(),
                 "encoding": "training-range-repeat64-v1", "units": "input coordinate units",
                 "constant_axis": "zero", "extrapolation": "linear"}
    span = np.asarray(frame["scales"])
    with np.errstate(over="ignore", invalid="ignore"):
        delta = coords - np.asarray(frame["origin"])
        values = np.where(span == 0, 0., 2 * delta / np.where(span == 0, 1, span) - 1)
        codes = np.tile(values, (1, (64 + len(span)-1)//len(span)))[:, :64].astype('f')
    if not np.isfinite(codes).all() or not np.isfinite(span).all():
        raise ToolError("coordinate_frame_mismatch", "invalid training range",
                        fix="check units and coordinate magnitudes")
    return codes, dict(frame)


def prepare_query(sample_coords, coords, division, z_division, conditioning, spatial_stats, radius_used):
    try:
        qc = np.asarray(sample_coords, np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ToolError("missing_spatial", "invalid query coordinates",
                        fix="pass a rectangular numeric array") from exc
    if qc.ndim != 2 or qc.shape[0] < 1 or qc.shape[1] != coords.shape[1]:
        raise ToolError(
            "missing_spatial",
            f"sample_coords has shape {qc.shape}; expected (m, "
            f"{coords.shape[1]}) -- one row per point to draw at, in the "
            "input's coordinate frame",
            fix="pass an (m, 2) grid (or (m, 3) for a stack) whose third "
                "axis, when present, matches the input's",
        )
    if not np.isfinite(qc).all():
        raise ToolError(
            "missing_spatial", "sample_coords contains NaN or inf",
            fix="drop or impute the missing coordinates before calling",
        )
    codes_q, spatial_q = encode(qc, division, z_division, conditioning, spatial_stats)
    if len(qc) < 3:
        raise ToolError("empty_graph", "query needs at least three points",
                        fix="provide a connected ROI with median degree 2 to 30")
    src_q, dst_q, _deg_q, med_q = _build_graph(qc, radius_used)
    if np.any(_deg_q == 0):
        raise ToolError("empty_graph", "isolated query points",
                        fix="check units and supply a supported query neighbourhood")
    return qc, codes_q, spatial_q, src_q, dst_q, med_q
