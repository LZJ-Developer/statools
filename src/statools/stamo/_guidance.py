"""Host-side helpers for :mod:`statools.stamo` (moved verbatim)."""
from __future__ import annotations

import numpy as np

from statools.errors import ToolError


# ---------------------------------------------------------------- guidance
def _build_guidance(guidance, mods):
    """``(Guidance, vertices, idx, info)``: the model's cross-modality graph.

    Vertex order is the concatenated feature order of the modalities, in the
    caller's mapping order. A label that occurs in two modalities is refused,
    because the graph would collapse the two features into one vertex; the
    workbench prefixes the second modality's names for the same reason.
    Integer endpoints index the same concatenated order. Every feature without
    a self-loop gets one of weight 1 and sign +1, as upstream's assembly adds
    ``G + I``; loops the caller supplies are kept as given.
    """
    from statools.kernels.stamo import Guidance, edge_triplets

    vertices, index = [], {}
    for m in mods:
        for feature in m["features"]:
            label = str(feature)
            if label in index:
                raise ToolError(
                    "invalid_data_type",
                    f"feature label {label!r} occurs in more than one modality; "
                    "the guidance graph would merge the two features",
                    fix="prefix the second modality's feature names, e.g. "
                        "'CT|peak:1', or leave the names out to get generated "
                        "'<modality>:<i>' labels",
                )
            index[label] = len(vertices)
            vertices.append(label)
    n_vertices = len(vertices)

    def vertex(endpoint):
        if isinstance(endpoint, (str, np.str_)):
            if endpoint not in index:
                sample = ", ".join(vertices[:4])
                raise ToolError(
                    "invalid_data_type",
                    f"guidance names the feature {endpoint!r}, which is not in "
                    f"the model's feature set (first: {sample}, ...)",
                    fix="name features that survived selection, or index them "
                        "by their position in the concatenated feature order",
                )
            return index[endpoint]
        if isinstance(endpoint, (int, np.integer)) and not isinstance(endpoint,
                                                                    bool):
            if 0 <= int(endpoint) < n_vertices:
                return int(endpoint)
            raise ToolError(
                "invalid_data_type",
                f"guidance endpoint {int(endpoint)} is outside "
                f"0..{n_vertices - 1}",
                fix="index the concatenated feature order, or pass feature names",
            )
        raise ToolError(
            "invalid_data_type",
            f"guidance endpoint {endpoint!r} is neither a feature name nor an "
            "integer index",
            fix="pass feature names or positions in the concatenated feature "
                "order",
        )

    if guidance is None:
        source = "rank-paired"
        edges = []
        width = min(len(m["features"]) for m in mods)
        for i in range(width):
            src = int(index[str(mods[0]["features"][i])])
            for m in mods[1:]:
                dst = int(index[str(m["features"][i])])
                edges.append((src, dst, 1.0, 1, "fwd"))
                edges.append((dst, src, 1.0, 1, "rev"))
    else:
        source = "caller"
        if isinstance(guidance, dict):
            if "edges" in guidance:
                edges_in = guidance["edges"]
            elif "source" in guidance or "target" in guidance:
                allowed = {"source", "target", "weights", "signs"}
                extra = sorted(set(guidance) - allowed)
                if extra:
                    raise ToolError(
                        "invalid_data_type",
                        f"guidance column dict has unknown key(s) {extra}",
                        fix="guidance columns are source, target, optional "
                            "weights and signs",
                    )
                if "source" not in guidance or "target" not in guidance:
                    raise ToolError(
                        "invalid_data_type",
                        "a guidance column dict needs both 'source' and 'target'",
                        fix="pass one source and one target feature label per edge",
                    )
                src_col = list(guidance["source"])
                dst_col = list(guidance["target"])
                if len(src_col) != len(dst_col):
                    raise ToolError(
                        "invalid_data_type",
                        f"guidance source has {len(src_col)} labels for "
                        f"{len(dst_col)} targets",
                        fix="give one target label per source label",
                    )
                weights = guidance.get("weights")
                signs = guidance.get("signs")
                if weights is not None:
                    weights = list(weights)
                    if len(weights) != len(src_col):
                        raise ToolError(
                            "invalid_data_type",
                            f"guidance weights has {len(weights)} entries for "
                            f"{len(src_col)} edges",
                            fix="give one weight per edge or omit weights",
                        )
                if signs is not None:
                    signs = list(signs)
                    if len(signs) != len(src_col):
                        raise ToolError(
                            "invalid_data_type",
                            f"guidance signs has {len(signs)} entries for "
                            f"{len(src_col)} edges",
                            fix="give one sign per edge or omit signs",
                        )
                edges_in = [
                    (src_col[i], dst_col[i],
                     1.0 if weights is None else weights[i],
                     1 if signs is None else signs[i])
                    for i in range(len(src_col))
                ]
            else:
                raise ToolError(
                    "invalid_data_type",
                    "a guidance dict must carry 'edges' or 'source'/'target' columns",
                    fix="pass {'edges': [(u, v, weight, sign), ...]}, a "
                        "{'source': ..., 'target': ...} column dict, or a "
                        "plain sequence of edges",
                )
        else:
            edges_in = guidance
        try:
            edges_in = list(edges_in)
        except TypeError as exc:
            raise ToolError(
                "invalid_data_type",
                f"guidance is {type(guidance).__name__}; expected a sequence of "
                "edges",
                fix="pass [(u, v), ...] or [(u, v, weight, sign), ...]",
            ) from exc
        edges = []
        for edge in edges_in:
            try:
                parts = list(edge)
            except TypeError as exc:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} is not a sequence",
                    fix="pass (u, v[, weight[, sign]]) per edge",
                ) from exc
            if len(parts) not in (2, 3, 4):
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has {len(parts)} entries; expected "
                    "2, 3 or 4",
                    fix="pass (u, v), (u, v, weight) or (u, v, weight, sign)",
                )
            u, v = vertex(parts[0]), vertex(parts[1])
            try:
                weight = 1.0 if len(parts) < 3 else float(parts[2])
                sign = 1 if len(parts) < 4 else int(parts[3])
            except (TypeError, ValueError) as exc:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has a non-numeric weight or sign",
                    fix="pass (u, v), (u, v, weight) or (u, v, weight, sign) "
                        "with a number for weight and +1/-1 for sign",
                ) from exc
            if not np.isfinite(weight) or weight < 0.0:
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has weight {weight!r}; weights are "
                    "finite and non-negative",
                    fix="pass a non-negative edge weight, or omit it for 1.0",
                )
            if sign not in (-1, 1):
                raise ToolError(
                    "invalid_data_type",
                    f"guidance edge {edge!r} has sign {sign!r}; upstream only "
                    "uses +1 and -1",
                    fix="pass sign +1 or -1, or omit it for +1",
                )
            edges.append((u, v, weight, sign,
                          "loop" if u == v else "fwd"))

    looped = {int(u) for u, v, _w, _s, _k in edges if int(u) == int(v)}
    loops = 0
    for i in range(n_vertices):
        if i not in looped:
            edges.append((i, i, 1.0, 1, "loop"))
            loops += 1
    cross = sum(1 for u, v, _w, _s, _k in edges if int(u) != int(v))
    if cross == 0:
        raise ToolError(
            "invalid_data_type",
            "the guidance graph has no edge between two different features",
            fix="add at least one cross-modality edge, or pass guidance=None "
                "for the rank-paired graph",
        )

    graph = Guidance.from_edges(
        vertices, [(vertices[u], vertices[v], w, s, kind)
                   for u, v, w, s, kind in edges])
    eidx, ewt, esgn = edge_triplets(graph, vertices)
    idx = [np.asarray([index[str(f)] for f in m["features"]], np.uint32)
           for m in mods]
    info = {"source": source, "vertices": int(n_vertices),
            "edges": int(eidx.shape[1]), "self_loops": int(sum(
                1 for u, v, _w, _s, _k in edges if int(u) == int(v))),
            "cross_edges": int(cross)}
    return {"graph": graph, "vertices": vertices, "idx": idx,
            "eidx": eidx, "ewt": ewt, "esgn": esgn, "info": info}


