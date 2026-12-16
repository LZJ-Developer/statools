"""The four user-level verbs: link, domain, align, dynamics (ADR 0013).

Each verb resolves the method and its Spatial Link(s), validates the method
parameters against the method's own signature-derived schema, runs the existing
method through a staging AnnData-like proxy (or one proxy per object for
multi-object methods), and commits only the role-named results
(``<role>_<method>``) to the caller's object(s). The fourteen method
implementations, their raw keys and their direct-entry contracts are unchanged.
"""
from __future__ import annotations

from typing import Annotated, Any

from statools import _links, _methods, _staging, _state
from statools._registry import FUNCTIONS, register_verb
from statools._schema import Param
from statools._verb_inputs import (
    input_plan,
    positional_inputs,
    register_link,
    resolve_links_for,
    validate_params,
)
from statools.errors import ToolError


def _resolution_record(resolutions):
    return {
        link_type: {
            "source": res["source"],
            "key": res["key"],
            "link_type": res["link_type"],
            "params": res["params"],
        }
        for link_type, res in resolutions.items()
    }


def _require_published(method, published, name=None):
    if not isinstance(published, dict) or "record" not in published:
        where = "" if name is None else f" for object {name!r}"
        raise RuntimeError(
            f"{method}: the method ran but published no run record{where} on "
            "the staging object")


def _provenance_for(verb, method, published, resolutions, written):
    record = dict(published["record"])
    record["verb"] = verb
    record["method"] = method
    record["resolution"] = _resolution_record(resolutions)
    record["output_keys"] = {
        role: {"slot": slot, "key": final}
        for role, (slot, final) in written.items()
    }
    provenance = dict(published)
    provenance.pop("runs", None)
    provenance.pop("links", None)
    provenance["record"] = record
    return provenance


def _publish_one(verb, method, real, proxy, resolutions, spec, outputs,
                 key_added, published):
    _require_published(method, published)
    written, cleanup = _staging.commit_outputs(
        real, spec, outputs, key_added=key_added)
    provenance = _provenance_for(verb, method, published, resolutions,
                                 written)
    _state.publish(real, method, provenance, cleanup=cleanup)


def _run(verb: str, data, method: str, links, key_added, params: dict):
    if not isinstance(method, str) or not method:
        raise ToolError("unknown_method",
                        f"{verb} method must be a non-empty string",
                        fix="pass method='stagate' or another registered method")
    spec = _methods.get(method)
    if spec is None or spec.verb != verb:
        known = list(_methods.methods_for(verb))
        raise ToolError(
            "unknown_method",
            f"{verb} does not offer method {method!r}",
            fix=f"registered {verb} methods: {', '.join(known) or '(none yet)'}",
            retry_with={"method": known[0]} if known else {},
        )
    if key_added is not None and (
            not isinstance(key_added, str) or not key_added.strip()):
        raise ToolError("invalid_parameter",
                        "key_added must be a non-empty string",
                        fix="pass key_added as a non-empty string or omit it")
    fn = FUNCTIONS.get(method)
    if fn is None:
        raise RuntimeError(f"method {method!r} has no registered function")
    data_arg_names = set(positional_inputs(fn))
    link_args_names = {
        name for mapping in spec.link_inputs.values() for name in mapping}
    validate_params(spec, method, params, link_args_names, data_arg_names)
    mode, reals, proxies, inputs = input_plan(fn, data, method)
    link_kwargs, resolutions_by = resolve_links_for(
        reals, spec, links, provided=set(params))
    call_kwargs = {**link_kwargs, **params}
    entries = _links.precomputed_entries(reals, resolutions_by)

    if mode == "single":
        proxy = proxies["data"]
        with _links.use_precomputed(entries):
            fn(proxy, **call_kwargs)
        _publish_one(verb, method, data, proxy, resolutions_by["data"], spec,
                     proxy.outputs(), key_added, proxy.published())
        return data

    if mode == "mapping":
        with _links.use_precomputed(entries):
            fn(proxies, **call_kwargs)
    else:
        with _links.use_precomputed(entries):
            fn(*(proxies[name] for name in inputs), **call_kwargs)
    outputs_by = {name: proxy.outputs() for name, proxy in proxies.items()}
    for name, proxy in proxies.items():
        _require_published(method, proxy.published(), name)
    commits = _staging.commit_many(reals, spec, outputs_by,
                                   key_added=key_added)
    for name, real in reals.items():
        written, cleanup = commits[name]
        provenance = _provenance_for(
            verb, method, proxies[name].published(), resolutions_by[name],
            written)
        _state.publish(real, method, provenance, cleanup=cleanup)
    return data


# ---------------------------------------------------------------- public verbs
@register_verb
def link(
    data: Annotated[Any, Param(
        description="AnnData-like object with obs/obsm/layers/X; a mapping of "
                    "name -> AnnData-like is accepted for species and "
                    "modality feature Links.")],
    *,
    link_type: Annotated[str, Param(
        description="The relation to register: 'spatial' (radius geometry), "
                    "'species' (homolog_map), 'modality' (feature guidance), "
                    "or an explicit-edge type 'slice'/'reference'/'image'/"
                    "'learned' (edges).")] = "spatial",
    key_added: Annotated[str | None, Param(
        description="Optional key for the Link under uns['statools']['links']; "
                    "defaults to the link_type name.")] = None,
    radius: Annotated[Any, Param(
        description="spatial only: radius-graph cutoff in coordinate units; "
                    "omit or None to derive it from the slice spacing.")] = None,
    spatial_key: Annotated[str, Param(
        description="spatial only: obsm key holding coordinates.")] = "spatial",
    precompute: Annotated[bool, Param(
        description="spatial only: store the radius CSR (with a coordinate "
                    "digest) in the Link so later method calls reuse it "
                    "instead of rebuilding the graph.")] = False,
    homolog_map: Annotated[Any, Param(
        description="species only: mapping species -> 1-D gene-label column, "
                    "one column per species in the multi-object call.")] = None,
    guidance: Annotated[Any, Param(
        description="modality only: feature-to-feature guidance edges "
                    "(source_label, target_label[, weight[, sign]]) or a "
                    "column mapping with source/target/weights/signs.")] = None,
    edges: Annotated[Any, Param(
        description="slice/reference/image/learned only: explicit relation as "
                    "[(source, target[, weight]), ...] or a {'source','target',"
                    "'weights'} mapping. Endpoints are entity labels or row "
                    "indices.")] = None,
    target_ids: Annotated[Any, Param(
        description="Explicit-edge only: 1-D target entity ids for a "
                    "cross-object relation; omit for a same-object square Link.")] = None,
    target_object: Annotated[str | None, Param(
        description="Explicit-edge only: stable identifier of the target "
                    "object; required with target_ids.")] = None,
    **params,
) -> Any:
    """Register a Link descriptor on an AnnData-like object, or on a mapping.

    Use when
        - You want one shared spatial radius relation consumed by several
          methods without passing radius/spatial_key by hand.
        - You want a cross-species homolog table (species), a feature guidance
          graph (modality), or an explicit stored relation (slice, reference,
          image, learned) stored once under ``uns['statools']['links']``.
        - You want to compare methods on one precomputed spatial CSR with
          ``precompute=True`` (the default descriptor-only Link rebuilds the
          graph on demand).
    Not for
        - Running a method; use domain, align or dynamics.
        - Dict-of-arrays input; those stay on the fourteen method entry points.
    Writes
        - ``data.uns['statools']['links'][key]``: the Link descriptor in plain
          dict + numpy arrays (h5ad-safe). A descriptor-only spatial Link
          stores no edges; ``precompute=True`` stores its CSR and coordinate
          digest; explicit-edge types store edges; feature types store tables
          in ``params``.
    """
    return register_link(
        data, link_type, key_added, radius=radius, spatial_key=spatial_key,
        precompute=precompute, homolog_map=homolog_map, guidance=guidance,
        edges=edges, target_ids=target_ids, target_object=target_object,
        extra=params)


@register_verb
def domain(
    data: Annotated[Any, Param(
        description="AnnData-like object with counts, coordinates and the "
                    "Link to consume.")],
    *,
    method: Annotated[str, Param(
        description="Spatial-domain method to run.")],
    links: Annotated[str | dict | None, Param(
        description="Explicit Link key or {link_type: key}; when omitted the "
                    "fixed default key or the unique compatible Link is used."
                    )] = None,
    key_added: Annotated[str | None, Param(
        description="Optional name for the primary result (the domain column); "
                    "other role keys keep their <role>_<method> defaults.")] = None,
    **params,
) -> Any:
    """Identify spatial domains with a resolved method and Link, writing role-named results.

    Use when
        - You want spatial domains from a section with counts and coordinates.
        - You want to compare two domain methods on the same Link; their
          default keys coexist instead of overwriting each other.
    Not for
        - Marker genes per domain; call domain with method='stamarker'.
        - Dict-of-arrays input; call the method entry point directly.
    Writes
        - Default role keys ``<role>_<method>`` for the method's outputs, and
          one run record under ``data.uns['statools']['runs'][method]``.
        - ``data.uns['statools']['links']`` is preserved.
    """
    return _run("domain", data, method, links, key_added, params)


@register_verb
def align(
    data: Annotated[Any, Param(
        description="AnnData-like object carrying the table to align or map, "
                    "or a mapping of name -> AnnData-like for multi-object "
                    "methods (stacame/stamo: sections or modalities; "
                    "stalocator: keys 'ref' and 'section').")],
    *,
    method: Annotated[str, Param(
        description="Alignment or mapping method to run.")],
    links: Annotated[str | dict | None, Param(
        description="Explicit Link key or {link_type: key}; when omitted the "
                    "fixed default key or the unique compatible Link is used."
                    )] = None,
    key_added: Annotated[str | None, Param(
        description="Optional name for the primary result key.")] = None,
    **params,
) -> Any:
    """Align sections, species or modalities, or map a reference, with a resolved method.

    Use when
        - You want cross-slice, cross-species, multi-modal or reference-based
          correspondence through a registered method.
        - A multi-object method takes a mapping of name -> AnnData-like
          objects (stacame/stamo by section or modality, stalocator with
          'ref' and 'section').
    Not for
        - Single-section spatial domains; use domain.
        - Dict-of-arrays input; call the method entry point directly.
    Writes
        - Default role keys ``<role>_<method>`` for the method's outputs on
          each object, and one run record under each object's
          ``uns['statools']['runs'][method]``.
    """
    return _run("align", data, method, links, key_added, params)


@register_verb
def dynamics(
    data: Annotated[Any, Param(
        description="AnnData-like object carrying counts, coordinates and "
                    "the required data layers.")],
    *,
    method: Annotated[str, Param(
        description="Dynamics, reconstruction, generation or spatial-pattern "
                    "method to run.")],
    links: Annotated[str | dict | None, Param(
        description="Explicit Link key or {link_type: key}; when omitted the "
                    "fixed default key or the unique compatible Link is used."
                    )] = None,
    key_added: Annotated[str | None, Param(
        description="Optional name for the primary result key.")] = None,
    **params,
) -> Any:
    """Run a dynamics, reconstruction, generation or spatial-pattern method on a resolved Link.

    Use when
        - You want RNA velocity, spatial reconstruction, generation or
          spatially variable pattern analysis through a registered method.
    Not for
        - Static spatial domains or section alignment; use domain or align.
        - Dict-of-arrays input; call the method entry point directly.
    Writes
        - Default role keys ``<role>_<method>`` for the method's outputs, and
          one run record under ``data.uns['statools']['runs'][method]``.
    """
    return _run("dynamics", data, method, links, key_added, params)
