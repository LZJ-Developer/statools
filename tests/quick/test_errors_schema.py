"""The two published contracts that are pure data: failure codes and schemas.

``ToolError`` is a contract with an agent: the code is one of the slugs this
package declares in ``errors.py``, and ``fix``/``retry_with`` are the repair.
``describe`` emits a tool's parameter block from its signature. Neither
touches a device, and both are cheap to get wrong in ways the numerical checks
cannot see -- a code that stops being accepted, an enum that silently turns
into a string.
"""
from typing import Annotated

import statools.errors as errors_mod
from statools._schema import Param, describe
from statools.errors import CODES, RAISED, RESERVED, ToolError


# ------------------------------------------------------------------- errors
def test_every_published_code_is_accepted_by_construction():
    # The contract is assembled from its two declared halves, which must stay
    # disjoint: a code is either raised today or reserved for a tool not yet
    # exposed, never both. `tests/check_codes.py` is what keeps each half in
    # step with the source; here we only check the split is well formed.
    assert CODES == RAISED | RESERVED
    assert not (RAISED & RESERVED)
    # Known slugs from different tools, spot-checked so this is not only a
    # set relation: a code that exists but is spelled differently would still
    # satisfy it. `knn_unavailable` is the regression from ADR 0004 -- it is
    # raised at runtime and must be accepted at construction.
    for code in ("too_few_spots", "empty_graph", "hvg_failed",
                 "missing_vgg16_weights", "non_finite_velocity",
                 "knn_unavailable"):
        assert code in CODES
    for code in sorted(CODES):
        err = ToolError(code, f"{code} happened")
        assert err.code == code
        assert err.message == f"{code} happened"
        assert str(err) == f"{code}: {code} happened"
        assert isinstance(err, Exception)


def test_an_unknown_slug_is_rejected():
    try:
        ToolError("spots_too_few", "typo of too_few_spots")
    except ValueError as exc:
        assert "spots_too_few" in str(exc) and "CODES" in str(exc)
    else:
        raise AssertionError("an unknown failure code was accepted")
    # The alias is not a code just because it looks like one.
    assert "spots_too_few" not in CODES
    # And the rejection happens before the message is attached to anything.
    assert errors_mod.CODES is CODES


def test_fix_and_retry_with_survive_and_are_copied():
    retry = {"radius": 6}
    err = ToolError("implausible_radius", "median degree 41", fix="use 2x nn_p50",
                    retry_with=retry)
    retry["radius"] = 999          # the caller mutating its dict afterwards
    assert err.fix == "use 2x nn_p50"
    assert err.retry_with == {"radius": 6}, (
        "retry_with must be copied at construction, or a later edit to the "
        "caller's dict changes the tool result")
    assert err.as_dict() == {"error": "implausible_radius",
                             "message": "median degree 41",
                             "fix": "use 2x nn_p50",
                             "retry_with": {"radius": 6}}


def test_the_defaults_are_the_empty_repair():
    err = ToolError("too_few_spots", "3 spots")
    assert err.fix == ""
    assert err.retry_with == {}
    assert err.as_dict() == {"error": "too_few_spots", "message": "3 spots",
                             "fix": "", "retry_with": {}}


# ------------------------------------------------------------------- schema
def toy(n_domains: Annotated[int, Param(description="domains to fit", ge=2, le=20)] = 7,
        radius: Annotated[float | None, Param(description="radius", unit="bp")] = None,
        *, flavor: Annotated[str, Param(choices=("seurat", "seurat_v3"))] = "seurat",
        keep: bool = False, seed: int = 42) -> int:
    """One line summary.

    The rest of the docstring.
    """


def _by_name(schema):
    return {p["name"]: p for p in schema["params"]}


def test_describe_emits_the_signature():
    schema = describe(toy)
    assert schema["id"] == "toy"
    assert schema["returns"] == "int"
    assert [p["name"] for p in schema["params"]] == [
        "n_domains", "radius", "flavor", "keep", "seed"]
    assert schema["params"][0]["required"] is False
    assert describe(toy, tool_id="stagate")["id"] == "stagate"


def test_describe_carries_annotated_metadata():
    params = _by_name(describe(toy))
    # Annotated[int, Param(ge=2, le=20)]: the base type is emitted, the
    # metadata becomes keys; the enum is a list of strings, not a tuple.
    assert params["n_domains"] == {"name": "n_domains", "type": "int",
                                   "required": False, "default": 7,
                                   "note": "domains to fit", "ge": 2, "le": 20}
    assert params["flavor"]["enum"] == ["seurat", "seurat_v3"]
    assert params["flavor"]["type"] == "str"
    # Two optional kinds of metadata, one per parameter, and neither leaks
    # onto a parameter that did not set it.
    assert params["radius"]["unit"] == "bp"
    assert "unit" not in params["n_domains"]
    assert "ge" not in params["radius"]
    assert params["keep"] == {"name": "keep", "type": "bool",
                              "required": False, "default": False}
    assert params["seed"]["default"] == 42


def test_describe_summary_is_the_first_docstring_line():
    schema = describe(toy)
    assert schema["summary"] == "One line summary."
    assert schema["doc"] == "One line summary.\n\nThe rest of the docstring."


def test_a_required_parameter_has_no_default():
    def needs(spots: int, *, key: str = "spatial") -> None:
        """Required and optional."""

    params = _by_name(describe(needs))
    assert params["spots"]["required"] is True
    assert params["spots"]["default"] is None
    assert params["key"]["required"] is False
